import Foundation

public protocol BackendModelManaging: Sendable {
    func fetchHealthz() async throws -> HealthzSnapshot
    func loadModel(
        model: String,
        modelDir: String,
        setDefault: Bool,
        maxCacheCap: Int?,
        pinned: Bool,
        promptLookup: BackendPromptLookupConfig?,
        ngramTable: String?,
        kvPrecision: String?,
        audio: BackendAudioResources?,
        decision: BackendDecisionSettings?
    ) async throws -> BackendModelAdminResponse
    func unloadModel(model: String, modelDir: String?) async throws -> BackendModelAdminResponse
    func setDefaultModel(_ model: String) async throws -> BackendModelAdminResponse
    func pinModel(model: String) async throws -> BackendModelAdminResponse
    func unpinModel(model: String) async throws -> BackendModelAdminResponse
    func fetchLoadedModels() async throws -> [BackendLoadedModelInfo]
    func clearSharedPromptLookup(model: String?) async throws -> BackendPromptLookupClearResponse
}

public extension BackendModelManaging {
    func loadModel(model: String, modelDir: String, setDefault: Bool) async throws -> BackendModelAdminResponse {
        try await loadModel(
            model: model,
            modelDir: modelDir,
            setDefault: setDefault,
            maxCacheCap: nil,
            pinned: false,
            promptLookup: nil,
            ngramTable: nil,
            kvPrecision: nil,
            audio: nil,
            decision: nil
        )
    }
}

public struct BackendAPIClient: Sendable {
    public var host: String
    public var port: UInt16

    public init(host: String, port: UInt16) {
        self.host = Self.connectableHost(for: host)
        self.port = port
    }

    public static func connectableHost(for host: String) -> String {
        let normalized = host.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if normalized == "0.0.0.0" || normalized == "::" || normalized == "[::]" {
            return "127.0.0.1"
        }
        return host
    }

    public func fetchData(path: String) async throws -> Data {
        try await fetchDataWithContentType(path: path).data
    }

    public func fetchDataWithContentType(path: String) async throws -> (data: Data, contentType: String?) {
        guard let url = URL(string: "http://\(host):\(port)\(path)") else {
            throw URLError(.badURL)
        }
        let (data, response) = try await URLSession.shared.data(from: url)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw URLError(.badServerResponse)
        }
        return (data, (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Type"))
    }

    public func postJSON<T: Encodable>(path: String, body: T) async throws -> Data {
        try await sendJSON(method: "POST", path: path, body: body)
    }

    /// Speech synthesis may exceed ordinary administration request deadlines.
    public func synthesizeSpeech<T: Encodable>(body: T) async throws -> (data: Data, sampleRate: Int) {
        guard let url = URL(string: "http://\(host):\(port)/v1/audio/speech") else { throw URLError(.badURL) }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(body)
        request.timeoutInterval = 960
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 960
        configuration.timeoutIntervalForResource = 960
        let session = URLSession(configuration: configuration)
        defer { session.invalidateAndCancel() }
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
        guard (200..<300).contains(http.statusCode) else {
            throw BackendAPIError.serverResponse(statusCode: http.statusCode, body: String(data: data, encoding: .utf8))
        }
        guard http.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("audio/wav") == true,
              let rawRate = http.value(forHTTPHeaderField: "X-Audio-Sample-Rate"), let rate = Int(rawRate), rate > 0,
              http.value(forHTTPHeaderField: "X-Audio-Channels") == "1",
              data.count >= 44, data.count <= 32 * 1024 * 1024,
              data.prefix(4) == Data("RIFF".utf8) else { throw URLError(.cannotDecodeContentData) }
        return (data, rate)
    }

    public func patchJSON<T: Encodable>(path: String, body: T) async throws -> Data {
        try await sendJSON(method: "PATCH", path: path, body: body)
    }

    public func deleteData(path: String) async throws -> Data {
        guard let url = URL(string: "http://\(host):\(port)\(path)") else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            let body = String(data: data, encoding: .utf8)
            throw BackendAPIError.serverResponse(statusCode: http.statusCode, body: body)
        }
        return data
    }

    private func sendJSON<T: Encodable>(method: String, path: String, body: T) async throws -> Data {
        guard let url = URL(string: "http://\(host):\(port)\(path)") else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(body)
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            let body = String(data: data, encoding: .utf8)
            throw BackendAPIError.serverResponse(statusCode: http.statusCode, body: body)
        }
        return data
    }

    public func fetchHealthz() async throws -> HealthzSnapshot {
        let data = try await fetchData(path: "/healthz")
        return try JSONDecoder().decode(HealthzSnapshot.self, from: data)
    }

    public func fetchHealthz(timeout: TimeInterval) async throws -> HealthzSnapshot {
        guard let url = URL(string: "http://\(host):\(port)/healthz") else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = timeout
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = timeout
        configuration.timeoutIntervalForResource = timeout
        let session = URLSession(configuration: configuration)
        defer { session.invalidateAndCancel() }
        let (data, response) = try await session.data(for: request)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode(HealthzSnapshot.self, from: data)
    }

    public func waitUntilReady(timeout: TimeInterval = 5.0) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        var lastError: Error?
        repeat {
            do {
                _ = try await fetchHealthz()
                return
            } catch {
                lastError = error
                try await Task.sleep(for: .milliseconds(200))
            }
        } while Date() < deadline
        throw lastError ?? URLError(.timedOut)
    }

    public func loadModel(
        model: String,
        modelDir: String,
        setDefault: Bool = true,
        maxCacheCap: Int? = nil,
        pinned: Bool = false,
        promptLookup: BackendPromptLookupConfig? = nil,
        ngramTable: String? = nil,
        kvPrecision: String? = nil,
        audio: BackendAudioResources? = nil,
        decision: BackendDecisionSettings? = nil
    ) async throws -> BackendModelAdminResponse {
        try await loadModel(
            model: model,
            modelDir: modelDir,
            setDefault: setDefault,
            maxCacheCap: maxCacheCap,
            pinned: pinned,
            promptLookup: promptLookup,
            ngramTable: ngramTable,
            kvPrecision: kvPrecision,
            reloadWhenIdle: false,
            samplingDefaults: .empty,
            audio: audio,
            decision: decision
        )
    }

    public func loadModel(
        model: String,
        modelDir: String,
        setDefault: Bool = true,
        maxCacheCap: Int? = nil,
        maxSequences: Int? = nil,
        pinned: Bool = false,
        mtpModelDir: String? = nil,
        mtpDraftTokens: Int? = nil,
        promptLookup: BackendPromptLookupConfig? = nil,
        ngramTable: String? = nil,
        kvPrecision: String? = nil,
        reloadWhenIdle: Bool,
        samplingDefaults: BackendSamplingDefaults,
        audio: BackendAudioResources? = nil,
        decision: BackendDecisionSettings? = nil
    ) async throws -> BackendModelAdminResponse {
        try await loadModel(
            model: model,
            modelDir: modelDir,
            setDefault: setDefault,
            maxCacheCap: maxCacheCap,
            maxSequences: maxSequences,
            pinned: pinned,
            mtpModelDir: mtpModelDir,
            mtpDraftTokens: mtpDraftTokens,
            promptLookup: promptLookup,
            ngramTable: ngramTable,
            kvPrecision: kvPrecision,
            reloadWhenIdle: reloadWhenIdle,
            deferWhenBusy: nil,
            samplingDefaults: samplingDefaults,
            audio: audio,
            decision: decision,
            onLoadPlan: nil
        )
    }

    public func loadModelWithPlan(
        model: String,
        modelDir: String,
        setDefault: Bool = true,
        maxCacheCap: Int? = nil,
        maxSequences: Int? = nil,
        pinned: Bool = false,
        mtpModelDir: String? = nil,
        mtpDraftTokens: Int? = nil,
        promptLookup: BackendPromptLookupConfig? = nil,
        reloadWhenIdle: Bool,
        samplingDefaults: BackendSamplingDefaults,
        audio: BackendAudioResources? = nil,
        decision: BackendDecisionSettings? = nil,
        onLoadPlan: (@MainActor @Sendable (String) -> Void)? = nil
    ) async throws -> BackendModelAdminResponse {
        try await loadModel(
            model: model,
            modelDir: modelDir,
            setDefault: setDefault,
            maxCacheCap: maxCacheCap,
            maxSequences: maxSequences,
            pinned: pinned,
            mtpModelDir: mtpModelDir,
            mtpDraftTokens: mtpDraftTokens,
            promptLookup: promptLookup,
            reloadWhenIdle: reloadWhenIdle,
            deferWhenBusy: nil,
            samplingDefaults: samplingDefaults,
            audio: audio,
            decision: decision,
            onLoadPlan: onLoadPlan
        )
    }

    public func loadModel(
        model: String,
        modelDir: String,
        setDefault: Bool = true,
        maxCacheCap: Int? = nil,
        maxSequences: Int? = nil,
        pinned: Bool = false,
        mtpModelDir: String? = nil,
        mtpDraftTokens: Int? = nil,
        promptLookup: BackendPromptLookupConfig? = nil,
        ngramTable: String? = nil,
        kvPrecision: String? = nil,
        reloadWhenIdle: Bool,
        deferWhenBusy: Bool? = nil,
        samplingDefaults: BackendSamplingDefaults,
        audio: BackendAudioResources? = nil,
        decision: BackendDecisionSettings? = nil,
        onLoadPlan: (@MainActor @Sendable (String) -> Void)? = nil
    ) async throws -> BackendModelAdminResponse {
        let request = BackendLoadModelRequest(
            model: model,
            modelDir: modelDir,
            setDefault: setDefault,
            maxCacheCap: maxCacheCap,
            maxSequences: maxSequences,
            pinned: pinned,
            mtpModelDir: mtpModelDir,
            mtpDraftTokens: mtpDraftTokens,
            promptLookup: promptLookup,
            ngramTable: ngramTable,
            kvPrecision: kvPrecision,
            reloadWhenIdle: reloadWhenIdle,
            deferWhenBusy: deferWhenBusy,
            samplingDefaults: samplingDefaults,
            audio: audio,
            decision: decision
        )
        if let json = try await previewLoadPlan(request) { await onLoadPlan?(json) }
        let data = try await postJSON(path: "/admin/api/models/load", body: request)
        return try JSONDecoder().decode(BackendModelAdminResponse.self, from: data)
    }

    /// `POST /admin/api/models/load-plan`: the Flash load plan JSON for
    /// `request`, or `nil` when the model is not a Flash model.
    public func previewLoadPlan(_ request: BackendLoadModelRequest) async throws -> String? {
        let planData = try await postJSON(path: "/admin/api/models/load-plan", body: request)
        guard let root = try JSONSerialization.jsonObject(with: planData) as? [String: Any],
              let plan = root["flash"] as? [String: Any],
              let residency = plan["residency"] as? [String: Any]
        else { return nil }
        IronMLXAppLogger.info("Flash load plan: \(residency)")
        return String(data: planData, encoding: .utf8)
    }

    /// `GET /admin/api/models/loads`, served by the full server and by a
    /// DFlash2 launch while it loads. A short timeout keeps polls from piling up.
    public func fetchModelLoads() async throws -> [BackendLoadActivity] {
        guard let url = URL(string: "http://\(host):\(port)/admin/api/models/loads") else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 5
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw BackendAPIError.serverResponse(
                statusCode: http.statusCode,
                body: String(data: data, encoding: .utf8)
            )
        }
        return try JSONDecoder().decode(BackendLoadActivityList.self, from: data).loads
    }

    /// `POST /admin/api/models/loads/{load_id}/cancel`.
    public func cancelModelLoad(loadID: String) async throws -> BackendLoadCancelResult {
        guard let escaped = loadID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let url = URL(string: "http://\(host):\(port)/admin/api/models/loads/\(escaped)/cancel")
        else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 10
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let code = (try? JSONDecoder().decode(BackendLoadErrorCode.self, from: data))?.code
        switch (status, code) {
        case (200..<300, _):
            return .cancelling
        case (404, _):
            return .notFound
        case (409, "load_finishing"):
            return .finishing
        case (409, _):
            return .finished
        default:
            throw BackendAPIError.serverResponse(statusCode: status, body: String(data: data, encoding: .utf8))
        }
    }

    /// `POST /admin/api/models/load` with `async: true` and the request's
    /// `load_id`. Errors carry the response body (`load_in_progress` names
    /// the other load's id).
    public func startModelLoad(_ request: BackendLoadModelRequest) async throws -> BackendModelLoadStart {
        guard let url = URL(string: "http://\(host):\(port)/admin/api/models/load") else {
            throw URLError(.badURL)
        }
        var body = request
        body.async = true
        var urlRequest = URLRequest(url: url)
        urlRequest.httpMethod = "POST"
        urlRequest.timeoutInterval = 60
        urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        urlRequest.httpBody = try JSONEncoder().encode(body)
        let (data, response) = try await URLSession.shared.data(for: urlRequest)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        switch status {
        case 202:
            let accepted = try JSONDecoder().decode(BackendLoadAccepted.self, from: data)
            return .accepted(loadID: accepted.loadID, state: accepted.state)
        case 200..<300:
            return .completed(try JSONDecoder().decode(BackendModelAdminResponse.self, from: data))
        default:
            throw BackendAPIError.serverResponse(statusCode: status, body: String(data: data, encoding: .utf8))
        }
    }

    public func registerModel(
        model: String,
        modelDir: String,
        setDefault: Bool = false,
        maxCacheCap: Int? = nil,
        maxSequences: Int? = nil,
        pinned: Bool? = nil,
        mtpModelDir: String? = nil,
        mtpDraftTokens: Int? = nil,
        promptLookup: BackendPromptLookupConfig? = nil,
        ngramTable: String? = nil,
        kvPrecision: String? = nil,
        samplingDefaults: BackendSamplingDefaults = .empty,
        audio: BackendAudioResources? = nil,
        decision: BackendDecisionSettings? = nil
    ) async throws -> BackendModelAdminResponse {
        let request = BackendLoadModelRequest(
            model: model,
            modelDir: modelDir,
            setDefault: setDefault,
            maxCacheCap: maxCacheCap,
            maxSequences: maxSequences,
            pinned: pinned,
            mtpModelDir: mtpModelDir,
            mtpDraftTokens: mtpDraftTokens,
            promptLookup: promptLookup,
            ngramTable: ngramTable,
            kvPrecision: kvPrecision,
            samplingDefaults: samplingDefaults,
            audio: audio,
            decision: decision
        )
        let data = try await postJSON(path: "/admin/api/models/register", body: request)
        return try JSONDecoder().decode(BackendModelAdminResponse.self, from: data)
    }

    public func updateASRSettings(model: String, settings: BackendASRSettings) async throws {
        try settings.validate()
        struct Update: Encodable {
            var model: String
            var settings: BackendASRSettings
        }
        _ = try await postJSON(path: "/admin/api/models/asr", body: Update(model: model, settings: settings))
    }

    public func unloadModel(model: String, modelDir: String? = nil) async throws -> BackendModelAdminResponse {
        let request = BackendUnloadModelRequest(model: model, modelDir: modelDir)
        let data = try await postJSON(path: "/admin/api/models/unload", body: request)
        return try JSONDecoder().decode(BackendModelAdminResponse.self, from: data)
    }

    public func pinModel(model: String) async throws -> BackendModelAdminResponse {
        let request = BackendPinModelRequest(model: model)
        let data = try await postJSON(path: "/admin/api/models/pin", body: request)
        return try JSONDecoder().decode(BackendModelAdminResponse.self, from: data)
    }

    public func unpinModel(model: String) async throws -> BackendModelAdminResponse {
        let request = BackendPinModelRequest(model: model)
        let data = try await postJSON(path: "/admin/api/models/unpin", body: request)
        return try JSONDecoder().decode(BackendModelAdminResponse.self, from: data)
    }

    public func setDefaultModel(_ model: String) async throws -> BackendModelAdminResponse {
        let data = try await postJSON(
            path: "/admin/api/models/default",
            body: BackendSetDefaultModelRequest(model: model)
        )
        return try JSONDecoder().decode(BackendModelAdminResponse.self, from: data)
    }

    /// `POST /admin/api/models/options`: the load options the model in
    /// `modelDir` offers before it is loaded, as the backend's JSON.
    public func fetchModelOptions(modelDir: String) async throws -> String {
        struct Request: Encodable {
            var modelDir: String
            enum CodingKeys: String, CodingKey { case modelDir = "model_dir" }
        }
        let data = try await postJSON(path: "/admin/api/models/options", body: Request(modelDir: modelDir))
        return String(decoding: data, as: UTF8.self)
    }

    public func fetchLoadedModels() async throws -> [BackendLoadedModelInfo] {
        let data = try await fetchData(path: "/admin/api/models/loaded")
        return try JSONDecoder().decode([BackendLoadedModelInfo].self, from: data)
    }

    public func clearSharedPromptLookup(
        model: String? = nil
    ) async throws -> BackendPromptLookupClearResponse {
        let data = try await postJSON(
            path: "/admin/api/prompt-lookup/clear",
            body: BackendPromptLookupClearRequest(model: model)
        )
        return try JSONDecoder().decode(BackendPromptLookupClearResponse.self, from: data)
    }
}

extension BackendAPIClient: BackendModelManaging {}

extension BackendAPIClient: BackendModelLoadTracking {}

private struct BackendLoadAccepted: Decodable {
    var loadID: String
    var state: ModelLoadState

    enum CodingKeys: String, CodingKey {
        case loadID = "load_id"
        case state
    }
}

private struct BackendLoadErrorCode: Decodable {
    var code: String?
}

public enum BackendAPIError: LocalizedError {
    case serverResponse(statusCode: Int, body: String?)

    public var errorDescription: String? {
        switch self {
        case .serverResponse(let statusCode, let body):
            if let body, !body.isEmpty {
                return "Backend returned HTTP \(statusCode): \(body)"
            }
            return "Backend returned HTTP \(statusCode)."
        }
    }
}

public struct BackendLoadModelRequest: Codable, Equatable, Sendable {
    public var decision: BackendDecisionSettings?
    public var audio: BackendAudioResources?
    public var model: String
    public var modelDir: String
    public var setDefault: Bool
    public var maxCacheCap: Int?
    /// This model's concurrent requests; absent keeps the global value.
    public var maxSequences: Int?
    public var defaultMaxOutputTokens: Int?
    public var pinned: Bool?
    public var mtpModelDir: String?
    public var mtpDraftTokens: Int?
    public var promptLookup: BackendPromptLookupConfig?
    /// `resident` or `stream`; absent keeps the model's default.
    public var ngramTable: String?
    public var kvPrecision: String?
    public var reloadWhenIdle: Bool?
    public var deferWhenBusy: Bool?
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var repetitionPenalty: Double?
    /// Registry id the App chooses, so it can watch and cancel the load.
    public var loadID: String?
    /// `true` returns `202` once the load is registered instead of waiting for it.
    public var async: Bool?

    enum CodingKeys: String, CodingKey {
        case audio
        case decision
        case model
        case modelDir = "model_dir"
        case setDefault = "set_default"
        case maxCacheCap = "max_cache_cap"
        case maxSequences = "max_sequences"
        case defaultMaxOutputTokens = "default_max_output_tokens"
        case pinned
        case mtpModelDir = "mtp_model_dir"
        case mtpDraftTokens = "mtp_draft_tokens"
        case promptLookup = "prompt_lookup"
        case ngramTable = "ngram_table"
        case kvPrecision = "kv_precision"
        case reloadWhenIdle = "reload_when_idle"
        case deferWhenBusy = "defer_when_busy"
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case repetitionPenalty = "repetition_penalty"
        case loadID = "load_id"
        case async
    }

    public init(
        model: String,
        modelDir: String,
        setDefault: Bool,
        maxCacheCap: Int? = nil,
        maxSequences: Int? = nil,
        pinned: Bool? = nil,
        mtpModelDir: String? = nil,
        mtpDraftTokens: Int? = nil,
        promptLookup: BackendPromptLookupConfig? = nil,
        ngramTable: String? = nil,
        kvPrecision: String? = nil,
        reloadWhenIdle: Bool? = nil,
        deferWhenBusy: Bool? = nil,
        samplingDefaults: BackendSamplingDefaults = .empty,
        audio: BackendAudioResources? = nil,
        decision: BackendDecisionSettings? = nil
    ) {
        self.audio = audio
        self.decision = decision
        self.model = model
        self.modelDir = modelDir
        self.setDefault = setDefault
        self.maxCacheCap = audio == nil && decision == nil ? maxCacheCap : nil
        self.maxSequences = audio == nil && decision == nil ? maxSequences : nil
        self.defaultMaxOutputTokens = audio == nil && decision == nil ? samplingDefaults.defaultMaxOutputTokens : nil
        self.pinned = pinned
        self.mtpModelDir = audio == nil && decision == nil ? mtpModelDir : nil
        self.mtpDraftTokens = audio == nil && decision == nil ? mtpDraftTokens : nil
        self.promptLookup = audio == nil && decision == nil ? promptLookup : nil
        self.ngramTable = audio == nil && decision == nil ? ngramTable : nil
        self.kvPrecision = audio == nil && decision == nil ? kvPrecision : nil
        self.reloadWhenIdle = reloadWhenIdle
        self.deferWhenBusy = deferWhenBusy
        self.temperature = audio == nil && decision == nil ? samplingDefaults.temperature : nil
        self.topP = audio == nil && decision == nil ? samplingDefaults.topP : nil
        self.topK = audio == nil && decision == nil ? samplingDefaults.topK : nil
        self.repetitionPenalty = audio == nil && decision == nil ? samplingDefaults.repetitionPenalty : nil
    }
}

/// What a load decided for a model's n-gram table: the mode asked for, the
/// mode in use, the table size and, when a resident table did not fit, the
/// memory that was left for it.
public struct BackendNgramTableReport: Codable, Equatable, Sendable {
    public var requested: String
    public var mode: String
    public var tableBytes: UInt64
    public var availableBytes: UInt64?

    public init(requested: String, mode: String, tableBytes: UInt64, availableBytes: UInt64? = nil) {
        self.requested = requested
        self.mode = mode
        self.tableBytes = tableBytes
        self.availableBytes = availableBytes
    }

    enum CodingKeys: String, CodingKey {
        case requested
        case mode
        case tableBytes = "table_bytes"
        case availableBytes = "available_bytes"
    }
}

/// What a load decided for a model's K/V precision: histories paged to the
/// SSD stay `bf16` whatever was requested.
public struct BackendKvPrecisionReport: Codable, Equatable, Sendable {
    public var requested: String
    public var mode: String

    public init(requested: String, mode: String) {
        self.requested = requested
        self.mode = mode
    }
}

public struct BackendPromptLookupConfig: Codable, Equatable, Sendable {
    public static let requestLocal = BackendPromptLookupConfig(crossRequest: false)
    public static let crossRequest = BackendPromptLookupConfig(crossRequest: true)

    public var minNgram: Int
    public var maxNgram: Int
    public var maxDraftTokens: Int
    public var historyWindowTokens: Int
    public var maxIndexEntries: Int
    public var crossRequest: Bool

    enum CodingKeys: String, CodingKey {
        case minNgram = "min_ngram"
        case maxNgram = "max_ngram"
        case maxDraftTokens = "max_draft_tokens"
        case historyWindowTokens = "history_window_tokens"
        case maxIndexEntries = "max_index_entries"
        case crossRequest = "cross_request"
    }

    public init(
        minNgram: Int = 2,
        maxNgram: Int = 4,
        maxDraftTokens: Int = 4,
        historyWindowTokens: Int = 32 * 1_024,
        maxIndexEntries: Int = 64 * 1_024,
        crossRequest: Bool
    ) {
        self.minNgram = minNgram
        self.maxNgram = maxNgram
        self.maxDraftTokens = maxDraftTokens
        self.historyWindowTokens = historyWindowTokens
        self.maxIndexEntries = maxIndexEntries
        self.crossRequest = crossRequest
    }
}

public struct BackendSamplingDefaults: Codable, Equatable, Sendable {
    public static let empty = BackendSamplingDefaults()

    public var defaultMaxOutputTokens: Int?
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var repetitionPenalty: Double?

    enum CodingKeys: String, CodingKey {
        case defaultMaxOutputTokens = "default_max_output_tokens"
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case repetitionPenalty = "repetition_penalty"
    }

    public init(
        defaultMaxOutputTokens: Int? = nil,
        temperature: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        repetitionPenalty: Double? = nil
    ) {
        self.defaultMaxOutputTokens = defaultMaxOutputTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
    }

    /// These defaults, with `other`'s where a field is not set.
    public func falling(backTo other: BackendSamplingDefaults) -> BackendSamplingDefaults {
        BackendSamplingDefaults(
            defaultMaxOutputTokens: defaultMaxOutputTokens ?? other.defaultMaxOutputTokens,
            temperature: temperature ?? other.temperature,
            topP: topP ?? other.topP,
            topK: topK ?? other.topK,
            repetitionPenalty: repetitionPenalty ?? other.repetitionPenalty
        )
    }

    public func filtered(for capabilities: BackendModelCapabilities?) -> BackendSamplingDefaults {
        guard let capabilities else {
            return self
        }
        let supported = Set(capabilities.supportedSamplingParameters)
        return BackendSamplingDefaults(
            defaultMaxOutputTokens: supported.contains("max_tokens") ? defaultMaxOutputTokens : nil,
            temperature: supported.contains("temperature") ? temperature : nil,
            topP: supported.contains("top_p") ? topP : nil,
            topK: supported.contains("top_k") ? topK : nil,
            repetitionPenalty: supported.contains("repetition_penalty") ? repetitionPenalty : nil
        )
    }
}

public struct BackendUnloadModelRequest: Codable, Equatable, Sendable {
    public var model: String
    public var modelDir: String?

    enum CodingKeys: String, CodingKey {
        case model
        case modelDir = "model_dir"
    }
}

public struct BackendSetDefaultModelRequest: Codable, Equatable, Sendable {
    public var model: String
}

public struct BackendPinModelRequest: Codable, Equatable, Sendable {
    public var model: String
}

public struct BackendPromptLookupClearRequest: Codable, Equatable, Sendable {
    public var model: String?
}

public struct BackendPromptLookupClearResponse: Codable, Equatable, Sendable {
    public var success: Bool
    public var status: String
    public var model: String?
    public var clearedModels: Int
    public var clearedEntries: Int

    enum CodingKeys: String, CodingKey {
        case success
        case status
        case model
        case clearedModels = "cleared_models"
        case clearedEntries = "cleared_entries"
    }
}

public struct BackendModelAdminResponse: Codable, Equatable, Sendable {
    public var success: Bool
    public var status: String
    public var code: String?
    public var model: String?
    public var loadedModels: [BackendLoadedModelInfo]
    public var warningCode: String?
    public var warning: String?
    public var error: String?

    enum CodingKeys: String, CodingKey {
        case success
        case status
        case code
        case model
        case loadedModels = "loaded_models"
        case warningCode = "warning_code"
        case warning
        case error
    }
}

public struct BackendModelCapabilities: Codable, Equatable, Sendable {
    /// Models that load beside the DFlash2 model; the backend refuses every
    /// other kind while it serves DFlash2 (`PrimaryModel::admits`).
    public var runsBesideDFlash2: Bool {
        ["tts", "asr", "alignment", "diarization", "audio_separation", "embedding", "decision"].contains(runtimeKind)
    }

    public var runtimeKind: String
    public var supportsStreaming: Bool
    public var supportsVision: Bool
    public var supportsAudio: Bool
    public var supportsMtp: Bool
    public var supportsPromptLookup: Bool
    public var supportsSpeculativeDecoding: Bool
    public var supportsKvCache: Bool
    public var supportedSamplingParameters: [String]

    public init(
        runtimeKind: String,
        supportsStreaming: Bool,
        supportsVision: Bool,
        supportsAudio: Bool = false,
        supportsMtp: Bool,
        supportsPromptLookup: Bool,
        supportsSpeculativeDecoding: Bool,
        supportsKvCache: Bool,
        supportedSamplingParameters: [String]
    ) {
        self.runtimeKind = runtimeKind
        self.supportsStreaming = supportsStreaming
        self.supportsVision = supportsVision
        self.supportsAudio = supportsAudio
        self.supportsMtp = supportsMtp
        self.supportsPromptLookup = supportsPromptLookup
        self.supportsSpeculativeDecoding = supportsSpeculativeDecoding
        self.supportsKvCache = supportsKvCache
        self.supportedSamplingParameters = supportedSamplingParameters
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        runtimeKind = try values.decode(String.self, forKey: .runtimeKind)
        supportsStreaming = try values.decode(Bool.self, forKey: .supportsStreaming)
        supportsVision = try values.decode(Bool.self, forKey: .supportsVision)
        supportsAudio = try values.decodeIfPresent(Bool.self, forKey: .supportsAudio) ?? false
        supportsMtp = try values.decode(Bool.self, forKey: .supportsMtp)
        supportsPromptLookup = try values.decode(Bool.self, forKey: .supportsPromptLookup)
        supportsSpeculativeDecoding = try values.decode(Bool.self, forKey: .supportsSpeculativeDecoding)
        supportsKvCache = try values.decode(Bool.self, forKey: .supportsKvCache)
        supportedSamplingParameters = try values.decode([String].self, forKey: .supportedSamplingParameters)
    }

    enum CodingKeys: String, CodingKey {
        case runtimeKind = "runtime_kind"
        case supportsStreaming = "supports_streaming"
        case supportsVision = "supports_vision"
        case supportsAudio = "supports_audio"
        case supportsMtp = "supports_mtp"
        case supportsPromptLookup = "supports_prompt_lookup"
        case supportsSpeculativeDecoding = "supports_speculative_decoding"
        case supportsKvCache = "supports_kv_cache"
        case supportedSamplingParameters = "supported_sampling_parameters"
    }
}

public struct BackendPrefixCacheUsage: Codable, Equatable, Sendable {
    public var hitTokens: UInt64
    public var eligibleTokens: UInt64

    public init(hitTokens: UInt64, eligibleTokens: UInt64) {
        self.hitTokens = hitTokens
        self.eligibleTokens = eligibleTokens
    }

    enum CodingKeys: String, CodingKey {
        case hitTokens = "hit_tokens"
        case eligibleTokens = "eligible_tokens"
    }
}

public struct BackendModelRuntimePerformance: Codable, Equatable, Sendable {
    public var windowSeconds: UInt64
    public var completedRequests: Int
    public var liveDecodeTokensPerSecond: Double?
    public var prefillTokensPerSecond: Double?
    public var decodeTokensPerSecond: Double?
    public var sessionDecodeTokensPerSecond: Double?
    public var ttftMs: Double?

    public init(
        windowSeconds: UInt64 = 60,
        completedRequests: Int = 0,
        liveDecodeTokensPerSecond: Double? = nil,
        prefillTokensPerSecond: Double? = nil,
        decodeTokensPerSecond: Double? = nil,
        sessionDecodeTokensPerSecond: Double? = nil,
        ttftMs: Double? = nil
    ) {
        self.windowSeconds = windowSeconds
        self.completedRequests = completedRequests
        self.liveDecodeTokensPerSecond = liveDecodeTokensPerSecond
        self.prefillTokensPerSecond = prefillTokensPerSecond
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.sessionDecodeTokensPerSecond = sessionDecodeTokensPerSecond
        self.ttftMs = ttftMs
    }

    enum CodingKeys: String, CodingKey {
        case windowSeconds = "window_seconds"
        case completedRequests = "completed_requests"
        case liveDecodeTokensPerSecond = "live_decode_tokens_per_second"
        case prefillTokensPerSecond = "prefill_tokens_per_second"
        case decodeTokensPerSecond = "decode_tokens_per_second"
        case sessionDecodeTokensPerSecond = "session_decode_tokens_per_second"
        case ttftMs = "ttft_ms"
    }
}

public struct BackendModelRuntimeUsage: Codable, Equatable, Sendable {
    public var cumulativeTokens: UInt64
    public var inputTokens: UInt64
    public var outputTokens: UInt64
    public var prefixCache: BackendPrefixCacheUsage?
    public var performance: BackendModelRuntimePerformance

    public init(
        cumulativeTokens: UInt64 = 0,
        inputTokens: UInt64 = 0,
        outputTokens: UInt64 = 0,
        prefixCache: BackendPrefixCacheUsage? = nil,
        performance: BackendModelRuntimePerformance = BackendModelRuntimePerformance()
    ) {
        self.cumulativeTokens = cumulativeTokens
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
        self.prefixCache = prefixCache
        self.performance = performance
    }

    enum CodingKeys: String, CodingKey {
        case cumulativeTokens = "cumulative_tokens"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case prefixCache = "prefix_cache"
        case performance
    }
}

public struct BackendDecisionMetrics: Codable, Equatable, Sendable {
    public var windowSeconds: UInt64
    public var completedRequests: UInt64
    public var failedRequests: UInt64
    public var recentCompletedRequests: Int
    public var latencyMsP50: Double?
    public var inputTokensPerSecond: Double?
    public var questionsPerSecond: Double?
    public var lastRequestUnixMs: UInt64?

    public init(
        windowSeconds: UInt64,
        completedRequests: UInt64,
        failedRequests: UInt64,
        recentCompletedRequests: Int,
        latencyMsP50: Double? = nil,
        inputTokensPerSecond: Double? = nil,
        questionsPerSecond: Double? = nil,
        lastRequestUnixMs: UInt64? = nil
    ) {
        self.windowSeconds = windowSeconds
        self.completedRequests = completedRequests
        self.failedRequests = failedRequests
        self.recentCompletedRequests = recentCompletedRequests
        self.latencyMsP50 = latencyMsP50
        self.inputTokensPerSecond = inputTokensPerSecond
        self.questionsPerSecond = questionsPerSecond
        self.lastRequestUnixMs = lastRequestUnixMs
    }

    enum CodingKeys: String, CodingKey {
        case windowSeconds = "window_seconds"
        case completedRequests = "completed_requests"
        case failedRequests = "failed_requests"
        case recentCompletedRequests = "recent_completed_requests"
        case latencyMsP50 = "latency_ms_p50"
        case inputTokensPerSecond = "input_tokens_per_second"
        case questionsPerSecond = "questions_per_second"
        case lastRequestUnixMs = "last_request_unix_ms"
    }
}

public struct BackendEmbeddingMetrics: Codable, Equatable, Sendable {
    public var windowSeconds: UInt64
    public var completedRequests: UInt64
    public var failedRequests: UInt64
    public var recentCompletedRequests: Int
    public var latencyMsP50: Double?
    public var inputTokensPerSecond: Double?
    public var vectorsPerSecond: Double?
    public var lastRequestUnixMs: UInt64?

    public init(
        windowSeconds: UInt64,
        completedRequests: UInt64,
        failedRequests: UInt64,
        recentCompletedRequests: Int,
        latencyMsP50: Double? = nil,
        inputTokensPerSecond: Double? = nil,
        vectorsPerSecond: Double? = nil,
        lastRequestUnixMs: UInt64? = nil
    ) {
        self.windowSeconds = windowSeconds
        self.completedRequests = completedRequests
        self.failedRequests = failedRequests
        self.recentCompletedRequests = recentCompletedRequests
        self.latencyMsP50 = latencyMsP50
        self.inputTokensPerSecond = inputTokensPerSecond
        self.vectorsPerSecond = vectorsPerSecond
        self.lastRequestUnixMs = lastRequestUnixMs
    }

    enum CodingKeys: String, CodingKey {
        case windowSeconds = "window_seconds"
        case completedRequests = "completed_requests"
        case failedRequests = "failed_requests"
        case recentCompletedRequests = "recent_completed_requests"
        case latencyMsP50 = "latency_ms_p50"
        case inputTokensPerSecond = "input_tokens_per_second"
        case vectorsPerSecond = "vectors_per_second"
        case lastRequestUnixMs = "last_request_unix_ms"
    }
}

public struct BackendModelReasoning: Codable, Equatable, Sendable {
    public var nativeEfforts: [String]

    public init(nativeEfforts: [String]) {
        self.nativeEfforts = nativeEfforts
    }

    enum CodingKeys: String, CodingKey {
        case nativeEfforts = "native_efforts"
    }
}

public struct BackendLoadedModelInfo: Codable, Equatable, Sendable {
    public var paging: BackendPagingInfo? = nil
    public var ane: HealthzSnapshot.AneModelInfo? = nil
    public var decision: BackendDecisionSettings?
    public var decisionMetrics: BackendDecisionMetrics?
    public var embeddingMetrics: BackendEmbeddingMetrics?
    public var id: String
    public var model: String
    public var path: String
    public var architecture: String
    public var isDefault: Bool
    public var maxPositionEmbeddings: Int
    public var pinned: Bool
    public var mtpEnabled: Bool
    /// The path and draft count describe the saved request, even when
    /// memory allowed only a plain engine for this load.
    public var mtpDisabledForMemory: Bool = false
    public var mtpModelDir: String?
    public var mtpDraftTokens: Int?
    public var dflash2: HealthzSnapshot.DFlash2Info?
    public var dflash2DraftModel: String?
    public var promptLookup: BackendPromptLookupConfig?
    public var capabilities: BackendModelCapabilities
    public var runtimeState: String
    public var scheduler: String?
    public var activeRequests: Int
    public var queuedRequests: Int
    public var queueCapacity: Int
    public var usage: BackendModelRuntimeUsage
    public var activeKvOffload: HealthzSnapshot.ActiveKvOffloadInfo?
    public var reasoning: BackendModelReasoning?
    /// `default` or `profile`: the scheduler configuration in effect. Absent
    /// from older backends and for runtimes without a causal scheduler.
    public var schedulerProfile: String?
    /// How the model holds its n-gram table, for a model that has one.
    public var ngramTable: BackendNgramTableReport? = nil
    public var kvPrecision: BackendKvPrecisionReport? = nil

    public init(
        id: String,
        ane: HealthzSnapshot.AneModelInfo? = nil,
        paging: BackendPagingInfo? = nil,
        decision: BackendDecisionSettings? = nil,
        decisionMetrics: BackendDecisionMetrics? = nil,
        embeddingMetrics: BackendEmbeddingMetrics? = nil,
        model: String,
        path: String,
        architecture: String,
        isDefault: Bool,
        maxPositionEmbeddings: Int,
        pinned: Bool = false,
        mtpEnabled: Bool = false,
        mtpModelDir: String? = nil,
        mtpDraftTokens: Int? = nil,
        dflash2: HealthzSnapshot.DFlash2Info? = nil,
        dflash2DraftModel: String? = nil,
        promptLookup: BackendPromptLookupConfig? = nil,
        capabilities: BackendModelCapabilities = BackendModelCapabilities(
            runtimeKind: "causal",
            supportsStreaming: true,
            supportsVision: false,
            supportsMtp: false,
            supportsPromptLookup: true,
            supportsSpeculativeDecoding: false,
            supportsKvCache: true,
            supportedSamplingParameters: [
                "max_tokens", "temperature", "top_p", "top_k", "repetition_penalty", "seed",
            ]
        ),
        runtimeState: String = "loaded",
        scheduler: String? = nil,
        activeRequests: Int = 0,
        queuedRequests: Int = 0,
        queueCapacity: Int = 0,
        usage: BackendModelRuntimeUsage = BackendModelRuntimeUsage(),
        activeKvOffload: HealthzSnapshot.ActiveKvOffloadInfo? = nil,
        reasoning: BackendModelReasoning? = nil,
        schedulerProfile: String? = nil
    ) {
        self.decision = decision
        self.decisionMetrics = decisionMetrics
        self.embeddingMetrics = embeddingMetrics
        self.paging = paging
        self.ane = ane
        self.id = id
        self.model = model
        self.path = path
        self.architecture = architecture
        self.isDefault = isDefault
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.pinned = pinned
        self.mtpEnabled = mtpEnabled
        self.mtpModelDir = mtpModelDir
        self.mtpDraftTokens = mtpDraftTokens
        self.dflash2 = dflash2
        self.dflash2DraftModel = dflash2DraftModel
        self.promptLookup = promptLookup
        self.capabilities = capabilities
        self.runtimeState = runtimeState
        self.scheduler = scheduler
        self.activeRequests = activeRequests
        self.queuedRequests = queuedRequests
        self.queueCapacity = queueCapacity
        self.usage = usage
        self.activeKvOffload = activeKvOffload
        self.reasoning = reasoning
        self.schedulerProfile = schedulerProfile
    }

    enum CodingKeys: String, CodingKey {
        case paging
        case ane
        case decision
        case decisionMetrics = "decision_metrics"
        case embeddingMetrics = "embedding_metrics"
        case id
        case model
        case path
        case architecture
        case isDefault = "default"
        case maxPositionEmbeddings = "max_position_embeddings"
        case pinned
        case mtpEnabled = "mtp_enabled"
        case mtpDisabledForMemory = "mtp_disabled_for_memory"
        case mtpModelDir = "mtp_model_dir"
        case mtpDraftTokens = "mtp_draft_tokens"
        case dflash2
        case dflash2DraftModel = "dflash2_draft_model"
        case promptLookup = "prompt_lookup"
        case runtimeKind = "runtime_kind"
        case supportsStreaming = "supports_streaming"
        case supportsVision = "supports_vision"
        case supportsAudio = "supports_audio"
        case supportsMtp = "supports_mtp"
        case supportsPromptLookup = "supports_prompt_lookup"
        case supportsSpeculativeDecoding = "supports_speculative_decoding"
        case supportsKvCache = "supports_kv_cache"
        case supportedSamplingParameters = "supported_sampling_parameters"
        case runtimeState = "runtime_state"
        case scheduler
        case activeRequests = "active_requests"
        case queuedRequests = "queued_requests"
        case queueCapacity = "queue_capacity"
        case usage
        case activeKvOffload = "active_kv_offload"
        case reasoning
        case schedulerProfile = "scheduler_profile"
        case ngramTable = "ngram_table"
        case kvPrecision = "kv_precision"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.paging = try container.decodeIfPresent(BackendPagingInfo.self, forKey: .paging)
        self.ane = try container.decodeIfPresent(HealthzSnapshot.AneModelInfo.self, forKey: .ane)
        self.decision = try container.decodeIfPresent(BackendDecisionSettings.self, forKey: .decision)
        self.decisionMetrics = try container.decodeIfPresent(
            BackendDecisionMetrics.self,
            forKey: .decisionMetrics
        )
        self.embeddingMetrics = try container.decodeIfPresent(
            BackendEmbeddingMetrics.self,
            forKey: .embeddingMetrics
        )
        self.id = try container.decode(String.self, forKey: .id)
        self.model = try container.decode(String.self, forKey: .model)
        self.path = try container.decode(String.self, forKey: .path)
        self.architecture = try container.decode(String.self, forKey: .architecture)
        self.isDefault = try container.decode(Bool.self, forKey: .isDefault)
        self.maxPositionEmbeddings = try container.decode(Int.self, forKey: .maxPositionEmbeddings)
        self.pinned = try container.decodeIfPresent(Bool.self, forKey: .pinned) ?? false
        self.mtpDisabledForMemory = try container.decodeIfPresent(Bool.self, forKey: .mtpDisabledForMemory) ?? false
        self.mtpEnabled = try container.decodeIfPresent(Bool.self, forKey: .mtpEnabled) ?? false
        self.mtpModelDir = try container.decodeIfPresent(String.self, forKey: .mtpModelDir)
        self.mtpDraftTokens = try container.decodeIfPresent(Int.self, forKey: .mtpDraftTokens)
        self.dflash2 = try container.decodeIfPresent(
            HealthzSnapshot.DFlash2Info.self,
            forKey: .dflash2
        )
        self.dflash2DraftModel = try container.decodeIfPresent(
            String.self,
            forKey: .dflash2DraftModel
        )
        self.promptLookup = try container.decodeIfPresent(
            BackendPromptLookupConfig.self,
            forKey: .promptLookup
        )
        self.capabilities = BackendModelCapabilities(
            runtimeKind: try container.decode(String.self, forKey: .runtimeKind),
            supportsStreaming: try container.decode(Bool.self, forKey: .supportsStreaming),
            supportsVision: try container.decode(Bool.self, forKey: .supportsVision),
            supportsAudio: try container.decodeIfPresent(Bool.self, forKey: .supportsAudio) ?? false,
            supportsMtp: try container.decode(Bool.self, forKey: .supportsMtp),
            supportsPromptLookup: try container.decode(Bool.self, forKey: .supportsPromptLookup),
            supportsSpeculativeDecoding: try container.decode(
                Bool.self,
                forKey: .supportsSpeculativeDecoding
            ),
            supportsKvCache: try container.decode(Bool.self, forKey: .supportsKvCache),
            supportedSamplingParameters: try container.decode(
                [String].self,
                forKey: .supportedSamplingParameters
            )
        )
        self.runtimeState = try container.decode(String.self, forKey: .runtimeState)
        self.scheduler = try container.decodeIfPresent(String.self, forKey: .scheduler)
        self.activeRequests = try container.decode(Int.self, forKey: .activeRequests)
        self.queuedRequests = try container.decode(Int.self, forKey: .queuedRequests)
        self.queueCapacity = try container.decode(Int.self, forKey: .queueCapacity)
        self.usage = try container.decode(BackendModelRuntimeUsage.self, forKey: .usage)
        self.activeKvOffload = try container.decodeIfPresent(
            HealthzSnapshot.ActiveKvOffloadInfo.self,
            forKey: .activeKvOffload
        )
        self.reasoning = try container.decodeIfPresent(BackendModelReasoning.self, forKey: .reasoning)
        self.schedulerProfile = try container.decodeIfPresent(String.self, forKey: .schedulerProfile)
        self.ngramTable = try container.decodeIfPresent(BackendNgramTableReport.self, forKey: .ngramTable)
        self.kvPrecision = try container.decodeIfPresent(BackendKvPrecisionReport.self, forKey: .kvPrecision)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(paging, forKey: .paging)
        try container.encodeIfPresent(ane, forKey: .ane)
        try container.encodeIfPresent(decision, forKey: .decision)
        try container.encodeIfPresent(decisionMetrics, forKey: .decisionMetrics)
        try container.encodeIfPresent(embeddingMetrics, forKey: .embeddingMetrics)
        try container.encode(id, forKey: .id)
        try container.encode(model, forKey: .model)
        try container.encode(path, forKey: .path)
        try container.encode(architecture, forKey: .architecture)
        try container.encode(isDefault, forKey: .isDefault)
        try container.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try container.encode(pinned, forKey: .pinned)
        try container.encode(mtpEnabled, forKey: .mtpEnabled)
        if mtpDisabledForMemory { try container.encode(true, forKey: .mtpDisabledForMemory) }
        try container.encodeIfPresent(mtpModelDir, forKey: .mtpModelDir)
        try container.encodeIfPresent(mtpDraftTokens, forKey: .mtpDraftTokens)
        try container.encodeIfPresent(dflash2, forKey: .dflash2)
        try container.encodeIfPresent(dflash2DraftModel, forKey: .dflash2DraftModel)
        try container.encodeIfPresent(promptLookup, forKey: .promptLookup)
        try container.encode(capabilities.runtimeKind, forKey: .runtimeKind)
        try container.encode(capabilities.supportsStreaming, forKey: .supportsStreaming)
        try container.encode(capabilities.supportsVision, forKey: .supportsVision)
        try container.encode(capabilities.supportsAudio, forKey: .supportsAudio)
        try container.encode(capabilities.supportsMtp, forKey: .supportsMtp)
        try container.encode(capabilities.supportsPromptLookup, forKey: .supportsPromptLookup)
        try container.encode(
            capabilities.supportsSpeculativeDecoding,
            forKey: .supportsSpeculativeDecoding
        )
        try container.encode(capabilities.supportsKvCache, forKey: .supportsKvCache)
        try container.encode(
            capabilities.supportedSamplingParameters,
            forKey: .supportedSamplingParameters
        )
        try container.encode(runtimeState, forKey: .runtimeState)
        try container.encodeIfPresent(scheduler, forKey: .scheduler)
        try container.encode(activeRequests, forKey: .activeRequests)
        try container.encode(queuedRequests, forKey: .queuedRequests)
        try container.encode(queueCapacity, forKey: .queueCapacity)
        try container.encode(usage, forKey: .usage)
        try container.encodeIfPresent(activeKvOffload, forKey: .activeKvOffload)
        try container.encodeIfPresent(reasoning, forKey: .reasoning)
        try container.encodeIfPresent(schedulerProfile, forKey: .schedulerProfile)
        try container.encodeIfPresent(ngramTable, forKey: .ngramTable)
        try container.encodeIfPresent(kvPrecision, forKey: .kvPrecision)
    }
}
