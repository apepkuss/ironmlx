import Foundation

public struct ModelParameters: Codable, Equatable, Sendable {
    public var asr: BackendASRSettings?
    public var decision: BackendDecisionSettings?
    public var audioExecution: BackendAudioExecutionSettings?
    public var modelID: String
    public var alias: String?
    public var modelType: String?
    public var contextSize: String?
    /// Historical name: the runtime KV cache cap, not response output tokens.
    public var maxTokens: String?
    /// This model's concurrent requests; blank follows the global setting.
    public var maxSequences: String?
    /// Per-model default when Chat Completions or Responses omits its output budget.
    public var maxOutputTokens: String?
    public var temperature: String?
    public var topP: String?
    public var topK: String?
    public var repeatPenalty: String?
    public var mtpEnabled: Bool?
    public var mtpModelID: String?
    public var mtpDraftTokens: String?
    public var dflash2Enabled: Bool?
    public var dflash2ModelID: String?
    public var dflash2BlockSize: String?
    public var dflash2DraftBits: String?
    public var dflash2TensorBatchMaxWidth: String?
    public var promptLookupEnabled: Bool?
    public var promptLookupCrossRequest: Bool?
    /// `resident` or `stream`, for a model whose backend reports an n-gram
    /// table; nil follows the model's own default.
    public var ngramTable: String?
    /// `bf16` or `int8`, for a model whose backend offers a K/V precision
    /// choice; nil follows the model's own default.
    public var kvPrecision: String?

    public init(
        modelID: String,
        asr: BackendASRSettings? = nil,
        decision: BackendDecisionSettings? = nil,
        audioExecution: BackendAudioExecutionSettings? = nil,
        alias: String? = nil,
        modelType: String? = nil,
        contextSize: String? = nil,
        maxTokens: String? = nil,
        maxSequences: String? = nil,
        maxOutputTokens: String? = nil,
        temperature: String? = nil,
        topP: String? = nil,
        topK: String? = nil,
        repeatPenalty: String? = nil,
        mtpEnabled: Bool? = nil,
        mtpModelID: String? = nil,
        mtpDraftTokens: String? = nil,
        dflash2Enabled: Bool? = nil,
        dflash2ModelID: String? = nil,
        dflash2BlockSize: String? = nil,
        dflash2DraftBits: String? = nil,
        dflash2TensorBatchMaxWidth: String? = nil,
        promptLookupEnabled: Bool? = nil,
        promptLookupCrossRequest: Bool? = nil,
        ngramTable: String? = nil,
        kvPrecision: String? = nil
    ) {
        self.modelID = modelID
        self.asr = asr
        self.decision = decision
        self.audioExecution = audioExecution
        self.alias = alias
        self.modelType = modelType
        self.contextSize = contextSize
        self.maxTokens = maxTokens
        self.maxSequences = maxSequences
        self.maxOutputTokens = maxOutputTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.repeatPenalty = repeatPenalty
        self.mtpEnabled = mtpEnabled
        self.mtpModelID = mtpModelID
        self.mtpDraftTokens = mtpDraftTokens
        self.dflash2Enabled = dflash2Enabled
        self.dflash2ModelID = dflash2ModelID
        self.dflash2BlockSize = dflash2BlockSize
        self.dflash2DraftBits = dflash2DraftBits
        self.dflash2TensorBatchMaxWidth = dflash2TensorBatchMaxWidth
        self.promptLookupEnabled = promptLookupEnabled
        self.promptLookupCrossRequest = promptLookupCrossRequest
        self.ngramTable = ngramTable
        self.kvPrecision = kvPrecision
    }

    // Dashboard and legacy configurations use blank strings for no selection.
    // Preserve actual IDs; only canonicalize an absent selection to nil.
    var normalizedModelSelections: ModelParameters {
        var result = self
        if mtpModelID?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == true {
            result.mtpModelID = nil
        }
        if dflash2ModelID?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == true {
            result.dflash2ModelID = nil
        }
        if dflash2BlockSize?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == true {
            result.dflash2BlockSize = nil
        }
        return result
    }

    public var maxCacheCap: Int? {
        guard let value = positiveInt(maxTokens) else {
            return nil
        }
        return value
    }

    /// The concurrency a load sends; `nil` keeps the global `--max-sequences`.
    public var maxSequencesValue: Int? {
        positiveInt(maxSequences)
    }

    public var defaultMaxOutputTokens: Int? {
        positiveInt(maxOutputTokens)
    }

    public var samplingDefaults: BackendSamplingDefaults {
        BackendSamplingDefaults(
            defaultMaxOutputTokens: defaultMaxOutputTokens,
            temperature: nonNegativeDouble(temperature),
            topP: probability(topP),
            topK: positiveInt(topK),
            repetitionPenalty: positiveDouble(repeatPenalty)
        )
    }

    public var mtpDraftTokensValue: Int? {
        positiveInt(mtpDraftTokens)
    }

    public var dflash2BlockSizeValue: Int? {
        positiveInt(dflash2BlockSize)
    }

    public var dflash2DraftBitsValue: Int {
        dflash2DraftBitsExplicitValue ?? 4
    }

    /// Draft precision chosen explicitly by the user, or nil for the
    /// target's default.
    public var dflash2DraftBitsExplicitValue: Int? {
        Int(dflash2DraftBits?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "")
    }

    public var dflash2TensorBatchMaxWidthValue: Int? {
        positiveInt(dflash2TensorBatchMaxWidth)
    }

    /// The n-gram table mode a load sends; nil keeps the model's default.
    public var ngramTableValue: String? {
        let value = ngramTable?.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.flatMap { Self.ngramTableModes.contains($0) ? $0 : nil }
    }

    static let ngramTableModes: Set<String> = ["resident", "stream"]

    /// The K/V precision a load sends; nil keeps the model's default.
    public var kvPrecisionValue: String? {
        let value = kvPrecision?.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.flatMap { Self.kvPrecisionModes.contains($0) ? $0 : nil }
    }

    static let kvPrecisionModes: Set<String> = ["bf16", "int8"]

    public var promptLookupConfig: BackendPromptLookupConfig? {
        guard promptLookupEnabled == true else {
            return nil
        }
        return BackendPromptLookupConfig(
            crossRequest: promptLookupCrossRequest == true
        )
    }

    enum CodingKeys: String, CodingKey {
        case asr
        case decision
        case audioExecution = "audio_execution"
        case modelID = "model_id"
        case alias
        case modelType = "model_type"
        case contextSize = "context_size"
        case maxTokens = "max_tokens"
        case maxSequences = "max_sequences"
        case maxOutputTokens = "max_output_tokens"
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case repeatPenalty = "repeat_penalty"
        case mtpEnabled = "mtp_enabled"
        case mtpModelID = "mtp_model_id"
        case mtpDraftTokens = "mtp_draft_tokens"
        case dflash2Enabled = "dflash2_enabled"
        case dflash2ModelID = "dflash2_model_id"
        case dflash2BlockSize = "dflash2_block_size"
        case dflash2DraftBits = "dflash2_draft_bits"
        case dflash2TensorBatchMaxWidth = "dflash2_tensor_batch_max_width"
        case promptLookupEnabled = "prompt_lookup_enabled"
        case promptLookupCrossRequest = "prompt_lookup_cross_request"
        case ngramTable = "ngram_table"
        case kvPrecision = "kv_precision"
    }

    private func positiveInt(_ value: String?) -> Int? {
        guard let value else {
            return nil
        }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let parsed = Int(trimmed), parsed > 0 else {
            return nil
        }
        return parsed
    }

    private func nonNegativeDouble(_ value: String?) -> Double? {
        guard let value,
              let parsed = Double(value.trimmingCharacters(in: .whitespacesAndNewlines)),
              parsed.isFinite, parsed >= 0 else {
            return nil
        }
        return parsed
    }

    private func positiveDouble(_ value: String?) -> Double? {
        guard let value else {
            return nil
        }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let parsed = Double(trimmed), parsed > 0 else {
            return nil
        }
        return parsed
    }

    private func probability(_ value: String?) -> Double? {
        guard let parsed = positiveDouble(value), parsed <= 1 else {
            return nil
        }
        return parsed
    }
}

private struct ModelParameterEnvelope: Codable, Equatable {
    let schemaVersion: Int
    let models: [String: ModelParameters]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case models
    }
}

public final class ModelParameterStore: @unchecked Sendable {
    public static let shared = ModelParameterStore()
    public static let currentSchemaVersion = 1

    public let url: URL
    private let fileManager: FileManager
    private let recoveryState = ConfigurationRecoveryState()
    private let coordinator: ConfigurationFileCoordinator

    public var recoveryIssue: ConfigurationRecoveryIssue? {
        recoveryState.issue
    }

    public init(
        url: URL = ModelParameterStore.defaultURL(),
        fileManager: FileManager = .default
    ) {
        self.url = url
        self.fileManager = fileManager
        self.coordinator = ConfigurationFileCoordinator(activeURL: url, fileManager: fileManager)
    }

    public func loadAll() throws -> [String: ModelParameters] {
        try coordinator.withLock {
            do {
                try coordinator.recoverInterruptedTransactionIfNeeded()
                guard fileManager.fileExists(atPath: url.path) else {
                    let data = try encodedV1([:])
                    try coordinator.commitActiveAndLKG(data)
                    recoveryState.clear()
                    return [:]
                }
                let data = try Data(contentsOf: url)
                let object = try ConfigurationJSON.object(from: data)
                if let version = try ConfigurationJSON.schemaVersion(in: object) {
                    let models = try decodeVersioned(data, object: object, version: version)
                    try refreshLKGIfNeeded(data)
                    recoveryState.clear()
                    return models
                }
                return try migrateV0(data, object: object)
            } catch let error as ConfigurationPersistenceError {
                switch error {
                case let .unsupportedSchemaVersion(found, supported):
                    recordIssue(
                        reason: .unsupportedVersion(found: found, supported: supported),
                        error: error,
                        preservedURL: nil,
                        preservationError: nil
                    )
                default:
                    recordCorruption(data: try? Data(contentsOf: url), error: error)
                }
                throw error
            } catch {
                recordCorruption(data: try? Data(contentsOf: url), error: error)
                throw error
            }
        }
    }

    public func parameters(for modelID: String) -> ModelParameters? {
        let key = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else {
            return nil
        }
        return try? loadAll()[key]
    }

    public func save(_ parameters: ModelParameters) throws {
        let parameters = parameters.normalizedModelSelections
        try coordinator.withLock {
            try assertWritable()
            let key = parameters.modelID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else {
                return
            }
            try validate(parameters, key: key)
            var all = try loadAll()
            try assertWritable()
            all[key] = parameters
            try commit(all)
        }
    }

    public func replaceParameters(
        for modelID: String,
        with parameters: ModelParameters?
    ) throws {
        try coordinator.withLock {
            try assertWritable()
            let key = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else {
                return
            }
            var all = try loadAll()
            try assertWritable()
            if let parameters = parameters?.normalizedModelSelections {
                try validate(parameters, key: key)
                all[key] = parameters
            } else {
                all.removeValue(forKey: key)
            }
            try commit(all)
        }
    }

    public func recordMtpLoadPreference(
        modelID: String,
        enabled: Bool,
        mtpModelID: String?
    ) throws {
        try coordinator.withLock {
            try assertWritable()
            let key = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else {
                return
            }
            var all = try loadAll()
            try assertWritable()
            var parameters = all[key] ?? ModelParameters(modelID: key)
            parameters.mtpEnabled = enabled
            let selectedMtp = mtpModelID?.trimmingCharacters(in: .whitespacesAndNewlines)
            if enabled, let selectedMtp, !selectedMtp.isEmpty {
                parameters.mtpModelID = selectedMtp
            }
            try validate(parameters, key: key)
            all[key] = parameters
            try commit(all)
        }
    }

    public func recordDFlash2LoadPreference(
        modelID: String,
        enabled: Bool,
        dflash2ModelID: String?
    ) throws {
        try coordinator.withLock {
            try assertWritable()
            let key = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else {
                return
            }
            var all = try loadAll()
            try assertWritable()
            var parameters = all[key] ?? ModelParameters(modelID: key)
            parameters.dflash2Enabled = enabled
            let selectedDraft = dflash2ModelID?.trimmingCharacters(in: .whitespacesAndNewlines)
            if enabled, let selectedDraft, !selectedDraft.isEmpty {
                parameters.dflash2ModelID = selectedDraft
            }
            if enabled {
                parameters.mtpEnabled = false
                parameters.promptLookupEnabled = false
                parameters.promptLookupCrossRequest = false
            }
            try validate(parameters, key: key)
            all[key] = parameters
            try commit(all)
        }
    }

    /// A client request can load a model on the ordinary daemon without the App.
    /// Its saved DFlash2 setting must not outlive that: a default model with the
    /// setting reads as the fixed DFlash2 actor and starts as one at next launch.
    @discardableResult
    public func clearDFlash2Setting(forOrdinaryModels models: [BackendLoadedModelInfo]) -> Bool {
        var cleared = false
        for model in models where model.dflash2?.enabled != true
            && parameters(for: model.id)?.dflash2Enabled == true {
            do {
                try recordDFlash2LoadPreference(
                    modelID: model.id,
                    enabled: false,
                    dflash2ModelID: nil
                )
                cleared = true
            } catch {
                IronMLXAppLogger.error(
                    "Failed to clear DFlash2 setting of ordinary model \(model.id): \(error)"
                )
            }
        }
        return cleared
    }

    public func jsonString() -> String {
        let all = (try? loadAll()) ?? [:]
        guard let data = try? JSONEncoder().encode(all),
              let string = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return string
    }

    public func resetAfterCorruption() throws {
        try coordinator.withLock {
            guard let recoveryIssue else {
                return
            }
            guard case .unsupportedVersion = recoveryIssue.reason else {
                guard let preservedURL = recoveryIssue.preservedURL,
                      fileManager.fileExists(atPath: preservedURL.path) else {
                    throw ConfigurationRecoveryResetError.preservedCopyMissing(url)
                }
                try commit([:])
                recoveryState.clear()
                return
            }
            throw ConfigurationRecoveryResetError.unsupportedVersion(url)
        }
    }

    public func restoreFromLKG() throws {
        try coordinator.withLock {
            guard let recoveryIssue else {
                return
            }
            guard case .unsupportedVersion = recoveryIssue.reason else {
                let data = try Data(contentsOf: coordinator.layout.lkgURL)
                _ = try decodeV1(data)
                try coordinator.commitActiveAndLKG(data)
                _ = try decodeV1(Data(contentsOf: url))
                recoveryState.clear()
                return
            }
            throw ConfigurationRecoveryResetError.unsupportedVersion(url)
        }
    }

    private func assertWritable() throws {
        if let issue = recoveryIssue {
            throw ConfigurationRecoveryWriteError.unresolvedIssue(url, issue.dashboardErrorCode)
        }
    }

    private func commit(_ models: [String: ModelParameters]) throws {
        try validate(models)
        let data = try encodedV1(models)
        _ = try decodeV1(data)
        try coordinator.commitActiveAndLKG(data)
        _ = try decodeV1(Data(contentsOf: url))
        recoveryState.clear()
    }

    private func encodedV1(_ models: [String: ModelParameters]) throws -> Data {
        try validate(models)
        return try JSONEncoder.prettyIronMLX.encode(
            ModelParameterEnvelope(schemaVersion: Self.currentSchemaVersion, models: models)
        )
    }

    private func decodeVersioned(
        _ data: Data,
        object: [String: Any],
        version: Int
    ) throws -> [String: ModelParameters] {
        guard version <= Self.currentSchemaVersion else {
            throw ConfigurationPersistenceError.unsupportedSchemaVersion(
                found: version,
                supported: Self.currentSchemaVersion
            )
        }
        guard version == Self.currentSchemaVersion else {
            throw ConfigurationPersistenceError.invalidSchemaVersion
        }
        return try decodeV1(data)
    }

    private func decodeV1(_ data: Data) throws -> [String: ModelParameters] {
        let object = try ConfigurationJSON.object(from: data)
        try ConfigurationJSON.requireKeys(Set(object.keys), allowed: ["schema_version", "models"])
        guard try ConfigurationJSON.schemaVersion(in: object) == Self.currentSchemaVersion else {
            throw ConfigurationPersistenceError.invalidSchemaVersion
        }
        guard let modelsObject = object["models"] as? [String: Any] else {
            throw ConfigurationPersistenceError.invalidValue("models")
        }
        try validateRawModelObjects(modelsObject)
        let envelope = try JSONDecoder().decode(ModelParameterEnvelope.self, from: data)
        let models = envelope.models.mapValues(\.normalizedModelSelections)
        try validate(models)
        return models
    }

    private func migrateV0(_ data: Data, object: [String: Any]) throws -> [String: ModelParameters] {
        var preservedURL: URL?
        do {
            preservedURL = try coordinator.preservePreMigration(data, schemaVersion: 0)
            try validateRawModelObjects(object)
            let models = try JSONDecoder().decode([String: ModelParameters].self, from: data)
                .mapValues(\.normalizedModelSelections)
            try validate(models)
            let candidate = try encodedV1(models)
            _ = try decodeV1(candidate)
            try coordinator.commitActiveAndLKG(candidate)
            let verified = try decodeV1(Data(contentsOf: url))
            recoveryState.clear()
            IronMLXAppLogger.info(
                "event=configuration_migrated kind=model_parameters from_schema=0 to_schema=1 removed_keys="
            )
            return verified
        } catch {
            recordIssue(
                reason: .migrationFailed(from: 0, to: 1),
                error: error,
                preservedURL: preservedURL,
                preservationError: preservedURL == nil ? error.localizedDescription : nil
            )
            throw ModelParameterMigrationRecordedError.underlying(error.localizedDescription)
        }
    }

    private func validateRawModelObjects(_ object: [String: Any]) throws {
        for (key, value) in object {
            guard let model = value as? [String: Any] else {
                throw ConfigurationPersistenceError.invalidValue("models.\(key)")
            }
            try ConfigurationJSON.requireKeys(Set(model.keys), allowed: Self.modelKeys)
            if let asr = model["asr"] as? [String: Any] {
                try ConfigurationJSON.requireKeys(Set(asr.keys), allowed: ["max_audio_duration_seconds", "max_output_tokens"])
            }
        }
    }

    private func validate(_ models: [String: ModelParameters]) throws {
        for (key, parameters) in models {
            try validate(parameters, key: key)
        }
    }

    private func validate(_ parameters: ModelParameters, key: String) throws {
        try parameters.asr?.validate()
        if let decision = parameters.decision { try decision.validate() }
        if let audioExecution = parameters.audioExecution {
            try validateAudioExecution(audioExecution)
        }
        let normalizedKey = key.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedID = parameters.modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedKey.isEmpty, normalizedKey == key, normalizedID == normalizedKey else {
            throw ConfigurationPersistenceError.invalidValue("model_id")
        }
        try validatePositiveInteger(parameters.contextSize, field: "context_size")
        try validatePositiveInteger(parameters.maxTokens, field: "max_tokens")
        try validatePositiveInteger(parameters.maxSequences, field: "max_sequences")
        try validatePositiveInteger(parameters.maxOutputTokens, field: "max_output_tokens")
        try validatePositiveInteger(parameters.topK, field: "top_k")
        try validatePositiveInteger(parameters.mtpDraftTokens, field: "mtp_draft_tokens")
        if let value = nonEmpty(parameters.dflash2BlockSize),
           !(Int(value).map { (2 ... 16).contains($0) } ?? false) {
            throw ConfigurationPersistenceError.invalidValue("dflash2_block_size")
        }
        if let value = nonEmpty(parameters.dflash2DraftBits),
           !(Int(value).map { [0, 4, 8].contains($0) } ?? false) {
            throw ConfigurationPersistenceError.invalidValue("dflash2_draft_bits")
        }
        try validatePositiveInteger(
            parameters.dflash2TensorBatchMaxWidth,
            field: "dflash2_tensor_batch_max_width"
        )
        // Temperature 0 selects greedy decoding.
        if let value = nonEmpty(parameters.temperature),
           !(Double(value).map { $0.isFinite && $0 >= 0 } ?? false) {
            throw ConfigurationPersistenceError.invalidValue("temperature")
        }
        try validatePositiveDouble(parameters.repeatPenalty, field: "repeat_penalty")
        if let value = nonEmpty(parameters.topP),
           !(Double(value).map { $0.isFinite && $0 > 0 && $0 <= 1 } ?? false) {
            throw ConfigurationPersistenceError.invalidValue("top_p")
        }
        if let mtpModelID = parameters.mtpModelID,
           mtpModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ConfigurationPersistenceError.invalidValue("mtp_model_id")
        }
        if let dflash2ModelID = parameters.dflash2ModelID,
           dflash2ModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ConfigurationPersistenceError.invalidValue("dflash2_model_id")
        }
        if let value = nonEmpty(parameters.ngramTable),
           !ModelParameters.ngramTableModes.contains(value) {
            throw ConfigurationPersistenceError.invalidValue("ngram_table")
        }
        if let value = nonEmpty(parameters.kvPrecision),
           !ModelParameters.kvPrecisionModes.contains(value) {
            throw ConfigurationPersistenceError.invalidValue("kv_precision")
        }
        if parameters.dflash2Enabled == true,
           parameters.mtpEnabled == true || parameters.promptLookupEnabled == true {
            throw ConfigurationPersistenceError.invalidValue("dflash2_acceleration_conflict")
        }
    }

    private func validateAudioExecution(_ settings: BackendAudioExecutionSettings) throws {
        let fields: [(String, Int?)] = [
            ("queue_timeout_ms", settings.queueTimeoutMS),
            ("first_audio_timeout_ms", settings.firstAudioTimeoutMS),
            ("execution_timeout_ms", settings.executionTimeoutMS),
            ("slow_consumer_timeout_ms", settings.slowConsumerTimeoutMS),
            ("max_output_frames", settings.maxOutputFrames),
            ("segment_tokens", settings.segmentTokens),
        ]
        for (field, value) in fields where value.map({ $0 <= 0 }) == true {
            throw ConfigurationPersistenceError.invalidValue(field)
        }
    }

    private func validatePositiveInteger(_ value: String?, field: String) throws {
        guard let value = nonEmpty(value) else {
            return
        }
        guard let parsed = Int(value), parsed > 0 else {
            throw ConfigurationPersistenceError.invalidValue(field)
        }
    }

    private func validatePositiveDouble(_ value: String?, field: String) throws {
        guard let value = nonEmpty(value) else {
            return
        }
        guard let parsed = Double(value), parsed.isFinite, parsed > 0 else {
            throw ConfigurationPersistenceError.invalidValue(field)
        }
    }

    private func nonEmpty(_ value: String?) -> String? {
        guard let value else {
            return nil
        }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private func refreshLKGIfNeeded(_ data: Data) throws {
        do {
            if fileManager.fileExists(atPath: coordinator.layout.lkgURL.path) {
                _ = try decodeV1(Data(contentsOf: coordinator.layout.lkgURL))
            }
            try coordinator.refreshLKG(data)
        } catch {
            IronMLXAppLogger.warning("Failed to refresh model parameter LKG: \(error)")
        }
    }

    private func recordCorruption(data: Data?, error: Error) {
        if recoveryState.recordIfNeeded({
            ConfigurationCorruptionPreserver.makeIssue(
                kind: .modelParameters,
                sourceURL: url,
                data: data,
                error: error,
                fileManager: fileManager,
                lkgURL: coordinator.layout.lkgURL,
                lkgErrorDescription: lkgErrorDescription()
            )
        }) {
            IronMLXAppLogger.error(
                "IronMLX model parameters are unreadable and require explicit recovery: \(url.path); \(error)"
            )
        }
    }

    private func recordIssue(
        reason: ConfigurationRecoveryIssue.Reason,
        error: Error,
        preservedURL: URL?,
        preservationError: String?
    ) {
        if recoveryState.recordIfNeeded({
            ConfigurationRecoveryIssue(
                kind: .modelParameters,
                sourceURL: url,
                preservedURL: preservedURL,
                lkgURL: coordinator.layout.lkgURL,
                lkgErrorDescription: lkgErrorDescription(),
                reason: reason,
                errorDescription: error.localizedDescription,
                preservationErrorDescription: preservationError
            )
        }) {
            IronMLXAppLogger.error(
                "IronMLX model parameters require explicit recovery: \(url.path); \(error)"
            )
        }
    }

    private func lkgErrorDescription() -> String? {
        guard fileManager.fileExists(atPath: coordinator.layout.lkgURL.path) else {
            return ConfigurationPersistenceError.lkgUnavailable(coordinator.layout.lkgURL).localizedDescription
        }
        do {
            _ = try decodeV1(Data(contentsOf: coordinator.layout.lkgURL))
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    private static let modelKeys: Set<String> = [
        "asr", "decision", "audio_execution", "model_id", "alias", "model_type", "context_size", "max_tokens",
        "max_sequences", "max_output_tokens", "temperature",
        "top_p", "top_k", "repeat_penalty", "mtp_enabled", "mtp_model_id",
        "mtp_draft_tokens", "dflash2_enabled", "dflash2_model_id", "dflash2_block_size",
        "dflash2_draft_bits", "dflash2_tensor_batch_max_width", "prompt_lookup_enabled",
        "prompt_lookup_cross_request", "ngram_table", "kv_precision",
    ]

    public static func defaultURL() -> URL {
        IronMLXDataRoot.url
            .appendingPathComponent("model_params.json")
    }
}

public enum ConfigurationRecoveryWriteError: LocalizedError, Equatable {
    case unresolvedIssue(URL, String)

    public var errorDescription: String? {
        switch self {
        case let .unresolvedIssue(url, code):
            "Refusing to overwrite unresolved configuration before explicit recovery (\(code)): \(url.path)"
        }
    }
}

private enum ModelParameterMigrationRecordedError: LocalizedError {
    case underlying(String)

    var errorDescription: String? {
        switch self {
        case let .underlying(description):
            description
        }
    }
}

public enum ModelLoadParameters {
    public static let conservativeLongContextCap = 32_768
    /// The backend's KV cap when neither the load nor the launch sets one.
    public static let backendDefaultMaxCacheCap = 32_768

    /// The KV cap a load runs with: the cap the load sends (`maxCacheCap`),
    /// else the launch `--max-cache-cap`, else the context the backend
    /// reports for the registered model (its own choice for this Mac), else
    /// the backend default. Scheduler profile calibration uses it so the
    /// profile matches that load.
    public static func calibrationMaxCacheCap(
        loadCap: Int?,
        launchOptions: BackendLaunchOptions,
        backendContextWindow: Int? = nil
    ) -> Int {
        if let loadCap {
            return loadCap
        }
        if let launchCap = launchOptions.maxCacheCap, launchCap > 0 {
            return launchCap
        }
        if let backendContextWindow, backendContextWindow > 0 {
            return backendContextWindow
        }
        return backendDefaultMaxCacheCap
    }

    /// PromptLookup a model loads with: the explicit choice when given, else
    /// the saved preference. Scheduler profile calibration uses the same
    /// value, so the profile it writes matches the load's runtime context.
    public static func promptLookupConfig(
        saved: ModelParameters?,
        usePromptLookup: Bool? = nil,
        crossRequest: Bool? = nil,
        supportsPromptLookup: Bool = true
    ) -> BackendPromptLookupConfig? {
        guard supportsPromptLookup,
              usePromptLookup ?? saved?.promptLookupEnabled ?? false else {
            return nil
        }
        return BackendPromptLookupConfig(
            crossRequest: crossRequest ?? saved?.promptLookupCrossRequest ?? false
        )
    }

    public static func maxCacheCap(
        for modelReference: String,
        scanner: LocalModelScanner,
        parameterStore: ModelParameterStore,
        activeKvOffloadEnabled: Bool
    ) -> Int? {
        effectiveMaxCacheCap(
            savedMaxCacheCap: parameterStore.parameters(for: modelReference)?.maxCacheCap,
            contextWindow: scanner.maxPositionEmbeddings(for: modelReference),
            activeKvOffloadEnabled: activeKvOffloadEnabled && scanner.supportsActiveKvOffload(for: modelReference)
        )
    }

    public static func effectiveMaxCacheCap(
        savedMaxCacheCap: Int?,
        contextWindow: Int?,
        activeKvOffloadEnabled: Bool
    ) -> Int? {
        if let savedMaxCacheCap {
            return savedMaxCacheCap
        }
        guard let contextWindow else {
            return nil
        }
        return defaultMaxCacheCap(
            contextWindow: contextWindow,
            activeKvOffloadEnabled: activeKvOffloadEnabled
        )
    }

    /// The cap a load sends when none is saved: the whole context with KV
    /// offload, a context shorter than the backend default, else none, so the
    /// backend picks what the model plans for on this Mac.
    public static func defaultMaxCacheCap(
        contextWindow: Int,
        activeKvOffloadEnabled: Bool
    ) -> Int? {
        guard contextWindow > 0 else {
            return nil
        }
        guard !activeKvOffloadEnabled else {
            return contextWindow
        }
        return contextWindow < backendDefaultMaxCacheCap ? contextWindow : nil
    }
}

private extension JSONEncoder {
    static var prettyIronMLX: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return encoder
    }
}
