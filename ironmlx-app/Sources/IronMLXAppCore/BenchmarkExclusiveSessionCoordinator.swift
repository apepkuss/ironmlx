import Foundation

public typealias BenchmarkModelPathValidator =
    @Sendable (_ modelID: String, _ modelPath: String) async throws -> String

public actor BenchmarkExclusiveSessionCoordinator {
    private var session: BenchmarkExclusiveSession?

    public init() {}

    public func preflight(
        client: BackendModelManaging,
        targetModel: String
    ) async throws -> BenchmarkExclusivePreflightResult {
        let health = try await client.fetchHealthz()
        try ensureIdle(health)

        let loadedModels = try await client.fetchLoadedModels()
        try ensureNoDFlash2(loadedModels)
        let nonTargetModels = loadedModels
            .filter { !$0.pinned && !matches(model: $0, targetModel: targetModel) }
            .map(\.id)
            .sorted()
        let loadedIDs = loadedModels.map(\.id).sorted()

        return BenchmarkExclusivePreflightResult(
            success: true,
            targetModel: targetModel,
            activeRequests: health.scheduler.bActive,
            queuedRequests: health.scheduler.bQueued,
            loadedModels: loadedIDs,
            defaultModel: loadedModels.first(where: \.isDefault)?.id,
            nonTargetModels: nonTargetModels,
            willUnloadCount: nonTargetModels.count
        )
    }

    public func prepare(
        client: BackendModelManaging,
        targetModel: String,
        targetModelPath: String,
        targetNgramTable: String? = nil,
        targetKvPrecision: String? = nil,
        validateModelPath: BenchmarkModelPathValidator? = nil,
        audioResources: (@Sendable (String) throws -> BackendAudioResources?)? = nil,
        loadActivity: ModelLoadActivityCenter? = nil
    ) async throws -> BenchmarkExclusivePrepareResult {
        guard session == nil else {
            throw BenchmarkExclusiveSessionError.alreadyRunning
        }

        let health = try await client.fetchHealthz()
        try ensureIdle(health)

        let loadedModels = try await client.fetchLoadedModels()
        try ensureNoDFlash2(loadedModels)
        let validatedTargetPath = try await validateModelPath?(targetModel, targetModelPath)
            ?? targetModelPath
        let targetWasPinned = loadedModels.first {
            matches(model: $0, targetModel: targetModel, targetModelPath: validatedTargetPath)
        }?.pinned ?? false
        let targetPromptLookup = loadedModels.first {
            matches(model: $0, targetModel: targetModel, targetModelPath: validatedTargetPath)
        }?.promptLookup
        let snapshot = BenchmarkExclusiveSession(
            targetModel: targetModel,
            targetModelPath: validatedTargetPath,
            loadedModels: try loadedModels.map { BenchmarkLoadedModelSnapshot($0, audio: try audioResources?($0.id)) },
            defaultModel: loadedModels.first(where: \.isDefault)?.id
        )
        session = snapshot

        let nonTargetModels = loadedModels
            .filter {
                !$0.pinned
                    && !matches(
                        model: $0,
                        targetModel: targetModel,
                        targetModelPath: validatedTargetPath
                    )
            }
            .sorted { $0.id < $1.id }
        var unloaded: [String] = []

        do {
            for model in nonTargetModels {
                _ = try await client.unloadModel(model: model.id, modelDir: model.path)
                loadActivity?.forgetRegistration(of: model.id)
                unloaded.append(model.id)
            }

            _ = try await Self.loadModel(
                client: client,
                loadActivity: loadActivity,
                model: targetModel,
                modelDir: validatedTargetPath,
                setDefault: true,
                pinned: targetWasPinned,
                promptLookup: targetPromptLookup,
                ngramTable: targetNgramTable,
                kvPrecision: targetKvPrecision,
                audio: try audioResources?(targetModel),
                decision: nil
            )
            _ = try await client.setDefaultModel(targetModel)

            return BenchmarkExclusivePrepareResult(
                success: true,
                targetModel: targetModel,
                unloadedModels: unloaded
            )
        } catch {
            _ = try? await restoreFromSession(
                snapshot,
                client: client,
                validateModelPath: validateModelPath,
                loadActivity: loadActivity
            )
            session = nil
            throw error
        }
    }

    /// Through the center when the App passes one, so the load shows its
    /// progress and does not depend on one long HTTP request.
    private static func loadModel(
        client: BackendModelManaging,
        loadActivity: ModelLoadActivityCenter?,
        model: String,
        modelDir: String,
        setDefault: Bool,
        pinned: Bool,
        promptLookup: BackendPromptLookupConfig?,
        ngramTable: String?,
        kvPrecision: String?,
        audio: BackendAudioResources?,
        decision: BackendDecisionSettings?
    ) async throws -> BackendModelAdminResponse {
        guard let loadActivity else {
            return try await client.loadModel(
                model: model,
                modelDir: modelDir,
                setDefault: setDefault,
                maxCacheCap: nil,
                pinned: pinned,
                promptLookup: promptLookup,
                ngramTable: ngramTable,
                kvPrecision: kvPrecision,
                audio: audio,
                decision: decision
            )
        }
        return try await LoadTrackingModelManager(base: client, loadActivity: loadActivity, origin: .benchmark)
            .loadModel(
                model: model,
                modelDir: modelDir,
                setDefault: setDefault,
                maxCacheCap: nil,
                pinned: pinned,
                promptLookup: promptLookup,
                ngramTable: ngramTable,
                kvPrecision: kvPrecision,
                audio: audio,
                decision: decision
            )
    }

    public func canRunBenchmark(targetModel: String) -> Bool {
        session?.targetModel == targetModel
    }

    public func restore(
        client: BackendModelManaging,
        validateModelPath: BenchmarkModelPathValidator? = nil,
        loadActivity: ModelLoadActivityCenter? = nil
    ) async throws -> BenchmarkExclusiveRestoreResult {
        guard let activeSession = session else {
            return BenchmarkExclusiveRestoreResult(
                success: true,
                status: "not_active",
                restoredModels: [],
                unloadedModels: [],
                defaultModel: nil,
                warnings: []
            )
        }

        defer { session = nil }
        let result = try await restoreFromSession(
            activeSession,
            client: client,
            validateModelPath: validateModelPath,
            loadActivity: loadActivity
        )
        return result
    }

    private func restoreFromSession(
        _ activeSession: BenchmarkExclusiveSession,
        client: BackendModelManaging,
        validateModelPath: BenchmarkModelPathValidator?,
        loadActivity: ModelLoadActivityCenter?
    ) async throws -> BenchmarkExclusiveRestoreResult {
        let snapshotByID = Dictionary(uniqueKeysWithValues: activeSession.loadedModels.map { ($0.id, $0) })
        var currentByID = Dictionary(uniqueKeysWithValues: (try await client.fetchLoadedModels()).map { ($0.id, $0) })
        var unloaded: [String] = []
        var restored: [String] = []
        var warnings: [String] = []

        for model in currentByID.values.sorted(by: { $0.id < $1.id }) where snapshotByID[model.id] == nil && !model.pinned {
            do {
                _ = try await client.unloadModel(model: model.id, modelDir: model.path)
                loadActivity?.forgetRegistration(of: model.id)
                unloaded.append(model.id)
                currentByID.removeValue(forKey: model.id)
            } catch {
                warnings.append("Failed to unload \(model.id): \(error.localizedDescription)")
            }
        }

        for model in activeSession.loadedModels.sorted(by: { $0.id < $1.id }) where currentByID[model.id] == nil {
            do {
                let modelPath = try await validateModelPath?(model.id, model.path) ?? model.path
                _ = try await Self.loadModel(
                    client: client,
                    loadActivity: loadActivity,
                    model: model.id,
                    modelDir: modelPath,
                    setDefault: false,
                    pinned: model.pinned,
                    promptLookup: model.promptLookup,
                    ngramTable: model.ngramTable,
                    kvPrecision: model.kvPrecision,
                    audio: model.audio,
                    decision: model.decision
                )
                restored.append(model.id)
                currentByID[model.id] = model.backendInfo(isDefault: false)
            } catch {
                warnings.append("Failed to restore \(model.id): \(error.localizedDescription)")
            }
        }

        if let defaultModel = activeSession.defaultModel {
            do {
                _ = try await client.setDefaultModel(defaultModel)
            } catch {
                warnings.append("Failed to restore default model \(defaultModel): \(error.localizedDescription)")
            }
        }

        return BenchmarkExclusiveRestoreResult(
            success: warnings.isEmpty,
            status: warnings.isEmpty ? "restored" : "restored_with_warnings",
            restoredModels: restored,
            unloadedModels: unloaded,
            defaultModel: activeSession.defaultModel,
            warnings: warnings
        )
    }

    /// The DFlash2 model cannot be unloaded or reloaded in place, so a session
    /// is refused before it unloads the models beside it.
    private func ensureNoDFlash2(_ models: [BackendLoadedModelInfo]) throws {
        if models.contains(where: { $0.dflash2?.enabled == true }) {
            throw BenchmarkExclusiveSessionError.dflash2Running
        }
    }

    private func ensureIdle(_ health: HealthzSnapshot) throws {
        let active = health.scheduler.bActive
        let queued = health.scheduler.bQueued
        if active > 0 || queued > 0 {
            throw BenchmarkExclusiveSessionError.activeRequests(active: active, queued: queued)
        }
    }

    private func matches(
        model: BackendLoadedModelInfo,
        targetModel: String,
        targetModelPath: String? = nil
    ) -> Bool {
        model.id == targetModel
            || model.model == targetModel
            || targetModelPath.map { model.path == $0 } == true
    }
}

public struct BenchmarkExclusivePreflightResult: Codable, Equatable, Sendable {
    public var success: Bool
    public var targetModel: String
    public var activeRequests: Int
    public var queuedRequests: Int
    public var loadedModels: [String]
    public var defaultModel: String?
    public var nonTargetModels: [String]
    public var willUnloadCount: Int

    enum CodingKeys: String, CodingKey {
        case success
        case targetModel = "target_model"
        case activeRequests = "active_requests"
        case queuedRequests = "queued_requests"
        case loadedModels = "loaded_models"
        case defaultModel = "default_model"
        case nonTargetModels = "non_target_models"
        case willUnloadCount = "will_unload_count"
    }
}

public struct BenchmarkExclusivePrepareResult: Codable, Equatable, Sendable {
    public var success: Bool
    public var targetModel: String
    public var unloadedModels: [String]

    enum CodingKeys: String, CodingKey {
        case success
        case targetModel = "target_model"
        case unloadedModels = "unloaded_models"
    }
}

public struct BenchmarkExclusiveRestoreResult: Codable, Equatable, Sendable {
    public var success: Bool
    public var status: String
    public var restoredModels: [String]
    public var unloadedModels: [String]
    public var defaultModel: String?
    public var warnings: [String]

    enum CodingKeys: String, CodingKey {
        case success
        case status
        case restoredModels = "restored_models"
        case unloadedModels = "unloaded_models"
        case defaultModel = "default_model"
        case warnings
    }
}

public enum BenchmarkExclusiveSessionError: LocalizedError, Equatable, Sendable {
    case activeRequests(active: Int, queued: Int)
    case alreadyRunning
    case dflash2Running
    case notPrepared

    public var errorDescription: String? {
        switch self {
        case .activeRequests(let active, let queued):
            return "Benchmark cannot start while requests are running or queued. Active: \(active), queued: \(queued)."
        case .alreadyRunning:
            return "A benchmark session is already running."
        case .dflash2Running:
            return "Unload the current DFlash2 model before running a benchmark."
        case .notPrepared:
            return "Benchmark exclusive session has not been prepared."
        }
    }

    public var code: String {
        switch self {
        case .activeRequests:
            return "benchmark_active_requests"
        case .alreadyRunning:
            return "benchmark_already_running"
        case .dflash2Running:
            return "dflash2_unload_required"
        case .notPrepared:
            return "benchmark_not_prepared"
        }
    }
}

private struct BenchmarkExclusiveSession: Equatable, Sendable {
    var targetModel: String
    var targetModelPath: String
    var loadedModels: [BenchmarkLoadedModelSnapshot]
    var defaultModel: String?
}

private struct BenchmarkLoadedModelSnapshot: Equatable, Sendable {
    var id: String
    var model: String
    var path: String
    var architecture: String
    var isDefault: Bool
    var pinned: Bool
    var maxPositionEmbeddings: Int
    var promptLookup: BackendPromptLookupConfig?
    /// The n-gram table mode the model was loaded with, so a restore asks
    /// for the same mode instead of the default.
    var ngramTable: String?
    var kvPrecision: String?

    var decision: BackendDecisionSettings?
    var audio: BackendAudioResources?

    init(_ model: BackendLoadedModelInfo, audio: BackendAudioResources? = nil) {
        self.audio = audio
        self.decision = model.decision
        self.id = model.id
        self.model = model.model
        self.path = model.path
        self.architecture = model.architecture
        self.isDefault = model.isDefault
        self.pinned = model.pinned
        self.maxPositionEmbeddings = model.maxPositionEmbeddings
        self.promptLookup = model.promptLookup
        self.ngramTable = model.ngramTable?.requested
        self.kvPrecision = model.kvPrecision?.requested
    }

    func backendInfo(isDefault: Bool) -> BackendLoadedModelInfo {
        BackendLoadedModelInfo(
            id: id,
            model: model,
            path: path,
            architecture: architecture,
            isDefault: isDefault,
            maxPositionEmbeddings: maxPositionEmbeddings,
            pinned: pinned,
            promptLookup: promptLookup
        )
    }
}
