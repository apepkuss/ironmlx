import Darwin
import Foundation

public struct BackendRecoveryPolicy: Equatable, Sendable {
    public var maximumAutomaticRecoveryAttempts: Int
    public var automaticRecoveryDelay: TimeInterval
    public var stableWindow: TimeInterval
    public var readinessTimeout: TimeInterval
    /// How often a DFlash2 server is asked whether its model files changed.
    public var modelFilesCheckInterval: TimeInterval
    /// How long the files must stay unchanged before the server restarts on them.
    public var modelFilesQuietPeriod: TimeInterval

    /// The ordinary daemon answers health within a second; a DFlash2 launch
    /// loads its target and draft and runs a startup warmup before it opens
    /// HTTP. A launch that exits earlier fails at once instead of waiting.
    public init(
        maximumAutomaticRecoveryAttempts: Int = 1,
        automaticRecoveryDelay: TimeInterval = 1.0,
        stableWindow: TimeInterval = 60.0,
        readinessTimeout: TimeInterval = 300.0,
        modelFilesCheckInterval: TimeInterval = 5.0,
        modelFilesQuietPeriod: TimeInterval = 3.0
    ) {
        self.maximumAutomaticRecoveryAttempts = maximumAutomaticRecoveryAttempts
        self.automaticRecoveryDelay = automaticRecoveryDelay
        self.stableWindow = stableWindow
        self.readinessTimeout = readinessTimeout
        self.modelFilesCheckInterval = modelFilesCheckInterval
        self.modelFilesQuietPeriod = modelFilesQuietPeriod
    }
}

public enum BackendRuntimeEventPhase: String, Codable, Equatable, Sendable {
    case exited
    case recovering
    case recovered
    case failed
    case breaker
}

public struct BackendRuntimeEvent: Codable, Equatable, Sendable {
    public var phase: BackendRuntimeEventPhase
    public var runtimeState: BackendProcessState
    public var incidentID: UUID?
    public var launchID: UUID?
    public var pid: Int32?
    public var terminationStatus: Int32?
    public var terminationReason: String?
    public var recoveryAttempt: Int
    public var recoveredModels: [String]
    public var failedModels: [String]
    public var failures: [BackendModelRecoveryFailure]
    public var errorCode: BackendRuntimeFailureCode?
    public var detail: String
    public var logTail: String?
    public var canRetry: Bool
    public var processHealthy: Bool

    public init(
        phase: BackendRuntimeEventPhase,
        runtimeState: BackendProcessState,
        incidentID: UUID? = nil,
        launchID: UUID? = nil,
        pid: Int32? = nil,
        terminationStatus: Int32? = nil,
        terminationReason: String? = nil,
        recoveryAttempt: Int = 0,
        recoveredModels: [String] = [],
        failedModels: [String] = [],
        failures: [BackendModelRecoveryFailure] = [],
        errorCode: BackendRuntimeFailureCode? = nil,
        detail: String,
        logTail: String? = nil,
        canRetry: Bool,
        processHealthy: Bool
    ) {
        self.phase = phase
        self.runtimeState = runtimeState
        self.incidentID = incidentID
        self.launchID = launchID
        self.pid = pid
        self.terminationStatus = terminationStatus
        self.terminationReason = terminationReason
        self.recoveryAttempt = recoveryAttempt
        self.recoveredModels = recoveredModels
        self.failedModels = failedModels
        self.failures = failures
        self.errorCode = errorCode
        self.detail = detail
        self.logTail = logTail
        self.canRetry = canRetry
        self.processHealthy = processHealthy
    }

    enum CodingKeys: String, CodingKey {
        case phase
        case runtimeState = "runtime_state"
        case incidentID = "incident_id"
        case launchID = "launch_id"
        case pid
        case terminationStatus = "termination_status"
        case terminationReason = "termination_reason"
        case recoveryAttempt = "recovery_attempt"
        case recoveredModels = "recovered_models"
        case failedModels = "failed_models"
        case failures
        case errorCode = "error_code"
        case detail
        case logTail = "log_tail"
        case canRetry = "can_retry"
        case processHealthy = "process_healthy"
    }
}

@MainActor
public protocol BackendRuntimeManaging: AnyObject {
    var isRunning: Bool { get }
    var state: BackendProcessState { get }
    var currentLaunchID: UUID? { get }
    var lastError: String? { get }
    var lastEvent: BackendRuntimeEvent? { get }
    var lastIncident: BackendIncidentRecord? { get }
    /// Whether the running process was launched as the DFlash2 server.
    var launchServesDFlash2: Bool { get }

    func ensureRunning() async throws
    func restart(intent: BackendStopIntent) async -> BackendRestartResult
    func stop(intent: BackendStopIntent) async
    func stopForAppQuit() async
    func confirmLoadedModels(
        _ models: [BackendLoadedModelInfo],
        parameterConfirmedModelIDs: Set<String>
    )
    func refreshConfirmedSnapshot()
    /// Restarts a DFlash2 server whose model files changed, and returns once it
    /// serves again. Such a server cannot load its model again itself.
    func recoverChangedModelFiles() async throws
}

extension BackendRuntimeManaging {
    public var launchServesDFlash2: Bool { false }
    public func recoverChangedModelFiles() async throws {}
}

@MainActor
public final class BackendRuntimeSupervisor: BackendRuntimeManaging {
    public typealias Sleep = @Sendable (TimeInterval) async -> Void
    public typealias ReadinessWaiter =
        @Sendable (_ config: AppConfig, _ timeout: TimeInterval) async throws -> Void
    /// Whether the server's model files changed and no request is running on it.
    public typealias ChangedFilesProbe = @Sendable (_ config: AppConfig) async -> Bool
    public typealias ErrorLogger = @Sendable (String) -> Void

    public private(set) var lastEvent: BackendRuntimeEvent?
    public private(set) var lastIncident: BackendIncidentRecord?

    public var isRunning: Bool {
        processManager.isRunning
    }

    public var state: BackendProcessState {
        processManager.state
    }

    public var currentLaunchID: UUID? {
        processManager.currentLaunchID
    }

    public var launchServesDFlash2: Bool {
        processManager.currentLaunchServesDFlash2
    }

    public var lastError: String? {
        processManager.lastError
    }

    private let processManager: BackendProcessManager
    private let configStore: AppConfigStore
    private let scanner: LocalModelScanner
    private let parameterStore: ModelParameterStore
    private let restartCoordinator: any BackendModelRestoring
    private let incidentStore: BackendIncidentStore
    private let notificationCenter: NotificationCenter
    private let policy: BackendRecoveryPolicy
    private let sleep: Sleep
    private let readinessWaiter: ReadinessWaiter
    private let changedFilesProbe: ChangedFilesProbe
    private let errorLogger: ErrorLogger
    private var activeIncident: ActiveBackendIncident?
    private var breakerActive = false
    private var recoveryTask: Task<Void, Never>?
    private var stableWindowTask: Task<Void, Never>?
    private var modelFilesWatch: Task<Void, Never>?
    private var modelFilesRecovery: Task<Void, Error>?
    private var launchCompletionWaiters: [UUID: [CheckedContinuation<Void, Never>]] = [:]
    private var confirmedSnapshot: BackendRecoverySnapshot
    /// Launch whose readiness `launchAndRestore` is awaiting. Its exit fails
    /// that start; it is not a crash for automatic recovery.
    private var startupLaunchID: UUID?
    private var startupReadiness: Task<Void, Error>?
    private var startupExit: BackendProcessTermination?
    /// Shows a DFlash2 launch's load and lets the user cancel it.
    private let loadActivity: ModelLoadActivityCenter?
    /// The DFlash2 launch whose startup load the user cancelled.
    private var cancelledDFlash2LaunchID: UUID?

    public init(
        processManager: BackendProcessManager,
        configStore: AppConfigStore = .shared,
        scanner: LocalModelScanner = LocalModelScanner(),
        parameterStore: ModelParameterStore = .shared,
        restartCoordinator: (any BackendModelRestoring)? = nil,
        incidentStore: BackendIncidentStore = BackendIncidentStore(),
        notificationCenter: NotificationCenter = .default,
        policy: BackendRecoveryPolicy = BackendRecoveryPolicy(),
        sleep: @escaping Sleep = { interval in
            guard interval > 0 else {
                return
            }
            try? await Task.sleep(for: .seconds(interval))
        },
        readinessWaiter: @escaping ReadinessWaiter = { config, timeout in
            try await BackendAPIClient(host: config.host, port: config.port)
                .waitUntilReady(timeout: timeout)
        },
        changedFilesProbe: @escaping ChangedFilesProbe = { config in
            let client = BackendAPIClient(host: config.host, port: config.port)
            guard let health = try? await client.fetchHealthz() else { return false }
            return health.modelFilesChanged == true
                && health.scheduler.bActive == 0 && health.scheduler.bQueued == 0
        },
        loadActivity: ModelLoadActivityCenter? = nil,
        errorLogger: @escaping ErrorLogger = { IronMLXAppLogger.error($0) }
    ) {
        self.processManager = processManager
        self.configStore = configStore
        self.scanner = scanner
        self.parameterStore = parameterStore
        self.restartCoordinator = restartCoordinator ?? BackendRestartCoordinator(
            scanner: scanner,
            parameterStore: parameterStore,
            loadActivity: loadActivity
        )
        self.loadActivity = loadActivity
        self.incidentStore = incidentStore
        self.notificationCenter = notificationCenter
        self.policy = policy
        self.sleep = sleep
        self.readinessWaiter = readinessWaiter
        self.changedFilesProbe = changedFilesProbe
        self.errorLogger = errorLogger
        self.confirmedSnapshot = BackendRecoverySnapshot.capture(
            config: configStore.load(),
            scanner: scanner,
            parameterStore: parameterStore
        )
        self.lastIncident = incidentStore.records().last
        processManager.terminationObserver = { [weak self] termination in
            self?.processDidTerminate(termination)
        }
    }

    public func ensureRunning() async throws {
        try await ensureRunning(onProcessReady: nil)
    }

    public func ensureRunning(
        onProcessReady: (@MainActor @Sendable () -> Void)?
    ) async throws {
        if let modelFilesRecovery {
            try? await modelFilesRecovery.value
        }
        if processManager.isRunning {
            if let launchID = processManager.currentLaunchID,
               state == .starting || state == .recovering {
                await waitForLaunchCompletion(launchID)
                guard processManager.isRunning else {
                    if processManager.lastTermination?.failureCode == .instanceAlreadyRunning {
                        throw BackendRuntimeSupervisorError.instanceAlreadyRunning
                    }
                    throw BackendRuntimeSupervisorError.launchFailed(
                        processManager.lastError ?? "Backend launch was interrupted."
                    )
                }
            }
            onProcessReady?()
            return
        }
        clearBreakerForExplicitStart()
        let snapshot = currentSnapshot()
        _ = try await launchAndRestore(
            snapshot: snapshot,
            launchState: .starting,
            incidentID: nil,
            isAutomaticRecovery: false,
            onProcessReady: onProcessReady
        )
    }

    public func restart(intent: BackendStopIntent = .plannedRestart) async -> BackendRestartResult {
        clearBreakerForExplicitStart()
        recoveryTask?.cancel()
        stableWindowTask?.cancel()
        let snapshot = currentSnapshot()
        if processManager.isRunning {
            await processManager.stop(intent: intent)
            processManager.markStoppedAfterPlannedTermination()
        }
        do {
            return try await launchAndRestore(
                snapshot: snapshot,
                launchState: .starting,
                incidentID: nil,
                isAutomaticRecovery: false,
                onProcessReady: nil
            )
        } catch {
            return BackendRestartResult(
                success: false,
                status: "restart_failed",
                port: snapshot.config.port,
                model: snapshot.config.defaultModelReference,
                failedModels: snapshot.models.map(\.id),
                errorCode: DashboardErrorClassifier.code(for: error),
                error: error.localizedDescription
            )
        }
    }

    public func recoverChangedModelFiles() async throws {
        if let modelFilesRecovery {
            return try await modelFilesRecovery.value
        }
        guard launchServesDFlash2, state == .running, let launchID = currentLaunchID else {
            return try await ensureRunning()
        }
        let recovery = Task { [weak self] in
            guard let self else { return }
            defer { self.modelFilesRecovery = nil }
            // A download may still be replacing files, so give them time to settle.
            for _ in 0..<30 where !self.modelFilesAreQuiet() {
                await self.sleep(1)
            }
            // Files that cannot launch, such as an unfinished download, must not
            // take down the running server.
            if let target = self.servedDFlash2Model?.id {
                _ = try await ModelDFlash2RuntimeResolver.runtimeAsync(
                    for: target, useDFlash2: nil, scanner: self.scanner, parameterStore: self.parameterStore
                )
            }
            guard self.currentLaunchID == launchID, self.state == .running else {
                return
            }
            IronMLXAppLogger.info("Restarting the DFlash2 server: its model files changed")
            let result = await self.restart(intent: .plannedRestart)
            guard result.success else {
                throw BackendRuntimeSupervisorError.launchFailed(result.error ?? result.status)
            }
        }
        modelFilesRecovery = recovery
        try await recovery.value
    }

    /// The DFlash2 server loads its model only at launch, so the App watches
    /// for changed model files and restarts it once it is idle.
    private func watchModelFiles(launchID: UUID) {
        modelFilesWatch?.cancel()
        modelFilesWatch = Task { [weak self] in
            while let self {
                await self.sleep(self.policy.modelFilesCheckInterval)
                guard !Task.isCancelled, self.currentLaunchID == launchID, self.isRunning else {
                    return
                }
                guard self.state == .running, self.modelFilesRecovery == nil, self.modelFilesAreQuiet(),
                      await self.changedFilesProbe(self.configStore.load())
                else {
                    continue
                }
                guard !Task.isCancelled, self.currentLaunchID == launchID else { return }
                // Not in this task: the restart replaces it. Files that cannot
                // launch yet are tried again.
                Task { try? await self.recoverChangedModelFiles() }
            }
        }
    }

    private var servedDFlash2Model: BackendRecoveryModel? {
        confirmedSnapshot.models.first { $0.dflash2ModelDir != nil }
    }

    /// Whether the served model has weights and none of them changed just now.
    private func modelFilesAreQuiet() -> Bool {
        guard let directory = servedDFlash2Model?.modelDir,
              let names = try? FileManager.default.contentsOfDirectory(atPath: directory)
        else {
            return false
        }
        let weights = names.filter { $0.hasSuffix(".safetensors") }
        let latest = Date().timeIntervalSince1970 - policy.modelFilesQuietPeriod
        return !weights.isEmpty && weights.allSatisfy { name in
            var info = Darwin.stat()
            let path = URL(fileURLWithPath: directory).appendingPathComponent(name).path
            return stat(path, &info) == 0 && TimeInterval(info.st_ctimespec.tv_sec) <= latest
        }
    }

    public func stop(intent: BackendStopIntent = .userStop) async {
        recoveryTask?.cancel()
        stableWindowTask?.cancel()
        await processManager.stop(intent: intent)
        processManager.markStoppedAfterPlannedTermination()
    }

    public func stopForAppQuit() async {
        await stopForAppQuit(onSlow: nil)
    }

    /// `onSlow` runs once if the backend is still finishing its cache writes after a second.
    public func stopForAppQuit(onSlow: (@MainActor () -> Void)?) async {
        recoveryTask?.cancel()
        stableWindowTask?.cancel()
        await processManager.stopForAppQuit(onSlow: onSlow)
        processManager.markStoppedAfterPlannedTermination()
    }

    /// Lets a stopping backend exit without finishing its cache writes.
    public func hurryStop() {
        processManager.hurryStop()
    }

    public func retryAfterFailure() async -> BackendRestartResult {
        await restart(intent: .plannedRestart)
    }

    public func runtimeEventJSON() -> String? {
        guard let lastEvent,
              let data = try? JSONEncoder().encode(lastEvent)
        else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    public func confirmLoadedModels(
        _ models: [BackendLoadedModelInfo],
        parameterConfirmedModelIDs: Set<String> = []
    ) {
        let config = configStore.load()
        let pinnedModels = Set(config.pinnedReferences(reportedBy: models))
        let captured = BackendRecoverySnapshot.capture(
            config: config,
            scanner: scanner,
            parameterStore: parameterStore
        )
        let capturedByID = Dictionary(uniqueKeysWithValues: captured.models.map { ($0.id, $0) })
        let existingByID = Dictionary(
            uniqueKeysWithValues: confirmedSnapshot.models.map { ($0.id, $0) }
        )
        let confirmedModels = models.map { model -> BackendRecoveryModel in
            let shouldRefreshParameters = parameterConfirmedModelIDs.contains(model.id)
                || parameterConfirmedModelIDs.contains(model.model)
                || parameterConfirmedModelIDs.contains(model.path)
            var confirmed = if shouldRefreshParameters {
                capturedByID[model.id] ?? existingByID[model.id]
            } else {
                existingByID[model.id] ?? capturedByID[model.id]
            }
            if confirmed == nil {
                confirmed = BackendRecoveryModel(
                    id: model.id,
                    modelDir: model.path,
                    isDefault: model.isDefault,
                    pinned: model.pinned,
                    maxCacheCap: nil,
                    mtpModelDir: model.mtpModelDir,
                    mtpDraftTokens: model.mtpDraftTokens,
                    promptLookup: model.promptLookup,
                    samplingDefaults: .empty
                )
            }
            confirmed?.id = model.id
            confirmed?.modelDir = model.path
            confirmed?.isDefault = model.isDefault
            confirmed?.pinned = pinnedModels.contains(model.id)
            confirmed?.mtpModelDir = model.mtpModelDir
            confirmed?.mtpDraftTokens = model.mtpDraftTokens
            confirmed?.dflash2ModelDir = capturedByID[model.id]?.dflash2ModelDir
            confirmed?.dflash2BlockSize = capturedByID[model.id]?.dflash2BlockSize
            confirmed?.dflash2DraftBits = capturedByID[model.id]?.dflash2DraftBits
            confirmed?.dflash2TensorBatchMaxWidth =
                capturedByID[model.id]?.dflash2TensorBatchMaxWidth
            confirmed?.promptLookup = model.promptLookup
            if let requested = model.ngramTable?.requested {
                confirmed?.ngramTable = requested
            }
            if let requested = model.kvPrecision?.requested {
                confirmed?.kvPrecision = requested
            }
            return confirmed!
        }
        confirmedSnapshot = BackendRecoverySnapshot(config: config, models: confirmedModels)
    }

    public func refreshConfirmedSnapshot() {
        confirmedSnapshot = BackendRecoverySnapshot.capture(
            config: configStore.load(),
            scanner: scanner,
            parameterStore: parameterStore
        )
    }

    private func launchAndRestore(
        snapshot: BackendRecoverySnapshot,
        launchState: BackendProcessState,
        incidentID: UUID?,
        isAutomaticRecovery: Bool,
        onProcessReady: (@MainActor @Sendable () -> Void)?
    ) async throws -> BackendRestartResult {
        let launchID = try processManager.startProcess(initialState: launchState)
        defer {
            resumeLaunchCompletionWaiters(for: launchID)
        }
        let dflash2Ticket = trackDFlash2Startup(snapshot: snapshot, launchID: launchID)
        do {
            try await waitUntilLaunchIsReady(launchID, config: snapshot.config)
            if let dflash2Ticket {
                loadActivity?.finish(dflash2Ticket, .loaded)
            }
        } catch {
            if processManager.currentLaunchID == launchID, processManager.isRunning {
                await processManager.stop(
                    intent: isAutomaticRecovery
                        ? .recoveryFailureCleanup
                        : .startupFailureCleanup
                )
            }
            let startupExit = error as? BackendStartupExitError
            let loadFailure = startupExit.flatMap {
                BackendStartupLoadFailure.detect(in: $0.termination.logTail)
            }
            if let dflash2Ticket, cancelledDFlash2LaunchID == launchID {
                cancelledDFlash2LaunchID = nil
                return try await restartWithoutModels(
                    afterCancelling: dflash2Ticket,
                    launchState: launchState,
                    incidentID: incidentID,
                    isAutomaticRecovery: isAutomaticRecovery,
                    onProcessReady: onProcessReady
                )
            }
            if let dflash2Ticket {
                loadActivity?.finish(
                    dflash2Ticket,
                    error is CancellationError || Task.isCancelled
                        ? .dismissed
                        : .failed(
                            message: loadFailure?.message ?? error.localizedDescription,
                            code: loadFailure?.code
                                ?? BackendRuntimeFailureCode.backendReadinessFailed.rawValue
                        )
                )
            }
            if launchFailure(for: launchID) == .instanceAlreadyRunning {
                throw BackendRuntimeSupervisorError.instanceAlreadyRunning
            }
            // A planned stop of this launch belongs to whoever requested it.
            guard !Task.isCancelled, !(error is CancellationError) else {
                throw CancellationError()
            }
            let detail = "Backend health check failed: \(error.localizedDescription)"
            let incident = recordReadinessFailure(
                detail: detail,
                snapshot: snapshot,
                launchID: launchID,
                automaticRecoveryIncidentID: incidentID
            )
            processManager.transition(to: .failed, error: error.localizedDescription)
            publish(
                BackendRuntimeEvent(
                    phase: .failed,
                    runtimeState: .failed,
                    incidentID: incident?.id ?? incidentID,
                    launchID: launchID,
                    pid: startupExit?.termination.pid,
                    terminationStatus: startupExit?.termination.terminationStatus,
                    terminationReason: startupExit?.termination.terminationReason,
                    errorCode: .backendReadinessFailed,
                    detail: detail,
                    logTail: startupExit.map {
                        BackendIncidentRecord.sanitizedLogTail($0.termination.logTail)
                    } ?? incident?.logTail ?? activeIncident?.record.logTail,
                    canRetry: true,
                    processHealthy: false
                )
            )
            if let loadFailure {
                throw BackendRuntimeSupervisorError.modelLoadFailed(loadFailure)
            }
            throw BackendRuntimeSupervisorError.readinessFailed(error.localizedDescription)
        }

        guard processManager.currentLaunchID == launchID, processManager.isRunning else {
            if launchFailure(for: launchID) == .instanceAlreadyRunning {
                throw BackendRuntimeSupervisorError.instanceAlreadyRunning
            }
            throw CancellationError()
        }

        appendRecoveryStep(.readinessCheckPassed, incidentID: incidentID)
        onProcessReady?()
        appendRecoveryStep(.modelRestoreStarted, incidentID: incidentID)
        let result = await restartCoordinator.restore(
            snapshot,
            launchID: launchID,
            launchServesDFlash2: processManager.currentLaunchServesDFlash2
        )
        forgetCancelledRestores(result.cancelledModels)
        guard processManager.currentLaunchID == launchID, processManager.isRunning else {
            throw CancellationError()
        }
        applyRecoveryResult(result, incidentID: incidentID, launchID: launchID)
        if processManager.currentLaunchServesDFlash2 {
            watchModelFiles(launchID: launchID)
        }
        return result
    }

    /// The user cancelled restoring these models: neither the next App launch
    /// nor an automatic recovery loads them again. Their parameters stay.
    private func forgetCancelledRestores(_ models: [String]) {
        guard !models.isEmpty else { return }
        let saved = configStore.update { config in
            for model in models {
                config.recordUnloadedModel(model)
            }
        }
        if !saved {
            IronMLXAppLogger.error("Could not record the cancelled restore of \(models)")
        }
        let cancelled = Set(models)
        confirmedSnapshot.models.removeAll { cancelled.contains($0.id) }
        for model in models {
            confirmedSnapshot.config.recordUnloadedModel(model)
        }
        notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: self)
    }

    /// A launch that restores a DFlash2 model loads it before it answers
    /// health; the load shows as a restore unless a Dashboard switch already
    /// tracks it (that switch cancels through its own task).
    private func trackDFlash2Startup(
        snapshot: BackendRecoverySnapshot,
        launchID: UUID
    ) -> ModelLoadTicket? {
        guard let loadActivity,
              let target = snapshot.models.first(where: { $0.dflash2ModelDir != nil }),
              !loadActivity.hasActiveLoad(model: target.id)
        else {
            return nil
        }
        let ticket = loadActivity.begin(model: target.id, variant: .dflash2, origin: .restore)
        loadActivity.enterAppStage(ticket, .restartingBackend)
        loadActivity.setCancelHandler(ticket) { [weak self] in
            self?.cancelDFlash2Startup(launchID: launchID)
        }
        return ticket
    }

    private func cancelDFlash2Startup(launchID: UUID) {
        // Once the launch is healthy the model is loaded; nothing to cancel.
        guard startupLaunchID == launchID else {
            return
        }
        cancelledDFlash2LaunchID = launchID
        startupReadiness?.cancel()
    }

    /// The user cancelled restoring a DFlash2 model: the backend starts in
    /// ordinary mode with only the models that ran beside it. The model's DFlash2 preference stays, so
    /// a later manual load uses DFlash2 again; the config no longer lists it
    /// as loaded or default, which would relaunch DFlash2.
    private func restartWithoutModels(
        afterCancelling ticket: ModelLoadTicket,
        launchState: BackendProcessState,
        incidentID: UUID?,
        isAutomaticRecovery: Bool,
        onProcessReady: (@MainActor @Sendable () -> Void)?
    ) async throws -> BackendRestartResult {
        let target = ticket.model
        let saved = configStore.update { config in
            config.recordUnloadedModel(target)
            if config.defaultModelReference == target {
                config.defaultModel = nil
            }
        }
        if !saved {
            IronMLXAppLogger.error("Could not record the cancelled DFlash2 restore of \(target)")
        }
        refreshConfirmedSnapshot()
        loadActivity?.finish(ticket, .cancelled(code: ModelLoadCancelledError.dflash2StartupCode))
        notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: self)
        var snapshot = currentSnapshot()
        snapshot.models.removeAll { $0.capabilities?.runsBesideDFlash2 != true }
        return try await launchAndRestore(
            snapshot: snapshot,
            launchState: launchState,
            incidentID: incidentID,
            isAutomaticRecovery: isAutomaticRecovery,
            onProcessReady: onProcessReady
        )
    }

    // An automatic recovery already owns an incident, and an unexpected exit is
    // recorded by processDidTerminate. Only the backend this path stopped itself
    // would otherwise leave no trace of why it was stopped.
    private func recordReadinessFailure(
        detail: String,
        snapshot: BackendRecoverySnapshot,
        launchID: UUID,
        automaticRecoveryIncidentID: UUID?
    ) -> BackendIncidentRecord? {
        let termination = processManager.lastTermination?.launchID == launchID
            ? processManager.lastTermination
            : nil
        let timeout = policy.readinessTimeout
        let models = snapshot.models.map(\.id).joined(separator: ", ")
        errorLogger(
            "Backend readiness failed: launch=\(launchID.uuidString)"
                + " pid=\(termination.map { String($0.pid) } ?? "unknown")"
                + " timeout=\(Int(timeout))s default=\(snapshot.config.defaultModelReference ?? "none")"
                + " models=[\(models)] detail=\(detail)"
        )
        guard automaticRecoveryIncidentID == nil,
              let termination,
              termination.stopIntent == .startupFailureCleanup
        else {
            return nil
        }
        var record = BackendIncidentRecord(
            readinessFailure: true,
            termination: termination,
            snapshot: snapshot
        )
        record.failedModels = record.modelsBeforeCrash
        record.recoveryResult = "failed"
        record.error = detail
        lastIncident = record
        persistIncident(record)
        return record
    }

    private func applyRecoveryResult(
        _ result: BackendRestartResult,
        incidentID: UUID?,
        launchID: UUID
    ) {
        if result.success {
            processManager.transition(to: .running)
            if incidentID != nil {
                publish(
                    BackendRuntimeEvent(
                        phase: .recovered,
                        runtimeState: .running,
                        incidentID: incidentID,
                        launchID: launchID,
                        recoveryAttempt: activeIncident?.record.recoveryAttempt ?? 0,
                        recoveredModels: result.loadedModels,
                        detail: "Backend and models recovered successfully.",
                        logTail: activeIncident?.record.logTail,
                        canRetry: false,
                        processHealthy: true
                    )
                )
            }
            return
        }

        let partial = !result.loadedModels.isEmpty
        let nextState: BackendProcessState = partial ? .degraded : .failed
        processManager.transition(to: nextState, error: result.error)
        publish(
            BackendRuntimeEvent(
                phase: .failed,
                runtimeState: nextState,
                incidentID: incidentID,
                launchID: launchID,
                recoveryAttempt: activeIncident?.record.recoveryAttempt ?? 0,
                recoveredModels: result.loadedModels,
                failedModels: result.failedModels,
                failures: result.failures,
                detail: result.error ?? result.status,
                logTail: activeIncident?.record.logTail,
                canRetry: result.failures.isEmpty || result.failures.contains(where: \.retryable),
                processHealthy: true
            )
        )
    }

    private func processDidTerminate(_ termination: BackendProcessTermination) {
        // The start awaiting this launch's health stops waiting at once.
        let exitedDuringStartup = termination.launchID == startupLaunchID
        if exitedDuringStartup {
            startupExit = termination
            startupReadiness?.cancel()
        }

        if termination.stopIntent.isPlanned {
            processManager.transition(to: .stopped)
            return
        }

        if termination.failureCode == .instanceAlreadyRunning {
            stableWindowTask?.cancel()
            breakerActive = false
            let error = BackendRuntimeSupervisorError.instanceAlreadyRunning
            if var activeIncident {
                activeIncident.record.recoveryResult = "failed"
                activeIncident.record.error = error.localizedDescription
                activeIncident.record.updatedAt = Date()
                activeIncident.record.appendRecoveryStep(.automaticRecoveryStopped)
                self.activeIncident = activeIncident
                lastIncident = activeIncident.record
                persistIncident(activeIncident.record)
            }
            processManager.transition(to: .failed, error: error.localizedDescription)
            publish(
                BackendRuntimeEvent(
                    phase: .failed,
                    runtimeState: .failed,
                    incidentID: activeIncident?.record.id,
                    launchID: termination.launchID,
                    pid: termination.pid,
                    terminationStatus: termination.terminationStatus,
                    terminationReason: termination.terminationReason,
                    recoveryAttempt: activeIncident?.record.recoveryAttempt ?? 0,
                    errorCode: .instanceAlreadyRunning,
                    detail: error.localizedDescription,
                    logTail: BackendIncidentRecord.sanitizedLogTail(termination.logTail),
                    canRetry: false,
                    processHealthy: false
                )
            )
            return
        }

        // That start fails with this exit status; relaunching the same
        // configuration here would only repeat it.
        if exitedDuringStartup {
            return
        }

        if var activeIncident,
           activeIncident.record.recoveryAttempt >= policy.maximumAutomaticRecoveryAttempts {
            recoveryTask?.cancel()
            stableWindowTask?.cancel()
            breakerActive = true
            activeIncident.record.recoveryResult = "breaker"
            activeIncident.record.error = "Backend exited again before the stable window completed."
            activeIncident.record.logTail = BackendIncidentRecord.sanitizedLogTail(
                termination.logTail
            )
            activeIncident.record.appendRecoveryStep(.automaticRecoveryStopped)
            self.activeIncident = activeIncident
            lastIncident = activeIncident.record
            processManager.transition(
                to: .failed,
                error: "Crash-loop breaker stopped automatic recovery."
            )
            publish(
                BackendRuntimeEvent(
                    phase: .breaker,
                    runtimeState: .failed,
                    incidentID: activeIncident.record.id,
                    launchID: termination.launchID,
                    pid: termination.pid,
                    terminationStatus: termination.terminationStatus,
                    terminationReason: termination.terminationReason,
                    recoveryAttempt: activeIncident.record.recoveryAttempt,
                    detail: "Backend crashed again inside the stable window. Automatic recovery is disabled.",
                    logTail: BackendIncidentRecord.sanitizedLogTail(termination.logTail),
                    canRetry: true,
                    processHealthy: false
                )
            )
            persistIncident(activeIncident.record)
            return
        }

        let snapshot = currentSnapshot()
        var record = BackendIncidentRecord(termination: termination, snapshot: snapshot)
        activeIncident = ActiveBackendIncident(record: record, snapshot: snapshot)
        lastIncident = record
        processManager.transition(to: .recovering)
        publish(
            BackendRuntimeEvent(
                phase: .exited,
                runtimeState: .recovering,
                incidentID: record.id,
                launchID: termination.launchID,
                pid: termination.pid,
                terminationStatus: termination.terminationStatus,
                terminationReason: termination.terminationReason,
                detail: Self.terminationDetail(termination),
                logTail: record.logTail,
                canRetry: false,
                processHealthy: false
            )
        )
        persistIncident(record)

        let incidentID = record.id
        recoveryTask = Task { [weak self] in
            guard let self else {
                return
            }
            await self.sleep(self.policy.automaticRecoveryDelay)
            guard !Task.isCancelled,
                  var active = self.activeIncident,
                  active.record.id == incidentID,
                  !self.breakerActive
            else {
                return
            }
            active.record.recoveryAttempt += 1
            active.record.appendRecoveryStep(.automaticRestartStarted)
            record = active.record
            self.activeIncident = active
            self.processManager.transition(to: .recovering)
            self.publish(
                BackendRuntimeEvent(
                    phase: .recovering,
                    runtimeState: .recovering,
                    incidentID: incidentID,
                    recoveryAttempt: record.recoveryAttempt,
                    detail: "Starting backend and restoring the confirmed model snapshot.",
                    logTail: record.logTail,
                    canRetry: false,
                    processHealthy: false
                )
            )
            self.persistIncident(record)

            do {
                let result = try await self.launchAndRestore(
                    snapshot: active.snapshot,
                    launchState: .recovering,
                    incidentID: incidentID,
                    isAutomaticRecovery: true,
                    onProcessReady: nil
                )
                guard !Task.isCancelled,
                      var completed = self.activeIncident,
                      completed.record.id == incidentID,
                      !self.breakerActive
                else {
                    return
                }
                completed.record.recoveredModels = result.loadedModels
                completed.record.failedModels = result.failedModels
                completed.record.failures = result.failures
                completed.record.recoveryResult = result.success
                    ? "recovered"
                    : result.loadedModels.isEmpty ? "failed" : "degraded"
                completed.record.error = result.error
                completed.record.updatedAt = Date()
                self.activeIncident = completed
                self.lastIncident = completed.record
                self.persistIncident(completed.record)
                if result.success || !result.loadedModels.isEmpty {
                    self.startStableWindow(for: incidentID)
                }
            } catch {
                guard !Task.isCancelled,
                      var failed = self.activeIncident,
                      failed.record.id == incidentID,
                      !self.breakerActive
                else {
                    return
                }
                failed.record.recoveryResult = "failed"
                failed.record.error = error.localizedDescription
                failed.record.updatedAt = Date()
                self.activeIncident = failed
                self.lastIncident = failed.record
                self.persistIncident(failed.record)
            }
        }
    }

    private func startStableWindow(for incidentID: UUID) {
        appendRecoveryStep(.stableWindowStarted, incidentID: incidentID)
        stableWindowTask?.cancel()
        stableWindowTask = Task { [weak self] in
            guard let self else {
                return
            }
            await self.sleep(self.policy.stableWindow)
            guard !Task.isCancelled,
                  self.activeIncident?.record.id == incidentID,
                  !self.breakerActive
            else {
                return
            }
            self.activeIncident = nil
        }
    }

    private func clearBreakerForExplicitStart() {
        breakerActive = false
        activeIncident = nil
        recoveryTask?.cancel()
        stableWindowTask?.cancel()
    }

    private func currentSnapshot() -> BackendRecoverySnapshot {
        var snapshot = confirmedSnapshot
        snapshot.capturedAt = Date()
        var launchConfig = configStore.load()
        launchConfig.defaultModel = snapshot.config.defaultModel
        launchConfig.loadedModels = snapshot.config.loadedModels
        launchConfig.pinnedModels = snapshot.config.pinnedModels
        snapshot.config = launchConfig
        return snapshot
    }

    private func persistIncident(_ record: BackendIncidentRecord) {
        do {
            try incidentStore.upsert(record)
        } catch {
            IronMLXAppLogger.error("Failed to persist backend incident: \(error)")
        }
    }

    private func appendRecoveryStep(
        _ action: BackendIncidentRecoveryAction,
        incidentID: UUID?
    ) {
        guard let incidentID,
              var activeIncident,
              activeIncident.record.id == incidentID
        else {
            return
        }
        activeIncident.record.appendRecoveryStep(action)
        self.activeIncident = activeIncident
        lastIncident = activeIncident.record
        persistIncident(activeIncident.record)
    }

    private func publish(_ event: BackendRuntimeEvent) {
        lastEvent = event
        notificationCenter.post(name: .ironMLXBackendRuntimeDidChange, object: self)
    }

    /// Wait for health while the launch is alive. `processDidTerminate`
    /// cancels the wait when this launch exits, so an exit ends it at once
    /// with the exit status instead of after the readiness timeout.
    private func waitUntilLaunchIsReady(_ launchID: UUID, config: AppConfig) async throws {
        let readinessWaiter = readinessWaiter
        let timeout = policy.readinessTimeout
        let readiness = Task { try await readinessWaiter(config, timeout) }
        // Registered before the first suspension: the termination handler
        // also runs on the main actor, so it cannot slip in ahead of this.
        startupLaunchID = launchID
        startupReadiness = readiness
        startupExit = nil
        defer {
            if startupLaunchID == launchID {
                startupLaunchID = nil
                startupReadiness = nil
                startupExit = nil
            }
        }
        var waitError: Error?
        do {
            try await withTaskCancellationHandler {
                try await readiness.value
            } onCancel: {
                readiness.cancel()
            }
        } catch {
            waitError = error
        }
        if let startupExit, startupExit.launchID == launchID {
            if startupExit.stopIntent.isPlanned {
                throw CancellationError()
            }
            throw BackendStartupExitError(termination: startupExit)
        }
        if let waitError {
            throw waitError
        }
        // Healthy: a later exit is a crash for automatic recovery.
        startupLaunchID = nil
    }

    private func waitForLaunchCompletion(_ launchID: UUID) async {
        guard processManager.currentLaunchID == launchID,
              state == .starting || state == .recovering
        else {
            return
        }
        await withCheckedContinuation { continuation in
            launchCompletionWaiters[launchID, default: []].append(continuation)
        }
    }

    private func resumeLaunchCompletionWaiters(for launchID: UUID) {
        let waiters = launchCompletionWaiters.removeValue(forKey: launchID) ?? []
        waiters.forEach { $0.resume() }
    }

    private func launchFailure(for launchID: UUID) -> BackendRuntimeFailureCode? {
        guard processManager.lastTermination?.launchID == launchID else {
            return nil
        }
        return processManager.lastTermination?.failureCode
    }

    nonisolated fileprivate static func terminationDetail(
        _ termination: BackendProcessTermination
    ) -> String {
        if termination.terminationReason == "uncaught_signal" {
            return "signal \(termination.terminationStatus)"
        }
        return "exit code \(termination.terminationStatus)"
    }
}

private struct BackendStartupExitError: LocalizedError {
    let termination: BackendProcessTermination

    var errorDescription: String? {
        "backend exited during startup (\(BackendRuntimeSupervisor.terminationDetail(termination)))"
    }
}

private struct ActiveBackendIncident {
    var record: BackendIncidentRecord
    var snapshot: BackendRecoverySnapshot
}

public enum BackendRuntimeSupervisorError: LocalizedError, Equatable {
    case instanceAlreadyRunning
    case readinessFailed(String)
    /// The launch ended because the model it starts with could not load.
    case modelLoadFailed(BackendStartupLoadFailure)
    case launchFailed(String)

    public var failureCode: BackendRuntimeFailureCode? {
        switch self {
        case .instanceAlreadyRunning:
            .instanceAlreadyRunning
        case .readinessFailed, .modelLoadFailed:
            .backendReadinessFailed
        case .launchFailed:
            nil
        }
    }

    public var errorDescription: String? {
        switch self {
        case .instanceAlreadyRunning:
            return "Another IronMLX backend is already running for this macOS user."
        case .readinessFailed(let detail):
            return "Backend did not become healthy: \(detail)"
        case .modelLoadFailed(let failure):
            return failure.message
        case .launchFailed(let detail):
            return "Backend launch failed: \(detail)"
        }
    }
}
