import CryptoKit
import Foundation

public protocol ModelDownloadHTTPClient: Sendable {
    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse)
    func stream(
        for request: URLRequest,
        onResponse: @escaping @Sendable (HTTPURLResponse) async throws -> Void,
        onData: @escaping @Sendable (Data) async throws -> Void
    ) async throws
}

public struct URLSessionModelDownloadHTTPClient: ModelDownloadHTTPClient {
    private let sessionConfiguration: URLSessionConfiguration

    public init(sessionConfiguration: URLSessionConfiguration = .default) {
        self.sessionConfiguration = sessionConfiguration
    }

    public func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw URLError(.badServerResponse)
        }
        try validate(http)
        return (data, http)
    }

    public func stream(
        for request: URLRequest,
        onResponse: @escaping @Sendable (HTTPURLResponse) async throws -> Void,
        onData: @escaping @Sendable (Data) async throws -> Void
    ) async throws {
        let delegate = ModelDownloadStreamingDelegate(
            onResponse: onResponse,
            onData: onData
        )
        let delegateQueue = OperationQueue()
        delegateQueue.name = "com.ironmlx.model-download-stream"
        delegateQueue.maxConcurrentOperationCount = 1
        let session = URLSession(
            configuration: sessionConfiguration,
            delegate: delegate,
            delegateQueue: delegateQueue
        )
        defer { session.invalidateAndCancel() }
        try await delegate.run(request: request, session: session)
    }

    private func validate(_ response: HTTPURLResponse) throws {
        guard (200..<300).contains(response.statusCode) else {
            throw ModelDownloadHTTPError(statusCode: response.statusCode)
        }
    }
}

private final class ModelDownloadStreamingDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let onResponse: @Sendable (HTTPURLResponse) async throws -> Void
    private let onData: @Sendable (Data) async throws -> Void
    private let stateLock = NSLock()
    private var continuation: CheckedContinuation<Void, any Error>?
    private var dataTask: URLSessionDataTask?
    private var processingError: (any Error)?
    private var cancellationRequested = false
    private var completed = false

    init(
        onResponse: @escaping @Sendable (HTTPURLResponse) async throws -> Void,
        onData: @escaping @Sendable (Data) async throws -> Void
    ) {
        self.onResponse = onResponse
        self.onData = onData
    }

    func run(request: URLRequest, session: URLSession) async throws {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            try await withCheckedThrowingContinuation { continuation in
                let task = session.dataTask(with: request)
                stateLock.lock()
                self.continuation = continuation
                dataTask = task
                let shouldCancel = cancellationRequested
                stateLock.unlock()
                if shouldCancel {
                    task.cancel()
                } else {
                    task.resume()
                }
            }
        } onCancel: {
            self.cancel()
        }
    }

    func urlSession(
        _: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let response = response as? HTTPURLResponse else {
            recordProcessingError(URLError(.badServerResponse))
            completionHandler(.cancel)
            return
        }
        switch waitForAsyncOperation({ try await self.onResponse(response) }) {
        case .success:
            completionHandler(.allow)
        case let .failure(error):
            recordProcessingError(error)
            completionHandler(.cancel)
        }
    }

    func urlSession(
        _: URLSession,
        dataTask: URLSessionDataTask,
        didReceive data: Data
    ) {
        guard !shouldStopProcessing else {
            recordProcessingError(CancellationError())
            dataTask.cancel()
            return
        }
        switch waitForAsyncOperation({ try await self.onData(data) }) {
        case .success:
            if isCancellationRequested {
                recordProcessingError(CancellationError())
                dataTask.cancel()
            }
        case let .failure(error):
            recordProcessingError(error)
            dataTask.cancel()
        }
    }

    func urlSession(
        _: URLSession,
        task _: URLSessionTask,
        didCompleteWithError error: (any Error)?
    ) {
        stateLock.lock()
        guard !completed else {
            stateLock.unlock()
            return
        }
        completed = true
        let continuation = continuation
        self.continuation = nil
        let finalError = processingError
            ?? (cancellationRequested ? CancellationError() : error)
        stateLock.unlock()

        if let finalError {
            continuation?.resume(throwing: finalError)
        } else {
            continuation?.resume()
        }
    }

    private var isCancellationRequested: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return cancellationRequested
    }

    private var shouldStopProcessing: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return cancellationRequested || processingError != nil
    }

    private func cancel() {
        stateLock.lock()
        cancellationRequested = true
        let dataTask = dataTask
        stateLock.unlock()
        dataTask?.cancel()
    }

    private func recordProcessingError(_ error: any Error) {
        stateLock.lock()
        if processingError == nil {
            processingError = error
        }
        stateLock.unlock()
    }

    private func waitForAsyncOperation(
        _ operation: @escaping @Sendable () async throws -> Void
    ) -> Result<Void, any Error> {
        let semaphore = DispatchSemaphore(value: 0)
        let result = ModelDownloadStreamingResult()
        Task {
            do {
                try await operation()
                result.store(.success(()))
            } catch {
                result.store(.failure(error))
            }
            semaphore.signal()
        }
        semaphore.wait()
        return result.value
    }
}

private final class ModelDownloadStreamingResult: @unchecked Sendable {
    private let lock = NSLock()
    private var storedValue: Result<Void, any Error>?

    var value: Result<Void, any Error> {
        lock.lock()
        defer { lock.unlock() }
        return storedValue!
    }

    func store(_ value: Result<Void, any Error>) {
        lock.lock()
        storedValue = value
        lock.unlock()
    }
}

public struct ModelDownloadHTTPError: LocalizedError, Sendable {
    public var statusCode: Int

    public var errorDescription: String? {
        "Download endpoint returned HTTP \(statusCode)."
    }
}

public struct HuggingFaceSearchResult: Codable, Equatable, Sendable {
    public var id: String
    public var modelId: String?
    public var sha: String?
    public var downloads: Int?
    public var likes: Int?
    public var pipelineTag: String?
    public var localState: ModelSearchLocalState?
    public var localCommitSHA: String?

    enum CodingKeys: String, CodingKey {
        case id
        case modelId
        case sha
        case downloads
        case likes
        case pipelineTag = "pipeline_tag"
        case localState = "local_state"
        case localCommitSHA = "local_commit_sha"
    }
}

public struct ModelDownloadProgress: Equatable, Sendable {
    public var percent: Double
    public var filename: String
    /// Bytes available for the whole snapshot, including verified metadata and resumed parts.
    public var bytes: Int64? = nil
    public var totalBytes: Int64? = nil
}

public struct ModelDownloadCompletion: Codable, Equatable, Sendable {
    public var downloadOnly: Bool? = nil
    public var success: Bool
    public var message: String?
    public var error: String?
    public var code: String?
    public var repoID: String?

    enum CodingKeys: String, CodingKey {
        case downloadOnly = "download_only"
        case success
        case message
        case error
        case code
        case repoID = "repo_id"
    }
}

public struct ModelDownloadStartResponse: Codable, Equatable, Sendable {
    public var success: Bool
    public var status: String
    public var repoID: String
    public var error: String?
    public var code: String?
    public var queuePosition: Int? = nil

    enum CodingKeys: String, CodingKey {
        case success
        case status
        case repoID = "repo_id"
        case error
        case code
        case queuePosition = "queue_position"
    }
}

public struct ModelUpdateCheckResult: Codable, Equatable, Sendable {
    public var success: Bool
    public var provider: String
    public var repoID: String
    public var localCommitSHA: String?
    public var remoteCommitSHA: String?
    public var updateAvailable: Bool?
    public var error: String?
    public var code: String?

    enum CodingKeys: String, CodingKey {
        case success, provider, error, code
        case repoID = "repo_id"
        case localCommitSHA = "local_commit_sha"
        case remoteCommitSHA = "remote_commit_sha"
        case updateAvailable = "update_available"
    }
}

public struct ModelDownloadStatus: Codable, Equatable, Sendable {
    public var repoID: String
    public var provider: String
    public var status: String
    public var progressPct: Double
    public var currentFile: String?
    public var commitSHA: String?
    public var error: String?
    public var errorCode: String?
    public var downloadOnly: Bool? = nil
    public var canContinueDownload: Bool? = nil
    public var variantConfigs: [String]?
    public var selectedConfig: String?
    public var queuePosition: Int? = nil
    public var totalBytes: Int64? = nil
    public var remainingBytes: Int64? = nil
    public var enqueuedAt: Date? = nil
    public var usedCredential: Bool? = nil
    public var useHfMirror: Bool? = nil

    enum CodingKeys: String, CodingKey {
        case repoID = "repo_id"
        case provider
        case status
        case progressPct = "progress_pct"
        case currentFile = "current_file"
        case commitSHA = "commit_sha"
        case error
        case errorCode = "error_code"
        case downloadOnly = "download_only"
        case canContinueDownload = "can_continue_download"
        case variantConfigs = "variant_configs"
        case selectedConfig = "selected_config"
        case queuePosition = "queue_position"
        case totalBytes = "total_bytes"
        case remainingBytes = "remaining_bytes"
        case enqueuedAt = "enqueued_at"
        case usedCredential = "used_credential"
        case useHfMirror = "use_hf_mirror"
    }
}

public struct ModelDownloadQueueSnapshot: Codable, Equatable, Sendable {
    public var maxConcurrent: Int
    public var activeCount: Int
    public var queuedCount: Int
    public var tasks: [ModelDownloadStatus]
    public var recoveryReminders: [ModelDownloadRecoveryReminder]

    enum CodingKeys: String, CodingKey {
        case maxConcurrent = "max_concurrent"
        case activeCount = "active_count"
        case queuedCount = "queued_count"
        case tasks
        case recoveryReminders = "recovery_reminders"
    }
}

public struct ModelDownloadCleanupResult: Codable, Equatable, Sendable {
    public struct Failure: Codable, Equatable, Sendable {
        public var provider: String
        public var repoID: String
        public var error: String

        enum CodingKeys: String, CodingKey {
            case provider, error
            case repoID = "repo_id"
        }
    }

    public var success = true
    public var clearedCount = 0
    public var skippedCount = 0
    public var failures: [Failure] = []

    enum CodingKeys: String, CodingKey {
        case success, failures
        case clearedCount = "cleared_count"
        case skippedCount = "skipped_count"
    }
}

private struct ModelDownloadResumePlan {
    var remainingBytes: Int64 = 0
    var resumedBytesByPath: [String: Int64] = [:]
}

/// A download fixed to one revision and, optionally, to catalogue file hashes
/// that are checked independently of what the download host reports.
private struct PinnedDownloadIdentity: Sendable {
    var revision: String?
    var files: [PinnedModelFile]?

    var sha256ByPath: [String: String]? {
        files.map { Dictionary($0.map { ($0.path, $0.sha256.lowercased()) }, uniquingKeysWith: { first, _ in first }) }
    }
}

private struct QueuedModelDownload: Sendable {
    var useHfMirror: Bool
    var downloadOnly: Bool
    var selectedConfig: String?
    var provider: ModelRepositoryProvider
    var repoID: String
    var token: String?
    var pinned: PinnedDownloadIdentity?
    var progress: @Sendable (ModelDownloadProgress) async -> Void
    var order: Int
    var enqueuedAt: Date
}

private enum DownloadPreparationState: Equatable, Sendable {
    case awaiting
    case preflighting
    case ready
}

private struct DownloadQueuePreflightEstimate: Sendable {
    var commitSHA: String
    var totalBytes: Int64
    var remainingBytes: Int64
    var observedBytesByPath: [String: Int64]
}

public enum HuggingFaceMirrorError: LocalizedError {
    case tokenConsentRequired

    public var errorDescription: String? {
        "Confirm sending the Hugging Face token to hf-mirror.com before continuing."
    }
}

public actor ModelDownloadService {
    public static let defaultMaxConcurrentDownloads = 3

    nonisolated let rootURL: URL
    private let httpClient: any ModelDownloadHTTPClient
    private let huggingFaceEndpoint: URL
    private let mirrorResolver: ModelRepositoryResolver
    private let mirrorEndpoint: URL
    private let mirrorAudioPreparer: any AudioResourcePreparing
    private let resolver: ModelRepositoryResolver
    private let store: ModelDownloadStore
    private let downloader: any ModelFileDownloading
    private let metadataPreflight: any ModelMetadataPreflighting
    private let audioPreparer: any AudioResourcePreparing
    private let telemetryLogger: @Sendable (String) -> Void
    private let maxConcurrentDownloads: Int
    private let availableCapacityProvider: @Sendable (URL) -> Int64?
    private let reminderStore: ModelDownloadQueueReminderStore
    private var statuses: [String: ModelDownloadStatus] = [:]
    private var pauseRequestedKeys: Set<String> = []
    private var downloadTokens: [String: String] = [:]
    private var resumeRevisions: [String: String] = [:]
    /// Pins survive pause/resume within this session so a resumed starter
    /// download is still checked against the catalogue.
    private var pinnedDownloads: [String: PinnedDownloadIdentity] = [:]
    /// Catalogue pins by repository ID and commit. They apply to any Hugging
    /// Face download that resolves to a pinned commit, so a starter model is
    /// verified even when resumed after a restart or downloaded from the Dashboard.
    private let catalogPinnedFiles: [String: [String: [PinnedModelFile]]]
    private var checkedUpdateRevisions: [String: String] = [:]
    private var activeTasks: [String: Task<ModelDownloadCompletion, Never>] = [:]
    private var pendingDownloads: [QueuedModelDownload] = []
    private var preparationStates: [String: DownloadPreparationState] = [:]
    private var activePreflightKey: String?
    private var activePreflightTask: Task<Void, Never>?
    private var completionResults: [String: ModelDownloadCompletion] = [:]
    private var completionWaiters: [String: [CheckedContinuation<ModelDownloadCompletion, Never>]] = [:]
    private var recoveryReminders: [String: ModelDownloadRecoveryReminder] = [:]
    private var currentReminders: [String: ModelDownloadRecoveryReminder] = [:]
    private var shutdownReminderKeys: Set<String> = []
    private var isShuttingDown = false
    private var diskReservations: [String: Int64] = [:]
    private var reservationObservedBytes: [String: [String: Int64]] = [:]
    private var nextQueueOrder = 0

    public init(
        rootURL: URL = IronMLXDataRoot.url,
        httpClient: any ModelDownloadHTTPClient = URLSessionModelDownloadHTTPClient(),
        huggingFaceEndpoint: URL = HuggingFaceEndpointOverride.official,
        huggingFaceMirrorEndpoint: URL = URL(string: "https://hf-mirror.com")!,
        modelScopeEndpoint: URL = URL(string: "https://modelscope.cn/api/v1/models")!,
        modelScopeGitEndpoint: URL = URL(string: "https://www.modelscope.cn")!,
        metadataPreflight: any ModelMetadataPreflighting = IronMLXModelMetadataPreflight(),
        fileDownloader: (any ModelFileDownloading)? = nil,
        audioPreparer: (any AudioResourcePreparing)? = nil,
        maxConcurrentDownloads: Int = ModelDownloadService.defaultMaxConcurrentDownloads,
        availableCapacityProvider: (@Sendable (URL) -> Int64?)? = nil,
        catalogPinnedFiles: [String: [String: [PinnedModelFile]]]? = nil,
        telemetryLogger: @escaping @Sendable (String) -> Void = {
            IronMLXAppLogger.info($0)
        }
    ) {
        self.rootURL = rootURL
        self.httpClient = httpClient
        self.huggingFaceEndpoint = huggingFaceEndpoint
        resolver = ModelRepositoryResolver(
            httpClient: httpClient,
            huggingFaceEndpoint: huggingFaceEndpoint,
            modelScopeAPIEndpoint: modelScopeEndpoint,
            modelScopeGitEndpoint: modelScopeGitEndpoint
        )
        mirrorEndpoint = huggingFaceMirrorEndpoint
        mirrorResolver = ModelRepositoryResolver(
            httpClient: httpClient, huggingFaceEndpoint: huggingFaceMirrorEndpoint,
            modelScopeAPIEndpoint: modelScopeEndpoint, modelScopeGitEndpoint: modelScopeGitEndpoint
        )
        mirrorAudioPreparer = audioPreparer ?? AudioResourcePreparationService(
            rootURL: rootURL, httpClient: httpClient, huggingFaceEndpoint: huggingFaceMirrorEndpoint
        )
        store = ModelDownloadStore(rootURL: rootURL)
        reminderStore = ModelDownloadQueueReminderStore(rootURL: rootURL)
        downloader = fileDownloader ?? ProviderModelFileDownloader(httpClient: httpClient)
        self.metadataPreflight = metadataPreflight
        self.audioPreparer = audioPreparer ?? AudioResourcePreparationService(
            rootURL: rootURL, httpClient: httpClient, huggingFaceEndpoint: huggingFaceEndpoint
        )
        self.maxConcurrentDownloads = max(1, maxConcurrentDownloads)
        self.availableCapacityProvider = availableCapacityProvider ?? { url in
            Self.systemAvailableCapacity(at: url)
        }
        self.telemetryLogger = telemetryLogger
        self.catalogPinnedFiles = catalogPinnedFiles ?? Self.bundledCatalogPinnedFiles()

        for reminder in reminderStore.load() {
            let key = Self.taskKey(provider: reminder.provider, repoID: reminder.repoID)
            if reminder.previousStatus == ModelDownloadPhase.paused.rawValue {
                var status = reminder.pausedStatus ?? ModelDownloadStatus(
                    repoID: reminder.repoID, provider: reminder.provider.rawValue,
                    status: ModelDownloadPhase.paused.rawValue, progressPct: 0,
                    enqueuedAt: reminder.enqueuedAt
                )
                status.status = ModelDownloadPhase.paused.rawValue
                status.usedCredential = reminder.usedCredential
                status = Self.restoredProgress(status, store: store)
                status.useHfMirror = reminder.useHfMirror
                statuses[key] = status
                currentReminders[key] = reminder
                currentReminders[key]?.pausedStatus = status
                resumeRevisions[key] = status.commitSHA
            } else {
                recoveryReminders[key] = reminder
            }
            nextQueueOrder = max(nextQueueOrder, reminder.queueOrder + 1)
        }

        // Journals are durable integrity/recovery records, not the current App
        // session's queue history. Recover interrupted writes on launch without
        // flooding the queue UI with every previously completed download.
        _ = store.recoverInterruptedJournals()
    }

    public func searchHuggingFace(
        query: String,
        sort: String,
        token: String?,
        useHfMirror: Bool = false,
        mirrorTokenConfirmed: Bool = false
    ) async throws -> [HuggingFaceSearchResult] {
        if useHfMirror, token?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false, !mirrorTokenConfirmed {
            throw HuggingFaceMirrorError.tokenConsentRequired
        }
        let normalizedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if Self.isCanonicalHuggingFaceRepoID(normalizedQuery) {
            let repository = try await resolveDownloadRepository(
                provider: .huggingFace,
                repoID: normalizedQuery,
                token: token, useHfMirror: useHfMirror
            )
            return [
                HuggingFaceSearchResult(
                    id: repository.repoID,
                    modelId: repository.repoID,
                    sha: repository.commitSHA,
                    downloads: nil,
                    likes: nil,
                    pipelineTag: nil,
                    localState: nil,
                    localCommitSHA: nil
                ),
            ]
        }

        var components = URLComponents(
            url: (useHfMirror ? mirrorEndpoint : huggingFaceEndpoint)
                .appendingPathComponent("api")
                .appendingPathComponent("models"),
            resolvingAgainstBaseURL: false
        )
        components?.queryItems = [
            URLQueryItem(name: "search", value: normalizedQuery),
            URLQueryItem(name: "sort", value: sort),
            URLQueryItem(name: "direction", value: "-1"),
            URLQueryItem(name: "limit", value: "20"),
            URLQueryItem(name: "filter", value: "mlx"),
            URLQueryItem(name: "full", value: "true"),
        ]
        guard let url = components?.url else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url)
        Self.applyHuggingFaceToken(token, to: &request)
        let (data, _) = try await httpClient.data(for: request)
        var results = try JSONDecoder().decode([HuggingFaceSearchResult].self, from: data)
        for index in results.indices
            where results[index].sha.map(ModelSnapshotVerifier.isCommitSHA) != true
        {
            try Task.checkCancellation()
            let repoID = results[index].modelId ?? results[index].id
            do {
                let repository = try await resolveDownloadRepository(
                    provider: .huggingFace,
                    repoID: repoID,
                    token: token, useHfMirror: useHfMirror
                )
                results[index].sha = repository.commitSHA
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                continue
            }
        }
        try Task.checkCancellation()
        return results
    }

    public nonisolated static func isCanonicalHuggingFaceRepoID(_ value: String) -> Bool {
        let components = value.split(separator: "/", omittingEmptySubsequences: false)
        guard components.count == 2 else {
            return false
        }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        return components.allSatisfy { component in
            !component.isEmpty && component.unicodeScalars.allSatisfy(allowed.contains)
        }
    }

    /// `revision` fixes the commit to download. `pinnedFiles` must list every
    /// repository file at that commit; the listing and every downloaded file
    /// are checked against it whichever host serves them.
    public func downloadHuggingFace(
        repoID: String,
        token: String?,
        useHfMirror: Bool = false,
        mirrorTokenConfirmed: Bool = false,
        revision: String? = nil,
        pinnedFiles: [PinnedModelFile]? = nil,
        progress: @escaping @Sendable (ModelDownloadProgress) async -> Void = { _ in }
    ) async -> ModelDownloadCompletion {
        await downloadAndWait(
            provider: .huggingFace,
            repoID: repoID,
            token: token,
            useHfMirror: useHfMirror,
            mirrorTokenConfirmed: mirrorTokenConfirmed,
            pinned: Self.pinnedIdentity(revision: revision, files: pinnedFiles),
            progress: progress
        )
    }

    public func startHuggingFaceDownload(
        repoID: String,
        token: String?,
        useHfMirror: Bool = false,
        mirrorTokenConfirmed: Bool = false,
        revision: String? = nil,
        pinnedFiles: [PinnedModelFile]? = nil,
        progress: @escaping @Sendable (ModelDownloadProgress) async -> Void = { _ in }
    ) -> ModelDownloadStartResponse {
        enqueueDownload(
            provider: .huggingFace,
            repoID: repoID,
            token: token,
            useHfMirror: useHfMirror,
            mirrorTokenConfirmed: mirrorTokenConfirmed,
            pinned: Self.pinnedIdentity(revision: revision, files: pinnedFiles),
            progress: progress
        )
    }

    private static func bundledCatalogPinnedFiles() -> [String: [String: [PinnedModelFile]]] {
        guard let catalog = try? SupportedModelCatalog.bundled(), let starter = catalog.starter else { return [:] }
        var pins: [String: [String: [PinnedModelFile]]] = [:]
        for entry in catalog.entries {
            guard let files = starter.files[entry.id] else { continue }
            pins[entry.hfRepo, default: [:]][entry.metadataRevision.lowercased()] = files
        }
        return pins
    }

    private static func pinnedIdentity(revision: String?, files: [PinnedModelFile]?) -> PinnedDownloadIdentity? {
        revision == nil && files == nil ? nil : PinnedDownloadIdentity(revision: revision?.lowercased(), files: files)
    }

    public func startModelScopeDownload(repoID: String) async -> ModelDownloadStartResponse {
        enqueueDownload(
            provider: .modelScope,
            repoID: repoID,
            token: nil,
            progress: { _ in }
        )
    }

    /// Resolves upstream metadata without enqueuing downloads or changing local refs.
    public func checkModelUpdate(
        provider: ModelRepositoryProvider, repoID: String, token: String? = nil
    ) async -> ModelUpdateCheckResult {
        let key = Self.taskKey(provider: provider, repoID: repoID)
        checkedUpdateRevisions[key] = nil
        do {
            let repository = try await resolveCurrentRepository(provider: provider, repoID: repoID, token: token)
            let root = try store.repositoryRoot(provider: provider, repoID: repoID)
            let ref = root.appendingPathComponent("refs").appendingPathComponent(provider.mutableRevision)
            let commit = try String(contentsOf: ref, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard ModelSnapshotVerifier.isCommitSHA(commit),
                  FileManager.default.fileExists(atPath: try store.snapshotURL(
                    provider: provider, repoID: repoID, commitSHA: commit
                  ).path)
            else { throw RepositoryResolutionError.notFound(repoID) }
            let available = commit != repository.commitSHA
            if available { checkedUpdateRevisions[key] = repository.commitSHA }
            return ModelUpdateCheckResult(
                success: true, provider: provider.rawValue, repoID: repoID,
                localCommitSHA: commit, remoteCommitSHA: repository.commitSHA, updateAvailable: available
            )
        } catch {
            return ModelUpdateCheckResult(
                success: false, provider: provider.rawValue, repoID: repoID,
                error: error.localizedDescription, code: "model_update_check_failed"
            )
        }
    }

    /// Only an explicitly checked immutable revision can be downloaded as an update.
    public func startModelUpdateDownload(
        provider: ModelRepositoryProvider, repoID: String, commitSHA: String, token: String? = nil
    ) -> ModelDownloadStartResponse {
        let key = Self.taskKey(provider: provider, repoID: repoID)
        guard checkedUpdateRevisions[key] == commitSHA,
              !downloadIsBusy(key: key), statuses[key]?.status != ModelDownloadPhase.paused.rawValue
        else {
            return ModelDownloadStartResponse(
                success: false, status: "error", repoID: repoID,
                error: "Check for updates again or finish the existing download task.",
                code: "model_update_not_available"
            )
        }
        let previousRevision = resumeRevisions[key]
        resumeRevisions[key] = commitSHA
        let response = enqueueDownload(provider: provider, repoID: repoID, token: token, progress: { _ in })
        if response.success { checkedUpdateRevisions[key] = nil }
        else { resumeRevisions[key] = previousRevision }
        return response
    }

    /// Bytes of an unfinished download already on disk (finished files and
    /// committed partial prefixes), e.g. to show a paused task after a restart.
    public func recoverableDownloadBytes(provider: ModelRepositoryProvider, repoID: String, commitSHA: String) -> Int64 {
        (try? store.recoverableStagingBytes(provider: provider, repoID: repoID, commitSHA: commitSHA)) ?? 0
    }

    public func pauseDownload(provider: ModelRepositoryProvider, repoID: String) -> Bool {
        let key = Self.taskKey(provider: provider, repoID: repoID)
        guard let status = statuses[key], Self.isActiveStatus(status.status) else { return false }
        pauseRequestedKeys.insert(key)
        statuses[key]?.status = ModelDownloadPhase.pausing.rawValue
        updateCurrentReminderStatus(key: key, status: ModelDownloadPhase.paused.rawValue)
        if cancelDownload(provider: provider, repoID: repoID) { return true }
        pauseRequestedKeys.remove(key)
        statuses[key] = status
        updateCurrentReminderStatus(key: key, status: status.status)
        return false
    }

    public func resumeDownload(
        provider: ModelRepositoryProvider, repoID: String, token: String? = nil,
        downloadOnly: Bool = false, selectedConfig: String? = nil, mirrorTokenConfirmed: Bool = false
    ) -> ModelDownloadStartResponse {
        let key = Self.taskKey(provider: provider, repoID: repoID)
        guard let status = statuses[key], !Self.isActiveStatus(status.status),
              status.status != ModelDownloadPhase.completed.rawValue, !downloadIsBusy(key: key)
        else {
            return ModelDownloadStartResponse(
                success: false, status: "error", repoID: repoID,
                error: "The download is still stopping or cannot be resumed.", code: "download_not_resumable"
            )
        }
        if downloadOnly, status.downloadOnly != true, status.canContinueDownload != true {
            return ModelDownloadStartResponse(
                success: false, status: "error", repoID: repoID,
                error: "Only a runtime incompatibility rejection can be continued as a file download.",
                code: "download_only_not_allowed"
            )
        }
        if let choices = status.variantConfigs, !choices.contains(selectedConfig ?? status.selectedConfig ?? "") {
            return ModelDownloadStartResponse(success: false, status: "error", repoID: repoID,
                error: "Choose a model variant.", code: "variant_required")
        }
        let credential = token?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveToken = credential?.isEmpty == false ? credential : downloadTokens[key]
        if status.usedCredential == true, effectiveToken == nil {
            return ModelDownloadStartResponse(
                success: false, status: "error", repoID: repoID,
                error: "Enter the Hugging Face token to resume this download.", code: "download_token_required"
            )
        }
        resumeRevisions[key] = status.commitSHA
        return enqueueDownload(provider: provider, repoID: repoID, token: effectiveToken,
                               useHfMirror: status.useHfMirror == true,
                               mirrorTokenConfirmed: mirrorTokenConfirmed || (credential?.isEmpty != false && downloadTokens[key] != nil),
                               downloadOnly: downloadOnly || status.downloadOnly == true,
                               selectedConfig: selectedConfig ?? status.selectedConfig,
                               pinned: pinnedDownloads[key], progress: { _ in })
    }

    public func deleteDownload(provider: ModelRepositoryProvider, repoID: String) -> ModelDownloadCleanupResult {
        var result = ModelDownloadCleanupResult()
        let key = Self.taskKey(provider: provider, repoID: repoID)
        guard let status = statuses[key] else { return result }
        guard !Self.isActiveStatus(status.status), !downloadIsBusy(key: key) else {
            result.skippedCount = 1
            return result
        }
        do {
            if status.status != ModelDownloadPhase.completed.rawValue {
                try store.clearIncompleteDownloads(provider: provider, repoID: repoID)
            }
            let reminders = (Array(currentReminders.values) + Array(recoveryReminders.values)).filter {
                Self.taskKey(provider: $0.provider, repoID: $0.repoID) != key
            }
            try reminderStore.save(reminders)
            statuses[key] = nil
            completionResults[key] = nil
            currentReminders[key] = nil
            recoveryReminders[key] = nil
            downloadTokens[key] = nil
            resumeRevisions[key] = nil
            pinnedDownloads[key] = nil
            pauseRequestedKeys.remove(key)
            persistReminderState()
            result.clearedCount = 1
        } catch {
            result.success = false
            result.failures.append(.init(provider: provider.rawValue, repoID: repoID, error: error.localizedDescription))
        }
        return result
    }

    private func downloadIsBusy(key: String) -> Bool {
        activeTasks[key] != nil || preparationStates[key] != nil || activePreflightKey == key
            || pendingDownloads.contains { Self.taskKey(provider: $0.provider, repoID: $0.repoID) == key }
    }

    public func cancelDownload(provider: ModelRepositoryProvider, repoID: String) -> Bool {
        let key = Self.taskKey(provider: provider, repoID: repoID)
        if activePreflightKey == key {
            activePreflightTask?.cancel()
            return true
        }
        if let index = pendingDownloads.firstIndex(where: { Self.taskKey(provider: $0.provider, repoID: $0.repoID) == key }) {
            let request = pendingDownloads.remove(at: index)
            preparationStates[key] = nil
            releaseDiskReservation(key: key)
            setFailureStatus(
                key: key,
                provider: request.provider,
                repoID: request.repoID,
                journal: nil,
                phase: .cancelled,
                code: "cancelled",
                message: "Download cancelled."
            )
            finishQueuedTask(
                key: key,
                result: failure(message: "Download cancelled.", code: "cancelled", repoID: request.repoID)
            )
            refreshQueuePositions()
            pumpPreflightQueue()
            pumpDownloadQueue()
            return true
        }
        guard let task = activeTasks[key] else {
            return false
        }
        task.cancel()
        return true
    }

    public func cancelAllDownloads() {
        isShuttingDown = true
        shutdownReminderKeys.formUnion(currentReminders.keys)
        persistReminderState()
        activePreflightTask?.cancel()
        for task in activeTasks.values {
            task.cancel()
        }
    }

    public func downloadStatuses() -> [ModelDownloadStatus] {
        sortedStatuses()
    }

    public func downloadQueueSnapshot() -> ModelDownloadQueueSnapshot {
        ModelDownloadQueueSnapshot(
            maxConcurrent: maxConcurrentDownloads,
            activeCount: activeTasks.count,
            queuedCount: pendingDownloads.count,
            tasks: sortedStatuses(),
            recoveryReminders: recoveryReminders.values.sorted { $0.queueOrder < $1.queueOrder }
        )
    }

    @discardableResult
    public func clearFinishedDownloads() -> ModelDownloadCleanupResult {
        var result = ModelDownloadCleanupResult()
        let finishedKeys = statuses.compactMap { key, status in
            Self.isActiveStatus(status.status) || status.status == ModelDownloadPhase.paused.rawValue ? nil : key
        }
        for key in finishedKeys {
            // A terminal status can appear before its task releases the lock.
            // No await between this check, disk cleanup and removing the record:
            // a new download of the same repository cannot reuse these files.
            guard activeTasks[key] == nil, preparationStates[key] == nil,
                  activePreflightKey != key,
                  !pendingDownloads.contains(where: { Self.taskKey(provider: $0.provider, repoID: $0.repoID) == key })
            else {
                result.skippedCount += 1
                continue
            }
            guard let status = statuses[key] else { continue }
            do {
                if status.status != ModelDownloadPhase.completed.rawValue {
                    guard let provider = ModelRepositoryProvider(rawValue: status.provider) else {
                        throw ModelSnapshotVerificationError.identityMismatch("unknown download provider")
                    }
                    try store.clearIncompleteDownloads(provider: provider, repoID: status.repoID)
                }
                statuses[key] = nil
                completionResults[key] = nil
                currentReminders[key] = nil
                recoveryReminders[key] = nil
                downloadTokens[key] = nil
                resumeRevisions[key] = nil
                pinnedDownloads[key] = nil
                result.clearedCount += 1
            } catch {
                result.success = false
                result.failures.append(.init(
                    provider: status.provider, repoID: status.repoID, error: error.localizedDescription
                ))
            }
        }
        persistReminderState()
        return result
    }

    public func dismissRecoveryReminders(provider: ModelRepositoryProvider?, repoID: String?) {
        if let provider, let repoID {
            recoveryReminders[Self.taskKey(provider: provider, repoID: repoID)] = nil
        } else if provider == nil, repoID == nil {
            recoveryReminders.removeAll()
        } else {
            return
        }
        persistReminderState()
    }

    private func downloadAndWait(
        provider: ModelRepositoryProvider,
        repoID rawRepoID: String,
        token: String?,
        useHfMirror: Bool = false,
        mirrorTokenConfirmed: Bool = false,
        pinned: PinnedDownloadIdentity? = nil,
        progress: @escaping @Sendable (ModelDownloadProgress) async -> Void
    ) async -> ModelDownloadCompletion {
        let response = enqueueDownload(
            provider: provider,
            repoID: rawRepoID,
            token: token,
            useHfMirror: useHfMirror,
            mirrorTokenConfirmed: mirrorTokenConfirmed,
            pinned: pinned,
            progress: progress
        )
        guard response.success else {
            return failure(
                message: response.error ?? "Download could not be queued.",
                code: response.code,
                repoID: response.repoID
            )
        }
        let key = Self.taskKey(provider: provider, repoID: response.repoID)
        if let result = completionResults[key] {
            return result
        }
        return await withCheckedContinuation { continuation in
            completionWaiters[key, default: []].append(continuation)
        }
    }

    private func enqueueDownload(
        provider: ModelRepositoryProvider,
        repoID rawRepoID: String,
        token: String?,
        useHfMirror: Bool = false,
        mirrorTokenConfirmed: Bool = false,
        downloadOnly: Bool = false,
        selectedConfig: String? = nil,
        pinned requestedPins: PinnedDownloadIdentity? = nil,
        progress: @escaping @Sendable (ModelDownloadProgress) async -> Void
    ) -> ModelDownloadStartResponse {
        let repoID = rawRepoID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !isShuttingDown else {
            return ModelDownloadStartResponse(
                success: false,
                status: "error",
                repoID: repoID,
                error: "The application is shutting down.",
                code: "app_shutting_down"
            )
        }
        guard isValidRepoID(repoID) else {
            return ModelDownloadStartResponse(
                success: false,
                status: "error",
                repoID: repoID,
                error: "repo_id must be organization/model",
                code: "invalid_repo_id"
            )
        }
        if let revision = requestedPins?.revision, !ModelSnapshotVerifier.isCommitSHA(revision) {
            return ModelDownloadStartResponse(
                success: false,
                status: "error",
                repoID: repoID,
                error: "revision must be a full commit SHA",
                code: "invalid_revision"
            )
        }
        let key = Self.taskKey(provider: provider, repoID: repoID)
        if requestedPins != nil, activeTasks[key] != nil || preparationStates[key] != nil {
            // The running task may target another commit without these pins,
            // and its progress goes to another caller; never adopt its result.
            return ModelDownloadStartResponse(
                success: false,
                status: "error",
                repoID: repoID,
                error: "Another download of this model is in progress.",
                code: "starter_download_busy"
            )
        }
        if activeTasks[key] != nil || preparationStates[key] != nil {
            return ModelDownloadStartResponse(
                success: true,
                status: statuses[key]?.status ?? ModelDownloadPhase.queued.rawValue,
                repoID: repoID,
                error: nil,
                code: "download_already_queued",
                queuePosition: statuses[key]?.queuePosition
            )
        }

        let source = provider == .huggingFace && (statuses[key]?.status == ModelDownloadPhase.paused.rawValue
            ? statuses[key]?.useHfMirror == true : useHfMirror)
        if source, token?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false, !mirrorTokenConfirmed {
            return ModelDownloadStartResponse(success: false, status: "error", repoID: repoID,
                error: HuggingFaceMirrorError.tokenConsentRequired.localizedDescription, code: "mirror_token_consent_required")
        }
        completionResults[key] = nil
        recoveryReminders[key] = nil
        let pinned = requestedPins
            ?? (statuses[key]?.status == ModelDownloadPhase.paused.rawValue ? pinnedDownloads[key] : nil)
        pinnedDownloads[key] = pinned
        let credential = token?.trimmingCharacters(in: .whitespacesAndNewlines)
        if statuses[key]?.status == ModelDownloadPhase.paused.rawValue {
            resumeRevisions[key] = statuses[key]?.commitSHA
        }
        downloadTokens[key] = credential?.isEmpty == false ? credential : nil
        let request = QueuedModelDownload(
            useHfMirror: source,
            downloadOnly: downloadOnly || (statuses[key]?.status == ModelDownloadPhase.paused.rawValue && statuses[key]?.downloadOnly == true),
            selectedConfig: selectedConfig ?? (statuses[key]?.status == "paused" ? statuses[key]?.selectedConfig : nil),
            provider: provider,
            repoID: repoID,
            token: credential?.isEmpty == false ? credential : nil,
            pinned: pinned,
            progress: progress,
            order: nextQueueOrder,
            enqueuedAt: Date()
        )
        nextQueueOrder += 1
        pendingDownloads.append(request)
        preparationStates[key] = .awaiting
        setStatus(
            key: key,
            provider: provider,
            repoID: repoID,
            phase: .queued,
            progressPct: statuses[key]?.progressPct ?? 0,
            commitSHA: resumeRevisions[key],
            enqueuedAt: request.enqueuedAt,
            downloadOnly: request.downloadOnly
        )
        statuses[key]?.selectedConfig = request.selectedConfig
        statuses[key]?.useHfMirror = source
        currentReminders[key] = ModelDownloadRecoveryReminder(
            provider: provider,
            repoID: repoID,
            queueOrder: request.order,
            previousStatus: ModelDownloadPhase.queued.rawValue,
            usedCredential: request.token != nil,
            enqueuedAt: request.enqueuedAt
        )
        currentReminders[key]?.useHfMirror = source
        refreshQueuePositions()
        persistReminderState()
        pumpPreflightQueue()
        pumpDownloadQueue()
        return ModelDownloadStartResponse(
            success: true,
            status: statuses[key]?.status ?? ModelDownloadPhase.queued.rawValue,
            repoID: repoID,
            error: nil,
            code: nil,
            queuePosition: statuses[key]?.queuePosition
        )
    }

    private func pumpPreflightQueue() {
        guard !isShuttingDown,
              activePreflightTask == nil,
              let request = pendingDownloads.first(where: {
                  preparationStates[Self.taskKey(provider: $0.provider, repoID: $0.repoID)] == .awaiting
              })
        else {
            return
        }
        let key = Self.taskKey(provider: request.provider, repoID: request.repoID)
        preparationStates[key] = .preflighting
        activePreflightKey = key
        setStatus(
            key: key,
            provider: request.provider,
            repoID: request.repoID,
            phase: .preflighting,
            enqueuedAt: request.enqueuedAt
        )
        updateCurrentReminderStatus(key: key, status: ModelDownloadPhase.preflighting.rawValue)
        refreshQueuePositions()
        let task = Task {
            do {
                let estimate = try await self.preflightQueuedDownload(request)
                self.finishQueuePreflight(key: key, estimate: estimate, error: nil)
            } catch {
                self.finishQueuePreflight(key: key, estimate: nil, error: error)
            }
        }
        activePreflightTask = task
    }

    private func preflightQueuedDownload(
        _ request: QueuedModelDownload
    ) async throws -> DownloadQueuePreflightEstimate {
        try Task.checkCancellation()
        let (repository, _) = try await resolvePinnedDownload(
            provider: request.provider,
            repoID: request.repoID,
            token: request.token, useHfMirror: request.useHfMirror,
            pinned: request.pinned
        )
        let staging = try store.stagingSnapshotURL(
            provider: request.provider,
            repoID: request.repoID,
            commitSHA: repository.commitSHA
        )
        let published = try store.snapshotURL(provider: request.provider, repoID: request.repoID, commitSHA: repository.commitSHA)
        let publishedManifest = try? ModelSnapshotVerifier().loadManifest(at: published)
        let publishedFiles: [String: ModelSnapshotFile]
        if let manifest = publishedManifest, manifest.provider == request.provider,
           manifest.repoID == request.repoID, manifest.commitSHA == repository.commitSHA {
            publishedFiles = Dictionary(uniqueKeysWithValues: manifest.files.map { ($0.path, $0) })
        } else { publishedFiles = [:] }
        var totalBytes: Int64 = 0
        var remainingBytes: Int64 = 0
        var observedBytesByPath: [String: Int64] = [:]
        let hasComponentManifest = repository.files.contains { $0.path == "model_manifest.json" }
        let downloadableFiles = repository.files.filter { file in
            file.isWeight || Self.isRuntimeMetadata(file)
                || (repository.repoID == "aac6fef/laya-multilingual-mlx"
                    && Self.isLayaAttribution(file))
                || (hasComponentManifest
                    && TTSModelDownloadProfile.isPotentialAuxiliary(file))
        }
        for file in downloadableFiles {
            try Task.checkCancellation()
            guard file.size >= 0 else {
                throw DownloadFailure(
                    repoID: request.repoID,
                    code: "repo_size_invalid",
                    message: "Repository \(request.repoID) reports an invalid file size."
                )
            }
            let totalResult = totalBytes.addingReportingOverflow(file.size)
            guard !totalResult.overflow else {
                throw DownloadFailure(
                    repoID: request.repoID,
                    code: "repo_size_overflow",
                    message: "Repository \(request.repoID) reports an invalid total file size."
                )
            }
            totalBytes = totalResult.partialValue

            var existing: Int64 = 0
            if let sha256 = file.sha256,
               sha256.count == 64,
               sha256.allSatisfy(\.isHexDigit)
            {
                let destination = try ModelSnapshotVerifier.safeFileURL(path: file.path, beneath: staging)
                existing = recoverableBytes(
                    destination: destination,
                    identity: ModelPartialIdentity(
                        provider: request.provider,
                        repoID: request.repoID,
                        commitSHA: repository.commitSHA,
                        path: file.path,
                        expectedSize: file.size,
                        expectedSHA256: sha256,
                        etag: file.etag
                    )
                )
            }
            // Existing published weights can be cloned during component repair.
            // Recheck hashes before cloning and reserve any rejected bytes later.
            if file.isWeight, let old = publishedFiles[file.path], old.size == file.size,
               old.sha256 == file.sha256?.lowercased(),
               let url = try? ModelSnapshotVerifier.safeFileURL(path: file.path, beneath: published),
               let identity = try? ModelSnapshotVerifier.fileIdentity(of: url), identity.size == file.size {
                existing = max(existing, file.size)
            }
            observedBytesByPath[file.path] = existing
            let remainingResult = remainingBytes.addingReportingOverflow(max(0, file.size - existing))
            guard !remainingResult.overflow else {
                throw DownloadFailure(
                    repoID: request.repoID,
                    code: "repo_size_overflow",
                    message: "Repository \(request.repoID) reports an invalid total file size."
                )
            }
            remainingBytes = remainingResult.partialValue
        }
        return DownloadQueuePreflightEstimate(
            commitSHA: repository.commitSHA,
            totalBytes: totalBytes,
            remainingBytes: try reservedBytesIncludingAudio(remainingBytes, required: hasComponentManifest, repoID: request.repoID),
            observedBytesByPath: observedBytesByPath
        )
    }

    private func finishQueuePreflight(
        key: String,
        estimate: DownloadQueuePreflightEstimate?,
        error: (any Error)?
    ) {
        guard activePreflightKey == key else {
            return
        }
        activePreflightKey = nil
        activePreflightTask = nil
        guard let index = pendingDownloads.firstIndex(where: {
            Self.taskKey(provider: $0.provider, repoID: $0.repoID) == key
        }) else {
            pumpPreflightQueue()
            return
        }
        let request = pendingDownloads[index]

        do {
            if let error {
                throw error
            }
            guard let estimate else {
                throw CancellationError()
            }
            try reserveDisk(
                key: key,
                remainingBytes: estimate.remainingBytes,
                observedBytesByPath: estimate.observedBytesByPath
            )
            preparationStates[key] = .ready
            setStatus(
                key: key,
                provider: request.provider,
                repoID: request.repoID,
                phase: .queued,
                commitSHA: estimate.commitSHA,
                totalBytes: estimate.totalBytes,
                remainingBytes: estimate.remainingBytes,
                enqueuedAt: request.enqueuedAt
            )
            updateCurrentReminderStatus(key: key, status: ModelDownloadPhase.queued.rawValue)
        } catch {
            pendingDownloads.remove(at: index)
            preparationStates[key] = nil
            releaseDiskReservation(key: key)
            let failure = queuePreflightFailure(error: error, repoID: request.repoID)
            setFailureStatus(
                key: key,
                provider: request.provider,
                repoID: request.repoID,
                journal: nil,
                phase: error is CancellationError ? .cancelled : .rejected,
                code: failure.code,
                message: failure.error ?? "Download preflight failed."
            )
            finishQueuedTask(key: key, result: failure)
        }
        refreshQueuePositions()
        persistReminderState()
        pumpDownloadQueue()
        pumpPreflightQueue()
    }

    private func pumpDownloadQueue() {
        IronMLXAppLogger.debug("Download queue scheduling: active=\(activeTasks.count), pending=\(pendingDownloads.count)")
        guard !isShuttingDown else {
            return
        }
        while activeTasks.count < maxConcurrentDownloads,
              let request = pendingDownloads.first
        {
            let key = Self.taskKey(provider: request.provider, repoID: request.repoID)
            guard preparationStates[key] == .ready else {
                return
            }
            do {
                try validateDiskReservations()
            } catch {
                pendingDownloads.removeFirst()
                preparationStates[key] = nil
                releaseDiskReservation(key: key)
                let result = queuePreflightFailure(error: error, repoID: request.repoID)
                setFailureStatus(
                    key: key,
                    provider: request.provider,
                    repoID: request.repoID,
                    journal: nil,
                    phase: .rejected,
                    code: result.code,
                    message: result.error ?? "Insufficient disk space."
                )
                finishQueuedTask(key: key, result: result)
                refreshQueuePositions()
                continue
            }

            pendingDownloads.removeFirst()
            preparationStates[key] = nil
            refreshQueuePositions()
            updateCurrentReminderStatus(key: key, status: ModelDownloadPhase.resolving.rawValue)
            persistReminderState()
            let task = Task {
                await self.executeDownload(
                    provider: request.provider,
                    repoID: request.repoID,
                    token: request.token,
                    useHfMirror: request.useHfMirror,
                    downloadOnly: request.downloadOnly,
                    selectedConfig: request.selectedConfig,
                    pinned: request.pinned,
                    progress: request.progress
                )
            }
            activeTasks[key] = task
            Task {
                let result = await task.value
                self.finishActiveDownload(key: key, result: result)
            }
        }
    }

    private func finishActiveDownload(key: String, result: ModelDownloadCompletion) {
        activeTasks[key] = nil
        releaseDiskReservation(key: key)
        finishQueuedTask(key: key, result: result)
        pumpDownloadQueue()
        pumpPreflightQueue()
    }

    private func finishQueuedTask(key: String, result: ModelDownloadCompletion) {
        let wasPaused = pauseRequestedKeys.remove(key) != nil && !result.success
        let completion = wasPaused
            ? failure(message: "Download paused.", code: "paused", repoID: statuses[key]?.repoID ?? "") : result
        completionResults[key] = completion
        if !result.success, let status = statuses[key] {
            statuses[key] = Self.restoredProgress(status, store: store)
        }
        if wasPaused {
            statuses[key]?.status = ModelDownloadPhase.paused.rawValue
            statuses[key]?.error = nil
            statuses[key]?.errorCode = nil
            statuses[key]?.queuePosition = nil
            resumeRevisions[key] = statuses[key]?.commitSHA
            updateCurrentReminderStatus(key: key, status: ModelDownloadPhase.paused.rawValue)
        } else if !shutdownReminderKeys.contains(key) {
            currentReminders[key] = nil
        }
        if result.success {
            downloadTokens[key] = nil
            resumeRevisions[key] = nil
            pinnedDownloads[key] = nil
        }
        persistReminderState()
        let waiters = completionWaiters.removeValue(forKey: key) ?? []
        for waiter in waiters {
            waiter.resume(returning: completion)
        }
    }

    private func queuePreflightFailure(error: any Error, repoID: String) -> ModelDownloadCompletion {
        if error is CancellationError {
            return failure(message: "Download cancelled.", code: "cancelled", repoID: repoID)
        }
        if let failure = error as? DownloadFailure {
            return self.failure(message: failure.message, code: failure.code, repoID: repoID)
        }
        if let resourceError = error as? ModelResourcePreflightError {
            let code: String
            switch resourceError {
            case .insufficientDisk:
                code = "insufficient_disk"
            case .insufficientMemory:
                code = "insufficient_memory"
            }
            return failure(message: resourceError.localizedDescription, code: code, repoID: repoID)
        }
        return failure(message: error.localizedDescription, code: "download_failed", repoID: repoID)
    }

    private func reserveDisk(
        key: String,
        remainingBytes: Int64,
        observedBytesByPath: [String: Int64]
    ) throws {
        let previous = diskReservations.removeValue(forKey: key) ?? 0
        defer {
            if diskReservations[key] == nil, previous > 0 {
                diskReservations[key] = previous
            }
        }
        let reserved = diskReservations.values.reduce(Int64(0)) { total, value in
            let result = total.addingReportingOverflow(value)
            return result.overflow ? Int64.max : result.partialValue
        }
        let candidateResult = reserved.addingReportingOverflow(max(0, remainingBytes))
        let withSafety = candidateResult.partialValue.addingReportingOverflow(ModelResourcePreflight.diskSafetyBytes)
        let required = candidateResult.overflow || withSafety.overflow ? Int64.max : withSafety.partialValue
        if let available = availableCapacityProvider(rootURL), required > available {
            throw ModelResourcePreflightError.insufficientDisk(required: required, available: available)
        }
        diskReservations[key] = max(0, remainingBytes)
        reservationObservedBytes[key] = observedBytesByPath
    }

    private func validateDiskReservations() throws {
        let reserved = diskReservations.values.reduce(Int64(0)) { total, value in
            let result = total.addingReportingOverflow(value)
            return result.overflow ? Int64.max : result.partialValue
        }
        let withSafety = reserved.addingReportingOverflow(ModelResourcePreflight.diskSafetyBytes)
        let required = withSafety.overflow ? Int64.max : withSafety.partialValue
        if let available = availableCapacityProvider(rootURL), required > available {
            throw ModelResourcePreflightError.insufficientDisk(required: required, available: available)
        }
    }

    private func adjustDiskReservation(
        key: String,
        remainingBytes: Int64,
        observedBytesByPath: [String: Int64]
    ) throws {
        try reserveDisk(
            key: key,
            remainingBytes: remainingBytes,
            observedBytesByPath: observedBytesByPath
        )
    }

    private func consumeDiskReservation(key: String, path: String, availableBytes: Int64) {
        guard var reservation = diskReservations[key] else {
            return
        }
        var observed = reservationObservedBytes[key] ?? [:]
        let previous = observed[path] ?? 0
        let current = max(previous, availableBytes)
        reservation = max(0, reservation - max(0, current - previous))
        observed[path] = current
        diskReservations[key] = reservation
        reservationObservedBytes[key] = observed
        statuses[key]?.remainingBytes = reservation
    }

    private func releaseDiskReservation(key: String) {
        diskReservations[key] = nil
        reservationObservedBytes[key] = nil
    }

    private func refreshQueuePositions() {
        for (index, request) in pendingDownloads.enumerated() {
            let key = Self.taskKey(provider: request.provider, repoID: request.repoID)
            statuses[key]?.queuePosition = index + 1
        }
        for key in activeTasks.keys {
            statuses[key]?.queuePosition = nil
        }
    }

    /// Paused/failed Rust transfers may retain only a committed prefix, while
    /// completed files later in the queue are already fully reusable.
    private static func restoredProgress(_ status: ModelDownloadStatus, store: ModelDownloadStore) -> ModelDownloadStatus {
        guard let total = status.totalBytes, total > 0,
              let commit = status.commitSHA,
              let provider = ModelRepositoryProvider(rawValue: status.provider),
              let recovered = try? store.recoverableStagingBytes(provider: provider, repoID: status.repoID, commitSHA: commit)
        else { return status }
        var corrected = status
        let completed = min(total, recovered)
        corrected.remainingBytes = total - completed
        corrected.progressPct = Double(completed) / Double(total) * 100
        return corrected
    }

    private func sortedStatuses() -> [ModelDownloadStatus] {
        statuses.values.sorted {
            let lhsActive = Self.isActiveStatus($0.status)
            let rhsActive = Self.isActiveStatus($1.status)
            if lhsActive != rhsActive {
                return lhsActive
            }
            if let lhsPosition = $0.queuePosition, let rhsPosition = $1.queuePosition,
               lhsPosition != rhsPosition
            {
                return lhsPosition < rhsPosition
            }
            return ($0.enqueuedAt ?? .distantPast) > ($1.enqueuedAt ?? .distantPast)
        }
    }

    private static func isActiveStatus(_ status: String) -> Bool {
        guard let phase = ModelDownloadPhase(rawValue: status) else {
            return false
        }
        return phase.isActive
    }

    private func updateCurrentReminderStatus(key: String, status: String) {
        guard var reminder = currentReminders[key] else {
            return
        }
        reminder.previousStatus = status
        if pauseRequestedKeys.contains(key) || status == ModelDownloadPhase.paused.rawValue {
            reminder.previousStatus = ModelDownloadPhase.paused.rawValue
            reminder.pausedStatus = statuses[key]
            reminder.pausedStatus?.status = ModelDownloadPhase.paused.rawValue
            reminder.pausedStatus?.queuePosition = nil
        } else {
            reminder.pausedStatus = nil
        }
        currentReminders[key] = reminder
        persistReminderState()
    }

    private func persistReminderState() {
        let reminders = Array(recoveryReminders.values) + Array(currentReminders.values)
        do {
            try reminderStore.save(reminders.sorted { $0.queueOrder < $1.queueOrder })
        } catch {
            telemetryLogger("model_download_reminder_persist_failed error=\(error.localizedDescription)")
        }
    }

    private func executeDownload(
        provider: ModelRepositoryProvider,
        repoID: String,
        token: String?,
        useHfMirror: Bool,
        downloadOnly: Bool,
        selectedConfig: String?,
        pinned requestedPins: PinnedDownloadIdentity?,
        progress: @escaping @Sendable (ModelDownloadProgress) async -> Void
    ) async -> ModelDownloadCompletion {
        var pinned = requestedPins
        let key = Self.taskKey(provider: provider, repoID: repoID)
        let telemetry = ModelDownloadTelemetryTracker(
            provider: provider,
            repoID: repoID,
            logger: telemetryLogger
        )
        await telemetry.start()
        setStatus(key: key, provider: provider, repoID: repoID, phase: .resolving)
        var journal: ModelDownloadJournal?

        do {
            let repositoryLock = try store.acquireRepositoryLock(provider: provider, repoID: repoID)
            defer { withExtendedLifetime(repositoryLock) {} }
            let (repository, effectivePins) = try await resolvePinnedDownload(
                provider: provider, repoID: repoID, token: token, useHfMirror: useHfMirror, pinned: requestedPins
            )
            pinned = effectivePins
            setStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                phase: .preflighting,
                commitSHA: repository.commitSHA
            )

            let finalSnapshot = try store.snapshotURL(
                provider: provider,
                repoID: repoID,
                commitSHA: repository.commitSHA
            )
            if FileManager.default.fileExists(atPath: finalSnapshot.path) {
                let verifier = ModelSnapshotVerifier()
                if var manifest = try? verifier.verifyStructure(
                    snapshot: finalSnapshot,
                    expectedProvider: provider,
                    expectedRepoID: repoID
                ),
                   let record = try? verifier.loadIntegrityRecord(at: finalSnapshot),
                   record.provider == provider,
                   record.repoID == repoID,
                   record.commitSHA == repository.commitSHA,
                   record.state == .verified,
                   snapshotContainsRepositoryWeights(manifest, repository: repository, snapshot: finalSnapshot)
                {
                    if manifest.compatibility.modelType == "breeze_tts",
                       BreezeTTSModelSupport.isSupportedSnapshot(at: finalSnapshot) {
                        guard BreezeTTSModelSupport.missingFiles(in: finalSnapshot).isEmpty,
                              manifest.files.contains(where: { $0.path == BreezeTTSModelSupport.codecWeight }) else {
                            throw DownloadFailure(repoID: repoID, code: "incomplete_breeze_resources",
                                message: "Breeze speech codec is absent from this snapshot. Remove the incomplete snapshot and download the model again.")
                        }
                    }
                    // A download-only snapshot becomes runnable only when the
                    // current backend's metadata preflight accepts it; the
                    // manifest is then rewritten from that result.
                    if manifest.compatibility.downloadOnly == true,
                       !manifest.usesCustomConfiguration,
                       let compatibility = try? await metadataPreflight.validate(metadataDirectory: finalSnapshot),
                       compatibility.modelType == manifest.compatibility.modelType,
                       ["embedding_gemma2", "qwen3_asr", "nemotron_diarization", "inkling2", "inkling2_loop", "breeze_tts"].contains(manifest.compatibility.modelType)
                        || snapshotIsRunnable(manifest, as: compatibility) {
                        manifest.compatibility = ModelSnapshotCompatibility(
                            modelType: compatibility.modelType, artifactRole: compatibility.artifactRole,
                            quantizationMode: compatibility.quantization?.mode,
                            quantizationBits: compatibility.quantization?.bits,
                            quantizationGroupSize: compatibility.quantization?.groupSize
                        )
                        try store.writeManifest(manifest, to: finalSnapshot)
                    }
                    if manifest.compatibility.artifactRole == "tts", manifest.compatibility.modelType != "breeze_tts" {
                        try await prepareAudio(snapshot: finalSnapshot, repository: repository, token: token, key: key)
                    }
                    try store.updateRef(for: manifest)
                    setStatus(
                        key: key,
                        provider: provider,
                        repoID: repoID,
                        phase: .completed,
                        progressPct: 100,
                        commitSHA: repository.commitSHA
                    )
                    await telemetry.finish(outcome: "already_present")
                    statuses[key]?.downloadOnly = manifest.compatibility.downloadOnly
                    return success(repoID: repoID, downloadOnly: manifest.compatibility.downloadOnly == true)
                }
            }

            let staging = try store.prepareStaging(
                provider: provider,
                repoID: repoID,
                commitSHA: repository.commitSHA
            )
            journal = ModelDownloadJournal(
                provider: provider,
                repoID: repoID,
                requestedRevision: repository.requestedRevision,
                commitSHA: repository.commitSHA,
                phase: .preflighting
            )
            journal?.downloadOnly = downloadOnly
            journal?.selectedConfig = selectedConfig
            try store.writeJournal(journal!)

            let inventory = Set(repository.files.map(\.path))
            let customLayout = inventory.isDisjoint(with: ["config.json", "model_index.json", "mlx_config.json"])
                && repoID != "aac6fef/laya-multilingual-mlx" && repoID != "mlx-community/Qwen-Image-2.1-MLX-4bit"
            await telemetry.beginNetwork()
            let metadataResult = try await acquireMetadata(
                repository: repository,
                token: token,
                staging: staging,
                telemetry: telemetry,
                pinnedSHA256: pinned?.sha256ByPath,
                requireRuntimeMetadata: !downloadOnly && !customLayout
            )
            var metadata = metadataResult.files
            var validations = metadataResult.validations
            let candidates = ModelConfigDiscovery.candidates(in: staging, inventory: inventory)
            let variant: ModelConfigDiscovery.Candidate?
            if customLayout && !candidates.isEmpty {
                if candidates.count > 1 { journal?.variantConfigs = candidates.map(\.files.config) }
                variant = candidates.first { $0.files.config == selectedConfig }
                    ?? (candidates.count == 1 && selectedConfig == nil ? candidates[0] : nil)
                guard downloadOnly, let variant else {
                    throw DownloadFailure(repoID: repoID, code: "unsupported_model_metadata",
                        message: "This repository contains model files that IronMLX cannot run.")
                }
                journal?.selectedConfig = variant.files.config
                // Keep the provider's original names. Do not publish the other
                // variants' configs alongside a single variant's weights.
                let skipped = Set(candidates.map(\.files.config)).subtracting([variant.files.config])
                for path in skipped {
                    try FileManager.default.removeItem(at: ModelSnapshotVerifier.safeFileURL(path: path, beneath: staging))
                }
                metadata.removeAll { skipped.contains($0.path) }
                validations.removeAll { skipped.contains($0.path) }
            } else {
                variant = nil
                if customLayout && !downloadOnly {
                    throw DownloadFailure(repoID: repoID, code: "repo_missing_metadata",
                        message: "Repository \(repoID) is missing config.json.")
                }
            }
            // Why IronMLX cannot run this model. Without a file-only request
            // each such finding rejects the download; with one it is recorded
            // and the files are fetched all the same.
            var runtimeSupportError: String?
            let ttsProfile: TTSModelDownloadProfile?
            do {
                ttsProfile = try TTSModelDownloadProfile.inspect(directory: staging, files: repository.files)
            } catch {
                guard downloadOnly else {
                    throw DownloadFailure(repoID: repoID, code: "unsupported_model_metadata", message: error.localizedDescription)
                }
                ttsProfile = nil
                runtimeSupportError = error.localizedDescription
            }
            if let ttsProfile {
                let existing = Set(metadata.map(\.path))
                let auxiliary = try await acquireMetadata(
                    repository: repository, token: token, staging: staging, telemetry: telemetry,
                    pinnedSHA256: pinned?.sha256ByPath,
                    selectedFiles: repository.files.filter {
                        ttsProfile.auxiliaryPaths.contains($0.path) && !existing.contains($0.path)
                    }
                )
                metadata.append(contentsOf: auxiliary.files)
                validations.append(contentsOf: auxiliary.validations)
            }
            await telemetry.endNetwork()
            let weights: [RemoteModelFile]
            if let ttsProfile {
                weights = repository.files.filter { ttsProfile.weightPaths.contains($0.path) }
                    .sorted { $0.path < $1.path }
            } else {
                weights = try selectedWeightFiles(repository: repository, staging: staging, selectedModel: variant?.files)
            }
            guard !weights.isEmpty else {
                throw DownloadFailure(
                    repoID: repoID,
                    code: "missing_safetensors",
                    message: "Repository \(repoID) does not contain a complete safetensors weight set."
                )
            }
            for weight in weights {
                guard let sha256 = weight.sha256,
                      sha256.count == 64,
                      sha256.allSatisfy(\.isHexDigit)
                else {
                    throw DownloadFailure(
                        repoID: repoID,
                        code: "weight_identity_missing",
                        message: "Weight \(weight.path) has no provider SHA-256."
                    )
                }
            }

            let compatibility: ModelMetadataPreflightResult
            do {
                if let variant {
                    compatibility = ModelMetadataPreflightResult(modelType: variant.modelType, artifactRole: "download_only", quantization: nil)
                    runtimeSupportError = "This model layout is supported for file storage only."
                } else if let ttsProfile {
                    compatibility = ttsProfile.compatibility
                } else {
                    let accepted = try await metadataPreflight.validate(metadataDirectory: staging)
                    if accepted.modelType == "bandit_v2", !weights.contains(where: {
                        BanditModelSupport.isSupportedWeight(path: $0.path, size: $0.size, sha256: $0.sha256)
                    }) {
                        throw ModelMetadataPreflightError.rejected(BanditModelSupport.unsupportedWeightsMessage)
                    }
                    compatibility = accepted
                }
            } catch {
                guard (error as? ModelMetadataPreflightError)?.isModelRejection == true else {
                    throw DownloadFailure(repoID: repoID, code: "model_preflight_failed", message: error.localizedDescription)
                }
                guard downloadOnly else {
                    throw DownloadFailure(
                        repoID: repoID, code: "unsupported_model_metadata", message: error.localizedDescription
                    )
                }
                let config = (try? Data(contentsOf: staging.appendingPathComponent("config.json")))
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
                let modelType = (config?["model_type"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                // Auxiliary drafters share the target tokenizer. Keep their
                // role when downloading for file use, without enabling them.
                let isDFlash2Draft = (config?["architectures"] as? [String])?.contains("DFlash2DraftModel") == true
                compatibility = ModelMetadataPreflightResult(
                    modelType: modelType ?? "unknown",
                    artifactRole: isDFlash2Draft ? ModelArtifactRole.dflash2Drafter : "download_only",
                    quantization: nil
                )
                runtimeSupportError = runtimeSupportError ?? error.localizedDescription
            }
            let requiredMetadataPaths = compatibility.requiredMetadataPaths(availablePaths: Set(metadata.map(\.path)))
            if ttsProfile == nil, compatibility.artifactRole != ModelArtifactRole.dflash2Drafter, runtimeSupportError == nil,
               let path = requiredMetadataPaths.first(where: { path in !metadata.contains(where: { $0.path == path }) }) {
                let message = "Repository \(repoID) is missing \(path)."
                guard downloadOnly else {
                    throw DownloadFailure(repoID: repoID, code: "repo_missing_metadata", message: message)
                }
                runtimeSupportError = message
            }
            let weightBytes = try checkedTotalBytes(
                weights,
                repoID: repoID,
                size: \.size
            )
            try store.reusePublishedWeights(repository: repository, files: weights, staging: staging)
            let resumePlan = try downloadResumePlan(
                files: weights,
                staging: staging,
                repository: repository
            )
            let remainingBytes = try reservedBytesIncludingAudio(resumePlan.remainingBytes,
                                                                 required: ttsProfile?.modelType == "indextts2_5", repoID: repoID)
            try adjustDiskReservation(
                key: key,
                remainingBytes: remainingBytes,
                observedBytesByPath: resumePlan.resumedBytesByPath
            )
            let resources = ModelResourcePreflight(
                weightBytes: weightBytes,
                remainingDownloadBytes: remainingBytes,
                availableDiskBytes: nil,
                physicalMemoryBytes: Int64(clamping: ProcessInfo.processInfo.physicalMemory)
            )
            if runtimeSupportError == nil {
                do {
                    try resources.validate(requireResidentWeights: compatibility.requiresFullWeightResidency)
                } catch let error as ModelResourcePreflightError {
                    guard downloadOnly, case .insufficientMemory = error else { throw error }
                    runtimeSupportError = error.localizedDescription
                }
            }

            let metadataBytes = try checkedTotalBytes(
                metadata,
                repoID: repoID,
                size: \.size
            )
            let totalResult = metadataBytes.addingReportingOverflow(weightBytes)
            guard !totalResult.overflow else {
                throw DownloadFailure(
                    repoID: repoID,
                    code: "repo_size_overflow",
                    message: "Repository \(repoID) reports an invalid total file size."
                )
            }
            let totalBytes = totalResult.partialValue
            var pendingResumedBytes = resumePlan.resumedBytesByPath.values.reduce(Int64(0), +)
            let initialBytes = metadataBytes + pendingResumedBytes
            setStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                phase: .downloading,
                progressPct: totalBytes > 0 ? Double(initialBytes) / Double(totalBytes) * 100 : 0,
                commitSHA: repository.commitSHA,
                totalBytes: totalBytes,
                remainingBytes: remainingBytes
            )
            await telemetry.setExpectedBytes(totalBytes)
            var completedBase = metadataBytes
            journal?.phase = .downloading
            journal?.totalBytes = totalBytes
            journal?.progressBytes = initialBytes
            journal?.updatedAt = Date()
            try store.writeJournal(journal!)

            await telemetry.beginNetwork()
            var downloadedFiles = metadata
            for weight in weights {
                try Task.checkCancellation()
                let request = try resolver.request(for: weight, repository: repository, token: token)
                let destination = try ModelSnapshotVerifier.safeFileURL(path: weight.path, beneath: staging)
                let identity = ModelPartialIdentity(
                    provider: provider,
                    repoID: repoID,
                    commitSHA: repository.commitSHA,
                    path: weight.path,
                    expectedSize: weight.size,
                    expectedSHA256: weight.sha256!,
                    etag: weight.etag
                )
                await telemetry.registerFile(
                    path: weight.path,
                    expectedBytes: weight.size,
                    resumedBytes: resumePlan.resumedBytesByPath[weight.path] ?? 0
                )
                journal?.currentFile = weight.path
                journal?.updatedAt = Date()
                try store.writeJournal(journal!)
                pendingResumedBytes -= resumePlan.resumedBytesByPath[weight.path] ?? 0
                let fileBase = completedBase + pendingResumedBytes
                let validation = try await downloader.download(
                    ResumableDownloadRequest(
                        urlRequest: request,
                        identity: identity,
                        destination: destination
                    ),
                    progress: { fileBytes in
                        await self.consumeDiskReservation(
                            key: key,
                            path: weight.path,
                            availableBytes: fileBytes
                        )
                        await telemetry.recordProgress(
                            path: weight.path,
                            availableBytes: fileBytes
                        )
                        let aggregate = fileBase + fileBytes
                        await self.reportProgress(
                            key: key,
                            filename: weight.path,
                            bytes: aggregate,
                            totalBytes: totalBytes,
                            callback: progress
                        )
                    }
                )
                validations.append(validation)
                completedBase += weight.size
                journal?.progressBytes = completedBase + pendingResumedBytes
                journal?.updatedAt = Date()
                try store.writeJournal(journal!)
                downloadedFiles.append(
                    ModelSnapshotFile(
                        path: weight.path,
                        size: weight.size,
                        sha256: weight.sha256!,
                        etag: validation.etag ?? weight.etag,
                        blobID: weight.blobID
                    )
                )
            }

            await telemetry.endNetwork()
            await telemetry.beginVerification()
            journal?.phase = .verifying
            journal?.progressBytes = totalBytes
            journal?.currentFile = nil
            journal?.updatedAt = Date()
            try store.writeJournal(journal!)
            setStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                phase: .verifying,
                progressPct: 100,
                commitSHA: repository.commitSHA
            )

            let manifest = ModelSnapshotManifest(
                provider: provider,
                repoID: repoID,
                requestedRevision: repository.requestedRevision,
                commitSHA: repository.commitSHA,
                files: downloadedFiles,
                compatibility: ModelSnapshotCompatibility(
                    modelType: compatibility.modelType,
                    artifactRole: compatibility.artifactRole,
                    quantizationMode: compatibility.quantization?.mode,
                    quantizationBits: compatibility.quantization?.bits,
                    quantizationGroupSize: compatibility.quantization?.groupSize,
                    downloadOnly: runtimeSupportError == nil ? nil : true,
                    runtimeSupportError: runtimeSupportError,
                    externalResources: ttsProfile?.externalResources
                ),
                resources: ModelSnapshotResources(
                    weightBytes: weightBytes,
                    estimatedPeakMemoryBytes: resources.estimatedPeakMemoryBytes
                ),
                modelFiles: variant.map { [$0.files] } ?? (candidates.count == 1
                    && ModelConfigDiscovery.isSeparation(compatibility.modelType) ? candidates.map(\.files) : nil),
                displayName: variant?.config["model_name"] as? String
            )
            try store.writeManifest(manifest, to: staging)
            try ModelSnapshotVerifier().verifyForPublish(
                snapshot: staging,
                manifest: manifest,
                validations: validations
            )
            try ModelDownloadStore.atomicWrite(
                ModelSnapshotIntegrityRecord(
                    provider: provider,
                    repoID: repoID,
                    commitSHA: repository.commitSHA,
                    state: .verified,
                    verifiedAt: Date()
                ),
                to: staging.appendingPathComponent(ModelSnapshotIntegrityRecord.filename)
            )
            await telemetry.endVerification()

            journal?.phase = .publishing
            journal?.updatedAt = Date()
            try store.writeJournal(journal!)
            setStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                phase: .publishing,
                progressPct: 100,
                commitSHA: repository.commitSHA
            )
            await telemetry.beginPublication()
            _ = try store.publish(manifest)
            await telemetry.endPublication()

            if ttsProfile != nil {
                try await prepareAudio(snapshot: finalSnapshot, repository: repository, token: token, key: key)
            }

            journal?.downloadOnly = runtimeSupportError == nil ? nil : true
            journal?.phase = .completed
            journal?.updatedAt = Date()
            try store.writeJournal(journal!)
            setStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                phase: .completed,
                progressPct: 100,
                commitSHA: repository.commitSHA
            )
            statuses[key]?.downloadOnly = runtimeSupportError == nil ? nil : true
            await telemetry.finish(outcome: "completed")
            return success(repoID: repoID, downloadOnly: runtimeSupportError != nil)
        } catch is CancellationError {
            let phase: ModelDownloadPhase = pauseRequestedKeys.contains(key) ? .paused : .cancelled
            await telemetry.finish(outcome: phase.rawValue, errorCode: phase.rawValue)
            persistFailure(&journal, phase: phase, code: phase.rawValue, message: "Download stopped.")
            setFailureStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                journal: journal,
                phase: phase,
                code: phase.rawValue,
                message: "Download stopped."
            )
            return failure(message: "Download cancelled.", code: "cancelled", repoID: repoID)
        } catch let error as DownloadFailure {
            await telemetry.finish(outcome: "rejected", errorCode: error.code)
            persistFailure(&journal, phase: .rejected, code: error.code, message: error.message)
            setFailureStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                journal: journal,
                phase: .rejected,
                code: error.code,
                message: error.message
            )
            return failure(message: error.message, code: error.code, repoID: repoID)
        } catch let error as ModelResourcePreflightError {
            let code: String
            switch error {
            case .insufficientDisk:
                code = "insufficient_disk"
            case .insufficientMemory:
                code = "insufficient_memory"
            }
            await telemetry.finish(outcome: "rejected", errorCode: code)
            persistFailure(&journal, phase: .rejected, code: code, message: error.localizedDescription)
            setFailureStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                journal: journal,
                phase: .rejected,
                code: code,
                message: error.localizedDescription
            )
            return failure(message: error.localizedDescription, code: code, repoID: repoID)
        } catch let error as ResumableDownloadError {
            let phase: ModelDownloadPhase
            switch error {
            case .downloadedChecksumMismatch:
                phase = .corrupt
            default:
                phase = .interrupted
            }
            // With catalogue pins the expected hash is the pinned one, so a
            // mismatch means the host served different content.
            let code = phase == .corrupt && pinned?.files != nil ? Self.pinnedHashMismatchCode : "download_interrupted"
            await telemetry.finish(outcome: phase.rawValue, errorCode: code)
            persistFailure(&journal, phase: phase, code: code, message: error.localizedDescription)
            setFailureStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                journal: journal,
                phase: phase,
                code: code,
                message: error.localizedDescription
            )
            return failure(message: error.localizedDescription, code: code, repoID: repoID)
        } catch {
            let message = error.localizedDescription
            let code: String
            if let networkError = error as? URLError {
                switch networkError.code {
                case .timedOut: code = "download_network_timeout"
                case .secureConnectionFailed, .serverCertificateHasBadDate, .serverCertificateUntrusted,
                     .serverCertificateHasUnknownRoot, .serverCertificateNotYetValid:
                    code = "download_tls_failed"
                case .notConnectedToInternet, .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed,
                     .networkConnectionLost, .internationalRoamingOff, .dataNotAllowed:
                    code = "download_network_failed"
                default: code = "download_failed"
                }
            } else {
                code = "download_failed"
            }
            let phase: ModelDownloadPhase = journal == nil ? .rejected : .interrupted
            await telemetry.finish(outcome: phase.rawValue, errorCode: code)
            persistFailure(&journal, phase: phase, code: code, message: message)
            setFailureStatus(
                key: key,
                provider: provider,
                repoID: repoID,
                journal: journal,
                phase: phase,
                code: code,
                message: message
            )
            return failure(message: message, code: code, repoID: repoID)
        }
    }

    private func resolveDownloadRepository(
        provider: ModelRepositoryProvider, repoID: String, token: String?, useHfMirror: Bool = false
    ) async throws -> ResolvedModelRepository {
        try await resolveUnpinnedRepository(
            provider: provider, repoID: repoID, token: token, useHfMirror: useHfMirror, revision: nil
        )
    }

    /// Resolves a download and applies its pins: the caller's, else the
    /// catalogue's for the resolved commit. Returns the pins that applied.
    private func resolvePinnedDownload(
        provider: ModelRepositoryProvider, repoID: String, token: String?, useHfMirror: Bool,
        pinned requested: PinnedDownloadIdentity?
    ) async throws -> (ResolvedModelRepository, PinnedDownloadIdentity?) {
        var repository = try await resolveUnpinnedRepository(
            provider: provider, repoID: repoID, token: token, useHfMirror: useHfMirror, revision: requested?.revision
        )
        if let revision = requested?.revision, repository.commitSHA != revision {
            throw DownloadFailure(
                repoID: repoID,
                code: "remote_identity_changed",
                message: "Repository \(repoID) resolved to \(repository.commitSHA), expected \(revision)."
            )
        }
        var pinned = requested
        if pinned?.files == nil, provider == .huggingFace,
           let files = catalogPinnedFiles[repoID]?[repository.commitSHA] {
            pinned = PinnedDownloadIdentity(revision: repository.commitSHA, files: files)
        }
        if let files = pinned?.files {
            try Self.applyPinnedFiles(files, to: &repository)
        }
        return (repository, pinned)
    }

    /// The listing must match the catalogue exactly. Hashes the host omits for
    /// weights are taken from the pins so the transfer verifies against them;
    /// non-LFS metadata is checked in `acquireMetadata`.
    private static func applyPinnedFiles(_ pinned: [PinnedModelFile], to repository: inout ResolvedModelRepository) throws {
        let expected = Dictionary(pinned.map { ($0.path, $0) }, uniquingKeysWith: { first, _ in first })
        let listed = Set(repository.files.map(\.path))
        guard expected.count == pinned.count, listed == Set(expected.keys) else {
            let missing = Set(expected.keys).subtracting(listed).sorted()
            let extra = listed.subtracting(expected.keys).sorted()
            throw DownloadFailure(
                repoID: repository.repoID,
                code: pinnedHashMismatchCode,
                message: "Repository \(repository.repoID) file list differs from the pinned catalogue "
                    + "(missing: \(missing.joined(separator: ", ")); unexpected: \(extra.joined(separator: ", "))."
            )
        }
        for index in repository.files.indices {
            let file = repository.files[index]
            let pin = expected[file.path]!
            let pinnedSHA256 = pin.sha256.lowercased()
            guard file.size == pin.size, file.sha256.map({ $0.lowercased() == pinnedSHA256 }) ?? true else {
                throw DownloadFailure(
                    repoID: repository.repoID,
                    code: pinnedHashMismatchCode,
                    message: "\(file.path) on the download host differs from the pinned catalogue."
                )
            }
            if file.sha256 == nil, file.isWeight {
                repository.files[index].sha256 = pinnedSHA256
            }
        }
    }

    static let pinnedHashMismatchCode = "starter_hash_mismatch"

    private func resolveUnpinnedRepository(
        provider: ModelRepositoryProvider, repoID: String, token: String?, useHfMirror: Bool,
        revision explicitRevision: String?
    ) async throws -> ResolvedModelRepository {
        let resolver = useHfMirror ? mirrorResolver : resolver
        let key = Self.taskKey(provider: provider, repoID: repoID)
        if let revision = explicitRevision ?? resumeRevisions[key] {
            var repository: ResolvedModelRepository
            switch provider {
            case .huggingFace:
                repository = try await resolver.resolveHuggingFace(repoID: repoID, revision: revision, token: token)
            case .modelScope:
                repository = try await resolver.resolveModelScope(repoID: repoID, revision: revision)
            case .standalone:
                throw RepositoryResolutionError.notFound(repoID)
            }
            repository.requestedRevision = provider.mutableRevision
            return repository
        }
        return try await resolveCurrentRepository(provider: provider, repoID: repoID, token: token, useHfMirror: useHfMirror)
    }

    private func resolveCurrentRepository(
        provider: ModelRepositoryProvider, repoID: String, token: String?, useHfMirror: Bool = false
    ) async throws -> ResolvedModelRepository {
        let resolver = useHfMirror ? mirrorResolver : resolver
        if provider == .huggingFace, repoID == "mlx-community/IndexTTS-2.5-fp16" {
            let profile = try AudioResourceProfile()
            var repository = try await resolver.resolveHuggingFace(repoID: repoID, revision: profile.source.revision, token: token)
            // The store's requestedRevision names its local active ref, while
            // commitSHA preserves the exact immutable upstream revision selected here.
            repository.requestedRevision = provider.mutableRevision
            return repository
        }
        return try await resolver.resolve(provider: provider, repoID: repoID, token: token)
    }

    private func prepareAudio(
        snapshot: URL, repository: ResolvedModelRepository, token: String?, key: String
    ) async throws {
        if let manifest = try? ModelSnapshotVerifier().loadManifest(at: snapshot), manifest.compatibility.modelType == "breeze_tts" { return }
        try adjustDiskReservation(key: key, remainingBytes: AudioResourcePreparationService.diskReservationBytes,
                                  observedBytesByPath: [:])
        let preparer = repository.huggingFaceEndpoint == mirrorEndpoint ? mirrorAudioPreparer : audioPreparer
        _ = try await preparer.prepare(snapshot: snapshot, token: token) { name, bytes, total in
            await self.setStatus(key: key, provider: repository.provider, repoID: repository.repoID,
                                 phase: .verifying, progressPct: total > 0 ? Double(bytes) / Double(total) * 100 : 0,
                                 currentFile: name, commitSHA: repository.commitSHA)
        }
    }

    private func reservedBytesIncludingAudio(_ bytes: Int64, required: Bool, repoID: String) throws -> Int64 {
        let result = bytes.addingReportingOverflow(required ? AudioResourcePreparationService.diskReservationBytes : 0)
        guard !result.overflow else {
            throw DownloadFailure(repoID: repoID, code: "repo_size_overflow", message: "Model resources exceed the supported size.")
        }
        return result.partialValue
    }

    private func acquireMetadata(
        repository: ResolvedModelRepository,
        token: String?,
        staging: URL,
        telemetry: ModelDownloadTelemetryTracker,
        pinnedSHA256: [String: String]? = nil,
        selectedFiles: [RemoteModelFile]? = nil,
        requireRuntimeMetadata: Bool = true
    ) async throws -> (files: [ModelSnapshotFile], validations: [ModelValidatedFile]) {
        let required: [String]
        if repository.repoID == "aac6fef/laya-multilingual-mlx" {
            required = ["mlx_config.json", "encoder/config.json", "rl_agent_config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
        } else if repository.repoID == "mlx-community/Qwen-Image-2.1-MLX-4bit" {
            required = [
                "model_index.json",
                "processor/tokenizer.json",
                "processor/tokenizer_config.json",
                "scheduler/scheduler_config.json",
                "text_encoder/config.json",
                "transformer/config.json",
                "vae/config.json",
            ]
        } else {
            required = ["config.json"]
        }
        let byPath = Dictionary(uniqueKeysWithValues: repository.files.map { ($0.path, $0) })
        for path in required where requireRuntimeMetadata && byPath[path] == nil {
            throw DownloadFailure(
                repoID: repository.repoID,
                code: "repo_missing_metadata",
                message: "Repository \(repository.repoID) is missing \(path)."
            )
        }
        let metadataFiles = selectedFiles ?? repository.files.filter {
            Self.isRuntimeMetadata($0)
                || (repository.repoID == "aac6fef/laya-multilingual-mlx"
                    && Self.isLayaAttribution($0))
        }
        var resolved: [ModelSnapshotFile] = []
        var validations: [ModelValidatedFile] = []
        for file in metadataFiles {
            try Task.checkCancellation()
            let destination = try ModelSnapshotVerifier.safeFileURL(path: file.path, beneath: staging)
            let request = try resolver.request(for: file, repository: repository, token: token)
            if let sha256 = file.sha256 {
                let identity = ModelPartialIdentity(
                    provider: repository.provider,
                    repoID: repository.repoID,
                    commitSHA: repository.commitSHA,
                    path: file.path,
                    expectedSize: file.size,
                    expectedSHA256: sha256,
                    etag: file.etag
                )
                await telemetry.registerFile(
                    path: file.path,
                    expectedBytes: file.size,
                    resumedBytes: recoverableBytes(
                        destination: destination,
                        identity: identity
                    )
                )
                let validation = try await downloader.download(
                    ResumableDownloadRequest(
                        urlRequest: request,
                        identity: identity,
                        destination: destination
                    ),
                    progress: { bytes in
                        await telemetry.recordProgress(
                            path: file.path,
                            availableBytes: bytes
                        )
                    }
                )
                validations.append(validation)
                resolved.append(
                    ModelSnapshotFile(
                        path: file.path,
                        size: file.size,
                        sha256: sha256,
                        etag: validation.etag ?? file.etag,
                        blobID: file.blobID
                    )
                )
                continue
            }

            // The provider names a file without an LFS hash by its git blob
            // id. A copy an earlier attempt at this commit left in staging
            // with that id is the same content; it is not fetched again.
            let blobID = file.blobID?.lowercased()
            let staged = blobID.flatMap { blobID -> Data? in
                guard let data = try? Data(contentsOf: destination), Int64(data.count) == file.size,
                      Self.gitBlobSHA1(data) == blobID else { return nil }
                return data
            }
            await telemetry.registerFile(
                path: file.path,
                expectedBytes: file.size,
                resumedBytes: staged == nil ? 0 : file.size
            )
            let data: Data
            var etag: String?
            if let staged {
                data = staged
            } else {
                let (fetched, response) = try await httpClient.data(for: request)
                if let responseCommit = response.value(forHTTPHeaderField: "X-Repo-Commit"),
                   responseCommit.lowercased() != repository.commitSHA {
                    throw DownloadFailure(
                        repoID: repository.repoID,
                        code: "remote_identity_changed",
                        message: "Remote commit changed while fetching \(file.path)."
                    )
                }
                guard Int64(fetched.count) == file.size else {
                    throw DownloadFailure(
                        repoID: repository.repoID,
                        code: "metadata_size_mismatch",
                        message: "Metadata \(file.path) has size \(fetched.count), expected \(file.size)."
                    )
                }
                if let blobID {
                    guard blobID == Self.gitBlobSHA1(fetched) else {
                        throw DownloadFailure(
                            repoID: repository.repoID,
                            code: "metadata_identity_mismatch",
                            message: "Metadata \(file.path) does not match remote blob identity."
                        )
                    }
                }
                try ModelDownloadStore.atomicWrite(fetched, to: destination)
                data = fetched
                etag = response.value(forHTTPHeaderField: "ETag")
            }
            await telemetry.recordProgress(
                path: file.path,
                availableBytes: file.size
            )
            let actualSHA256 = Self.sha256(data)
            if let expected = pinnedSHA256?[file.path], expected != actualSHA256 {
                try? FileManager.default.removeItem(at: destination)
                throw DownloadFailure(
                    repoID: repository.repoID,
                    code: Self.pinnedHashMismatchCode,
                    message: "Metadata \(file.path) does not match the pinned catalogue hash."
                )
            }
            validations.append(
                ModelValidatedFile(
                    path: file.path,
                    sha256: actualSHA256,
                    identity: try ModelSnapshotVerifier.fileIdentity(of: destination)
                )
            )
            resolved.append(
                ModelSnapshotFile(
                    path: file.path,
                    size: file.size,
                    sha256: actualSHA256,
                    etag: etag,
                    blobID: file.blobID
                )
            )
        }
        return (
            resolved.sorted { $0.path < $1.path },
            validations.sorted { $0.path < $1.path }
        )
    }

    private func selectedWeightFiles(
        repository: ResolvedModelRepository,
        staging: URL,
        selectedModel: ModelFileBinding? = nil
    ) throws -> [RemoteModelFile] {
        do {
            let selection = try ModelWeightSelection(directory: staging, inventory: Set(repository.files.map(\.path)),
                                                     selectedModel: selectedModel)
            let byPath = Dictionary(uniqueKeysWithValues: repository.files.map { ($0.path, $0) })
            return selection.paths.sorted().compactMap { byPath[$0] }
        } catch {
            throw DownloadFailure(repoID: repository.repoID, code: "repo_broken_shards", message: error.localizedDescription)
        }
    }

    /// Rejections that say IronMLX cannot run the model, as opposed to its
    /// files being unobtainable. The user may still download those files.
    static let fileOnlyContinuableCodes: Set<String> = [
        "unsupported_model_metadata", "repo_missing_metadata", "insufficient_memory",
    ]

    /// Whether a snapshot fetched for file use holds everything the model
    /// type the backend now accepts needs on this Mac.
    private func snapshotIsRunnable(
        _ manifest: ModelSnapshotManifest, as compatibility: ModelMetadataPreflightResult
    ) -> Bool {
        DownloadOnlySnapshotPromotion.isRunnable(manifest, as: compatibility)
    }

    private func snapshotContainsRepositoryWeights(
        _ manifest: ModelSnapshotManifest, repository: ResolvedModelRepository, snapshot: URL
    ) -> Bool {
        let binding = manifest.modelFiles?.count == 1 ? manifest.modelFiles?.first : nil
        guard let weights = try? selectedWeightFiles(repository: repository, staging: snapshot, selectedModel: binding) else { return false }
        let existing = Dictionary(uniqueKeysWithValues: manifest.files.map { ($0.path, $0) })
        return weights.allSatisfy { weight in
            guard let file = existing[weight.path] else { return false }
            return file.size == weight.size && file.sha256 == weight.sha256?.lowercased()
        }
    }

    private func downloadResumePlan(
        files: [RemoteModelFile],
        staging: URL,
        repository: ResolvedModelRepository
    ) throws -> ModelDownloadResumePlan {
        try files.reduce(into: ModelDownloadResumePlan()) { plan, file in
            let destination = try ModelSnapshotVerifier.safeFileURL(path: file.path, beneath: staging)
            let identity = ModelPartialIdentity(
                provider: repository.provider,
                repoID: repository.repoID,
                commitSHA: repository.commitSHA,
                path: file.path,
                expectedSize: file.size,
                expectedSHA256: file.sha256 ?? "",
                etag: file.etag
            )
            let existing = recoverableBytes(
                destination: destination,
                identity: identity
            )
            plan.resumedBytesByPath[file.path] = existing
            let remaining = max(0, file.size - existing)
            let result = plan.remainingBytes.addingReportingOverflow(remaining)
            guard !result.overflow else {
                throw DownloadFailure(
                    repoID: repository.repoID,
                    code: "repo_size_overflow",
                    message: "Repository \(repository.repoID) reports an invalid total file size."
                )
            }
            plan.remainingBytes = result.partialValue
        }
    }

    private func recoverableBytes(
        destination: URL,
        identity: ModelPartialIdentity
    ) -> Int64 {
        if let size = try? destination.resourceValues(forKeys: [.fileSizeKey]).fileSize,
           Int64(size) == identity.expectedSize {
            return identity.expectedSize
        }
        switch identity.provider {
        case .huggingFace:
            if let bytes = ResumableFileDownloader.recoverableBytes(destination: destination, identity: identity) {
                return bytes
            }
            guard identity.expectedSHA256.count == 64 else {
                return 0
            }
            return RustHuggingFaceFileDownloader.recoverableBytes(
                destination: destination,
                identity: identity
            )
        case .modelScope:
            let partial = destination.appendingPathExtension("partial")
            if let size = try? partial.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                return min(identity.expectedSize, Int64(size))
            }
            return 0
        case .standalone:
            return 0
        }
    }

    private func checkedTotalBytes<Element>(
        _ values: [Element],
        repoID: String,
        size: KeyPath<Element, Int64>
    ) throws -> Int64 {
        try values.reduce(Int64(0)) { total, value in
            let result = total.addingReportingOverflow(value[keyPath: size])
            guard !result.overflow else {
                throw DownloadFailure(
                    repoID: repoID,
                    code: "repo_size_overflow",
                    message: "Repository \(repoID) reports an invalid total file size."
                )
            }
            return result.partialValue
        }
    }

    private nonisolated static func systemAvailableCapacity(at url: URL) -> Int64? {
        let existing = Self.existingAncestor(of: url)
        guard let values = try? existing.resourceValues(forKeys: [
            .volumeAvailableCapacityForImportantUsageKey,
            .volumeAvailableCapacityKey,
        ]) else {
            return nil
        }
        if let important = values.volumeAvailableCapacityForImportantUsage {
            return important
        }
        return values.volumeAvailableCapacity.map(Int64.init)
    }

    private func reportProgress(
        key: String,
        filename: String,
        bytes: Int64,
        totalBytes: Int64,
        callback: @Sendable (ModelDownloadProgress) async -> Void
    ) async {
        let percent = totalBytes > 0
            ? min(100, Double(bytes) / Double(totalBytes) * 100)
            : 0
        statuses[key]?.progressPct = percent
        statuses[key]?.currentFile = filename
        statuses[key]?.remainingBytes = max(0, totalBytes - bytes)
        await callback(ModelDownloadProgress(percent: percent, filename: filename, bytes: bytes, totalBytes: totalBytes))
    }

    private func setStatus(
        key: String,
        provider: ModelRepositoryProvider,
        repoID: String,
        phase: ModelDownloadPhase,
        progressPct: Double = 0,
        currentFile: String? = nil,
        commitSHA: String? = nil,
        queuePosition: Int? = nil,
        totalBytes: Int64? = nil,
        remainingBytes: Int64? = nil,
        enqueuedAt: Date? = nil,
        downloadOnly: Bool? = nil
    ) {
        let existing = statuses[key]
        statuses[key] = ModelDownloadStatus(
            repoID: repoID,
            provider: provider.rawValue,
            status: pauseRequestedKeys.contains(key) && phase.isActive ? ModelDownloadPhase.pausing.rawValue : phase.rawValue,
            progressPct: progressPct,
            currentFile: currentFile,
            commitSHA: commitSHA,
            error: nil,
            errorCode: nil,
            downloadOnly: downloadOnly ?? existing?.downloadOnly,
            selectedConfig: existing?.selectedConfig,
            queuePosition: queuePosition ?? existing?.queuePosition,
            totalBytes: totalBytes ?? existing?.totalBytes,
            remainingBytes: remainingBytes ?? existing?.remainingBytes,
            enqueuedAt: enqueuedAt ?? existing?.enqueuedAt,
            usedCredential: downloadTokens[key] != nil || currentReminders[key]?.usedCredential == true,
            useHfMirror: existing?.useHfMirror
        )
        if currentReminders[key] != nil {
            updateCurrentReminderStatus(key: key, status: phase.rawValue)
        }
    }

    private func setFailureStatus(
        key: String,
        provider: ModelRepositoryProvider,
        repoID: String,
        journal: ModelDownloadJournal?,
        phase: ModelDownloadPhase,
        code: String?,
        message: String
    ) {
        let existing = statuses[key]
        statuses[key] = ModelDownloadStatus(
            repoID: repoID,
            provider: provider.rawValue,
            status: pauseRequestedKeys.contains(key) ? ModelDownloadPhase.pausing.rawValue : phase.rawValue,
            progressPct: journal.map {
                max(existing?.progressPct ?? 0, $0.totalBytes > 0 ? Double($0.progressBytes) / Double($0.totalBytes) * 100 : 0)
            } ?? existing?.progressPct ?? 0,
            currentFile: journal?.currentFile ?? existing?.currentFile,
            commitSHA: journal?.commitSHA ?? existing?.commitSHA,
            error: message,
            errorCode: code,
            downloadOnly: existing?.downloadOnly,
            canContinueDownload: code.map(Self.fileOnlyContinuableCodes.contains) ?? false,
            variantConfigs: journal?.variantConfigs,
            selectedConfig: journal?.selectedConfig ?? existing?.selectedConfig,
            queuePosition: nil,
            totalBytes: journal?.totalBytes ?? existing?.totalBytes,
            remainingBytes: existing?.remainingBytes,
            enqueuedAt: existing?.enqueuedAt,
            usedCredential: existing?.usedCredential,
            useHfMirror: existing?.useHfMirror
        )
    }

    private func persistFailure(
        _ journal: inout ModelDownloadJournal?,
        phase: ModelDownloadPhase,
        code: String?,
        message: String
    ) {
        guard journal != nil else {
            return
        }
        journal?.phase = phase
        journal?.errorCode = code
        journal?.error = message
        journal?.updatedAt = Date()
        try? store.writeJournal(journal!)
    }

    private func isValidRepoID(_ repoID: String) -> Bool {
        (try? ModelRepositoryLayout.repositoryName(repoID: repoID)) != nil
    }

    private func success(repoID: String, downloadOnly: Bool = false) -> ModelDownloadCompletion {
        ModelDownloadCompletion(
            downloadOnly: downloadOnly ? true : nil,
            success: true,
            message: "Model \(repoID) downloaded and verified successfully.",
            error: nil,
            code: nil,
            repoID: repoID
        )
    }

    private func failure(message: String, code: String?, repoID: String) -> ModelDownloadCompletion {
        ModelDownloadCompletion(
            success: false,
            message: nil,
            error: message,
            code: code,
            repoID: repoID
        )
    }

    private static func taskKey(provider: ModelRepositoryProvider, repoID: String) -> String {
        "\(provider.rawValue):\(repoID)"
    }

    private nonisolated static func applyHuggingFaceToken(
        _ token: String?,
        to request: inout URLRequest
    ) {
        guard let token = token?.trimmingCharacters(in: .whitespacesAndNewlines),
              !token.isEmpty
        else {
            return
        }
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
    }

    private static func status(from journal: ModelDownloadJournal) -> ModelDownloadStatus {
        ModelDownloadStatus(
            repoID: journal.repoID,
            provider: journal.provider.rawValue,
            status: journal.phase.rawValue,
            progressPct: journal.totalBytes > 0
                ? Double(journal.progressBytes) / Double(journal.totalBytes) * 100
                : 0,
            currentFile: journal.currentFile,
            commitSHA: journal.commitSHA,
            error: journal.error,
            errorCode: journal.errorCode,
            downloadOnly: journal.downloadOnly,
            canContinueDownload: journal.errorCode.map(fileOnlyContinuableCodes.contains) ?? false,
            variantConfigs: journal.variantConfigs,
            selectedConfig: journal.selectedConfig,
            queuePosition: nil,
            totalBytes: journal.totalBytes,
            remainingBytes: max(0, journal.totalBytes - journal.progressBytes),
            enqueuedAt: journal.updatedAt
        )
    }

    private static func isRuntimeMetadata(_ file: RemoteModelFile) -> Bool {
        guard !file.isWeight else {
            return false
        }
        let name = file.path.lowercased()
        if name == "readme.md" || name == ".gitattributes" || name.hasPrefix("license") {
            return false
        }
        return name.hasSuffix(".json")
            || name.hasSuffix(".jinja")
            || name.hasSuffix(".txt")
            || name.hasSuffix(".model")
    }

    private static func isLayaAttribution(_ file: RemoteModelFile) -> Bool {
        ["LICENSE", "NOTICE", "README.md"].contains(file.path)
    }

    private static func sha256(_ data: Data) -> String {
        importCryptoSHA256(data)
    }

    private static func gitBlobSHA1(_ data: Data) -> String {
        var digest = Insecure.SHA1()
        digest.update(data: Data("blob \(data.count)\0".utf8))
        digest.update(data: data)
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func existingAncestor(of url: URL) -> URL {
        var candidate = url
        while !FileManager.default.fileExists(atPath: candidate.path) {
            let parent = candidate.deletingLastPathComponent()
            if parent.path == candidate.path {
                return URL(fileURLWithPath: "/", isDirectory: true)
            }
            candidate = parent
        }
        return candidate
    }
}

private struct DownloadFailure: Error {
    var repoID: String
    var code: String?
    var message: String
}

private func importCryptoSHA256(_ data: Data) -> String {
    // Kept outside the actor to avoid retaining any mutable hashing state.
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
