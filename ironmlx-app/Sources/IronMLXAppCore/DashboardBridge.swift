import AppKit
import Foundation
import WebKit

public protocol DashboardModelStatusFetching: Sendable {
    func fetchHealthz() async throws -> HealthzSnapshot
    func fetchLoadedModels() async throws -> [BackendLoadedModelInfo]
}

extension BackendAPIClient: DashboardModelStatusFetching {}

private struct ModelImportDashboardPreview: Encodable {
    let name: String
    let source: String
    let destination: String
    let fileCount: Int
    let totalBytes: Int64
    let availableBytes: Int64?
    let modelType: String
    let downloadOnly: Bool
}

@MainActor
public final class DashboardBridge: NSObject, WKScriptMessageHandler {
    private weak var webView: WKWebView?
    private let configStore: AppConfigStore
    private let backend: any BackendRuntimeManaging
    private let scanner: LocalModelScanner
    private let downloadService: ModelDownloadService
    private let importService: ModelImportService
    private let deletionService: LocalModelDeletionService
    private let integrityService: ModelIntegrityVerificationService
    private let versionService: ModelVersionManagementService
    private let profileGenerationService: SchedulerProfileGenerationService
    private let benchmarkService: BenchmarkService
    private let benchmarkSessionCoordinator: BenchmarkExclusiveSessionCoordinator
    private let parameterStore: ModelParameterStore
    private let incidentStore: BackendIncidentStore
    private let notificationCenter: NotificationCenter
    private let networkInterfacesProvider: () -> [EndpointPayload.NetworkInterface]
    private let securityStore: LANSecurityMaterialStore
    private let modelStatusClientFactory: @Sendable (String, UInt16) -> any DashboardModelStatusFetching
    private let loadActivity: ModelLoadActivityCenter
    /// What the running backend launch has registered, shared with backend restores.
    private let registrationLedger: LocalModelRegistrationLedger
    private lazy var runtimeLogExporter = RuntimeLogExporter(window: webView?.window)
    private lazy var logLevelController = RuntimeLogLevelController(configStore: configStore, backend: backend)
    private var logLevelChangePending = false
    private var settingsSaveInProgress = false
    var hermesService = HermesIntegrationService()
    private var hermesSetupPending = false
    /// The onboarding page's one-click download and "Start chatting" go through the App.
    weak var chatEntry: (any ChatEntryHandling)?
    var openCodeService = OpenCodeIntegrationService()
    private var openCodeSetupPending = false
    var ompService = OMPIntegrationService()
    private var ompSetupPending = false
    var dshDesktopService = DSHDesktopIntegrationService()
    var deepSeekHarnessService = DeepSeekHarnessIntegrationService()
    private var deepSeekHarnessSetupPending = false
    private var dshDesktopSetupPending = false
    private var speechSynthesisTask: Task<Void, Never>?
    private var huggingFaceSearchTask: Task<Void, Never>?
    private var pendingModelImport: ModelImportPreview?
    private var modelImportInspectionTask: Task<ModelImportPreview, Error>?
    private var modelImportTask: Task<ModelImportResult, Error>?
    /// Runtime events reach the page only while the window is open and the page has loaded.
    private var runtimeRelay: RuntimeEventRelay?
    private var runtimeRelayToken: RuntimeRelayToken?
    private var isDashboardWindowVisible = false
    private var isDashboardPageLoaded = false
    private var modelImportRecoveryTask: Task<Void, Never>?
    private var attemptedImportRecovery = false
    private lazy var diagnosticExportCoordinator = DiagnosticExportCoordinator(
        window: webView?.window,
        service: DiagnosticBundleService(
            scanner: scanner,
            versionService: versionService,
            incidentStore: incidentStore
        )
    )

    public init(
        webView: WKWebView,
        configStore: AppConfigStore,
        backend: any BackendRuntimeManaging,
        scanner: LocalModelScanner = LocalModelScanner(),
        downloadService: ModelDownloadService = ModelDownloadService(),
        importService: ModelImportService = ModelImportService(),
        deletionService: LocalModelDeletionService? = nil,
        integrityService: ModelIntegrityVerificationService = ModelIntegrityVerificationService(),
        versionService: ModelVersionManagementService = ModelVersionManagementService(),
        profileGenerationService: SchedulerProfileGenerationService = SchedulerProfileGenerationService(),
        benchmarkService: BenchmarkService = BenchmarkService(),
        benchmarkSessionCoordinator: BenchmarkExclusiveSessionCoordinator = BenchmarkExclusiveSessionCoordinator(),
        parameterStore: ModelParameterStore = .shared,
        incidentStore: BackendIncidentStore = BackendIncidentStore(),
        securityStore: LANSecurityMaterialStore = .shared,
        notificationCenter: NotificationCenter = .default,
        networkInterfacesProvider: @escaping () -> [EndpointPayload.NetworkInterface] = EndpointPayload.localNetworkInterfaces,
        modelStatusClientFactory: @escaping @Sendable (String, UInt16) -> any DashboardModelStatusFetching = {
            host, port in BackendAPIClient(host: host, port: port)
        },
        loadActivity: ModelLoadActivityCenter? = nil,
        registrationLedger: LocalModelRegistrationLedger = .shared
    ) {
        self.webView = webView
        self.configStore = configStore
        self.backend = backend
        self.scanner = scanner
        self.downloadService = downloadService
        self.importService = importService
        self.deletionService = deletionService ?? LocalModelDeletionService(configStore: configStore)
        self.integrityService = integrityService
        self.versionService = versionService
        self.profileGenerationService = profileGenerationService
        self.benchmarkService = benchmarkService
        self.benchmarkSessionCoordinator = benchmarkSessionCoordinator
        self.parameterStore = parameterStore
        self.incidentStore = incidentStore
        self.notificationCenter = notificationCenter
        self.securityStore = securityStore
        self.networkInterfacesProvider = networkInterfacesProvider
        self.modelStatusClientFactory = modelStatusClientFactory
        self.loadActivity = loadActivity
            ?? ModelLoadActivityCenter(configStore: configStore, notificationCenter: notificationCenter)
        self.registrationLedger = registrationLedger
        super.init()
        notificationCenter.addObserver(
            self,
            selector: #selector(loadedModelsDidChange(_:)),
            name: .ironMLXLoadedModelsDidChange,
            object: nil
        )
        notificationCenter.addObserver(
            self,
            selector: #selector(backendRuntimeDidChange(_:)),
            name: .ironMLXBackendRuntimeDidChange,
            object: nil
        )
        notificationCenter.addObserver(
            self,
            selector: #selector(modelLoadsDidChange(_:)),
            name: .ironMLXModelLoadsDidChange,
            object: self.loadActivity
        )
    }

    deinit {
        speechSynthesisTask?.cancel()
        huggingFaceSearchTask?.cancel()
        modelImportInspectionTask?.cancel()
        modelImportTask?.cancel()
        modelImportRecoveryTask?.cancel()
        notificationCenter.removeObserver(self)
        // The download service is shared with the starter download flow and
        // owned by the App, which cancels its downloads at quit.
    }

    public func cancelAllDownloads() {
        speechSynthesisTask?.cancel()
        diagnosticExportCoordinator.cancel()
        modelImportInspectionTask?.cancel()
        modelImportTask?.cancel()
        modelImportRecoveryTask?.cancel()
        Task {
            await downloadService.cancelAllDownloads()
        }
    }

    public func cancelDiagnosticExport() {
        diagnosticExportCoordinator.cancel()
    }

    public static let handlerNames = [
        "fetchAPI",
        "fetchAPIPost",
        "fetchAPIPatch",
        "fetchAPIDelete",
        "setLanguage",
        "openAgentGuide",
        "setLogLevel",
        "setTheme",
        "setDefaultModel",
        "deleteModels",
        "verifyModelIntegrity",
        "listModelVersions",
        "activateModelVersion",
        "deleteModelVersions",
        "saveSettings",
        "copyLanAPIKey",
        "copyLanCACertificate",
        "rotateLanSecurity",
        "restartServer",
        "retryBackendRecovery",
        "loadModel",
        "forceLoadModel",
        "unloadModel",
        "downloadModel",
        "chooseModelImport",
        "confirmModelImport",
        "cancelModelImport",
        "recoverModelImports",
        "cancelModelDownload",
        "searchHF",
        "cancelHFSearch",
        "scanLocalModels",
        "syncLoadedModels",
        "getAppLogs",
        "exportRuntimeLog",
        "dashboardLog",
        "exportDiagnosticBundle",
        "previewSchedulerProfileGeneration",
        "generateSchedulerProfile",
        "cancelSchedulerProfileGeneration",
        "refreshSchedulerProfileStatus",
        "listTunedModels",
        "saveModelParams",
        "startStarterDownload",
        "openChat",
        "cancelModelLoad",
        "openModelLoadPanel",
        "acknowledgeModelLoadFailure",
    ]

    public func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage
    ) {
        let name = message.name
        let body = message.body

        switch name {
        case "fetchAPI":
            handleFetch(path: stringBody(body))
        case "fetchAPIPost":
            handlePost(json: stringBody(body))
        case "fetchAPIPatch":
            handlePatch(json: stringBody(body))
        case "fetchAPIDelete":
            handleDelete(path: stringBody(body))
        case "setLogLevel":
            setLogLevel(stringBody(body))
        case "openAgentGuide":
            guard let url = URL(string: stringBody(body)),
                  url.scheme == "https",
                  url.user == nil, url.password == nil, url.port == nil
            else { return }
            let isHermesGuide = url.host == "hermes-agent.nousresearch.com"
                && ["/docs/integrations/providers", "/docs/zh-Hans/integrations/providers",
                    "/docs/getting-started/installation"].contains(url.path)
            let isOpenCodeGuide = url.host == "opencode.ai" && ["/v2/docs", "/v2/docs/providers"].contains(url.path)
            let isOMPGuide = url.host == "omp.sh" && ["/docs/custom-models", "/docs/quickstart"].contains(url.path)
            let isDSHDesktopDownload = Self.isDSHDesktopDownloadURL(url)
            let isOfficialDSHInstallation = Self.isOfficialDSHInstallationURL(url)
            let isDSHGuide = url.host == "deepseek-harness.github.io"
                && ["/deepseek-harness/guide/providers", "/deepseek-harness/en/guide/providers"].contains(url.path)
            let isIronMLXDSHGuide = url.host == "github.com"
                && ["/apepkuss/ironmlx/blob/dev/docs/dsh.md", "/apepkuss/ironmlx/blob/dev/docs/zh-CN/dsh.md"].contains(url.path)
            guard isHermesGuide || isOpenCodeGuide || isOMPGuide || isDSHGuide || isIronMLXDSHGuide || isDSHDesktopDownload || isOfficialDSHInstallation else { return }
            NSWorkspace.shared.open(url)
        case "setLanguage":
            updateConfig { $0.language = stringBody(body) }
            notifyMenuLanguageDidChange()
        case "setTheme":
            let theme = DashboardThemeAppearance.normalizedPreference(stringBody(body))
            if updateConfig({ $0.theme = theme }) {
                applyTheme(theme)
            }
        case "setDefaultModel":
            setDefaultModel(stringBody(body))
        case "deleteModels":
            deleteModels(json: stringBody(body))
        case "verifyModelIntegrity":
            verifyModelIntegrity(repoID: stringBody(body))
        case "listModelVersions":
            listModelVersions(json: stringBody(body))
        case "activateModelVersion":
            activateModelVersion(json: stringBody(body))
        case "deleteModelVersions":
            deleteModelVersions(json: stringBody(body))
        case "saveSettings":
            saveSettings(json: stringBody(body))
        case "copyLanAPIKey":
            copyLanAPIKey()
        case "copyLanCACertificate":
            copyLanCACertificate()
        case "rotateLanSecurity":
            rotateLanSecurity()
        case "restartServer":
            restartBackend()
        case "retryBackendRecovery":
            restartBackend()
        case "loadModel", "forceLoadModel":
            let instruction = Self.modelLoadInstruction(from: body)
            loadBackendModel(
                instruction: instruction,
                callback: .modelLoaded(model: instruction.modelReference)
            )
        case "unloadModel":
            let model = stringBody(body)
            unloadBackendModel(modelReference: model, callback: .modelUnloaded(model: model))
        case "downloadModel":
            startHuggingFaceDownload(json: stringBody(body))
        case "cancelModelDownload":
            cancelModelDownload(json: stringBody(body))
        case "searchHF":
            searchHuggingFace(json: stringBody(body))
        case "cancelHFSearch":
            cancelHuggingFaceSearch()
        case "scanLocalModels":
            sendScannedModels()
            if !attemptedImportRecovery {
                attemptedImportRecovery = true
                recoverModelImports()
            }
        case "chooseModelImport":
            chooseModelImport()
        case "confirmModelImport":
            confirmModelImport(allowUnsupported: message.body as? Bool == true)
        case "cancelModelImport":
            cancelModelImport()
        case "recoverModelImports":
            recoverModelImports()
        case "syncLoadedModels":
            syncLoadedModels()
        case "exportRuntimeLog":
            exportRuntimeLog(json: stringBody(body))
        case "getAppLogs":
            sendAppLogs()
        case "dashboardLog":
            logDashboardMessage(json: stringBody(body))
        case "exportDiagnosticBundle":
            exportDiagnosticBundle()
        case "previewSchedulerProfileGeneration":
            previewSchedulerProfileGeneration(json: stringBody(body))
        case "generateSchedulerProfile":
            generateSchedulerProfile(json: stringBody(body))
        case "cancelSchedulerProfileGeneration":
            cancelSchedulerProfileGeneration()
        case "refreshSchedulerProfileStatus":
            sendSchedulerProfileStatus()
        case "listTunedModels":
            sendTunedModels()
        case "saveModelParams":
            saveModelParams(json: stringBody(body))
        case "startStarterDownload":
            guard let chatEntry else {
                IronMLXAppLogger.error("Starter download requested before the chat entry is ready")
                return
            }
            chatEntry.startStarterDownload()
        case "openChat":
            guard let chatEntry else {
                IronMLXAppLogger.error("Chat requested before the chat entry is ready")
                return
            }
            chatEntry.openChat()
        case "cancelModelLoad":
            let model = stringBody(body).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !model.isEmpty else { return }
            let loadActivity = loadActivity
            Task { await loadActivity.cancel(model: model) }
        case "openModelLoadPanel":
            // Also the page's way to ask for the current loads.
            let model = stringBody(body).trimmingCharacters(in: .whitespacesAndNewlines)
            if !model.isEmpty {
                loadActivity.markPanelOpened(model: model)
            }
            sendModelLoads()
        case "acknowledgeModelLoadFailure":
            let model = stringBody(body).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !model.isEmpty else { return }
            loadActivity.acknowledgeFailure(model: model)
        default:
            break
        }
    }

    private func handleFetch(path: String) {
        if path.hasPrefix("/admin/api/incidents") {
            handleIncidentFetch(path: path)
            return
        }
        switch path {
        case "/v1/models":
            forwardBackendFetch(path: path)
        case "/admin/api/metrics/history", "/admin/api/requests/recent":
            forwardBackendFetch(path: path)
        case "/admin/api/audio/execution-profile":
            let config = configStore.load()
            Task {
                let client = BackendAPIClient(host: config.host, port: config.port)
                let data = try? await client.fetchData(path: path)
                let json = data.flatMap { String(data: $0, encoding: .utf8) } ?? "null"
                await MainActor.run {
                    self.sendFetchResult(path: path, jsonString: json)
                }
            }
        case "/health":
            let config = configStore.load()
            let host = config.host
            let port = config.port
            Task {
                do {
                    let client = BackendAPIClient(host: host, port: port)
                    let healthz = try await client.fetchHealthz()
                    var legacy = LegacyHealthAdapter(statusNow: Date()).legacyStatus(from: healthz)
                    if healthz.dflash2?.enabled == true,
                       let target = AppConfig.normalizedModelReference(healthz.model.name),
                       let draft = self.parameterStore.parameters(for: target)?.dflash2ModelID,
                       let index = legacy.runtimeModels.firstIndex(where: { $0.id == target }) {
                        legacy.runtimeModels[index].dflash2DraftModel = draft
                    }
                    let json = try Self.jsonString(legacy)
                    await MainActor.run {
                        self.sendFetchResult(path: path, jsonString: json)
                    }
                } catch {
                    await MainActor.run {
                        self.sendFetchResult(path: path, jsonString: "null")
                    }
                }
            }
        case "/admin/api/network/interfaces":
            // Read the OS on every request, including when the backend is stopped.
            sendFetchResult(path: path, jsonString: (try? Self.jsonString(networkInterfacesProvider())) ?? "null")
        case "/admin/api/endpoints":
            let config = configStore.load()
            let payload = EndpointPayload(
                host: config.isLANMode ? (config.lanHost ?? config.host) : config.host,
                port: config.port,
                networkMode: config.isLANMode ? "lan" : "local",
                lanHost: config.lanHost,
                authentication: config.isLANMode ? "api_key" : "none"
            )
            sendFetchResult(path: path, jsonString: (try? Self.jsonString(payload)) ?? "null")
        case "/admin/api/models/local":
            Task {
                let state = await self.loadedModelState()
                let models = self.scanner.scan(
                    loadedModels: state.references,
                    pinnedModels: state.pinnedModels,
                    mtpEnabledModels: state.mtpEnabledModels,
                    dflash2EnabledModels: state.dflash2EnabledModels
                )
                let benchmarkModels = models.filter { $0.readiness?.isLoadable != false && !["decision", "embedding", "asr"].contains($0.capabilities?.runtimeKind ?? "") }.map {
                    BenchmarkModel(repoID: $0.repoID, loaded: $0.loaded)
                }
                let json = (try? Self.jsonString(benchmarkModels)) ?? "[]"
                await MainActor.run {
                    self.sendFetchResult(path: path, jsonString: json)
                }
            }
        case "/admin/api/models/downloads":
            Task {
                let snapshot = await self.downloadService.downloadQueueSnapshot()
                let json = (try? Self.jsonString(snapshot))
                    ?? #"{"max_concurrent":3,"active_count":0,"queued_count":0,"tasks":[],"recovery_reminders":[]}"#
                await MainActor.run {
                    self.sendFetchResult(path: path, jsonString: json)
                }
            }
        case "/admin/api/logs":
            sendFetchResult(path: path, jsonString: logText(from: .backend))
        case "/admin/api/audio/voices":
            proxyVoiceFetch(path: path, backendPath: path, preview: false)
        default:
            if path.hasPrefix("/v1/audio/voices/"), path.hasSuffix("/preview") {
                proxyVoiceFetch(path: path, backendPath: path, preview: true)
                return
            }
            sendFetchResult(path: path, jsonString: emptyPayload(for: path))
        }
    }

    /// Passes the backend's JSON for `path` to the page as is, or `null` when the request fails.
    private func forwardBackendFetch(path: String) {
        let config = configStore.load()
        Task {
            let client = BackendAPIClient(host: config.host, port: config.port)
            let data = try? await client.fetchData(path: path)
            let json = data.flatMap { String(data: $0, encoding: .utf8) } ?? "null"
            await MainActor.run {
                self.sendFetchResult(path: path, jsonString: json)
            }
        }
    }

    nonisolated static func isDSHDesktopDownloadURL(_ url: URL) -> Bool {
        guard let components = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return false }
        // URL.path drops trailing slashes; URLComponents preserves the site's language routes.
        return components.scheme == "https" && components.host == "dshdesktop.com"
            && ["/zh/", "/en/"].contains(components.path)
            && components.user == nil && components.password == nil && components.port == nil
            && components.query == nil && components.fragment == nil
    }

    nonisolated static func isOfficialDSHInstallationURL(_ url: URL) -> Bool {
        guard let c = URLComponents(url: url, resolvingAgainstBaseURL: false),
              c.scheme == "https", c.user == nil, c.password == nil, c.port == nil,
              c.query == nil, c.fragment == nil else { return false }
        return (c.host == "www.deepseek.com" && ["/zh/download/", "/en/download/"].contains(c.path))
            || (c.host == "github.com" && c.path == "/deepseek-ai/deepseek-harness")
    }

    private func configureDeepSeekHarness(path: String, modelID: String?, mode: String?) {
        guard let mode, let selectedMode = DeepSeekHarnessIntegrationService.Mode(rawValue: mode) else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"invalid_mode"}"#)
            return
        }
        guard !deepSeekHarnessSetupPending else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"busy"}"#)
            return
        }
        deepSeekHarnessSetupPending = true
        let service = deepSeekHarnessService
        Task {
            defer { deepSeekHarnessSetupPending = false }
            let installation = await service.inspect(mode: selectedMode)
            guard installation.success else {
                sendFetchResult(path: path, jsonString: (try? Self.jsonString(installation)) ?? "null")
                return
            }
            guard let modelID, !modelID.isEmpty, modelID != "MODEL_ID" else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                return
            }
            let config = configStore.load()
            guard !config.isLANMode else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"local_only"}"#)
                return
            }
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                guard try await loadedAgentModel(modelID, client: client, config: config) != nil else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let data = try await client.fetchData(path: "/v1/models")
                let response = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                let models = response?["data"] as? [[String: Any]] ?? []
                guard let model = models.first(where: { $0["id"] as? String == modelID }),
                      let context = model["context_window"] as? Int,
                      let output = model["max_output_tokens"] as? Int else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let result = await service.configure(mode: selectedMode,
                    model: .init(id: modelID, contextWindow: context, maxTokens: min(output, context)), port: config.port)
                sendFetchResult(path: path, jsonString: try Self.jsonString(result))
            } catch {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"backend_unavailable"}"#)
            }
        }
    }

    private func configureHermes(path: String, modelID: String?) {
        guard !hermesSetupPending else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"busy"}"#)
            return
        }
        hermesSetupPending = true
        let service = hermesService
        Task {
            defer { hermesSetupPending = false }
            let installation = await service.inspect()
            guard installation.success else {
                sendFetchResult(path: path, jsonString: (try? Self.jsonString(installation)) ?? "null")
                return
            }
            guard let modelID, !modelID.isEmpty, modelID != "MODEL_ID" else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                return
            }
            let config = configStore.load()
            guard !config.isLANMode else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"local_only"}"#)
                return
            }
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                guard let selected = try await loadedAgentModel(modelID, client: client, config: config) else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let data = try await client.fetchData(path: "/v1/models")
                let response = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                let models = response?["data"] as? [[String: Any]] ?? []
                guard let model = models.first(where: { $0["id"] as? String == modelID }),
                      let context = model["context_window"] as? Int,
                      let output = model["max_output_tokens"] as? Int else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let result = await service.configure(modelID: modelID, contextWindow: context, maxTokens: min(output, context),
                                                     supportsVision: selected.capabilities.supportsVision,
                                                     port: config.port)
                sendFetchResult(path: path, jsonString: try Self.jsonString(result))
            } catch {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"backend_unavailable"}"#)
            }
        }
    }

    private func configureOpenCode(path: String, modelID: String?) {
        guard !openCodeSetupPending else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"busy"}"#)
            return
        }
        openCodeSetupPending = true
        let service = openCodeService
        Task {
            defer { openCodeSetupPending = false }
            let installation = await service.inspect()
            guard installation.success else {
                sendFetchResult(path: path, jsonString: (try? Self.jsonString(installation)) ?? "null")
                return
            }
            guard let modelID, !modelID.isEmpty, modelID != "MODEL_ID" else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                return
            }
            let config = configStore.load()
            guard !config.isLANMode else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"local_only"}"#)
                return
            }
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                guard let selected = try await loadedAgentModel(modelID, client: client, config: config) else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let data = try await client.fetchData(path: "/v1/models")
                let response = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                let models = response?["data"] as? [[String: Any]] ?? []
                guard let model = models.first(where: { $0["id"] as? String == modelID }),
                      let context = model["context_window"] as? Int,
                      let output = model["max_output_tokens"] as? Int else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let reasoning = scanner.scan(loadedModels: [modelID]).first(where: { $0.id == modelID })?.reasoning
                let result = await service.configure(model: .init(id: modelID, contextWindow: context,
                                                                 maxTokens: min(output, context),
                                                                 supportsVision: selected.capabilities.supportsVision,
                                                                 reasoning: reasoning), port: config.port)
                sendFetchResult(path: path, jsonString: try Self.jsonString(result))
            } catch {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"backend_unavailable"}"#)
            }
        }
    }

    private func configureOMP(path: String, modelID: String?) {
        guard !ompSetupPending else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"busy"}"#)
            return
        }
        ompSetupPending = true
        let service = ompService
        Task {
            defer { ompSetupPending = false }
            let installation = await service.inspect()
            guard installation.result.success else {
                sendFetchResult(path: path, jsonString: (try? Self.jsonString(installation.result)) ?? "null")
                return
            }
            guard let modelID, !modelID.isEmpty, modelID != "MODEL_ID" else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                return
            }
            let config = configStore.load()
            guard !config.isLANMode else {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"local_only"}"#)
                return
            }
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                guard try await loadedAgentModel(modelID, client: client, config: config) != nil else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let data = try await client.fetchData(path: "/v1/models")
                let response = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                let models = response?["data"] as? [[String: Any]] ?? []
                guard let model = models.first(where: { $0["id"] as? String == modelID }),
                      let context = model["context_window"] as? Int,
                      let output = model["max_output_tokens"] as? Int else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let result = await service.configure(model: .init(id: modelID, contextWindow: context,
                                                                 maxTokens: min(output, context)), port: config.port)
                sendFetchResult(path: path, jsonString: try Self.jsonString(result))
            } catch {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"backend_unavailable"}"#)
            }
        }
    }

    private func configureDSHDesktop(path: String, modelID: String?) {
        let service = dshDesktopService
        let installation = service.inspect()
        // Installation gates take precedence over model/backend availability.
        guard installation.success else {
            sendFetchResult(path: path, jsonString: (try? Self.jsonString(installation)) ?? "null")
            return
        }
        guard !dshDesktopSetupPending else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"busy"}"#)
            return
        }
        guard let modelID, !modelID.isEmpty, modelID != "MODEL_ID" else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
            return
        }
        let config = configStore.load()
        guard !config.isLANMode else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"local_only"}"#)
            return
        }
        dshDesktopSetupPending = true
        Task {
            defer { dshDesktopSetupPending = false }
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                guard try await loadedAgentModel(modelID, client: client, config: config) != nil else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let data = try await client.fetchData(path: "/v1/models")
                let response = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                let models = response?["data"] as? [[String: Any]] ?? []
                guard let model = models.first(where: { $0["id"] as? String == modelID }),
                      let context = model["context_window"] as? Int,
                      let output = model["max_output_tokens"] as? Int else {
                    sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_unavailable"}"#)
                    return
                }
                let result = service.configure(
                    model: .init(id: modelID, contextWindow: context, maxTokens: min(output, context)),
                    port: config.port
                )
                sendFetchResult(path: path, jsonString: try Self.jsonString(result))
            } catch {
                sendFetchResult(path: path, jsonString: #"{"success":false,"code":"backend_unavailable"}"#)
            }
        }
    }

    private func handlePost(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(APIPostPayload.self, from: data)
        else {
            return
        }

        switch payload.path {
        case "/admin/api/agents/dsh/configure":
            configureDeepSeekHarness(path: payload.path, modelID: payload.body["model"]?.stringValue,
                                     mode: payload.body["mode"]?.stringValue)
        case "/admin/api/agents/hermes/configure":
            configureHermes(path: payload.path, modelID: payload.body["model"]?.stringValue)
        case "/admin/api/agents/opencode/configure":
            configureOpenCode(path: payload.path, modelID: payload.body["model"]?.stringValue)
        case "/admin/api/agents/omp/configure":
            configureOMP(path: payload.path, modelID: payload.body["model"]?.stringValue)
        case "/admin/api/agents/dsh-desktop/configure":
            configureDSHDesktop(path: payload.path, modelID: payload.body["model"]?.stringValue)
        case "/admin/api/incidents/clear":
            clearIncidentHistory(path: payload.path)
        case "/admin/api/models/reveal":
            guard let modelID = payload.body["model_id"]?.stringValue,
                  let directory = scanner.downloadedSnapshotDirectory(for: modelID) else {
                sendFetchResult(path: payload.path, jsonString: #"{"success":false,"code":"model_path_not_found"}"#)
                return
            }
            NSWorkspace.shared.activateFileViewerSelecting([directory])
            sendFetchResult(path: payload.path, jsonString: #"{"success":true}"#)
        case "/admin/api/models/load":
            if let model = payload.body["model"]?.stringValue
                ?? payload.body["model_dir"]?.stringValue
                ?? payload.body["repo_id"]?.stringValue {
                loadBackendModel(
                    instruction: ModelLoadInstruction(modelReference: model, useMtp: nil, mtpModelID: nil),
                    callback: .fetch(path: payload.path)
                )
            } else {
                sendFetchResult(path: payload.path, jsonString: "null")
            }
        case "/admin/api/prompt-lookup/clear":
            clearSharedPromptLookup(path: payload.path)
        case "/admin/api/models/options":
            sendModelOptions(path: payload.path, model: payload.body["model"]?.stringValue)
        case "/v1/models/pin":
            setBackendPinnedModel(payload: payload, pinned: true)
        case "/v1/models/unpin":
            setBackendPinnedModel(payload: payload, pinned: false)
        case "/admin/api/models/ms/download":
            if let repoID = payload.body["repo_id"]?.stringValue {
                startModelScopeDownload(repoID: repoID, path: payload.path)
            } else {
                sendFetchResult(path: payload.path, jsonString: "{\"success\":false,\"status\":\"error\",\"error\":\"missing repo_id\"}")
            }
        case "/admin/api/models/download/cancel":
            let repoID = payload.body["repo_id"]?.stringValue ?? ""
            let provider = payload.body["provider"]?.stringValue ?? ModelRepositoryProvider.huggingFace.rawValue
            cancelModelDownload(
                repoID: repoID,
                providerName: provider,
                path: payload.path
            )
        case "/admin/api/models/update/check", "/admin/api/models/update/download":
            guard let repoID = payload.body["repo_id"]?.stringValue,
                  let providerName = payload.body["provider"]?.stringValue,
                  let provider = ModelRepositoryProvider(rawValue: providerName), provider != .standalone
            else {
                sendFetchResult(path: payload.path, jsonString: #"{"success":false,"code":"invalid_download_identity"}"#)
                return
            }
            Task {
                let json: String
                if payload.path == "/admin/api/models/update/check" {
                    let result = await downloadService.checkModelUpdate(
                        provider: provider, repoID: repoID, token: payload.body["token"]?.stringValue
                    )
                    json = (try? Self.jsonString(result)) ?? #"{"success":false}"#
                } else {
                    let result = await downloadService.startModelUpdateDownload(
                        provider: provider, repoID: repoID,
                        commitSHA: payload.body["commit_sha"]?.stringValue ?? "",
                        token: payload.body["token"]?.stringValue
                    )
                    var response = (try? JSONSerialization.jsonObject(with: JSONEncoder().encode(result))
                        as? [String: Any]) ?? ["success": false]
                    response["provider"] = provider.rawValue
                    json = (try? JSONSerialization.data(withJSONObject: response))
                        .flatMap { String(data: $0, encoding: .utf8) } ?? #"{"success":false}"#
                }
                self.sendFetchResult(path: payload.path, jsonString: json)
            }
        case "/admin/api/models/download/pause", "/admin/api/models/download/resume", "/admin/api/models/download/delete":
            guard let repoID = payload.body["repo_id"]?.stringValue,
                  let providerName = payload.body["provider"]?.stringValue,
                  let provider = ModelRepositoryProvider(rawValue: providerName), provider != .standalone
            else {
                sendFetchResult(path: payload.path, jsonString: #"{"success":false,"code":"invalid_download_identity"}"#)
                return
            }
            Task {
                let json: String
                switch payload.path {
                case "/admin/api/models/download/pause":
                    let paused = await downloadService.pauseDownload(provider: provider, repoID: repoID)
                    json = paused
                        ? #"{"success":true,"status":"pausing"}"#
                        : #"{"success":false,"code":"download_not_active"}"#
                case "/admin/api/models/download/resume":
                    let result = await downloadService.resumeDownload(
                        provider: provider, repoID: repoID, token: payload.body["token"]?.stringValue,
                        downloadOnly: payload.body["download_only"]?.boolValue == true,
                        selectedConfig: payload.body["selected_config"]?.stringValue,
                        mirrorTokenConfirmed: payload.body["mirror_token_confirmed"]?.boolValue == true
                    )
                    json = (try? Self.jsonString(result)) ?? #"{"success":false}"#
                default:
                    let result = await downloadService.deleteDownload(provider: provider, repoID: repoID)
                    json = (try? Self.jsonString(result)) ?? #"{"success":false}"#
                }
                var response = (json.data(using: .utf8).flatMap {
                    try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
                }) ?? ["success": false]
                response["repo_id"] = repoID
                response["provider"] = provider.rawValue
                let responseJSON = (try? JSONSerialization.data(withJSONObject: response))
                    .flatMap { String(data: $0, encoding: .utf8) } ?? json
                self.sendFetchResult(path: payload.path, jsonString: responseJSON)
            }
        case "/admin/api/models/downloads/clear-finished":
            Task {
                let result = await downloadService.clearFinishedDownloads()
                await MainActor.run {
                    self.sendFetchResult(
                        path: payload.path,
                        jsonString: (try? Self.jsonString(result)) ?? #"{"success":false,"error":"Download cleanup failed."}"#
                    )
                }
            }
        case "/admin/api/models/download/reminders/dismiss":
            let provider = payload.body["provider"]?.stringValue.flatMap(ModelRepositoryProvider.init(rawValue:))
            let repoID = payload.body["repo_id"]?.stringValue
            Task {
                await downloadService.dismissRecoveryReminders(provider: provider, repoID: repoID)
                await MainActor.run {
                    self.sendFetchResult(
                        path: payload.path,
                        jsonString: #"{"success":true,"status":"dismissed"}"#
                    )
                }
            }
        case "/admin/api/benchmark/preflight":
            preflightBenchmark(payload: payload)
        case "/admin/api/benchmark/prepare":
            prepareBenchmark(payload: payload)
        case "/admin/api/benchmark":
            runBenchmark(payload: payload)
        case "/admin/api/benchmark/restore":
            restoreBenchmark(path: payload.path)
        case "/admin/api/cache/capacity":
            sendColdCacheCapacity(payload: payload)
        case "/admin/api/audio/synthesis":
            synthesizeSpeech(body: payload.body)
        case "/admin/api/audio/synthesis/cancel":
            speechSynthesisTask?.cancel()
            speechSynthesisTask = nil
        case "/v1/audio/voices":
            proxyVoiceMutation(path: payload.path, method: "POST", body: payload.body)
        default:
            sendFetchResult(path: payload.path, jsonString: emptyPayload(for: payload.path))
        }
    }

    private func handlePatch(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(APIPostPayload.self, from: data),
              payload.path.hasPrefix("/v1/audio/voices/")
        else { return }
        proxyVoiceMutation(path: payload.path, method: "PATCH", body: payload.body)
    }

    private func handleDelete(path: String) {
        guard path.hasPrefix("/v1/audio/voices/") else {
            sendFetchResult(path: path, jsonString: "null")
            return
        }
        let config = configStore.load()
        Task {
            do {
                let data = try await BackendAPIClient(host: config.host, port: config.port)
                    .deleteData(path: path)
                let json = String(data: data, encoding: .utf8) ?? "null"
                await MainActor.run { self.sendFetchResult(path: path, jsonString: json) }
            } catch {
                let json = (try? Self.jsonString(ErrorPayload(success: false, error: error.localizedDescription))) ?? "null"
                await MainActor.run { self.sendFetchResult(path: path, jsonString: json) }
            }
        }
    }

    private func proxyVoiceFetch(path: String, backendPath: String, preview: Bool) {
        let config = configStore.load()
        Task {
            do {
                let response = try await BackendAPIClient(host: config.host, port: config.port)
                    .fetchDataWithContentType(path: backendPath)
                let json: String
                if preview {
                    json = (try? Self.jsonString(VoicePreviewPayload(
                        contentType: response.contentType ?? "application/octet-stream",
                        dataBase64: response.data.base64EncodedString()
                    ))) ?? "null"
                } else {
                    json = String(data: response.data, encoding: .utf8) ?? "null"
                }
                await MainActor.run { self.sendFetchResult(path: path, jsonString: json) }
            } catch {
                let json = (try? Self.jsonString(ErrorPayload(success: false, error: error.localizedDescription))) ?? "null"
                await MainActor.run { self.sendFetchResult(path: path, jsonString: json) }
            }
        }
    }

    private func synthesizeSpeech(body: [String: JSONValue]) {
        speechSynthesisTask?.cancel()
        let config = configStore.load()
        speechSynthesisTask = Task { [weak self] in
            do {
                let response = try await BackendAPIClient(host: config.host, port: config.port).synthesizeSpeech(body: body)
                try Task.checkCancellation()
                let json = try Self.jsonString(VoicePreviewPayload(contentType: "audio/wav", dataBase64: response.data.base64EncodedString()))
                self?.sendFetchResult(path: "/admin/api/audio/synthesis", jsonString: json)
            } catch {
                guard !Task.isCancelled else { return }
                let json = (try? Self.jsonString(ErrorPayload(success: false, error: error.localizedDescription))) ?? "null"
                self?.sendFetchResult(path: "/admin/api/audio/synthesis", jsonString: json)
            }
        }
    }

    private func proxyVoiceMutation(path: String, method: String, body: [String: JSONValue]) {
        let config = configStore.load()
        Task {
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                let data = method == "PATCH"
                    ? try await client.patchJSON(path: path, body: body)
                    : try await client.postJSON(path: path, body: body)
                let json = String(data: data, encoding: .utf8) ?? "null"
                await MainActor.run { self.sendFetchResult(path: path, jsonString: json) }
            } catch {
                let json = (try? Self.jsonString(ErrorPayload(success: false, error: error.localizedDescription))) ?? "null"
                await MainActor.run { self.sendFetchResult(path: path, jsonString: json) }
            }
        }
    }

    private func handleIncidentFetch(path: String) {
        do {
            let request = try Self.incidentRequest(from: path)
            switch request.route {
            case .list:
                let payload = incidentStore.listPayload(matching: request.query)
                sendFetchResult(path: path, jsonString: try Self.incidentJSONString(payload))
            case .detail(let id):
                guard let incident = incidentStore.detail(id: id) else {
                    sendFetchResult(
                        path: path,
                        jsonString: Self.incidentErrorJSON(
                            code: "incident_not_found",
                            error: "The requested incident does not exist."
                        )
                    )
                    return
                }
                sendFetchResult(
                    path: path,
                    jsonString: try Self.incidentJSONString(
                        BackendIncidentDetailPayload(incident: incident)
                    )
                )
            case .export:
                exportIncidentHistory(path: path, query: request.query)
            }
        } catch {
            sendFetchResult(
                path: path,
                jsonString: Self.incidentErrorJSON(
                    code: "invalid_incident_query",
                    error: error.localizedDescription
                )
            )
        }
    }

    private func clearIncidentHistory(path: String) {
        do {
            try incidentStore.clear()
            sendFetchResult(
                path: path,
                jsonString: #"{"success":true,"status":"cleared"}"#
            )
        } catch {
            sendFetchResult(
                path: path,
                jsonString: Self.incidentErrorJSON(
                    code: "incident_clear_failed",
                    error: error.localizedDescription
                )
            )
        }
    }

    private func exportRuntimeLog(json: String) {
        guard let request = try? RuntimeLogExportRequest.decode(json) else {
            IronMLXAppLogger.error("event=runtime_log_export_failed reason=invalid_request")
            sendJavaScript("onRuntimeLogExported('failed')")
            return
        }
        Task { [weak self] in
            guard let self else { return }
            let status = await runtimeLogExporter.export(request)
            sendJavaScript("onRuntimeLogExported(\(Self.jsStringLiteral(status)))")
        }
    }

    private func exportIncidentHistory(path: String, query: BackendIncidentQuery) {
        let data: Data
        do {
            data = try incidentStore.exportData(matching: query)
        } catch {
            sendFetchResult(
                path: path,
                jsonString: Self.incidentErrorJSON(
                    code: "incident_export_failed",
                    error: error.localizedDescription
                )
            )
            return
        }

        let panel = NSSavePanel()
        let timestamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "-")
        panel.nameFieldStringValue = "ironmlx-incidents-\(timestamp).json"
        panel.canCreateDirectories = true
        let completion: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            guard let self else {
                return
            }
            guard response == .OK, let destination = panel.url else {
                self.sendFetchResult(
                    path: path,
                    jsonString: #"{"success":true,"status":"cancelled"}"#
                )
                return
            }
            do {
                try data.write(to: destination, options: .atomic)
                self.sendFetchResult(
                    path: path,
                    jsonString: #"{"success":true,"status":"exported"}"#
                )
            } catch {
                self.sendFetchResult(
                    path: path,
                    jsonString: Self.incidentErrorJSON(
                        code: "incident_export_write_failed",
                        error: error.localizedDescription
                    )
                )
            }
        }
        if let window = webView?.window {
            panel.beginSheetModal(for: window, completionHandler: completion)
        } else {
            panel.begin(completionHandler: completion)
        }
    }

    private func exportDiagnosticBundle() {
        let config = configStore.load()
        diagnosticExportCoordinator.export(config: config, backendRunning: backend.isRunning) { [weak self] result in
            guard let self,
                  let data = try? JSONEncoder().encode(result),
                  let json = String(data: data, encoding: .utf8) else { return }
            self.sendJavaScript("onDiagnosticExportResult(\(Self.jsStringLiteral(json)))")
        }
    }

    private func sendColdCacheCapacity(payload: APIPostPayload) {
        let requested = payload.body["cache_dir"]?.stringValue ?? payload.body["dir"]?.stringValue
        let directory = requested.flatMap { BackendLaunchOptions.ssdPrefixCacheDirectory($0) }
            ?? BackendLaunchOptions.defaultPagedPrefixCacheDirectory
        let capacity = ColdCacheCapacityPolicy.capacity(forDirectoryPath: directory)
        let json = (try? Self.jsonString(capacity)) ?? "{\"min_gb\":1,\"max_gb\":100,\"default_gb\":10,\"reserve_gb\":10}"
        sendFetchResult(path: payload.path, jsonString: json)
    }

    /// The load options the backend reports for `model` before it is loaded,
    /// with the model id, so the page can match them to its open dialog.
    private func sendModelOptions(path: String, model: String?) {
        guard let model, let modelDir = scanner.resolveModelPath(for: model) else {
            sendFetchResult(path: path, jsonString: #"{"success":false,"code":"model_path_not_found"}"#)
            return
        }
        let config = configStore.load()
        Task {
            let result: String
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                let options = try await client.fetchModelOptions(modelDir: modelDir)
                result = #"{"success":true,"model":\#(Self.jsStringLiteral(model)),"options":\#(options)}"#
            } catch {
                result = self.backendErrorJSON(error)
            }
            await MainActor.run {
                self.sendFetchResult(path: path, jsonString: result)
            }
        }
    }

    private func clearSharedPromptLookup(path: String) {
        let config = configStore.load()
        Task {
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                try await client.waitUntilReady()
                let response = try await client.clearSharedPromptLookup()
                let json = try Self.jsonString(response)
                await MainActor.run {
                    self.sendFetchResult(path: path, jsonString: json)
                }
            } catch {
                let errorJSON = self.backendErrorJSON(error)
                await MainActor.run {
                    self.sendFetchResult(path: path, jsonString: errorJSON)
                }
            }
        }
    }

    private func preflightBenchmark(payload: APIPostPayload) {
        guard let target = benchmarkTarget(from: payload) else {
            sendFetchResult(path: payload.path, jsonString: benchmarkTargetUnavailableJSON())
            return
        }
        let config = configStore.load()
        let client = BackendAPIClient(host: config.host, port: config.port)

        Task {
            do {
                let result = try await benchmarkSessionCoordinator.preflight(
                    client: client,
                    targetModel: target.model
                )
                let json = try Self.jsonString(result)
                await MainActor.run {
                    self.sendFetchResult(path: payload.path, jsonString: json)
                }
            } catch {
                let fallback = BenchmarkExclusivePreflightResult(
                    success: true,
                    targetModel: target.model,
                    activeRequests: 0,
                    queuedRequests: 0,
                    loadedModels: [],
                    defaultModel: nil,
                    nonTargetModels: [],
                    willUnloadCount: 0
                )
                let json = (try? Self.jsonString(fallback)) ?? "{\"success\":true}"
                await MainActor.run {
                    self.sendFetchResult(path: payload.path, jsonString: json)
                }
            }
        }
    }

    private func prepareBenchmark(payload: APIPostPayload) {
        guard let target = benchmarkTarget(from: payload) else {
            sendFetchResult(path: payload.path, jsonString: benchmarkTargetUnavailableJSON())
            return
        }
        let config = configStore.load()
        let client = BackendAPIClient(host: config.host, port: config.port)

        Task {
            do {
                try await self.backend.ensureRunning()
                try await client.waitUntilReady()
                let result = try await benchmarkSessionCoordinator.prepare(
                    client: client,
                    targetModel: target.model,
                    targetModelPath: target.path,
                    targetNgramTable: self.parameterStore.parameters(for: target.model)?.ngramTableValue,
                    targetKvPrecision: self.parameterStore.parameters(for: target.model)?.kvPrecisionValue,
                    validateModelPath: self.benchmarkModelPathValidator(config: config),
                    audioResources: { [scanner = self.scanner, parameterStore = self.parameterStore] model in
                        try scanner.audioResources(
                            for: model,
                            execution: parameterStore.parameters(for: model)?.audioExecution
                        )
                    },
                    loadActivity: self.loadActivity
                )
                let json = try Self.jsonString(result)
                await MainActor.run {
                    self.sendFetchResult(path: payload.path, jsonString: json)
                    self.sendScannedModels()
                }
            } catch {
                let json = self.benchmarkExclusiveErrorJSON(error)
                await MainActor.run {
                    self.sendFetchResult(path: payload.path, jsonString: json)
                    self.sendScannedModels()
                }
            }
        }
    }

    private func runBenchmark(payload: APIPostPayload) {
        let config = configStore.load()
        guard let model = payload.body["model"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines),
              !model.isEmpty,
              let modelPath = try? scanner.verifiedModelPath(for: model)
        else {
            sendFetchResult(
                path: payload.path,
                jsonString: "{\"success\":false,\"error\":\"Benchmark model is not available locally.\"}"
            )
            return
        }
        let request = BenchmarkRequest(
            model: model,
            modelPath: modelPath,
            promptTokens: payload.body["prompt_tokens"]?.intValue ?? 1024,
            maxTokens: payload.body["max_tokens"]?.intValue ?? 128,
            batchSize: payload.body["batch_size"]?.intValue ?? 1
        )
        let client = BackendAPIClient(host: config.host, port: config.port)

        Task {
            do {
                guard await benchmarkSessionCoordinator.canRunBenchmark(targetModel: model) else {
                    throw BenchmarkExclusiveSessionError.notPrepared
                }
                let result = try await benchmarkService.run(
                    request: request,
                    host: config.host,
                    port: config.port,
                    client: client
                )
                let json = try Self.jsonString(result)
                await MainActor.run {
                    self.sendFetchResult(path: payload.path, jsonString: json)
                }
            } catch {
                let failure = ErrorPayload(
                    success: false,
                    error: error.localizedDescription,
                    code: DashboardErrorClassifier.code(for: error)
                )
                let json = (try? Self.jsonString(failure)) ?? "{\"success\":false,\"error\":\"Benchmark failed.\"}"
                await MainActor.run {
                    self.sendFetchResult(path: payload.path, jsonString: json)
                }
            }
        }
    }

    private func restoreBenchmark(path: String) {
        let config = configStore.load()
        let client = BackendAPIClient(host: config.host, port: config.port)

        Task {
            do {
                let result = try await benchmarkSessionCoordinator.restore(
                    client: client,
                    validateModelPath: self.benchmarkModelPathValidator(config: config),
                    loadActivity: self.loadActivity
                )
                let json = try Self.jsonString(result)
                await MainActor.run {
                    if result.status != "not_active" {
                        self.updateConfig {
                            $0.replaceLoadedModels(result.restoredModels, defaultModel: result.defaultModel)
                        }
                        notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: self)
                    }
                    self.sendFetchResult(path: path, jsonString: json)
                    self.sendScannedModels()
                }
            } catch {
                let json = self.benchmarkExclusiveErrorJSON(error)
                await MainActor.run {
                    self.sendFetchResult(path: path, jsonString: json)
                    self.sendScannedModels()
                }
            }
        }
    }

    private func startHuggingFaceDownload(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(HuggingFaceDownloadPayload.self, from: data)
        else {
            let result = ModelDownloadCompletion(
                success: false,
                message: nil,
                error: "Invalid HuggingFace download request.",
                code: "hf_download_failed",
                repoID: nil
            )
            sendDownloadComplete(result)
            return
        }

        Task {
            let result = await downloadService.downloadHuggingFace(
                repoID: payload.repoID,
                token: payload.token,
                useHfMirror: payload.useHfMirror == true,
                mirrorTokenConfirmed: payload.mirrorTokenConfirmed == true,
                progress: { [weak self] progress in
                    await MainActor.run {
                        self?.sendJavaScript(
                            "onDownloadProgress("
                                + "\(Self.jsStringLiteral(ModelRepositoryProvider.huggingFace.rawValue)), "
                                + "\(Self.jsStringLiteral(payload.repoID)), "
                                + "\(progress.percent), "
                                + "\(Self.jsStringLiteral(progress.filename)))"
                        )
                    }
                }
            )
            await MainActor.run {
                self.sendDownloadComplete(result)
                if result.success {
                    self.sendScannedModels()
                }
            }
        }
    }

    private func searchHuggingFace(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(HuggingFaceSearchPayload.self, from: data)
        else {
            return
        }

        cancelHuggingFaceSearch()
        let downloadService = downloadService
        let versionService = versionService
        huggingFaceSearchTask = Task { [weak self] in
            do {
                var results = try await downloadService.searchHuggingFace(
                    query: payload.query,
                    sort: payload.sort,
                    token: payload.token,
                    useHfMirror: payload.useHfMirror == true,
                    mirrorTokenConfirmed: payload.mirrorTokenConfirmed == true
                )
                try Task.checkCancellation()
                guard let self else {
                    return
                }
                let backendModels = await backendLoadedModels()
                try Task.checkCancellation()
                let loadedPaths = Set(backendModels.map(\.path))
                for index in results.indices {
                    try Task.checkCancellation()
                    let repoID = results[index].modelId ?? results[index].id
                    let local = versionService.searchLocalState(
                        provider: .huggingFace,
                        repoID: repoID,
                        remoteCommitSHA: results[index].sha,
                        loadedModelPaths: loadedPaths
                    )
                    results[index].localState = local.state
                    results[index].localCommitSHA = local.localCommitSHA
                }
                let json = (try? Self.jsonString(results)) ?? "[]"
                try Task.checkCancellation()
                self.sendJavaScript(
                    "onSearchResults(\(payload.requestID), \(Self.jsStringLiteral(json)))"
                )
            } catch {
                guard !Task.isCancelled else {
                    return
                }
                let code: String?
                if let resolutionError = error as? RepositoryResolutionError {
                    switch resolutionError {
                    case .notFound:
                        code = "repo_not_found"
                    case .invalidCommit, .incompleteMetadata:
                        code = nil
                    }
                } else {
                    code = nil
                }
                let result = ModelDownloadCompletion(
                    success: false,
                    message: nil,
                    error: error.localizedDescription,
                    code: code,
                    repoID: payload.query
                )
                let json = (try? Self.jsonString(result))
                    ?? #"{"success":false,"error":"HuggingFace search failed."}"#
                self?.sendJavaScript(
                    "onSearchError(\(payload.requestID), \(Self.jsStringLiteral(json)))"
                )
            }
        }
    }

    private func cancelHuggingFaceSearch() {
        huggingFaceSearchTask?.cancel()
        huggingFaceSearchTask = nil
    }

    private func startModelScopeDownload(repoID: String, path: String) {
        Task {
            let response = await downloadService.startModelScopeDownload(repoID: repoID)
            let json = (try? Self.jsonString(response)) ?? "{\"success\":false,\"status\":\"error\"}"
            await MainActor.run {
                self.sendFetchResult(path: path, jsonString: json)
            }
        }
    }

    private func cancelModelDownload(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(ModelDownloadCancellationPayload.self, from: data)
        else {
            return
        }
        cancelModelDownload(repoID: payload.repoID, providerName: payload.provider, path: nil)
    }

    private func cancelModelDownload(repoID: String, providerName: String, path: String?) {
        guard let provider = ModelRepositoryProvider(rawValue: providerName) else {
            if let path {
                sendFetchResult(path: path, jsonString: "{\"success\":false,\"code\":\"invalid_download_identity\"}")
            }
            return
        }
        Task {
            let cancelled = await downloadService.cancelDownload(
                provider: provider,
                repoID: repoID
            )
            let json = cancelled
                ? "{\"success\":true,\"status\":\"cancelling\"}"
                : "{\"success\":false,\"code\":\"download_not_active\"}"
            await MainActor.run {
                if let path {
                    self.sendFetchResult(path: path, jsonString: json)
                }
            }
        }
    }

    private func deleteModels(json: String) {
        guard let data = json.data(using: .utf8),
              let modelIDs = try? JSONDecoder().decode([String].self, from: data)
        else {
            let result = Self.modelOperationErrorJSON(
                error: "Invalid model deletion request.",
                code: "model_delete_invalid_request"
            )
            sendJavaScript("onModelsDeleted(\(Self.jsStringLiteral(result)))")
            return
        }

        do {
            let result = try deletionService.deleteModels(modelIDs)
            let resultJSON = (try? Self.jsonString(result)) ?? "{}"
            syncLoadedModels()
            sendScannedModels(
                afterScanJavaScript: "onModelsDeleted(\(Self.jsStringLiteral(resultJSON)))"
            )
        } catch {
            let result = Self.modelOperationErrorJSON(
                error: error.localizedDescription,
                code: "model_delete_failed"
            )
            sendJavaScript("onModelsDeleted(\(Self.jsStringLiteral(result)))")
        }
    }

    private func verifyModelIntegrity(repoID: String) {
        let repoID = repoID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !repoID.isEmpty else {
            return
        }
        Task {
            do {
                let result = try await integrityService.verify(repoID: repoID) { [weak self] status in
                    guard status.state == "verifying" else {
                        return
                    }
                    let json = (try? Self.jsonString(status)) ?? "{}"
                    Task { @MainActor in
                        self?.sendJavaScript(
                            "onModelIntegrityStatus(\(Self.jsStringLiteral(json)))"
                        )
                    }
                }
                let json = (try? Self.jsonString(result)) ?? "{}"
                await MainActor.run {
                    self.sendJavaScript(
                        "onModelIntegrityStatus(\(Self.jsStringLiteral(json)))"
                    )
                    self.sendScannedModels()
                }
            } catch {
                let status = ModelIntegrityStatus(
                    repoID: repoID,
                    state: "error",
                    error: error.localizedDescription
                )
                let json = (try? Self.jsonString(status)) ?? "{}"
                await MainActor.run {
                    self.sendJavaScript(
                        "onModelIntegrityStatus(\(Self.jsStringLiteral(json)))"
                    )
                }
            }
        }
    }

    private func listModelVersions(json: String) {
        guard let payload = decodeVersionRepositoryPayload(json),
              let provider = ModelRepositoryProvider(rawValue: payload.provider)
        else {
            sendModelVersionOperationError(
                "Invalid model version request.",
                code: "model_version_invalid_request"
            )
            return
        }
        Task {
            let loadedModels = await backendLoadedModels()
            let loadedPaths = Set(loadedModels.map(\.path))
            let repoID = payload.repoID
            do {
                let service = versionService
                let list = try await Task.detached {
                    try service.versions(
                        provider: provider,
                        repoID: repoID,
                        loadedModelPaths: loadedPaths
                    )
                }.value
                let result = try Self.jsonString(list)
                await MainActor.run {
                    self.sendJavaScript(
                        "onModelVersions(\(Self.jsStringLiteral(result)))"
                    )
                }
            } catch {
                await MainActor.run {
                    self.sendModelVersionOperationError(
                        error.localizedDescription,
                        code: DashboardErrorClassifier.code(for: error)
                    )
                }
            }
        }
    }

    private func activateModelVersion(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(ModelVersionActivationPayload.self, from: data),
              let provider = ModelRepositoryProvider(rawValue: payload.provider)
        else {
            sendModelVersionOperationError(
                "Invalid model version activation request.",
                code: "model_version_invalid_request"
            )
            return
        }
        let config = configStore.load()
        let repoID = payload.repoID
        let commitSHA = payload.commitSHA
        let fullChecksum = config.verifyModelOnLoad == true
        Task {
            let service = versionService
            do {
                let loadedModels = try await requiredBackendLoadedModels()
                let loaded = loadedModel(
                    provider: provider,
                    repoID: repoID,
                    in: loadedModels
                )
                let activation = try await Task.detached {
                    try service.activate(
                        provider: provider,
                        repoID: repoID,
                        commitSHA: commitSHA,
                        fullChecksum: fullChecksum
                    )
                }.value
                var reloadStatus: String?
                if let loaded {
                    do {
                        let scanner = scanner
                        let parameterStore = parameterStore
                        let loadActivity = loadActivity
                        let response = try await loadActivity.track(
                            model: loaded.id,
                            variant: loaded.mtpModelDir == nil ? .plain : .mtp,
                            origin: .dashboard,
                            kind: .reload
                        ) { ticket in
                            loadActivity.enterAppStage(ticket, .verifyingFiles)
                            let targetPath = try await scanner.verifiedModelPathAsync(
                                for: repoID,
                                fullChecksum: false
                            )
                            let parameters = parameterStore.parameters(for: loaded.id)
                                ?? parameterStore.parameters(for: repoID)
                            let request = BackendLoadModelRequest(
                                model: loaded.id,
                                modelDir: targetPath,
                                setDefault: loaded.isDefault,
                                maxCacheCap: parameters?.maxCacheCap,
                                maxSequences: parameters?.maxSequencesValue,
                                pinned: loaded.pinned,
                                mtpModelDir: loaded.mtpModelDir,
                                mtpDraftTokens: loaded.mtpDraftTokens,
                                promptLookup: loaded.promptLookup,
                                ngramTable: parameters?.ngramTableValue,
                                kvPrecision: parameters?.kvPrecisionValue,
                                reloadWhenIdle: true,
                                deferWhenBusy: false,
                                samplingDefaults: (parameters?.samplingDefaults ?? .empty).filtered(for: scanner.model(for: repoID)?.capabilities),
                                audio: try scanner.audioResources(
                                    for: repoID,
                                    execution: parameters?.audioExecution
                                ),
                                decision: parameters?.decision
                            )
                            return try await loadActivity.loadThroughBackend(ticket, request: request)
                        }
                        reloadStatus = response.status
                        await MainActor.run {
                            self.persistBackendLoadedModels(response.loadedModels)
                        }
                    } catch {
                        if let previousCommit = activation.previousCommitSHA {
                            _ = try? await Task.detached {
                                try service.activate(
                                    provider: provider,
                                    repoID: repoID,
                                    commitSHA: previousCommit,
                                    fullChecksum: false
                                )
                            }.value
                        }
                        throw error
                    }
                }
                let result = ModelVersionBridgeOperationResult(
                    success: true,
                    provider: provider.rawValue,
                    repoID: repoID,
                    activeCommitSHA: activation.activeCommitSHA,
                    deletedCommitSHAs: nil,
                    reclaimedBytes: nil,
                    reloadStatus: reloadStatus,
                    error: nil
                )
                let resultJSON = try Self.jsonString(result)
                await MainActor.run {
                    self.sendJavaScript(
                        "onModelVersionOperation(\(Self.jsStringLiteral(resultJSON)))"
                    )
                    self.sendScannedModels()
                    self.listModelVersions(json: json)
                }
            } catch {
                await MainActor.run {
                    self.sendModelVersionOperationError(
                        error.localizedDescription,
                        code: DashboardErrorClassifier.code(for: error)
                    )
                    self.listModelVersions(json: json)
                    self.sendScannedModels()
                }
            }
        }
    }

    private func deleteModelVersions(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(ModelVersionDeletionPayload.self, from: data),
              let provider = ModelRepositoryProvider(rawValue: payload.provider)
        else {
            sendModelVersionOperationError(
                "Invalid model version deletion request.",
                code: "model_version_invalid_request"
            )
            return
        }
        let repoID = payload.repoID
        let commitSHAs = payload.commitSHAs
        Task {
            let service = versionService
            do {
                let loadedModels = try await requiredBackendLoadedModels()
                let loadedPaths = Set(loadedModels.map(\.path))
                let deletion = try await Task.detached {
                    try service.deleteVersions(
                        provider: provider,
                        repoID: repoID,
                        commitSHAs: commitSHAs,
                        loadedModelPaths: loadedPaths
                    )
                }.value
                let result = ModelVersionBridgeOperationResult(
                    success: true,
                    provider: provider.rawValue,
                    repoID: repoID,
                    activeCommitSHA: nil,
                    deletedCommitSHAs: deletion.deletedCommitSHAs,
                    reclaimedBytes: deletion.reclaimedBytes,
                    reloadStatus: nil,
                    error: nil
                )
                let resultJSON = try Self.jsonString(result)
                await MainActor.run {
                    self.sendJavaScript(
                        "onModelVersionOperation(\(Self.jsStringLiteral(resultJSON)))"
                    )
                    self.sendScannedModels()
                    self.listModelVersions(json: json)
                }
            } catch {
                await MainActor.run {
                    self.sendModelVersionOperationError(
                        error.localizedDescription,
                        code: DashboardErrorClassifier.code(for: error)
                    )
                    self.listModelVersions(json: json)
                }
            }
        }
    }

    private func sendModelVersionOperationError(_ message: String, code: String) {
        let result = ModelVersionBridgeOperationResult(
            success: false,
            provider: nil,
            repoID: nil,
            activeCommitSHA: nil,
            deletedCommitSHAs: nil,
            reclaimedBytes: nil,
            reloadStatus: nil,
            code: code,
            error: message
        )
        let json = (try? Self.jsonString(result)) ?? #"{"success":false}"#
        sendJavaScript("onModelVersionOperation(\(Self.jsStringLiteral(json)))")
    }

    private func sendDownloadComplete(_ result: ModelDownloadCompletion) {
        let json = (try? Self.jsonString(result)) ?? "{\"success\":false,\"error\":\"Download failed.\"}"
        sendJavaScript("onDownloadComplete(\(Self.jsStringLiteral(json)))")
    }

    private func loadBackendModel(instruction: ModelLoadInstruction, callback: ModelOperationCallback) {
        let model = instruction.modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else {
            deliverModelOperationResult(
                error: "No model is configured.",
                code: "model_required",
                callback: callback
            )
            return
        }
        if instruction.useDFlash2 == true {
            loadBackendModelWithDFlash2(instruction: instruction, callback: callback)
            return
        }
        if let readiness = scanner.readiness(for: model), !readiness.isLoadable {
            let detail = readiness.message ?? "Model snapshot is not ready to load."
            deliverModelOperationResult(
                error: detail,
                code: readiness.reasonCode ?? "operation_failed",
                callback: callback
            )
            return
        }
        let config = configStore.load()
        let capabilities = scanner.model(for: model)?.capabilities
        let besideDFlash2 = configuredDFlash2Target(in: config) != nil
        if besideDFlash2, capabilities?.runsBesideDFlash2 != true {
            deliverModelOperationResult(
                error: "Unload the current DFlash2 model before loading another generation model.",
                code: "dflash2_unload_required",
                callback: callback
            )
            return
        }
        let pinned = config.pinnedModelReferences.contains(model)
        let resolvedModel: String
        do {
            resolvedModel = try scanner.verifiedModelPath(
                for: model,
                fullChecksum: false
            )
        } catch {
            deliverModelOperationResult(
                error: error.localizedDescription,
                code: DashboardErrorClassifier.code(for: error),
                callback: callback
            )
            return
        }
        let maxCacheCap = capabilities?.supportsKvCache != false
            ? ModelLoadParameters.maxCacheCap(
                for: model,
                scanner: scanner,
                parameterStore: parameterStore,
                activeKvOffloadEnabled: config.activeKvOffload == true
            )
            : nil
        let promptLookup = capabilities?.supportsPromptLookup != false
            ? promptLookupConfig(for: model, instruction: instruction)
            : nil
        let mtpRuntime: ModelMtpRuntime?
        do {
            mtpRuntime = capabilities?.supportsMtp != false
                ? try ModelMtpRuntimeResolver.runtime(
                    for: model,
                    useMtp: instruction.useMtp,
                    explicitMtpModelID: instruction.mtpModelID,
                    scanner: scanner,
                    parameterStore: parameterStore,
                    fullChecksum: false
                )
                : nil
        } catch {
            deliverModelOperationResult(
                error: error.localizedDescription,
                code: DashboardErrorClassifier.code(for: error),
                callback: callback
            )
            return
        }
        let loadActivity = loadActivity
        Task {
            do {
                let (response, loadMtpRuntime) = try await loadActivity.track(
                    model: model,
                    variant: mtpRuntime == nil ? .plain : .mtp,
                    origin: .dashboard
                ) { ticket in
                    let loadModelPath: String
                    let loadMtpRuntime: ModelMtpRuntime?
                    if config.verifyModelOnLoad == true {
                        loadActivity.enterAppStage(ticket, .verifyingFiles)
                        loadModelPath = try await self.scanner.verifiedModelPathAsync(
                            for: model,
                            fullChecksum: true
                        )
                        loadMtpRuntime = capabilities?.supportsMtp != false
                            ? try await ModelMtpRuntimeResolver.runtimeAsync(
                                for: model,
                                useMtp: instruction.useMtp,
                                explicitMtpModelID: instruction.mtpModelID,
                                scanner: self.scanner,
                                parameterStore: self.parameterStore,
                                fullChecksum: true
                            )
                            : nil
                    } else {
                        loadModelPath = resolvedModel
                        loadMtpRuntime = mtpRuntime
                    }
                    let client = BackendAPIClient(host: config.host, port: config.port)
                    try await loadActivity.prepareBackend(
                        ticket,
                        startBackend: {
                            try await self.backend.ensureRunning()
                            try await client.waitUntilReady()
                        },
                        syncModels: {
                            await LocalModelBackendRegistrar.registerLoadTarget(
                                model,
                                config: config,
                                scanner: self.scanner,
                                parameterStore: self.parameterStore,
                                client: client,
                                ledger: self.registrationLedger,
                                launchID: self.backend.currentLaunchID
                            )
                        }
                    )
                    let loadedModels = try await client.fetchLoadedModels()
                    let setDefault = !besideDFlash2 && !["embedding", "asr", "alignment", "diarization", "audio_separation"].contains(capabilities?.runtimeKind ?? "") && Self.shouldSetDefaultWhenLoadingModel(
                        model,
                        config: config,
                        currentLoadedModelCount: loadedModels.count
                    )
                    let request = BackendLoadModelRequest(
                        model: model,
                        modelDir: loadModelPath,
                        setDefault: setDefault,
                        maxCacheCap: maxCacheCap,
                        maxSequences: capabilities?.supportsKvCache != false
                            ? self.parameterStore.parameters(for: model)?.maxSequencesValue
                            : nil,
                        pinned: pinned,
                        mtpModelDir: loadMtpRuntime?.modelDir,
                        mtpDraftTokens: loadMtpRuntime?.draftTokens,
                        promptLookup: promptLookup,
                        ngramTable: self.parameterStore.parameters(for: model)?.ngramTableValue,
                        kvPrecision: self.parameterStore.parameters(for: model)?.kvPrecisionValue,
                        reloadWhenIdle: false,
                        samplingDefaults: (
                            self.parameterStore.parameters(for: model)?.samplingDefaults ?? .empty
                        ).filtered(for: capabilities),
                        audio: try self.scanner.audioResources(
                            for: model,
                            execution: self.parameterStore.parameters(for: model)?.audioExecution
                        ),
                        decision: self.parameterStore.parameters(for: model)?.decision
                    )
                    // The Flash plan is shown when available; a failed preview
                    // does not stop the load.
                    if let plan = try? await client.previewLoadPlan(request) {
                        self.sendJavaScript("onModelLoadPlan(\(Self.jsStringLiteral(plan)))")
                    }
                    let response = try await loadActivity.loadThroughBackend(ticket, request: request)
                    return (response, loadMtpRuntime)
                }
                let json = try Self.jsonString(response)
                self.persistMtpLoadPreferenceIfRequested(
                    model: model,
                    instruction: instruction,
                    mtpRuntime: loadMtpRuntime
                )
                self.persistDFlash2LoadPreferenceIfRequested(
                    model: model,
                    instruction: instruction
                )
                self.persistBackendLoadedModels(
                    response.loadedModels,
                    parameterConfirmedModelIDs: [model]
                )
                self.deliverModelOperationResult(jsonString: json, callback: callback)
                self.sendScannedModels()
            } catch {
                self.deliverBackendError(error, callback: callback)
            }
        }
    }

    private func loadBackendModelWithDFlash2(
        instruction: ModelLoadInstruction,
        callback: ModelOperationCallback,
        rollbackConfig: AppConfig? = nil,
        rollbackParameters: ModelParameters? = nil
    ) {
        let model = instruction.modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        let previousConfig = rollbackConfig ?? configStore.load()
        let previousParameters = rollbackConfig == nil
            ? parameterStore.parameters(for: model)
            : rollbackParameters
        do {
            try parameterStore.recordDFlash2LoadPreference(
                modelID: model,
                enabled: true,
                dflash2ModelID: instruction.dflash2ModelID
            )
        } catch {
            deliverModelOperationResult(
                error: error.localizedDescription,
                code: DashboardErrorClassifier.code(for: error),
                callback: callback
            )
            return
        }
        var dflash2Config = previousConfig
        // The target replaces every other generation model; speech and the other
        // models that run beside it load again after the restart.
        dflash2Config.loadedModels = [model]
            + modelsBesideDFlash2(previousConfig.restoredModelReferences, target: model)
        dflash2Config.defaultModel = model
        dflash2Config.pinnedModels = previousConfig.pinnedModelReferences
            .filter(dflash2Config.restoredModelReferences.contains)
        guard configStore.save(dflash2Config) else {
            try? parameterStore.replaceParameters(for: model, with: previousParameters)
            deliverModelOperationResult(
                error: "DFlash2 configuration could not be persisted.",
                code: "settings_persist_failed",
                callback: callback
            )
            return
        }
        let scanner = scanner
        let parameterStore = parameterStore
        let fullChecksum = dflash2Config.verifyModelOnLoad == true
        let flow = DFlash2ActivationFlow(
            backend: backend,
            configStore: configStore,
            parameterStore: parameterStore,
            loadActivity: loadActivity,
            verify: {
                _ = try await ModelDFlash2RuntimeResolver.runtimeAsync(
                    for: model,
                    useDFlash2: true,
                    explicitDraftModelID: instruction.dflash2ModelID,
                    scanner: scanner,
                    parameterStore: parameterStore,
                    fullChecksum: fullChecksum
                )
            }
        )
        Task {
            do {
                let result = try await flow.run(
                    model: model,
                    kind: rollbackConfig == nil ? .load : .reload,
                    previousConfig: previousConfig,
                    previousParameters: previousParameters
                )
                let json = try Self.jsonString(result)
                self.deliverModelOperationResult(jsonString: json, callback: callback)
                self.sendScannedModels()
                self.notificationCenter.post(
                    name: .ironMLXLoadedModelsDidChange,
                    object: self
                )
            } catch {
                self.deliverModelOperationResult(
                    error: error.localizedDescription,
                    code: (error as? DFlash2AppActivationError)?.failureCode
                        ?? (error as? ModelLoadCancelledError)?.code,
                    callback: callback
                )
                self.sendScannedModels()
            }
        }
    }

    private func unloadBackendModel(modelReference: String, callback: ModelOperationCallback) {
        let model = modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else {
            deliverModelOperationResult(
                error: "No model is configured.",
                code: "model_required",
                callback: callback
            )
            return
        }
        let config = configStore.load()
        if configuredDFlash2Target(in: config) == model {
            unloadBackendDFlash2Model(
                model: model,
                previousConfig: config,
                callback: callback
            )
            return
        }
        let resolvedModel = scanner.resolveModelPath(for: model)
        Task {
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                try await client.waitUntilReady()
                let response = try await client.unloadModel(model: model, modelDir: resolvedModel)
                self.registrationLedger.forget(model: model)
                let json = try Self.jsonString(response)
                await MainActor.run {
                    self.persistBackendLoadedModels(response.loadedModels)
                    self.deliverModelOperationResult(jsonString: json, callback: callback)
                    self.sendScannedModels()
                }
            } catch {
                await MainActor.run {
                    self.deliverBackendError(error, callback: callback)
                }
            }
        }
    }

    private func unloadBackendDFlash2Model(
        model: String,
        previousConfig: AppConfig,
        callback: ModelOperationCallback
    ) {
        // Leaving the loaded list is enough to end DFlash2 mode. The saved setting
        // stays, so the next load uses DFlash2 again.
        var ordinaryConfig = previousConfig
        ordinaryConfig.recordUnloadedModel(model)
        guard configStore.save(ordinaryConfig) else {
            deliverModelOperationResult(
                error: "DFlash2 unload configuration could not be persisted.",
                code: "settings_persist_failed",
                callback: callback
            )
            return
        }
        backend.refreshConfirmedSnapshot()
        Task {
            let result = await self.backend.restart(intent: .plannedRestart)
            if result.success {
                let json = (try? Self.jsonString(result))
                    ?? #"{"success":true,"status":"restarted"}"#
                await MainActor.run {
                    self.deliverModelOperationResult(jsonString: json, callback: callback)
                    self.sendScannedModels()
                }
                return
            }
            _ = self.configStore.save(previousConfig)
            await MainActor.run {
                self.backend.refreshConfirmedSnapshot()
            }
            _ = await self.backend.restart(intent: .plannedRestart)
            await MainActor.run {
                self.deliverModelOperationResult(
                    error: result.error ?? "DFlash2 backend restart failed.",
                    code: result.errorCode ?? "operation_failed",
                    callback: callback
                )
                self.sendScannedModels()
            }
        }
    }

    private func setBackendPinnedModel(payload: APIPostPayload, pinned: Bool) {
        guard let model = payload.body["model"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines),
              !model.isEmpty
        else {
            sendFetchResult(
                path: payload.path,
                jsonString: "{\"success\":false,\"status\":\"error\",\"error\":\"missing model\"}"
            )
            return
        }
        let config = configStore.load()
        if let target = configuredDFlash2Target(in: config),
           AppConfig.normalizedModelReference(model) == target {
            setDFlash2PinnedModel(target, pinned: pinned, path: payload.path)
            return
        }
        Task {
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                try await client.waitUntilReady()
                let response = pinned
                    ? try await client.pinModel(model: model)
                    : try await client.unpinModel(model: model)
                let modelID = Self.loadedModelID(matching: model, in: response.loadedModels) ?? model
                let json = try Self.jsonString(
                    PinModelBridgeResponse(
                        success: response.success,
                        status: response.success ? "ok" : response.status,
                        model: modelID,
                        pinned: pinned,
                        loadedModels: response.loadedModels,
                        error: response.error
                    )
                )
                await MainActor.run {
                    if response.success {
                        self.persistBackendLoadedModels(response.loadedModels)
                        self.updateConfig { $0.recordPinnedModel(modelID, pinned: pinned) }
                    }
                    self.sendFetchResult(path: payload.path, jsonString: json)
                    self.sendScannedModels()
                }
            } catch {
                let errorJSON = self.backendErrorJSON(error)
                await MainActor.run {
                    self.sendFetchResult(path: payload.path, jsonString: errorJSON)
                }
            }
        }
    }

    /// The DFlash2 server never unloads its target on its own and accepts no
    /// pin for it, so that pin is App state only: it is persisted with the loaded
    /// target, carried by the recovery snapshot, and passed to the engine pool
    /// when DFlash2 is turned off and the target reloads normally.
    private func setDFlash2PinnedModel(_ target: String, pinned: Bool, path: String) {
        updateConfig { $0.recordPinnedModel(target, pinned: pinned) }
        backend.refreshConfirmedSnapshot()
        let recorded = configStore.load().pinnedModelReferences.contains(target)
        let response = PinModelBridgeResponse(
            success: recorded == pinned,
            status: recorded == pinned ? "ok" : "error",
            model: target,
            pinned: recorded,
            loadedModels: [],
            error: recorded == pinned ? nil : "pin state was not recorded"
        )
        let json = (try? Self.jsonString(response))
            ?? #"{"success":false,"status":"error","error":"pin response encoding failed"}"#
        sendFetchResult(path: path, jsonString: json)
        sendScannedModels()
    }

    private static func loadedModelID(matching model: String, in loadedModels: [BackendLoadedModelInfo]) -> String? {
        loadedModels.first { candidate in
            candidate.id == model || candidate.model == model || candidate.path == model
        }?.id
    }

    nonisolated static func shouldSetDefaultWhenLoadingModel(
        _ model: String,
        config: AppConfig,
        currentLoadedModelCount: Int
    ) -> Bool {
        guard let model = AppConfig.normalizedModelReference(model) else {
            return false
        }
        if config.defaultModelReference == model {
            return true
        }
        return currentLoadedModelCount == 0
    }

    private func persistMtpLoadPreferenceIfRequested(
        model: String,
        instruction: ModelLoadInstruction,
        mtpRuntime: ModelMtpRuntime?
    ) {
        guard let useMtp = instruction.useMtp else {
            return
        }
        do {
            try parameterStore.recordMtpLoadPreference(
                modelID: model,
                enabled: useMtp,
                mtpModelID: mtpRuntime?.modelID ?? instruction.mtpModelID
            )
        } catch {
            IronMLXAppLogger.error("Failed to persist MTP load preference for \(model): \(error)")
        }
    }

    private func persistDFlash2LoadPreferenceIfRequested(
        model: String,
        instruction: ModelLoadInstruction
    ) {
        guard instruction.useDFlash2 == false else {
            return
        }
        do {
            try parameterStore.recordDFlash2LoadPreference(
                modelID: model,
                enabled: false,
                dflash2ModelID: nil
            )
        } catch {
            IronMLXAppLogger.error(
                "Failed to persist DFlash2 load preference for \(model): \(error)"
            )
        }
    }

    private func promptLookupConfig(
        for model: String,
        instruction: ModelLoadInstruction
    ) -> BackendPromptLookupConfig? {
        ModelLoadParameters.promptLookupConfig(
            saved: parameterStore.parameters(for: model),
            usePromptLookup: instruction.usePromptLookup,
            crossRequest: instruction.crossRequestPromptLookup
        )
    }

    private func restartBackend() {
        Task {
            let result = await self.backend.restart(intent: .plannedRestart)
            let json = (try? Self.jsonString(result)) ?? "{\"success\":false,\"status\":\"restart_failed\"}"
            await MainActor.run {
                if result.success {
                    self.updateConfig {
                        $0.replaceLoadedModels(result.loadedModels, defaultModel: result.model)
                    }
                    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: self)
                }
                self.sendJavaScript("onServerRestarted(\(Self.jsStringLiteral(json)))")
                self.sendScannedModels()
            }
        }
    }

    private func setLogLevel(_ value: String) {
        guard !logLevelChangePending, !settingsSaveInProgress else {
            let json = #"{"success":false,"code":"log_level_busy"}"#
            sendJavaScript("onLogLevelChanged(\(Self.jsStringLiteral(json)))")
            return
        }
        guard let level = AppLogLevel(setting: value) else { return }
        logLevelChangePending = true
        Task {
            var code: String?
            do {
                try await logLevelController.apply(level)
            } catch RuntimeLogLevelError.rollbackFailed {
                code = "log_level_rollback_failed"
            } catch RuntimeLogLevelError.busy {
                code = "log_level_busy"
            } catch RuntimeLogLevelError.persistenceFailed {
                code = "log_level_persist_failed"
            } catch RuntimeLogLevelError.backendChanged {
                code = "log_level_backend_changed"
            } catch {
                code = "log_level_backend_unavailable"
            }
            logLevelChangePending = false
            var result: [String: Any] = [
                "success": code == nil,
                "level": AppLogLevel.saved(configStore.load().logLevel).rawValue
            ]
            if let code { result["code"] = code }
            if let data = try? JSONSerialization.data(withJSONObject: result),
               let json = String(data: data, encoding: .utf8) {
                sendJavaScript("onLogLevelChanged(\(Self.jsStringLiteral(json)))")
            }
        }
    }

    private func saveSettings(json: String) {
        guard !logLevelChangePending, !settingsSaveInProgress else {
            sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(Self.settingsErrorJSON(message: "Wait for the log level change to finish.", code: "log_level_busy"))))")
            return
        }
        settingsSaveInProgress = true
        var awaitingRestart = false
        defer { if !awaitingRestart { settingsSaveInProgress = false } }
        let existing = configStore.load()
        if let issue = configStore.recoveryIssue {
            let response = Self.settingsErrorJSON(
                message: issue.errorDescription,
                code: issue.dashboardErrorCode
            )
            sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
            return
        }
        var config: AppConfig
        do {
            config = try Self.config(applyingSettingsJSON: json, to: existing)
            if config.isLANMode {
                guard let lanHost = config.lanHost else {
                    throw LANSecurityMaterialError.invalidLANAddress
                }
                let metadata = try securityStore.ensureMaterial(
                    lanHost: lanHost,
                    credentialID: config.lanCredentialID
                )
                config.lanCredentialID = metadata.credentialID
                config.lanCertificateFingerprint = metadata.certificateFingerprint
            } else {
                config.host = "127.0.0.1"
            }
        } catch {
            sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(Self.settingsErrorJSON(error))))")
            return
        }
        let needsRestart = Self.backendRestartRequired(from: existing, to: config)
        guard needsRestart, backend.isRunning else {
            guard configStore.recoveryIssue == nil else {
                let issue = configStore.recoveryIssue
                let response = Self.settingsErrorJSON(
                    message: issue?.errorDescription
                        ?? "Configuration recovery is required before settings can be saved.",
                    code: issue?.dashboardErrorCode ?? "configuration_recovery_required"
                )
                sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
                return
            }
            guard configStore.save(config) else {
                let response = Self.settingsErrorJSON(
                    message: "IronMLX could not persist the application settings.",
                    code: "settings_persist_failed"
                )
                sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
                return
            }
            applyTheme(config.theme)
            retireSupersededSecurityMaterial(from: existing, to: config)
            notifyMenuLanguageDidChange()
            let response = #"{"status":"ok","needs_restart":false}"#
            sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
            return
        }

        guard configStore.recoveryIssue == nil else {
            let issue = configStore.recoveryIssue
            let response = Self.settingsErrorJSON(
                message: issue?.errorDescription
                    ?? "Configuration recovery is required before settings can be saved.",
                code: issue?.dashboardErrorCode ?? "configuration_recovery_required"
            )
            sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
            return
        }
        guard configStore.save(config) else {
            let response = Self.settingsErrorJSON(
                message: "IronMLX could not persist the application settings.",
                code: "settings_persist_failed"
            )
            sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
            return
        }
        applyTheme(config.theme)
        awaitingRestart = true
        Task {
            defer { settingsSaveInProgress = false }
            let result = await backend.restart(intent: .plannedRestart)
            guard result.success else {
                configStore.save(existing)
                _ = await backend.restart(intent: .plannedRestart)
                await MainActor.run {
                    self.retireSupersededSecurityMaterial(from: config, to: existing)
                    self.applyTheme(existing.theme)
                }
                let error = result.error ?? "The candidate network configuration failed to start; the previous configuration was restored."
                let response = Self.settingsErrorJSON(message: error, code: "network_restart_rolled_back")
                await MainActor.run {
                    self.sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
                }
                return
            }
            await MainActor.run {
                self.retireSupersededSecurityMaterial(from: existing, to: config)
                self.notifyMenuLanguageDidChange()
                let response = #"{"status":"ok","needs_restart":false,"restarted":true}"#
                self.sendJavaScript("onSettingsSaved(\(Self.jsStringLiteral(response)))")
            }
        }
    }

    private func copyLanAPIKey() {
        let config = configStore.load()
        guard config.isLANMode, let credentialID = config.lanCredentialID else {
            sendLanSecretAction(success: false, code: "lan_security_material_missing")
            return
        }
        do {
            let apiKey = try securityStore.apiKey(credentialID: credentialID)
            copyAPIKeyToPasteboard(apiKey)
            sendLanSecretAction(success: true, code: "lan_api_key_copied")
        } catch {
            sendLanSecretAction(error: error, fallbackCode: "lan_security_material_missing")
        }
    }

    private func copyLanCACertificate() {
        let config = configStore.load()
        guard config.isLANMode, let credentialID = config.lanCredentialID else {
            sendLanSecretAction(success: false, code: "lan_security_material_missing")
            return
        }
        do {
            let certificate = try securityStore.caCertificate(credentialID: credentialID)
            guard let value = String(data: certificate, encoding: .utf8) else {
                throw LANSecurityMaterialError.materialMissing
            }
            let pasteboard = NSPasteboard.general
            pasteboard.clearContents()
            pasteboard.setString(value, forType: .string)
            sendLanSecretAction(success: true, code: "lan_ca_certificate_copied")
        } catch {
            sendLanSecretAction(error: error, fallbackCode: "lan_security_material_missing")
        }
    }

    private func rotateLanSecurity() {
        let existing = configStore.load()
        guard existing.isLANMode, let lanHost = existing.lanHost else {
            sendLanSecretAction(success: false, code: "lan_mode_required")
            return
        }
        do {
            let metadata = try securityStore.rotate(lanHost: lanHost)
            let apiKey = try securityStore.apiKey(credentialID: metadata.credentialID)
            copyAPIKeyToPasteboard(apiKey)
            var candidate = existing
            candidate.lanCredentialID = metadata.credentialID
            candidate.lanCertificateFingerprint = metadata.certificateFingerprint
            configStore.save(candidate)
            guard backend.isRunning else {
                retireSupersededSecurityMaterial(from: existing, to: candidate)
                sendLanSecretAction(success: true, code: "lan_security_rotated_and_copied")
                return
            }
            Task {
                let result = await backend.restart(intent: .plannedRestart)
                if result.success {
                    await MainActor.run {
                        self.retireSupersededSecurityMaterial(from: existing, to: candidate)
                        self.sendLanSecretAction(success: true, code: "lan_security_rotated_and_copied")
                    }
                } else {
                    configStore.save(existing)
                    _ = await backend.restart(intent: .plannedRestart)
                    await MainActor.run {
                        self.clearPasteboardIfUnchanged(apiKey)
                        self.retireSupersededSecurityMaterial(from: candidate, to: existing)
                        self.sendLanSecretAction(success: false, code: "lan_security_rotation_rolled_back")
                    }
                }
            }
        } catch {
            sendLanSecretAction(error: error, fallbackCode: "lan_security_rotation_failed")
        }
    }

    private func copyAPIKeyToPasteboard(_ apiKey: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(apiKey, forType: .string)
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(60))
            self.clearPasteboardIfUnchanged(apiKey)
        }
    }

    private func clearPasteboardIfUnchanged(_ apiKey: String) {
        let pasteboard = NSPasteboard.general
        guard pasteboard.string(forType: .string) == apiKey else {
            return
        }
        pasteboard.clearContents()
    }

    private func retireSupersededSecurityMaterial(from old: AppConfig, to new: AppConfig) {
        guard let oldCredentialID = old.lanCredentialID,
              oldCredentialID != new.lanCredentialID
        else {
            return
        }
        do {
            try securityStore.deleteMaterial(credentialID: oldCredentialID)
        } catch {
            IronMLXAppLogger.error("Failed to retire superseded LAN credential: \(error)")
        }
    }

    private func sendLanSecretAction(
        success: Bool,
        code: String,
        fields: [String: Any] = [:]
    ) {
        var payload = ["success": success, "code": code] as [String: Any]
        fields.forEach { payload[$0.key] = $0.value }
        let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        let json = data.flatMap { String(data: $0, encoding: .utf8) } ?? "{\"success\":false}"
        sendJavaScript("onLanSecretAction(\(Self.jsStringLiteral(json)))")
    }

    private func sendLanSecretAction(error: Error, fallbackCode: String) {
        if let securityError = error as? LANSecurityMaterialError,
           case .keychain(let status) = securityError {
            sendLanSecretAction(
                success: false,
                code: "lan_keychain_unavailable",
                fields: ["os_status": Int(status)]
            )
            return
        }
        sendLanSecretAction(success: false, code: fallbackCode)
    }

    static func settingsErrorJSON(_ error: Error) -> String {
        if let securityError = error as? LANSecurityMaterialError {
            switch securityError {
            case .invalidLANAddress:
                return settingsErrorJSON(
                    message: securityError.localizedDescription,
                    code: "lan_address_invalid"
                )
            case .keychain(let status):
                return settingsErrorJSON(
                    message: securityError.localizedDescription,
                    code: "lan_keychain_unavailable",
                    fields: ["os_status": Int(status)]
                )
            case .materialMissing:
                return settingsErrorJSON(
                    message: securityError.localizedDescription,
                    code: "lan_security_material_missing"
                )
            case .certificateGenerationFailed:
                return settingsErrorJSON(
                    message: securityError.localizedDescription,
                    code: "lan_certificate_generation_failed"
                )
            }
        }
        return settingsErrorJSON(message: error.localizedDescription, code: "settings_invalid")
    }

    private static func settingsErrorJSON(
        message: String,
        code: String,
        fields: [String: Any] = [:]
    ) -> String {
        var payload: [String: Any] = ["status": "error", "code": code, "error": message]
        fields.forEach { payload[$0.key] = $0.value }
        let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        return data.flatMap { String(data: $0, encoding: .utf8) }
            ?? "{\"status\":\"error\",\"code\":\"settings_invalid\"}"
    }

    static func backendRestartRequired(from existing: AppConfig, to updated: AppConfig) -> Bool {
        existing.host != updated.host
            || existing.port != updated.port
            || existing.networkMode != updated.networkMode
            || existing.lanHost != updated.lanHost
            || existing.lanCredentialID != updated.lanCredentialID
            || existing.memLimitTotal != updated.memLimitTotal
            || existing.memLimitModel != updated.memLimitModel
            || existing.memTotalAuto != updated.memTotalAuto
            || existing.memTotal != updated.memTotal
            || existing.memModelAuto != updated.memModelAuto
            || existing.memModel != updated.memModel
            || existing.hotCache != updated.hotCache
            || existing.coldCache != updated.coldCache
            || existing.cacheEnable != updated.cacheEnable
            || existing.cacheDir != updated.cacheDir
            || existing.kvQuant != updated.kvQuant
            || existing.activeKvOffload != updated.activeKvOffload
            || existing.m5Dflash2Profile != updated.m5Dflash2Profile
            || existing.ane != updated.ane
            || existing.maxSequences != updated.maxSequences
            || existing.maxModels != updated.maxModels
            || existing.modelTtlMinutes != updated.modelTtlMinutes
            || existing.distributedBackend != updated.distributedBackend
            || existing.parallelMode != updated.parallelMode
            || existing.prefillChunkSize != updated.prefillChunkSize
            || existing.admissionDeadlineMs != updated.admissionDeadlineMs
            || existing.admissionQueueMax != updated.admissionQueueMax
            || existing.maxCacheCap != updated.maxCacheCap
            || existing.decodeCadenceMidChunkCap != updated.decodeCadenceMidChunkCap
            || existing.schedulerProfile != updated.schedulerProfile
            || existing.schedulerAutotuneReport != updated.schedulerAutotuneReport
    }

    static func config(applyingSettingsJSON json: String, to existing: AppConfig) throws -> AppConfig {
        guard let data = json.data(using: .utf8),
              let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return existing
        }

        var config = existing
        if let networkMode = stringValue(object, "network_mode") {
            config.networkMode = networkMode == "lan" ? "lan" : "local"
        }
        if let lanHost = stringValue(object, "lan_host") {
            let trimmed = lanHost.trimmingCharacters(in: .whitespacesAndNewlines)
            config.lanHost = trimmed.isEmpty ? nil : trimmed
        }
        config.host = "127.0.0.1"
        if let port = object["port"] as? UInt16 {
            config.port = port
        } else if let port = intValue(object, "port"), (1...65535).contains(port) {
            config.port = UInt16(port)
        } else if let port = object["port"] as? String, let parsed = UInt16(port) {
            config.port = parsed
        }
        if let language = object["language"] as? String, !language.isEmpty {
            config.language = language
        }
        if let theme = object["theme"] as? String {
            config.theme = DashboardThemeAppearance.normalizedPreference(theme)
        }
        config.memLimitTotal = intValue(object, "mem_limit_total") ?? config.memLimitTotal
        config.memLimitModel = intValue(object, "mem_limit_model") ?? config.memLimitModel
        config.memTotalAuto = boolValue(object, "mem_total_auto") ?? config.memTotalAuto
        config.memTotal = intValue(object, "mem_total") ?? config.memTotal
        config.memModelAuto = boolValue(object, "mem_model_auto") ?? config.memModelAuto
        config.memModel = intValue(object, "mem_model") ?? config.memModel
        config.hotCache = intValue(object, "hot_cache") ?? config.hotCache
        config.prefixSaveMode = stringValue(object, "prefix_save_mode") ?? config.prefixSaveMode
        if boolValue(object, "cold_cache_auto") == true {
            config.coldCache = nil
        } else {
            config.coldCache = intValue(object, "cold_cache") ?? config.coldCache
        }
        config.cacheEnable = boolValue(object, "cache_enable") ?? config.cacheEnable
        config.cacheDir = stringValue(object, "cache_dir") ?? config.cacheDir
        config.kvQuant = stringValue(object, "kv_quant") ?? config.kvQuant
        config.activeKvOffload = boolValue(object, "active_kv_offload") ?? config.activeKvOffload
        config.m5Dflash2Profile = boolValue(object, "m5_dflash2_profile") ?? config.m5Dflash2Profile
        config.ane = boolValue(object, "ane") ?? config.ane
        config.maxSequences = intValue(object, "max_sequences") ?? config.maxSequences
        config.bMax = nil
        config.maxModels = intValue(object, "max_models") ?? config.maxModels
        config.modelTtlMinutes = intValue(object, "model_ttl_minutes") ?? config.modelTtlMinutes
        config.verifyModelOnLoad = boolValue(object, "verify_model_on_load") ?? config.verifyModelOnLoad
        config.distributedBackend = stringValue(object, "distributed_backend") ?? config.distributedBackend
        config.parallelMode = stringValue(object, "parallel_mode") ?? config.parallelMode
        config.prefillChunkSize = intValue(object, "prefill_chunk_size") ?? config.prefillChunkSize
        config.admissionDeadlineMs = intValue(object, "admission_deadline_ms") ?? config.admissionDeadlineMs
        config.admissionQueueMax = intValue(object, "admission_queue_max") ?? config.admissionQueueMax
        config.maxCacheCap = intValue(object, "max_cache_cap") ?? config.maxCacheCap
        config.decodeCadenceMidChunkCap = intValue(object, "decode_cadence_mid_chunk_cap") ?? config.decodeCadenceMidChunkCap
        if let schedulerProfile = stringValue(object, "scheduler_profile") {
            let trimmed = schedulerProfile.trimmingCharacters(in: .whitespacesAndNewlines)
            config.schedulerProfile = trimmed.isEmpty ? nil : trimmed
        }
        config.schedulerAutotuneReport = boolValue(object, "scheduler_autotune_report") ?? config.schedulerAutotuneReport
        return config
    }

    private static func intValue(_ object: [String: Any], _ key: String) -> Int? {
        guard let value = object[key], CFGetTypeID(value as CFTypeRef) != CFBooleanGetTypeID() else {
            return nil
        }
        if let int = value as? Int {
            return int
        }
        if let double = value as? Double {
            return Int(double)
        }
        if let string = value as? String {
            return Int(string.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return nil
    }

    private static func boolValue(_ object: [String: Any], _ key: String) -> Bool? {
        guard let value = object[key] else {
            return nil
        }
        if let bool = value as? Bool {
            return bool
        }
        if let int = value as? Int {
            return int != 0
        }
        if let string = value as? String {
            switch string.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "true", "1", "yes":
                return true
            case "false", "0", "no":
                return false
            default:
                return nil
            }
        }
        return nil
    }

    private static func stringValue(_ object: [String: Any], _ key: String) -> String? {
        guard let value = object[key] else {
            return nil
        }
        if let string = value as? String {
            return string
        }
        if let int = value as? Int {
            return String(int)
        }
        if let double = value as? Double {
            return String(double)
        }
        if let bool = value as? Bool {
            return bool ? "true" : "false"
        }
        return nil
    }

    private func setDefaultModel(_ modelReference: String) {
        let model = modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        // The DFlash2 target stays the default while it runs.
        if let target = configuredDFlash2Target(in: configStore.load()) {
            if target != model {
                sendJavaScript("onDefaultModelRejected(\(Self.jsStringLiteral(target)))")
            }
            return
        }
        updateConfig { $0.defaultModel = model }
        setBackendDefaultModelIfLoaded(model)
    }

    private func setBackendDefaultModelIfLoaded(_ modelReference: String) {
        let model = modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty, backend.isRunning else {
            return
        }
        let config = configStore.load()
        Task {
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                let response: BackendModelAdminResponse
                if let resolvedModel = try? self.scanner.verifiedModelPath(for: model) {
                    let mtpRuntime = try? ModelMtpRuntimeResolver.runtime(
                        for: model,
                        useMtp: nil,
                        scanner: self.scanner,
                        parameterStore: self.parameterStore
                    )
                    response = try await client.registerModel(
                        model: model,
                        modelDir: resolvedModel,
                        setDefault: true,
                        maxCacheCap: ModelLoadParameters.maxCacheCap(
                            for: model,
                            scanner: self.scanner,
                            parameterStore: self.parameterStore,
                            activeKvOffloadEnabled: config.activeKvOffload == true
                        ),
                        maxSequences: self.parameterStore.parameters(for: model)?.maxSequencesValue,
                        pinned: config.pinnedModelReferences.contains(model),
                        mtpModelDir: mtpRuntime?.modelDir,
                        mtpDraftTokens: mtpRuntime?.draftTokens,
                        promptLookup: self.parameterStore.parameters(for: model)?.promptLookupConfig,
                        ngramTable: self.parameterStore.parameters(for: model)?.ngramTableValue,
                        kvPrecision: self.parameterStore.parameters(for: model)?.kvPrecisionValue,
                        samplingDefaults: (self.parameterStore.parameters(for: model)?.samplingDefaults ?? .empty).filtered(for: self.scanner.model(for: model)?.capabilities),
                        audio: try self.scanner.audioResources(
                            for: model,
                            execution: self.parameterStore.parameters(for: model)?.audioExecution
                        ),
                        decision: self.parameterStore.parameters(for: model)?.decision
                    )
                    // Sent outside the registration record (pinned from the config).
                    self.registrationLedger.forget(model: model)
                } else {
                    response = try await client.setDefaultModel(model)
                }
                await MainActor.run {
                    self.persistBackendLoadedModels(response.loadedModels, preferredDefaultModel: model)
                }
            } catch {
                IronMLXAppLogger.error("Failed to set backend default model: \(error)")
            }
        }
    }

    private func saveModelParams(json: String) {
        guard let data = json.data(using: .utf8),
              let parameters = try? JSONDecoder().decode(ModelParameters.self, from: data) else {
            IronMLXAppLogger.error("event=model_parameters_save_failed code=settings_invalid reason=decode_failed")
            let response = Self.settingsErrorJSON(
                message: "Invalid model parameters.",
                code: "settings_invalid"
            )
            sendJavaScript("onModelParamsSaved(\(Self.jsStringLiteral(response)))")
            return
        }
        let previousParameters = parameterStore.parameters(for: parameters.modelID)
        do {
            try parameterStore.save(parameters)
            IronMLXAppLogger.info(
                "event=model_parameters_saved model=\(parameters.modelID)"
            )
            sendModelParameters()
            sendJavaScript("onModelParamsSaved(\(Self.jsStringLiteral(#"{"status":"ok"}"#)))")
            if applyDFlash2ParameterChangeIfNeeded(
                parameters,
                previousParameters: previousParameters
            ) {
                return
            }
            scheduleModelParameterReloadIfNeeded(parameters)
        } catch {
            let issue = parameterStore.recoveryIssue
            let response = Self.modelParameterSaveErrorJSON(error, issue: issue)
            sendJavaScript("onModelParamsSaved(\(Self.jsStringLiteral(response)))")
        }
    }

    static func modelParameterSaveErrorJSON(
        _ error: Error,
        issue: ConfigurationRecoveryIssue? = nil
    ) -> String {
        if issue == nil,
           case let ConfigurationPersistenceError.invalidValue(field) = error {
            IronMLXAppLogger.error("event=model_parameters_save_failed code=model_parameters_invalid field=\(field)")
            return settingsErrorJSON(
                message: error.localizedDescription,
                code: "model_parameters_invalid",
                fields: ["field": field]
            )
        }
        let code = issue?.dashboardErrorCode ?? "settings_persist_failed"
        let underlying = error as NSError
        IronMLXAppLogger.error(
            "event=model_parameters_save_failed code=\(code) error_domain=\(underlying.domain) error_code=\(underlying.code)"
        )
        return settingsErrorJSON(
            message: issue?.errorDescription ?? error.localizedDescription,
            code: code
        )
    }

    private func applyDFlash2ParameterChangeIfNeeded(
        _ parameters: ModelParameters,
        previousParameters: ModelParameters?
    ) -> Bool {
        let changed = parameters.dflash2Enabled != previousParameters?.dflash2Enabled
            || parameters.dflash2ModelID != previousParameters?.dflash2ModelID
            || parameters.dflash2DraftBitsValue != previousParameters?.dflash2DraftBitsValue
            || parameters.dflash2TensorBatchMaxWidthValue
                != previousParameters?.dflash2TensorBatchMaxWidthValue
            // A DFlash2 launch takes these as options, so they need a restart.
            || (parameters.dflash2Enabled == true
                && (parameters.maxCacheCap != previousParameters?.maxCacheCap
                    || parameters.ngramTableValue != previousParameters?.ngramTableValue
                    || parameters.kvPrecisionValue != previousParameters?.kvPrecisionValue
                    || parameters.samplingDefaults
                        != (previousParameters?.samplingDefaults ?? .empty)))
        guard changed else {
            return false
        }
        let model = parameters.modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        let config = configStore.load()
        guard config.restoredModelReferences.contains(model) else {
            sendScannedModels()
            return true
        }
        if parameters.dflash2Enabled == true {
            loadBackendModelWithDFlash2(
                instruction: ModelLoadInstruction(
                    modelReference: model,
                    useMtp: false,
                    mtpModelID: nil,
                    useDFlash2: true,
                    dflash2ModelID: parameters.dflash2ModelID
                ),
                callback: .modelLoaded(model: model),
                rollbackConfig: config,
                rollbackParameters: previousParameters
            )
            return true
        }
        // Restart only when this edit turned off the running target.
        let previousTarget = config.configuredDFlash2Target { reference in
            reference == model
                ? previousParameters?.dflash2Enabled == true
                : parameterStore.parameters(for: reference)?.dflash2Enabled == true
        }
        guard previousTarget == model else {
            sendScannedModels()
            // No DFlash2 launch is running, so the draft fields do not matter
            // to the loaded model, but the other edits must still reach it, as
            // must those of a model that runs beside the DFlash2 target.
            return previousTarget != nil && scanner.model(for: model)?.capabilities?.runsBesideDFlash2 != true
        }
        backend.refreshConfirmedSnapshot()
        Task {
            let result = await self.backend.restart(intent: .plannedRestart)
            if result.success {
                let json = (try? Self.jsonString(result))
                    ?? #"{"success":true,"status":"models_loaded"}"#
                await MainActor.run {
                    self.sendJavaScript("onModelParamsReloaded(\(Self.jsStringLiteral(json)))")
                    self.sendScannedModels()
                }
                return
            }
            try? self.parameterStore.replaceParameters(for: model, with: previousParameters)
            await MainActor.run {
                self.backend.refreshConfirmedSnapshot()
            }
            _ = await self.backend.restart(intent: .plannedRestart)
            let errorResponse = BackendModelAdminResponse(
                success: false,
                status: "error",
                code: result.errorCode,
                model: model,
                loadedModels: [],
                warningCode: nil,
                warning: nil,
                error: result.error ?? "DFlash2 backend restart failed."
            )
            let json = (try? Self.jsonString(errorResponse))
                ?? #"{"success":false,"status":"error"}"#
            await MainActor.run {
                self.sendModelParameters()
                self.sendJavaScript("onModelParamsReloaded(\(Self.jsStringLiteral(json)))")
                self.sendScannedModels()
            }
        }
        return true
    }

    private func scheduleModelParameterReloadIfNeeded(_ parameters: ModelParameters) {
        let model = parameters.modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty, backend.isRunning else {
            return
        }
        let config = configStore.load()
        Task {
            do {
                let client = BackendAPIClient(host: config.host, port: config.port)
                if scanner.model(for: model)?.capabilities?.runtimeKind == "asr" {
                    try await client.updateASRSettings(model: model, settings: parameters.asr ?? .qwen3Defaults)
                    self.registrationLedger.forget(model: model)
                    await MainActor.run {
                        self.sendJavaScript("onModelParamsReloaded(\(Self.jsStringLiteral(#"{"success":true,"status":"settings_updated"}"#)))")
                    }
                    return
                }
                let loadedModels = try await client.fetchLoadedModels()
                if scanner.model(for: model)?.capabilities?.runtimeKind == "decision",
                   !loadedModels.contains(where: { $0.id == model || $0.model == model || $0.path == model }) {
                    let path = try await scanner.verifiedModelPathAsync(
                        for: model, fullChecksum: config.verifyModelOnLoad == true
                    )
                    _ = try await client.registerModel(
                        model: model, modelDir: path,
                        setDefault: config.defaultModelReference == model,
                        samplingDefaults: .empty,
                        decision: parameters.decision
                    )
                    self.registrationLedger.forget(model: model)
                    return
                }
                guard let loaded = loadedModels.first(where: { candidate in
                    candidate.id == model || candidate.model == model || candidate.path == model
                }) else {
                    return
                }
                let scanner = scanner
                let parameterStore = parameterStore
                let loadActivity = loadActivity
                var response = try await loadActivity.track(
                    model: model,
                    variant: loaded.mtpModelDir == nil ? .plain : .mtp,
                    origin: .dashboard,
                    kind: .reload
                ) { ticket in
                    loadActivity.enterAppStage(ticket, .verifyingFiles)
                    let resolvedModel = try await scanner.verifiedModelPathAsync(
                        for: model,
                        fullChecksum: config.verifyModelOnLoad == true
                    )
                    let mtpRuntime = try await ModelMtpRuntimeResolver.runtimeAsync(
                        for: model,
                        useMtp: nil,
                        scanner: scanner,
                        parameterStore: parameterStore,
                        fullChecksum: config.verifyModelOnLoad == true
                    )
                    let request = BackendLoadModelRequest(
                        model: model,
                        modelDir: resolvedModel,
                        setDefault: loaded.isDefault,
                        maxCacheCap: parameters.maxCacheCap,
                        maxSequences: parameters.maxSequencesValue,
                        pinned: loaded.pinned,
                        mtpModelDir: mtpRuntime?.modelDir,
                        mtpDraftTokens: mtpRuntime?.draftTokens,
                        promptLookup: parameters.promptLookupConfig,
                        ngramTable: parameters.ngramTableValue,
                        kvPrecision: parameters.kvPrecisionValue,
                        reloadWhenIdle: true,
                        samplingDefaults: parameters.samplingDefaults.filtered(for: scanner.model(for: model)?.capabilities),
                        audio: try scanner.audioResources(
                            for: model,
                            execution: parameters.audioExecution
                        ),
                        decision: parameterStore.parameters(for: model)?.decision
                    )
                    return try await loadActivity.loadThroughBackend(ticket, request: request)
                }
                if response.status == "reloaded", loaded.architecture == "qwen4_moe",
                   let previous = loaded.paging,
                   let current = response.loadedModels.first(where: { $0.id == loaded.id })?.paging {
                    if previous.instanceId == current.instanceId {
                        response.status = "sampling_updated"
                    } else if previous.mode == "full", current.mode == "ssd",
                              response.warningCode != "mtp_disabled_for_memory" {
                        response.warningCode = "qwen4_experts_paged"
                        response.warning = "Qwen4 experts now use SSD. The M5 path is inactive."
                    }
                }
                let json = try Self.jsonString(response)
                await MainActor.run {
                    self.persistBackendLoadedModels(
                        response.loadedModels,
                        parameterConfirmedModelIDs: [model]
                    )
                    self.sendJavaScript("onModelParamsReloaded(\(Self.jsStringLiteral(json)))")
                    self.sendScannedModels()
                }
            } catch {
                let response = BackendModelAdminResponse(
                    success: false,
                    status: "error",
                    code: (error as? ModelLoadCancelledError)?.code
                        ?? (error as? ModelLoadFailedError)?.code,
                    model: nil,
                    loadedModels: [],
                    warningCode: nil,
                    warning: nil,
                    error: error.localizedDescription
                )
                let json = (try? Self.jsonString(response)) ?? "{\"success\":false,\"status\":\"error\"}"
                await MainActor.run {
                    self.sendJavaScript("onModelParamsReloaded(\(Self.jsStringLiteral(json)))")
                }
            }
        }
    }

    private func syncLoadedModels() {
        sendModelLoads()
        Task {
            let loaded = await self.loadedModelReferences()
            let json = (try? Self.jsonString(Array(loaded).sorted())) ?? "[]"
            await MainActor.run {
                self.sendJavaScript("onLoadedModelsSynced(\(Self.jsStringLiteral(json)))")
            }
        }
    }

    private func loadedModelReferences() async -> Set<String> {
        await loadedModelState().references
    }

    private func backendLoadedModels() async -> [BackendLoadedModelInfo] {
        guard backend.isRunning else {
            return []
        }
        let config = configStore.load()
        do {
            return try await BackendAPIClient(host: config.host, port: config.port)
                .fetchLoadedModels()
        } catch {
            IronMLXAppLogger.error("Failed to fetch loaded model paths: \(error)")
            return []
        }
    }

    private func requiredBackendLoadedModels() async throws -> [BackendLoadedModelInfo] {
        guard backend.isRunning else {
            return []
        }
        let config = configStore.load()
        return try await BackendAPIClient(host: config.host, port: config.port)
            .fetchLoadedModels()
    }

    private func loadedModel(
        provider: ModelRepositoryProvider,
        repoID: String,
        in models: [BackendLoadedModelInfo]
    ) -> BackendLoadedModelInfo? {
        guard let repository = try? ModelRepositoryLayout.repositoryRoot(
            rootURL: versionService.rootURL,
            provider: provider,
            repoID: repoID
        ) else {
            return nil
        }
        let snapshotsRoot = repository
            .appendingPathComponent("snapshots", isDirectory: true)
            .standardizedFileURL
            .resolvingSymlinksInPath()
            .path + "/"
        return models.first { model in
            let path = URL(fileURLWithPath: model.path)
                .standardizedFileURL
                .resolvingSymlinksInPath()
                .path
            return path.hasPrefix(snapshotsRoot)
        }
    }

    private func loadedModelState() async -> (
        references: Set<String>,
        pinnedModels: Set<String>,
        mtpEnabledModels: Set<String>,
        dflash2EnabledModels: Set<String>
    ) {
        let config = configStore.load()
        var loaded = Set<String>()
        var pinned = Set<String>()
        var mtpEnabled = Set<String>()
        if let target = configuredDFlash2Target(in: config) {
            await syncModelsBesideDFlash2(target: target, config: config)
            let current = configStore.load()
            if let target = configuredDFlash2Target(in: current) {
                return configuredDFlash2State(target: target, config: current)
            }
            return persistedModelState(config: current)
        }
        if canSyncBackendModelState {
            let launchID = backend.currentLaunchID
            let client = modelStatusClientFactory(config.host, config.port)
            // The config does not list the DFlash2 model yet; health names it.
            if backend.launchServesDFlash2 {
                return await recoverDFlash2ModelState(client: client)
                    ?? persistedModelState(config: config)
            }
            do {
                let models = try await client.fetchLoadedModels()
                let currentConfig = configStore.load()
                if let target = configuredDFlash2Target(in: currentConfig) {
                    return configuredDFlash2State(target: target, config: currentConfig)
                }
                guard canSyncBackendModelState,
                      backend.currentLaunchID == launchID,
                      config.hasSameModelIntent(as: currentConfig)
                else {
                    return persistedModelState(config: currentConfig)
                }
                syncPersistedLoadedModelsIfNeeded(models)
                for model in models {
                    loaded.insert(model.id)
                    loaded.insert(model.model)
                    loaded.insert(model.path)
                    if model.pinned {
                        pinned.insert(model.id)
                        pinned.insert(model.model)
                        pinned.insert(model.path)
                    }
                    if model.mtpEnabled {
                        mtpEnabled.insert(model.id)
                    }
                }
                return (loaded, pinned, mtpEnabled, [])
            } catch {
                IronMLXAppLogger.error("Failed to fetch loaded models: \(error)")
                if let recovered = await recoverDFlash2ModelState(client: client) {
                    return recovered
                }
            }
        }
        return persistedModelState(config: config)
    }

    // A healthy process can still be restoring its models. Its temporary list
    // must not replace the persisted startup intent.
    private var canSyncBackendModelState: Bool {
        backend.isRunning && (backend.state == .running || backend.state == .degraded)
    }

    private func recoverDFlash2ModelState(
        client: any DashboardModelStatusFetching
    ) async -> (
        references: Set<String>,
        pinnedModels: Set<String>,
        mtpEnabledModels: Set<String>,
        dflash2EnabledModels: Set<String>
    )? {
        do {
            let health = try await client.fetchHealthz()
            // The running actor names its target; accept it only while that
            // model's own setting still enables DFlash2.
            guard health.dflash2?.enabled == true,
                  let target = AppConfig.normalizedModelReference(health.model.name),
                  parameterStore.parameters(for: target)?.dflash2Enabled == true
            else {
                return nil
            }
            let currentConfig = configStore.load()
            if !currentConfig.restoredModelReferences.contains(target) {
                guard updateConfig({ $0.recordLoadedModel(target, setDefault: true) }) else {
                    return nil
                }
                backend.refreshConfirmedSnapshot()
            }
            return configuredDFlash2State(target: target, config: configStore.load())
        } catch {
            IronMLXAppLogger.error("Failed to recover DFlash2 model state from health: \(error)")
            return nil
        }
    }

    private func configuredDFlash2State(
        target: String,
        config: AppConfig
    ) -> (
        references: Set<String>,
        pinnedModels: Set<String>,
        mtpEnabledModels: Set<String>,
        dflash2EnabledModels: Set<String>
    ) {
        let loaded = Set([target] + modelsBesideDFlash2(config.restoredModelReferences, target: target))
        return (loaded, loaded.intersection(config.pinnedModelReferences), [], [target])
    }

    /// The entries of `references` the backend loads next to the DFlash2 `target`.
    private func modelsBesideDFlash2(_ references: [String], target: String) -> [String] {
        references.filter {
            $0 != target && scanner.model(for: $0)?.capabilities?.runsBesideDFlash2 == true
        }
    }

    /// Records the models the running DFlash2 server reports next to `target`,
    /// so one it unloaded for being idle no longer shows as loaded.
    private func syncModelsBesideDFlash2(target: String, config: AppConfig) async {
        guard canSyncBackendModelState, backend.launchServesDFlash2 else {
            return
        }
        let launchID = backend.currentLaunchID
        do {
            let models = try await modelStatusClientFactory(config.host, config.port).fetchLoadedModels()
            guard canSyncBackendModelState,
                  backend.currentLaunchID == launchID,
                  config.hasSameModelIntent(as: configStore.load()),
                  models.contains(where: { $0.id == target && $0.dflash2?.enabled == true })
            else {
                return
            }
            syncPersistedLoadedModelsIfNeeded(models)
        } catch {
            IronMLXAppLogger.error("Failed to fetch the models beside DFlash2: \(error)")
        }
    }

    private func persistedModelState(config: AppConfig) -> (
        references: Set<String>,
        pinnedModels: Set<String>,
        mtpEnabledModels: Set<String>,
        dflash2EnabledModels: Set<String>
    ) {
        (
            Set(config.restoredModelReferences),
            Set(config.pinnedModelReferences),
            [],
            []
        )
    }

    private func syncPersistedLoadedModelsIfNeeded(_ models: [BackendLoadedModelInfo]) {
        if parameterStore.clearDFlash2Setting(forOrdinaryModels: models) {
            sendModelParameters()
        }
        let backendLoaded = AppConfig.normalizedModelReferences(models.map(\.id))
        let config = configStore.load()
        let backendPinned = config.pinnedReferences(reportedBy: models)
        let persistedLoaded = AppConfig.normalizedModelReferences(config.loadedModels ?? [])
        let persistedPinned = config.pinnedModelReferences
        let backendDefault = AppConfig.normalizedModelReference(models.first(where: \.isDefault)?.id)
        let defaultChanged = backendDefault != nil && backendDefault != config.defaultModelReference
        guard Set(backendLoaded) != Set(persistedLoaded)
            || Set(backendPinned) != Set(persistedPinned)
            || defaultChanged
        else {
            return
        }
        persistBackendLoadedModels(models)
    }

    private func persistBackendLoadedModels(
        _ models: [BackendLoadedModelInfo],
        preferredDefaultModel: String? = nil,
        parameterConfirmedModelIDs: Set<String> = []
    ) {
        if parameterStore.clearDFlash2Setting(forOrdinaryModels: models) {
            sendModelParameters()
        }
        let loaded = models.map(\.id)
        let backendDefault = models.first(where: \.isDefault)?.id
        let currentConfig = configStore.load()
        let currentDefault = currentConfig.defaultModelReference
        let pinned = currentConfig.pinnedReferences(reportedBy: models)
        let defaultModel = backendDefault ?? preferredDefaultModel ?? currentDefault
        updateConfig {
            $0.replaceLoadedModels(loaded, defaultModel: backendDefault)
            $0.replacePinnedModels(pinned)
            if let defaultModel {
                $0.defaultModel = defaultModel
            }
        }
        notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: self)
        backend.confirmLoadedModels(
            models,
            parameterConfirmedModelIDs: parameterConfirmedModelIDs
        )
        if let defaultModel {
            sendJavaScript("window.__DEFAULT_MODEL__ = \(Self.jsStringLiteral(defaultModel));")
        }
    }

    private func sendScannedModels(afterScanJavaScript: String? = nil) {
        Task {
            let state = await self.loadedModelState()
            let scan = {
                self.scanner.scan(
                    loadedModels: state.references,
                    pinnedModels: state.pinnedModels,
                    mtpEnabledModels: state.mtpEnabledModels,
                    dflash2EnabledModels: state.dflash2EnabledModels
                )
            }
            var models = scan()
            if await DownloadOnlySnapshotPromoter.shared.promote(models, scanner: self.scanner) {
                models = scan()
            }
            let config = self.configStore.load()
            let dashboardModels = self.modelsWithEffectiveMaxTokens(
                models,
                activeKvOffloadEnabled: config.activeKvOffload == true
            )
            let json = (try? Self.jsonString(dashboardModels)) ?? "[]"
            await MainActor.run {
                self.sendModelParameters()
                // The configuration can change without the page: DFlash2 activation
                // moves the default, and its failure path rolls the default back.
                let defaultModel = Self.jsStringLiteral(config.defaultModelReference ?? "")
                let scanJavaScript = "window.__DEFAULT_MODEL__ = \(defaultModel);"
                    + "onLocalModelsScanned(\(Self.jsStringLiteral(json)))"
                self.sendJavaScript(afterScanJavaScript.map { "\(scanJavaScript);\($0)" } ?? scanJavaScript)
            }
            let servesDFlash2 = self.configuredDFlash2Target(in: config) != nil
            // While a switch is pending the old launch still runs.
            if self.canSyncBackendModelState, self.backend.launchServesDFlash2 == servesDFlash2 {
                let client = BackendAPIClient(host: config.host, port: config.port)
                await self.registerChangedLocalModels(
                    servesDFlash2
                        ? models.filter { $0.capabilities?.runsBesideDFlash2 == true }
                        : models,
                    config: config,
                    client: client
                )
            }
        }
    }

    private func chooseModelImport() {
        guard modelImportTask == nil, modelImportInspectionTask == nil, modelImportRecoveryTask == nil else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        let completion: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            guard let self, response == .OK, let source = panel.url else { return }
            self.pendingModelImport = nil
            self.sendJavaScript("onModelImportInspecting()")
            let service = self.importService
            let task = Task.detached(priority: .userInitiated) {
                try await service.inspect(source)
            }
            self.modelImportInspectionTask = task
            Task {
                do {
                    let preview = try await task.value
                    self.modelImportInspectionTask = nil
                    self.pendingModelImport = preview
                    let payload = ModelImportDashboardPreview(
                        name: preview.displayName,
                        source: preview.source.path,
                        destination: preview.destination.path,
                        fileCount: preview.fileCount,
                        totalBytes: preview.totalBytes,
                        availableBytes: preview.availableBytes,
                        modelType: preview.compatibility.modelType,
                        downloadOnly: preview.downloadOnly
                    )
                    let json = try Self.jsonString(payload)
                    self.sendJavaScript("onModelImportPreview(\(Self.jsStringLiteral(json)))")
                } catch {
                    self.modelImportInspectionTask = nil
                    if error is CancellationError {
                        self.sendJavaScript("onModelImportCancelled()")
                    } else {
                        self.sendJavaScript("onModelImportError(\(Self.jsStringLiteral(error.localizedDescription)))")
                    }
                }
            }
        }
        if let window = webView?.window {
            panel.beginSheetModal(for: window, completionHandler: completion)
        } else {
            panel.begin(completionHandler: completion)
        }
    }

    private func confirmModelImport(allowUnsupported: Bool) {
        guard modelImportTask == nil, modelImportRecoveryTask == nil, let preview = pendingModelImport else { return }
        pendingModelImport = nil
        let service = importService
        let task = Task.detached(priority: .userInitiated) {
            try await service.importModel(preview, allowUnsupported: allowUnsupported) { status in
                Task { @MainActor in
                    guard let json = try? Self.jsonString(status) else { return }
                    self.sendJavaScript("onModelImportProgress(\(Self.jsStringLiteral(json)))")
                }
            }
        }
        modelImportTask = task
        Task {
            do {
                let result = try await task.value
                modelImportTask = nil
                sendScannedModels(
                    afterScanJavaScript: "onModelImportComplete(\(Self.jsStringLiteral(result.repoID)))"
                )
            } catch {
                modelImportTask = nil
                if error is CancellationError {
                    sendJavaScript("onModelImportCancelled()")
                } else {
                    sendJavaScript("onModelImportError(\(Self.jsStringLiteral(error.localizedDescription)))")
                }
            }
        }
    }

    private func cancelModelImport() {
        modelImportInspectionTask?.cancel()
        modelImportTask?.cancel()
        modelImportRecoveryTask?.cancel()
        pendingModelImport = nil
    }

    private func recoverModelImports() {
        guard modelImportRecoveryTask == nil, modelImportTask == nil,
              modelImportInspectionTask == nil, pendingModelImport == nil else { return }
        let service = importService
        modelImportRecoveryTask = Task { [weak self] in
            guard let self else { return }
            var completed: [String] = []
            var errors: [String] = []
            do {
                let pending = try await Task.detached { try service.interruptedImports() }.value
                try Task.checkCancellation()
                if !pending.isEmpty { sendJavaScript("onModelImportRecoveryStarted()") }
                for interrupted in pending {
                    try Task.checkCancellation()
                    IronMLXAppLogger.info("Recovering interrupted model import: \(interrupted.staging.path)")
                    let task = Task.detached(priority: .utility) {
                        try await service.recoverImport(interrupted) { status in
                            Task { @MainActor [weak self] in
                                guard let json = try? Self.jsonString(status) else { return }
                                self?.sendJavaScript("onModelImportProgress(\(Self.jsStringLiteral(json)))")
                            }
                        }
                    }
                    modelImportTask = task
                    do {
                        let result = try await task.value
                        modelImportTask = nil
                        completed.append(result.repoID)
                        IronMLXAppLogger.info("Recovered model import: \(result.repoID)")
                    } catch {
                        modelImportTask = nil
                        if error is CancellationError { throw error }
                        errors.append(error.localizedDescription)
                        IronMLXAppLogger.error("Model import recovery failed: \(error.localizedDescription)")
                    }
                }
                try Task.checkCancellation()
            } catch {
                modelImportTask = nil
                if error is CancellationError {
                    modelImportRecoveryTask = nil
                    sendJavaScript("onModelImportCancelled()")
                    return
                }
                errors.append(error.localizedDescription)
                IronMLXAppLogger.error("Model import recovery failed: \(error.localizedDescription)")
            }
            modelImportRecoveryTask = nil
            let payload = ["completed": completed, "errors": errors]
            guard let json = try? Self.jsonString(payload) else { return }
            sendScannedModels(afterScanJavaScript: "onModelImportRecoveryFinished(\(Self.jsStringLiteral(json)))")
        }
    }

    private func modelsWithEffectiveMaxTokens(
        _ models: [LocalModel],
        activeKvOffloadEnabled: Bool
    ) -> [LocalModel] {
        models.map { model in
            var model = model
            model.effectiveMaxTokens = ModelLoadParameters.effectiveMaxCacheCap(
                savedMaxCacheCap: parameterStore.parameters(for: model.id)?.maxCacheCap,
                contextWindow: model.maxPositionEmbeddings,
                activeKvOffloadEnabled: activeKvOffloadEnabled && scanner.supportsActiveKvOffload(for: model.id)
            )
            return model
        }
    }

    /// Registers the scanned models whose registration changed since the
    /// running backend launch last received it. A request made while a rescan
    /// pass runs is folded into one rerun after it.
    private func registerChangedLocalModels(
        _ models: [LocalModel],
        config: AppConfig,
        client: BackendAPIClient
    ) async {
        await LocalModelBackendRegistrar.rescan(
            localModels: models,
            defaultModel: config.defaultModelReference,
            scanner: scanner,
            parameterStore: parameterStore,
            activeKvOffloadEnabled: config.activeKvOffload == true,
            client: client,
            ledger: registrationLedger,
            launchID: backend.currentLaunchID
        )
    }

    private func sendModelParameters() {
        sendJavaScript("onModelParamsLoaded(\(Self.jsStringLiteral(parameterStore.jsonString())))")
    }

    /// The loaded causal model an agent client will be configured for, or nil.
    /// The context the backend serves a registered model with, from
    /// `/v1/models`; `nil` when the backend or the model is not there.
    private func backendContextWindow(of modelID: String, config: AppConfig) async -> Int? {
        let client = BackendAPIClient(host: config.host, port: config.port)
        guard let data = try? await client.fetchData(path: "/v1/models"),
              let response = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let models = response["data"] as? [[String: Any]] else {
            return nil
        }
        return models.first { $0["id"] as? String == modelID }?["context_window"] as? Int
    }

    private func loadedAgentModel(_ modelID: String, client: BackendAPIClient,
                                  config: AppConfig) async throws -> BackendLoadedModelInfo? {
        try await Self.loadedAgentModel(
            modelID, dflash2Target: configuredDFlash2Target(in: config),
            health: { try await client.fetchHealthz() },
            loadedModels: { try await client.fetchLoadedModels() })
    }

    /// The DFlash2 target is confirmed from health, which reports its draft state.
    static func loadedAgentModel(
        _ modelID: String,
        dflash2Target: String?,
        health: () async throws -> HealthzSnapshot,
        loadedModels: () async throws -> [BackendLoadedModelInfo]
    ) async throws -> BackendLoadedModelInfo? {
        let loaded: [BackendLoadedModelInfo]
        if dflash2Target == modelID {
            let snapshot = try await health()
            guard snapshot.status == "healthy", snapshot.dflash2?.enabled == true,
                  AppConfig.normalizedModelReference(snapshot.model.name) == modelID else {
                return nil
            }
            loaded = LegacyHealthAdapter().legacyStatus(from: snapshot).runtimeModels
        } else {
            loaded = try await loadedModels()
        }
        return loaded.first { $0.id == modelID && $0.capabilities.runtimeKind == "causal" }
    }

    private func configuredDFlash2Target(in config: AppConfig) -> String? {
        config.configuredDFlash2Target(parameterStore: parameterStore)
    }

    private func deliverModelOperationResult(jsonString: String, callback: ModelOperationCallback) {
        switch callback {
        case .modelLoaded(let model):
            sendJavaScript(
                "onModelLoaded(\(Self.jsStringLiteral(jsonString)), \(Self.jsStringLiteral(model)))"
            )
        case .modelUnloaded(let model):
            sendJavaScript(
                "onModelUnloaded(\(Self.jsStringLiteral(jsonString)), \(Self.jsStringLiteral(model)))"
            )
        case .fetch(let path):
            sendFetchResult(path: path, jsonString: jsonString)
        case .none:
            break
        }
    }

    private func deliverModelOperationResult(
        error: String,
        code: String? = nil,
        callback: ModelOperationCallback
    ) {
        deliverModelOperationResult(
            jsonString: Self.modelOperationErrorJSON(error: error, code: code),
            callback: callback
        )
    }

    static func modelOperationErrorJSON(error: String, code: String? = nil) -> String {
        let payload = BridgeErrorResponse(success: false, status: "error", error: error, code: code)
        return (try? jsonString(payload)) ?? "{\"success\":false,\"status\":\"error\"}"
    }

    private func deliverBackendError(_ error: Error, callback: ModelOperationCallback) {
        if case BackendAPIError.serverResponse(statusCode: _, body: let body) = error,
           let body,
           !body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            deliverModelOperationResult(jsonString: body, callback: callback)
            return
        }
        deliverModelOperationResult(
            error: error.localizedDescription,
            code: DashboardErrorClassifier.code(for: error),
            callback: callback
        )
    }

    private func backendErrorJSON(_ error: Error) -> String {
        if case BackendAPIError.serverResponse(statusCode: _, body: let body) = error,
           let body,
           !body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return body
        }
        let payload = BridgeErrorResponse(
            success: false,
            status: "error",
            error: error.localizedDescription,
            code: DashboardErrorClassifier.code(for: error)
        )
        return (try? Self.jsonString(payload)) ?? "{\"success\":false,\"status\":\"error\"}"
    }

    private func sendAppLogs() {
        sendJavaScript("receiveAppLogs(\(Self.jsStringLiteral(logText(from: .app))))")
    }

    private func logDashboardMessage(json: String) {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(DashboardLogPayload.self, from: data) else {
            IronMLXAppLogger.warning("Dashboard: \(json)")
            return
        }
        let message = "Dashboard: \(payload.message)"
        switch payload.level.uppercased() {
        case "ERROR":
            IronMLXAppLogger.error(message)
        case "WARN", "WARNING":
            IronMLXAppLogger.warning(message)
        default:
            IronMLXAppLogger.info(message)
        }
    }

    private func generateSchedulerProfile(json: String) {
        let current = profileGenerationService.currentStatus()
        guard current.state != "running", current.state != "cancelling" else {
            sendSchedulerProfileStatus(current)
            return
        }
        Task {
            do {
                let request = try await schedulerProfileGenerationRequest(
                    json: json,
                    purpose: .generation(fullChecksum: configStore.load().verifyModelOnLoad == true)
                )
                let shouldRestartBackend = backend.isRunning
                if shouldRestartBackend {
                    await backend.stop(intent: .schedulerProfileGeneration)
                }
                let started = profileGenerationService.start(request: request) { [weak self] status in
                    Task { @MainActor in
                        guard let self else {
                            return
                        }
                        self.sendSchedulerProfileStatus(status)
                        if shouldRestartBackend {
                            Task {
                                _ = await self.backend.restart(
                                    intent: .schedulerProfileGeneration
                                )
                            }
                        }
                    }
                }
                sendSchedulerProfileStatus(started)
            } catch {
                sendSchedulerProfileStatus(
                    SchedulerProfileGenerationStatus.failed(
                        request: nil,
                        error: error.localizedDescription,
                        code: (error as? SchedulerProfileModelError)?.code
                    )
                )
            }
        }
    }

    private func previewSchedulerProfileGeneration(json: String) {
        let payload = json.data(using: .utf8)
            .flatMap { try? JSONDecoder().decode(SchedulerProfileGenerationPayload.self, from: $0) }
        Task {
            do {
                sendSchedulerProfilePreview(
                    SchedulerProfileGenerationPreview(
                        request: try await schedulerProfileGenerationRequest(
                            json: json,
                            purpose: .preview
                        ),
                        requestToken: payload?.requestToken
                    )
                )
            } catch {
                sendSchedulerProfilePreview(
                    .failed(error: error.localizedDescription, requestToken: payload?.requestToken)
                )
            }
        }
    }

    private enum SchedulerProfileRequestPurpose {
        /// Estimates the work; reads the model and its MTP draft without repository locks.
        case preview
        /// Runs the calibration on a verified snapshot.
        case generation(fullChecksum: Bool)
    }

    private func schedulerProfileGenerationRequest(
        json: String,
        purpose: SchedulerProfileRequestPurpose
    ) async throws -> SchedulerProfileGenerationRequest {
        guard let data = json.data(using: .utf8),
              let payload = try? JSONDecoder().decode(SchedulerProfileGenerationPayload.self, from: data)
        else {
            throw SchedulerProfileGenerationRequestError.invalidRequest
        }
        let model = payload.model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty else {
            throw SchedulerProfileGenerationRequestError.noModelSelected
        }
        let config = configStore.load()
        let scanner = scanner
        let parameterStore = parameterStore
        let target: SchedulerProfileModelTarget
        switch purpose {
        case .preview:
            target = try await Task.detached(priority: .userInitiated) {
                try SchedulerProfileModelLocator.previewTarget(
                    for: model,
                    scanner: scanner,
                    parameterStore: parameterStore
                )
            }.value
        case let .generation(fullChecksum):
            target = try await SchedulerProfileModelLocator.generationTarget(
                for: model,
                scanner: scanner,
                parameterStore: parameterStore,
                fullChecksum: fullChecksum
            )
        }
        let modelPath = target.modelPath
        let mtpRuntime = target.mtpRuntime

        let launchOptions = BackendLaunchOptions(config: config)
        let loadCap = ModelLoadParameters.maxCacheCap(
            for: model,
            scanner: scanner,
            parameterStore: parameterStore,
            activeKvOffloadEnabled: launchOptions.activeKvOffload
        )
        let maxCacheCap = ModelLoadParameters.calibrationMaxCacheCap(
            loadCap: loadCap,
            launchOptions: launchOptions,
            backendContextWindow: loadCap == nil && !config.isLANMode
                ? await backendContextWindow(of: model, config: config)
                : nil
        )

        return SchedulerProfileGenerationRequest(
            model: model,
            modelPath: modelPath,
            selectionProfile: payload.selectionProfile ?? "agent-long-prompt",
            calibrationLevel: payload.calibrationLevel ?? "standard",
            mtpModelDir: mtpRuntime?.modelDir,
            mtpDraftTokens: mtpRuntime?.draftTokens,
            // Tuned as the model is served; paged keys and values stay 16-bit.
            kvQuant: (launchOptions.activeKvOffload
                ? nil : parameterStore.parameters(for: model)?.kvPrecisionValue)
                ?? launchOptions.kvQuant ?? "none",
            pagedPrefixCacheDir: launchOptions.pagedPrefixCacheDir,
            prefixLruCacheMaxBytes: launchOptions.prefixLruCacheMaxBytes,
            ssdPrefixCacheMaxGB: launchOptions.ssdPrefixCacheMaxGB,
            activeKvOffload: launchOptions.activeKvOffload,
            memoryLimitTotalGB: launchOptions.memoryLimitTotalGB,
            memoryLimitModelGB: launchOptions.memoryLimitModelGB,
            maxCacheCap: maxCacheCap,
            promptLookup: ModelLoadParameters.promptLookupConfig(
                saved: parameterStore.parameters(for: model),
                supportsPromptLookup: scanner.model(for: model)?.capabilities?.supportsPromptLookup != false
            ),
            ngramTable: parameterStore.parameters(for: model)?.ngramTableValue
        )
    }

    private func cancelSchedulerProfileGeneration() {
        sendSchedulerProfileStatus(profileGenerationService.cancel())
    }

    private func sendSchedulerProfileStatus(_ status: SchedulerProfileGenerationStatus? = nil) {
        let payload = status ?? profileGenerationService.currentStatus()
        let json = (try? Self.jsonString(payload)) ?? "{\"state\":\"failed\",\"success\":false}"
        sendJavaScript("onSchedulerProfileStatus(\(Self.jsStringLiteral(json)))")
    }

    /// Which local models have a tuning profile for this Mac; answers `listTunedModels`.
    private func sendTunedModels() {
        let scanner = scanner
        let service = profileGenerationService
        Task {
            let modelPaths = await Task.detached(priority: .utility) { () -> [String: String] in
                var paths: [String: String] = [:]
                for model in scanner.scan(loadedModels: []) {
                    if let path = scanner.resolveModelPath(for: model.id) {
                        paths[model.id] = path
                    }
                }
                return paths
            }.value
            let payload: String
            switch await service.listTunedModels(modelPaths: modelPaths) {
            case .success(let models):
                payload = (try? Self.jsonString(TunedModelsPayload(models: models, error: nil)))
                    ?? #"{"models":{},"error":"encoding failed"}"#
            case .failure(let error):
                payload = (try? Self.jsonString(
                    TunedModelsPayload(models: [:], error: error.localizedDescription)
                )) ?? #"{"models":{},"error":"unknown"}"#
            }
            sendJavaScript(
                "typeof window.onTunedModels === 'function' && window.onTunedModels(\(Self.jsStringLiteral(payload))); void 0;"
            )
        }
    }

    private struct TunedModelsPayload: Encodable {
        var models: [String: Int64]
        var error: String?
    }

    private func sendSchedulerProfilePreview(_ preview: SchedulerProfileGenerationPreview) {
        let json = (try? Self.jsonString(preview)) ?? "{\"success\":false}"
        sendJavaScript("onSchedulerProfilePreview(\(Self.jsStringLiteral(json)))")
    }

    // MARK: Runtime events

    /// Delivers `relay`'s events to the page from now on, while the window is open and the page
    /// has loaded.
    public func attachRuntimeRelay(_ relay: RuntimeEventRelay) {
        guard relay !== runtimeRelay else {
            return
        }
        stopRuntimeRelayDelivery()
        runtimeRelay = relay
        updateRuntimeRelayDelivery()
    }

    /// The window controller reports when the Dashboard is shown and when it is closed (hidden).
    /// Reopening a loaded page also asks it to fetch history and recent requests again, since no
    /// events reached it while the window was closed; a fresh page fetches them itself on load.
    func setDashboardWindowVisible(_ visible: Bool) {
        guard visible != isDashboardWindowVisible else {
            return
        }
        isDashboardWindowVisible = visible
        updateRuntimeRelayDelivery()
        if visible, isDashboardPageLoaded {
            sendJavaScript(
                "typeof window.statusWindowReopened === 'function' && window.statusWindowReopened(); void 0;"
            )
        }
    }

    /// Listens while the window is open and the page has loaded; a new listener gets the latest
    /// backend state and snapshot replayed, so the page starts from current state.
    private func updateRuntimeRelayDelivery() {
        guard isDashboardWindowVisible, isDashboardPageLoaded, let runtimeRelay else {
            stopRuntimeRelayDelivery()
            return
        }
        guard runtimeRelayToken == nil else {
            return
        }
        // Weak: the relay outlives the bridge's interest in it and must not keep the bridge alive.
        runtimeRelayToken = runtimeRelay.addListener { [weak self] event in
            self?.sendJavaScript(Self.script(for: event))
        }
    }

    private func stopRuntimeRelayDelivery() {
        if let runtimeRelayToken {
            runtimeRelay?.removeListener(runtimeRelayToken)
        }
        runtimeRelayToken = nil
    }

    /// The script that hands one event to the page. Raw JSON from the backend is embedded as is,
    /// as an object literal; a page without the handler skips the event. `void 0` keeps the
    /// handler's return value from being serialized back.
    nonisolated static func script(for event: RuntimeRelayEvent) -> String {
        let function: String
        let argument: String
        switch event {
        case let .metrics(raw):
            function = "onRuntimeMetrics"
            argument = raw ?? "null"
        case let .history(raw):
            function = "onRuntimeHistoryPoint"
            argument = raw
        case let .request(raw):
            function = "onRuntimeRequest"
            argument = raw
        case let .backend(state, connected):
            function = "onRuntimeBackendState"
            let object: [String: Any] = ["state": state, "connected": connected]
            argument = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "null"
        }
        return "typeof window.\(function) === 'function' && window.\(function)(\(argument)); void 0;"
    }

    private func sendFetchResult(path: String, jsonString: String) {
        sendJavaScript(
            "onApiFetchResult(\(Self.jsStringLiteral(path)), \(Self.jsStringLiteral(jsonString)))"
        )
    }

    private func sendJavaScript(_ source: String) {
        webView?.evaluateJavaScript(source) { _, error in
            if let error {
                IronMLXAppLogger.error("Dashboard JavaScript error: \(error)")
            }
        }
    }

    @discardableResult
    private func updateConfig(_ mutate: (inout AppConfig) -> Void) -> Bool {
        configStore.update(mutate)
    }

    private func applyTheme(_ theme: String?) {
        guard let webView else {
            return
        }
        DashboardThemeAppearance.apply(theme, to: webView)
    }

    private func notifyMenuLanguageDidChange() {
        notificationCenter.post(name: .ironMLXMenuLanguageDidChange, object: self)
    }

    @objc private func loadedModelsDidChange(_ notification: Notification) {
        if let object = notification.object as AnyObject?,
           object === self {
            return
        }
        // Another owner can have changed the settings a page edits along with the list.
        sendModelParameters()
        sendScannedModels()
    }

    @objc private func modelLoadsDidChange(_ notification: Notification) {
        sendModelLoads()
    }

    /// The page defines `onModelLoadsChanged` once its load views exist.
    private func sendModelLoads() {
        let json = (try? Self.jsonString(ModelLoadActivityList(loads: loadActivity.activities)))
            ?? #"{"loads":[]}"#
        sendJavaScript(
            "if (typeof onModelLoadsChanged === 'function') { onModelLoadsChanged(\(Self.jsStringLiteral(json))); }"
        )
    }

    @objc private func backendRuntimeDidChange(_ notification: Notification) {
        guard let source = notification.object as AnyObject?,
              source === backend,
              let event = backend.lastEvent,
              let json = try? Self.jsonString(event)
        else {
            return
        }
        sendJavaScript(
            "onServerCrash(\(Self.jsStringLiteral(event.phase.rawValue)), \(Self.jsStringLiteral(json)))"
        )
    }

    private func logText(from file: IronMLXLogFile) -> String {
        IronMLXLogStore().tailText(from: file)
    }

    private func emptyPayload(for path: String) -> String {
        if path.contains("discovered") || path.contains("invitations") || path.contains("downloads") {
            return "[]"
        }
        if path.contains("cluster/status") {
            return "{\"status\":\"unavailable\"}"
        }
        return "null"
    }

    private func benchmarkTarget(from payload: APIPostPayload) -> (model: String, path: String)? {
        guard let model = payload.body["model"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines),
              !model.isEmpty,
              let path = try? scanner.verifiedModelPath(for: model)
        else {
            return nil
        }
        return (model, path)
    }

    private func benchmarkModelPathValidator(
        config: AppConfig
    ) -> BenchmarkModelPathValidator? {
        guard config.verifyModelOnLoad == true else {
            return nil
        }
        let scanner = scanner
        return { modelID, _ in
            try await scanner.verifiedModelPathAsync(for: modelID, fullChecksum: true)
        }
    }

    private func benchmarkTargetUnavailableJSON() -> String {
        let payload = BenchmarkExclusiveErrorPayload(
            success: false,
            code: "benchmark_model_unavailable",
            error: "Benchmark model is not available locally.",
            activeRequests: nil,
            queuedRequests: nil
        )
        return (try? Self.jsonString(payload)) ?? "{\"success\":false,\"error\":\"Benchmark model is not available locally.\"}"
    }

    private func benchmarkExclusiveErrorJSON(_ error: Error) -> String {
        if let benchmarkError = error as? BenchmarkExclusiveSessionError {
            let activeRequests: Int?
            let queuedRequests: Int?
            if case .activeRequests(let active, let queued) = benchmarkError {
                activeRequests = active
                queuedRequests = queued
            } else {
                activeRequests = nil
                queuedRequests = nil
            }
            let payload = BenchmarkExclusiveErrorPayload(
                success: false,
                code: benchmarkError.code,
                error: benchmarkError.localizedDescription,
                activeRequests: activeRequests,
                queuedRequests: queuedRequests
            )
            return (try? Self.jsonString(payload)) ?? "{\"success\":false,\"error\":\"\(benchmarkError.localizedDescription)\"}"
        }

        let payload = BenchmarkExclusiveErrorPayload(
            success: false,
            code: "benchmark_exclusive_failed",
            error: error.localizedDescription,
            activeRequests: nil,
            queuedRequests: nil
        )
        return (try? Self.jsonString(payload)) ?? "{\"success\":false,\"error\":\"Benchmark failed.\"}"
    }

    private func stringBody(_ body: Any) -> String {
        if let string = body as? String {
            return string
        }
        return String(describing: body)
    }

    private func decodeVersionRepositoryPayload(_ json: String) -> ModelVersionRepositoryPayload? {
        guard let data = json.data(using: .utf8) else {
            return nil
        }
        return try? JSONDecoder().decode(ModelVersionRepositoryPayload.self, from: data)
    }

    private static func modelLoadInstruction(from body: Any) -> ModelLoadInstruction {
        if let dictionary = body as? [String: Any] {
            return ModelLoadInstruction(
                modelReference: stringValue(dictionary, "model")
                    ?? stringValue(dictionary, "model_id")
                    ?? "",
                useMtp: boolValue(dictionary, "use_mtp"),
                mtpModelID: stringValue(dictionary, "mtp_model_id"),
                useDFlash2: boolValue(dictionary, "use_dflash2"),
                dflash2ModelID: stringValue(dictionary, "dflash2_model_id"),
                usePromptLookup: boolValue(dictionary, "use_prompt_lookup"),
                crossRequestPromptLookup: boolValue(
                    dictionary,
                    "cross_request_prompt_lookup"
                )
            )
        }
        let text = body as? String ?? String(describing: body)
        if let data = text.data(using: .utf8),
           let decoded = try? JSONDecoder().decode(ModelLoadInstructionPayload.self, from: data) {
            return ModelLoadInstruction(
                modelReference: decoded.model,
                useMtp: decoded.useMtp,
                mtpModelID: decoded.mtpModelID,
                useDFlash2: decoded.useDFlash2,
                dflash2ModelID: decoded.dflash2ModelID,
                usePromptLookup: decoded.usePromptLookup,
                crossRequestPromptLookup: decoded.crossRequestPromptLookup
            )
        }
        return ModelLoadInstruction(
            modelReference: text,
            useMtp: nil,
            mtpModelID: nil,
            useDFlash2: nil,
            dflash2ModelID: nil
        )
    }

    private struct BenchmarkModel: Codable {
        var repoID: String
        var loaded: Bool

        enum CodingKeys: String, CodingKey {
            case repoID = "repo_id"
            case loaded
        }
    }

    private enum ModelOperationCallback {
        case modelLoaded(model: String)
        case modelUnloaded(model: String)
        case fetch(path: String)
        case none
    }

    private struct ModelLoadInstruction {
        var modelReference: String
        var useMtp: Bool?
        var mtpModelID: String?
        var useDFlash2: Bool?
        var dflash2ModelID: String?
        var usePromptLookup: Bool?
        var crossRequestPromptLookup: Bool?

        init(
            modelReference: String,
            useMtp: Bool?,
            mtpModelID: String?,
            useDFlash2: Bool? = nil,
            dflash2ModelID: String? = nil,
            usePromptLookup: Bool? = nil,
            crossRequestPromptLookup: Bool? = nil
        ) {
            self.modelReference = modelReference
            self.useMtp = useMtp
            self.mtpModelID = mtpModelID
            self.useDFlash2 = useDFlash2
            self.dflash2ModelID = dflash2ModelID
            self.usePromptLookup = usePromptLookup
            self.crossRequestPromptLookup = crossRequestPromptLookup
        }
    }

    private struct ModelLoadInstructionPayload: Decodable {
        var model: String
        var useMtp: Bool?
        var mtpModelID: String?
        var useDFlash2: Bool?
        var dflash2ModelID: String?
        var usePromptLookup: Bool?
        var crossRequestPromptLookup: Bool?

        enum CodingKeys: String, CodingKey {
            case model
            case useMtp = "use_mtp"
            case mtpModelID = "mtp_model_id"
            case useDFlash2 = "use_dflash2"
            case dflash2ModelID = "dflash2_model_id"
            case usePromptLookup = "use_prompt_lookup"
            case crossRequestPromptLookup = "cross_request_prompt_lookup"
        }
    }

    private struct BridgeErrorResponse: Encodable {
        var success: Bool
        var status: String
        var error: String
        var code: String?
    }

    private struct PinModelBridgeResponse: Encodable {
        var success: Bool
        var status: String
        var model: String
        var pinned: Bool
        var loadedModels: [BackendLoadedModelInfo]
        var error: String?

        enum CodingKeys: String, CodingKey {
            case success
            case status
            case model
            case pinned
            case loadedModels = "loaded_models"
            case error
        }
    }

    private struct HuggingFaceDownloadPayload: Decodable {
        var repoID: String
        var token: String?
        var useHfMirror: Bool?
        var mirrorTokenConfirmed: Bool?

        enum CodingKeys: String, CodingKey {
            case repoID = "repo_id"
            case token
            case useHfMirror = "use_hf_mirror"
            case mirrorTokenConfirmed = "mirror_token_confirmed"
        }
    }

    private struct HuggingFaceSearchPayload: Decodable {
        var query: String
        var sort: String
        var token: String?
        var useHfMirror: Bool?
        var mirrorTokenConfirmed: Bool?
        var requestID: Int

        enum CodingKeys: String, CodingKey {
            case query
            case sort
            case token
            case useHfMirror = "use_hf_mirror"
            case mirrorTokenConfirmed = "mirror_token_confirmed"
            case requestID = "request_id"
        }
    }

    private struct ModelVersionRepositoryPayload: Decodable {
        var provider: String
        var repoID: String

        enum CodingKeys: String, CodingKey {
            case provider
            case repoID = "repo_id"
        }
    }

    private struct ModelVersionActivationPayload: Decodable {
        var provider: String
        var repoID: String
        var commitSHA: String

        enum CodingKeys: String, CodingKey {
            case provider
            case repoID = "repo_id"
            case commitSHA = "commit_sha"
        }
    }

    private struct ModelVersionDeletionPayload: Decodable {
        var provider: String
        var repoID: String
        var commitSHAs: [String]

        enum CodingKeys: String, CodingKey {
            case provider
            case repoID = "repo_id"
            case commitSHAs = "commit_shas"
        }
    }

    private struct ModelVersionBridgeOperationResult: Encodable {
        var success: Bool
        var provider: String?
        var repoID: String?
        var activeCommitSHA: String?
        var deletedCommitSHAs: [String]?
        var reclaimedBytes: Int64?
        var reloadStatus: String?
        var code: String? = nil
        var error: String?

        enum CodingKeys: String, CodingKey {
            case success
            case provider
            case repoID = "repo_id"
            case activeCommitSHA = "active_commit_sha"
            case deletedCommitSHAs = "deleted_commit_shas"
            case reclaimedBytes = "reclaimed_bytes"
            case reloadStatus = "reload_status"
            case code
            case error
        }
    }

    private struct ModelDownloadCancellationPayload: Decodable {
        var repoID: String
        var provider: String

        enum CodingKeys: String, CodingKey {
            case repoID = "repo_id"
            case provider
        }
    }

    private struct SchedulerProfileGenerationPayload: Decodable {
        var model: String
        var selectionProfile: String?
        var calibrationLevel: String?
        var requestToken: Int?

        enum CodingKeys: String, CodingKey {
            case model
            case selectionProfile = "selection_profile"
            case calibrationLevel = "calibration_level"
            case requestToken = "request_token"
        }
    }

    private enum SchedulerProfileGenerationRequestError: LocalizedError {
        case invalidRequest
        case noModelSelected

        var errorDescription: String? {
            switch self {
            case .invalidRequest:
                "Invalid scheduler profile generation request."
            case .noModelSelected:
                "No model is selected."
            }
        }
    }

    private struct DashboardLogPayload: Decodable {
        var level: String
        var message: String
    }

    private struct APIPostPayload: Decodable {
        var path: String
        var body: [String: JSONValue]
    }

    private struct ErrorPayload: Encodable {
        var success: Bool
        var error: String
        var code: String? = nil
    }

    private struct VoicePreviewPayload: Encodable {
        var contentType: String
        var dataBase64: String

        enum CodingKeys: String, CodingKey {
            case contentType = "content_type"
            case dataBase64 = "data_base64"
        }
    }

    private struct IncidentErrorPayload: Encodable {
        var success = false
        var code: String
        var error: String
    }

    private enum IncidentRoute {
        case list
        case detail(UUID)
        case export
    }

    private struct IncidentRequest {
        var route: IncidentRoute
        var query: BackendIncidentQuery
    }

    private enum IncidentRequestError: LocalizedError {
        case invalidPath
        case invalidIdentifier
        case invalidStatus
        case invalidReason
        case invalidDate(String)
        case invalidLimit

        var errorDescription: String? {
            switch self {
            case .invalidPath:
                "The incident API path is invalid."
            case .invalidIdentifier:
                "The incident identifier is invalid."
            case .invalidStatus:
                "The incident status filter is invalid."
            case .invalidReason:
                "The incident reason filter is invalid."
            case .invalidDate(let name):
                "The incident \(name) date filter is invalid."
            case .invalidLimit:
                "The incident limit must be a positive integer."
            }
        }
    }

    private struct BenchmarkExclusiveErrorPayload: Encodable {
        var success: Bool
        var code: String
        var error: String
        var activeRequests: Int?
        var queuedRequests: Int?

        enum CodingKeys: String, CodingKey {
            case success
            case code
            case error
            case activeRequests = "active_requests"
            case queuedRequests = "queued_requests"
        }
    }

    private enum JSONValue: Codable, Sendable {
        case string(String)
        case number(Double)
        case bool(Bool)
        case object([String: JSONValue])
        case array([JSONValue])
        case null

        var boolValue: Bool? {
            if case let .bool(value) = self { return value }
            return nil
        }

        var stringValue: String? {
            switch self {
            case .string(let value):
                return value
            case .number(let value):
                return String(value)
            default:
                return nil
            }
        }

        var intValue: Int? {
            switch self {
            case .number(let value):
                return Int(value)
            case .string(let value):
                return Int(value)
            default:
                return nil
            }
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if container.decodeNil() {
                self = .null
            } else if let value = try? container.decode(Bool.self) {
                self = .bool(value)
            } else if let value = try? container.decode(Double.self) {
                self = .number(value)
            } else if let value = try? container.decode(String.self) {
                self = .string(value)
            } else if let value = try? container.decode([String: JSONValue].self) {
                self = .object(value)
            } else {
                self = .array(try container.decode([JSONValue].self))
            }
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.singleValueContainer()
            switch self {
            case .string(let value): try container.encode(value)
            case .number(let value): try container.encode(value)
            case .bool(let value): try container.encode(value)
            case .object(let value): try container.encode(value)
            case .array(let value): try container.encode(value)
            case .null: try container.encodeNil()
            }
        }
    }

    nonisolated static func jsonString<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        let data = try encoder.encode(value)
        return String(data: data, encoding: .utf8) ?? "null"
    }

    static func incidentQuery(from path: String) throws -> BackendIncidentQuery {
        try incidentRequest(from: path).query
    }

    private static func incidentRequest(from path: String) throws -> IncidentRequest {
        guard let components = URLComponents(string: "ironmlx://dashboard\(path)") else {
            throw IncidentRequestError.invalidPath
        }
        let route: IncidentRoute
        switch components.path {
        case "/admin/api/incidents":
            route = .list
        case "/admin/api/incidents/export":
            route = .export
        default:
            let prefix = "/admin/api/incidents/"
            guard components.path.hasPrefix(prefix) else {
                throw IncidentRequestError.invalidPath
            }
            let rawID = String(components.path.dropFirst(prefix.count))
            guard !rawID.isEmpty, !rawID.contains("/"), let id = UUID(uuidString: rawID) else {
                throw IncidentRequestError.invalidIdentifier
            }
            route = .detail(id)
        }

        let values = (components.queryItems ?? []).reduce(into: [String: String]()) {
            $0[$1.name] = $1.value ?? ""
        }
        let status: BackendIncidentRecoveryStatus?
        if let value = values["status"], !value.isEmpty {
            guard let parsed = BackendIncidentRecoveryStatus(rawValue: value) else {
                throw IncidentRequestError.invalidStatus
            }
            status = parsed
        } else {
            status = nil
        }
        let reason: BackendRecoveryFailureReason?
        if let value = values["reason"], !value.isEmpty {
            guard let parsed = BackendRecoveryFailureReason(rawValue: value) else {
                throw IncidentRequestError.invalidReason
            }
            reason = parsed
        } else {
            reason = nil
        }
        let from = try incidentDate(values["from"], name: "from")
        let to = try incidentDate(values["to"], name: "to")
        let limit: Int?
        if let value = values["limit"], !value.isEmpty {
            guard let parsed = Int(value), parsed > 0 else {
                throw IncidentRequestError.invalidLimit
            }
            limit = parsed
        } else {
            limit = nil
        }
        return IncidentRequest(
            route: route,
            query: BackendIncidentQuery(
                status: status,
                model: values["model"],
                reason: reason,
                from: from,
                to: to,
                limit: limit
            )
        )
    }

    private static func incidentDate(_ value: String?, name: String) throws -> Date? {
        guard let value, !value.isEmpty else {
            return nil
        }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = formatter.date(from: value) {
            return date
        }
        formatter.formatOptions = [.withInternetDateTime]
        guard let date = formatter.date(from: value) else {
            throw IncidentRequestError.invalidDate(name)
        }
        return date
    }

    private static func incidentJSONString<T: Encodable>(_ value: T) throws -> String {
        let data = try JSONEncoder.ironMLXIncident.encode(value)
        return String(data: data, encoding: .utf8) ?? "null"
    }

    private static func incidentErrorJSON(code: String, error: String) -> String {
        (try? incidentJSONString(IncidentErrorPayload(code: code, error: error)))
            ?? #"{"success":false,"code":"incident_api_failed","error":"Incident API failed."}"#
    }

    nonisolated static func jsStringLiteral(_ value: String) -> String {
        let data = try? JSONEncoder().encode(value)
        return data.flatMap { String(data: $0, encoding: .utf8) } ?? "\"\""
    }
}

/// Only tracks page loads for runtime event delivery. Content process termination is left
/// unimplemented on purpose, so WebKit keeps reloading the page itself after a crash.
extension DashboardBridge: WKNavigationDelegate {
    /// A (re)load has begun: the page is not ready for events until it finishes.
    public func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
        isDashboardPageLoaded = false
        stopRuntimeRelayDelivery()
    }

    /// Listens again once per load, so the new page gets the current state replayed.
    public func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard !isDashboardPageLoaded else {
            return
        }
        isDashboardPageLoaded = true
        updateRuntimeRelayDelivery()
    }
}
