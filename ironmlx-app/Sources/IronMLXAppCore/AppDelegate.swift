import AppKit
import Foundation

@MainActor
public final class AppDelegate: NSObject, NSApplicationDelegate {
    private let configStore: AppConfigStore
    private let backend: BackendRuntimeSupervisor
    private let scanner: LocalModelScanner
    private let parameterStore: ModelParameterStore
    private let launchPlanner: AppLaunchPlanner
    private let configurationRecovery: ConfigurationRecoveryManager
    /// Every model load the App starts, and the backend's own, for the Dashboard.
    private let loadActivity: ModelLoadActivityCenter
    /// The single download queue shared by the Dashboard and the starter download.
    private let downloadService: ModelDownloadService
    let starterDownloads: StarterDownloadCoordinator
    /// Set by the chat window; until then "Chat" falls back to the Dashboard.
    weak var chatPresenter: (any ChatWindowPresenting)?
    private var chatEntry: ChatEntryController?
    private var chatWindow: ChatWindowController?
    private var dashboard: DashboardWindowController?
    private var menu: MenuBarController?
    /// The runtime metrics store and its one client, kept for the App's lifetime.
    private var glance: RuntimeGlanceCoordinator?
    private var updateManager: (any AppUpdateManaging)?
    private var terminationReplyPending = false
    /// Set on logout, restart or shutdown: the quit then waits for cache
    /// writes without showing anything.
    private var systemPoweringOff = false

    public override init() {
        let store = AppConfigStore.shared
        let scanner = LocalModelScanner()
        let parameterStore = ModelParameterStore.shared
        let configurationRecovery = ConfigurationRecoveryManager(
            appConfigStore: store,
            modelParameterStore: parameterStore
        )
        let loadActivity = ModelLoadActivityCenter(configStore: store)
        let processManager = BackendProcessManager(
            configStore: store,
            scanner: scanner,
            parameterStore: parameterStore
        )
        let backend = BackendRuntimeSupervisor(
            processManager: processManager,
            configStore: store,
            scanner: scanner,
            parameterStore: parameterStore,
            loadActivity: loadActivity
        )
        let downloadService = ModelDownloadService()
        self.configStore = store
        self.backend = backend
        self.scanner = scanner
        self.parameterStore = parameterStore
        self.launchPlanner = AppLaunchPlanner()
        self.configurationRecovery = configurationRecovery
        self.loadActivity = loadActivity
        self.downloadService = downloadService
        self.starterDownloads = StarterDownloadCoordinator(
            downloader: downloadService,
            modelManager: {
                try await backend.ensureRunning()
                let config = store.load()
                let client = BackendAPIClient(host: config.host, port: config.port)
                try await client.waitUntilReady()
                return LoadTrackingModelManager(base: client, loadActivity: loadActivity, origin: .starter)
            }
        )
        super.init()
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
#if IRONMLX_APP_BUNDLE
        do {
            _ = try BundledRuntimeLayout.resolve()
        } catch {
            fatalError("Invalid IronMLX App Bundle: \(error.localizedDescription)")
        }
#endif
        IronMLXAppLogger.setMinimumLevel(.saved(configStore.load().logLevel))
        IronMLXAppLogger.startSession()
        IronMLXAppLogger.info("Application did finish launching")
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.willPowerOffNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.systemPoweringOff = true
            }
        }
        Task.detached {
            ModelVersionManagementService().purgeTrash()
        }
        NSApp.mainMenu = ApplicationMenuBuilder.makeMainMenu()
        NSApp.setActivationPolicy(.accessory)
        configurationRecovery.inspect()
        ColdCacheDefaultMigration.runIfNeeded(store: configStore)

        let config = configStore.load()
        let pinnedModels = Set(config.pinnedModelReferences)
        let localModels = scanner.scan(
            loadedModels: Set(config.restoredModelReferences),
            pinnedModels: pinnedModels,
            mtpEnabledModels: [],
            dflash2EnabledModels: Set(
                [config.configuredDFlash2Target(parameterStore: parameterStore)].compactMap { $0 }
            )
        )
        let launchPlan = launchPlanner.plan(config: config, localModels: localModels)
        let chatEntry = makeChatEntry()
        Task {
            // Restore an unfinished starter download before any window shows it.
            await chatEntry.start()
            if await DownloadOnlySnapshotPromoter.shared.promoteRestoredModels(
                of: config, in: localModels, scanner: scanner
            ) {
                // The backend captured these models before they had a path.
                backend.refreshConfirmedSnapshot()
            }
            do {
                try await backend.ensureRunning { [weak self] in
                    self?.showFirstSurface(launchPlan.firstSurface)
                }
                menu?.rebuildMenu()
            } catch {
                IronMLXAppLogger.error(
                    "Failed to start ironmlx backend on app launch: \(error)"
                )
                if (error as? BackendRuntimeSupervisorError)?.failureCode
                    == .instanceAlreadyRunning {
                    BackendInstanceConflictPresentation.presentAlert(
                        language: configStore.load().language
                    )
                    AppTermination.request()
                    return
                }
                // Preserve the existing diagnostics path for launch failures that
                // are unrelated to a competing backend instance.
                showInterface(route: launchPlan.dashboardRoute)
            }
        }
    }

    private func makeChatEntry() -> ChatEntryController {
        let systemCenter = ModelReadyNotifier.systemCenter()
        let notifier = ModelReadyNotifier(center: systemCenter)
        systemCenter?.onResponse = { [weak notifier] userInfo in
            notifier?.handleNotificationResponse(userInfo: userInfo)
        }
        let chatEntry = ChatEntryController(
            configStore: configStore,
            backend: backend,
            scanner: scanner,
            downloadService: downloadService,
            starterDownloads: starterDownloads,
            notifier: notifier,
            presenter: { [weak self] in self?.chatPresenter },
            showDashboard: { [weak self] route in self?.showInterface(route: route) },
            activation: .shared
        )
        self.chatEntry = chatEntry
        let chatWindow = ChatWindowController(
            session: .live(
                configStore: configStore, parameterStore: parameterStore, scanner: scanner, backend: backend,
                loadActivity: loadActivity
            ),
            environment: .live(
                configStore: configStore,
                scanner: scanner,
                openDashboard: { [weak self] route, guide in self?.showInterface(route: route, agentGuide: guide) },
                startUpgrade: { [weak chatEntry] upgrade, onState in
                    chatEntry?.startUpgradeDownload(upgrade, onState: onState)
                }
            )
        )
        self.chatWindow = chatWindow
        chatPresenter = chatWindow
        return chatEntry
    }

    private func showFirstSurface(_ surface: LaunchSurface) {
        switch surface {
        case let .dashboard(route):
            showInterface(route: route)
        case .noModelWindow:
            let created = makeInterfaceIfNeeded()
            chatEntry?.showNoModelWindow()
            if created { presentConfigurationRecoveryIfNeeded() }
        }
    }

    private func showInterface(route: DashboardInitialRoute, agentGuide: AgentGuideID? = nil) {
        let created = makeInterfaceIfNeeded()
        dashboard?.show(route: route, agentGuide: agentGuide)
        if created { presentConfigurationRecoveryIfNeeded() }
    }

    /// Creates the Dashboard controller and the menu bar item once, without
    /// showing the Dashboard. Returns whether it created them.
    private func makeInterfaceIfNeeded() -> Bool {
        if dashboard != nil {
            return false
        }

        let dashboard = DashboardWindowController(
            configStore: configStore, backend: backend, downloadService: downloadService,
            loadActivity: loadActivity
        )
        dashboard.chatEntry = chatEntry
        let updateManager = SparkleAppUpdateManager.make()
        let configStore = configStore
        let backend = backend
        let glance = RuntimeGlanceCoordinator(
            endpoint: {
                let config = configStore.load()
                return RuntimeMetricsClient.streamURL(host: config.host, port: config.port)
            },
            backendState: {
                RuntimeGlanceCoordinator.observedBackendState(backend.state, processRunning: backend.isRunning)
            },
            language: { configStore.load().language }
        )
        glance.start()
        dashboard.attachRuntimeRelay(glance.relay)
        let menu = MenuBarController(
            configStore: configStore,
            backend: backend,
            dashboard: dashboard,
            parameterStore: parameterStore,
            updateManager: updateManager,
            configurationRecovery: configurationRecovery,
            glance: glance
        )
        menu.chatEntry = chatEntry
        chatEntry?.menu = menu
        self.dashboard = dashboard
        self.menu = menu
        self.glance = glance
        self.updateManager = updateManager
        return true
    }

    private func presentConfigurationRecoveryIfNeeded() {
        if configurationRecovery.hasIssues {
            configurationRecovery.presentRecovery(nil)
            menu?.rebuildMenu()
        }
    }

    public func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        // Before the backend stops under it: a reply still streaming is
        // cancelled and what arrived is saved as a stopped turn.
        saveChatReplyInProgress()
        cancelAllDownloads()
        guard backend.state != .stopped else {
            return .terminateNow
        }
        guard !terminationReplyPending else {
            return .terminateLater
        }
        terminationReplyPending = true
        let backend = backend
        let notice = QuitCacheFlushNotice(language: configStore.load().language) {
            backend.hurryStop()
        }
        Task {
            await backend.stopForAppQuit { [weak self] in
                if self?.systemPoweringOff != true {
                    notice.show()
                }
            }
            notice.close()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    public func applicationWillTerminate(_ notification: Notification) {
        IronMLXAppLogger.info("Application will terminate")
        saveChatReplyInProgress()
        cancelAllDownloads()
    }

    /// Same as closing the chat window; does nothing when no reply streams.
    private func saveChatReplyInProgress() {
        chatWindow?.session.windowClosed()
    }

    /// Downloads may run without the Dashboard ever being opened.
    private func cancelAllDownloads() {
        dashboard?.cancelAllDownloads()
        let downloadService = downloadService
        Task {
            await downloadService.cancelAllDownloads()
        }
    }
}
