import Foundation
import Testing
import WebKit

@testable import IronMLXAppCore

@MainActor
@Test func dashboardSettingsPayloadParsesOneAsMaxSequencesInteger() throws {
    let existing = AppConfig(
        host: "127.0.0.1",
        port: 9068,
        language: "zh-Hans",
        maxSequences: 16
    )
    let json = """
    {
      "host": "127.0.0.1",
      "port": 9068,
      "language": "zh-Hans",
      "max_sequences": 1
    }
    """

    let config = try DashboardBridge.config(applyingSettingsJSON: json, to: existing)

    #expect(config.maxSequences == 1)
}

@MainActor
@Test func dashboardSettingsPayloadAllowsCacheAndKVQuantTogether() throws {
    let existing = AppConfig(cacheEnable: true, kvQuant: "none")
    let json = """
    {
      "cache_enable": true,
      "cache_dir": "/tmp/cache",
      "kv_quant": "k3v4"
    }
    """

    let config = try DashboardBridge.config(applyingSettingsJSON: json, to: existing)

    #expect(config.cacheEnable == true)
    #expect(config.cacheDir == "/tmp/cache")
    #expect(config.kvQuant == "k3v4")
}

@MainActor
@Test func dashboardSettingsPayloadParsesActiveKVOffloadToggle() throws {
    let existing = AppConfig(activeKvOffload: false)
    let json = """
    {
      "active_kv_offload": true
    }
    """

    let config = try DashboardBridge.config(applyingSettingsJSON: json, to: existing)

    #expect(config.activeKvOffload == true)
}

@MainActor
@Test func dashboardSettingsPayloadParsesLoadIntegrityToggleWithoutRequiringRestart() throws {
    let existing = AppConfig(verifyModelOnLoad: false)
    let config = try DashboardBridge.config(
        applyingSettingsJSON: #"{"verify_model_on_load":true}"#,
        to: existing
    )

    #expect(config.verifyModelOnLoad == true)
    #expect(!DashboardBridge.backendRestartRequired(from: existing, to: config))
}

@MainActor
@Test func dashboardSettingsPayloadNormalizesThemePreference() throws {
    let existing = AppConfig(theme: "dark")

    let light = try DashboardBridge.config(
        applyingSettingsJSON: #"{"theme":"light"}"#,
        to: existing
    )
    let system = try DashboardBridge.config(
        applyingSettingsJSON: #"{"theme":"system"}"#,
        to: existing
    )
    let unknown = try DashboardBridge.config(
        applyingSettingsJSON: #"{"theme":"unknown"}"#,
        to: existing
    )

    #expect(light.theme == "light")
    #expect(system.theme == nil)
    #expect(unknown.theme == nil)
}

@MainActor
@Test func backendRuntimeSettingStillRequiresRestart() {
    let existing = AppConfig(maxSequences: 1, verifyModelOnLoad: false)
    let updated = AppConfig(maxSequences: 2, verifyModelOnLoad: true)

    #expect(DashboardBridge.backendRestartRequired(from: existing, to: updated))
}

@MainActor
@Test func dashboardSettingsPayloadParsesMemoryLimits() throws {
    let existing = AppConfig(
        memLimitTotal: nil,
        memLimitModel: nil,
        memTotalAuto: true,
        memTotal: 24,
        memModelAuto: true,
        memModel: 22
    )
    let json = """
    {
      "mem_limit_total": 64,
      "mem_limit_model": 40,
      "mem_total_auto": false,
      "mem_total": 64,
      "mem_model_auto": false,
      "mem_model": 40
    }
    """

    let config = try DashboardBridge.config(applyingSettingsJSON: json, to: existing)

    #expect(config.memLimitTotal == 64)
    #expect(config.memLimitModel == 40)
    #expect(config.memTotalAuto == false)
    #expect(config.memTotal == 64)
    #expect(config.memModelAuto == false)
    #expect(config.memModel == 40)
}

@Test func dashboardLoadDoesNotMakeSecondModelDefaultUnlessUserSelectedIt() {
    let config = AppConfig(
        defaultModel: "mlx-community/Existing-4bit",
        loadedModels: ["mlx-community/Existing-4bit"]
    )

    let shouldSetDefault = DashboardBridge.shouldSetDefaultWhenLoadingModel(
        "mlx-community/New-4bit",
        config: config,
        currentLoadedModelCount: 1
    )

    #expect(shouldSetDefault == false)
}

@Test func dashboardLoadMakesModelDefaultWhenItIsTheOnlyLoadedModelOrExplicitDefault() {
    let firstModelConfig = AppConfig()
    let explicitDefaultConfig = AppConfig(
        defaultModel: "mlx-community/New-4bit",
        loadedModels: ["mlx-community/Existing-4bit"]
    )

    #expect(DashboardBridge.shouldSetDefaultWhenLoadingModel(
        "mlx-community/New-4bit",
        config: firstModelConfig,
        currentLoadedModelCount: 0
    ))
    #expect(DashboardBridge.shouldSetDefaultWhenLoadingModel(
        "mlx-community/New-4bit",
        config: explicitDefaultConfig,
        currentLoadedModelCount: 1
    ))
}

@MainActor
@Test func dashboardModelOperationErrorPreservesStructuredFailureCode() throws {
    let json = DashboardBridge.modelOperationErrorJSON(
        error: "Backend did not become healthy.",
        code: BackendRuntimeFailureCode.backendReadinessFailed.rawValue
    )
    let data = try #require(json.data(using: .utf8))
    let payload = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])

    #expect(payload["success"] as? Bool == false)
    #expect(payload["status"] as? String == "error")
    #expect(payload["code"] as? String == "backend_readiness_failed")
    #expect(payload["error"] as? String == "Backend did not become healthy.")
}

@MainActor
@Test func dashboardBridgeRefreshesModelListWhenLoadedModelsNotificationArrives() async throws {
    let root = try dashboardBridgeNotificationModelRoot(repoID: "mlx-community/Tiny-4bit")
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(loadedModels: ["mlx-community/Tiny-4bit"]))
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let backend = TestRuntimeBackend()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("model_params.json")),
        notificationCenter: notificationCenter
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: bridge)
    #expect(
        await webView.waitForScript(
            containing: "onLocalModelsScanned",
            timeoutSeconds: 0.4
        ) == false
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    #expect(await webView.waitForScript(containing: "onLocalModelsScanned"))
}

@MainActor
@Test func dashboardBridgePublishesStructuredBackendRuntimeEventImmediately() async throws {
    let root = try dashboardBridgeNotificationModelRoot(repoID: "mlx-community/Tiny-4bit")
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let backend = TestRuntimeBackend(state: .failed)
    backend.lastEvent = BackendRuntimeEvent(
        phase: .breaker,
        runtimeState: .failed,
        incidentID: UUID(),
        launchID: UUID(),
        pid: 1234,
        terminationStatus: 9,
        terminationReason: "uncaught_signal",
        recoveryAttempt: 1,
        detail: "Crash-loop breaker stopped automatic recovery.",
        logTail: "backend log tail",
        canRetry: true,
        processHealthy: false
    )
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(
            url: root.appendingPathComponent("model_params.json")
        ),
        notificationCenter: notificationCenter
    )

    notificationCenter.post(
        name: .ironMLXBackendRuntimeDidChange,
        object: NSObject()
    )
    #expect(
        await webView.waitForScript(
            containing: "onServerCrash",
            timeoutSeconds: 0.4
        ) == false
    )

    notificationCenter.post(
        name: .ironMLXBackendRuntimeDidChange,
        object: backend
    )
    let script = try #require(await webView.script(containing: "onServerCrash"))
    #expect(script.contains("breaker"))
    #expect(script.contains(#"\"termination_status\":9"#))
    #expect(script.contains(#"\"can_retry\":true"#))
    #expect(script.contains("backend log tail"))
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardScannedModelsExposeEffectiveMaxTokensUsedForLoad() async throws {
    let root = try dashboardBridgeNotificationModelRoot(
        repoID: "mlx-community/LongContext-4bit",
        configJSON: #"{"max_position_embeddings":262144}"#
    )
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(activeKvOffload: false))
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: TestRuntimeBackend(),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("model_params.json")),
        notificationCenter: notificationCenter
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let payload = try decodedJavaScriptStringArgument(from: script, functionName: "onLocalModelsScanned")
    let data = try #require(payload.data(using: .utf8))
    let models = try #require(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
    let model = try #require(models.first)
    // A context longer than the backend default is left to the backend: the
    // settings field stays blank (Auto).
    #expect(model["effective_max_tokens"] == nil)
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardScanSelectsDefaultModelFromConfigurationWhenConfigChangedOutsideThePage() async throws {
    let modelID = "mlx-community/LongContext-4bit"
    let root = try dashboardBridgeNotificationModelRoot(
        repoID: modelID,
        configJSON: #"{"max_position_embeddings":262144}"#
    )
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: modelID, activeKvOffload: false))
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: TestRuntimeBackend(),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("model_params.json")),
        notificationCenter: notificationCenter
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)
    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))

    let url = try #require(IronMLXAppResourceResolver.url(forResource: "dashboard2", withExtension: "html"))
    let page = WKWebView()
    page.loadHTMLString(try String(contentsOf: url, encoding: .utf8), baseURL: url.deletingLastPathComponent())
    for _ in 0..<100 {
        if (try? await page.evaluateJavaScript("typeof onLocalModelsScanned === 'function'")) as? Bool == true {
            break
        }
        try await Task.sleep(for: .milliseconds(50))
    }
    _ = try await page.evaluateJavaScript("window.__DEFAULT_MODEL__ = 'mlx-community/Previous-Default'; 0")
    _ = try await page.evaluateJavaScript("\(script); 0")
    let selected = try await page.evaluateJavaScript(
        "((document.querySelector('.ds-model-row .ds-model-tag.is-default') || {closest: () => null}).closest('.ds-model-row') || {dataset: {}}).dataset.modelId || ''"
    ) as? String
    #expect(selected == modelID)
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardKeepsLoadedDFlash2TargetAsDefaultUntilItIsUnloaded() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: [targetID]))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let web = WKWebView()
    let bridge = DashboardBridge(
        webView: web,
        configStore: configStore,
        backend: TestRuntimeBackend(),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore
    )
    web.configuration.userContentController.add(bridge, name: "setDefaultModel")
    defer { web.configuration.userContentController.removeScriptMessageHandler(forName: "setDefaultModel") }
    let url = try #require(IronMLXAppResourceResolver.url(forResource: "dashboard2", withExtension: "html"))
    web.loadHTMLString(try String(contentsOf: url, encoding: .utf8), baseURL: url.deletingLastPathComponent())
    for _ in 0..<100 {
        if (try? await web.evaluateJavaScript("typeof setDefaultModel === 'function'")) as? Bool == true { break }
        try await Task.sleep(for: .milliseconds(50))
    }

    _ = try await web.evaluateJavaScript("currentLang = 'en'; setDefaultModel('z-lab/other'); 0")
    var reverted = false
    for _ in 0..<100 {
        if (try? await web.evaluateJavaScript("window.__DEFAULT_MODEL__")) as? String == targetID {
            reverted = true
            break
        }
        try await Task.sleep(for: .milliseconds(50))
    }
    #expect(reverted)
    #expect(configStore.load().defaultModelReference == targetID)
    let toast = try await web.evaluateJavaScript("document.getElementById('toast-text').textContent") as? String
    #expect(toast?.contains("DFlash2") == true)

    configStore.update { $0.recordUnloadedModel(targetID) }
    _ = try await web.evaluateJavaScript("setDefaultModel('z-lab/other'); 0")
    var changed = false
    for _ in 0..<100 {
        if configStore.load().defaultModelReference == "z-lab/other" {
            changed = true
            break
        }
        try await Task.sleep(for: .milliseconds(50))
    }
    #expect(changed)
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func theFirstParameterSaveReachesAModelTheOrdinaryDaemonLoaded() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: "z-lab/Qwen3.8-27B-DFlash2")
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    // Nothing listens on this port, so the reload answers with an error.
    configStore.save(AppConfig(host: "127.0.0.1", port: 1, defaultModel: targetID, loadedModels: [targetID]))
    let web = WKWebView()
    let backend = TestRuntimeBackend(state: .running, isRunning: true)
    let bridge = DashboardBridge(
        webView: web,
        configStore: configStore,
        backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    )
    web.configuration.userContentController.add(bridge, name: "saveModelParams")
    defer { web.configuration.userContentController.removeScriptMessageHandler(forName: "saveModelParams") }
    web.loadHTMLString(
        "<script>window.reloads = 0; function onModelParamsReloaded() { window.reloads += 1; }</script>",
        baseURL: nil
    )
    for _ in 0..<100 {
        if (try? await web.evaluateJavaScript("window.reloads")) as? Int == 0 { break }
        try await Task.sleep(for: .milliseconds(50))
    }

    // The page sends the switched-off draft along with every edit.
    _ = try await web.evaluateJavaScript("""
        window.webkit.messageHandlers.saveModelParams.postMessage(JSON.stringify({
            model_id: '\(targetID)', kv_precision: 'int8', dflash2_enabled: false, dflash2_draft_bits: '4'
        })); 0
        """)
    var reloads = 0
    for _ in 0..<100 where reloads == 0 {
        reloads = try await web.evaluateJavaScript("window.reloads") as? Int ?? 0
        try await Task.sleep(for: .milliseconds(50))
    }
    #expect(reloads == 1)
    #expect(!backend.calls.contains("restart"))
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardClearsTheDFlash2SettingOfAModelTheOrdinaryDaemonLoaded() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: []))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID))
    let client = OrdinaryDashboardModelStatusClient(modelID: targetID)
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: TestRuntimeBackend(state: .running, isRunning: true),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: notificationCenter,
        modelStatusClientFactory: { _, _ in client }
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    let parameters = try #require(await webView.script(containing: #"\"dflash2_enabled\":false"#))
    #expect(parameters.contains("onModelParamsLoaded"))
    let config = configStore.load()
    #expect(config.restoredModelReferences == [targetID])
    #expect(parameterStore.parameters(for: targetID)?.dflash2Enabled == false)
    #expect(parameterStore.parameters(for: targetID)?.dflash2ModelID == draftID)
    #expect(config.configuredDFlash2Target(parameterStore: parameterStore) == nil)
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func unloadingTheDFlash2ModelKeepsItsDFlash2Setting() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    defer { try? FileManager.default.removeItem(at: root) }
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: [targetID]))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID))
    let backend = TestRuntimeBackend(state: .running, isRunning: true)
    let webView = CapturingDashboardWebView()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: NotificationCenter(),
        modelStatusClientFactory: { _, _ in OrdinaryDashboardModelStatusClient(modelID: targetID) }
    )

    bridge.userContentController(
        WKUserContentController(),
        didReceive: DashboardTestMessage(name: "unloadModel", body: targetID)
    )

    let result = try #require(await webView.script(containing: "onModelUnloaded("))
    #expect(result.contains(#"\"success\":true"#))
    #expect(backend.calls.contains("restart:\(BackendStopIntent.plannedRestart.rawValue)"))
    let parameters = parameterStore.parameters(for: targetID)
    #expect(parameters?.dflash2Enabled == true)
    #expect(parameters?.dflash2ModelID == draftID)
    // Unloaded, the setting must not bring the DFlash2 server back at launch.
    #expect(configStore.load().configuredDFlash2Target(parameterStore: parameterStore) == nil)
}

@MainActor
@Test func dashboardScannedModelsExposeQuantizationAndReadiness() async throws {
    let root = try dashboardBridgeNotificationModelRoot(
        repoID: "mlx-community/Affine-6bit",
        configJSON: #"{"quantization":{"group_size":64,"bits":6,"mode":"affine"}}"#
    )
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig())
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: TestRuntimeBackend(),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("model_params.json")),
        notificationCenter: notificationCenter
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let payload = try decodedJavaScriptStringArgument(from: script, functionName: "onLocalModelsScanned")
    let data = try #require(payload.data(using: .utf8))
    let models = try #require(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
    let model = try #require(models.first)
    let quantization = try #require(model["quantization"] as? [String: Any])
    let readiness = try #require(model["readiness"] as? [String: Any])

    #expect(quantization["kind"] as? String == "affine")
    #expect(quantization["bits"] as? Int == 6)
    #expect(quantization["label"] as? String == "affine 6-bit")
    #expect(readiness["status"] as? String == "ready")
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardKeepsUnloadedDFlash2PreferenceAvailableForLoad() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = FileManager.default.temporaryDirectory
        .appendingPathComponent("ironmlx-dashboard-dflash2-\(UUID().uuidString)", isDirectory: true)
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: targetID,
        files: [
            "config.json": Data(dashboardDFlash2TargetConfig.utf8),
            "model.safetensors": Data("target-weights".utf8),
        ]
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: draftID,
        files: [
            "config.json": Data(dashboardDFlash2DraftConfig.utf8),
            "model.safetensors": Data("draft-weights".utf8),
        ]
    )
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: []))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: TestRuntimeBackend(),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: notificationCenter
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let payload = try decodedJavaScriptStringArgument(from: script, functionName: "onLocalModelsScanned")
    let data = try #require(payload.data(using: .utf8))
    let models = try #require(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
    let target = try #require(models.first(where: { $0["id"] as? String == targetID }))
    let dflash2 = try #require(target["dflash2"] as? [String: Any])
    let candidates = try #require(dflash2["candidates"] as? [[String: Any]])

    #expect(target["loaded"] as? Bool == false)
    #expect(dflash2["status"] as? String == "available")
    #expect(dflash2["enabled"] as? Bool == false)
    #expect(candidates.map { $0["id"] as? String } == [draftID])
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardTreatsConfiguredDFlash2TargetAsLoadedDuringActorTransition() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = FileManager.default.temporaryDirectory
        .appendingPathComponent("ironmlx-dashboard-dflash2-running-\(UUID().uuidString)", isDirectory: true)
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: targetID,
        files: [
            "config.json": Data(dashboardDFlash2TargetConfig.utf8),
            "model.safetensors": Data("target-weights".utf8),
        ]
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: draftID,
        files: [
            "config.json": Data(dashboardDFlash2DraftConfig.utf8),
            "model.safetensors": Data("draft-weights".utf8),
        ]
    )
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: [targetID]))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: TestRuntimeBackend(state: .running, isRunning: true),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: notificationCenter
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let payload = try decodedJavaScriptStringArgument(from: script, functionName: "onLocalModelsScanned")
    let data = try #require(payload.data(using: .utf8))
    let models = try #require(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
    let target = try #require(models.first(where: { $0["id"] as? String == targetID }))
    let dflash2 = try #require(target["dflash2"] as? [String: Any])

    #expect(target["loaded"] as? Bool == true)
    #expect(dflash2["enabled"] as? Bool == true)
    #expect(configStore.load().restoredModelReferences == [targetID])
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardDoesNotLetStaleOrdinaryModelStateOverwriteDFlash2Activation() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: []))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let client = SuspendedDashboardModelStatusClient()
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: TestRuntimeBackend(state: .running, isRunning: true),
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: notificationCenter,
        modelStatusClientFactory: { _, _ in client }
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)
    await client.waitUntilFetchStarted()
    var activatedConfig = configStore.load()
    activatedConfig.loadedModels = [targetID]
    #expect(configStore.save(activatedConfig))
    await client.finishLoadedModelFetch(with: [])

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let target = try dashboardModel(from: script, id: targetID)
    let dflash2 = try #require(target["dflash2"] as? [String: Any])

    #expect(target["loaded"] as? Bool == true)
    #expect(dflash2["enabled"] as? Bool == true)
    #expect(configStore.load().restoredModelReferences == [targetID])
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardRecoversDFlash2LoadedStateFromHealthWhenAdminRouteIsUnavailable() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: []))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let client = DFlash2HealthDashboardModelStatusClient(
        health: dashboardDFlash2HealthSnapshot(modelID: targetID)
    )
    let backend = TestRuntimeBackend(state: .running, isRunning: true)
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: notificationCenter,
        modelStatusClientFactory: { _, _ in client }
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let target = try dashboardModel(from: script, id: targetID)
    let dflash2 = try #require(target["dflash2"] as? [String: Any])

    #expect(target["loaded"] as? Bool == true)
    #expect(dflash2["enabled"] as? Bool == true)
    #expect(configStore.load().restoredModelReferences == [targetID])
    #expect(backend.calls.contains("refreshConfirmedSnapshot"))
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardReadsDFlash2LaunchStateFromHealthWithoutAdminModelRoute() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(defaultModel: targetID, loadedModels: []))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let client = CountingDFlash2HealthClient(health: dashboardDFlash2HealthSnapshot(modelID: targetID))
    let backend = TestRuntimeBackend(state: .running, isRunning: true)
    // The backend was launched as the DFlash2 server, before the config lists its target.
    backend.launchServesDFlash2 = true
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: notificationCenter,
        modelStatusClientFactory: { _, _ in client }
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let target = try dashboardModel(from: script, id: targetID)
    #expect(target["loaded"] as? Bool == true)
    #expect(configStore.load().restoredModelReferences == [targetID])
    #expect(await client.loadedModelFetches == 0)
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test func dashboardShowsTheModelsRunningBesideDFlash2() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    for speech in ["org/asr", "org/idle-asr"] {
        _ = try writeVerifiedTestSnapshot(
            root: root,
            repoID: speech,
            files: [
                "config.json": Data(
                    #"{"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"]}"#.utf8
                ),
                "model.safetensors": Data("weights".utf8),
                "tokenizer.json": Data("{}".utf8),
                "tokenizer_config.json": Data("{}".utf8),
                "preprocessor_config.json": Data("{}".utf8),
            ]
        )
    }
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    // The backend unloaded one speech model since the App last asked.
    configStore.save(AppConfig(
        defaultModel: targetID,
        loadedModels: [targetID, "org/asr", "org/idle-asr"],
        pinnedModels: [targetID]
    ))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let client = SuspendedDashboardModelStatusClient()
    let backend = TestRuntimeBackend(state: .running, isRunning: true)
    backend.launchServesDFlash2 = true
    let webView = CapturingDashboardWebView()
    let notificationCenter = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView,
        configStore: configStore,
        backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: parameterStore,
        notificationCenter: notificationCenter,
        modelStatusClientFactory: { _, _ in client }
    )

    notificationCenter.post(name: .ironMLXLoadedModelsDidChange, object: nil)
    await client.waitUntilFetchStarted()
    var speech = dashboardDFlash2LoadedModel(id: "org/asr")
    speech.dflash2 = nil
    speech.isDefault = false
    speech.pinned = true
    await client.finishLoadedModelFetch(with: [dashboardDFlash2LoadedModel(id: targetID), speech])

    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let target = try dashboardModel(from: script, id: targetID)
    #expect(target["loaded"] as? Bool == true)
    #expect((target["dflash2"] as? [String: Any])?["enabled"] as? Bool == true)
    #expect(try dashboardModel(from: script, id: "org/asr")["loaded"] as? Bool == true)
    #expect(try dashboardModel(from: script, id: "org/idle-asr")["loaded"] as? Bool == false)
    let config = configStore.load()
    #expect(config.restoredModelReferences == [targetID, "org/asr"])
    // The backend reports no pin for the DFlash2 model; the App keeps its own.
    #expect(Set(config.pinnedModelReferences) == [targetID, "org/asr"])
    #expect(config.defaultModelReference == targetID)
    #expect(parameterStore.parameters(for: targetID)?.dflash2Enabled == true)
    withExtendedLifetime(bridge) {}
}

func dashboardDFlash2LoadedModel(id: String) -> BackendLoadedModelInfo {
    LegacyHealthAdapter()
        .legacyStatus(from: dashboardDFlash2HealthSnapshot(modelID: id))
        .runtimeModels[0]
}

private actor CountingDFlash2HealthClient: DashboardModelStatusFetching {
    let health: HealthzSnapshot
    private(set) var loadedModelFetches = 0

    init(health: HealthzSnapshot) {
        self.health = health
    }

    func fetchLoadedModels() async throws -> [BackendLoadedModelInfo] {
        loadedModelFetches += 1
        throw DashboardModelStatusClientTestError.adminRouteUnavailable
    }

    func fetchHealthz() async throws -> HealthzSnapshot {
        health
    }
}

@Test func dashboardMtpIncompatibleStatusUsesNoCompatibleWeightsCopy() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.components(separatedBy: "mtp_status_incompatible:").count - 1 == 5)
    for copy in [
        "No compatible MTP weights",
        "无兼容 MTP 权重",
        "無相容 MTP 權重",
        "互換 MTP ウェイトなし",
        "호환 MTP 가중치 없음",
    ] {
        #expect(html.contains(#"mtp_status_incompatible: "\#(copy)""#))
    }
    for obsoleteCopy in [
        "MTP weights are incompatible",
        "MTP 权重不兼容",
        "MTP 權重不相容",
        "MTP ウェイトは非互換です",
        "MTP 가중치가 호환되지 않습니다",
    ] {
        #expect(!html.contains(#"mtp_status_incompatible: "\#(obsoleteCopy)""#))
    }
}

@Test func dashboardModelParamsUseLanguageInvariantCapacityLabels() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"<label for="modal-context-size" data-i18n="context_size">CONTEXT SIZE</label>"#))
    #expect(html.contains(#"context_size: "CONTEXT SIZE""#))
    #expect(html.contains(#"<label for="modal-max-tokens" data-i18n="max_context_tokens">MAX CONTEXT TOKENS</label>"#))
    #expect(html.contains(#"max_context_tokens: "MAX CONTEXT TOKENS""#))
    #expect(!html.contains("single_request_max_tokens"))
    #expect(!html.contains("单请求最大 Token 数"))
    #expect(!html.contains("單請求最大 Token 數"))
    #expect(!html.contains("リクエスト最大 Token 数"))
    #expect(!html.contains("단일 요청 최대 Token 수"))
    #expect(!html.contains(">MAX TOKENS</label>"))
}

@Test func dashboardModelParamsUseAlignedSettingRowsWithOptionalReasoningMetadata() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"<div class="modal model-params-modal">"#))
    #expect(html.contains(#"class="modal-row model-params-setting-row model-params-identity-row""#))
    #expect(html.contains(#"class="modal-row model-params-setting-row model-params-reasoning-row" id="modal-reasoning-metadata-row" hidden"#))
    #expect(html.contains(#"<div class="model-params-output-section">"#))
    #expect(html.contains(#"class="modal-row model-params-setting-row model-params-capacity-row""#))
    #expect(html.contains(#"class="modal-row model-params-setting-row model-params-sampling-row" id="modal-causal-sampling-row""#))
    #expect(html.contains(".model-params-modal {\n    width: 640px;\n    max-width: calc(100vw - 32px);"))
    #expect(html.contains(".model-params-output-section {\n    border-top: 0.5px solid var(--border);"))
    #expect(html.contains("grid-template-columns: repeat(3, minmax(0, 1fr));"))
    #expect(html.contains(".model-params-setting-row .field-label-with-help label {\n    white-space: nowrap;"))
}

@Test func dashboardModelParamsExposeDetectedReasoningMetadataAsReadOnlyInformation() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"id="modal-reasoning-metadata-row" hidden"#))
    #expect(html.contains(".modal-row[hidden] {\n    display: none;"))
    #expect(html.contains(#"id="modal-reasoning-capability" readonly"#))
    #expect(html.contains(#"id="modal-reasoning-efforts" readonly"#))
    #expect(html.contains(#"id="modal-reasoning-default" readonly"#))
    #expect(html.contains("const reasoning = local.reasoning || {};"))
    #expect(html.contains("reasoningRow.hidden = !hasReasoningMetadata;"))
    #expect(html.contains("nativeEfforts.join(' · ')"))
    #expect(html.contains("reasoning.supports_disable ? dict.reasoning_supported_disable : dict.reasoning_supported"))

    for key in [
        "reasoning_capability",
        "reasoning_native_efforts",
        "reasoning_default_effort",
        "reasoning_supported_disable",
        "reasoning_supported",
        "reasoning_metadata_help_label",
        "reasoning_metadata_help",
    ] {
        #expect(
            html.components(separatedBy: "\(key):").count - 1 == 5,
            "\(key) must be present in all five locale dictionaries"
        )
    }
}

@Test func dashboardTTSModelParamsExposeLocalizedReadOnlyCapabilities() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"class="modal-row model-params-setting-row tts-capabilities-row""#))
    #expect(!html.contains(#"class="model-params-output-section tts-capabilities-section""#))
    #expect(html.contains(#"id="tts-supported-languages" readonly"#))
    #expect(html.contains(#"id="tts-output-sample-rate" readonly"#))
    #expect(html.contains(#"id="tts-max-text-tokens" readonly"#))
    #expect(html.contains(#"id="tts-max-audio-tokens" readonly"#))
    #expect(html.contains("#tts-details-modal .tts-capabilities-row {\n    grid-template-columns: repeat(2, minmax(0, 1fr));"))
    #expect(html.contains("#tts-details-modal .model-params-setting-row {\n      grid-template-columns: minmax(0, 1fr);"))
    #expect(html.contains("const metadata = model.tts_metadata || {};"))
    #expect(html.contains("input.closest('.modal-field').style.display = value ? '' : 'none';"))
    #expect(html.contains(".tts-capabilities-row').style.display = visibleFields ? '' : 'none';"))
    #expect(!html.contains(#"id="tts-max-text-tokens" value="600""#))
    #expect(!html.contains(#"id="tts-max-audio-tokens" value="1815""#))
    #expect(!html.contains("22050 Hz · Mono"))

    for key in [
        "tts_supported_languages",
        "tts_max_text_tokens",
        "tts_max_audio_tokens",
        "tts_output_sample_rate",
    ] {
        #expect(
            html.components(separatedBy: "\(key):").count - 1 == 5,
            "\(key) must be present in all five locale dictionaries"
        )
    }
}

@Test func dashboardTTSModelParamsExposeBackendDrivenExecutionPolicy() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    for id in [
        "tts-queue-timeout", "tts-first-audio-timeout", "tts-execution-timeout",
        "tts-slow-consumer-timeout", "tts-max-output-duration", "tts-segment-tokens",
    ] {
        #expect(html.contains("id=\"\(id)\""))
    }
    #expect(html.contains("apiFetch('/admin/api/audio/execution-profile')"))
    #expect(html.contains("const defaults = profile.defaults;"))
    #expect(html.contains("const constraints = profile.constraints;"))
    #expect(html.contains("const sampleRate = Number(profile.output_frames_per_second);"))
    #expect(html.contains("audio_execution: {"))
    #expect(html.contains("max_output_frames: maxOutputFrames"))
    #expect(html.contains("&& window.webkit.messageHandlers.saveModelParams;"))
    #expect(html.contains("handler.postMessage(JSON.stringify(params));"))
    #expect(!html.contains(#"id="tts-queue-timeout" value="60""#))
    #expect(!html.contains(#"id="tts-segment-tokens" value="120""#))

    for key in [
        "tts_execution_policy", "tts_queue_timeout", "tts_first_audio_timeout",
        "tts_execution_timeout", "tts_slow_consumer_timeout",
        "tts_max_output_duration", "tts_segment_tokens", "tts_execution_invalid",
    ] {
        #expect(
            html.components(separatedBy: "\(key):").count - 1 == 5,
            "\(key) must be present in all five locale dictionaries"
        )
    }
}

@Test func dashboardExposesCrossRequestPromptLookupControlsAndClearAction() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"id="modal-prompt-lookup-enabled""#))
    #expect(html.contains(#"id="modal-prompt-lookup-cross-request""#))
    #expect(html.contains(#"onclick="clearSharedPromptLookup()""#))
    #expect(html.contains(#"path === '/admin/api/prompt-lookup/clear'"#))
    #expect(html.contains("cross_request_prompt_lookup"))
    #expect(html.contains("prompt_lookup_cleared"))
}

@Test func dashboardPromptLookupControlsUseLocalizedAccessibleHelp() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"class="prompt-lookup-label""#))
    #expect(html.contains("font-weight: 400;"))
    #expect(html.contains(#"data-i18n="prompt_lookup_acceleration_help""#))
    #expect(html.contains(#"data-i18n="prompt_lookup_cross_request_help""#))
    #expect(html.contains(#"data-i18n-aria-label="prompt_lookup_acceleration_help_label""#))
    #expect(html.contains(#"data-i18n-aria-label="prompt_lookup_cross_request_help_label""#))
    #expect(html.contains("document.querySelectorAll('[data-i18n-aria-label]')"))
    #expect(html.contains("trigger.addEventListener('mouseenter', showTooltip)"))
    #expect(html.contains("trigger.addEventListener('focus', showTooltip)"))
    #expect(html.contains("trigger.addEventListener('click', showTooltip)"))

    let localizedKeys = [
        "prompt_lookup_acceleration_help_label",
        "prompt_lookup_acceleration_help",
        "prompt_lookup_cross_request_help_label",
        "prompt_lookup_cross_request_help",
        "prompt_lookup_clear_failed",
    ]
    for key in localizedKeys {
        #expect(
            html.components(separatedBy: "\(key):").count - 1 == 5,
            "\(key) must be present in all five locale dictionaries"
        )
    }

    for localizedLabel in [
        "Repeated-Text Acceleration",
        "重复文本加速",
        "重複文字加速",
        "繰り返しテキストの高速化",
        "반복 텍스트 가속",
        "Reuse Across Requests",
        "跨请求复用",
        "跨請求重用",
        "リクエスト間で再利用",
        "요청 간 재사용",
    ] {
        #expect(html.contains(localizedLabel), "Missing localized label: \(localizedLabel)")
    }

    for localizedDependency in [
        "Requires Repeated-Text Acceleration to be enabled.",
        "需先启用“重复文本加速”。",
        "需先啟用「重複文字加速」。",
        "先に「繰り返しテキストの高速化」を有効にする必要があります。",
        "먼저 ‘반복 텍스트 가속’을 활성화해야 합니다.",
    ] {
        #expect(
            html.contains(localizedDependency),
            "Missing localized PromptLookup dependency: \(localizedDependency)"
        )
    }

    #expect(!html.contains("PromptLookup Acceleration"))
    #expect(!html.contains("在 App 请求之间复用已完成的历史"))
}

@Test func dashboardMtpControlUsesLocalizedAccessibleHelpAndKeepsFailureStatusVisible() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"data-i18n-aria-label="mtp_help_label""#))
    #expect(html.contains(#"data-i18n="mtp_help_title""#))
    #expect(html.contains(#"data-i18n="mtp_help_body""#))
    #expect(html.contains(#"data-i18n="mtp_help_requirement""#))
    #expect(html.contains(#"data-i18n="mtp_help_draft_tokens""#))
    #expect(html.contains(#"id="modal-mtp-help-status""#))
    #expect(html.contains("status.hidden = hasCandidates;"))
    #expect(html.contains("status.dataset.i18n = statusKey;"))
    #expect(html.contains("helpStatus.dataset.i18n = helpStatusKey;"))

    let localizedKeys = [
        "mtp_help_label",
        "mtp_help_title",
        "mtp_help_body",
        "mtp_help_requirement",
        "mtp_help_draft_tokens",
        "mtp_help_status_available",
        "mtp_help_status_incompatible",
        "mtp_help_status_unavailable",
    ]
    for key in localizedKeys {
        #expect(
            html.components(separatedBy: "\(key):").count - 1 == 5,
            "\(key) must be present in all five locale dictionaries"
        )
    }
}

@Test func dashboardOnboardingOffersAVisiblePersistentLanguageSelector() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    #expect(html.contains(#"class="onboarding-language""#))
    #expect(
        html.contains(
            #"class="visually-hidden" for="onboarding-lang-select" data-i18n="interface_language""#
        )
    )
    #expect(html.contains(#"id="onboarding-lang-select""#))
    #expect(html.contains(#"<option value="en">English</option>"#))
    #expect(html.contains(#"<option value="zh-Hans">简体中文</option>"#))
    #expect(html.contains(#"<option value="zh-Hant">繁體中文</option>"#))
    #expect(html.contains(#"<option value="ja">日本語</option>"#))
    #expect(html.contains(#"<option value="ko">한국어</option>"#))
    #expect(html.contains("['lang-select', 'onboarding-lang-select'].forEach"))
    #expect(html.contains("selectInterfaceLanguage(this.value);"))
    #expect(html.contains("window.webkit.messageHandlers.setLanguage.postMessage(value);"))
    #expect(html.contains(".visually-hidden {"))
    #expect(html.contains(".onboarding-language {\n    position: absolute;"))
    #expect(html.contains("gap: 6px;"))
    #expect(html.contains(".onboarding-language select:focus-visible {"))
}

@Test func dashboardConfigurationRecoveryCodesAreLocalizedWithoutNewVisibleUI() throws {
    let html = try String(
        contentsOfFile: "Sources/IronMLXAppCore/Resources/dashboard2.html",
        encoding: .utf8
    )

    for key in [
        "err_configuration_recovery_required",
        "err_configuration_migration_failed",
        "err_configuration_version_unsupported",
        "err_configuration_lkg_unavailable",
    ] {
        #expect(
            html.components(separatedBy: "\(key):").count - 1 == 5,
            "\(key) must be present in all five locale dictionaries"
        )
    }
    #expect(html.contains("function onModelParamsSaved(jsonStr)"))
    #expect(html.contains("showToast(localizeErrorResult(result), 'warn')"))
    #expect(!html.contains("id=\"configuration-schema"))
    #expect(!html.contains("id=\"configuration-lkg"))
}

private func dashboardBridgeNotificationModelRoot(repoID: String) throws -> URL {
    try dashboardBridgeNotificationModelRoot(repoID: repoID, configJSON: "{}")
}

private func dashboardBridgeNotificationModelRoot(repoID: String, configJSON: String) throws -> URL {
    let root = FileManager.default.temporaryDirectory
        .appendingPathComponent("ironmlx-dashboard-bridge-notification-\(UUID().uuidString)", isDirectory: true)
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: repoID,
        files: [
            "config.json": Data(configJSON.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    return root
}

private func decodedJavaScriptStringArgument(from script: String, functionName: String) throws -> String {
    let prefix = "\(functionName)("
    guard let call = script.range(of: prefix), script.hasSuffix(")") else {
        throw CocoaError(.coderInvalidValue)
    }
    let literal = String(script[call.upperBound...].dropLast())
    return try JSONDecoder().decode(String.self, from: Data(literal.utf8))
}

private let dashboardDFlash2TargetConfig = """
{
  "model_type": "qwen3_5",
  "quantization": {
    "mode": "affine",
    "bits": 4,
    "group_size": 64
  },
  "text_config": {
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 64,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 0.000001,
    "rope_parameters": {
      "rope_type": "default",
      "rope_theta": 10000000
    }
  }
}
"""

private let dashboardDFlash2DraftConfig = """
{
  "architectures": ["DFlash2DraftModel"],
  "model_type": "qwen3",
  "dtype": "bfloat16",
  "hidden_act": "silu",
  "attention_bias": false,
  "is_causal": false,
  "hidden_size": 5120,
  "intermediate_size": 17408,
  "vocab_size": 248320,
  "max_position_embeddings": 262144,
  "head_dim": 128,
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 64,
  "rms_norm_eps": 0.000001,
  "rope_parameters": {
    "rope_type": "default",
    "rope_theta": 10000000
  },
  "sliding_window": 2048,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "mask_token_id": 248070,
    "selector_rank": 256,
    "selector_top_k": 16,
    "target_layer_ids": [5, 19, 33, 47, 61]
  }
}
"""

private func dashboardDFlash2ModelRoot(targetID: String, draftID: String) throws -> URL {
    let root = FileManager.default.temporaryDirectory
        .appendingPathComponent("ironmlx-dashboard-dflash2-state-\(UUID().uuidString)", isDirectory: true)
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: targetID,
        files: [
            "config.json": Data(dashboardDFlash2TargetConfig.utf8),
            "model.safetensors": Data("target-weights".utf8),
        ]
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: draftID,
        files: [
            "config.json": Data(dashboardDFlash2DraftConfig.utf8),
            "model.safetensors": Data("draft-weights".utf8),
        ]
    )
    return root
}

private func dashboardModel(from script: String, id: String) throws -> [String: Any] {
    let payload = try decodedJavaScriptStringArgument(
        from: script,
        functionName: "onLocalModelsScanned"
    )
    let data = try #require(payload.data(using: .utf8))
    let models = try #require(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
    return try #require(models.first(where: { $0["id"] as? String == id }))
}

func dashboardDFlash2HealthSnapshot(modelID: String) -> HealthzSnapshot {
    HealthzSnapshot(
        status: "healthy",
        uptimeSecs: 10,
        model: .init(name: modelID, maxPositionEmbeddings: 262_144),
        scheduler: .init(
            bMax: 4,
            bActive: 0,
            bQueued: 0,
            queueMax: 32,
            admissionQueueFullCount: 0,
            memoryBudgetExceededCount: 0
        ),
        memory: .init(
            totalRamBytes: 1,
            freeRamBytes: 1,
            kvCacheActiveBytes: 0,
            kvCacheSoftLimitBytes: 0,
            kvCacheLogicalCapTokens: 262_144,
            kvCacheResidentCapTokens: 262_144,
            kvCacheBudgetPolicy: "automatic",
            mlxTotalBytes: 1,
            mlxMaxRecommendedBytes: 1,
            mlxActiveBytes: 0,
            mlxCacheBytes: 0,
            mlxPeakBytes: 0,
            mlxMemoryLimitBytes: 1
        ),
        dflash2: HealthzSnapshot.DFlash2Info(
            enabled: true,
            blockSize: 4,
            draftQuantizationBits: 4,
            requests: 1,
            windows: 1,
            draftedTokens: 4,
            acceptedDraftTokens: 3,
            rollbackCount: 0,
            tensorBatchWindows: 1,
            tensorBatchDivergentSplits: 0,
            tensorBatchGroupsCreated: 1,
            tensorBatchWidthLimit: 4,
            tensorBatchMaxWidth: 1,
            sampledRequests: 0,
            exactSamplingWindows: 0,
            exactAcceptanceDraws: 0,
            exactResidualCorrections: 0,
            exactBonusSamples: 0,
            samplingUs: 0,
            latestGenerationTPS: 1,
            latestAcceptanceRate: 0.75,
            peakMemoryBytes: 1,
            prefixCacheEnabled: false,
            prefixCacheMaxBytes: nil,
            prefixCacheEntries: 0,
            prefixCacheBytes: 0,
            prefixCacheHits: 0,
            prefixCacheMisses: 0,
            prefixCacheSaves: 0,
            prefixCacheEvictions: 0,
            prefixCacheHitTokens: 0,
            runtimeUsage: BackendModelRuntimeUsage()
        ),
        activeKvOffload: .init(
            enabled: false,
            status: "disabled",
            active: false,
            degraded: false,
            mode: "disabled",
            storageDir: nil,
            residentPages: 0,
            offloadedPages: 0,
            loadingPages: 0,
            dirtyPages: 0,
            parkedRequests: 0,
            offloadedBytes: 0,
            swapOutCount: 0,
            swapInCount: 0,
            swapErrorCount: 0,
            lastSwapOutUs: 0,
            lastSwapInUs: 0,
            supportedCacheKinds: [],
            notApplicableCacheKinds: []
        ),
        deviceName: "Apple Test",
        version: "test"
    )
}

private enum DashboardModelStatusClientTestError: Error {
    case adminRouteUnavailable
}

private actor SuspendedDashboardModelStatusClient: DashboardModelStatusFetching {
    private var fetchStarted = false
    private var startWaiters: [CheckedContinuation<Void, Never>] = []
    private var fetchContinuation: CheckedContinuation<[BackendLoadedModelInfo], Never>?

    func fetchLoadedModels() async throws -> [BackendLoadedModelInfo] {
        fetchStarted = true
        startWaiters.forEach { $0.resume() }
        startWaiters.removeAll()
        return await withCheckedContinuation { fetchContinuation = $0 }
    }

    func fetchHealthz() async throws -> HealthzSnapshot {
        throw DashboardModelStatusClientTestError.adminRouteUnavailable
    }

    func waitUntilFetchStarted() async {
        guard !fetchStarted else {
            return
        }
        await withCheckedContinuation { startWaiters.append($0) }
    }

    func finishLoadedModelFetch(with models: [BackendLoadedModelInfo]) {
        fetchContinuation?.resume(returning: models)
        fetchContinuation = nil
    }
}

private struct DFlash2HealthDashboardModelStatusClient: DashboardModelStatusFetching {
    let health: HealthzSnapshot

    func fetchLoadedModels() async throws -> [BackendLoadedModelInfo] {
        throw DashboardModelStatusClientTestError.adminRouteUnavailable
    }

    func fetchHealthz() async throws -> HealthzSnapshot {
        health
    }
}

private final class DashboardTestMessage: WKScriptMessage {
    private let testName: String
    private let testBody: Any

    init(name: String, body: Any) {
        testName = name
        testBody = body
        super.init()
    }

    override var name: String { testName }
    override var body: Any { testBody }
}

@MainActor
private final class CapturingDashboardWebView: WKWebView {
    private struct ScriptWaiter {
        let needle: String
        let continuation: CheckedContinuation<String?, Never>
        let timeoutTask: Task<Void, Never>
    }

    private var scripts: [String] = []
    private var scriptWaiters: [UUID: ScriptWaiter] = [:]

    override func evaluateJavaScript(
        _ javaScriptString: String,
        completionHandler: (@MainActor @Sendable (Any?, (any Error)?) -> Void)? = nil
    ) {
        scripts.append(javaScriptString)
        let matchingWaiterIDs = scriptWaiters.compactMap { id, waiter in
            javaScriptString.contains(waiter.needle) ? id : nil
        }
        for id in matchingWaiterIDs {
            resolveScriptWaiter(id: id, script: javaScriptString)
        }
        completionHandler?(nil, nil)
    }

    func waitForScript(containing needle: String, timeoutSeconds: TimeInterval = 5) async -> Bool {
        await script(containing: needle, timeoutSeconds: timeoutSeconds) != nil
    }

    func script(containing needle: String, timeoutSeconds: TimeInterval = 5) async -> String? {
        if let script = scripts.first(where: { $0.contains(needle) }) {
            return script
        }

        let waiterID = UUID()
        return await withCheckedContinuation { continuation in
            let timeoutNanoseconds = UInt64(max(0, timeoutSeconds) * 1_000_000_000)
            let timeoutTask = Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: timeoutNanoseconds)
                guard !Task.isCancelled else { return }
                self?.resolveScriptWaiter(id: waiterID, script: nil)
            }
            scriptWaiters[waiterID] = ScriptWaiter(
                needle: needle,
                continuation: continuation,
                timeoutTask: timeoutTask
            )
        }
    }

    private func resolveScriptWaiter(id: UUID, script: String?) {
        guard let waiter = scriptWaiters.removeValue(forKey: id) else { return }
        waiter.timeoutTask.cancel()
        waiter.continuation.resume(returning: script)
    }
}

@MainActor
@Test(arguments: [BackendProcessState.starting, .recovering])
func dashboardPreservesPinnedIntentWhileBackendRestores(state: BackendProcessState) async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: "z-lab/test-draft")
    defer { try? FileManager.default.removeItem(at: root) }
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(port: 1, defaultModel: targetID, loadedModels: [targetID], pinnedModels: [targetID]))
    let client = EmptyDashboardModelStatusClient()
    let backend = TestRuntimeBackend(state: state, isRunning: true)
    let webView = CapturingDashboardWebView()
    let notifications = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView, configStore: configStore, backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("params.json")),
        notificationCenter: notifications, modelStatusClientFactory: { _, _ in client }
    )
    notifications.post(name: .ironMLXLoadedModelsDidChange, object: nil)
    let script = try #require(await webView.script(containing: "onLocalModelsScanned"))
    let model = try dashboardModel(from: script, id: targetID)
    #expect(model["pinned"] as? Bool == true)
    #expect(configStore.load().pinnedModelReferences == [targetID])
    #expect(configStore.load().restoredModelReferences == [targetID])
    #expect(await client.fetches == 0)
    #expect(!backend.calls.contains(where: { $0.hasPrefix("confirm:") }))
    withExtendedLifetime(bridge) {}
}

@MainActor
@Test(arguments: [false, true])
func dashboardRejectsModelQueryAcrossBackendRestart(restartFinished: Bool) async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: "z-lab/test-draft")
    defer { try? FileManager.default.removeItem(at: root) }
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(port: 1, defaultModel: targetID, loadedModels: [targetID], pinnedModels: [targetID]))
    let client = SuspendedDashboardModelStatusClient()
    let backend = TestRuntimeBackend(state: .running, isRunning: true)
    let webView = CapturingDashboardWebView()
    let notifications = NotificationCenter()
    let bridge = DashboardBridge(
        webView: webView, configStore: configStore, backend: backend,
        scanner: LocalModelScanner(rootURL: root),
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("params.json")),
        notificationCenter: notifications, modelStatusClientFactory: { _, _ in client }
    )
    notifications.post(name: .ironMLXLoadedModelsDidChange, object: nil)
    await client.waitUntilFetchStarted()
    backend.currentLaunchID = UUID()
    backend.state = restartFinished ? .running : .recovering
    await client.finishLoadedModelFetch(with: [])
    _ = try #require(await webView.script(containing: "onLocalModelsScanned"))
    #expect(configStore.load().pinnedModelReferences == [targetID])
    #expect(configStore.load().restoredModelReferences == [targetID])
    #expect(!backend.calls.contains(where: { $0.hasPrefix("confirm:") }))
    withExtendedLifetime(bridge) {}
}

/// A DFlash2-loaded target shows the pin and toggles it through the real
/// dashboard. The DFlash2 server has no model-management API, so the pin is
/// App state only: it must be recorded without any backend pin request (the
/// configured port is unreachable) and refresh the recovery snapshot.
@MainActor
@Test func dashboardPinsDFlash2LoadedTargetWithoutBackendPinRoute() async throws {
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let root = try dashboardDFlash2ModelRoot(targetID: targetID, draftID: draftID)
    defer { try? FileManager.default.removeItem(at: root) }
    let configStore = AppConfigStore(url: root.appendingPathComponent("app_config.json"))
    configStore.save(AppConfig(port: 1, defaultModel: targetID, loadedModels: [targetID]))
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(ModelParameters(modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID))
    let backend = TestRuntimeBackend(state: .running, isRunning: true)
    let web = WKWebView()
    let notifications = NotificationCenter()
    let bridge = DashboardBridge(
        webView: web, configStore: configStore, backend: backend,
        scanner: LocalModelScanner(rootURL: root), parameterStore: parameterStore,
        notificationCenter: notifications, modelStatusClientFactory: { _, _ in EmptyDashboardModelStatusClient() }
    )
    web.configuration.userContentController.add(bridge, name: "fetchAPIPost")
    defer { web.configuration.userContentController.removeScriptMessageHandler(forName: "fetchAPIPost") }
    let html = try #require(IronMLXAppResourceResolver.url(forResource: "dashboard2", withExtension: "html"))
    web.loadHTMLString(try String(contentsOf: html, encoding: .utf8), baseURL: html.deletingLastPathComponent())
    for _ in 0..<100 {
        if (try? await web.evaluateJavaScript("typeof togglePin === 'function'")) as? Bool == true { break }
        try await Task.sleep(for: .milliseconds(50))
    }
    let selector = "document.querySelector('.ds-model-row [data-model-pin][data-model=\"\(targetID)\"]')"
    func pinButton() async throws -> [String: Any]? {
        try await web.evaluateJavaScript("""
            (() => { const b = \(selector); return b ? {pinned: b.classList.contains('pinned'),
              dflash2: b.dataset.dflash2 || '', tooltip: b.dataset.modelTooltip || ''} : null; })()
            """) as? [String: Any]
    }
    notifications.post(name: .ironMLXLoadedModelsDidChange, object: nil)
    var button: [String: Any]?
    for _ in 0..<100 {
        button = try await pinButton()
        if button != nil { break }
        try await Task.sleep(for: .milliseconds(50))
    }
    #expect(button?["pinned"] as? Bool == false)
    #expect(button?["dflash2"] as? String == "1")
    #expect((button?["tooltip"] as? String)?.contains("DFlash2") == true)

    for pinned in [true, false] {
        _ = try await web.evaluateJavaScript("togglePin('\(targetID)', \(selector))")
        for _ in 0..<100 {
            if (try await pinButton())?["pinned"] as? Bool == pinned { break }
            try await Task.sleep(for: .milliseconds(50))
        }
        #expect((try await pinButton())?["pinned"] as? Bool == pinned)
        #expect(configStore.load().pinnedModelReferences == (pinned ? [targetID] : []))
        #expect(configStore.load().restoredModelReferences == [targetID])
    }
    #expect(backend.calls.filter { $0 == "refreshConfirmedSnapshot" }.count >= 2)
    withExtendedLifetime(bridge) {}
}

private actor OrdinaryDashboardModelStatusClient: DashboardModelStatusFetching {
    private let modelID: String
    init(modelID: String) {
        self.modelID = modelID
    }
    func fetchLoadedModels() async throws -> [BackendLoadedModelInfo] {
        [BackendLoadedModelInfo(
            id: modelID,
            model: modelID,
            path: "/models/\(modelID)",
            architecture: "qwen3_5",
            isDefault: true,
            maxPositionEmbeddings: 262_144
        )]
    }
    func fetchHealthz() async throws -> HealthzSnapshot {
        throw DashboardModelStatusClientTestError.adminRouteUnavailable
    }
}

private actor EmptyDashboardModelStatusClient: DashboardModelStatusFetching {
    private(set) var fetches = 0
    func fetchLoadedModels() async throws -> [BackendLoadedModelInfo] {
        fetches += 1
        return []
    }
    func fetchHealthz() async throws -> HealthzSnapshot {
        throw DashboardModelStatusClientTestError.adminRouteUnavailable
    }
}

@MainActor
@Test func dashboardCanReturnToAnAutomaticSSDQuota() throws {
    let manual = try DashboardBridge.config(applyingSettingsJSON: #"{"cold_cache_auto":false,"cold_cache":22}"#, to: AppConfig())
    #expect(manual.coldCache == 22)
    let preserved = try DashboardBridge.config(applyingSettingsJSON: "{}", to: manual)
    #expect(preserved.coldCache == 22)
    let auto = try DashboardBridge.config(applyingSettingsJSON: #"{"cold_cache_auto":true}"#, to: manual)
    #expect(auto.coldCache == nil)
}
