import Foundation
import Testing

@testable import IronMLXAppCore

@Test @MainActor func restartDefaultModelRegistersUnloadedDefaultWithoutLoading() async throws {
    let (root, snapshot) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let loader = FakeRestartModelLoader()
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )

    let recoverySnapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(port: 9068, defaultModel: "mlx-community/Tiny-4bit"),
        scanner: scanner,
        parameterStore: parameterStore
    )
    let result = await coordinator.restore(recoverySnapshot)

    #expect(result.success)
    #expect(!result.modelLoaded)
    #expect(result.model == "mlx-community/Tiny-4bit")
    #expect(result.loadedModels == [])
    let loaderCalls = await loader.calls
    #expect(loaderCalls == [
        "register:mlx-community/Tiny-4bit:\(snapshot.path):true:nil:false:nil:nil",
    ], "\(loaderCalls)")
}

@Test @MainActor func restartRecognizesExclusiveDFlash2ActorWithoutAdminModelCalls() async throws {
    let root = try restartTemporaryDirectory()
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2"
    let target = try writeVerifiedTestSnapshot(
        root: root,
        repoID: targetID,
        files: [
            "config.json": Data(dflash2RestartTargetConfig.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let draft = try writeVerifiedTestSnapshot(
        root: root,
        repoID: draftID,
        files: [
            "config.json": Data(dflash2RestartDraftConfig.utf8),
            "model.safetensors": Data("weights".utf8),
        ],
        commitSHA: String(repeating: "b", count: 40)
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(
        ModelParameters(
            modelID: targetID,
            maxTokens: "65536",
            dflash2Enabled: true,
            dflash2ModelID: draftID,
            dflash2DraftBits: "8",
            dflash2TensorBatchMaxWidth: "4"
        )
    )
    let resolvedAutomaticRuntime = try ModelDFlash2RuntimeResolver.runtime(
        for: targetID,
        useDFlash2: nil,
        scanner: scanner,
        parameterStore: parameterStore
    )
    let automaticRuntime = try #require(resolvedAutomaticRuntime)
    #expect(automaticRuntime.checkpointBlockSize == 8)
    #expect(automaticRuntime.blockSize == 8)

    try parameterStore.save(
        ModelParameters(
            modelID: targetID,
            maxTokens: "65536",
            dflash2Enabled: true,
            dflash2ModelID: draftID,
            dflash2BlockSize: "6",
            dflash2DraftBits: "8",
            dflash2TensorBatchMaxWidth: "4"
        )
    )
    let config = AppConfig(
        port: 9068,
        defaultModel: targetID,
        loadedModels: [targetID]
    )
    let resolvedDFlash2Runtime = try ModelDFlash2RuntimeResolver.runtime(
        for: targetID,
        useDFlash2: nil,
        scanner: scanner,
        parameterStore: parameterStore
    )
    let dflash2Runtime = try #require(resolvedDFlash2Runtime)
    #expect(dflash2Runtime.checkpointBlockSize == 8)
    // A block size saved by an earlier App is ignored: the draft decides.
    #expect(dflash2Runtime.blockSize == 8)
    #expect(dflash2Runtime.maxCacheCap == 65_536)
    let snapshot = BackendRecoverySnapshot.capture(
        config: config,
        scanner: scanner,
        parameterStore: parameterStore
    )
    let recoveredModel = try #require(snapshot.models.first)
    #expect(recoveredModel.modelDir == target.path)
    #expect(recoveredModel.dflash2ModelDir == draft.path)
    #expect(recoveredModel.dflash2BlockSize == 8)
    #expect(recoveredModel.dflash2DraftBits == 8)
    #expect(recoveredModel.dflash2TensorBatchMaxWidth == 4)

    // The launch and the readiness timeout read the same state: a saved setting on
    // a model that is not loaded starts the ordinary daemon, which opens HTTP at once.
    let launched = try BackendProcessManager.launchDFlash2Runtime(
        config: config,
        scanner: scanner,
        parameterStore: parameterStore
    )
    #expect(launched?.draftModelDir == draft.path)
    let settingOnly = AppConfig(port: 9068, defaultModel: targetID, loadedModels: [])
    #expect(try BackendProcessManager.launchDFlash2Runtime(
        config: settingOnly,
        scanner: scanner,
        parameterStore: parameterStore
    ) == nil)
    #expect(BackendRecoverySnapshot.capture(
        config: settingOnly,
        scanner: scanner,
        parameterStore: parameterStore
    ).models.isEmpty)
    // A default elsewhere neither stops the loaded target from launching the
    // fixed actor nor shortens its readiness budget.
    let defaultElsewhere = AppConfig(
        port: 9068,
        defaultModel: "mlx-community/Other-4bit",
        loadedModels: [targetID]
    )
    #expect(try BackendProcessManager.launchDFlash2Runtime(
        config: defaultElsewhere,
        scanner: scanner,
        parameterStore: parameterStore
    )?.draftModelDir == draft.path)
    let elsewhereSnapshot = BackendRecoverySnapshot.capture(
        config: defaultElsewhere,
        scanner: scanner,
        parameterStore: parameterStore
    )
    #expect(elsewhereSnapshot.models.first?.dflash2ModelDir == draft.path)
    #expect(BackendRecoveryPolicy().readinessTimeout == 300)

    let loader = FakeRestartModelLoader()
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )
    let result = await coordinator.restore(snapshot)

    #expect(result.success)
    #expect(result.status == "dflash2_model_loaded")
    #expect(result.loadedModels == [targetID])
    #expect(await loader.calls.isEmpty)
}

@Test func dflash2RuntimeCapsBlockSizeAtQ8AndIgnoresASavedBlockSize() throws {
    let root = try restartTemporaryDirectory()
    let targetID = "mlx-community/Qwen3.8-27B-4bit"
    let draftID = "z-lab/Qwen3.8-27B-DFlash2-b32"
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: targetID,
        files: [
            "config.json": Data(dflash2RestartTargetConfig.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: draftID,
        files: [
            "config.json": Data(
                dflash2RestartDraftConfig
                    .replacingOccurrences(of: #""block_size": 8"#, with: #""block_size": 32"#)
                    .utf8
            ),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))

    try parameterStore.save(ModelParameters(
        modelID: targetID,
        dflash2Enabled: true,
        dflash2ModelID: draftID
    ))
    let resolvedAutomatic = try ModelDFlash2RuntimeResolver.runtime(
        for: targetID,
        useDFlash2: nil,
        scanner: scanner,
        parameterStore: parameterStore
    )
    let automatic = try #require(resolvedAutomatic)
    #expect(automatic.checkpointBlockSize == 32)
    #expect(automatic.blockSize == 8)

    // Values an earlier App could save: a wider opt-in lane and the narrow
    // block that failed the M5 profile's fixed budget at startup.
    for saved in ["16", "4"] {
        try parameterStore.save(ModelParameters(
            modelID: targetID,
            dflash2Enabled: true,
            dflash2ModelID: draftID,
            dflash2BlockSize: saved
        ))
        let resolvedSaved = try ModelDFlash2RuntimeResolver.runtime(
            for: targetID,
            useDFlash2: nil,
            scanner: scanner,
            parameterStore: parameterStore
        )
        let runtime = try #require(resolvedSaved)
        #expect(runtime.checkpointBlockSize == 32)
        #expect(runtime.blockSize == 8, "saved block size \(saved) must be ignored")
    }
}

@Test @MainActor func restartDefaultModelReportsLoadFailure() async throws {
    let (root, _) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let loader = FakeRestartModelLoader(
        loadError: BackendAPIError.serverResponse(
            statusCode: 400,
            body: #"{"success":false,"status":"error","error":"memory budget exceeded"}"#
        )
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )

    let recoverySnapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(
            port: 9068,
            defaultModel: "mlx-community/Tiny-4bit",
            loadedModels: ["mlx-community/Tiny-4bit"]
        ),
        scanner: scanner,
        parameterStore: parameterStore
    )
    let result = await coordinator.restore(recoverySnapshot)

    #expect(!result.success)
    #expect(!result.modelLoaded)
    #expect(result.model == "mlx-community/Tiny-4bit")
    #expect(result.error == "memory budget exceeded")
    #expect(result.failedModels == ["mlx-community/Tiny-4bit"])
    #expect(await loader.calls.count == 2)
}

@Test @MainActor func restartDefaultModelPreservesBackendErrorCode() async throws {
    let (root, _) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let loader = FakeRestartModelLoader(
        loadError: BackendAPIError.serverResponse(
            statusCode: 503,
            body: #"{"success":false,"status":"error","code":"max_loaded_models_reached","error":"Maximum concurrent loaded models reached. Unload an unused loaded model before loading another model."}"#
        )
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )

    let recoverySnapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(
            port: 9068,
            defaultModel: "mlx-community/Tiny-4bit",
            loadedModels: ["mlx-community/Tiny-4bit"]
        ),
        scanner: scanner,
        parameterStore: parameterStore
    )
    let result = await coordinator.restore(recoverySnapshot)

    #expect(result.errorCode == "max_loaded_models_reached")
    #expect(result.error == "Maximum concurrent loaded models reached. Unload an unused loaded model before loading another model.")
    #expect(result.failures.count == 1)
    #expect(result.failures.first?.stage == .loading)
    #expect(result.failures.first?.retryable == false)
    #expect(result.failures.first?.action == .unloadOtherModels)
}

@Test @MainActor func restoreReportsUserCancelledModelsSeparately() async throws {
    let (root, _) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let loader = FakeRestartModelLoader(
        loadError: ModelLoadCancelledError(code: ModelLoadCancelledError.loadCancelledCode)
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )

    let result = await coordinator.restore(BackendRecoverySnapshot.capture(
        config: AppConfig(
            port: 9068,
            defaultModel: "mlx-community/Tiny-4bit",
            loadedModels: ["mlx-community/Tiny-4bit"]
        ),
        scanner: scanner,
        parameterStore: parameterStore
    ))

    #expect(result.success)
    #expect(result.loadedModels.isEmpty)
    #expect(result.failedModels.isEmpty)
    #expect(result.cancelledModels == ["mlx-community/Tiny-4bit"])
}

@Test func recoveryFailureClassifierMapsMemoryErrorsToUsefulActions() {
    let gpuFailure = BackendRecoveryFailureClassifier.failure(
        model: "mlx-community/Tiny-4bit",
        stage: .loading,
        error: BackendAPIError.serverResponse(
            statusCode: 503,
            body: #"{"code":"gpu_memory_insufficient","error":"Not enough GPU memory."}"#
        )
    )
    let kvFailure = BackendRecoveryFailureClassifier.failure(
        model: "mlx-community/Tiny-4bit",
        stage: .loading,
        error: BackendAPIError.serverResponse(
            statusCode: 400,
            body: #"{"code":"kv_memory_budget_exceeded","error":"KV cache budget exceeded."}"#
        )
    )

    #expect(gpuFailure.retryable)
    #expect(gpuFailure.action == .unloadOtherModels)
    #expect(gpuFailure.reason == .memoryInsufficient)
    #expect(!kvFailure.retryable)
    #expect(kvFailure.action == .reviewRuntimeSettings)
    #expect(kvFailure.reason == .memoryInsufficient)
}

@Test func recoveryFailureClassifierReadsTrackedLoadFailures() {
    // App restores load through the backend registry, which reports the
    // failure code instead of an admin error body.
    let failure = BackendRecoveryFailureClassifier.failure(
        model: "mlx-community/Tiny-4bit",
        stage: .loading,
        error: ModelLoadFailedError(
            message: "Maximum concurrent loaded models reached.",
            code: "max_loaded_models_reached"
        )
    )

    #expect(failure.code == "max_loaded_models_reached")
    #expect(failure.message == "Maximum concurrent loaded models reached.")
    #expect(failure.action == .unloadOtherModels)
    #expect(!failure.retryable)
    #expect(failure.reason == .modelLimitReached)
}

@Test func recoveryFailureClassifierExposesStableUserFacingReasonCategories() {
    let cases: [(String, BackendRecoveryFailureReason)] = [
        ("max_loaded_models_reached", .modelLimitReached),
        ("model_file_missing", .modelFilesMissing),
        ("model_snapshot_corrupt", .modelSnapshotInvalid),
        ("unsupported_quantization", .incompatibleConfiguration),
        ("unknown_backend_error", .unknownModelLoadFailure),
    ]

    for (code, expected) in cases {
        let failure = BackendRecoveryFailureClassifier.failure(
            model: "mlx-community/Tiny-4bit",
            stage: .loading,
            error: BackendAPIError.serverResponse(
                statusCode: 400,
                body: "{\"code\":\"\(code)\",\"error\":\"structured failure\"}"
            )
        )
        #expect(failure.reason == expected)
    }
}

@Test @MainActor func restartDefaultModelRestoresMultipleLoadedModels() async throws {
    let (root, firstSnapshot) = try restartModelRoot(repoID: "mlx-community/First-4bit")
    let (_, secondSnapshot) = try restartModelRoot(repoID: "mlx-community/Second-4bit", root: root)
    let loader = FakeRestartModelLoader()
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )

    let recoverySnapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(
            port: 9068,
            defaultModel: "mlx-community/Second-4bit",
            loadedModels: [
                "mlx-community/First-4bit",
                "mlx-community/Second-4bit",
            ]
        ),
        scanner: scanner,
        parameterStore: parameterStore
    )
    let result = await coordinator.restore(recoverySnapshot)

    #expect(result.success)
    #expect(result.modelLoaded)
    #expect(result.model == "mlx-community/Second-4bit")
    #expect(result.loadedModels == [
        "mlx-community/Second-4bit",
        "mlx-community/First-4bit",
    ])
    let loaderCalls = await loader.calls
    #expect(loaderCalls == [
        "register:mlx-community/First-4bit:\(firstSnapshot.path):false:nil:false:nil:nil",
        "register:mlx-community/Second-4bit:\(secondSnapshot.path):true:nil:false:nil:nil",
        "load:mlx-community/Second-4bit:\(secondSnapshot.path):true:nil:false:nil:nil",
        "load:mlx-community/First-4bit:\(firstSnapshot.path):false:nil:false:nil:nil",
    ], "\(loaderCalls)")
}

@Test(arguments: ["asr", "embedding"], [false, true]) @MainActor
func restartNeverPromotesAudioOrEmbeddingToGenerationDefault(runtimeKind: String, withGeneration: Bool) async throws {
    let model = "mlx-community/Audio-8bit"
    let (root, path) = try restartModelRoot(repoID: model)
    defer { try? FileManager.default.removeItem(at: root) }
    let generation = "mlx-community/Text-4bit"
    if withGeneration { _ = try restartModelRoot(repoID: generation, root: root) }
    let loader = FakeRestartModelLoader()
    let scanner = LocalModelScanner(rootURL: root)
    let store = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(scanner: scanner, parameterStore: store, clientFactory: { _, _ in loader })
    var snapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(port: 9068, loadedModels: withGeneration ? [model, generation] : [model]),
        scanner: scanner, parameterStore: store
    )
    snapshot.models[0].capabilities = BackendModelCapabilities(
        runtimeKind: runtimeKind, supportsStreaming: true, supportsVision: false,
        supportsAudio: runtimeKind == "asr", supportsMtp: false, supportsPromptLookup: false,
        supportsSpeculativeDecoding: false, supportsKvCache: false, supportedSamplingParameters: []
    )
    for invalidDefault in [false, true] {
        snapshot.models[0].isDefault = invalidDefault
        let result = await coordinator.restore(snapshot)
        #expect(result.success)
        #expect(result.loadedModels.contains(model))
        let calls = await loader.calls
        #expect(calls.contains(where: { $0.hasPrefix("load:\(model):\(path.path):false:") }))
        #expect(!calls.contains(where: { $0.hasPrefix("load:\(model):\(path.path):true:") }))
        if withGeneration {
            #expect(calls.contains(where: { $0.hasPrefix("load:\(generation):") && $0.contains(":true:") }))
        }
    }
}

@Test @MainActor func restartDefaultModelRegistersLocalModelsWithoutLoadingWhenNoRestoredModel() async throws {
    let (root, snapshot) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let loader = FakeRestartModelLoader()
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )

    let recoverySnapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(port: 9068),
        scanner: scanner,
        parameterStore: parameterStore
    )
    let result = await coordinator.restore(recoverySnapshot)

    #expect(result.success)
    #expect(!result.modelLoaded)
    #expect(result.loadedModels.isEmpty)
    let loaderCalls = await loader.calls
    #expect(loaderCalls == [
        "register:mlx-community/Tiny-4bit:\(snapshot.path):false:nil:false:nil:nil",
    ], "\(loaderCalls)")
}

@Test @MainActor func restoreIntoDFlash2LaunchSkipsLocalModelRegistration() async throws {
    // A Dashboard switch to DFlash2 relaunches the backend as the DFlash2 server with no
    // restored models listed yet; that server has no model admin routes.
    let (root, _) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let loader = FakeRestartModelLoader()
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )
    let recoverySnapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(port: 9068),
        scanner: scanner,
        parameterStore: parameterStore
    )

    let result = await coordinator.restore(recoverySnapshot, launchID: nil, launchServesDFlash2: true)

    #expect(result.success)
    #expect(result.failures.isEmpty)
    let loaderCalls = await loader.calls
    #expect(loaderCalls.isEmpty, "\(loaderCalls)")
}

@Test @MainActor func restoreBesideDFlash2LoadsOnlyTheModelsThatRunBesideIt() async throws {
    let (root, _) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let speechID = "mlx-community/Qwen3-ASR-0.6B-8bit"
    let speech = try writeVerifiedTestSnapshot(
        root: root,
        repoID: speechID,
        files: [
            "config.json": try JSONSerialization.data(withJSONObject: asrConfig(large: false)),
            "tokenizer_config.json": Data("{}".utf8),
            "preprocessor_config.json": Data("{}".utf8),
            "vocab.json": Data("{}".utf8),
            "merges.txt": Data("#version: 0.2".utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    var snapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(
            port: 9068,
            defaultModel: "mlx-community/Target",
            loadedModels: ["mlx-community/Target", speechID, "mlx-community/Tiny-4bit"],
            pinnedModels: [speechID]
        ),
        scanner: scanner,
        parameterStore: parameterStore
    )
    snapshot.models[0].dflash2ModelDir = "/draft"

    func restore(using loader: FakeRestartModelLoader) async -> BackendRestartResult {
        await BackendRestartCoordinator(
            scanner: scanner,
            parameterStore: parameterStore,
            clientFactory: { _, _ in loader }
        ).restore(snapshot, launchID: nil, launchServesDFlash2: true)
    }

    let loader = FakeRestartModelLoader()
    let result = await restore(using: loader)
    #expect(result.success)
    #expect(result.status == "dflash2_model_loaded")
    #expect(result.model == "mlx-community/Target")
    #expect(result.loadedModels == ["mlx-community/Target", speechID])
    let calls = await loader.calls
    #expect(calls.count == 2, "\(calls)")
    #expect(calls.first?.hasPrefix("register:\(speechID):\(speech.path):false:") == true, "\(calls)")
    #expect(calls.last?.hasPrefix("load:\(speechID):\(speech.path):false:") == true, "\(calls)")

    // The target keeps running when a model beside it fails to load.
    let failed = await restore(using: FakeRestartModelLoader(loadError: URLError(.badServerResponse)))
    #expect(!failed.success)
    #expect(failed.loadedModels == ["mlx-community/Target"])
    #expect(failed.failedModels == [speechID])
}

@Test @MainActor func restartUsesFirstConfirmedModelAsDefaultWhenNoPreferenceExists() async throws {
    let (root, snapshot) = try restartModelRoot(repoID: "mlx-community/Tiny-4bit")
    let loader = FakeRestartModelLoader()
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(
        url: root.appendingPathComponent("model_params.json")
    )
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )
    let recoverySnapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(
            port: 9068,
            loadedModels: ["mlx-community/Tiny-4bit"]
        ),
        scanner: scanner,
        parameterStore: parameterStore
    )

    let result = await coordinator.restore(recoverySnapshot)

    #expect(result.success)
    #expect(result.model == "mlx-community/Tiny-4bit")
    let loaderCalls = await loader.calls
    #expect(loaderCalls == [
        "register:mlx-community/Tiny-4bit:\(snapshot.path):false:nil:false:nil:nil",
        "load:mlx-community/Tiny-4bit:\(snapshot.path):true:nil:false:nil:nil",
    ], "\(loaderCalls)")
}

@Test @MainActor
func registrationFailureForModelOutsideRecoverySnapshotDoesNotPolluteRecovery() async throws {
    let (root, _) = try restartModelRoot(repoID: "mlx-community/Default-4bit")
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/DiffusionGemma-MXFP4",
        files: [
            "config.json": Data(
                #"{"model_type":"diffusion_gemma","vision_config":{"hidden_size":1152},"quantization":{"mode":"mxfp4","bits":4,"group_size":32}}"#.utf8
            ),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let registrationError = BackendAPIError.serverResponse(
        statusCode: 400,
        body: #"{"success":false,"status":"error","code":"unknown_backend_error","error":"registration failed"}"#
    )
    let loader = FakeRestartModelLoader(
        registrationErrors: ["mlx-community/DiffusionGemma-MXFP4": registrationError]
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let coordinator = BackendRestartCoordinator(
        scanner: scanner,
        parameterStore: parameterStore,
        clientFactory: { _, _ in loader }
    )

    let result = await coordinator.restore(
        BackendRecoverySnapshot.capture(
            config: AppConfig(
                port: 9068,
                defaultModel: "mlx-community/Default-4bit"
            ),
            scanner: scanner,
            parameterStore: parameterStore
        )
    )

    #expect(result.success)
    #expect(result.failedModels.isEmpty)
    #expect(result.failures.isEmpty)
}

@Test @MainActor
func diffusionGemmaRecoverySnapshotOmitsCausalOnlySettings() throws {
    let modelID = "mlx-community/DiffusionGemma-MXFP4"
    let root = try restartTemporaryDirectory()
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: modelID,
        files: [
            "config.json": Data(
                #"{"model_type":"diffusion_gemma","vision_config":{"hidden_size":1152},"quantization":{"mode":"mxfp4","bits":4,"group_size":32}}"#.utf8
            ),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    try parameterStore.save(
        ModelParameters(
            modelID: modelID,
            maxTokens: "4096",
            temperature: "0.7",
            topP: "0.8",
            topK: "40",
            repeatPenalty: "1.1",
            mtpEnabled: true,
            promptLookupEnabled: true
        )
    )

    let snapshot = BackendRecoverySnapshot.capture(
        config: AppConfig(
            port: 9068,
            loadedModels: [modelID],
            pinnedModels: [modelID]
        ),
        scanner: scanner,
        parameterStore: parameterStore
    )
    let model = try #require(snapshot.models.first)

    #expect(model.maxCacheCap == nil)
    #expect(model.mtpModelDir == nil)
    #expect(model.promptLookup == nil)
    #expect(model.samplingDefaults.temperature == 0.7)
    #expect(model.samplingDefaults.topP == nil)
    #expect(model.samplingDefaults.topK == nil)
    #expect(model.samplingDefaults.repetitionPenalty == nil)
    #expect(model.capabilities?.runtimeKind == "block_diffusion")
}

private func restartModelRoot(repoID: String, root existingRoot: URL? = nil) throws -> (root: URL, snapshot: URL) {
    let root: URL
    if let existingRoot {
        root = existingRoot
    } else {
        root = try restartTemporaryDirectory()
    }
    let snapshot = try writeVerifiedTestSnapshot(
        root: root,
        repoID: repoID,
        files: [
            "config.json": Data("{}".utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    return (root, snapshot)
}

private func restartTemporaryDirectory() throws -> URL {
    let url = URL(fileURLWithPath: "/private/tmp", isDirectory: true)
        .appendingPathComponent("ironmlx-restart-tests-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private let dflash2RestartTargetConfig = """
{
  "model_type": "qwen3_5",
  "quantization": {"mode": "affine", "bits": 4, "group_size": 64},
  "text_config": {
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 64,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 0.000001,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000}
  }
}
"""

private let dflash2RestartDraftConfig = """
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
  "rope_parameters": {"rope_type": "default", "rope_theta": 10000000},
  "sliding_window": 2048,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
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

private actor FakeRestartModelLoader: BackendModelLoading {
    private let loadError: Error?
    private let registrationErrors: [String: Error]
    private(set) var calls: [String] = []

    init(loadError: Error? = nil, registrationErrors: [String: Error] = [:]) {
        self.loadError = loadError
        self.registrationErrors = registrationErrors
    }

    func waitUntilReady(timeout: TimeInterval) async throws {
        calls.append("waitUntilReady")
    }

    func registerModel(
        model: String,
        modelDir: String,
        setDefault: Bool,
        maxCacheCap: Int?, maxSequences: Int?,
        pinned: Bool?,
        mtpModelDir: String?,
        mtpDraftTokens: Int?,
        promptLookup: BackendPromptLookupConfig?, ngramTable: String?, kvPrecision: String?,
        samplingDefaults: BackendSamplingDefaults,
        audio: BackendAudioResources?,
        decision: BackendDecisionSettings? = nil
    ) async throws -> BackendModelAdminResponse {
        calls.append("register:\(model):\(modelDir):\(setDefault):\(maxCacheCap.map(String.init) ?? "nil"):\(pinned.map(String.init) ?? "nil"):\(mtpModelDir ?? "nil"):\(mtpDraftTokens.map(String.init) ?? "nil")")
        if let error = registrationErrors[model] {
            throw error
        }
        return BackendModelAdminResponse(
            success: true,
            status: "registered",
            code: nil,
            model: model,
            loadedModels: [],
            warningCode: nil,
            warning: nil,
            error: nil
        )
    }

    func loadModel(
        model: String,
        modelDir: String,
        setDefault: Bool,
        maxCacheCap: Int?, maxSequences: Int?,
        pinned: Bool,
        mtpModelDir: String?,
        mtpDraftTokens: Int?,
        promptLookup: BackendPromptLookupConfig?, ngramTable: String?, kvPrecision: String?,
        reloadWhenIdle: Bool,
        samplingDefaults: BackendSamplingDefaults,
        audio: BackendAudioResources?,
        decision: BackendDecisionSettings? = nil
    ) async throws -> BackendModelAdminResponse {
        calls.append("load:\(model):\(modelDir):\(setDefault):\(maxCacheCap.map(String.init) ?? "nil"):\(pinned):\(mtpModelDir ?? "nil"):\(mtpDraftTokens.map(String.init) ?? "nil")")
        if let loadError {
            throw loadError
        }
        return BackendModelAdminResponse(
            success: true,
            status: "loaded",
            code: nil,
            model: model,
            loadedModels: [
                BackendLoadedModelInfo(
                    id: model,
                    model: model,
                    path: modelDir,
                    architecture: "llm",
                    isDefault: true,
                    maxPositionEmbeddings: 4096,
                    pinned: pinned
                ),
            ],
            warningCode: nil,
            warning: nil,
            error: nil
        )
    }
}


@Test @MainActor func discoveryRegistrationOmitsPinnedState() async throws {
    let repoID = "mlx-community/Tiny-4bit"
    let (root, snapshot) = try restartModelRoot(repoID: repoID)
    defer { try? FileManager.default.removeItem(at: root) }
    let loader = FakeRestartModelLoader()
    let scanner = LocalModelScanner(rootURL: root)
    let models = scanner.scan(loadedModels: [repoID], pinnedModels: [repoID], mtpEnabledModels: [])
    #expect(models.first?.pinned == true)
    let failures = await LocalModelBackendRegistrar.register(
        localModels: models, defaultModel: nil, scanner: scanner,
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("model_params.json")),
        activeKvOffloadEnabled: false, preservePinnedState: true, client: loader
    )
    #expect(failures.isEmpty)
    #expect(await loader.calls == ["register:mlx-community/Tiny-4bit:\(snapshot.path):false:nil:nil:nil:nil"])
}
