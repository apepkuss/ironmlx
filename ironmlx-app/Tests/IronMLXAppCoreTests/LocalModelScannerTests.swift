import Foundation
import Testing

@testable import IronMLXAppCore

@Test func localModelScannerRecognizesQwenImagePipelineSnapshot() throws {
    let root = try temporaryDirectory()
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/Qwen-Image-2.1-MLX-4bit",
        files: [
            "model_index.json": Data(#"{"_class_name":"QwenImage21Pipeline"}"#.utf8),
            "processor/tokenizer.json": Data(#"{"version":"1.0"}"#.utf8),
            "scheduler/scheduler_config.json": Data(#"{"_class_name":"FlowMatchEulerDiscreteScheduler"}"#.utf8),
            "text_encoder/config.json": Data(#"{"architectures":["Qwen3VLForConditionalGeneration"]}"#.utf8),
            "text_encoder/model.safetensors": Data("text weights".utf8),
            "transformer/config.json": Data(#"{"_class_name":"QwenImage21Transformer2DModel"}"#.utf8),
            "transformer/model.safetensors": Data("transformer weights".utf8),
            "vae/config.json": Data(#"{"_class_name":"AutoencoderKLQwenImage21"}"#.utf8),
            "vae/model.safetensors": Data("vae weights".utf8),
        ]
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.architecture == "qwen-image-2-1")
    #expect(model.type == "image_generation")
    #expect(model.capabilities?.runtimeKind == "image_generation")
    #expect(model.capabilities?.supportsStreaming == false)
    #expect(model.capabilities?.supportsVision == false)
    #expect(model.capabilities?.supportedSamplingParameters == ["seed", "size", "inference_steps"])
    #expect(model.readiness?.status == "ready")
}

@Test func localModelScannerSurfacesIncompleteShardedSnapshot() throws {
    let root = try temporaryDirectory()
    let index = Data("""
    {"weight_map":{"layer.0":"model-00001-of-00002.safetensors","layer.1":"model-00002-of-00002.safetensors"}}
    """.utf8)
    let snapshot = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/Sharded-4bit",
        files: [
            "config.json": Data("{}".utf8),
            "model.safetensors.index.json": index,
            "model-00001-of-00002.safetensors": Data("partial".utf8),
        ]
    )

    let scanner = LocalModelScanner(rootURL: root)

    let incomplete = try #require(scanner.scan().first)
    #expect(incomplete.readiness?.status == "incomplete")
    #expect(incomplete.readiness?.missingFiles == ["model-00002-of-00002.safetensors"])
    #expect(scanner.resolveModelPath(for: "mlx-community/Sharded-4bit") == nil)

    try Data("complete".utf8).write(to: snapshot.appendingPathComponent("model-00002-of-00002.safetensors"))
    try refreshTestSnapshotManifest(at: snapshot)

    #expect(scanner.scan().map(\.repoID) == ["mlx-community/Sharded-4bit"])
    #expect(scanner.scan().first?.readiness?.status == "ready")
    #expect(scanner.resolveModelPath(for: "mlx-community/Sharded-4bit") != nil)
}

@Test func localModelScannerReportsSupportedWeightQuantizationKinds() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Dense-bf16",
        configJSON: #"{"torch_dtype":"bfloat16"}"#
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/IndexTTS-2.5-fp16",
        files: [
            "config.json": Data("{}".utf8),
            "model.safetensors": Data("weights".utf8),
            "model_manifest.json": Data(#"{"dtype":"float16","quantization":null}"#.utf8),
        ]
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "example/Laya-like-decision-model",
        files: [
            "config.json": Data("{}".utf8),
            "model.safetensors": Data("weights".utf8),
            "mlx_config.json": Data(#"{"format":"decision-mlx","dtype":"float16"}"#.utf8),
            "manifest.json": Data(#"{"dtype":"float32"}"#.utf8),
        ]
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "example/Unknown-dtype-model",
        files: [
            "config.json": Data("{}".utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "example/Header-fp32-model",
        files: [
            "config.json": Data("{}".utf8),
            "model.safetensors": try safetensorsFixture(dtype: "F32", byteCount: 64),
        ]
    )
    for bits in [2, 4, 5, 6, 8] {
        _ = try writeSnapshot(
            root: root,
            repoID: "mlx-community/Affine-\(bits)bit",
            configJSON: #"{"quantization":{"group_size":64,"bits":\#(bits),"mode":"affine"}}"#
        )
    }
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/MXFP4",
        configJSON: #"{"quantization":{"group_size":32,"bits":4,"mode":"mxfp4"}}"#
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/MXFP8",
        configJSON: #"{"quantization_config":{"group_size":32,"bits":8,"mode":"mxfp8"}}"#
    )
    let optiq = try writeSnapshot(
        root: root,
        repoID: "mlx-community/OptiQ-4bit",
        configJSON: #"{"quantization":{"group_size":64,"bits":4,"mode":"affine"}}"#
    )
    try Data("""
    {
      "method": "optiq_mixed_precision",
      "per_layer": {
        "model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 4},
        "model.layers.0.self_attn.k_proj": {"group_size": 64, "bits": 8}
      }
    }
    """.utf8).write(to: optiq.appendingPathComponent("optiq_metadata.json"))

    let models = Dictionary(uniqueKeysWithValues: LocalModelScanner(rootURL: root).scan().map { ($0.id, $0) })

    #expect(models["mlx-community/Dense-bf16"]?.quantization?.label == "BF16")
    #expect(models["mlx-community/Dense-bf16"]?.quantization?.dtype == "bf16")
    #expect(models["mlx-community/IndexTTS-2.5-fp16"]?.quantization?.kind == "dense")
    #expect(models["mlx-community/IndexTTS-2.5-fp16"]?.quantization?.label == "FP16")
    #expect(models["mlx-community/IndexTTS-2.5-fp16"]?.quantization?.dtype == "fp16")
    #expect(models["example/Laya-like-decision-model"]?.quantization?.kind == "dense")
    #expect(models["example/Laya-like-decision-model"]?.quantization?.label == "FP16")
    #expect(models["example/Laya-like-decision-model"]?.quantization?.dtype == "fp16")
    #expect(models["example/Unknown-dtype-model"]?.quantization?.label == "Unknown")
    #expect(models["example/Unknown-dtype-model"]?.quantization?.dtype == nil)
    #expect(models["example/Header-fp32-model"]?.quantization?.label == "FP32")
    #expect(models["example/Header-fp32-model"]?.quantization?.dtype == "fp32")
    for bits in [2, 4, 5, 6, 8] {
        let model = try #require(models["mlx-community/Affine-\(bits)bit"])
        #expect(model.quantization?.kind == "affine")
        #expect(model.quantization?.bits == bits)
        #expect(model.quantization?.label == "affine \(bits)-bit")
        #expect(model.readiness?.status == "ready")
    }
    #expect(models["mlx-community/MXFP4"]?.quantization?.label == "MXFP4")
    #expect(models["mlx-community/MXFP8"]?.quantization?.label == "MXFP8")
    #expect(models["mlx-community/OptiQ-4bit"]?.quantization?.kind == "optiq")
    #expect(models["mlx-community/OptiQ-4bit"]?.quantization?.mixedBits == [4, 8])
    #expect(models["mlx-community/OptiQ-4bit"]?.quantization?.label == "OptiQ 4/8-bit")
}

@Test func localModelScannerReportsModelCapabilityTypes() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Text-LLM",
        configJSON: #"{"model_type":"llama","architectures":["LlamaForCausalLM"]}"#
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Vision-LM",
        configJSON: """
        {
          "model_type": "gemma4",
          "architectures": ["Gemma4ForConditionalGeneration"],
          "text_config": {"model_type": "gemma4_text"},
          "vision_config": {"model_type": "gemma4_vision", "patch_size": 16}
        }
        """
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/DiffusionGemma-MXFP4",
        configJSON: """
        {
          "model_type": "diffusion_gemma",
          "vision_config": {"model_type": "siglip_vision_model"},
          "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        }
        """
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Text-Embedding",
        configJSON: #"{"pipeline_tag":"feature-extraction","architectures":["BertModel"]}"#
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Text-Reranker",
        configJSON: #"{"pipeline_tag":"text-ranking","architectures":["XLMRobertaForSequenceClassification"]}"#
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Speech-ASR",
        configJSON: #"{"model_type":"whisper","pipeline_tag":"automatic-speech-recognition"}"#
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Speech-TTS",
        configJSON: #"{"model_type":"vits","pipeline_tag":"text-to-speech"}"#
    )

    let models = Dictionary(uniqueKeysWithValues: LocalModelScanner(rootURL: root).scan().map { ($0.id, $0) })

    #expect(models["mlx-community/Text-LLM"]?.type == "llm")
    #expect(models["mlx-community/Text-LLM"]?.readiness?.status == "ready")
    #expect(models["mlx-community/Vision-LM"]?.type == "vlm")
    #expect(models["mlx-community/Vision-LM"]?.readiness?.status == "ready")
    let diffusion = try #require(models["mlx-community/DiffusionGemma-MXFP4"])
    #expect(diffusion.type == "block_diffusion_vlm")
    #expect(diffusion.architecture == "diffusion-gemma")
    #expect(diffusion.readiness?.status == "ready")
    #expect(diffusion.capabilities?.runtimeKind == "block_diffusion")
    #expect(diffusion.capabilities?.supportsStreaming == true)
    #expect(diffusion.capabilities?.supportsVision == true)
    #expect(diffusion.capabilities?.supportsMtp == false)
    #expect(diffusion.capabilities?.supportsPromptLookup == false)
    #expect(diffusion.capabilities?.supportsKvCache == false)
    #expect(
        diffusion.capabilities?.supportedSamplingParameters
            == ["max_tokens", "temperature", "seed"]
    )
    for (id, type) in [
        ("mlx-community/Text-Embedding", "embedding"),
        ("mlx-community/Text-Reranker", "reranker"),
        ("mlx-community/Speech-ASR", "asr"),
        ("mlx-community/Speech-TTS", "tts"),
    ] {
        let model = try #require(models[id])
        #expect(model.type == type)
        #expect(model.readiness?.status == "unsupported")
        #expect(model.readiness?.reasonCode == "unsupported_model_type")
    }
}

@Test func localModelScannerMarksMissingOptiqSidecarIncomplete() throws {
    let root = try temporaryDirectory()
    let snapshot = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Gemma-OptiQ",
        configJSON: """
        {
          "quantization": {"group_size": 64, "bits": 4, "mode": "optiq"},
          "optiq_vision": {"sidecar": "optiq/optiq_vision.safetensors"}
        }
        """
    )
    try Data("""
    {
      "method": "optiq_mixed_precision",
      "per_layer": {
        "model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 4}
      }
    }
    """.utf8).write(to: snapshot.appendingPathComponent("optiq_metadata.json"))
    try refreshTestSnapshotManifest(at: snapshot)

    let scanner = LocalModelScanner(rootURL: root)
    let incomplete = try #require(scanner.scan().first)

    #expect(incomplete.readiness?.status == "incomplete")
    #expect(incomplete.readiness?.missingFiles == ["optiq/optiq_vision.safetensors"])
    #expect(scanner.resolveModelPath(for: "mlx-community/Gemma-OptiQ") == nil)

    let sidecar = snapshot.appendingPathComponent("optiq", isDirectory: true)
        .appendingPathComponent("optiq_vision.safetensors")
    try FileManager.default.createDirectory(at: sidecar.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data("vision".utf8).write(to: sidecar)
    try refreshTestSnapshotManifest(at: snapshot)

    let ready = try #require(scanner.scan().first)
    #expect(ready.readiness?.status == "ready")
    #expect(scanner.resolveModelPath(for: "mlx-community/Gemma-OptiQ") != nil)
}

@Test func localModelScannerMarksUnsupportedQuantizationMode() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/NVFP4",
        configJSON: #"{"quantization":{"group_size":16,"bits":4,"mode":"nvfp4"}}"#
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.quantization?.kind == "unknown")
    #expect(model.readiness?.status == "unsupported")
    #expect(model.readiness?.reasonCode == "unsupported_quantization")
}

@Test func localModelScannerReadsContextWindowFromConfig() throws {
    let root = try temporaryDirectory()
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/LongContext-4bit",
        files: [
            "config.json": Data("""
            {
              "model_type": "qwen3_5",
              "text_config": {
                "max_position_embeddings": 262144
              }
            }
            """.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )

    let scanner = LocalModelScanner(rootURL: root)

    #expect(scanner.scan().first?.maxPositionEmbeddings == 262144)
}

@Test func localModelScannerReadsQwen38ReasoningMetadataFromStandaloneTemplate() throws {
    let root = try temporaryDirectory()
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.8-27B-4bit",
        files: [
            "config.json": Data(#"{"model_type":"qwen3_5"}"#.utf8),
            "tokenizer_config.json": Data("{}".utf8),
            "chat_template.jinja": Data(qwen38ReasoningTemplate.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)
    let reasoning = try #require(model.reasoning)

    #expect(reasoning.nativeEfforts == ["low", "medium", "xhigh"])
    #expect(reasoning.defaultEffort == "xhigh")
    #expect(reasoning.supportsDisable)
    #expect(reasoning.source == "chat_template")

    let encoded = try #require(
        JSONSerialization.jsonObject(with: JSONEncoder().encode(model)) as? [String: Any]
    )
    let json = try #require(encoded["reasoning"] as? [String: Any])
    #expect(json["native_efforts"] as? [String] == ["low", "medium", "xhigh"])
    #expect(json["default_effort"] as? String == "xhigh")
    #expect(json["supports_disable"] as? Bool == true)
    #expect(json["source"] as? String == "chat_template")
}

@Test func localModelScannerReadsQwen38ReasoningMetadataFromInlineTemplate() throws {
    let root = try temporaryDirectory()
    let tokenizerConfig = try JSONSerialization.data(withJSONObject: [
        "chat_template": qwen38ReasoningTemplate,
    ])
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.8-MoE-4bit",
        files: [
            "config.json": Data(#"{"model_type":"qwen3_5_moe"}"#.utf8),
            "tokenizer_config.json": tokenizerConfig,
            "model.safetensors": Data("weights".utf8),
        ]
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.reasoning?.nativeEfforts == ["low", "medium", "xhigh"])
}

@Test func localModelScannerDoesNotGuessReasoningMetadataFromPartialTemplate() throws {
    let root = try temporaryDirectory()
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/Similar-Template-4bit",
        files: [
            "config.json": Data(#"{"model_type":"qwen3_5"}"#.utf8),
            "chat_template.jinja": Data("reasoning_effort|default('xhigh')".utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )

    #expect(LocalModelScanner(rootURL: root).scan().first?.reasoning == nil)
}

@Test func localModelScannerReadsTTSMetadataFromModelConfig() throws {
    let root = try temporaryDirectory()
    let snapshot = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/Test-TTS",
        files: [
            "config.json": Data("""
            {
              "gpt": {"max_text_tokens": 321, "max_mel_tokens": 654},
              "s2mel": {"preprocess_params": {"sr": 16000}},
              "supported_languages": ["en", "ja"]
            }
            """.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let verifier = ModelSnapshotVerifier()
    var manifest = try verifier.loadManifest(at: snapshot)
    manifest.compatibility = ModelSnapshotCompatibility(
        modelType: "indextts2_5",
        artifactRole: "tts",
        quantizationMode: nil,
        quantizationBits: nil,
        quantizationGroupSize: nil
    )
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: snapshot)

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)
    let metadata = try #require(model.ttsMetadata)

    #expect(model.type == "tts")
    #expect(metadata.supportedLanguages == ["en", "ja"])
    #expect(metadata.maxTextTokens == 321)
    #expect(metadata.maxAudioTokens == 654)
    #expect(metadata.outputSampleRateHz == 16000)

    let encoded = try #require(
        JSONSerialization.jsonObject(with: JSONEncoder().encode(model)) as? [String: Any]
    )
    let json = try #require(encoded["tts_metadata"] as? [String: Any])
    #expect(json["supported_languages"] as? [String] == ["en", "ja"])
    #expect(json["max_text_tokens"] as? Int == 321)
    #expect(json["max_audio_tokens"] as? Int == 654)
    #expect(json["output_sample_rate_hz"] as? Int == 16000)
}

@Test func localModelScannerCountsSymlinkedSnapshotTargetsForModelSize() throws {
    let root = try temporaryDirectory()
    let snapshot = try writeVerifiedTestSnapshot(
        root: root,
        repoID: "mlx-community/Symlinked-4bit",
        files: [
            "config.json": Data("{}".utf8),
            "model.safetensors": Data(repeating: 1, count: 2 * 1_048_576),
        ]
    )
    let modelRoot = snapshot.deletingLastPathComponent().deletingLastPathComponent()
    let blobs = modelRoot.appendingPathComponent("blobs", isDirectory: true)
    try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)

    let configBlob = blobs.appendingPathComponent("config-blob")
    let weightBlob = blobs.appendingPathComponent("weight-blob")
    try FileManager.default.moveItem(at: snapshot.appendingPathComponent("config.json"), to: configBlob)
    try FileManager.default.moveItem(at: snapshot.appendingPathComponent("model.safetensors"), to: weightBlob)
    try FileManager.default.createSymbolicLink(
        atPath: snapshot.appendingPathComponent("config.json").path,
        withDestinationPath: "../../blobs/config-blob"
    )
    try FileManager.default.createSymbolicLink(
        atPath: snapshot.appendingPathComponent("model.safetensors").path,
        withDestinationPath: "../../blobs/weight-blob"
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.sizeMB >= 2.0)
}

@Test func localModelScannerMarksPinnedLoadedModels() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Pinned-4bit",
        configJSON: "{}"
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan(
        loadedModels: ["mlx-community/Pinned-4bit"],
        pinnedModels: ["mlx-community/Pinned-4bit"],
        mtpEnabledModels: []
    ).first)

    #expect(model.loaded)
    #expect(model.pinned)
}

@Test func localModelScannerAttachesCompatibleMtpWeightsToBaseModel() throws {
    let root = try temporaryDirectory()
    let base = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.5-4B-MLX-4bit",
        configJSON: qwen35Config(modelType: "qwen3_5", mtpLayers: 0)
    )
    let mtp = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.5-4B-MTP-4bit",
        configJSON: qwen35Config(modelType: "qwen3_5_mtp", mtpLayers: 1)
    )

    let models = LocalModelScanner(rootURL: root).scan()

    #expect(models.map(\.id) == ["mlx-community/Qwen3.5-4B-MLX-4bit"])
    let model = try #require(models.first)
    #expect(model.type == "llm")
    #expect(model.mtp?.status == "available")
    #expect(model.mtp?.candidates.map(\.id) == ["mlx-community/Qwen3.5-4B-MTP-4bit"])
    #expect(
        URL(fileURLWithPath: try #require(model.mtp?.candidates.first?.path))
            .resolvingSymlinksInPath()
            .path == mtp.resolvingSymlinksInPath().path
    )
    #expect(base.lastPathComponent == String(repeating: "a", count: 40))
}

@Test func localModelScannerAcceptsSameMtpLineageAcrossQuantizationFormats() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.8-27B-4bit",
        configJSON: qwen35Config(modelType: "qwen3_5", mtpLayers: 0, hiddenSize: 5120)
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.8-27B-MTP-8bit",
        configJSON: qwen35Config(modelType: "qwen3_5_mtp", mtpLayers: 1, hiddenSize: 5120)
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.mtp?.status == "available")
    #expect(model.mtp?.candidates.map(\.id) == ["mlx-community/Qwen3.8-27B-MTP-8bit"])
}

@Test func localModelScannerRejectsCrossGenerationMtpWithIdenticalStructure() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.8-27B-4bit",
        configJSON: qwen35Config(modelType: "qwen3_5", mtpLayers: 0, hiddenSize: 5120)
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.6-27B-MTP-4bit",
        configJSON: qwen35Config(modelType: "qwen3_5_mtp", mtpLayers: 1, hiddenSize: 5120)
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.mtp?.status == "incompatible")
    #expect(model.mtp?.candidates.isEmpty == true)
    #expect(model.mtp?.incompatibleCandidates.map(\.id) == ["mlx-community/Qwen3.6-27B-MTP-4bit"])
}

@Test func localModelScannerAttachesCompatibleMoeMtpWeightsWithoutDenseIntermediateSize() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit",
        configJSON: qwen35MoeConfig(modelType: "qwen3_5_moe", mtpLayers: 0)
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.6-35B-A3B-MTP-5bit",
        configJSON: qwen35MoeConfig(modelType: "qwen3_5_mtp", mtpLayers: 1)
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.id == "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit")
    #expect(model.mtp?.status == "available")
    #expect(model.mtp?.candidates.map(\.id) == ["mlx-community/Qwen3.6-35B-A3B-MTP-5bit"])
}

@Test func localModelScannerAttachesCompatibleGemma4AssistantWeights() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/gemma-4-e4b-it-4bit",
        configJSON: gemma4BaseConfig(modelType: "gemma4", textModelType: "gemma4_text", hiddenSize: 2560)
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/gemma-4-E4B-it-qat-assistant-4bit",
        configJSON: gemma4AssistantConfig(modelType: "gemma4_assistant", textModelType: "gemma4_text", backboneHiddenSize: 2560)
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.id == "mlx-community/gemma-4-e4b-it-4bit")
    #expect(model.type == "llm")
    #expect(model.mtp?.status == "available")
    #expect(model.mtp?.candidates.map(\.id) == ["mlx-community/gemma-4-E4B-it-qat-assistant-4bit"])
}

@Test func localModelScannerMarksQwenModelIncompatibleWhenOnlyMismatchedMtpExists() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.5-4B-MLX-4bit",
        configJSON: qwen35Config(modelType: "qwen3_5", mtpLayers: 0, hiddenSize: 2560)
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.5-8B-MTP-4bit",
        configJSON: qwen35Config(modelType: "qwen3_5_mtp", mtpLayers: 1, hiddenSize: 4096)
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.mtp?.status == "incompatible")
    #expect(model.mtp?.candidates.isEmpty == true)
    #expect(model.mtp?.incompatibleCandidates.map(\.id) == ["mlx-community/Qwen3.5-8B-MTP-4bit"])
}

@Test func localModelScannerAttachesOnlyStructurallyCompatibleDFlash2Drafts() throws {
    let root = try temporaryDirectory()
    for bits in [4, 8] {
        _ = try writeSnapshot(
            root: root,
            repoID: "mlx-community/Qwen3.8-27B-\(bits)bit",
            configJSON: dflash2TargetConfig(bits: bits)
        )
    }
    _ = try writeSnapshot(
        root: root,
        repoID: "z-lab/Qwen3.8-27B-DFlash2",
        configJSON: dflash2DraftConfig(hiddenSize: 5120)
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "example/Incompatible-DFlash2",
        configJSON: dflash2DraftConfig(hiddenSize: 4096)
    )

    let scanner = LocalModelScanner(rootURL: root)
    let models = scanner.scan()
    for bits in [4, 8] {
        let model = try #require(models.first(where: {
            $0.id == "mlx-community/Qwen3.8-27B-\(bits)bit"
        }))
        #expect(model.dflash2?.status == "available")
        #expect(model.dflash2?.candidates.map(\.id) == ["z-lab/Qwen3.8-27B-DFlash2"])
        #expect(model.dflash2?.incompatibleCandidates.isEmpty == true)
    }
    #expect(scanner.resolveModelPath(for: "z-lab/Qwen3.8-27B-DFlash2") == nil)
    #expect(scanner.resolveDFlash2DraftPath(for: "z-lab/Qwen3.8-27B-DFlash2") != nil)
}

@Test func localModelScannerPreservesWideDFlash2CheckpointCapability() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.8-27B-4bit",
        configJSON: dflash2TargetConfig()
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "z-lab/Qwen3.8-27B-DFlash2-b32",
        configJSON: dflash2DraftConfig(hiddenSize: 5120, blockSize: 32)
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)
    let candidate = try #require(model.dflash2?.candidates.first)

    #expect(candidate.id == "z-lab/Qwen3.8-27B-DFlash2-b32")
    #expect(candidate.blockSize == 32)
}

@Test func localModelScannerRejectsDFlash2DraftThatBackendContractWouldReject() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.8-27B-4bit",
        configJSON: dflash2TargetConfig()
    )
    let invalidDraft = dflash2DraftConfig(hiddenSize: 5120)
        .replacingOccurrences(
            of: #""target_layer_ids": [5, 19, 33, 47, 61]"#,
            with: #""target_layer_ids": [5, 19, 19, 47, 61]"#
        )
    _ = try writeSnapshot(
        root: root,
        repoID: "example/Invalid-DFlash2",
        configJSON: invalidDraft
    )

    let model = try #require(LocalModelScanner(rootURL: root).scan().first)

    #expect(model.dflash2?.status == "incompatible")
    #expect(model.dflash2?.candidates.isEmpty == true)
    #expect(model.dflash2?.incompatibleCandidates.first?.reasonCode == "dflash2_invalid_config")
}

@Test func localModelScannerAttachesEightTapDraftToQualifiedQwen36MoeTargets() throws {
    let root = try temporaryDirectory()
    for bits in [4, 5, 6, 8] {
        _ = try writeSnapshot(
            root: root,
            repoID: "mlx-community/Qwen3.6-35B-A3B-\(bits)bit",
            configJSON: qwen36MoeDFlash2TargetConfig(bits: bits)
        )
    }
    _ = try writeSnapshot(
        root: root,
        repoID: "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit",
        configJSON: qwen36MoeDFlash2TargetConfig(bits: 4, extraOverride: true)
    )
    _ = try writeSnapshot(
        root: root,
        repoID: "incoai/Qwen3.6-35B-A3B-DFlash2",
        configJSON: qwen36MoeDFlash2DraftConfig()
    )

    let scanner = LocalModelScanner(rootURL: root)
    let models = scanner.scan()
    for bits in [4, 5, 6, 8] {
        let model = try #require(models.first(where: {
            $0.id == "mlx-community/Qwen3.6-35B-A3B-\(bits)bit"
        }))
        #expect(model.dflash2?.status == "available")
        #expect(model.dflash2?.candidates.map(\.id) == ["incoai/Qwen3.6-35B-A3B-DFlash2"])
        #expect(model.dflash2?.candidates.first?.blockSize == 8)
        #expect(model.dflash2?.targetFamily == "qwen36_moe")
        #expect(model.dflash2?.draftBitsOptions == [4, 0])
    }
    // Mixed-precision coverage is a different recipe and is not qualified.
    let optiq = try #require(models.first(where: { $0.id == "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit" }))
    #expect(optiq.dflash2 == nil)
}

@Test func qwen36GateOverrideIdentityMatchesBackendLoaderNormalization() {
    let identity = { (key: String) in LocalModelScanner.qwen36GateOverrideIdentity(key, layers: 40) }
    #expect(identity("language_model.model.layers.0.mlp.gate") == "0:gate")
    #expect(identity("model.layers.0.mlp.gate") == "0:gate")
    #expect(identity("language_model.model.layers.39.mlp.shared_expert_gate") == "39:shared_expert_gate")
    for key in [
        "language_model.model.layers.40.mlp.gate",
        "language_model.model.layers.999.mlp.gate",
        "language_model.model.layers.01.mlp.gate",
        "language_model.model.layers.00.mlp.gate",
        "language_model.model.layers.+0.mlp.gate",
        "language_model.model.layers.-1.mlp.gate",
        "language_model.model.layers.x.mlp.gate",
        "language_model.model.layers..mlp.gate",
        "language_model.language_model.model.layers.0.mlp.gate",
        "model.language_model.layers.0.mlp.gate",
        "language_model.model.layers.0.mlp.gate.weight",
        "language_model.model.layers.0.mlp.experts.gate",
        "language_model.model.layers.0.mlp.shared_expert.gate",
        "language_model.model.layers.0.self_attn.gate",
    ] {
        #expect(identity(key) == nil, "\(key)")
    }
}

@Test func qwen36MoeDFlash2TargetRequiresEveryLayerGateByModuleIdentity() throws {
    let gate = { (layer: String) in "language_model.model.layers.\(layer).mlp.gate" }
    let override: [String: Any] = ["group_size": 64, "bits": 8]
    let cases: [(String, Bool, (inout [String: Any]) -> Void)] = [
        ("plain-spelling", true, { quantization in
            for layer in 0..<40 {
                for module in ["gate", "shared_expert_gate"] {
                    quantization["model.layers.\(layer).mlp.\(module)"] =
                        quantization.removeValue(forKey: "language_model.model.layers.\(layer).mlp.\(module)")
                }
            }
        }),
        ("missing", false, { $0.removeValue(forKey: "language_model.model.layers.17.mlp.shared_expert_gate") }),
        ("alias-of-layer-1", false, { $0.removeValue(forKey: gate("0")); $0["model.layers.1.mlp.gate"] = override }),
        ("out-of-range", false, { $0.removeValue(forKey: gate("0")); $0[gate("999")] = override }),
        ("non-canonical", false, { $0.removeValue(forKey: gate("0")); $0[gate("00")] = override }),
        ("unsupported-path", false, { $0.removeValue(forKey: gate("0")); $0["language_model.model.layers.0.mlp.experts.gate"] = override }),
        ("both-spellings", false, { $0["model.layers.0.mlp.gate"] = override }),
    ]
    let root = try temporaryDirectory()
    _ = try writeSnapshot(root: root, repoID: "incoai/Qwen3.6-35B-A3B-DFlash2", configJSON: qwen36MoeDFlash2DraftConfig())
    for (name, _, edit) in cases {
        _ = try writeSnapshot(
            root: root,
            repoID: "mlx-community/Qwen3.6-35B-A3B-\(name)",
            configJSON: qwen36MoeDFlash2TargetConfig(bits: 4, editOverrides: edit)
        )
    }
    let models = LocalModelScanner(rootURL: root).scan()
    for (name, qualified, _) in cases {
        let model = try #require(models.first(where: { $0.id == "mlx-community/Qwen3.6-35B-A3B-\(name)" }))
        #expect((model.dflash2?.targetFamily == "qwen36_moe") == qualified, "\(name)")
    }
}

@Test func dflash2RuntimeDefaultsQwen36MoeToQ4DraftAndKeepsExplicitBF16() throws {
    let root = try temporaryDirectory()
    let targetID = "mlx-community/Qwen3.6-35B-A3B-6bit"
    let draftID = "incoai/Qwen3.6-35B-A3B-DFlash2"
    _ = try writeVerifiedTestSnapshot(
        root: root,
        repoID: targetID,
        files: [
            "config.json": Data(qwen36MoeDFlash2TargetConfig(bits: 6).utf8),
            "generation_config.json": Data(#"{"temperature": 1.0, "top_p": 0.95, "top_k": 20}"#.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    _ = try writeSnapshot(root: root, repoID: draftID, configJSON: qwen36MoeDFlash2DraftConfig())
    let scanner = LocalModelScanner(rootURL: root)
    let parameterStore = ModelParameterStore(url: root.appendingPathComponent("model_params.json"))
    let resolve = {
        try ModelDFlash2RuntimeResolver.runtime(
            for: targetID, useDFlash2: nil, scanner: scanner, parameterStore: parameterStore)
    }
    let launchedDraftBits = { (runtime: ModelDFlash2Runtime) -> String? in
        let arguments = BackendLaunchConfiguration(
            executableURL: URL(fileURLWithPath: "/tmp/ironmlx"),
            host: "127.0.0.1",
            port: 9068,
            options: BackendLaunchOptions(config: AppConfig()),
            dflash2Runtime: runtime
        ).arguments
        return arguments.firstIndex(of: "--dflash2-draft-bits").map { arguments[$0 + 1] }
    }

    // No saved precision: the target default (4-bit) is resolved and launched.
    try parameterStore.save(ModelParameters(modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID))
    let automatic = try #require(try resolve())
    #expect(automatic.draftBits == 4)
    #expect(automatic.blockSize == 8)
    #expect(launchedDraftBits(automatic) == "4")

    #expect(automatic.ngramTable == nil)
    #expect(automatic.kvPrecision == nil)
    #expect(automatic.samplingDefaults == BackendSamplingDefaults(temperature: 1, topP: 0.95, topK: 20))

    // Saved parameters go before the model's generation config.
    var chosen = ModelParameters(modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID)
    chosen.temperature = "0.6"
    chosen.ngramTable = "stream"
    chosen.kvPrecision = "int8"
    try parameterStore.save(chosen)
    let configured = try #require(try resolve())
    #expect(configured.ngramTable == "stream")
    #expect(configured.kvPrecision == "int8")
    #expect(configured.samplingDefaults == BackendSamplingDefaults(temperature: 0.6, topP: 0.95, topK: 20))

    // An explicit BF16 choice is kept as BF16.
    try parameterStore.save(ModelParameters(
        modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID, dflash2DraftBits: "0"))
    let bf16 = try #require(try resolve())
    #expect(bf16.draftBits == 0)
    #expect(launchedDraftBits(bf16) == "0")

    try parameterStore.save(ModelParameters(
        modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID, dflash2DraftBits: "4"))
    #expect(try #require(try resolve()).draftBits == 4)

    // 8-bit is not qualified for this target.
    try parameterStore.save(ModelParameters(
        modelID: targetID, dflash2Enabled: true, dflash2ModelID: draftID, dflash2DraftBits: "8"))
    #expect(throws: ModelDFlash2RuntimeError.draftPrecisionNotQualified(model: targetID, bits: 8)) {
        try resolve()
    }
}

@Test func denseDFlash2TargetKeepsQuantizedDraftChoices() throws {
    let root = try temporaryDirectory()
    _ = try writeSnapshot(root: root, repoID: "mlx-community/Qwen3.8-27B-4bit", configJSON: dflash2TargetConfig())
    _ = try writeSnapshot(root: root, repoID: "z-lab/Qwen3.8-27B-DFlash2", configJSON: dflash2DraftConfig(hiddenSize: 5120))
    let model = try #require(LocalModelScanner(rootURL: root).scan().first(where: {
        $0.id == "mlx-community/Qwen3.8-27B-4bit"
    }))
    #expect(model.dflash2?.targetFamily == "qwen35_dense")
    #expect(model.dflash2?.draftBitsOptions == [4, 8, 0])
}

private func qwen36MoeDFlash2TargetConfig(
    bits: Int,
    extraOverride: Bool = false,
    editOverrides: (inout [String: Any]) -> Void = { _ in }
) -> String {
    var quantization: [String: Any] = ["group_size": 64, "bits": bits, "mode": "affine"]
    for layer in 0..<40 {
        quantization["language_model.model.layers.\(layer).mlp.gate"] = ["group_size": 64, "bits": 8]
        quantization["language_model.model.layers.\(layer).mlp.shared_expert_gate"] = ["group_size": 64, "bits": 8]
    }
    if extraOverride {
        quantization["language_model.model.layers.0.linear_attn.in_proj_qkv"] = ["group_size": 64, "bits": 8]
    }
    editOverrides(&quantization)
    let config: [String: Any] = [
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": 248056,
        "vision_config": ["depth": 27, "hidden_size": 1152],
        "quantization": quantization,
        "quantization_config": quantization,
        "text_config": [
            "model_type": "qwen3_5_moe_text", "dtype": "bfloat16",
            "hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256,
            "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "full_attention_interval": 4,
            "head_dim": 256, "num_attention_heads": 16, "num_key_value_heads": 2,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "vocab_size": 248320,
            "max_position_embeddings": 262144, "rms_norm_eps": 0.000001,
            "tie_word_embeddings": false,
            "rope_parameters": ["rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25],
        ] as [String: Any],
    ]
    let data = try! JSONSerialization.data(withJSONObject: config)
    return String(decoding: data, as: UTF8.self)
}

private func qwen36MoeDFlash2DraftConfig() -> String {
    dflash2DraftConfig(hiddenSize: 2048)
        .replacingOccurrences(of: #""intermediate_size": 17408"#, with: #""intermediate_size": 6144"#)
        .replacingOccurrences(of: #""num_hidden_layers": 5"#, with: #""num_hidden_layers": 6"#)
        .replacingOccurrences(of: #""num_target_layers": 64"#, with: #""num_target_layers": 40"#)
        .replacingOccurrences(of: #""mask_token_id": 248070"#, with: #""mask_token_id": 248077"#)
        .replacingOccurrences(
            of: #""target_layer_ids": [5, 19, 33, 47, 61]"#,
            with: #""target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37]"#
        )
        .replacingOccurrences(
            of: "\"sliding_attention\"\n  ]",
            with: "\"sliding_attention\",\n    \"sliding_attention\"\n  ]"
        )
}

func temporaryDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("ironmlx-app-tests-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

@discardableResult
private func writeSnapshot(
    root: URL,
    repoID: String,
    configJSON: String
) throws -> URL {
    try writeVerifiedTestSnapshot(
        root: root,
        repoID: repoID,
        files: [
            "config.json": Data(configJSON.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
}

private func safetensorsFixture(dtype: String, byteCount: Int) throws -> Data {
    let header = try JSONSerialization.data(withJSONObject: [
        "weight": [
            "dtype": dtype,
            "shape": [byteCount],
            "data_offsets": [0, byteCount],
        ],
    ])
    var length = UInt64(header.count).littleEndian
    var data = Data(bytes: &length, count: MemoryLayout<UInt64>.size)
    data.append(header)
    data.append(Data(repeating: 0, count: byteCount))
    return data
}

private func qwen35Config(
    modelType: String,
    mtpLayers: Int,
    hiddenSize: Int = 2560
) -> String {
    """
    {
      "model_type": "\(modelType)",
      "text_config": {
        "hidden_size": \(hiddenSize),
        "intermediate_size": 9728,
        "num_hidden_layers": 36,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 256,
        "vocab_size": 151936,
        "rms_norm_eps": 0.000001,
        "attention_bias": false,
        "tie_word_embeddings": false,
        "full_attention_interval": 4,
        "linear_num_value_heads": 16,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mtp_num_hidden_layers": \(mtpLayers),
        "max_position_embeddings": 262144
      }
    }
    """
}

private let qwen38ReasoningTemplate = """
{% if message.reasoning_content is string %}
{% set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
{% if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}
{% if preserve_thinking is undefined or preserve_thinking is true %}
{% if enable_thinking is undefined or enable_thinking is true %}
{{ '<think>\\n' }}{{ '<think>\\n\\n</think>\\n\\n' }}
{% endif %}
"""

private func dflash2DraftConfig(hiddenSize: Int, blockSize: Int = 8) -> String {
    """
    {
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "dtype": "bfloat16",
      "hidden_act": "silu",
      "attention_bias": false,
      "is_causal": false,
      "hidden_size": \(hiddenSize),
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
        "block_size": \(blockSize),
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 248070,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [5, 19, 33, 47, 61]
      }
    }
    """
}

private func dflash2TargetConfig(bits: Int = 4) -> String {
    """
    {
      "model_type": "qwen3_5",
      "quantization": {
        "group_size": 64,
        "bits": \(bits),
        "mode": "affine"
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
        },
        "tie_word_embeddings": false
      }
    }
    """
}

private func qwen35MoeConfig(
    modelType: String,
    mtpLayers: Int,
    hiddenSize: Int = 2048,
    moeIntermediateSize: Int = 512
) -> String {
    """
    {
      "model_type": "\(modelType)",
      "text_config": {
        "model_type": "qwen3_5_moe_text",
        "hidden_size": \(hiddenSize),
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "rms_norm_eps": 0.000001,
        "attention_bias": false,
        "tie_word_embeddings": false,
        "full_attention_interval": 4,
        "linear_num_value_heads": 32,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": \(moeIntermediateSize),
        "shared_expert_intermediate_size": \(moeIntermediateSize),
        "mtp_num_hidden_layers": \(mtpLayers),
        "max_position_embeddings": 262144
      }
    }
    """
}

private func gemma4BaseConfig(
    modelType: String,
    textModelType: String,
    hiddenSize: Int
) -> String {
    """
    {
      "model_type": "\(modelType)",
      "text_config": {
        "model_type": "\(textModelType)",
        "hidden_size": \(hiddenSize),
        "num_hidden_layers": 42,
        "intermediate_size": 10240,
        "num_attention_heads": 8,
        "head_dim": 256,
        "global_head_dim": 512,
        "vocab_size": 262144,
        "vocab_size_per_layer_input": 262144,
        "num_key_value_heads": 2,
        "num_kv_shared_layers": 18,
        "hidden_size_per_layer_input": 256,
        "layer_types": [
          "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention", "sliding_attention", "full_attention",
          "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention", "sliding_attention", "full_attention"
        ],
        "tie_word_embeddings": true,
        "max_position_embeddings": 131072
      }
    }
    """
}

private func gemma4AssistantConfig(
    modelType: String,
    textModelType: String,
    backboneHiddenSize: Int
) -> String {
    """
    {
      "model_type": "\(modelType)",
      "backbone_hidden_size": \(backboneHiddenSize),
      "use_ordered_embeddings": true,
      "num_centroids": 2048,
      "centroid_intermediate_top_k": 32,
      "tie_word_embeddings": true,
      "text_config": {
        "model_type": "\(textModelType)",
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "intermediate_size": 2048,
        "num_attention_heads": 4,
        "head_dim": 256,
        "global_head_dim": 512,
        "vocab_size": 262144,
        "num_key_value_heads": 2,
        "num_kv_shared_layers": 4,
        "hidden_size_per_layer_input": 0,
        "layer_types": [
          "sliding_attention", "sliding_attention",
          "sliding_attention", "full_attention"
        ],
        "tie_word_embeddings": true
      }
    }
    """
}

@Test(arguments: [false, true], [false, true])
func localModelScannerReevaluatesDownloadedEmbeddingGemma2(quantized: Bool, vision: Bool) throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    var config: [String: Any] = [
        "model_type": "embedding_gemma2",
        "text_config": ["model_type": "embedding_gemma2_text", "dtype": "bfloat16",
                        "hidden_size": 512, "hidden_size_per_layer_input": 512,
                        "num_hidden_layers": 24, "embedding_dim": 768,
                        "max_position_embeddings": 262144,
                        "layer_types": Array(repeating: "sliding_attention", count: 24)]
    ]
    if vision { config["vision_config"] = ["model_type": "gemma4_vision"] }
    config["audio_config"] = ["model_type": "gemma4_audio"]
    if quantized { config["quantization"] = ["mode": "affine", "bits": 4, "group_size": 64] }
    let repo = "mlx-community/embeddinggemma-2-\(quantized ? "4bit" : "bf16")"
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: repo, files: [
        "config.json": try JSONSerialization.data(withJSONObject: config),
        "tokenizer.json": Data(#"{"version":"1.0"}"#.utf8),
        "tokenizer_config.json": Data("{}".utf8),
        "model.safetensors": Data("weights".utf8)
    ])
    var manifest = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    manifest.compatibility.modelType = "embedding_gemma2"
    manifest.compatibility.artifactRole = "download_only"
    manifest.compatibility.downloadOnly = true
    manifest.compatibility.runtimeSupportError = "Unsupported embedding_gemma2 architecture"
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: snapshot)
    let scanner = LocalModelScanner(rootURL: root)
    let model = try #require(scanner.scan().first)
    #expect(model.type == "embedding")
    #expect(model.readiness?.isLoadable == true)
    #expect(model.capabilities?.runtimeKind == "embedding")
    #expect(model.capabilities?.supportsKvCache == false)
    #expect(model.capabilities?.supportsVision == vision)
    #expect(model.capabilities?.supportsAudio == true)
    #expect(model.capabilities?.supportedSamplingParameters == [])
    #expect(scanner.maxPositionEmbeddings(for: repo) == 8192)
    #expect(scanner.resolveModelPath(for: repo) == snapshot.path)
    // Newly supported architecture must never bypass the snapshot file checks.
    try Data("changed weights".utf8).write(to: snapshot.appendingPathComponent("model.safetensors"))
    #expect(scanner.scan().first?.readiness?.isLoadable == false)
}

@Test func localModelScannerOffersQwen4EffortsAClientCanRequest() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    _ = try writeVerifiedTestSnapshot(
        root: root, repoID: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        files: [
            "config.json": Data(#"{"model_type":"qwen4_moe"}"#.utf8),
            "tokenizer_config.json": Data("{}".utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let reasoning = try #require(LocalModelScanner(rootURL: root).scan().first?.reasoning)
    // Agent configurations send each of these as `reasoning_effort`; the
    // template's own `off` is reached by turning thinking off instead.
    #expect(reasoning.nativeEfforts == ["low", "high", "xhigh"])
    #expect(reasoning.defaultEffort == "high")
    #expect(reasoning.supportsDisable)
}

@Test func localModelScannerReadsInklingVisionContextAndReasoning() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    _ = try writeVerifiedTestSnapshot(
        root: root, repoID: "mlx-community/Inkling-2-Mini-4bit",
        files: [
            "config.json": Data(#"{"model_type":"inkling2_loop","text_config":{"hidden_size":2304,"model_max_length":1048576},"vision_config":{"hidden_size":1024}}"#.utf8),
            "tokenizer_config.json": Data("{}".utf8),
            "chat_template.jinja": Data("<|message_model|><|content_thinking|><|content_text|>reasoning_effort".utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let model = try #require(LocalModelScanner(rootURL: root).scan().first)
    #expect(model.maxPositionEmbeddings == 1048576)
    #expect(model.reasoning?.nativeEfforts == ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    #expect(model.reasoning?.defaultEffort == "medium")
    #expect(model.capabilities?.supportsVision == true)
    #expect(model.capabilities?.supportsPromptLookup == false)
    #expect(model.capabilities?.supportsMtp == false)
}

@Test func localModelScannerReadsMuseGlimmerVisionContextAndReasoning() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    _ = try writeVerifiedTestSnapshot(
        root: root, repoID: "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
        files: [
            "config.json": Data(#"{"model_type":"muse_glimmer","text_config":{"hidden_size":6656,"max_position_embeddings":1048576},"vision_config":{"hidden_size":1536},"quantization":{"mode":"affine","bits":4,"group_size":64}}"#.utf8),
            "tokenizer_config.json": Data("{}".utf8),
            "chat_template.jinja": Data("<|start|>assistant to=self<|message|><atem:function_calls>reasoning_effort".utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    let model = try #require(LocalModelScanner(rootURL: root).scan().first)
    #expect(model.readiness?.isLoadable == true)
    #expect(model.type == "vlm")
    #expect(model.maxPositionEmbeddings == 1048576)
    #expect(model.reasoning?.nativeEfforts == ["low", "medium", "high", "xhigh"])
    #expect(model.reasoning?.defaultEffort == "xhigh")
    #expect(model.reasoning?.supportsDisable == true)
    #expect(model.capabilities?.supportsPromptLookup == false)
    #expect(model.capabilities?.supportsMtp == false)
}

@Test func localModelScannerOffersInklingDSparkOnlyWhenBundledWeightsArePresent() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repo = "mlx-community/Inkling-2-Mini-oQ4e-mtp"
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: repo, files: [
        "config.json": Data(#"{"model_type":"inkling2_loop","vision_config":{"hidden_size":1024},"quantization":{"mode":"affine","bits":4,"group_size":64,"model.embed":{"mode":"affine","bits":8,"group_size":64}},"mtp_config":{"markov_head_type":"rnn_hidden","block_size":8}}"#.utf8),
        "model.safetensors": Data("base".utf8),
    ])
    var manifest = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    manifest.compatibility.artifactRole = "download_only"
    manifest.compatibility.downloadOnly = true
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: snapshot)
    let scanner = LocalModelScanner(rootURL: root)
    let base = try #require(scanner.scan().first)
    #expect(base.readiness?.isLoadable == true)
    #expect(base.mtp?.status == "missing_bundled_draft")
    #expect(base.mtp?.candidates.isEmpty == true)
    #expect(base.capabilities?.supportsMtp == false)
    try Data("draft".utf8).write(to: snapshot.appendingPathComponent("mtp.safetensors"))
    try refreshTestSnapshotManifest(at: snapshot)
    let withDraft = try #require(scanner.scan().first)
    #expect(withDraft.capabilities?.supportsMtp == true)
    #expect(withDraft.mtp?.candidates.map(\.id) == [repo])
    #expect(withDraft.mtp?.candidates.first?.path == snapshot.path)
}

@Test(arguments: [false, true]) func flashNextUsesIndependentDraftRopeAndBF16Only(vision: Bool) throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let targetID = "mlx-community/Qwen3.8-Flash-Next-4bit"
    let draftID = "incoai/Qwen3.8-Flash-Next-DFlash2"
    let target = """
        {"model_type":"qwen4_exp","vision_config":{"hidden_size":1152},
         "quantization":{"mode":"affine","bits":4,"group_size":32},
         "text_config":{"hidden_size":2560,"num_hidden_layers":48,"hc_count":4,
           "num_experts":512,"num_experts_per_tok":10,"num_attention_heads":24,
           "num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
           "max_position_embeddings":262144,"rms_norm_eps":0.000001,
           "rope_parameters":{"rope_theta":10000000}}}
        """
    let draft = dflash2DraftConfig(hiddenSize: 2560)
        .replacingOccurrences(of: "17408", with: "7680")
        .replacingOccurrences(of: "\"num_target_layers\": 64", with: "\"num_target_layers\": 48")
        .replacingOccurrences(of: "10000000", with: "10000")
        .replacingOccurrences(of: "248070", with: "248077")
        .replacingOccurrences(of: "[5, 19, 33, 47, 61]", with: "[5, 15, 25, 35, 45]")
    let targetSnapshot = try writeVerifiedTestSnapshot(
        root: root, repoID: targetID,
        files: [
            "config.json": Data(
                (vision
                    ? target.replacingOccurrences(
                        of: "\"vision_config\":{\"hidden_size\":1152}",
                        with:
                            "\"vision_config\":{\"hidden_size\":1152,\"depth\":27,\"num_heads\":16,\"out_hidden_size\":2560,\"patch_size\":16,\"spatial_merge_size\":2}"
                    ) : target).utf8), "model.safetensors": Data("weights".utf8),
            "tokenizer.json": Data(#"{"version":"1.0"}"#.utf8),
            "tokenizer_config.json": Data("{}".utf8),
        ])
    var manifest = try ModelSnapshotVerifier().loadManifest(at: targetSnapshot)
    manifest.compatibility.downloadOnly = true
    manifest.compatibility.artifactRole = "download_only"
    manifest.compatibility.runtimeSupportError = "unsupported model_type: qwen4_exp"
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: targetSnapshot)
    _ = try writeSnapshot(root: root, repoID: draftID, configJSON: draft)
    _ = try writeSnapshot(
        root: root, repoID: "wrong/Flash-DFlash2",
        configJSON: draft.replacingOccurrences(of: "[5, 15, 25, 35, 45]", with: "[5, 16, 25, 35, 45]"))
    let scanner = LocalModelScanner(rootURL: root)
    let model = try #require(scanner.scan(loadedModels: []).first(where: { $0.id == targetID }))
    #expect(model.readiness?.isLoadable == true)
    #expect(try ModelSnapshotVerifier().loadManifest(at: targetSnapshot).compatibility.downloadOnly == true)
    #expect(model.dflash2?.targetFamily == "qwen38_flash_next")
    #expect(model.dflash2?.draftBitsOptions == [0])
    #expect(model.dflash2?.candidates.map(\.id) == [draftID])
    #expect(model.capabilities?.supportsVision == vision)
    #expect(model.capabilities?.supportsMtp == false)
    #expect(scanner.supportsActiveKvOffload(for: targetID) == false)
    // KV offload does not extend Flash's context: the load leaves the cap to
    // the backend, which keeps its default for Flash-Next.
    let parameters = ModelParameterStore(url: root.appendingPathComponent("parameters.json"))
    #expect(
        ModelLoadParameters.maxCacheCap(
            for: targetID, scanner: scanner, parameterStore: parameters, activeKvOffloadEnabled: true) == nil)
}

@Test func museGlimmerPairsOnlyWithItsQuantizedDraftAndRunsItsBlock() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let targetID = "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit"
    let draftID = "kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"
    let target = """
        {"model_type":"muse_glimmer","quantization":{"mode":"affine","bits":4,"group_size":64},
        "vision_config":{"hidden_size":1536},
        "text_config":{"hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":52,
          "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"vocab_size":202048,
          "max_position_embeddings":1048576,"rms_norm_eps":0.00001,
          "rope_parameters":{"rope_type":"default","rope_theta":500000.0}}}
        """
    let plain = dflash2DraftConfig(hiddenSize: 6656, blockSize: 16)
        .replacingOccurrences(of: "17408", with: "19968")
        .replacingOccurrences(of: "248320", with: "202048")
        .replacingOccurrences(of: "262144", with: "1048576")
        .replacingOccurrences(of: #""num_target_layers": 64"#, with: #""num_target_layers": 52"#)
        .replacingOccurrences(of: "0.000001", with: "0.00001")
        .replacingOccurrences(of: #""rope_theta": 10000000"#, with: #""rope_theta": 500000"#)
        .replacingOccurrences(of: "248070", with: "201818")
        .replacingOccurrences(of: "[5, 19, 33, 47, 61]", with: "[1, 13, 25, 37, 49]")
    let draft = plain.replacingOccurrences(
        of: #""model_type": "qwen3","#,
        with: #""model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},"#)
    #expect(draft != plain)
    try writeVerifiedTestSnapshot(root: root, repoID: targetID, files: [
        "config.json": Data(target.utf8), "model.safetensors": Data("weights".utf8),
        "tokenizer.json": Data("{}".utf8), "tokenizer_config.json": Data("{}".utf8),
    ])
    _ = try writeSnapshot(root: root, repoID: draftID, configJSON: draft)
    _ = try writeSnapshot(root: root, repoID: "wrong/unquantized", configJSON: plain)
    _ = try writeSnapshot(
        root: root, repoID: "wrong/eight-bit",
        configJSON: draft.replacingOccurrences(of: #""bits": 4"#, with: #""bits": 8"#))
    // Its publisher's draft: packed 4-bit codes in groups of 256.
    let packedID = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"
    let packed = plain.replacingOccurrences(
        of: #""model_type": "qwen3","#,
        with: #""model_type": "qwen3", "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256, "format": "packed"},"#)
    #expect(packed != plain)
    // An earlier build downloaded it for file use only.
    let packedFolder = try writeSnapshot(root: root, repoID: packedID, configJSON: packed)
    var packedManifest = try ModelSnapshotVerifier().loadManifest(at: packedFolder)
    packedManifest.compatibility.downloadOnly = true
    packedManifest.compatibility.artifactRole = ModelArtifactRole.dflash2Drafter
    try ModelDownloadStore(rootURL: root).writeManifest(packedManifest, to: packedFolder)
    _ = try writeSnapshot(
        root: root, repoID: "wrong/packed-groups",
        configJSON: packed.replacingOccurrences(of: #""group_size": 256"#, with: #""group_size": 128"#))
    let scanner = LocalModelScanner(rootURL: root)
    let model = try #require(scanner.scan().first { $0.id == targetID })
    #expect(model.dflash2?.targetFamily == "muse_glimmer_affine4")
    #expect(Set(model.dflash2?.candidates.map(\.id) ?? []) == [draftID, packedID])
    #expect(model.dflash2?.draftBitsOptions == [4])
    #expect(model.dflash2?.blockSizeCap == 16)
    let runtime = try #require(try ModelDFlash2RuntimeResolver.runtime(
        for: targetID, useDFlash2: true, scanner: scanner,
        parameterStore: ModelParameterStore(url: root.appendingPathComponent("parameters.json"))))
    #expect(runtime.blockSize == 16)
    #expect(runtime.draftBits == 4)
}

@Test func qwen4AffinePairsOnlyWithItsCausalDraft() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let targetID = "mlx-community/Qwen4-35B-A3B-4bit"
    let draftID = "incoai/Qwen4-35B-A3B-DFlash2"
    let target = """
        {"model_type":"qwen4_moe","quantization":{"mode":"affine","bits":4,"group_size":64},
        "text_config":{"hidden_size":2048,"num_hidden_layers":40,"hc_count":4,
          "num_experts":256,"num_experts_per_tok":8,"num_attention_heads":16,
          "num_key_value_heads":2,"head_dim":256,"vocab_size":248320,"mtp_num_hidden_layers":1,
          "max_position_embeddings":1048576,"rms_norm_eps":0.000001,
          "rope_parameters":{"rope_theta":10000000}}}
        """
    let draft = dflash2DraftConfig(hiddenSize: 2048)
        .replacingOccurrences(of: "17408", with: "6144")
        .replacingOccurrences(of: "262144", with: "1048576")
        .replacingOccurrences(of: #""num_target_layers": 64"#, with: #""num_target_layers": null"#)
        .replacingOccurrences(of: #""is_causal": false"#, with: #""is_causal": true"#)
        .replacingOccurrences(of: #""num_attention_heads": 32"#, with: #""num_attention_heads": 16"#)
        .replacingOccurrences(of: #""num_key_value_heads": 8"#, with: #""num_key_value_heads": 2"#)
        .replacingOccurrences(of: "248070", with: "248077")
        .replacingOccurrences(of: "[5, 19, 33, 47, 61]", with: "[19, 23, 27, 31, 35]")
    let mixedID = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    for id in [targetID, mixedID] {
        let config = id == targetID ? target : target.replacingOccurrences(
            of: #""group_size":64"#, with: #""group_size":64,"language_model.lm_head":{"bits":6,"group_size":64,"mode":"affine"}"#)
        try writeVerifiedTestSnapshot(root: root, repoID: id, files: [
            "config.json": Data(config.utf8), "model.safetensors": Data("weights".utf8),
            id == targetID ? "tokenizer.json" : "tiktoken.model": Data("{}".utf8),
            "tokenizer_config.json": Data("{}".utf8)
        ])
    }
    let folder = try writeSnapshot(root: root, repoID: draftID, configJSON: draft)
    var manifest = try ModelSnapshotVerifier().loadManifest(at: folder)
    manifest.compatibility.downloadOnly = true
    manifest.compatibility.artifactRole = ModelArtifactRole.dflash2Drafter
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: folder)
    try writeSnapshot(root: root, repoID: "wrong/taps", configJSON:
        draft.replacingOccurrences(of: "[19, 23", with: "[18, 23"))
    try writeSnapshot(root: root, repoID: "wrong/noncausal", configJSON:
        draft.replacingOccurrences(of: "true", with: "false").replacingOccurrences(of: "null", with: "40"))
    let models = LocalModelScanner(rootURL: root).scan()
    let model = try #require(models.first { $0.id == targetID })
    #expect(model.readiness?.isLoadable == true)
    #expect(model.capabilities?.supportsMtp == false)
    #expect(model.dflash2?.candidates.map(\.id) == [draftID])
    #expect(model.dflash2?.draftBitsOptions == [4, 0])
    let existing = try #require(models.first { $0.id == mixedID })
    #expect(existing.dflash2 == nil)
}

@Test func explicitFileBindingTakesPrecedenceAndCannotEnableInference() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: "org/paired", files: [
        "config.json": Data(#"{"model_type":"llama"}"#.utf8),
        "separator_config.json": Data(#"{"model_type":"bandit_v2"}"#.utf8),
        "separator.safetensors": Data("weights".utf8)
    ])
    var manifest = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    manifest.modelFiles = [.init(config: "separator_config.json", weights: ["separator.safetensors"])]
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: snapshot)
    let row = try #require(LocalModelScanner(rootURL: root).scan().first)
    #expect(row.type == "audio_separation")
    #expect(row.readiness?.isLoadable == false)
    #expect(row.capabilities == nil)
}

@Test func fileOnlyWeightsUseSafetensorsMetadataWithoutGuessingTextGeneration() throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let header = Data(#"{"__metadata__":{"model_type":"htdemucs"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.utf8)
    let bytes = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header + Data(count: 4)
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: "org/weights", files: ["model.safetensors": bytes])
    var manifest = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    manifest.compatibility = .init(modelType: "unknown", artifactRole: "download_only", downloadOnly: true)
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: snapshot)
    let row = try #require(LocalModelScanner(rootURL: root).scan().first)
    #expect(row.type == "audio_separation")
    #expect(row.readiness?.reasonCode == "download_only_model")
    #expect(row.capabilities == nil)
}
