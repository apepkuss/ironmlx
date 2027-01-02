import Foundation

public struct LocalModelQuantization: Codable, Equatable, Sendable {
    public var kind: String
    public var label: String
    public var bits: Int?
    public var groupSize: Int?
    public var dtype: String?
    public var mixedBits: [Int]

    public init(
        kind: String,
        label: String,
        bits: Int? = nil,
        groupSize: Int? = nil,
        dtype: String? = nil,
        mixedBits: [Int] = []
    ) {
        self.kind = kind
        self.label = label
        self.bits = bits
        self.groupSize = groupSize
        self.dtype = dtype
        self.mixedBits = mixedBits
    }

    enum CodingKeys: String, CodingKey {
        case kind
        case label
        case bits
        case groupSize = "group_size"
        case dtype
        case mixedBits = "mixed_bits"
    }
}

public struct LocalModelReadiness: Codable, Equatable, Sendable {
    public var status: String
    public var reasonCode: String?
    public var message: String?
    public var missingFiles: [String]

    public init(
        status: String = "ready",
        reasonCode: String? = nil,
        message: String? = nil,
        missingFiles: [String] = []
    ) {
        self.status = status
        self.reasonCode = reasonCode
        self.message = message
        self.missingFiles = missingFiles
    }

    public var isLoadable: Bool {
        status == "ready"
    }

    enum CodingKeys: String, CodingKey {
        case status
        case reasonCode = "reason_code"
        case message
        case missingFiles = "missing_files"
    }
}

public struct LocalModelDownloadInfo: Codable, Equatable, Sendable {
    public struct File: Codable, Equatable, Sendable {
        public var path: String
        public var size: Int64
    }
    public var files: [File]
    public var externalResources: [String]

    enum CodingKeys: String, CodingKey {
        case files
        case externalResources = "external_resources"
    }
}

public struct LocalDecisionMetadata: Codable, Equatable, Sendable {
    public var headMaxLen: Int
    public var temperature: [Double]
    public var temperatureByOptions: [String: Double]

    enum CodingKeys: String, CodingKey {
        case headMaxLen = "head_max_len"
        case temperature
        case temperatureByOptions = "temperature_by_options"
    }

    static func read(from snapshot: URL) -> Self? {
        guard let data = try? Data(contentsOf: snapshot.appendingPathComponent("rl_agent_config.json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let head = json["head_max_len"] as? Int,
              let maxLen = json["max_len"] as? Int, head > 4, head < maxLen,
              let temperatures = json["temperature"] as? [Double], temperatures.count == 3
        else { return nil }
        let buckets = json["temperature_by_options"] as? [String: Double] ?? [:]
        guard (temperatures + Array(buckets.values)).allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
        return Self(headMaxLen: head, temperature: temperatures.map { min(5, max(0.5, $0)) },
                    temperatureByOptions: buckets.mapValues { min(5, max(0.5, $0)) })
    }
}

public struct LocalTTSMetadata: Codable, Equatable, Sendable {
    public var supportedLanguages: [String]
    public var maxTextTokens: Int?
    public var maxAudioTokens: Int?
    public var outputSampleRateHz: Int?

    enum CodingKeys: String, CodingKey {
        case supportedLanguages = "supported_languages"
        case maxTextTokens = "max_text_tokens"
        case maxAudioTokens = "max_audio_tokens"
        case outputSampleRateHz = "output_sample_rate_hz"
    }

    static func read(config: [String: Any]) -> Self? {
        if BreezeTTSModelSupport.isSupported(config) {
            return Self(supportedLanguages: ["zh", "en"], maxTextTokens: config["max_position_embeddings"] as? Int,
                        maxAudioTokens: nil, outputSampleRateHz: 24000)
        }
        let supportedLanguages = (config["supported_languages"] as? [Any])?
            .compactMap { value -> String? in
                guard let code = value as? String else { return nil }
                let normalized = code.trimmingCharacters(in: .whitespacesAndNewlines)
                return normalized.isEmpty ? nil : normalized
            } ?? []
        let gpt = config["gpt"] as? [String: Any]
        let maxTextTokens = positiveInteger(gpt?["max_text_tokens"])
        let maxAudioTokens = positiveInteger(gpt?["max_mel_tokens"])
        let s2mel = config["s2mel"] as? [String: Any]
        let preprocess = s2mel?["preprocess_params"] as? [String: Any]
        let outputSampleRateHz = positiveInteger(preprocess?["sr"])
        guard !supportedLanguages.isEmpty
                || maxTextTokens != nil
                || maxAudioTokens != nil
                || outputSampleRateHz != nil
        else { return nil }
        return Self(
            supportedLanguages: Array(supportedLanguages.prefix(64)),
            maxTextTokens: maxTextTokens,
            maxAudioTokens: maxAudioTokens,
            outputSampleRateHz: outputSampleRateHz
        )
    }

    private static func positiveInteger(_ value: Any?) -> Int? {
        let number: Int?
        switch value {
        case let value as Int: number = value
        case let value as NSNumber:
            let raw = value.doubleValue
            guard raw.isFinite, raw.rounded(.towardZero) == raw, raw <= Double(Int.max) else {
                return nil
            }
            number = Int(raw)
        default: number = nil
        }
        guard let number, number > 0 else { return nil }
        return number
    }
}

public struct LocalModelReasoningMetadata: Codable, Equatable, Sendable {
    public var nativeEfforts: [String]
    public var defaultEffort: String?
    public var supportsDisable: Bool
    public var source: String

    public init(
        nativeEfforts: [String],
        defaultEffort: String? = nil,
        supportsDisable: Bool,
        source: String
    ) {
        self.nativeEfforts = nativeEfforts
        self.defaultEffort = defaultEffort
        self.supportsDisable = supportsDisable
        self.source = source
    }

    enum CodingKeys: String, CodingKey {
        case nativeEfforts = "native_efforts"
        case defaultEffort = "default_effort"
        case supportsDisable = "supports_disable"
        case source
    }
}

public struct LocalModel: Codable, Equatable, Sendable {
    public var asrDefaults: BackendASRSettings?
    public var id: String
    public var repoID: String
    public var displayName: String?
    public var source: String
    public var type: String
    public var architecture: String?
    public var capabilities: BackendModelCapabilities?
    public var sizeMB: Double
    public var loaded: Bool
    public var pinned: Bool
    public var maxPositionEmbeddings: Int?
    public var effectiveMaxTokens: Int?
    public var generationDefaults: BackendSamplingDefaults?
    public var mtp: LocalModelMtpInfo?
    public var dflash2: LocalModelDFlash2Info?
    public var quantization: LocalModelQuantization?
    public var readiness: LocalModelReadiness?
    public var integrity: ModelIntegrityStatus?
    public var downloadInfo: LocalModelDownloadInfo?
    public var reasoning: LocalModelReasoningMetadata?
    public var decisionMetadata: LocalDecisionMetadata?
    public var ttsMetadata: LocalTTSMetadata?

    public init(
        id: String,
        repoID: String,
        displayName: String? = nil,
        source: String,
        type: String = "llm",
        architecture: String? = nil,
        capabilities: BackendModelCapabilities? = nil,
        sizeMB: Double,
        loaded: Bool = false,
        pinned: Bool = false,
        maxPositionEmbeddings: Int? = nil,
        effectiveMaxTokens: Int? = nil,
        generationDefaults: BackendSamplingDefaults? = nil,
        mtp: LocalModelMtpInfo? = nil,
        dflash2: LocalModelDFlash2Info? = nil,
        quantization: LocalModelQuantization? = nil,
        readiness: LocalModelReadiness? = nil,
        integrity: ModelIntegrityStatus? = nil,
        reasoning: LocalModelReasoningMetadata? = nil,
        decisionMetadata: LocalDecisionMetadata? = nil,
        ttsMetadata: LocalTTSMetadata? = nil,
        downloadInfo: LocalModelDownloadInfo? = nil
    ) {
        self.id = id
        self.repoID = repoID
        self.displayName = displayName
        self.source = source
        self.type = type
        self.architecture = architecture
        self.capabilities = capabilities
        self.asrDefaults = capabilities?.runtimeKind == "asr" ? .qwen3Defaults : nil
        self.sizeMB = sizeMB
        self.loaded = loaded
        self.pinned = pinned
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.effectiveMaxTokens = effectiveMaxTokens
        self.generationDefaults = generationDefaults
        self.mtp = mtp
        self.dflash2 = dflash2
        self.quantization = quantization
        self.readiness = readiness
        self.integrity = integrity
        self.downloadInfo = downloadInfo
        self.reasoning = reasoning
        self.decisionMetadata = decisionMetadata
        self.ttsMetadata = ttsMetadata
    }

    enum CodingKeys: String, CodingKey {
        case id
        case repoID = "repo_id"
        case displayName = "display_name"
        case source
        case type
        case architecture
        case capabilities
        case sizeMB = "size_mb"
        case loaded
        case pinned
        case maxPositionEmbeddings = "max_position_embeddings"
        case effectiveMaxTokens = "effective_max_tokens"
        case generationDefaults = "generation_defaults"
        case asrDefaults = "asr_defaults"
        case mtp
        case dflash2
        case quantization
        case readiness
        case integrity
        case reasoning
        case decisionMetadata = "decision_metadata"
        case ttsMetadata = "tts_metadata"
        case downloadInfo = "download_info"
    }

    public var isBlockDiffusion: Bool {
        capabilities?.runtimeKind == "block_diffusion" || type == "block_diffusion_vlm"
    }
}

private enum LocalModelArtifactKind {
    case base
    case mtp
    case dflash2Draft
}

private struct LocalModelArtifact {
    var model: LocalModel
    var kind: LocalModelArtifactKind
    var path: URL
    var signature: MtpCompatibilitySignature?
    var dflash2Signature: DFlash2CompatibilitySignature?

    var mtpCandidate: LocalMtpCandidate {
        LocalMtpCandidate(
            id: model.id,
            repoID: model.repoID,
            source: model.source,
            sizeMB: model.sizeMB,
            path: path.path,
            reasonCode: signature == nil ? "mtp_invalid_config" : nil
        )
    }

    var dflash2Candidate: LocalDFlash2Candidate {
        LocalDFlash2Candidate(
            id: model.id,
            repoID: model.repoID,
            source: model.source,
            sizeMB: model.sizeMB,
            path: path.path,
            blockSize: dflash2Signature?.blockSize,
            reasonCode: dflash2Signature == nil ? "dflash2_invalid_config" : nil
        )
    }
}

private struct SnapshotInspection {
    var path: URL
    var config: [String: Any]
    var artifactRole: String?
    var capabilityType: String
    var readiness: LocalModelReadiness
    var quantization: LocalModelQuantization
}

private struct QuantizationInspection {
    var quantization: LocalModelQuantization
    var missingFiles: [String]
    var unsupportedReason: String?
}

private extension LocalModel {
    func artifact(
        kind: LocalModelArtifactKind,
        path: URL,
        signature: MtpCompatibilitySignature?,
        dflash2Signature: DFlash2CompatibilitySignature?
    ) -> LocalModelArtifact {
        LocalModelArtifact(
            model: self,
            kind: kind,
            path: path,
            signature: signature,
            dflash2Signature: dflash2Signature
        )
    }
}

private struct DFlash2CompatibilitySignature: Equatable {
    var role: String
    var flashDraftRecipe: Bool = false
    var qwen4DraftRecipe: Bool = false
    /// Precision of a draft published quantized; nil for a BF16 one.
    var draftQuantizationBits: Int? = nil
    /// Target family (`qwen35_dense` or `qwen36_moe`); nil for drafts.
    var targetFamily: String? = nil
    var hiddenSize: Int?
    var intermediateSize: Int?
    var vocabSize: Int?
    var maxPositionEmbeddings: Int?
    var targetLayerCount: Int?
    var rmsNormEps: Double?
    var ropeTheta: Double?
    var blockSize: Int?
    var targetLayerIDs: [Int]

    func isDraftCompatible(withTarget target: Self) -> Bool {
        // Muse Glimmer's draft is published in 4-bit; the others in BF16, which
        // the backend quantizes at load.
        guard role == "draft", target.role == "target",
              qwen4DraftRecipe == (target.targetFamily == "qwen4_affine4"),
              draftQuantizationBits == (target.targetFamily == "muse_glimmer_affine4" ? 4 : nil) else {
            return false
        }
        // Draft and target FFN widths are unrelated (a dense draft MLP and an
        // expert FFN), so only the shared hidden space and target geometry
        // the draft consumes are compared.
        let ropeCompatible =
            target.targetFamily == "qwen38_flash_next"
            ? flashDraftRecipe && floatValuesMatch(ropeTheta, 10000)
                && floatValuesMatch(target.ropeTheta, 10000000)
            : floatValuesMatch(ropeTheta, target.ropeTheta)
        return hiddenSize == target.hiddenSize
            && vocabSize == target.vocabSize
            && maxPositionEmbeddings == target.maxPositionEmbeddings
            && targetLayerCount == target.targetLayerCount
            && floatValuesMatch(rmsNormEps, target.rmsNormEps)
            && ropeCompatible
            && blockSize.map { $0 >= 2 } == true
            && !targetLayerIDs.isEmpty
            && targetLayerIDs.allSatisfy { layer in
                layer >= 0 && targetLayerCount.map { layer < $0 } == true
            }
    }

    private func floatValuesMatch(_ lhs: Double?, _ rhs: Double?) -> Bool {
        guard let lhs, let rhs else {
            return false
        }
        return Float(lhs) == Float(rhs)
    }
}

private struct MtpCompatibilitySignature: Equatable {
    var supportsMtp: Bool
    var family: String
    var lineage: String?
    var hiddenSize: Int?
    var intermediateSize: Int?
    var moeIntermediateSize: Int?
    var sharedExpertIntermediateSize: Int?
    var numExperts: Int?
    var numExpertsPerTok: Int?
    var normTopkProb: Bool
    var numAttentionHeads: Int?
    var numKeyValueHeads: Int?
    var headDim: Int?
    var vocabSize: Int?
    var rmsNormEps: Double?
    var attentionBias: Bool
    var tieWordEmbeddings: Bool
    var fullAttentionInterval: Int?
    var linearNumValueHeads: Int
    var linearNumKeyHeads: Int
    var linearKeyHeadDim: Int
    var linearValueHeadDim: Int
    var linearConvKernelDim: Int
    var hasSlidingAttention: Bool
    var hasFullAttention: Bool

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.family == rhs.family
            && lhs.lineage == rhs.lineage
            && lhs.hiddenSize == rhs.hiddenSize
            && lhs.intermediateSize == rhs.intermediateSize
            && lhs.moeIntermediateSize == rhs.moeIntermediateSize
            && lhs.sharedExpertIntermediateSize == rhs.sharedExpertIntermediateSize
            && lhs.numExperts == rhs.numExperts
            && lhs.numExpertsPerTok == rhs.numExpertsPerTok
            && lhs.normTopkProb == rhs.normTopkProb
            && lhs.numAttentionHeads == rhs.numAttentionHeads
            && lhs.numKeyValueHeads == rhs.numKeyValueHeads
            && lhs.headDim == rhs.headDim
            && lhs.vocabSize == rhs.vocabSize
            && lhs.rmsNormEps == rhs.rmsNormEps
            && lhs.attentionBias == rhs.attentionBias
            && lhs.tieWordEmbeddings == rhs.tieWordEmbeddings
            && lhs.fullAttentionInterval == rhs.fullAttentionInterval
            && lhs.linearNumValueHeads == rhs.linearNumValueHeads
            && lhs.linearNumKeyHeads == rhs.linearNumKeyHeads
            && lhs.linearKeyHeadDim == rhs.linearKeyHeadDim
            && lhs.linearValueHeadDim == rhs.linearValueHeadDim
            && lhs.linearConvKernelDim == rhs.linearConvKernelDim
            && lhs.hasSlidingAttention == rhs.hasSlidingAttention
            && lhs.hasFullAttention == rhs.hasFullAttention
    }

    func isMtpCandidateCompatible(withBase base: Self) -> Bool {
        guard base.supportsMtp,
              !supportsMtp,
              let lineage,
              let baseLineage = base.lineage,
              lineage == baseLineage else {
            return false
        }
        return family == base.family
            && hiddenSize == base.hiddenSize
            && intermediateSize == base.intermediateSize
            && moeIntermediateSize == base.moeIntermediateSize
            && sharedExpertIntermediateSize == base.sharedExpertIntermediateSize
            && numExperts == base.numExperts
            && numExpertsPerTok == base.numExpertsPerTok
            && normTopkProb == base.normTopkProb
            && numAttentionHeads == base.numAttentionHeads
            && numKeyValueHeads == base.numKeyValueHeads
            && headDim == base.headDim
            && vocabSize == base.vocabSize
            && rmsNormEps == base.rmsNormEps
            && attentionBias == base.attentionBias
            && tieWordEmbeddings == base.tieWordEmbeddings
            && fullAttentionInterval == base.fullAttentionInterval
            && linearNumValueHeads == base.linearNumValueHeads
            && linearNumKeyHeads == base.linearNumKeyHeads
            && linearKeyHeadDim == base.linearKeyHeadDim
            && linearValueHeadDim == base.linearValueHeadDim
            && linearConvKernelDim == base.linearConvKernelDim
            && (!base.hasSlidingAttention || hasSlidingAttention)
            && (!base.hasFullAttention || hasFullAttention)
    }
}

public struct LocalModelMtpInfo: Codable, Equatable, Sendable {
    public var status: String
    public var enabled: Bool
    public var candidates: [LocalMtpCandidate]
    public var incompatibleCandidates: [LocalMtpCandidate]

    public init(
        status: String,
        enabled: Bool = false,
        candidates: [LocalMtpCandidate] = [],
        incompatibleCandidates: [LocalMtpCandidate] = []
    ) {
        self.status = status
        self.enabled = enabled
        self.candidates = candidates
        self.incompatibleCandidates = incompatibleCandidates
    }

    enum CodingKeys: String, CodingKey {
        case status
        case enabled
        case candidates
        case incompatibleCandidates = "incompatible_candidates"
    }
}

public struct LocalMtpCandidate: Codable, Equatable, Sendable {
    public var id: String
    public var repoID: String
    public var source: String
    public var sizeMB: Double
    public var path: String
    public var reasonCode: String?

    public init(
        id: String,
        repoID: String,
        source: String,
        sizeMB: Double,
        path: String,
        reasonCode: String? = nil
    ) {
        self.id = id
        self.repoID = repoID
        self.source = source
        self.sizeMB = sizeMB
        self.path = path
        self.reasonCode = reasonCode
    }

    enum CodingKeys: String, CodingKey {
        case id
        case repoID = "repo_id"
        case source
        case sizeMB = "size_mb"
        case path
        case reasonCode = "reason_code"
    }
}

public struct LocalModelDFlash2Info: Codable, Equatable, Sendable {
    public static let denseDraftBitsOptions = [4, 8, 0]
    /// Qwen3.6 MoE and Qwen4 MoE targets are qualified with the BF16 draft
    /// quantized at load to 4-bit (the default, listed first, as the
    /// backend's own default is) and with BF16 itself.
    public static let moeDraftBitsOptions = [4, 0]
    /// Widest proposal block a target runs when its family names no other.
    public static let defaultBlockSizeCap = 8

    public var status: String
    public var enabled: Bool
    public var candidates: [LocalDFlash2Candidate]
    public var incompatibleCandidates: [LocalDFlash2Candidate]
    /// `qwen35_dense` or `qwen36_moe`.
    public var targetFamily: String?
    /// Draft precisions the target is qualified with (0 = BF16).
    public var draftBitsOptions: [Int]?
    /// The draft checkpoint's block size is used up to this width.
    public var blockSizeCap: Int?

    public init(
        status: String,
        enabled: Bool = false,
        candidates: [LocalDFlash2Candidate] = [],
        incompatibleCandidates: [LocalDFlash2Candidate] = [],
        targetFamily: String? = nil,
        draftBitsOptions: [Int]? = nil,
        blockSizeCap: Int? = nil
    ) {
        self.status = status
        self.enabled = enabled
        self.candidates = candidates
        self.incompatibleCandidates = incompatibleCandidates
        self.targetFamily = targetFamily
        self.draftBitsOptions = draftBitsOptions
        self.blockSizeCap = blockSizeCap
    }

    enum CodingKeys: String, CodingKey {
        case status
        case enabled
        case candidates
        case incompatibleCandidates = "incompatible_candidates"
        case targetFamily = "target_family"
        case draftBitsOptions = "draft_bits_options"
        case blockSizeCap = "block_size_cap"
    }
}

public struct LocalDFlash2Candidate: Codable, Equatable, Sendable {
    public var id: String
    public var repoID: String
    public var source: String
    public var sizeMB: Double
    public var path: String
    public var blockSize: Int?
    public var reasonCode: String?

    public init(
        id: String,
        repoID: String,
        source: String,
        sizeMB: Double,
        path: String,
        blockSize: Int? = nil,
        reasonCode: String? = nil
    ) {
        self.id = id
        self.repoID = repoID
        self.source = source
        self.sizeMB = sizeMB
        self.path = path
        self.blockSize = blockSize
        self.reasonCode = reasonCode
    }

    enum CodingKeys: String, CodingKey {
        case id
        case repoID = "repo_id"
        case source
        case sizeMB = "size_mb"
        case path
        case blockSize = "block_size"
        case reasonCode = "reason_code"
    }
}

public struct LocalModelScanner: Sendable {
    public var rootURL: URL
    /// Called at the start of every scan of the whole model store.
    var onFullScan: (@Sendable () -> Void)?
    /// Called at the start of every `audioResources(for:execution:)`.
    var onAudioResourceCheck: (@Sendable () -> Void)?

    public init(rootURL: URL = IronMLXDataRoot.url) {
        self.rootURL = rootURL
    }

    public func audioResources(
        for reference: String,
        execution: BackendAudioExecutionSettings? = nil
    ) throws -> BackendAudioResources? {
        onAudioResourceCheck?()
        guard let model = scannedModelWithoutPairing(for: reference), model.type == "tts" else { return nil }
        guard model.readiness?.isLoadable == true else {
            throw AudioResourceError.invalid(model.readiness?.message ?? "model is not ready")
        }
        if model.architecture == "breeze-tts" || model.architecture == "breeze_tts" {
            guard let execution else { return nil }
            return BackendAudioResources(derivedResources: "", resourceLock: "", wetextFsts: "", unidicDir: "", execution: execution)
        }
        var resources = try AudioResourcePreparationService(rootURL: rootURL).readyConfiguration()
        resources.execution = execution
        return resources
    }

    private func audioReadiness(manifest: ModelSnapshotManifest) -> LocalModelReadiness {
        do {
            let profile = try AudioResourceProfile()
            let actual = Dictionary(uniqueKeysWithValues: manifest.files.map { ($0.path, $0) })
            guard profile.source.files.allSatisfy({ file in
                actual[file.path]?.size == file.bytes && actual[file.path]?.sha256 == file.sha256
            }) else {
                return LocalModelReadiness(status: "unsupported", reasonCode: "unsupported_audio_profile",
                                           message: "This IndexTTS snapshot does not match the supported resource profile.")
            }
            _ = try AudioResourcePreparationService(rootURL: rootURL).readyConfiguration()
            return LocalModelReadiness()
        } catch {
            return LocalModelReadiness(status: "incomplete", reasonCode: "audio_resources_missing",
                                       message: "Prepare the speech resources to load this model. \(error.localizedDescription)")
        }
    }

    public func scan(loadedModel: String? = nil) -> [LocalModel] {
        let loadedModels = loadedModel.map { Set([$0]) } ?? []
        return scan(loadedModels: loadedModels)
    }

    public func scan(loadedModels: Set<String>) -> [LocalModel] {
        scan(loadedModels: loadedModels, pinnedModels: [], mtpEnabledModels: [])
    }

    public func scan(loadedModels: Set<String>, mtpEnabledModels: Set<String>) -> [LocalModel] {
        scan(loadedModels: loadedModels, pinnedModels: [], mtpEnabledModels: mtpEnabledModels)
    }

    public func scan(
        loadedModels: Set<String>,
        pinnedModels: Set<String>,
        mtpEnabledModels: Set<String>,
        dflash2EnabledModels: Set<String> = []
    ) -> [LocalModel] {
        onFullScan?()
        var artifacts: [LocalModelArtifact] = []
        for (provider, source) in Self.scannedProviders {
            artifacts += scanCacheDirectory(
                ModelRepositoryLayout.providerRoot(rootURL: rootURL, provider: provider),
                provider: provider,
                source: source,
                loadedModels: loadedModels,
                pinnedModels: pinnedModels
            )
        }

        let mtpArtifacts = artifacts.filter {
            $0.kind == .mtp && $0.model.readiness?.isLoadable != false
        }
        let mtpCandidates = mtpArtifacts.map(\.mtpCandidate)
        let dflash2Artifacts = artifacts.filter {
            $0.kind == .dflash2Draft && $0.model.readiness?.isLoadable != false
        }
        let dflash2Candidates = dflash2Artifacts.map(\.dflash2Candidate)
        return artifacts
            .filter { $0.kind == .base }
            .map { artifact in
                var model = artifact.model
                if model.readiness?.isLoadable == true,
                   let candidate = bundledMtpDraft(model: model, snapshot: artifact.path) {
                    let enabled = mtpEnabledModels.contains(model.id)
                    model.capabilities?.supportsMtp = true
                    model.capabilities?.supportsSpeculativeDecoding = true
                    model.mtp = LocalModelMtpInfo(
                        status: enabled ? "enabled" : "available",
                        enabled: enabled, candidates: [candidate]
                    )
                } else if model.readiness?.isLoadable == true,
                          model.source == "hf",
                          model.repoID == "mlx-community/Inkling-2-Mini-oQ4e-mtp" {
                    model.mtp = LocalModelMtpInfo(status: "missing_bundled_draft")
                }
                if let baseSignature = artifact.signature, baseSignature.supportsMtp {
                    let compatible = mtpArtifacts
                        .filter { $0.signature?.isMtpCandidateCompatible(withBase: baseSignature) == true }
                        .map(\.mtpCandidate)
                        .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
                    let incompatible = mtpCandidates
                        .filter { candidate in !compatible.contains(where: { $0.id == candidate.id }) }
                        .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
                    if !compatible.isEmpty {
                        let enabled = mtpEnabledModels.contains(model.id)
                        model.mtp = LocalModelMtpInfo(
                            status: enabled ? "enabled" : "available",
                            enabled: enabled,
                            candidates: compatible
                        )
                    } else if !incompatible.isEmpty {
                        model.mtp = LocalModelMtpInfo(status: "incompatible", incompatibleCandidates: incompatible)
                    }
                }
                if let targetSignature = artifact.dflash2Signature,
                   targetSignature.role == "target" {
                    let compatible = dflash2Artifacts
                        .filter {
                            $0.dflash2Signature?.isDraftCompatible(withTarget: targetSignature) == true
                        }
                        .map(\.dflash2Candidate)
                        .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
                    let incompatible = dflash2Candidates
                        .filter { candidate in
                            !compatible.contains(where: { $0.id == candidate.id })
                        }
                        .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
                    let family = targetSignature.targetFamily
                    let draftBitsOptions =
                        family == "qwen38_flash_next"
                        ? [0]
                        : family == "muse_glimmer_affine4"
                            ? [4]
                        : family == "qwen36_moe" || family == "qwen4_affine4"
                            ? LocalModelDFlash2Info.moeDraftBitsOptions
                        : LocalModelDFlash2Info.denseDraftBitsOptions
                    let blockSizeCap =
                        family == "muse_glimmer_affine4" ? 16 : LocalModelDFlash2Info.defaultBlockSizeCap
                    if !compatible.isEmpty {
                        let enabled = dflash2EnabledModels.contains(model.id)
                        model.dflash2 = LocalModelDFlash2Info(
                            status: enabled ? "enabled" : "available",
                            enabled: enabled,
                            candidates: compatible,
                            targetFamily: family,
                            draftBitsOptions: draftBitsOptions,
                            blockSizeCap: blockSizeCap
                        )
                    } else if !incompatible.isEmpty {
                        model.dflash2 = LocalModelDFlash2Info(
                            status: "incompatible",
                            incompatibleCandidates: incompatible,
                            targetFamily: family,
                            draftBitsOptions: draftBitsOptions,
                            blockSizeCap: blockSizeCap
                        )
                    } else {
                        model.dflash2 = LocalModelDFlash2Info(
                            status: "unavailable",
                            targetFamily: family,
                            draftBitsOptions: draftBitsOptions,
                            blockSizeCap: blockSizeCap
                        )
                    }
                }
                return model
            }
            .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
    }

    public func resolveModelPath(for reference: String) -> String? {
        let direct = URL(fileURLWithPath: NSString(string: reference).expandingTildeInPath)
        if FileManager.default.fileExists(atPath: direct.path) {
            guard let inspection = inspectSnapshot(direct), isStandaloneLoadable(inspection) else {
                return nil
            }
            return direct.path
        }

        for provider in ModelRepositoryProvider.allCases {
            if let snapshot = referencedSnapshot(provider: provider, repoID: reference),
               let inspection = inspectSnapshot(
                   snapshot,
                   expectedProvider: provider,
                   expectedRepoID: reference
               ),
               isStandaloneLoadable(inspection) {
                return snapshot.path
            }
        }
        return nil
    }

    /// The snapshots `reference` names, loadable or not: the direct path, or
    /// each provider's referenced snapshot.
    func activeSnapshots(for reference: String) -> [URL] {
        let direct = URL(fileURLWithPath: NSString(string: reference).expandingTildeInPath)
        if FileManager.default.fileExists(atPath: direct.path) {
            return [direct]
        }
        return ModelRepositoryProvider.allCases.compactMap {
            referencedSnapshot(provider: $0, repoID: reference)
        }
    }

    /// Every file `resolveModelPath(for:)` and `verifiedModelPath(for:)` can
    /// read for `reference`: the direct path, and each provider's ref and
    /// referenced snapshot. Each ref is stamped before it is read.
    func registrationFileStamps(for reference: String) -> [LocalModelFileStamp] {
        let direct = URL(fileURLWithPath: NSString(string: reference).expandingTildeInPath)
        var stamps = LocalModelFileStamp.tree(at: direct)
        for provider in ModelRepositoryProvider.allCases {
            guard let repository = try? ModelRepositoryLayout.repositoryRoot(
                rootURL: rootURL,
                provider: provider,
                repoID: reference
            ) else {
                continue
            }
            stamps.append(LocalModelFileStamp(
                path: repository
                    .appendingPathComponent("refs", isDirectory: true)
                    .appendingPathComponent(provider.mutableRevision)
                    .path
            ))
            if let snapshot = referencedSnapshot(provider: provider, repoID: reference) {
                stamps += LocalModelFileStamp.tree(at: snapshot)
            }
        }
        return stamps
    }

    /// The speech resources `audioResources(for:)` checks for TTS models.
    func audioResourceFileStamps() -> [LocalModelFileStamp] {
        LocalModelFileStamp.tree(at: rootURL.appendingPathComponent("audio/indextts25", isDirectory: true))
    }

    public func verifiedModelPath(
        for reference: String,
        fullChecksum: Bool = false
    ) throws -> String {
        guard let path = resolveModelPath(for: reference) else {
            throw ModelSnapshotVerificationError.manifestMissing
        }
        let snapshot = URL(fileURLWithPath: path, isDirectory: true)
        if FileManager.default.fileExists(
            atPath: URL(fileURLWithPath: NSString(string: reference).expandingTildeInPath).path
        ) {
            if fullChecksum {
                try verifyFullSnapshot(
                    snapshot,
                    expectedProvider: nil,
                    expectedRepoID: nil,
                    requireCommitDirectory: false
                )
            } else {
                _ = try ModelSnapshotVerifier().verifyStructure(
                    snapshot: snapshot,
                    requireCommitDirectory: false
                )
            }
            return path
        }
        for provider in ModelRepositoryProvider.allCases {
            if let expected = referencedSnapshot(provider: provider, repoID: reference),
               expected.standardizedFileURL == snapshot.standardizedFileURL {
                let lock = try ModelDownloadStore(rootURL: rootURL).acquireRepositoryLock(
                    provider: provider,
                    repoID: reference
                )
                defer { withExtendedLifetime(lock) {} }
                guard let lockedSnapshot = referencedSnapshot(provider: provider, repoID: reference),
                      lockedSnapshot.standardizedFileURL == snapshot.standardizedFileURL
                else {
                    throw ModelSnapshotVerificationError.identityMismatch(
                        "active provider ref changed while preparing the model load"
                    )
                }
                if fullChecksum {
                    try verifyFullSnapshot(
                        snapshot,
                        expectedProvider: provider,
                        expectedRepoID: reference,
                        requireCommitDirectory: true
                    )
                } else {
                    _ = try ModelSnapshotVerifier().verifyStructure(
                        snapshot: snapshot,
                        expectedProvider: provider,
                        expectedRepoID: reference
                    )
                }
                return path
            }
        }
        throw ModelSnapshotVerificationError.identityMismatch("snapshot does not match the active provider ref")
    }

    public func verifiedModelPathAsync(
        for reference: String,
        fullChecksum: Bool = false
    ) async throws -> String {
        let scanner = self
        return try await Task.detached(priority: .userInitiated) {
            try scanner.verifiedModelPath(for: reference, fullChecksum: fullChecksum)
        }.value
    }

    private func verifyFullSnapshot(
        _ snapshot: URL,
        expectedProvider: ModelRepositoryProvider?,
        expectedRepoID: String?,
        requireCommitDirectory: Bool
    ) throws {
        let verifier = ModelSnapshotVerifier()
        do {
            let manifest = try verifier.verify(
                snapshot: snapshot,
                expectedProvider: expectedProvider,
                expectedRepoID: expectedRepoID,
                requireCommitDirectory: requireCommitDirectory
            )
            try ModelDownloadStore.atomicWrite(
                ModelSnapshotIntegrityRecord(
                    provider: manifest.provider,
                    repoID: manifest.repoID,
                    commitSHA: manifest.commitSHA,
                    state: .verified,
                    verifiedAt: Date()
                ),
                to: snapshot.appendingPathComponent(ModelSnapshotIntegrityRecord.filename)
            )
        } catch {
            if let manifest = try? verifier.loadManifest(at: snapshot),
               expectedProvider == nil || manifest.provider == expectedProvider,
               expectedRepoID == nil || manifest.repoID == expectedRepoID {
                try? ModelDownloadStore.atomicWrite(
                    ModelSnapshotIntegrityRecord(
                        provider: manifest.provider,
                        repoID: manifest.repoID,
                        commitSHA: manifest.commitSHA,
                        state: .corrupt,
                        error: error.localizedDescription
                    ),
                    to: snapshot.appendingPathComponent(ModelSnapshotIntegrityRecord.filename)
                )
            }
            throw error
        }
    }

    /// File access does not require runtime compatibility, but must resolve a managed snapshot.
    public func downloadedSnapshotDirectory(for reference: String) -> URL? {
        for provider in ModelRepositoryProvider.allCases {
            if let snapshot = referencedSnapshot(provider: provider, repoID: reference),
               (try? ModelSnapshotVerifier().verifyStructure(
                   snapshot: snapshot, expectedProvider: provider, expectedRepoID: reference
               )) != nil {
                return snapshot
            }
        }
        return nil
    }

    public func readiness(for reference: String) -> LocalModelReadiness? {
        let direct = URL(fileURLWithPath: NSString(string: reference).expandingTildeInPath)
        if FileManager.default.fileExists(atPath: direct.path) {
            return inspectSnapshot(direct)?.readiness
        }

        for provider in ModelRepositoryProvider.allCases {
            if let snapshot = referencedSnapshot(provider: provider, repoID: reference),
               let inspection = inspectSnapshot(
                   snapshot,
                   expectedProvider: provider,
                   expectedRepoID: reference
               ) {
                return inspection.readiness
            }
        }
        return nil
    }

    /// Flash's QSA/PLE/recurrent state has its own bounded storage plan;
    /// the legacy full-KV swap format cannot extend its logical context yet.
    public func supportsActiveKvOffload(for reference: String) -> Bool {
        guard let path = resolveModelPath(for: reference),
            let data = try? Data(contentsOf: URL(fileURLWithPath: path).appendingPathComponent("config.json")),
            let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return true }
        return !["qwen4-exp", "qwen4-moe"].contains(normalizedString(config["model_type"]))
    }

    public func maxPositionEmbeddings(for reference: String) -> Int? {
        guard let path = resolveModelPath(for: reference) else {
            return nil
        }
        return maxPositionEmbeddings(in: URL(fileURLWithPath: path))
    }

    public func mtpCandidates(for reference: String) -> [LocalMtpCandidate] {
        scan(loadedModels: []).first(where: { $0.id == reference })?.mtp?.candidates ?? []
    }

    public func dflash2Candidates(for reference: String) -> [LocalDFlash2Candidate] {
        dflash2Info(for: reference)?.candidates ?? []
    }

    public func dflash2Info(for reference: String) -> LocalModelDFlash2Info? {
        scan(loadedModels: []).first(where: { $0.id == reference })?.dflash2
    }

    public func resolveDFlash2DraftPath(for reference: String) -> String? {
        resolveAuxiliaryModelPath(for: reference, expectedKind: .dflash2Draft)
    }

    public func verifiedDFlash2DraftPath(
        for reference: String,
        fullChecksum: Bool = false
    ) throws -> String {
        guard let path = resolveDFlash2DraftPath(for: reference) else {
            throw ModelSnapshotVerificationError.manifestMissing
        }
        let snapshot = URL(fileURLWithPath: path, isDirectory: true)
        if fullChecksum {
            try verifyFullSnapshot(
                snapshot,
                expectedProvider: nil,
                expectedRepoID: nil,
                requireCommitDirectory: false
            )
        }
        return path
    }

    public func model(for reference: String) -> LocalModel? {
        scan(loadedModels: []).first(where: { $0.id == reference })
    }

    /// The model `scan` lists as `reference`, built from that model's own
    /// repository only: every field is the same except `mtp` and `dflash2`,
    /// which pair it with the other models and are left `nil`. Providers are
    /// searched in scan order, so a repository present under two providers
    /// resolves to the one the scan lists first.
    func scannedModelWithoutPairing(
        for reference: String,
        loadedModels: Set<String> = [],
        pinnedModels: Set<String> = []
    ) -> LocalModel? {
        for (provider, source) in Self.scannedProviders {
            let base = scanCacheDirectory(
                ModelRepositoryLayout.providerRoot(rootURL: rootURL, provider: provider),
                provider: provider,
                source: source,
                loadedModels: loadedModels,
                pinnedModels: pinnedModels,
                only: reference
            ).first { $0.kind == .base }
            if let base {
                return base.model
            }
        }
        return nil
    }

    private static let scannedProviders: [(ModelRepositoryProvider, String)] = [
        (.huggingFace, "hf"),
        (.modelScope, "ms"),
        (.standalone, "standalone"),
    ]

    private func scanCacheDirectory(
        _ cacheURL: URL,
        provider: ModelRepositoryProvider,
        source: String,
        loadedModels: Set<String>,
        pinnedModels: Set<String>,
        only reference: String? = nil
    ) -> [LocalModelArtifact] {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: cacheURL,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        return entries.compactMap { entry in
            let name = entry.lastPathComponent
            let id: String
            if provider == .standalone {
                id = "standalone/" + name
            } else {
                guard let separator = name.range(of: "--"),
                      separator.lowerBound != name.startIndex,
                      separator.upperBound != name.endIndex
                else {
                    return nil
                }
                id = String(name[..<separator.lowerBound]) + "/" + String(name[separator.upperBound...])
            }
            if let reference, id != reference {
                return nil
            }
            guard let referenced = referencedSnapshot(provider: provider, repoID: id),
                  let inspection = inspectSnapshot(
                      referenced,
                      expectedProvider: provider,
                      expectedRepoID: id
                  )
            else {
                return nil
            }
            let snapshot = inspection.path
            let sizeMB = directorySize(snapshot) / 1_048_576.0
            let loaded = loadedModels.contains(id) || loadedModels.contains(snapshot.path)
            let pinned = loaded && (pinnedModels.contains(id) || pinnedModels.contains(snapshot.path))
            let config = inspection.config
            let kind = artifactKind(config, artifactRole: inspection.artifactRole)
            let signature = mtpCompatibilitySignature(config, repoID: id)
            let dflash2Signature = dflash2CompatibilitySignature(config, kind: kind)
            let architecture = normalizedString(config["model_type"])
            let capabilities = inspection.capabilityType == "tts"
                ? BackendModelCapabilities(runtimeKind: "tts", supportsStreaming: true, supportsVision: false,
                                           supportsMtp: false, supportsPromptLookup: false,
                                           supportsSpeculativeDecoding: false, supportsKvCache: false,
                                           supportedSamplingParameters: [])
                : runtimeCapabilities(config: config)
            let type: String
            switch kind {
            case .base:
                type = inspection.capabilityType
            case .mtp:
                type = "mtp"
            case .dflash2Draft:
                type = "dflash2_drafter"
            }
            var runtimeCapabilities = kind == .base && type != "unknown"
                && (type != "audio_separation" || (inspection.readiness.isLoadable && capabilities.runtimeKind == "audio_separation"))
                ? capabilities : nil
            if dflash2Signature?.targetFamily == "qwen4_affine4" {
                runtimeCapabilities?.supportsSpeculativeDecoding = true
            }
            if kind == .base, ["inkling2", "inkling2_loop"].contains(config["model_type"] as? String ?? "") {
                let manifest = try? ModelSnapshotVerifier().loadManifest(at: snapshot)
                let bundled = manifest?.files.contains { $0.path == "mtp.safetensors" } ?? false
                runtimeCapabilities?.supportsMtp = bundled
                runtimeCapabilities?.supportsSpeculativeDecoding = bundled
            }
            return LocalModel(
                id: id,
                repoID: id,
                displayName: (try? ModelSnapshotVerifier().loadManifest(at: snapshot))?.displayName,
                source: source,
                type: type,
                architecture: architecture,
                capabilities: runtimeCapabilities,
                sizeMB: sizeMB,
                loaded: loaded,
                pinned: pinned,
                maxPositionEmbeddings: maxPositionEmbeddings(in: snapshot),
                generationDefaults: generationDefaults(in: snapshot),
                quantization: inspection.quantization,
                readiness: inspection.readiness,
                integrity: integrityStatus(
                    snapshot: snapshot,
                    provider: provider,
                    repoID: id
                ),
                reasoning: kind == .base ? reasoningMetadata(config: config, snapshot: snapshot) : nil,
                decisionMetadata: type == "decision" ? LocalDecisionMetadata.read(from: snapshot) : nil,
                ttsMetadata: type == "tts" ? LocalTTSMetadata.read(config: config) : nil,
                downloadInfo: type == "tts" ? ttsDownloadInfo(snapshot: snapshot) : nil
            ).artifact(
                kind: kind,
                path: snapshot,
                signature: signature,
                dflash2Signature: dflash2Signature
            )
        }
    }

    private func bundledMtpDraft(model: LocalModel, snapshot: URL) -> LocalMtpCandidate? {
        if let bytes = qwen4MtpBytes(snapshot: snapshot) {
            return LocalMtpCandidate(id: model.id, repoID: model.repoID, source: model.source,
                                     sizeMB: Double(bytes) / 1_048_576.0, path: snapshot.path)
        }

        guard let config = configJSON(in: snapshot),
              ["inkling2", "inkling2_loop"].contains(config["model_type"] as? String ?? ""),
              (config["mtp_config"] as? [String: Any])?["markov_head_type"] as? String == "rnn_hidden",
              let manifest = try? ModelSnapshotVerifier().loadManifest(at: snapshot),
              let weights = manifest.files.first(where: { $0.path == "mtp.safetensors" })
        else { return nil }
        return LocalMtpCandidate(id: model.id, repoID: model.repoID, source: model.source,
                                 sizeMB: Double(weights.size) / 1_048_576.0, path: snapshot.path)
    }

    private func qwen4MtpBytes(snapshot: URL) -> UInt64? {
        guard let config = configJSON(in: snapshot), config["model_type"] as? String == "qwen4_moe",
              let text = config["text_config"] as? [String: Any], intValue(text["mtp_num_hidden_layers"]) == 1,
              let indexData = try? Data(contentsOf: snapshot.appendingPathComponent("model.safetensors.index.json")),
              let index = try? JSONSerialization.jsonObject(with: indexData) as? [String: Any],
              let weights = index["weight_map"] as? [String: String],
              weights["mtp.fc_hidden.weight"] != nil,
              weights["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"] != nil
        else { return nil }
        let draftWeights = weights.filter { $0.key.hasPrefix("mtp.") }
        let byShard = Dictionary(grouping: draftWeights, by: \.value)
        var total: UInt64 = 0
        for (path, weights) in byShard {
            guard let file = try? ModelSnapshotVerifier.safeFileURL(path: path, beneath: snapshot),
                  let header = safetensorsHeader(file) else { return nil }
            for (key, _) in weights {
                guard let tensor = header[key] as? [String: Any],
                      let offsets = tensor["data_offsets"] as? [Any], offsets.count == 2,
                      let start = uint64Value(offsets[0]), let end = uint64Value(offsets[1]),
                      end >= start else { return nil }
                let sum = total.addingReportingOverflow(end - start)
                guard !sum.overflow else { return nil }
                total = sum.partialValue
            }
        }
        return total > 0 ? total : nil
    }

    private func isSupportedInklingSnapshot(_ config: [String: Any], manifest: ModelSnapshotManifest) -> Bool {
        guard ["inkling2", "inkling2_loop"].contains(config["model_type"] as? String ?? ""),
              let quant = config["quantization"] as? [String: Any],
              let embed = quant["model.embed"] as? [String: Any],
              embed["mode"] as? String == "affine", embed["bits"] as? Int == 8,
              embed["group_size"] as? Int == 64
        else { return false }
        // Earlier builds downloaded this checkpoint for file use only. Its
        // active snapshot remains valid after updating to the Inkling loader.
        return manifest.compatibility.artifactRole == "download_only"
    }

    private func ttsDownloadInfo(snapshot: URL) -> LocalModelDownloadInfo? {
        guard let manifest = try? ModelSnapshotVerifier().loadManifest(at: snapshot),
              manifest.compatibility.artifactRole == "tts" else { return nil }
        return LocalModelDownloadInfo(
            files: manifest.files.map { .init(path: $0.path, size: $0.size) },
            externalResources: manifest.compatibility.externalResources ?? []
        )
    }

    private func resolveAuxiliaryModelPath(
        for reference: String,
        expectedKind: LocalModelArtifactKind
    ) -> String? {
        let direct = URL(fileURLWithPath: NSString(string: reference).expandingTildeInPath)
        if FileManager.default.fileExists(atPath: direct.path),
           let inspection = inspectSnapshot(direct),
           inspection.readiness.isLoadable,
           artifactKind(inspection.config, artifactRole: inspection.artifactRole) == expectedKind {
            return direct.path
        }
        for provider in ModelRepositoryProvider.allCases {
            if let snapshot = referencedSnapshot(provider: provider, repoID: reference),
               let inspection = inspectSnapshot(
                   snapshot,
                   expectedProvider: provider,
                   expectedRepoID: reference
               ),
               inspection.readiness.isLoadable,
               artifactKind(inspection.config, artifactRole: inspection.artifactRole) == expectedKind {
                return snapshot.path
            }
        }
        return nil
    }

    private func configJSON(in snapshot: URL) -> [String: Any]? {
        let config = snapshot.appendingPathComponent("config.json")
        if let data = try? Data(contentsOf: config),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            return json
        }
        let modelIndexURL = snapshot.appendingPathComponent("model_index.json")
        if let data = try? Data(contentsOf: modelIndexURL),
           let modelIndex = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           modelIndex["_class_name"] as? String == "QwenImage21Pipeline",
           componentClass(snapshot: snapshot, path: "text_encoder/config.json") == "Qwen3VLForConditionalGeneration",
           componentClass(snapshot: snapshot, path: "transformer/config.json") == "QwenImage21Transformer2DModel",
           componentClass(snapshot: snapshot, path: "vae/config.json") == "AutoencoderKLQwenImage21" {
            return [
                "model_type": "qwen_image_2_1",
                "pipeline_tag": "text-to-image",
                "architectures": ["QwenImage21Pipeline"],
            ]
        }
        let mlxConfigURL = snapshot.appendingPathComponent("mlx_config.json")
        let agentConfigURL = snapshot.appendingPathComponent("rl_agent_config.json")
        guard let mlxData = try? Data(contentsOf: mlxConfigURL),
              let mlxConfig = try? JSONSerialization.jsonObject(with: mlxData) as? [String: Any],
              mlxConfig["format"] as? String == "laya-mlx",
              mlxConfig["repository"] as? String == "aac6fef/laya-multilingual-mlx",
              let agentData = try? Data(contentsOf: agentConfigURL),
              let agent = try? JSONSerialization.jsonObject(with: agentData) as? [String: Any],
              let maxLen = agent["max_len"] as? Int else { return nil }
        return ["model_type": "laya_multilingual_mlx", "max_position_embeddings": maxLen]
    }

    private func componentClass(snapshot: URL, path: String) -> String? {
        let url = snapshot.appendingPathComponent(path)
        guard let data = try? Data(contentsOf: url),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return config["_class_name"] as? String
            ?? (config["architectures"] as? [String])?.first
    }

    /// Reasoning levels are not standardized model metadata. Only publish them
    /// when a known model family exposes an exact, runtime-supported template
    /// contract; otherwise absence means "not detected", not "unsupported".
    private func reasoningMetadata(
        config: [String: Any],
        snapshot: URL
    ) -> LocalModelReasoningMetadata? {
        guard let modelType = config["model_type"] as? String else { return nil }
        if modelType == "qwen4_moe" {
            // Clients send these as `reasoning_effort`, which has no `off`:
            // turning thinking off is `supportsDisable`.
            return LocalModelReasoningMetadata(
                nativeEfforts: ["low", "high", "xhigh"],
                defaultEffort: "high", supportsDisable: true, source: "model_config"
            )
        }
        guard let template = chatTemplate(in: snapshot) else { return nil }
        if ["inkling2", "inkling2_loop"].contains(modelType),
           ["<|content_thinking|>", "<|message_model|>", "reasoning_effort"].allSatisfy(template.contains) {
            return LocalModelReasoningMetadata(
                nativeEfforts: ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
                defaultEffort: "medium", supportsDisable: true, source: "chat_template"
            )
        }
        if modelType == "muse_glimmer",
           ["<|start|>", "to=self", "<atem:function_calls>", "reasoning_effort"].allSatisfy(template.contains) {
            // Thinking off is `supportsDisable`, not one of the levels.
            return LocalModelReasoningMetadata(
                nativeEfforts: ["low", "medium", "high", "xhigh"],
                defaultEffort: "xhigh", supportsDisable: true, source: "chat_template"
            )
        }
        guard modelType == "qwen3_5" || modelType == "qwen3_5_moe" || modelType == "qwen4_exp" else { return nil }
        let qwen38Markers = [
            "message.reasoning_content is string",
            "reasoning_effort|default('xhigh')",
            "resolved_reasoning_effort not in ('xhigh', 'medium', 'low')",
            "preserve_thinking is undefined or preserve_thinking is true",
            "'<think>\\n'",
            "'<think>\\n\\n</think>\\n\\n'",
        ]
        guard qwen38Markers.allSatisfy(template.contains) else {
            return nil
        }
        return LocalModelReasoningMetadata(
            nativeEfforts: ["low", "medium", "xhigh"],
            defaultEffort: "xhigh",
            supportsDisable: template.contains("enable_thinking is undefined or enable_thinking is true"),
            source: "chat_template"
        )
    }

    private func chatTemplate(in snapshot: URL) -> String? {
        let tokenizerConfigURL = snapshot.appendingPathComponent("tokenizer_config.json")
        if let data = try? Data(contentsOf: tokenizerConfigURL),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let inlineTemplate = json["chat_template"] as? String {
            return inlineTemplate
        }
        let templateURL = snapshot.appendingPathComponent("chat_template.jinja")
        return try? String(contentsOf: templateURL, encoding: .utf8)
    }

    private func modelCapabilityType(config: [String: Any]) -> String {
        if (config["thinker_config"] as? [String: Any])?["model_type"] as? String == "qwen3_forced_aligner" { return "alignment" }
        if config["model_type"] as? String == "nemotron_diarization" { return "diarization" }
        let signals = modelCapabilitySignals(config: config)
        let modelType = normalizedString(config["model_type"]) ?? ""
        if ModelConfigDiscovery.isSeparation(modelType) { return "audio_separation" }
        if modelType == "laya-multilingual-mlx" {
            return "decision"
        }
        if isMtpModelType(modelType) {
            return "mtp"
        }
        if modelType == "diffusion-gemma" {
            return "block_diffusion_vlm"
        }
        if modelType == "qwen-image-2-1" {
            return "image_generation"
        }
        if signalsContainAny(signals, ["reranker", "rerank", "text-ranking"]) {
            return "reranker"
        }
        if signalsContainAny(
            signals,
            ["embedding", "embeddings", "text-embedding", "sentence-similarity", "feature-extraction", "sentence-transformers"]
        ) {
            return "embedding"
        }
        if signalsContainAny(
            signals,
            ["automatic-speech-recognition", "speech-recognition", "asr", "whisper", "wav2vec", "hubert", "seamless"]
        ) {
            return "asr"
        }
        if signalsContainAny(signals, ["text-to-speech", "tts", "speecht5", "vits", "bark", "parler", "kokoro"]) {
            return "tts"
        }
        if hasVisionCapability(config: config, signals: signals) {
            return "vlm"
        }
        return "llm"
    }

    private func runtimeCapabilities(config: [String: Any]) -> BackendModelCapabilities {
        let modelType = normalizedString(config["model_type"]) ?? ""
        if modelType == "bandit-v2" {
            return BackendModelCapabilities(runtimeKind: "audio_separation", supportsStreaming: false,
                supportsVision: false, supportsAudio: true, supportsMtp: false,
                supportsPromptLookup: false, supportsSpeculativeDecoding: false,
                supportsKvCache: false, supportedSamplingParameters: [])
        }
        if modelType == "nemotron-diarization" {
            return BackendModelCapabilities(runtimeKind: "diarization", supportsStreaming: true,
                supportsVision: false, supportsAudio: true, supportsMtp: false,
                supportsPromptLookup: false, supportsSpeculativeDecoding: false,
                supportsKvCache: false, supportedSamplingParameters: [])
        }
        if modelType == "qwen3-asr" {
            let aligner = (config["thinker_config"] as? [String: Any])?["model_type"] as? String == "qwen3_forced_aligner"
            return BackendModelCapabilities(runtimeKind: aligner ? "alignment" : "asr", supportsStreaming: !aligner,
                supportsVision: false, supportsAudio: true, supportsMtp: false,
                supportsPromptLookup: false, supportsSpeculativeDecoding: false,
                supportsKvCache: false, supportedSamplingParameters: [])
        }
        if modelType == "embedding-gemma2" {
            return BackendModelCapabilities(
                runtimeKind: "embedding", supportsStreaming: false,
                supportsVision: (config["vision_config"] as? [String: Any])?["model_type"] as? String == "gemma4_vision",
                supportsAudio: (config["audio_config"] as? [String: Any])?["model_type"] as? String == "gemma4_audio",
                supportsMtp: false, supportsPromptLookup: false,
                supportsSpeculativeDecoding: false, supportsKvCache: false, supportedSamplingParameters: []
            )
        }
        if modelType == "laya-multilingual-mlx" {
            return BackendModelCapabilities(
                runtimeKind: "decision",
                supportsStreaming: false,
                supportsVision: false,
                supportsMtp: false,
                supportsPromptLookup: false,
                supportsSpeculativeDecoding: false,
                supportsKvCache: false,
                supportedSamplingParameters: []
            )
        }
        if modelType == "qwen-image-2-1" {
            return BackendModelCapabilities(
                runtimeKind: "image_generation",
                supportsStreaming: false,
                supportsVision: false,
                supportsMtp: false,
                supportsPromptLookup: false,
                supportsSpeculativeDecoding: false,
                supportsKvCache: false,
                supportedSamplingParameters: ["seed", "size", "inference_steps"]
            )
        }
        let isDiffusion = modelType == "diffusion-gemma"
        return BackendModelCapabilities(
            runtimeKind: isDiffusion ? "block_diffusion" : "causal",
            supportsStreaming: true,
            supportsVision: hasVisionCapability(
                config: config,
                signals: modelCapabilitySignals(config: config)
            ),
            supportsMtp: !isDiffusion && mtpCompatibilitySignature(config)?.supportsMtp == true,
            supportsPromptLookup: !isDiffusion && !["inkling2", "inkling2-loop", "muse-glimmer", "qwen4-exp", "qwen4-moe"].contains(modelType),
            supportsSpeculativeDecoding: !isDiffusion
                && (modelType == "qwen4-exp" || mtpCompatibilitySignature(config)?.supportsMtp == true),
            supportsKvCache: !isDiffusion,
            supportedSamplingParameters: isDiffusion
                ? ["max_tokens", "temperature", "seed"]
                : ["max_tokens", "temperature", "top_p", "top_k", "repetition_penalty", "seed"]
        )
    }

    private func modelCapabilitySignals(config: [String: Any]) -> [String] {
        var signals: [String] = []
        for key in ["model_type", "pipeline_tag", "task", "_name_or_path"] {
            if let signal = normalizedString(config[key]) {
                signals.append(signal)
            }
        }
        signals.append(contentsOf: stringArray(config["architectures"]).map(normalizedSignal))
        signals.append(contentsOf: stringArray(config["tags"]).map(normalizedSignal))
        return signals
    }

    private func normalizedString(_ value: Any?) -> String? {
        guard let string = value as? String else {
            return nil
        }
        let normalized = normalizedSignal(string)
        return normalized.isEmpty ? nil : normalized
    }

    private func normalizedSignal(_ value: String) -> String {
        value.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
    }

    private func intArray(_ value: Any?) -> [Int] {
        guard let values = value as? [Any] else {
            return []
        }
        return values.compactMap(intValue)
    }

    private func signalsContainAny(_ signals: [String], _ keywords: [String]) -> Bool {
        signals.contains { signal in
            keywords.contains { signal.contains($0) }
        }
    }

    private func isMtpModelType(_ modelType: String) -> Bool {
        modelType == "qwen3-5-mtp"
            || modelType == "gemma4-assistant"
            || modelType == "gemma4-unified-assistant"
    }

    private func hasVisionCapability(config: [String: Any], signals: [String]) -> Bool {
        if normalizedString(config["model_type"]) == "qwen4-exp" {
            guard let vision = config["vision_config"] as? [String: Any] else { return false }
            return intValue(vision["depth"]) == 27 && intValue(vision["hidden_size"]) == 1152
                && intValue(vision["num_heads"]) == 16 && intValue(vision["out_hidden_size"]) == 2560
                && intValue(vision["patch_size"]) == 16 && intValue(vision["spatial_merge_size"]) == 2
        }
        if let visionConfig = config["vision_config"] as? [String: Any], !visionConfig.isEmpty {
            return true
        }
        if config["image_token_id"] != nil
            || config["vision_token_id"] != nil
            || config["vision_start_token_id"] != nil
            || config["vision_end_token_id"] != nil
            || config["video_token_id"] != nil {
            return true
        }
        return signalsContainAny(signals, ["vlm", "vision", "multimodal", "minicpmv"])
    }

    /// Re-evaluate older file-only snapshots against the supported text encoder contract.
    private func isSupportedEmbeddingConfig(_ config: [String: Any]) -> Bool {
        guard normalizedString(config["model_type"]) == "embedding-gemma2",
              let text = config["text_config"] as? [String: Any],
              normalizedString(text["model_type"]) == "embedding-gemma2-text",
              normalizedString(text["dtype"]) == "bfloat16",
              intValue(text["hidden_size"]) == 512,
              intValue(text["hidden_size_per_layer_input"]) == 512,
              intValue(text["num_hidden_layers"]) == 24,
              intValue(text["embedding_dim"]) == 768,
              stringArray(text["layer_types"]).count == 24 else { return false }
        if let quant = (config["quantization"] ?? config["quantization_config"]) as? [String: Any] {
            return normalizedString(quant["mode"]) == "affine"
                && intValue(quant["bits"]) == 4 && intValue(quant["group_size"]) == 64
        }
        return true
    }

    private func unsupportedModelTypeReason(for type: String) -> String? {
        switch type {
        case "embedding":
            return "Embedding models are detected for metadata display, but ironmlx-app serving currently loads LLM/VLM generation models only."
        case "reranker":
            return "Reranker models are detected for metadata display, but ironmlx-app serving currently loads LLM/VLM generation models only."
        case "audio_separation":
            return BanditModelSupport.unsupportedWeightsMessage
        case "diarization":
            return "This diarization checkpoint profile is not supported by the native audio runtime."
        case "alignment":
            return "This ForcedAligner checkpoint profile is not supported by the native audio runtime."
        case "asr":
            return "This ASR checkpoint profile is not supported by the native audio runtime."
        case "tts":
            return "TTS models are detected for metadata display, but ironmlx-app serving currently loads LLM/VLM generation models only."
        default:
            return nil
        }
    }

    private func artifactKind(
        _ config: [String: Any]?,
        artifactRole: String? = nil
    ) -> LocalModelArtifactKind {
        if artifactRole == ModelArtifactRole.dflash2Drafter || isDFlash2DraftConfig(config) {
            return .dflash2Draft
        }
        guard let modelType = config?["model_type"] as? String else {
            return .base
        }
        switch modelType {
        case "qwen3_5_mtp", "gemma4_assistant", "gemma4_unified_assistant":
            return .mtp
        default:
            return .base
        }
    }

    private func isDFlash2DraftConfig(_ config: [String: Any]?) -> Bool {
        guard config?["dflash_config"] is [String: Any] else {
            return false
        }
        return stringArray(config?["architectures"]).contains("DFlash2DraftModel")
    }

    private func dflash2CompatibilitySignature(
        _ config: [String: Any]?,
        kind: LocalModelArtifactKind
    ) -> DFlash2CompatibilitySignature? {
        guard let config else {
            return nil
        }
        switch kind {
        case .base:
            if normalizedString(config["model_type"]) == "qwen4-moe" {
                guard let text = config["text_config"] as? [String: Any],
                      let quant = config["quantization"] as? [String: Any], quant.count == 3,
                      intValue(quant["bits"]) == 4, intValue(quant["group_size"]) == 64,
                      normalizedString(quant["mode"]) == "affine",
                      intValue(text["hidden_size"]) == 2048, intValue(text["num_hidden_layers"]) == 40,
                      intValue(text["hc_count"]) == 4, intValue(text["num_experts"]) == 256,
                      intValue(text["num_experts_per_tok"]) == 8, intValue(text["head_dim"]) == 256,
                      intValue(text["num_attention_heads"]) == 16, intValue(text["num_key_value_heads"]) == 2,
                      intValue(text["vocab_size"]) == 248320, intValue(text["max_position_embeddings"]) == 1048576,
                      let eps = finitePositiveDouble(text["rms_norm_eps"]), eps == 1e-6,
                      let rope = text["rope_parameters"] as? [String: Any],
                      let theta = finitePositiveDouble(rope["rope_theta"]), theta == 10000000
                else { return nil }
                return DFlash2CompatibilitySignature(
                    role: "target", targetFamily: "qwen4_affine4", hiddenSize: 2048, vocabSize: 248320,
                    maxPositionEmbeddings: 1048576, targetLayerCount: 40, rmsNormEps: eps,
                    ropeTheta: theta, targetLayerIDs: [])
            }
            if normalizedString(config["model_type"]) == "qwen4-exp" {
                guard let text = config["text_config"] as? [String: Any],
                    let quant = config["quantization"] as? [String: Any],
                    intValue(quant["bits"]) == 4, intValue(quant["group_size"]) == 32,
                    normalizedString(quant["mode"]) == "affine",
                    intValue(text["hidden_size"]) == 2560, intValue(text["num_hidden_layers"]) == 48,
                    intValue(text["hc_count"]) == 4, intValue(text["num_experts"]) == 512,
                    intValue(text["num_experts_per_tok"]) == 10,
                    intValue(text["num_attention_heads"]) == 24, intValue(text["num_key_value_heads"]) == 2,
                    intValue(text["head_dim"]) == 256,
                    let vocab = positiveIntValue(text["vocab_size"]),
                    let cap = positiveIntValue(text["max_position_embeddings"]),
                    let eps = finitePositiveDouble(text["rms_norm_eps"]),
                    let rope = text["rope_parameters"] as? [String: Any],
                    let theta = finitePositiveDouble(rope["rope_theta"]), theta == 10000000
                else { return nil }
                return DFlash2CompatibilitySignature(
                    role: "target", targetFamily: "qwen38_flash_next", hiddenSize: 2560, vocabSize: vocab,
                    maxPositionEmbeddings: cap, targetLayerCount: 48, rmsNormEps: eps, ropeTheta: theta,
                    targetLayerIDs: [])
            }
            if normalizedString(config["model_type"]) == "qwen3-5-moe" {
                return qwen36MoeDFlash2TargetSignature(config)
            }
            if normalizedString(config["model_type"]) == "muse-glimmer" {
                guard let text = config["text_config"] as? [String: Any],
                      let quant = config["quantization"] as? [String: Any], quant.count == 3,
                      intValue(quant["bits"]) == 4, intValue(quant["group_size"]) == 64,
                      normalizedString(quant["mode"]) == "affine",
                      let hiddenSize = positiveIntValue(text["hidden_size"]),
                      intValue(text["num_attention_heads"]) == 32, intValue(text["num_key_value_heads"]) == 2,
                      intValue(text["head_dim"]) == 128,
                      let layers = positiveIntValue(text["num_hidden_layers"]),
                      let vocab = positiveIntValue(text["vocab_size"]),
                      let cap = positiveIntValue(text["max_position_embeddings"]),
                      let eps = finitePositiveDouble(text["rms_norm_eps"]),
                      let rope = text["rope_parameters"] as? [String: Any],
                      let theta = finitePositiveDouble(rope["rope_theta"])
                else { return nil }
                return DFlash2CompatibilitySignature(
                    role: "target", targetFamily: "muse_glimmer_affine4", hiddenSize: hiddenSize, vocabSize: vocab,
                    maxPositionEmbeddings: cap, targetLayerCount: layers, rmsNormEps: eps, ropeTheta: theta,
                    targetLayerIDs: [])
            }
            guard normalizedString(config["model_type"]) == "qwen3-5",
                  let quantization = config["quantization"] as? [String: Any],
                  normalizedString(quantization["mode"]) == "affine",
                  let quantizationBits = positiveIntValue(quantization["bits"]),
                  [4, 8].contains(quantizationBits),
                  let text = config["text_config"] as? [String: Any],
                  intValue(text["num_experts"]) == nil,
                  let hiddenSize = positiveIntValue(text["hidden_size"]),
                  let intermediateSize = positiveIntValue(text["intermediate_size"]),
                  let vocabSize = positiveIntValue(text["vocab_size"]),
                  let maxPositionEmbeddings = positiveIntValue(text["max_position_embeddings"]),
                  let targetLayerCount = positiveIntValue(text["num_hidden_layers"]),
                  let rmsNormEps = finitePositiveDouble(text["rms_norm_eps"]),
                  let rope = text["rope_parameters"] as? [String: Any],
                  let ropeTheta = finitePositiveDouble(rope["rope_theta"])
            else {
                return nil
            }
            return DFlash2CompatibilitySignature(
                role: "target",
                targetFamily: "qwen35_dense",
                hiddenSize: hiddenSize,
                intermediateSize: intermediateSize,
                vocabSize: vocabSize,
                maxPositionEmbeddings: maxPositionEmbeddings,
                targetLayerCount: targetLayerCount,
                rmsNormEps: rmsNormEps,
                ropeTheta: ropeTheta,
                blockSize: nil,
                targetLayerIDs: []
            )
        case .dflash2Draft:
            guard isDFlash2DraftConfig(config),
                  let dflash = config["dflash_config"] as? [String: Any],
                  normalizedString(config["model_type"]) == "qwen3",
                  normalizedString(config["dtype"]) == "bfloat16",
                  normalizedString(config["hidden_act"]) == "silu",
                  boolValue(config["attention_bias"]) == false,
                  let causal = boolValue(config["is_causal"]),
                  let hiddenSize = positiveIntValue(config["hidden_size"]),
                  let intermediateSize = positiveIntValue(config["intermediate_size"]),
                  let vocabSize = positiveIntValue(config["vocab_size"]),
                  let maxPositionEmbeddings = positiveIntValue(config["max_position_embeddings"]),
                  let targetLayerCount = positiveIntValue(config["num_target_layers"])
                    ?? (causal && config["num_target_layers"] is NSNull ? 40 : nil),
                  let numHiddenLayers = positiveIntValue(config["num_hidden_layers"]),
                  let numAttentionHeads = positiveIntValue(config["num_attention_heads"]),
                  let numKeyValueHeads = positiveIntValue(config["num_key_value_heads"]),
                  let headDim = positiveIntValue(config["head_dim"]),
                  numKeyValueHeads <= numAttentionHeads,
                  numAttentionHeads.isMultiple(of: numKeyValueHeads),
                  numAttentionHeads.multipliedReportingOverflow(by: headDim).overflow == false,
                  let slidingWindow = positiveIntValue(config["sliding_window"]),
                  let blockSize = positiveIntValue(dflash["block_size"]),
                  (2 ... slidingWindow).contains(blockSize),
                  let convGroupSize = positiveIntValue(dflash["conv_group_size"]),
                  hiddenSize.isMultiple(of: convGroupSize),
                  positiveIntValue(dflash["conv_kernel_size"]) != nil,
                  positiveIntValue(dflash["selector_rank"]) != nil,
                  let selectorTopK = positiveIntValue(dflash["selector_top_k"]),
                  selectorTopK <= vocabSize,
                  let maskTokenID = intValue(dflash["mask_token_id"]),
                  (0 ..< vocabSize).contains(maskTokenID),
                  let rmsNormEps = finitePositiveDouble(config["rms_norm_eps"]),
                  let rope = config["rope_parameters"] as? [String: Any],
                  normalizedString(rope["rope_type"]) == "default",
                  let ropeTheta = finitePositiveDouble(rope["rope_theta"])
            else {
                return nil
            }
            let layerTypes = stringArray(config["layer_types"])
            let targetLayerIDs = intArray(dflash["target_layer_ids"])
            // The context projection concatenates every tapped target layer,
            // so the tap count is independent of the draft depth.
            guard layerTypes.count == numHiddenLayers,
                  layerTypes.allSatisfy({ $0 == "sliding_attention" }),
                  !targetLayerIDs.isEmpty,
                  targetLayerIDs.allSatisfy({ (0 ..< targetLayerCount).contains($0) }),
                  zip(targetLayerIDs, targetLayerIDs.dropFirst()).allSatisfy({ $0.0 < $0.1 })
            else {
                return nil
            }
            // A draft published quantized carries one recipe throughout: MLX's
            // affine one, or packed 4-bit codes with a scale and a fractional
            // zero point for every 256 inputs.
            var draftQuantizationBits: Int?
            if let value = config["quantization"], !(value is NSNull) {
                guard let quant = value as? [String: Any], quant.count == 3,
                      let bits = positiveIntValue(quant["bits"]), intValue(quant["group_size"]) == 64,
                      normalizedString(quant["mode"]) == "affine" else { return nil }
                draftQuantizationBits = bits
            } else if let value = config["quantization_config"], !(value is NSNull) {
                guard let quant = value as? [String: Any],
                      normalizedString(quant["quant_method"]) == "fractional-q4",
                      intValue(quant["bits"]) == 4, intValue(quant["group_size"]) == 256,
                      normalizedString(quant["format"]) == "packed" else { return nil }
                draftQuantizationBits = 4
            }
            if causal {
                guard hiddenSize == 2048, intermediateSize == 6144, vocabSize == 248320,
                      maxPositionEmbeddings == 1048576, targetLayerCount == 40, numHiddenLayers == 5,
                      numAttentionHeads == 16, numKeyValueHeads == 2, headDim == 128,
                      slidingWindow == 2048, blockSize == 8, maskTokenID == 248077,
                      convGroupSize == 16, intValue(dflash["conv_kernel_size"]) == 2,
                      intValue(dflash["selector_rank"]) == 256, selectorTopK == 16,
                      ropeTheta == 10000000, rmsNormEps == 1e-6,
                      targetLayerIDs == [19, 23, 27, 31, 35] else { return nil }
            }
            return DFlash2CompatibilitySignature(
                role: "draft",
                flashDraftRecipe: hiddenSize == 2560 && intermediateSize == 7680
                    && vocabSize == 248320 && targetLayerCount == 48 && numHiddenLayers == 5
                    && numAttentionHeads == 32 && numKeyValueHeads == 8 && headDim == 128
                    && slidingWindow == 2048 && blockSize == 8 && maskTokenID == 248077
                    && targetLayerIDs == [5, 15, 25, 35, 45],
                qwen4DraftRecipe: causal,
                draftQuantizationBits: draftQuantizationBits,
                hiddenSize: hiddenSize,
                intermediateSize: intermediateSize,
                vocabSize: vocabSize,
                maxPositionEmbeddings: maxPositionEmbeddings,
                targetLayerCount: targetLayerCount,
                rmsNormEps: rmsNormEps,
                ropeTheta: ropeTheta,
                blockSize: blockSize,
                targetLayerIDs: targetLayerIDs
            )
        case .mtp:
            return nil
        }
    }

    /// Qwen3.6-35B-A3B MoE targets whose architecture and per-module
    /// quantization coverage match a DFlash2-qualified recipe exactly
    /// (mirrors the backend `qwen36_moe_dflash2_target_bits`): affine 4/5/6/8
    /// bits with group 64 everywhere except the 8-bit router and shared-expert
    /// gates. Mixed-precision variants (for example OptiQ) are rejected.
    /// Module identity (`"<layer>:gate"` or `"<layer>:shared_expert_gate"`)
    /// of a Qwen3.6 MoE router gate quantization override, mirroring the
    /// backend: the loader strips one leading `language_model.`, and the key
    /// must then be exactly `model.layers.<layer>.mlp.gate` or
    /// `.mlp.shared_expert_gate` with a canonical decimal layer below `layers`.
    static func qwen36GateOverrideIdentity(_ key: String, layers: Int) -> String? {
        let module = key.hasPrefix("language_model.") ? String(key.dropFirst("language_model.".count)) : key
        guard module.hasPrefix("model.layers.") else {
            return nil
        }
        let rest = module.dropFirst("model.layers.".count)
        guard let dot = rest.firstIndex(of: ".") else {
            return nil
        }
        let layer = rest[..<dot]
        let path = rest[rest.index(after: dot)...]
        let name: String
        switch path {
        case "mlp.gate": name = "gate"
        case "mlp.shared_expert_gate": name = "shared_expert_gate"
        default: return nil
        }
        guard !layer.isEmpty,
              layer.unicodeScalars.allSatisfy({ ("0"..."9").contains($0) }),
              layer == "0" || !layer.hasPrefix("0"),
              let index = Int(layer),
              index < layers
        else {
            return nil
        }
        return "\(index):\(name)"
    }

    private func qwen36MoeDFlash2TargetSignature(
        _ config: [String: Any]
    ) -> DFlash2CompatibilitySignature? {
        guard (config["architectures"] as? [Any])?
                .contains(where: { ($0 as? String) == "Qwen3_5MoeForConditionalGeneration" }) == true,
              config["vision_config"] is [String: Any],
              intValue(config["image_token_id"]) != nil,
              let text = config["text_config"] as? [String: Any],
              let quantization = config["quantization"] as? [String: Any]
        else {
            return nil
        }
        let geometry: [(String, Int)] = [
            ("hidden_size", 2048), ("num_hidden_layers", 40), ("num_experts", 256),
            ("num_experts_per_tok", 8), ("moe_intermediate_size", 512),
            ("shared_expert_intermediate_size", 512), ("full_attention_interval", 4),
            ("head_dim", 256), ("num_attention_heads", 16), ("num_key_value_heads", 2),
            ("linear_num_key_heads", 16), ("linear_num_value_heads", 32),
            ("linear_key_head_dim", 128), ("linear_value_head_dim", 128),
            ("linear_conv_kernel_dim", 4), ("vocab_size", 248320),
        ]
        guard geometry.allSatisfy({ intValue(text[$0.0]) == $0.1 }),
              normalizedString(text["dtype"]) == "bfloat16",
              boolValue(text["tie_word_embeddings"]) != true
        else {
            return nil
        }
        if let mirror = config["quantization_config"] {
            guard let mirror = mirror as? [String: Any],
                  NSDictionary(dictionary: mirror).isEqual(to: quantization)
            else {
                return nil
            }
        }
        guard normalizedString(quantization["mode"]) ?? "affine" == "affine",
              intValue(quantization["group_size"]) == 64,
              let bits = intValue(quantization["bits"]),
              [4, 5, 6, 8].contains(bits)
        else {
            return nil
        }
        // Every router gate of every layer must carry exactly one override,
        // identified as the backend loader identifies it (see
        // `qwen36GateOverrideIdentity`), so aliases or out-of-range layers
        // cannot stand in for a missing gate.
        var gates = Set<String>()
        for (key, value) in quantization {
            guard let module = value as? [String: Any] else {
                guard ["bits", "group_size", "mode"].contains(key) else {
                    return nil
                }
                continue
            }
            guard let identity = Self.qwen36GateOverrideIdentity(key, layers: 40),
                  intValue(module["bits"]) == 8,
                  intValue(module["group_size"]) == 64,
                  normalizedString(module["mode"]) ?? "affine" == "affine",
                  module.keys.allSatisfy({ ["bits", "group_size", "mode"].contains($0) }),
                  gates.insert(identity).inserted
            else {
                return nil
            }
        }
        guard gates.count == 80,
              let maxPositionEmbeddings = positiveIntValue(text["max_position_embeddings"]),
              let rmsNormEps = finitePositiveDouble(text["rms_norm_eps"]),
              let rope = text["rope_parameters"] as? [String: Any],
              let ropeTheta = finitePositiveDouble(rope["rope_theta"])
        else {
            return nil
        }
        return DFlash2CompatibilitySignature(
            role: "target",
            targetFamily: "qwen36_moe",
            hiddenSize: 2048,
            intermediateSize: nil,
            vocabSize: 248320,
            maxPositionEmbeddings: maxPositionEmbeddings,
            targetLayerCount: 40,
            rmsNormEps: rmsNormEps,
            ropeTheta: ropeTheta,
            blockSize: nil,
            targetLayerIDs: []
        )
    }

    private func finitePositiveDouble(_ value: Any?) -> Double? {
        guard let value = doubleValue(value), value.isFinite, value > 0 else {
            return nil
        }
        return value
    }

    private func isStandaloneLoadable(_ inspection: SnapshotInspection) -> Bool {
        inspection.readiness.isLoadable
            && artifactKind(
                inspection.config,
                artifactRole: inspection.artifactRole
            ) != .dflash2Draft
    }

    private func mtpCompatibilitySignature(
        _ config: [String: Any]?,
        repoID: String? = nil
    ) -> MtpCompatibilitySignature? {
        guard let config,
              let modelType = config["model_type"] as? String,
              let text = config["text_config"] as? [String: Any] else {
            return nil
        }
        if modelType == "gemma4"
            || modelType == "gemma4_unified"
            || modelType == "gemma4_assistant"
            || modelType == "gemma4_unified_assistant" {
            return gemma4MtpCompatibilitySignature(
                config,
                modelType: modelType,
                text: text,
                repoID: repoID
            )
        }
        guard modelType == "qwen3_5" || modelType == "qwen3_5_moe" || modelType == "qwen3_5_mtp" else {
            return nil
        }
        return MtpCompatibilitySignature(
            supportsMtp: modelType == "qwen3_5" || modelType == "qwen3_5_moe",
            family: qwenMtpFamily(modelType: modelType, text: text),
            lineage: mtpLineage(config: config, repoID: repoID),
            hiddenSize: intValue(text["hidden_size"]),
            intermediateSize: intValue(text["intermediate_size"]),
            moeIntermediateSize: intValue(text["moe_intermediate_size"]),
            sharedExpertIntermediateSize: intValue(text["shared_expert_intermediate_size"]),
            numExperts: intValue(text["num_experts"]),
            numExpertsPerTok: intValue(text["num_experts_per_tok"]),
            normTopkProb: boolValue(text["norm_topk_prob"]) ?? true,
            numAttentionHeads: intValue(text["num_attention_heads"]),
            numKeyValueHeads: intValue(text["num_key_value_heads"]),
            headDim: intValue(text["head_dim"]),
            vocabSize: intValue(text["vocab_size"]),
            rmsNormEps: doubleValue(text["rms_norm_eps"]),
            attentionBias: boolValue(text["attention_bias"]) ?? false,
            tieWordEmbeddings: boolValue(text["tie_word_embeddings"]) ?? false,
            fullAttentionInterval: intValue(text["full_attention_interval"]),
            linearNumValueHeads: intValue(text["linear_num_value_heads"]) ?? 0,
            linearNumKeyHeads: intValue(text["linear_num_key_heads"]) ?? 0,
            linearKeyHeadDim: intValue(text["linear_key_head_dim"]) ?? 0,
            linearValueHeadDim: intValue(text["linear_value_head_dim"]) ?? 0,
            linearConvKernelDim: intValue(text["linear_conv_kernel_dim"]) ?? 0,
            hasSlidingAttention: false,
            hasFullAttention: false
        )
    }

    private func qwenMtpFamily(modelType: String, text: [String: Any]) -> String {
        if modelType == "qwen3_5_moe" || intValue(text["num_experts"]) != nil {
            return "qwen3_5_moe"
        }
        return "qwen3_5"
    }

    /// MTP weights are trained for a specific model lineage. Execution graph
    /// identifiers such as `qwen3_5` are deliberately broader and may cover
    /// multiple model generations, so they cannot establish weight lineage.
    private func mtpLineage(config: [String: Any], repoID: String?) -> String? {
        let text = config["text_config"] as? [String: Any]
        let identities: [String?] = [
            config["base_model_name_or_path"] as? String,
            config["_name_or_path"] as? String,
            text?["base_model_name_or_path"] as? String,
            text?["_name_or_path"] as? String,
            repoID,
        ]
        return identities.lazy.compactMap(normalizedMtpLineage).first
    }

    private func normalizedMtpLineage(_ identity: String?) -> String? {
        guard let identity else {
            return nil
        }
        let leaf = identity
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .split(whereSeparator: { $0 == "/" || $0 == "\\" })
            .last
            .map(String.init) ?? ""
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "."))
        let tokens = leaf.lowercased()
            .components(separatedBy: allowed.inverted)
            .filter { !$0.isEmpty && !isMtpPackagingMarker($0) }
        guard !tokens.isEmpty else {
            return nil
        }
        return tokens.joined(separator: "-")
    }

    private func isMtpPackagingMarker(_ token: String) -> Bool {
        if [
            "mtp", "assistant", "drafter", "mlx", "qat", "optiq",
            "awq", "gptq", "gguf", "quantized", "bfloat16", "float16",
        ].contains(token) {
            return true
        }
        if token.hasSuffix("bit"), Int(token.dropLast(3)) != nil {
            return true
        }
        for prefix in ["mxfp", "int", "fp", "bf"] where token.hasPrefix(prefix) {
            if Int(token.dropFirst(prefix.count)) != nil {
                return true
            }
        }
        return false
    }

    private func gemma4MtpCompatibilitySignature(
        _ config: [String: Any],
        modelType: String,
        text: [String: Any],
        repoID: String?
    ) -> MtpCompatibilitySignature? {
        let isAssistant = modelType == "gemma4_assistant" || modelType == "gemma4_unified_assistant"
        if isAssistant {
            guard intValue(text["num_kv_shared_layers"]) == intValue(text["num_hidden_layers"]) else {
                return nil
            }
        }
        let family: String
        switch modelType {
        case "gemma4", "gemma4_assistant":
            family = "gemma4"
        case "gemma4_unified", "gemma4_unified_assistant":
            family = "gemma4_unified"
        default:
            return nil
        }
        let layerTypes = stringArray(text["layer_types"])
        return MtpCompatibilitySignature(
            supportsMtp: !isAssistant,
            family: family,
            lineage: mtpLineage(config: config, repoID: repoID),
            hiddenSize: isAssistant ? intValue(config["backbone_hidden_size"]) : intValue(text["hidden_size"]),
            intermediateSize: nil,
            moeIntermediateSize: nil,
            sharedExpertIntermediateSize: nil,
            numExperts: nil,
            numExpertsPerTok: nil,
            normTopkProb: true,
            numAttentionHeads: nil,
            numKeyValueHeads: nil,
            headDim: nil,
            vocabSize: intValue(text["vocab_size"]),
            rmsNormEps: nil,
            attentionBias: false,
            tieWordEmbeddings: boolValue(text["tie_word_embeddings"]) ?? boolValue(config["tie_word_embeddings"]) ?? true,
            fullAttentionInterval: nil,
            linearNumValueHeads: 0,
            linearNumKeyHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelDim: 0,
            hasSlidingAttention: layerTypes.contains("sliding_attention"),
            hasFullAttention: layerTypes.contains("full_attention")
        )
    }

    private func maxPositionEmbeddings(in snapshot: URL) -> Int? {
        guard let json = configJSON(in: snapshot) else {
            return nil
        }
        if normalizedString(json["model_type"]) == "embedding-gemma2" { return 8192 }
        if ["inkling2", "inkling2-loop"].contains(normalizedString(json["model_type"]) ?? ""),
           let text = json["text_config"] as? [String: Any] {
            return intValue(text["model_max_length"])
        }
        if let value = intValue(json["max_position_embeddings"]) {
            return value
        }
        if let textConfig = json["text_config"] as? [String: Any],
           let value = intValue(textConfig["max_position_embeddings"]) {
            return value
        }
        return nil
    }

    private func generationDefaults(in snapshot: URL) -> BackendSamplingDefaults? {
        let config = snapshot.appendingPathComponent("generation_config.json")
        guard let data = try? Data(contentsOf: config),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        // `do_sample: false` means greedy decoding whatever temperature the
        // file also carries; the backend reads it the same way.
        let doSample = json["do_sample"] as? NSNumber
        let greedy = doSample.map { CFGetTypeID($0) == CFBooleanGetTypeID() && !$0.boolValue } ?? false
        let defaults = BackendSamplingDefaults(
            temperature: greedy ? 0 : positiveDouble(json["temperature"]),
            topP: probability(json["top_p"]),
            topK: positiveIntValue(json["top_k"]),
            repetitionPenalty: positiveDouble(json["repetition_penalty"])
        )
        if defaults.temperature == nil,
           defaults.topP == nil,
           defaults.topK == nil,
           defaults.repetitionPenalty == nil {
            return nil
        }
        return defaults
    }

    private func intValue(_ value: Any?) -> Int? {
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

    private func positiveIntValue(_ value: Any?) -> Int? {
        guard let parsed = intValue(value), parsed > 0 else {
            return nil
        }
        return parsed
    }

    private func doubleValue(_ value: Any?) -> Double? {
        if let double = value as? Double {
            return double
        }
        if let int = value as? Int {
            return Double(int)
        }
        if let string = value as? String {
            return Double(string.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return nil
    }

    private func boolValue(_ value: Any?) -> Bool? {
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

    private func stringArray(_ value: Any?) -> [String] {
        value as? [String] ?? []
    }

    private func positiveDouble(_ value: Any?) -> Double? {
        guard let parsed = doubleValue(value), parsed > 0 else {
            return nil
        }
        return parsed
    }

    private func probability(_ value: Any?) -> Double? {
        guard let parsed = positiveDouble(value), parsed <= 1 else {
            return nil
        }
        return parsed
    }

    private func referencedSnapshot(provider: ModelRepositoryProvider, repoID: String) -> URL? {
        guard let repository = try? ModelRepositoryLayout.repositoryRoot(
            rootURL: rootURL,
            provider: provider,
            repoID: repoID
        ) else {
            return nil
        }
        let ref = repository
            .appendingPathComponent("refs", isDirectory: true)
            .appendingPathComponent(provider.mutableRevision)
        guard let data = try? Data(contentsOf: ref),
              let raw = String(data: data, encoding: .utf8)
        else {
            return nil
        }
        let commit = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ModelSnapshotVerifier.isCommitSHA(commit) else {
            return nil
        }
        let snapshot = repository
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(commit, isDirectory: true)
        return FileManager.default.fileExists(atPath: snapshot.path) ? snapshot : nil
    }

    private func inspectSnapshot(
        _ url: URL,
        expectedProvider: ModelRepositoryProvider? = nil,
        expectedRepoID: String? = nil
    ) -> SnapshotInspection? {
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: url, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        ) else { return nil }
        let verification = Result {
            try ModelSnapshotVerifier().verifyStructure(
                snapshot: url,
                expectedProvider: expectedProvider,
                expectedRepoID: expectedRepoID,
                requireCommitDirectory: expectedProvider != nil
            )
        }
        let configJSON: [String: Any]
        let verified = try? verification.get()
        let standard = verified?.usesCustomConfiguration == true ? nil : self.configJSON(in: url)
        if let standard {
            configJSON = ModelConfigDiscovery.normalized(standard)
        } else {
            // Nonstandard layouts can be inventoried, never enabled by guessing.
            guard let manifest = verified ?? (try? ModelSnapshotVerifier().loadManifest(at: url)) else { return nil }
            let paths = Set(manifest.files.map(\.path))
            let candidates = ModelConfigDiscovery.candidates(in: url, inventory: paths, bindings: manifest.modelFiles)
            guard manifest.compatibility.downloadOnly == true || !candidates.isEmpty else { return nil }
            if candidates.count == 1 {
                configJSON = candidates[0].config
            } else {
                var type = ModelConfigDiscovery.commonType(candidates)
                if candidates.isEmpty {
                    let weights = paths.filter { $0.hasSuffix(".safetensors") }
                    if weights.count == 1, let weight = weights.first,
                       let header = safetensorsHeader(url.appendingPathComponent(weight)),
                       let metadata = header["__metadata__"] as? [String: String] {
                        type = metadata["model_type"] ?? type
                    }
                    if type == "unknown" { type = manifest.compatibility.modelType }
                }
                configJSON = ["model_type": type]
            }
        }
        var missingFiles = normalizedString(configJSON["model_type"]) == "qwen-image-2-1"
            ? qwenImageRequiredFilesMissing(in: url)
            : requiredWeightFilesMissing(in: url, files: files)
        let quantization = quantizationInspection(config: configJSON, snapshot: url)
        var capabilityType = modelCapabilityType(config: configJSON)
        if normalizedString(configJSON["model_type"]) == "qwen3-asr" {
            var required = ["tokenizer_config.json", "preprocessor_config.json"]
            required += FileManager.default.isReadableFile(atPath: url.appendingPathComponent("tokenizer.json").path)
                ? ["tokenizer.json"] : ["vocab.json", "merges.txt"]
            missingFiles.append(contentsOf: required.filter {
                !FileManager.default.isReadableFile(atPath: url.appendingPathComponent($0).path)
            })
        }
        if configJSON["model_type"] as? String == "qwen4_moe" {
            let uniform = dflash2CompatibilitySignature(configJSON, kind: .base)?.targetFamily == "qwen4_affine4"
            let native = FileManager.default.isReadableFile(atPath: url.appendingPathComponent("tiktoken.model").path)
            missingFiles.append(contentsOf: [uniform && !native ? "tokenizer.json" : "tiktoken.model", "tokenizer_config.json"].filter {
                !FileManager.default.isReadableFile(atPath: url.appendingPathComponent($0).path)
            })
        }
        if configJSON["model_type"] as? String == "breeze_tts" {
            missingFiles.append(contentsOf: BreezeTTSModelSupport.missingFiles(in: url))
        }
        missingFiles.append(contentsOf: quantization.missingFiles)

        let readiness: LocalModelReadiness
        let manifest: ModelSnapshotManifest
        do {
            manifest = try verification.get()
        } catch let error as ModelSnapshotVerificationError {
            let status: String
            let reasonCode: String
            switch error {
            case let .fileMissing(path):
                status = "incomplete"
                reasonCode = "missing_required_files"
                missingFiles = Array(Set(missingFiles + [path])).sorted()
            case .knownCorrupt, .checksumMismatch:
                status = "corrupt"
                reasonCode = "snapshot_corrupt"
            default:
                status = "unverified"
                reasonCode = "snapshot_unverified"
            }
            readiness = LocalModelReadiness(
                status: status,
                reasonCode: reasonCode,
                message: error.localizedDescription,
                missingFiles: missingFiles
            )
            return SnapshotInspection(
                path: url,
                config: configJSON,
                artifactRole: nil,
                capabilityType: capabilityType,
                readiness: readiness,
                quantization: quantization.quantization
            )
        } catch {
            readiness = LocalModelReadiness(
                status: "unverified",
                reasonCode: "snapshot_unverified",
                message: error.localizedDescription
            )
            return SnapshotInspection(
                path: url,
                config: configJSON,
                artifactRole: nil,
                capabilityType: capabilityType,
                readiness: readiness,
                quantization: quantization.quantization
            )
        }
        if manifest.compatibility.artifactRole == "tts" {
            capabilityType = "tts"
        }
        let supportedEmbedding = isSupportedEmbeddingConfig(configJSON)
        let supportedASR = Qwen3ASRModelSupport.isSupported(configJSON)
        let supportedBandit = standard != nil && BanditModelSupport.isSupported(configJSON, manifest: manifest)
        let supportedDiarization = NemotronDiarizationModelSupport.isSupported(configJSON)
        let supportedBreeze = BreezeTTSModelSupport.isSupported(configJSON)
        if supportedBreeze {
            capabilityType = "tts"
            if !manifest.files.contains(where: { $0.path == BreezeTTSModelSupport.codecWeight }) {
                missingFiles.append("verified audio_tokenizer/model.safetensors")
            }
        }
        let supportedFlashNext =
            normalizedString(configJSON["model_type"]) == "qwen4-exp"
            && dflash2CompatibilitySignature(configJSON, kind: .base)?.targetFamily == "qwen38_flash_next"
        if supportedFlashNext
            && !FileManager.default.isReadableFile(atPath: url.appendingPathComponent("tokenizer.json").path)
        {
            missingFiles.append("tokenizer.json")
        }
        // Draft-only repositories are omitted from the base model promotion scan.
        let draftSignature = manifest.compatibility.artifactRole == ModelArtifactRole.dflash2Drafter
            ? dflash2CompatibilitySignature(configJSON, kind: .dflash2Draft) : nil
        let supportedQwen4Draft = draftSignature?.qwen4DraftRecipe == true
        // Earlier builds kept a draft of packed 4-bit codes for file use only.
        let supportedPackedDraft = draftSignature != nil && quantization.quantization.kind == "fractional_q4"
            && quantization.unsupportedReason == nil
        let canPromote = standard != nil && (supportedQwen4Draft || supportedPackedDraft || supportedEmbedding || supportedASR
            || supportedDiarization || supportedBandit || supportedBreeze || isSupportedInklingSnapshot(configJSON, manifest: manifest)
            || supportedFlashNext)
        if standard == nil || (manifest.compatibility.downloadOnly == true && !canPromote)
        {
            if capabilityType == "llm" && (standard == nil || configJSON["model_type"] == nil || configJSON["model_type"] as? String == "unknown") {
                capabilityType = "unknown"
            }
            readiness = LocalModelReadiness(
                status: "unsupported", reasonCode: "download_only_model",
                message: manifest.compatibility.runtimeSupportError ?? "Downloaded for file use only; this model cannot run in IronMLX."
            )
        } else if let unsupportedReason = quantization.unsupportedReason {
            readiness = LocalModelReadiness(
                status: "unsupported",
                reasonCode: "unsupported_quantization",
                message: unsupportedReason
            )
        } else if capabilityType == "tts", manifest.compatibility.modelType == "indextts2_5", missingFiles.isEmpty {
            readiness = audioReadiness(manifest: manifest)
        } else if !supportedEmbedding && !supportedASR && !supportedDiarization && !supportedBandit && !supportedBreeze, let unsupportedReason = unsupportedModelTypeReason(for: capabilityType) {
            readiness = LocalModelReadiness(
                status: "unsupported",
                reasonCode: "unsupported_model_type",
                message: unsupportedReason
            )
        } else if missingFiles.isEmpty {
            readiness = LocalModelReadiness()
        } else {
            readiness = LocalModelReadiness(
                status: "incomplete",
                reasonCode: "missing_required_files",
                message: "Missing required model files: \(missingFiles.joined(separator: ", "))",
                missingFiles: missingFiles
            )
        }
        return SnapshotInspection(
            path: url,
            config: configJSON,
            artifactRole: supportedBreeze ? "tts" : manifest.compatibility.artifactRole,
            capabilityType: capabilityType,
            readiness: readiness,
            quantization: quantization.quantization
        )
    }

    private func integrityStatus(
        snapshot: URL,
        provider: ModelRepositoryProvider,
        repoID: String
    ) -> ModelIntegrityStatus? {
        guard let manifest = try? ModelSnapshotVerifier().loadManifest(at: snapshot),
              let record = try? ModelSnapshotVerifier().loadIntegrityRecord(at: snapshot),
              record.provider == provider,
              record.repoID == repoID,
              record.commitSHA == manifest.commitSHA
        else {
            return nil
        }
        return ModelIntegrityStatus(
            repoID: repoID,
            state: record.state.rawValue,
            progressPct: record.state == .verified ? 100 : 0,
            verifiedAt: record.verifiedAt,
            error: record.error
        )
    }

    private func requiredWeightFilesMissing(in url: URL, files: [URL]) -> [String] {
        let singleFile = files.contains { $0.lastPathComponent == "model.safetensors" }
        let index = url.appendingPathComponent("model.safetensors.index.json")
        if FileManager.default.isReadableFile(atPath: index.path) {
            let shards = safetensorsShards(from: index)
            if shards.isEmpty {
                return singleFile ? [] : ["model.safetensors"]
            }
            let missing = shards.filter {
                !FileManager.default.isReadableFile(atPath: url.appendingPathComponent($0).path)
            }
            return missing.isEmpty || singleFile ? [] : missing
        }
        if singleFile || files.contains(where: { $0.pathExtension == "safetensors" }) {
            return []
        }
        return ["model.safetensors"]
    }

    private func qwenImageRequiredFilesMissing(in snapshot: URL) -> [String] {
        let required = [
            "processor/tokenizer.json",
            "scheduler/scheduler_config.json",
            "text_encoder/model.safetensors",
            "transformer/model.safetensors",
            "vae/model.safetensors",
        ]
        return required.filter {
            !FileManager.default.isReadableFile(atPath: snapshot.appendingPathComponent($0).path)
        }
    }

    private func safetensorsShards(from index: URL) -> [String] {
        guard let data = try? Data(contentsOf: index),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = object["weight_map"] as? [String: Any] else {
            return []
        }
        return Array(Set(weightMap.values.compactMap { $0 as? String })).sorted()
    }

    private func quantizationInspection(config: [String: Any], snapshot: URL) -> QuantizationInspection {
        let optiqMetadataURL = snapshot.appendingPathComponent("optiq_metadata.json")
        let hasOptiQMetadata = FileManager.default.isReadableFile(atPath: optiqMetadataURL.path)
        guard let rawQuantization = quantizationConfig(in: config) else {
            return QuantizationInspection(
                quantization: denseQuantization(config: config, snapshot: snapshot),
                missingFiles: [],
                unsupportedReason: nil
            )
        }

        guard let bits = intValue(rawQuantization["bits"]),
              let groupSize = intValue(rawQuantization["group_size"]) else {
            return QuantizationInspection(
                quantization: LocalModelQuantization(kind: "unknown", label: "Unknown quantization"),
                missingFiles: [],
                unsupportedReason: "Quantization metadata must include integer bits and group_size."
            )
        }

        // Packed 4-bit codes with a scale and a fractional zero point for
        // every 256 inputs: the backend loads it for a DFlash2 draft alone.
        if normalizedString(rawQuantization["quant_method"]) == "fractional-q4" {
            let supported = bits == 4 && groupSize == 256
                && normalizedString(rawQuantization["format"]) == "packed"
                && isDFlash2DraftConfig(config)
            return QuantizationInspection(
                quantization: LocalModelQuantization(
                    kind: "fractional_q4", label: "INT4 4-bit", bits: bits, groupSize: groupSize),
                missingFiles: [],
                unsupportedReason: supported
                    ? nil : "Packed INT4 weights are supported for DFlash2 drafts in groups of 256 only."
            )
        }

        let configuredMode = (rawQuantization["mode"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let mode = hasOptiQMetadata ? "optiq" : configuredMode ?? "affine"

        switch mode {
        case "affine":
            var unsupportedReason: String?
            if ![2, 4, 5, 6, 8].contains(bits) {
                unsupportedReason = "Unsupported affine bit width \(bits). Supported values are 2, 4, 5, 6, and 8."
            } else if ![32, 64, 128].contains(groupSize) {
                unsupportedReason = "Unsupported affine group_size \(groupSize). Supported values are 32, 64, and 128."
            }
            return QuantizationInspection(
                quantization: LocalModelQuantization(
                    kind: "affine",
                    label: "affine \(bits)-bit",
                    bits: bits,
                    groupSize: groupSize
                ),
                missingFiles: [],
                unsupportedReason: unsupportedReason
            )
        case "optiq":
            var missingFiles: [String] = []
            var unsupportedReason: String?
            var mixedBits: [Int] = []
            if hasOptiQMetadata {
                let metadata = optiqMetadata(in: optiqMetadataURL)
                mixedBits = metadata.mixedBits
                unsupportedReason = metadata.unsupportedReason
            } else {
                missingFiles.append("optiq_metadata.json")
            }
            missingFiles.append(contentsOf: optiqVisionSidecarsMissing(config: config, snapshot: snapshot))
            if groupSize != 64 {
                unsupportedReason = "Unsupported OptiQ group_size \(groupSize). Supported value is 64."
            } else if ![2, 4, 8].contains(bits) {
                unsupportedReason = "Unsupported OptiQ bit width \(bits). Supported values are 2, 4, and 8."
            }
            let bitsLabel = mixedBits.isEmpty
                ? "\(bits)-bit"
                : mixedBits.map { "\($0)" }.joined(separator: "/") + "-bit"
            return QuantizationInspection(
                quantization: LocalModelQuantization(
                    kind: "optiq",
                    label: "OptiQ \(bitsLabel)",
                    bits: bits,
                    groupSize: groupSize,
                    mixedBits: mixedBits
                ),
                missingFiles: missingFiles,
                unsupportedReason: unsupportedReason
            )
        case "mxfp4":
            let unsupportedReason = bits == 4 && groupSize == 32
                ? nil
                : "MXFP4 requires bits=4 and group_size=32."
            return QuantizationInspection(
                quantization: LocalModelQuantization(kind: "mxfp4", label: "MXFP4", bits: bits, groupSize: groupSize),
                missingFiles: [],
                unsupportedReason: unsupportedReason
            )
        case "mxfp8":
            let unsupportedReason = bits == 8 && groupSize == 32
                ? nil
                : "MXFP8 requires bits=8 and group_size=32."
            return QuantizationInspection(
                quantization: LocalModelQuantization(kind: "mxfp8", label: "MXFP8", bits: bits, groupSize: groupSize),
                missingFiles: [],
                unsupportedReason: unsupportedReason
            )
        default:
            return QuantizationInspection(
                quantization: LocalModelQuantization(
                    kind: "unknown",
                    label: mode.uppercased(),
                    bits: bits,
                    groupSize: groupSize
                ),
                missingFiles: [],
                unsupportedReason: "Unsupported quantization mode \(mode)."
            )
        }
    }

    private func quantizationConfig(in config: [String: Any]) -> [String: Any]? {
        (config["quantization"] as? [String: Any]) ?? (config["quantization_config"] as? [String: Any])
    }

    private func denseQuantization(config: [String: Any], snapshot: URL) -> LocalModelQuantization {
        let dtype = dtypeValue(config) ?? snapshotMetadataDtype(snapshot: snapshot)
        let label = dtypeDisplayLabel(dtype) ?? "Unknown"
        return LocalModelQuantization(kind: "dense", label: label, dtype: dtype)
    }

    private func snapshotMetadataDtype(snapshot: URL) -> String? {
        for filename in ["model_manifest.json", "mlx_config.json", "manifest.json"] {
            let metadataURL = snapshot.appendingPathComponent(filename)
            guard let data = try? Data(contentsOf: metadataURL),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { continue }
            if let dtype = dtypeValue(json) {
                return dtype
            }
        }
        return safetensorsWeightDtype(snapshot: snapshot)
    }

    private func safetensorsWeightDtype(snapshot: URL) -> String? {
        guard let enumerator = FileManager.default.enumerator(
            at: snapshot,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return nil }

        let files = enumerator.compactMap { $0 as? URL }
            .filter { $0.pathExtension.lowercased() == "safetensors" }
            .sorted { $0.path < $1.path }
        var bytesByDtype: [String: UInt64] = [:]
        for file in files {
            guard let json = safetensorsHeader(file) else { continue }
            for (name, value) in json where name != "__metadata__" {
                guard let tensor = value as? [String: Any],
                      let dtype = normalizedDtype(tensor["dtype"] as? String),
                      let offsets = tensor["data_offsets"] as? [Any], offsets.count == 2,
                      let start = uint64Value(offsets[0]),
                      let end = uint64Value(offsets[1]), end >= start
                else { continue }
                bytesByDtype[dtype, default: 0] += end - start
            }
        }
        return bytesByDtype.max { lhs, rhs in
            lhs.value == rhs.value ? lhs.key > rhs.key : lhs.value < rhs.value
        }?.key
    }

    private func safetensorsHeader(_ file: URL) -> [String: Any]? {
        guard let handle = try? FileHandle(forReadingFrom: file) else { return nil }
        defer { try? handle.close() }
        guard let lengthData = try? handle.read(upToCount: MemoryLayout<UInt64>.size),
              lengthData.count == MemoryLayout<UInt64>.size
        else { return nil }
        let headerLength = lengthData.withUnsafeBytes {
            UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self))
        }
        guard headerLength > 0, headerLength <= 64 * 1_024 * 1_024,
              let headerData = try? handle.read(upToCount: Int(headerLength)),
              headerData.count == Int(headerLength),
              let json = try? JSONSerialization.jsonObject(with: headerData) as? [String: Any]
        else { return nil }
        return json
    }

    private func uint64Value(_ value: Any?) -> UInt64? {
        if let number = value as? NSNumber, number.int64Value >= 0 {
            return number.uint64Value
        }
        if let string = value as? String {
            return UInt64(string.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return nil
    }

    private func dtypeValue(_ config: [String: Any]) -> String? {
        let raw = (config["torch_dtype"] as? String)
            ?? (config["dtype"] as? String)
            ?? ((config["text_config"] as? [String: Any])?["torch_dtype"] as? String)
            ?? ((config["text_config"] as? [String: Any])?["dtype"] as? String)
        return normalizedDtype(raw)
    }

    private func normalizedDtype(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "f16", "float16", "half":
            return "fp16"
        case "bfloat16":
            return "bf16"
        case "f32", "float32", "float":
            return "fp32"
        case "f64", "float64", "double":
            return "fp64"
        default:
            return normalized
        }
    }

    private func dtypeDisplayLabel(_ dtype: String?) -> String? {
        guard let dtype, !dtype.isEmpty else { return nil }
        switch dtype {
        case "fp16": return "FP16"
        case "bf16": return "BF16"
        case "fp32": return "FP32"
        case "fp64": return "FP64"
        default: return dtype.uppercased()
        }
    }

    private func optiqMetadata(in url: URL) -> (mixedBits: [Int], unsupportedReason: String?) {
        guard let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return ([], "optiq_metadata.json is not valid JSON.")
        }
        guard (json["method"] as? String) == "optiq_mixed_precision" else {
            return ([], "Unsupported OptiQ metadata method.")
        }
        guard let perLayer = json["per_layer"] as? [String: Any], !perLayer.isEmpty else {
            return ([], "optiq_metadata.json must include non-empty per_layer metadata.")
        }
        var bits = Set<Int>()
        for value in perLayer.values {
            guard let layer = value as? [String: Any],
                  let layerBits = intValue(layer["bits"]),
                  let groupSize = intValue(layer["group_size"]) else {
                return ([], "OptiQ per_layer entries must include integer bits and group_size.")
            }
            guard [2, 4, 8].contains(layerBits), groupSize == 64 else {
                return ([], "OptiQ per_layer entries must use bits 2, 4, or 8 with group_size 64.")
            }
            bits.insert(layerBits)
        }
        return (bits.sorted(), nil)
    }

    private func optiqVisionSidecarsMissing(config: [String: Any], snapshot: URL) -> [String] {
        guard let optiqVision = config["optiq_vision"] as? [String: Any],
              let sidecar = optiqVision["sidecar"] as? String,
              !sidecar.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return []
        }
        if FileManager.default.isReadableFile(atPath: snapshot.appendingPathComponent(sidecar).path) {
            return []
        }
        return [sidecar]
    }

    private func directorySize(_ url: URL) -> Double {
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.fileSizeKey, .isDirectoryKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }

        var total: UInt64 = 0
        var countedTargets = Set<String>()
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(
                forKeys: [.fileSizeKey, .isDirectoryKey, .isSymbolicLinkKey]
            ), values.isDirectory != true else {
                continue
            }

            let sizeURL = values.isSymbolicLink == true ? fileURL.resolvingSymlinksInPath() : fileURL
            let countedKey = sizeURL.path
            if countedTargets.contains(countedKey) {
                continue
            }
            countedTargets.insert(countedKey)

            if let targetValues = try? sizeURL.resourceValues(forKeys: [.fileSizeKey]),
               let size = targetValues.fileSize {
                total += UInt64(size)
            }
        }
        return Double(total)
    }
}
