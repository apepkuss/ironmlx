import Foundation

enum BanditModelSupport {
    // Same FP32 checkpoint as the native loader. Check the verified manifest
    // during scans and let the worker hash the actual bytes on every load.
    static let digest = "fd20ca0c9bb2d3358449a4027d2a4fdb1dea79252080673ff5d1eb4c17701c39"

    static func hasSupportedWeights(_ manifest: ModelSnapshotManifest) -> Bool {
        !manifest.usesCustomConfiguration && manifest.files.contains {
            $0.path == "model.safetensors" && $0.size == 148_327_072 && $0.sha256.lowercased() == digest
        }
    }

    static func isSupported(_ config: [String: Any], manifest: ModelSnapshotManifest) -> Bool {
        config["model_type"] as? String == "bandit_v2"
            && config["checkpoint"] as? String == "checkpoint-multi"
            && config["stems"] as? [String] == ["speech", "music", "sfx"]
            && config["sample_rate"] as? Int == 48000
            && config["n_fft"] as? Int == 2048
            && config["hop_length"] as? Int == 512
            && config["n_bands"] as? Int == 64
            && config["quantization"] == nil && config["quantization_config"] == nil
            && hasSupportedWeights(manifest)
    }

    static func upgradeDownloadOnlySnapshot(at path: String,
        preflight: any ModelMetadataPreflighting = IronMLXModelMetadataPreflight()) async throws {
        let directory = URL(fileURLWithPath: path)
        let manifest = try ModelSnapshotVerifier().loadManifest(at: directory)
        guard manifest.compatibility.downloadOnly == true else { return }
        guard try await DownloadOnlySnapshotPromotion.promoteIfSupported(snapshot: directory, preflight: preflight) else {
            throw ModelMetadataPreflightError.rejected("Unsupported Bandit v2 Multi checkpoint.")
        }
    }
}
