import Foundation

/// A snapshot an earlier build kept for file use only can run on a later
/// build. The bundled backend's own preflight decides that, with the checks a
/// download of the same snapshot runs, so updating the App makes such a model
/// usable without fetching it again.
enum DownloadOnlySnapshotPromotion {
    /// Promotes `directory` when the backend now accepts its metadata and the
    /// snapshot can run here. Returns whether the manifest was rewritten; any
    /// other snapshot is left as it is.
    static func promoteIfSupported(
        snapshot directory: URL,
        preflight: any ModelMetadataPreflighting,
        physicalMemoryBytes: Int64 = Int64(clamping: ProcessInfo.processInfo.physicalMemory)
    ) async throws -> Bool {
        let verifier = ModelSnapshotVerifier()
        guard var manifest = try? verifier.loadManifest(at: directory),
              !manifest.usesCustomConfiguration,
              manifest.compatibility.downloadOnly == true
        else { return false }
        _ = try verifier.verifyStructure(snapshot: directory)
        let result: ModelMetadataPreflightResult
        do {
            result = try await preflight.validate(metadataDirectory: directory)
        } catch let error as ModelMetadataPreflightError where error.isModelRejection {
            return false
        }
        // Speech synthesis fetches resources beyond its files; a download
        // of the model completes those.
        guard result.artifactRole != "tts",
              result.modelType == manifest.compatibility.modelType,
              isRunnable(manifest, as: result, physicalMemoryBytes: physicalMemoryBytes)
        else { return false }
        manifest.compatibility = ModelSnapshotCompatibility(
            modelType: result.modelType,
            artifactRole: result.artifactRole,
            quantizationMode: result.quantization?.mode,
            quantizationBits: result.quantization?.bits,
            quantizationGroupSize: result.quantization?.groupSize,
            externalResources: manifest.compatibility.externalResources
        )
        try ModelDownloadStore.atomicWrite(manifest, to: directory.appendingPathComponent(ModelSnapshotManifest.filename))
        return true
    }

    /// Whether a verified snapshot holds what `compatibility` needs to run
    /// and fits this machine's memory.
    static func isRunnable(
        _ manifest: ModelSnapshotManifest,
        as compatibility: ModelMetadataPreflightResult,
        physicalMemoryBytes: Int64 = Int64(clamping: ProcessInfo.processInfo.physicalMemory)
    ) -> Bool {
        if compatibility.modelType == "bandit_v2" {
            guard compatibility.artifactRole == "audio_separation",
                  BanditModelSupport.hasSupportedWeights(manifest) else { return false }
        }
        let paths = Set(manifest.files.map(\.path))
        guard compatibility.requiredMetadataPaths(availablePaths: paths).allSatisfy(paths.contains) else { return false }
        let resources = ModelResourcePreflight(
            weightBytes: manifest.resources.weightBytes, remainingDownloadBytes: 0, availableDiskBytes: nil,
            physicalMemoryBytes: physicalMemoryBytes
        )
        return (try? resources.validate(requireResidentWeights: compatibility.requiresFullWeightResidency)) != nil
    }
}

/// Runs `DownloadOnlySnapshotPromotion` over the file-only models a scan
/// lists, checking each snapshot once per App run.
actor DownloadOnlySnapshotPromoter {
    static let shared = DownloadOnlySnapshotPromoter()

    private let preflight: any ModelMetadataPreflighting
    private var checked: Set<String> = []

    init(preflight: any ModelMetadataPreflighting = IronMLXModelMetadataPreflight()) {
        self.preflight = preflight
    }

    /// Promotes the models `config` restores at launch. The backend launches
    /// from their paths, which a file-only model does not have, so this comes
    /// before it starts; the scans of the App's windows come too late.
    /// Returns whether any was promoted, so the caller looks them up again.
    func promoteRestoredModels(of config: AppConfig, in models: [LocalModel], scanner: LocalModelScanner) async -> Bool {
        let restored = Set(config.restoredModelReferences)
        return await promote(models.filter { restored.contains($0.id) }, scanner: scanner)
    }

    /// Returns whether any snapshot of `models` was promoted, so the caller
    /// scans again.
    func promote(_ models: [LocalModel], scanner: LocalModelScanner) async -> Bool {
        var promoted = false
        for model in models where model.readiness?.reasonCode == "download_only_model" {
            for snapshot in scanner.activeSnapshots(for: model.id)
            where checked.insert(snapshot.standardizedFileURL.path).inserted {
                do {
                    if try await DownloadOnlySnapshotPromotion.promoteIfSupported(
                        snapshot: snapshot,
                        preflight: preflight
                    ) {
                        promoted = true
                        IronMLXAppLogger.info("event=download_only_snapshot_promoted model=\(model.id)")
                    }
                } catch {
                    IronMLXAppLogger.error(
                        "event=download_only_snapshot_promotion_failed model=\(model.id) error=\(error.localizedDescription)"
                    )
                }
            }
        }
        return promoted
    }
}
