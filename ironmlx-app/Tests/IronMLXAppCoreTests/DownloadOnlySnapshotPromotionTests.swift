import Foundation
import Testing

@testable import IronMLXAppCore

private final class CountingPreflight: ModelMetadataPreflighting, @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    let accepts: Bool

    init(accepts: Bool) {
        self.accepts = accepts
    }

    var calls: Int {
        lock.withLock { count }
    }

    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        lock.withLock { count += 1 }
        guard accepts else { throw ModelMetadataPreflightError.rejected("Error: unsupported model_type: llama") }
        return ModelMetadataPreflightResult(
            modelType: "llama",
            artifactRole: "base",
            quantization: ModelQuantizationPreflight(mode: "affine", bits: 4, groupSize: 64, overrideCount: 0)
        )
    }
}

private let repoID = "org/earlier-file-only-model"

/// A snapshot an earlier build kept for file use only after its metadata
/// check rejected the model.
private func fileOnlySnapshot(root: URL, tokenizer: Bool = true) throws -> URL {
    var files = [
        "config.json": Data(#"{"model_type":"llama"}"#.utf8),
        "model.safetensors": Data("weights".utf8),
    ]
    if tokenizer {
        files["tokenizer.json"] = Data("{}".utf8)
    }
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: repoID, files: files)
    var manifest = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    manifest.compatibility = ModelSnapshotCompatibility(
        modelType: "llama",
        artifactRole: "download_only",
        quantizationMode: nil,
        quantizationBits: nil,
        quantizationGroupSize: nil,
        downloadOnly: true,
        runtimeSupportError: "Error: unsupported model_type: llama"
    )
    try ModelDownloadStore(rootURL: root).writeManifest(manifest, to: snapshot)
    return snapshot
}

@Test func fileOnlySnapshotIsPromotedOnceTheBackendAcceptsIt() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = try fileOnlySnapshot(root: root)
    let filesBefore = try ModelSnapshotVerifier().loadManifest(at: snapshot).files
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.readiness(for: repoID)?.reasonCode == "download_only_model")

    let preflight = CountingPreflight(accepts: true)
    let promoter = DownloadOnlySnapshotPromoter(preflight: preflight)
    #expect(await promoter.promote(scanner.scan(loadedModels: []), scanner: scanner))
    let models = scanner.scan(loadedModels: [])

    let model = try #require(models.first { $0.id == repoID })
    #expect(model.readiness?.isLoadable == true)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.files == filesBefore)
    #expect(manifest.compatibility.artifactRole == "base")
    #expect(manifest.compatibility.downloadOnly == nil)
    #expect(manifest.compatibility.runtimeSupportError == nil)
    #expect(manifest.compatibility.quantizationBits == 4)
    #expect(await !promoter.promote(scanner.scan(loadedModels: []), scanner: scanner))
    #expect(preflight.calls == 1)
}

/// The backend launches from the path of a model the App restores.
@Test(arguments: [true, false])
func onlyRestoredFileOnlyModelsArePromotedBeforeLaunch(restored: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    _ = try fileOnlySnapshot(root: root)
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.resolveModelPath(for: repoID) == nil)
    let preflight = CountingPreflight(accepts: true)
    let config = AppConfig(defaultModel: restored ? repoID : nil, loadedModels: restored ? [repoID] : [])

    let promoted = await DownloadOnlySnapshotPromoter(preflight: preflight)
        .promoteRestoredModels(of: config, in: scanner.scan(loadedModels: []), scanner: scanner)
    #expect(promoted == restored)

    #expect((scanner.resolveModelPath(for: repoID) != nil) == restored)
    #expect(preflight.calls == (restored ? 1 : 0))
}

@Test func fileOnlySnapshotStaysFileOnlyWhileTheBackendRejectsIt() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = try fileOnlySnapshot(root: root)
    let before = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    let scanner = LocalModelScanner(rootURL: root)
    let preflight = CountingPreflight(accepts: false)
    let promoter = DownloadOnlySnapshotPromoter(preflight: preflight)

    for _ in 0..<2 {
        let models = scanner.scan(loadedModels: [])
        #expect(await !promoter.promote(models, scanner: scanner))
        #expect(models.first { $0.id == repoID }?.readiness?.reasonCode == "download_only_model")
    }
    #expect(try ModelSnapshotVerifier().loadManifest(at: snapshot) == before)
    // One check per App run.
    #expect(preflight.calls == 1)
}

@Test func runnableSnapshotIsNotPreflighted() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: repoID, files: [
        "config.json": Data(#"{"model_type":"llama"}"#.utf8), "tokenizer.json": Data("{}".utf8),
        "model.safetensors": Data("weights".utf8),
    ])
    let preflight = CountingPreflight(accepts: true)
    #expect(try await !DownloadOnlySnapshotPromotion.promoteIfSupported(snapshot: snapshot, preflight: preflight))
    #expect(preflight.calls == 0)
}

@Test func fileOnlySnapshotMissingRuntimeMetadataStaysFileOnly() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = try fileOnlySnapshot(root: root, tokenizer: false)
    #expect(try await !DownloadOnlySnapshotPromotion.promoteIfSupported(
        snapshot: snapshot,
        preflight: CountingPreflight(accepts: true)
    ))
    #expect(try ModelSnapshotVerifier().loadManifest(at: snapshot).compatibility.artifactRole == "download_only")
}

@Test func acceptedSnapshotThatDoesNotFitMemoryStaysFileOnly() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = try fileOnlySnapshot(root: root)
    let before = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    #expect(try await !DownloadOnlySnapshotPromotion.promoteIfSupported(
        snapshot: snapshot,
        preflight: CountingPreflight(accepts: true),
        physicalMemoryBytes: 1_024
    ))
    #expect(try ModelSnapshotVerifier().loadManifest(at: snapshot) == before)
    #expect(LocalModelScanner(rootURL: root).readiness(for: repoID)?.reasonCode == "download_only_model")
}
