import Foundation
import Testing
@testable import IronMLXAppCore

@Test func banditRequiresTheMultiWeightsAndNoTokenizer() throws {
    let result = ModelMetadataPreflightResult(modelType: "bandit_v2", artifactRole: "audio_separation")
    #expect(result.requiredMetadataPaths(availablePaths: []) == ["config.json"])
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: "org/bandit", files: [
        "config.json": Data(#"{"model_type":"bandit_v2","checkpoint":"checkpoint-multi"}"#.utf8),
        "model.safetensors": Data("wrong".utf8)])
    let manifest = try ModelSnapshotVerifier().loadManifest(at: snapshot)
    #expect(!DownloadOnlySnapshotPromotion.isRunnable(manifest, as: result))
    let model = try #require(LocalModelScanner(rootURL: root).model(for: "org/bandit"))
    #expect(model.type == "audio_separation")
    #expect(model.readiness?.isLoadable == false)
    #expect(model.capabilities == nil)
}

// Exercise the actual scanner and preflight without modifying the user's snapshot.
@Test(.enabled(if: ProcessInfo.processInfo.environment["IRONMLX_BANDIT_DIR"] != nil))
func banditLiveSnapshotPromotion() async throws {
    let env = ProcessInfo.processInfo.environment
    let source = URL(fileURLWithPath: try #require(env["IRONMLX_BANDIT_DIR"]))
    let helper = URL(fileURLWithPath: try #require(env["IRONMLX_BANDIT_HELPER"]))
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let verifier = ModelSnapshotVerifier()
    var manifest = try verifier.verify(snapshot: source)
    let store = ModelDownloadStore(rootURL: root)
    let snapshot = try store.snapshotURL(provider: manifest.provider, repoID: manifest.repoID, commitSHA: manifest.commitSHA)
    try FileManager.default.createDirectory(at: snapshot.deletingLastPathComponent(), withIntermediateDirectories: true)
    try FileManager.default.copyItem(at: source, to: snapshot)
    manifest.compatibility.artifactRole = "download_only"
    manifest.compatibility.downloadOnly = true
    try store.writeManifest(manifest, to: snapshot)
    try store.updateRef(for: manifest)
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.readiness(for: manifest.repoID)?.isLoadable == true)
    let preflight = IronMLXModelMetadataPreflight(executableURL: helper)
    let preview = try await ModelImportService(rootURL: root, preflight: preflight).inspect(source)
    #expect(!preview.downloadOnly)
    #expect(preview.compatibility.artifactRole == "audio_separation")
    try await BanditModelSupport.upgradeDownloadOnlySnapshot(at: snapshot.path, preflight: preflight)
    let promoted = try verifier.verify(snapshot: snapshot)
    #expect(promoted.files == manifest.files)
    #expect(promoted.compatibility.artifactRole == "audio_separation")
    #expect(promoted.compatibility.downloadOnly != true)
    let row = try #require(scanner.model(for: manifest.repoID))
    #expect(row.type == "audio_separation")
    #expect(row.capabilities?.runtimeKind == "audio_separation")
    #expect(row.capabilities?.supportsAudio == true)
    #expect(row.capabilities?.supportsStreaming == false)
    #expect(row.capabilities?.supportsKvCache == false)
    #expect(scanner.resolveModelPath(for: manifest.repoID) == snapshot.path)
}
