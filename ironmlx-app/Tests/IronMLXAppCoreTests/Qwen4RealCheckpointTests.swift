import Foundation
import Testing
@testable import IronMLXAppCore

@Test(.enabled(if: ProcessInfo.processInfo.environment["IRONMLX_QWEN4_SMOKE_ROOT"] != nil))
func realQwen4AppDownloadPublishesAndRecognizesEmbeddedDraft() async throws {
    let root = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["IRONMLX_QWEN4_SMOKE_ROOT"]))
    let binary = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["IRONMLX_QWEN4_SMOKE_BINARY"]))
    let repo = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    let revision = "1818a053e7a73515b84be7661dd628c4db7e375f"
    let service = ModelDownloadService(rootURL: root,
        metadataPreflight: IronMLXModelMetadataPreflight(executableURL: binary),
        fileDownloader: ProviderModelFileDownloader(httpClient: URLSessionModelDownloadHTTPClient(), executableURL: binary),
        telemetryLogger: { print($0) })
    let result = await service.downloadHuggingFace(repoID: repo, token: nil, revision: revision)
    print(result)
    #expect(result.success)
    #expect(result.downloadOnly != true)
    let models = LocalModelScanner(rootURL: root).scan()
    let model = try #require(models.first(where: { $0.repoID == repo }))
    #expect(model.readiness?.isLoadable == true)
    #expect(model.capabilities?.supportsVision == true)
    #expect(model.capabilities?.supportsMtp == true)
    #expect(model.reasoning?.defaultEffort == "high")
    #expect(model.mtp?.candidates.first?.id == model.id)
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repo, commitSHA: revision)
    let manifest = try ModelSnapshotVerifier().verifyStructure(snapshot: snapshot)
    #expect(manifest.files.filter { $0.path.hasSuffix(".safetensors") }.count == 7)
    #expect(manifest.files.contains { $0.path == "tiktoken.model" })
    #expect(manifest.files.allSatisfy { !$0.path.hasSuffix(".py") })

    let importService = ModelImportService(
        rootURL: root.appendingPathComponent("import-preview", isDirectory: true),
        preflight: IronMLXModelMetadataPreflight(executableURL: binary)
    )
    let preview = try await importService.inspect(snapshot)
    #expect(preview.provider == .huggingFace)
    #expect(preview.repoID == repo)
    #expect(preview.compatibility.modelType == "qwen4_moe")
    #expect(!preview.downloadOnly)
}
