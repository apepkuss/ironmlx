import CryptoKit
import Foundation
import Testing

@testable import IronMLXAppCore

private let testCommit = String(repeating: "a", count: 40)

private actor FailingHuggingFaceDownloader: ModelFileDownloading {
    let error: any Error
    private(set) var calls = 0
    init(_ error: any Error) { self.error = error }
    func download(_ request: ResumableDownloadRequest,
                  progress: @escaping @Sendable (Int64) async -> Void) async throws -> ModelValidatedFile {
        calls += 1
        throw error
    }
}

private func fallbackDownloadRequest(root: URL) -> ResumableDownloadRequest {
    ResumableDownloadRequest(
        urlRequest: URLRequest(url: URL(string: "https://huggingface.co/org/model/resolve/\(testCommit)/model.safetensors")!),
        identity: ModelPartialIdentity(provider: .huggingFace, repoID: "org/model", commitSHA: testCommit,
                                       path: "model.safetensors", expectedSize: 7,
                                       expectedSHA256: sha256(Data("weights".utf8)), etag: nil),
        destination: root.appendingPathComponent("model.safetensors")
    )
}

@Test(arguments: [0, 3])
func huggingFaceNetworkFailureFallsBackAndMigratesCommittedPrefix(committed: Int) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let request = fallbackDownloadRequest(root: root)
    let cache = request.destination.appendingPathExtension("hf-transfer")
    let etag = request.identity.expectedSHA256
    let source = cache.appendingPathComponent("models--org--model/blobs/\(etag).sync.part")
    try FileManager.default.createDirectory(at: source.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data("""
    {"version":1,"provider":"huggingface","repo_id":"org/model","commit_sha":"\(testCommit)",
     "path":"model.safetensors","expected_size":7,"expected_sha256":"\(etag)","etag":"\(etag)"}
    """.utf8).write(to: cache.appendingPathComponent("identity.json"))
    try (Data("weights".utf8) + UInt64(committed).littleEndianData).write(to: source)
    let client = FakeModelDownloadHTTPClient()
    client.streamResponses[request.urlRequest.url!.absoluteString] = StreamFixture(
        data: Data("weights".utf8).dropFirst(committed), statusCode: committed == 0 ? 200 : 206,
        headers: committed == 0 ? [:] : ["Content-Range": "bytes 3-6/7"], error: nil
    )
    let primary = FailingHuggingFaceDownloader(RustHuggingFaceTransferError.processFailed(
        "Error: hf-hub Range download failed\nCaused by: error sending request\nclient error (Connect)\ntls handshake eof"
    ))
    let downloader = ProviderModelFileDownloader(huggingFace: primary, httpClient: client)
    let result = try await downloader.download(request, progress: { _ in })
    #expect(result.sha256 == request.identity.expectedSHA256)
    #expect(try Data(contentsOf: request.destination) == Data("weights".utf8))
    #expect(client.streamRequests.first?.range == (committed == 0 ? nil : "bytes=3-"))
    #expect(!FileManager.default.fileExists(atPath: cache.path))
    #expect(await primary.calls == 1)
}

@Test func huggingFaceFallbackInterruptionResumesWithoutRestartingRustTransfer() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let request = fallbackDownloadRequest(root: root)
    let client = FakeModelDownloadHTTPClient()
    client.streamResponses[request.urlRequest.url!.absoluteString] = StreamFixture(
        data: Data("wei".utf8), statusCode: 200, headers: ["ETag": "stable"], error: URLError(.networkConnectionLost)
    )
    let primary = FailingHuggingFaceDownloader(RustHuggingFaceTransferError.processFailed("error sending request: tls handshake eof"))
    let downloader = ProviderModelFileDownloader(huggingFace: primary, httpClient: client)
    await #expect(throws: URLError.self) { try await downloader.download(request, progress: { _ in }) }
    #expect(ResumableFileDownloader.recoverableBytes(destination: request.destination, identity: request.identity) == 3)
    var changed = request.identity
    changed.commitSHA = String(repeating: "c", count: 40)
    #expect(ResumableFileDownloader.recoverableBytes(destination: request.destination, identity: changed) == nil)
    client.streamResponses[request.urlRequest.url!.absoluteString] = StreamFixture(
        data: Data("ghts".utf8), statusCode: 206, headers: ["ETag": "stable", "Content-Range": "bytes 3-6/7"], error: nil
    )
    let result = try await downloader.download(request, progress: { _ in })
    #expect(result.sha256 == request.identity.expectedSHA256)
    #expect(client.streamRequests.last?.range == "bytes=3-")
    #expect(client.streamRequests.last?.ifRange == "stable")
    #expect(await primary.calls == 1)
}

@Test func huggingFaceFallbackStillRejectsCorruptWeights() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let request = fallbackDownloadRequest(root: root)
    let client = FakeModelDownloadHTTPClient()
    client.streamResponses[request.urlRequest.url!.absoluteString] = StreamFixture(
        data: Data("corrupt".utf8), statusCode: 200, headers: [:], error: nil
    )
    let primary = FailingHuggingFaceDownloader(RustHuggingFaceTransferError.processFailed("error sending request"))
    let downloader = ProviderModelFileDownloader(huggingFace: primary, httpClient: client)
    await #expect(throws: ResumableDownloadError.self) { try await downloader.download(request, progress: { _ in }) }
    #expect(!FileManager.default.fileExists(atPath: request.destination.path))
}

@Test(arguments: [URLError.Code.secureConnectionFailed, .timedOut, .networkConnectionLost])
func modelDownloadTransportFailureKeepsFileOnlyChoiceAndExplainsRecovery(networkCode: URLError.Code) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "org/network-download-only"
    configureDownloadOnlyFixture(client, repoID: repoID)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: "unsupported model_type: embedding_gemma2"),
        fileDownloader: FailingHuggingFaceDownloader(URLError(networkCode)), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect((await service.resumeDownload(provider: .huggingFace, repoID: repoID, token: nil, downloadOnly: true)).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "interrupted" }
    let status = try #require(await service.downloadStatuses().first)
    #expect(status.downloadOnly == true)
    let expected = networkCode == .secureConnectionFailed ? "download_tls_failed" : networkCode == .timedOut ? "download_network_timeout" : "download_network_failed"
    #expect(status.errorCode == expected)
}

@Test(arguments: ["auth", "integrity", "cancellation", "protocol"])
func huggingFaceFallbackDoesNotBypassNonNetworkFailures(fault: String) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let error: any Error
    switch fault {
    case "auth": error = RustHuggingFaceTransferError.processFailed("Download endpoint returned HTTP 401.")
    case "integrity": error = ResumableDownloadError.downloadedChecksumMismatch(expected: "a", actual: "b")
    case "cancellation": error = CancellationError()
    default: error = RustHuggingFaceTransferError.invalidResponse("missing completion event")
    }
    let downloader = ProviderModelFileDownloader(huggingFace: FailingHuggingFaceDownloader(error), httpClient: client)
    do {
        _ = try await downloader.download(fallbackDownloadRequest(root: root), progress: { _ in })
        Issue.record("Non-network failure unexpectedly succeeded")
    } catch {}
    #expect(client.streamRequests.isEmpty)
}

@Test func urlSessionHTTPClientStreamsDelegateDataBlocksWithoutByteIteration() async throws {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [ChunkedDownloadURLProtocol.self]
    let client = URLSessionModelDownloadHTTPClient(sessionConfiguration: configuration)
    let collector = StreamingResponseCollector()

    try await client.stream(
        for: URLRequest(url: URL(string: "https://stream.test/model.safetensors")!),
        onResponse: { response in
            await collector.record(statusCode: response.statusCode)
        },
        onData: { data in
            try Task.checkCancellation()
            await collector.append(data)
        }
    )

    let result = await collector.result()
    #expect(result.statusCode == 200)
    #expect(result.body == ChunkedDownloadURLProtocol.body)
    #expect(result.callbackCount > 0)
}

@Test func urlSessionHTTPClientStopsAfterChunkHandlerFailure() async throws {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [ChunkedDownloadURLProtocol.self]
    let client = URLSessionModelDownloadHTTPClient(sessionConfiguration: configuration)
    let collector = StreamingResponseCollector()

    await #expect(throws: StreamingResponseTestError.self) {
        try await client.stream(
            for: URLRequest(url: URL(string: "https://stream.test/model.safetensors")!),
            onResponse: { _ in },
            onData: { data in
                await collector.append(data)
                throw StreamingResponseTestError.rejectedChunk
            }
        )
    }

    let result = await collector.result()
    #expect(result.callbackCount == 1)
}

@Test func urlSessionHTTPClientCancelsAnActiveDelegateStream() async throws {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [SuspendedDownloadURLProtocol.self]
    let client = URLSessionModelDownloadHTTPClient(sessionConfiguration: configuration)
    let firstChunk = StreamingSignal()
    let download = Task {
        try await client.stream(
            for: URLRequest(url: URL(string: "https://stream.test/large-model.safetensors")!),
            onResponse: { _ in },
            onData: { _ in
                await firstChunk.signal()
            }
        )
    }

    await firstChunk.wait()
    download.cancel()

    await #expect(throws: CancellationError.self) {
        try await download.value
    }
}

@Test func rustHuggingFaceTransferCancellationTerminatesChildProcess() async throws {
    let root = try temporaryDirectory()
    let executable = root.appendingPathComponent("fake-ironmlx")
    try Data("""
    #!/bin/sh
    trap 'exit 0' TERM INT
    printf '%s\\n' '{"type":"progress","bytes":1,"total":10}'
    while true; do sleep 1; done
    """.utf8).write(to: executable)
    try FileManager.default.setAttributes(
        [.posixPermissions: NSNumber(value: Int16(0o700))],
        ofItemAtPath: executable.path
    )
    let destination = root.appendingPathComponent("model.safetensors")
    let request = ResumableDownloadRequest(
        urlRequest: URLRequest(url: URL(string: "https://huggingface.co/org/model/resolve/\(testCommit)/model.safetensors")!),
        identity: ModelPartialIdentity(
            provider: .huggingFace,
            repoID: "org/model",
            commitSHA: testCommit,
            path: "model.safetensors",
            expectedSize: 10,
            expectedSHA256: String(repeating: "b", count: 64),
            etag: nil
        ),
        destination: destination
    )
    let started = StreamingSignal()
    let download = Task {
        try await RustHuggingFaceFileDownloader(executableURL: executable).download(
            request,
            progress: { bytes in
                if bytes > 0 {
                    await started.signal()
                }
            }
        )
    }

    await started.wait()
    download.cancel()

    await #expect(throws: CancellationError.self) {
        try await download.value
    }
    #expect(!FileManager.default.fileExists(atPath: destination.path))
}

@Test func rustHuggingFacePartialReportsOnlyIdentityBoundCommittedBytes() throws {
    let root = try temporaryDirectory()
    let destination = root.appendingPathComponent("model.safetensors")
    let cache = destination.appendingPathExtension("hf-transfer")
    let etag = String(repeating: "c", count: 64)
    let identity = ModelPartialIdentity(
        provider: .huggingFace,
        repoID: "org/model",
        commitSHA: testCommit,
        path: "model.safetensors",
        expectedSize: 10,
        expectedSHA256: String(repeating: "b", count: 64),
        etag: nil
    )
    try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
    try Data("""
    {
      "version": 1,
      "provider": "huggingface",
      "repo_id": "org/model",
      "commit_sha": "\(testCommit)",
      "path": "model.safetensors",
      "expected_size": 10,
      "expected_sha256": "\(identity.expectedSHA256)",
      "etag": "\(etag)"
    }
    """.utf8).write(to: cache.appendingPathComponent("identity.json"))
    let partial = cache
        .appendingPathComponent("models--org--model/blobs", isDirectory: true)
        .appendingPathComponent(etag)
        .appendingPathExtension("sync.part")
    try FileManager.default.createDirectory(
        at: partial.deletingLastPathComponent(),
        withIntermediateDirectories: true
    )
    try Data().write(to: partial)
    let handle = try FileHandle(forWritingTo: partial)
    try handle.truncate(atOffset: 18)
    try handle.seek(toOffset: 10)
    try handle.write(contentsOf: UInt64(4).littleEndianData)
    try handle.close()

    #expect(
        RustHuggingFaceFileDownloader.recoverableBytes(
            destination: destination,
            identity: identity
        ) == 4
    )
    var changed = identity
    changed.commitSHA = String(repeating: "d", count: 40)
    #expect(
        RustHuggingFaceFileDownloader.recoverableBytes(
            destination: destination,
            identity: changed
        ) == 0
    )
}

@MainActor
@Test func dashboardBridgeRegistersModelDownloadHandlers() {
    #expect(DashboardBridge.handlerNames.contains("downloadModel"))
    #expect(DashboardBridge.handlerNames.contains("cancelModelDownload"))
    #expect(DashboardBridge.handlerNames.contains("searchHF"))
    #expect(DashboardBridge.handlerNames.contains("cancelHFSearch"))
    #expect(DashboardBridge.handlerNames.contains("listModelVersions"))
    #expect(DashboardBridge.handlerNames.contains("activateModelVersion"))
    #expect(DashboardBridge.handlerNames.contains("deleteModelVersions"))
}

@Test func huggingFaceSearchUsesMlxFilterAndSort() async throws {
    let client = FakeModelDownloadHTTPClient()
    client.dataResponses["https://huggingface.co/api/models?search=qwen&sort=downloads&direction=-1&limit=20&filter=mlx&full=true"] =
        .success(Data("""
        [{"id":"mlx-community/Qwen3-0.6B-4bit","sha":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","downloads":123,"likes":4,"pipeline_tag":"text-generation"}]
        """.utf8))
    let service = ModelDownloadService(rootURL: try temporaryDirectory(), httpClient: client)

    let results = try await service.searchHuggingFace(
        query: "qwen",
        sort: "downloads",
        token: "hf_search"
    )

    #expect(results.map(\.id) == ["mlx-community/Qwen3-0.6B-4bit"])
    #expect(results.first?.sha == String(repeating: "a", count: 40))
    #expect(client.dataRequests == [
        "https://huggingface.co/api/models?search=qwen&sort=downloads&direction=-1&limit=20&filter=mlx&full=true",
    ])
    #expect(client.dataAuthorizationHeaders == ["Bearer hf_search"])
}

@Test func huggingFaceSearchResolvesMissingCommitFromRepositoryDetails() async throws {
    let client = FakeModelDownloadHTTPClient()
    let searchURL =
        "https://huggingface.co/api/models?search=minicpm&sort=downloads&direction=-1&limit=20&filter=mlx&full=true"
    let detailURL = "https://huggingface.co/api/models/mlx-community/MiniCPM-V-4.6-bf16?blobs=true"
    client.dataResponses[searchURL] = .success(Data("""
    [{"id":"mlx-community/MiniCPM-V-4.6-bf16","downloads":123}]
    """.utf8))
    client.dataResponses[detailURL] = .success(Data("""
    {"sha":"\(testCommit)","siblings":[]}
    """.utf8))
    let service = ModelDownloadService(rootURL: try temporaryDirectory(), httpClient: client)

    let results = try await service.searchHuggingFace(
        query: "minicpm",
        sort: "downloads",
        token: nil
    )

    #expect(results.first?.sha == testCommit)
    #expect(client.dataRequests == [searchURL, detailURL])
}

@Test func huggingFaceSearchPropagatesCancellationWhileResolvingMissingCommit() async throws {
    let resolutionStarted = StreamingSignal()
    let client = CancellableHuggingFaceSearchHTTPClient(
        resolutionStarted: resolutionStarted
    )
    let service = ModelDownloadService(
        rootURL: try temporaryDirectory(),
        httpClient: client
    )
    let search = Task {
        try await service.searchHuggingFace(
            query: "minicpm",
            sort: "downloads",
            token: nil
        )
    }

    await resolutionStarted.wait()
    search.cancel()

    await #expect(throws: CancellationError.self) {
        _ = try await search.value
    }
}

@Test func huggingFaceCanonicalRepoIDUsesExactResolutionWithoutFuzzySearch() async throws {
    let client = FakeModelDownloadHTTPClient()
    let repoID = "mlx-community/MiniCPM-V-4.6-bf16"
    let detailURL = "https://huggingface.co/api/models/\(repoID)?blobs=true"
    client.dataResponses[detailURL] = .success(Data("""
    {"sha":"\(testCommit)","siblings":[]}
    """.utf8))
    let service = ModelDownloadService(rootURL: try temporaryDirectory(), httpClient: client)

    let results = try await service.searchHuggingFace(
        query: repoID,
        sort: "downloads",
        token: "hf_private"
    )

    #expect(results.map(\.id) == [repoID])
    #expect(results.first?.sha == testCommit)
    #expect(client.dataRequests == [detailURL])
    #expect(client.dataAuthorizationHeaders == ["Bearer hf_private"])
}

@Test func huggingFaceCanonicalRepoIDFailureDoesNotFallBackToFuzzySearch() async throws {
    let client = FakeModelDownloadHTTPClient()
    let repoID = "mlx-community/Does-Not-Exist"
    let detailURL = "https://huggingface.co/api/models/\(repoID)?blobs=true"
    client.dataResponses[detailURL] = .failure(ModelDownloadHTTPError(statusCode: 404))
    let service = ModelDownloadService(rootURL: try temporaryDirectory(), httpClient: client)

    await #expect(throws: RepositoryResolutionError.self) {
        _ = try await service.searchHuggingFace(
            query: repoID,
            sort: "downloads",
            token: nil
        )
    }

    #expect(client.dataRequests == [detailURL])
}

@Test func huggingFaceDownloadPinsCommitVerifiesAndAtomicallyPublishes() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let config = Data(#"{"model_type":"llama"}"#.utf8)
    let weights = Data("weights".utf8)
    configureHuggingFace(
        client,
        repoID: "mlx-community/Tiny-4bit",
        files: [
            ("config.json", config, nil),
            ("tokenizer.json", Data("{}".utf8), nil),
            ("model.safetensors", weights, sha256(weights)),
        ]
    )
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )

    let result = await service.downloadHuggingFace(repoID: "mlx-community/Tiny-4bit", token: nil)

    #expect(result.success)
    let repository = try ModelRepositoryLayout.repositoryRoot(
        rootURL: root,
        provider: .huggingFace,
        repoID: "mlx-community/Tiny-4bit"
    )
    let snapshot = repository
        .appendingPathComponent("snapshots", isDirectory: true)
        .appendingPathComponent(testCommit, isDirectory: true)
    let manifest = try ModelSnapshotVerifier().verify(
        snapshot: snapshot,
        expectedProvider: .huggingFace,
        expectedRepoID: "mlx-community/Tiny-4bit"
    )
    #expect(manifest.commitSHA == testCommit)
    #expect(try String(contentsOf: repository.appendingPathComponent("refs/main"), encoding: .utf8)
        .trimmingCharacters(in: .whitespacesAndNewlines) == testCommit)
    #expect(client.streamRequests.allSatisfy { $0.url.contains("/resolve/\(testCommit)/") })
    #expect(!FileManager.default.fileExists(
        atPath: repository.appendingPathComponent(".downloads/\(testCommit)/snapshot").path
    ))
}

@Test func dflash2DraftDownloadAllowsMissingTokenizerAndPublishesAuxiliaryArtifact() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let repoID = "z-lab/Qwen3.8-27B-DFlash2"
    let config = Data(#"{"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":8},"model_type":"qwen3"}"#.utf8)
    let weights = Data("dflash2-weights".utf8)
    configureHuggingFace(
        client,
        repoID: repoID,
        files: [
            ("config.json", config, nil),
            ("model.safetensors", weights, sha256(weights)),
        ]
    )
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: AcceptingDFlash2MetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )

    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)

    #expect(result.success)
    let repository = try ModelRepositoryLayout.repositoryRoot(
        rootURL: root,
        provider: .huggingFace,
        repoID: repoID
    )
    let snapshot = repository
        .appendingPathComponent("snapshots", isDirectory: true)
        .appendingPathComponent(testCommit, isDirectory: true)
    let manifest = try ModelSnapshotVerifier().verify(
        snapshot: snapshot,
        expectedProvider: .huggingFace,
        expectedRepoID: repoID
    )
    #expect(manifest.compatibility.modelType == "qwen3")
    #expect(manifest.compatibility.artifactRole == ModelArtifactRole.dflash2Drafter)
    #expect(!FileManager.default.fileExists(atPath: snapshot.appendingPathComponent("tokenizer.json").path))
    #expect(client.streamRequests.contains { $0.url.hasSuffix("model.safetensors") })
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.scan().isEmpty)
    #expect(scanner.resolveModelPath(for: repoID) == nil)
}

@Test func baseDownloadWithoutTokenizerIsRejectedBeforeWeightRequest() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let repoID = "mlx-community/Base-Without-Tokenizer"
    let weights = Data("weights".utf8)
    configureHuggingFace(
        client,
        repoID: repoID,
        files: [
            ("config.json", Data(#"{"model_type":"llama"}"#.utf8), nil),
            ("model.safetensors", weights, sha256(weights)),
        ]
    )
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )

    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)

    #expect(!result.success)
    #expect(result.code == "repo_missing_metadata")
    #expect(!client.streamRequests.contains { $0.url.hasSuffix("model.safetensors") })
}

@Test func huggingFaceDownloadRepairsAKnownCorruptCommitWithoutDeletingItBeforePublish() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let repoID = "mlx-community/Tiny-4bit"
    let weights = Data("weights".utf8)
    configureHuggingFace(
        client,
        repoID: repoID,
        files: [
            ("config.json", Data(#"{"model_type":"llama"}"#.utf8), nil),
            ("tokenizer.json", Data("{}".utf8), nil),
            ("model.safetensors", weights, sha256(weights)),
        ]
    )
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )
    #expect((await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    let repository = try ModelRepositoryLayout.repositoryRoot(
        rootURL: root,
        provider: .huggingFace,
        repoID: repoID
    )
    let snapshot = repository
        .appendingPathComponent("snapshots", isDirectory: true)
        .appendingPathComponent(testCommit, isDirectory: true)
    try Data("damaged".utf8).write(
        to: snapshot.appendingPathComponent("model.safetensors")
    )
    try ModelDownloadStore.atomicWrite(
        ModelSnapshotIntegrityRecord(
            provider: .huggingFace,
            repoID: repoID,
            commitSHA: testCommit,
            state: .corrupt,
            error: "test damage"
        ),
        to: snapshot.appendingPathComponent(ModelSnapshotIntegrityRecord.filename)
    )

    let repaired = await service.downloadHuggingFace(repoID: repoID, token: nil)

    #expect(repaired.success)
    _ = try ModelSnapshotVerifier().verify(
        snapshot: snapshot,
        expectedProvider: .huggingFace,
        expectedRepoID: repoID
    )
    #expect(
        try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors"))
            == weights
    )
    #expect(
        try FileManager.default.contentsOfDirectory(
            atPath: repository.appendingPathComponent(".trash", isDirectory: true).path
        ).count == 1
    )
}

@Test func unsupportedMetadataIsRejectedBeforeWeightRequest() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let config = Data(#"{"model_type":"unsupported"}"#.utf8)
    let weights = Data("weights".utf8)
    configureHuggingFace(
        client,
        repoID: "mlx-community/Unsupported",
        files: [
            ("config.json", config, nil),
            ("tokenizer.json", Data("{}".utf8), nil),
            ("model.safetensors", weights, sha256(weights)),
        ]
    )
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: RejectingMetadataPreflight(),
        telemetryLogger: { _ in }
    )

    let result = await service.downloadHuggingFace(repoID: "mlx-community/Unsupported", token: nil)

    #expect(!result.success)
    #expect(result.code == "unsupported_model_metadata")
    #expect(!client.streamRequests.contains { $0.url.hasSuffix("model.safetensors") })
}

private struct DownloadOnlyRejectingPreflight: ModelMetadataPreflighting {
    var message = "Error: unsupported model_type: embedding_gemma2 (expected 'llama')"
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        throw ModelMetadataPreflightError.rejected(message)
    }
}

private func configureDownloadOnlyFixture(
    _ client: FakeModelDownloadHTTPClient, repoID: String, tokenizer: Bool = true,
    config: Data = Data(#"{"model_type":"embedding_gemma2"}"#.utf8)
) {
    let weights = Data("weights".utf8)
    var files: [(path: String, data: Data, sha256: String?)] = [
        ("config.json", config, nil),
        ("model.safetensors", weights, sha256(weights)),
    ]
    if tokenizer { files.append(("tokenizer.json", Data("{}".utf8), nil)) }
    configureHuggingFace(client, repoID: repoID, files: files)
    client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"] =
        client.dataResponses["https://huggingface.co/api/models/\(repoID)?blobs=true"]
}

// Whatever the backend's reason for not running a model, its files stay
// downloadable once the user asks for them.
@Test(arguments: ["Error: unsupported model_type: embedding_gemma2 (expected 'llama')",
                  "Error: unsupported quantization.mode `future_format`",
                  "Invalid config.json", "Error: DFlash2 config missing integer num_target_layers"])
func downloadOnlyCompletesVerifiedSnapshotWithoutMakingItLoadable(message: String) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/download-only"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: message),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(client.streamRequests.isEmpty)
    #expect(await service.downloadStatuses().first?.canContinueDownload == true)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.downloadOnly == true)
    #expect(manifest.compatibility.runtimeSupportError == message)
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == Data("weights".utf8))
    #expect(await service.downloadStatuses().first?.downloadOnly == true)
    let scanner = LocalModelScanner(rootURL: root)
    let model = try #require(scanner.scan().first)
    #expect(model.readiness?.reasonCode == "download_only_model")
    #expect(model.readiness?.isLoadable == false)
    #expect(scanner.resolveModelPath(for: repoID) == nil)
    #expect(scanner.downloadedSnapshotDirectory(for: repoID) == snapshot)
    #expect(scanner.downloadedSnapshotDirectory(for: "../../invalid") == nil)
    #expect(await service.downloadHuggingFace(repoID: repoID, token: nil).downloadOnly == true)
}

@Test(arguments: ["split", "consolidated", "vocab.json", "merges.txt", "tokenizer_config.json", "preprocessor_config.json"], [false, true])
func qwen3ASRDownloadOnlyUsesASRMetadata(layout: String, forcedAligner: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = forcedAligner ? "mlx-community/Qwen3-ForcedAligner-0.6B-8bit" : "mlx-community/Qwen3-ASR-0.6B-8bit"
    let client = FakeModelDownloadHTTPClient()
    let message = forcedAligner ? "Error: unsupported model_type: qwen3_forced_aligner" : "Error: unsupported model_type: qwen3_asr (expected 'llama')"
    let weights = Data("asr-weights".utf8)
    var files: [(path: String, data: Data, sha256: String?)] = [
        ("config.json", Data(#"{"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"]}"#.utf8), nil),
        ("tokenizer_config.json", Data("{}".utf8), nil),
        ("preprocessor_config.json", Data("{}".utf8), nil),
        ("model.safetensors", weights, sha256(weights)),
    ]
    if layout == "consolidated" {
        files.append(("tokenizer.json", Data("{}".utf8), nil))
    } else {
        files.append(("vocab.json", Data(#"{"hello":0}"#.utf8), nil))
        files.append(("merges.txt", Data("#version: 0.2\nh e\n".utf8), nil))
    }
    files.removeAll { $0.path == layout }
    configureHuggingFace(client, repoID: repoID, files: files)
    client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"] =
        client.dataResponses["https://huggingface.co/api/models/\(repoID)?blobs=true"]
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: message),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await service.downloadStatuses().first?.canContinueDownload == true)
    #expect(client.streamRequests.isEmpty)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition {
        let queue = await service.downloadQueueSnapshot()
        return queue.activeCount == 0 && queue.queuedCount == 0
    }
    let status = try #require(await service.downloadStatuses().first)
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    #expect(status.status == "completed")
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.modelType == "qwen3_asr")
    #expect(manifest.compatibility.downloadOnly == true)
    #expect(manifest.compatibility.runtimeSupportError == message)
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == weights)
    for path in ["tokenizer_config.json", "preprocessor_config.json"] where path != layout {
        #expect(manifest.files.contains { $0.path == path })
    }
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.model(for: repoID)?.type == "asr")
    #expect(scanner.readiness(for: repoID)?.isLoadable == false)
    #expect(scanner.resolveModelPath(for: repoID) == nil)
    #expect(scanner.downloadedSnapshotDirectory(for: repoID) == snapshot)
}

@Test(arguments: [false, true])
func nemotronDiarizationDownloadOnlyDoesNotRequireTextTokenizer(corruptWeights: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "mlx-community/Nemotron-3-Diarization"
    let message = "Error: unsupported model_type: nemotron_diarization"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID, tokenizer: false,
        config: Data(#"{"model_type":"nemotron_diarization","num_speakers":8,"processor_config":{"sampling_rate":16000}}"#.utf8))
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: message),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await service.downloadStatuses().first?.canContinueDownload == true)
    #expect(client.streamRequests.isEmpty)
    if corruptWeights {
        client.streamResponses["https://huggingface.co/\(repoID)/resolve/\(testCommit)/model.safetensors"] =
            StreamFixture(data: Data("damaged".utf8))
    }
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition {
        let queue = await service.downloadQueueSnapshot()
        return queue.activeCount == 0 && queue.queuedCount == 0
    }
    let status = try #require(await service.downloadStatuses().first)
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    if corruptWeights {
        #expect(status.status == "corrupt")
        #expect(!FileManager.default.fileExists(atPath: snapshot.path))
        return
    }
    #expect(status.status == "completed")
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.modelType == "nemotron_diarization")
    #expect(manifest.compatibility.downloadOnly == true)
    #expect(manifest.compatibility.runtimeSupportError == message)
    #expect(!FileManager.default.fileExists(atPath: snapshot.appendingPathComponent("tokenizer.json").path))
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == Data("weights".utf8))
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.readiness(for: repoID)?.reasonCode == "download_only_model")
    #expect(scanner.readiness(for: repoID)?.isLoadable == false)
    #expect(scanner.resolveModelPath(for: repoID) == nil)
    #expect(scanner.downloadedSnapshotDirectory(for: repoID) == snapshot)
    #expect(await service.downloadHuggingFace(repoID: repoID, token: nil).downloadOnly == true)
}

@Test func nemotronDiarizationRunnableDownloadDoesNotRequireTextTokenizer() async throws {
    struct NativeDiarizationPreflight: ModelMetadataPreflighting {
        func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
            ModelMetadataPreflightResult(modelType: "nemotron_diarization", artifactRole: "diarization")
        }
    }
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "mlx-community/Nemotron-3-Diarization"
    let client = FakeModelDownloadHTTPClient()
    let config = Data(#"{"model_type":"nemotron_diarization","dtype":"bfloat16","num_speakers":8,"output_subsampling_factor":1,"encoder_config":{"d_model":512,"n_layers":31,"n_heads":8,"feat_in":128},"processor_config":{"sampling_rate":16000,"n_fft":512,"hop_length":160},"modules_config":{"num_speakers":8,"fc_d_model":512,"tf_d_model":192}}"#.utf8)
    configureDownloadOnlyFixture(client, repoID: repoID, tokenizer: false, config: config)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: NativeDiarizationPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(result.success)
    #expect(result.downloadOnly != true)
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.artifactRole == "diarization")
    #expect(manifest.compatibility.downloadOnly == nil)
    let model = try #require(LocalModelScanner(rootURL: root).model(for: repoID))
    #expect(model.type == "diarization")
    #expect(model.readiness?.isLoadable == true)
}

@Test func banditWithOtherWeightsIsReportedBeforeTheWeightsAreFetched() async throws {
    struct BanditPreflight: ModelMetadataPreflighting {
        func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
            ModelMetadataPreflightResult(modelType: "bandit_v2", artifactRole: "audio_separation")
        }
    }
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/other-bandit-weights"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID, tokenizer: false,
        config: Data(#"{"model_type":"bandit_v2","checkpoint":"checkpoint-multi","stems":["speech","music","sfx"]}"#.utf8))
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: BanditPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    let rejected = try #require(await service.downloadStatuses().first)
    #expect(rejected.errorCode == "unsupported_model_metadata")
    #expect(rejected.canContinueDownload == true)
    #expect(client.streamRequests.isEmpty)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let model = try #require(LocalModelScanner(rootURL: root).model(for: repoID))
    #expect(model.type == "audio_separation")
    #expect(model.readiness?.reasonCode == "download_only_model")
}

@Test func downloadOnlyDFlash2DraftCompletesWithoutItsOwnTokenizer() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "incoai/Qwen3.6-35B-A3B-DFlash2"
    let message = "Error: unsupported DFlash2 configuration: target_layer_ids count 8 differs from draft layer count 6"
    let client = FakeModelDownloadHTTPClient()
    let config = Data(#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":6,"num_target_layers":40,"dflash_config":{"block_size":8,"target_layer_ids":[1,6,11,16,22,27,32,37]}}"#.utf8)
    configureDownloadOnlyFixture(client, repoID: repoID, tokenizer: false, config: config)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: message),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await service.downloadStatuses().first?.canContinueDownload == true)
    #expect(client.streamRequests.isEmpty)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.artifactRole == "dflash2_drafter")
    #expect(manifest.compatibility.downloadOnly == true)
    #expect(manifest.compatibility.runtimeSupportError == message)
    #expect(!FileManager.default.fileExists(atPath: snapshot.appendingPathComponent("tokenizer.json").path))
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == Data("weights".utf8))
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.readiness(for: repoID)?.reasonCode == "download_only_model")
    #expect(scanner.resolveModelPath(for: repoID) == nil)
    #expect(scanner.dflash2Candidates(for: repoID).isEmpty)
    #expect(scanner.downloadedSnapshotDirectory(for: repoID) == snapshot)
}

private struct AcceptingDFlash2DraftPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        ModelMetadataPreflightResult(modelType: "qwen3", artifactRole: "dflash2_drafter", quantization: nil)
    }
}

@Test func downloadOnlyDFlash2DraftBecomesRunnableAfterBackendPreflightAccepts() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "incoai/Qwen3.6-35B-A3B-DFlash2"
    let message = "Error: unsupported DFlash2 configuration: target_layer_ids count 8 differs from draft layer count 6"
    let client = FakeModelDownloadHTTPClient()
    let config = Data(#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":6,"num_target_layers":40,"dflash_config":{"block_size":8,"target_layer_ids":[1,6,11,16,22,27,32,37]}}"#.utf8)
    configureDownloadOnlyFixture(client, repoID: repoID, tokenizer: false, config: config)
    let older = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: message),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await older.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await older.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await older.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    #expect(try ModelSnapshotVerifier().verify(snapshot: snapshot).compatibility.downloadOnly == true)
    let streamedBefore = client.streamRequests.count

    // A newer backend accepts the metadata: the ordinary download action on
    // the already verified snapshot re-runs the preflight and rewrites the
    // manifest from its result, without fetching the weights again.
    let newer = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: AcceptingDFlash2DraftPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    let result = await newer.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(result.success)
    #expect(result.downloadOnly != true)
    #expect(client.streamRequests.count == streamedBefore)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.artifactRole == "dflash2_drafter")
    #expect(manifest.compatibility.downloadOnly == nil)
    #expect(manifest.compatibility.runtimeSupportError == nil)
    #expect(LocalModelScanner(rootURL: root).readiness(for: repoID)?.reasonCode != "download_only_model")
}

@Test func downloadOnlyDFlash2DraftStaysDownloadOnlyWhileBackendStillRejects() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "incoai/Qwen3.6-35B-A3B-DFlash2"
    let message = "Error: unsupported DFlash2 configuration: target_layer_ids count 8 differs from draft layer count 6"
    let client = FakeModelDownloadHTTPClient()
    let config = Data(#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":6,"num_target_layers":40,"dflash_config":{"block_size":8,"target_layer_ids":[1,6,11,16,22,27,32,37]}}"#.utf8)
    configureDownloadOnlyFixture(client, repoID: repoID, tokenizer: false, config: config)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: message),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let again = await service.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(again.downloadOnly == true)
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    #expect(try ModelSnapshotVerifier().verify(snapshot: snapshot).compatibility.downloadOnly == true)
}

private struct AcceptingFutureModelPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        ModelMetadataPreflightResult(modelType: "future_model", artifactRole: "base", quantization: nil)
    }
}

private struct FailingPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        throw ModelMetadataPreflightError.invalidResponse("not JSON")
    }
}

@Test func missingRuntimeFileIsReportedAndStillDownloadableOnRequest() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/other-tokenizer-format"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID, tokenizer: false, config: Data(#"{"model_type":"future_model"}"#.utf8))
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: AcceptingFutureModelPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    let rejected = try #require(await service.downloadStatuses().first)
    #expect(rejected.errorCode == "repo_missing_metadata")
    #expect(rejected.error == "Repository \(repoID) is missing tokenizer.json.")
    #expect(rejected.canContinueDownload == true)
    #expect(client.streamRequests.isEmpty)

    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.downloadOnly == true)
    #expect(manifest.compatibility.runtimeSupportError == rejected.error)
    let scanner = LocalModelScanner(rootURL: root)
    #expect(scanner.readiness(for: repoID)?.reasonCode == "download_only_model")
    #expect(scanner.resolveModelPath(for: repoID) == nil)
    // The backend accepts the type, but the file it needs is still absent.
    #expect(await service.downloadHuggingFace(repoID: repoID, token: nil).downloadOnly == true)
    #expect(try ModelSnapshotVerifier().verify(snapshot: snapshot).compatibility.downloadOnly == true)
}

// Continuing a rejected task starts from the files its rejection already
// fetched, so the wait before the first weight byte stays short.
@Test func continuingARejectedTaskDoesNotFetchItsMetadataAgain() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/continued"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    let fetches = { (name: String) in client.dataRequests.filter { $0.hasSuffix("/resolve/\(testCommit)/\(name)") }.count }
    #expect(fetches("config.json") == 1)
    #expect(fetches("tokenizer.json") == 1)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    #expect(fetches("config.json") == 1)
    #expect(fetches("tokenizer.json") == 1)
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.files.contains { $0.path == "tokenizer.json" })
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("config.json")) == Data(#"{"model_type":"embedding_gemma2"}"#.utf8))
}

@Test func fileOnlySnapshotOfAnyModelTypeBecomesRunnableOnceTheBackendAcceptsIt() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/future-model"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID, config: Data(#"{"model_type":"future_model"}"#.utf8))
    let older = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: "Error: unsupported model_type: future_model"),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await older.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await older.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await older.downloadStatuses().first?.status == "completed" }
    let streamedBefore = client.streamRequests.count

    let newer = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: AcceptingFutureModelPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    let result = await newer.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(result.success)
    #expect(result.downloadOnly != true)
    #expect(client.streamRequests.count == streamedBefore)
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.artifactRole == "base")
    #expect(manifest.compatibility.downloadOnly == nil)
    #expect(manifest.compatibility.runtimeSupportError == nil)
}

@Test func repositoryWithoutConfigIsStillDownloadableOnRequest() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/bare-weights"
    let client = FakeModelDownloadHTTPClient()
    let weights = Data("weights".utf8)
    configureHuggingFace(client, repoID: repoID, files: [("model.safetensors", weights, sha256(weights))])
    client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"] =
        client.dataResponses["https://huggingface.co/api/models/\(repoID)?blobs=true"]
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: "Error: reading config.json"),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await service.downloadStatuses().first?.canContinueDownload == true)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition {
        let queue = await service.downloadQueueSnapshot()
        return queue.activeCount == 0 && queue.queuedCount == 0
    }
    #expect(await service.downloadStatuses().first?.status == "completed")
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.modelType == "unknown")
    #expect(manifest.compatibility.downloadOnly == true)
    #expect(LocalModelScanner(rootURL: root).resolveModelPath(for: repoID) == nil)
}

// A check that could not run says nothing about the model, so it does not
// turn into an offer to download a model "IronMLX cannot run".
@Test func failedCompatibilityCheckIsNotAnUnsupportedModel() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: "org/unchecked")
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: FailingPreflight(), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: "org/unchecked", token: nil)).success)
    let status = try #require(await service.downloadStatuses().first)
    #expect(status.errorCode == "model_preflight_failed")
    #expect(status.canContinueDownload != true)
    let result = await service.resumeDownload(provider: .huggingFace, repoID: "org/unchecked", downloadOnly: true)
    #expect(result.code == "download_only_not_allowed")
    #expect(client.streamRequests.isEmpty)
}

private final class DownloadOnlyCapacity: @unchecked Sendable {
    private let lock = NSLock()
    private var bytes: Int64 = .max
    func value() -> Int64 { lock.withLock { bytes } }
    func exhaust() { lock.withLock { bytes = 0 } }
}

@Test(arguments: ["checksum", "disk"])
func downloadOnlyKeepsDiskAndChecksumGates(gate: String) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/protected-download"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID)
    let capacity = DownloadOnlyCapacity()
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        availableCapacityProvider: { _ in capacity.value() }, telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    if gate == "checksum" {
        client.streamResponses["https://huggingface.co/\(repoID)/resolve/\(testCommit)/model.safetensors"] =
            StreamFixture(data: Data("damaged".utf8))
    }
    if gate == "disk" { capacity.exhaust() }
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition {
        let queue = await service.downloadQueueSnapshot()
        return queue.activeCount == 0 && queue.queuedCount == 0
    }
    let status = try #require(await service.downloadStatuses().first)
    #expect(status.status != "completed")
    #expect(status.errorCode == (gate == "disk" ? "insufficient_disk" : "download_interrupted"))
    if gate == "checksum" { #expect(status.status == "corrupt") }
    if gate != "checksum" { #expect(client.streamRequests.isEmpty) }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    #expect(!FileManager.default.fileExists(atPath: snapshot.path))
}

@Test func downloadOnlyPausedTaskRestoresChoiceAndResumesPartialBytesAfterRestart() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/paused-download-only"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID)
    let staging = try ModelDownloadStore(rootURL: root).stagingSnapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
    let partial = staging.appendingPathComponent("model.safetensors.partial")
    try Data("wei".utf8).write(to: partial)
    try ModelDownloadStore.atomicWrite(ModelPartialIdentity(provider: .huggingFace, repoID: repoID,
        commitSHA: testCommit, path: "model.safetensors", expectedSize: 7,
        expectedSHA256: sha256(Data("weights".utf8)), etag: nil), to: partial.appendingPathExtension("meta.json"))
    var reminder = ModelDownloadRecoveryReminder(provider: .huggingFace, repoID: repoID,
        queueOrder: 0, previousStatus: "paused", usedCredential: false)
    reminder.pausedStatus = ModelDownloadStatus(repoID: repoID, provider: "huggingface", status: "paused",
        progressPct: 40, commitSHA: testCommit, downloadOnly: true)
    try ModelDownloadQueueReminderStore(rootURL: root).save([reminder])
    client.streamResponses["https://huggingface.co/\(repoID)/resolve/\(testCommit)/model.safetensors"] =
        StreamFixture(data: Data("ghts".utf8), statusCode: 206, headers: ["Content-Range": "bytes 3-6/7"])
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    #expect(client.streamRequests.last?.range == "bytes=3-")
    #expect(await service.downloadStatuses().first?.downloadOnly == true)
}

@Test func modelDownloadQueueRunsThreeTasksAndKeepsTheFourthInFIFOOrder() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let preflight = BlockingMetadataPreflight()
    let repoIDs = (1 ... 4).map { "org/queue-model-\($0)" }
    for repoID in repoIDs {
        configureTinyHuggingFace(client, repoID: repoID)
    }
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: preflight,
        fileDownloader: ResumableFileDownloader(httpClient: client),
        maxConcurrentDownloads: 3,
        telemetryLogger: { _ in }
    )

    for repoID in repoIDs {
        let response = await service.startHuggingFaceDownload(repoID: repoID, token: nil)
        #expect(response.success)
    }
    try await waitForDownloadCondition {
        let snapshot = await service.downloadQueueSnapshot()
        let preflightCalls = await preflight.totalCalls()
        return snapshot.activeCount == 3
            && snapshot.queuedCount == 1
            && preflightCalls == 3
    }
    let queued = await service.downloadQueueSnapshot().tasks.first { $0.repoID == repoIDs[3] }
    #expect(queued?.status == ModelDownloadPhase.queued.rawValue)
    #expect(queued?.queuePosition == 1)
    #expect(await preflight.maximumConcurrentCalls() == 3)

    #expect(await service.clearFinishedDownloads().clearedCount == 0)
    #expect(await service.downloadQueueSnapshot().tasks.count == 4)

    await preflight.releaseOne()
    try await waitForDownloadCondition {
        await preflight.totalCalls() == 4
    }
    #expect(await preflight.maximumConcurrentCalls() == 3)

    await preflight.releaseAll()
    try await waitForDownloadCondition {
        let snapshot = await service.downloadQueueSnapshot()
        return snapshot.activeCount == 0
            && snapshot.queuedCount == 0
            && snapshot.tasks.filter { $0.status == ModelDownloadPhase.completed.rawValue }.count == 4
    }
    #expect(await service.clearFinishedDownloads().clearedCount == 4)
    #expect(await service.downloadQueueSnapshot().tasks.isEmpty)
    for repoID in repoIDs {
        let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(
            provider: .huggingFace, repoID: repoID, commitSHA: testCommit
        )
        #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == Data("weights".utf8))
        _ = try ModelSnapshotVerifier().verifyStructure(snapshot: snapshot)
    }
}

@Test(arguments: [false, true])
func modelDownloadCleanupRemovesPartialDataAndRestartsWithoutRange(cancelled: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "org/cleanup-partial"
    configureTinyHuggingFace(client, repoID: repoID)
    let weightURL = "https://huggingface.co/\(repoID)/resolve/\(testCommit)/model.safetensors"
    client.streamResponses[weightURL] = StreamFixture(
        data: Data("wei".utf8),
        error: cancelled ? CancellationError() : URLError(.networkConnectionLost)
    )
    let service = ModelDownloadService(
        rootURL: root, httpClient: client,
        metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    let store = ModelDownloadStore(rootURL: root)
    let staging = try store.stagingSnapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    #expect(try Data(contentsOf: staging.appendingPathComponent("model.safetensors.partial")) == Data("wei".utf8))
    let transferCache = staging.appendingPathComponent("model.safetensors.hf-transfer")
    try FileManager.default.createDirectory(at: transferCache, withIntermediateDirectories: true)
    try Data("cache".utf8).write(to: transferCache.appendingPathComponent("chunk"))

    let result = await service.clearFinishedDownloads()
    #expect(result.success && result.clearedCount == 1 && result.failures.isEmpty)
    #expect(await service.downloadQueueSnapshot().tasks.isEmpty)
    #expect(!FileManager.default.fileExists(atPath: staging.deletingLastPathComponent().path))

    client.streamResponses[weightURL] = StreamFixture(data: Data("weights".utf8))
    #expect(await service.downloadHuggingFace(repoID: repoID, token: nil).success)
    #expect(client.streamRequests.filter { $0.url == weightURL }.count == 2)
    #expect(client.streamRequests.last { $0.url == weightURL }?.range == nil)
}

@Test(arguments: [false, true])
func modelDownloadCleanupKeepsFailedRecordsUntilDataCanBeDeleted(readOnly: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let blockedRepo = "org/cleanup-busy"
    let otherRepo = "org/cleanup-free"
    configureTinyHuggingFace(client, repoID: blockedRepo)
    configureTinyHuggingFace(client, repoID: otherRepo)
    let service = ModelDownloadService(
        rootURL: root, httpClient: client,
        metadataPreflight: RejectingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )
    #expect(!(await service.downloadHuggingFace(repoID: blockedRepo, token: nil)).success)
    #expect(!(await service.downloadHuggingFace(repoID: otherRepo, token: nil)).success)
    let store = ModelDownloadStore(rootURL: root)
    let staging = try store.stagingSnapshotURL(provider: .huggingFace, repoID: blockedRepo, commitSHA: testCommit)
    let downloads = staging.deletingLastPathComponent().deletingLastPathComponent()
    var lock: ModelRepositoryLock?
    if readOnly {
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: downloads.path)
    } else {
        lock = try store.acquireRepositoryLock(provider: .huggingFace, repoID: blockedRepo)
    }
    defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: downloads.path) }
    let result = await service.clearFinishedDownloads()
    withExtendedLifetime(lock) {}
    #expect(!result.success && result.clearedCount == 1 && result.failures.count == 1)
    #expect(result.failures.first?.repoID == blockedRepo)
    #expect(await service.downloadQueueSnapshot().tasks.map(\.repoID) == [blockedRepo])
    #expect(FileManager.default.fileExists(atPath: staging.deletingLastPathComponent().path))
    if !readOnly {
        #expect(FileManager.default.fileExists(atPath: staging.path))
    }
    let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(result)) as? [String: Any]
    #expect(encoded?["cleared_count"] as? Int == 1)

    lock = nil
    try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: downloads.path)
    let retry = await service.clearFinishedDownloads()
    #expect(retry.success && retry.clearedCount == 1)
    #expect(!FileManager.default.fileExists(atPath: staging.deletingLastPathComponent().path))
}

@Test func modelDownloadCleanupProtectsFilesReusedByANewTask() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let preflight = BlockingMetadataPreflight()
    let repoID = "org/cleanup-requeued"
    configureTinyHuggingFace(client, repoID: repoID)
    let service = ModelDownloadService(
        rootURL: root, httpClient: client, metadataPreflight: preflight,
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in }
    )
    #expect(await service.startHuggingFaceDownload(repoID: repoID, token: nil).success)
    try await waitForDownloadCondition { await preflight.totalCalls() == 1 }
    #expect(await service.cancelDownload(provider: .huggingFace, repoID: repoID))
    await preflight.releaseOne()
    try await waitForDownloadCondition { await service.downloadQueueSnapshot().activeCount == 0 }
    #expect(await service.downloadQueueSnapshot().tasks.first?.status != "completed")
    let staging = try ModelDownloadStore(rootURL: root).stagingSnapshotURL(
        provider: .huggingFace, repoID: repoID, commitSHA: testCommit
    )
    let config = staging.appendingPathComponent("config.json")
    let original = try Data(contentsOf: config)

    #expect(await service.startHuggingFaceDownload(repoID: repoID, token: nil).success)
    try await waitForDownloadCondition { await preflight.totalCalls() == 2 }
    #expect(await service.clearFinishedDownloads().clearedCount == 0)
    #expect(try Data(contentsOf: config) == original)
    #expect(await service.downloadQueueSnapshot().tasks.count == 1)
    #expect(await service.cancelDownload(provider: .huggingFace, repoID: repoID))
    await preflight.releaseAll()
    try await waitForDownloadCondition { await service.downloadQueueSnapshot().activeCount == 0 }
    #expect(await service.clearFinishedDownloads().clearedCount == 1)
    #expect(!FileManager.default.fileExists(atPath: staging.path))
}

@Test func modelDownloadQueueAggregatesDiskReservationsAcrossTasks() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let preflight = BlockingMetadataPreflight()
    let first = "org/disk-first"
    let second = "org/disk-second"
    let repositoryBytes = configureTinyHuggingFace(client, repoID: first)
    _ = configureTinyHuggingFace(client, repoID: second)
    let capacity = ModelResourcePreflight.diskSafetyBytes + repositoryBytes + 1
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: preflight,
        fileDownloader: ResumableFileDownloader(httpClient: client),
        maxConcurrentDownloads: 3,
        availableCapacityProvider: { _ in capacity },
        telemetryLogger: { _ in }
    )

    #expect(await service.startHuggingFaceDownload(repoID: first, token: nil).success)
    #expect(await service.startHuggingFaceDownload(repoID: second, token: nil).success)
    try await waitForDownloadCondition {
        let task = await service.downloadQueueSnapshot().tasks.first { $0.repoID == second }
        return task?.status == ModelDownloadPhase.rejected.rawValue
    }
    let rejected = await service.downloadQueueSnapshot().tasks.first { $0.repoID == second }
    #expect(rejected?.errorCode == "insufficient_disk")
    #expect(await service.clearFinishedDownloads().clearedCount == 1)
    let afterClear = await service.downloadQueueSnapshot()
    #expect(afterClear.tasks.contains { $0.repoID == first && ModelDownloadPhase(rawValue: $0.status)?.isActive == true })
    #expect(!afterClear.tasks.contains { $0.repoID == second })

    await service.cancelAllDownloads()
    await preflight.releaseAll()
    try await waitForDownloadCondition {
        await service.downloadQueueSnapshot().activeCount == 0
    }
}

@Test func modelDownloadRestartReminderPersistsIdentityWithoutToken() async throws {
    let root = try temporaryDirectory()
    let client = FakeModelDownloadHTTPClient()
    let preflight = BlockingMetadataPreflight()
    let repoID = "org/private-model"
    configureTinyHuggingFace(client, repoID: repoID)
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: preflight,
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )

    #expect(await service.startHuggingFaceDownload(repoID: repoID, token: "hf_secret_value").success)
    try await waitForDownloadCondition {
        let snapshot = await service.downloadQueueSnapshot()
        let preflightCalls = await preflight.totalCalls()
        return snapshot.activeCount == 1 && preflightCalls == 1
    }
    await service.cancelAllDownloads()
    await preflight.releaseAll()
    try await waitForDownloadCondition {
        await service.downloadQueueSnapshot().activeCount == 0
    }

    let reminderURL = root.appendingPathComponent("state/model-download-reminders.json")
    let persisted = try String(contentsOf: reminderURL, encoding: .utf8)
    #expect(!persisted.contains("hf_secret_value"))
    #expect(persisted.contains(#""used_credential" : true"#))

    let relaunched = ModelDownloadService(rootURL: root, httpClient: client)
    let relaunchedSnapshot = await relaunched.downloadQueueSnapshot()
    let reminders = relaunchedSnapshot.recoveryReminders
    #expect(reminders.count == 1)
    #expect(reminders.first?.repoID == repoID)
    #expect(reminders.first?.usedCredential == true)
    #expect(relaunchedSnapshot.tasks.isEmpty)
}

@Test func resumableDownloaderUsesRangeAndKeepsValidPartialAcrossRestart() async throws {
    let root = try temporaryDirectory()
    let destination = root.appendingPathComponent("model.safetensors")
    let full = Data("0123456789".utf8)
    let identity = ModelPartialIdentity(
        provider: .huggingFace,
        repoID: "org/model",
        commitSHA: testCommit,
        path: "model.safetensors",
        expectedSize: Int64(full.count),
        expectedSHA256: sha256(full),
        etag: "\"stable\""
    )
    let partial = destination.appendingPathExtension("partial")
    try full.prefix(4).write(to: partial)
    try ModelDownloadStore.atomicWrite(identity, to: partial.appendingPathExtension("meta.json"))
    let client = FakeModelDownloadHTTPClient()
    client.streamResponses["https://example.test/model"] = StreamFixture(
        data: Data(full.dropFirst(4)),
        statusCode: 206,
        headers: [
            "Content-Range": "bytes 4-9/10",
            "ETag": "\"stable\"",
        ]
    )
    let downloader = ResumableFileDownloader(httpClient: client)

    _ = try await downloader.download(
        ResumableDownloadRequest(
            urlRequest: URLRequest(url: URL(string: "https://example.test/model")!),
            identity: identity,
            destination: destination
        )
    )

    #expect(try Data(contentsOf: destination) == full)
    #expect(client.streamRequests.single?.range == "bytes=4-")
    #expect(client.streamRequests.single?.ifRange == "\"stable\"")
}

@Test func changedETagCannotAppendToOldPartial() async throws {
    let root = try temporaryDirectory()
    let destination = root.appendingPathComponent("model.safetensors")
    let full = Data("0123456789".utf8)
    let identity = ModelPartialIdentity(
        provider: .huggingFace,
        repoID: "org/model",
        commitSHA: testCommit,
        path: "model.safetensors",
        expectedSize: Int64(full.count),
        expectedSHA256: sha256(full),
        etag: "\"old\""
    )
    let partial = destination.appendingPathExtension("partial")
    try full.prefix(4).write(to: partial)
    try ModelDownloadStore.atomicWrite(identity, to: partial.appendingPathExtension("meta.json"))
    let client = FakeModelDownloadHTTPClient()
    client.streamResponses["https://example.test/model"] = StreamFixture(
        data: Data(full.dropFirst(4)),
        statusCode: 206,
        headers: [
            "Content-Range": "bytes 4-9/10",
            "ETag": "\"new\"",
        ]
    )

    await #expect(throws: ResumableDownloadError.self) {
        try await ResumableFileDownloader(httpClient: client).download(
            ResumableDownloadRequest(
                urlRequest: URLRequest(url: URL(string: "https://example.test/model")!),
                identity: identity,
                destination: destination
            )
        )
    }
    #expect(try Data(contentsOf: partial) == full.prefix(4))
}

@Test func responseETagPersistedFromEarlierAttemptProtectsResume() async throws {
    let root = try temporaryDirectory()
    let destination = root.appendingPathComponent("model.safetensors")
    let full = Data("0123456789".utf8)
    let requestIdentity = ModelPartialIdentity(
        provider: .huggingFace,
        repoID: "org/model",
        commitSHA: testCommit,
        path: "model.safetensors",
        expectedSize: Int64(full.count),
        expectedSHA256: sha256(full),
        etag: nil
    )
    var storedIdentity = requestIdentity
    storedIdentity.etag = "\"observed-old\""
    let partial = destination.appendingPathExtension("partial")
    try full.prefix(4).write(to: partial)
    try ModelDownloadStore.atomicWrite(
        storedIdentity,
        to: partial.appendingPathExtension("meta.json")
    )
    let client = FakeModelDownloadHTTPClient()
    client.streamResponses["https://example.test/model"] = StreamFixture(
        data: Data(full.dropFirst(4)),
        statusCode: 206,
        headers: [
            "Content-Range": "bytes 4-9/10",
            "ETag": "\"observed-new\"",
        ]
    )

    await #expect(throws: ResumableDownloadError.self) {
        try await ResumableFileDownloader(httpClient: client).download(
            ResumableDownloadRequest(
                urlRequest: URLRequest(url: URL(string: "https://example.test/model")!),
                identity: requestIdentity,
                destination: destination
            )
        )
    }

    #expect(client.streamRequests.single?.range == "bytes=4-")
    #expect(client.streamRequests.single?.ifRange == "\"observed-old\"")
    #expect(try Data(contentsOf: partial) == full.prefix(4))
}

@Test func changedCommitIdentityDiscardsOldPartialBeforeRequest() async throws {
    let root = try temporaryDirectory()
    let destination = root.appendingPathComponent("model.safetensors")
    let full = Data("new-content".utf8)
    let old = ModelPartialIdentity(
        provider: .huggingFace,
        repoID: "org/model",
        commitSHA: String(repeating: "b", count: 40),
        path: "model.safetensors",
        expectedSize: 10,
        expectedSHA256: String(repeating: "0", count: 64),
        etag: nil
    )
    let partial = destination.appendingPathExtension("partial")
    try Data("old".utf8).write(to: partial)
    try ModelDownloadStore.atomicWrite(old, to: partial.appendingPathExtension("meta.json"))
    let client = FakeModelDownloadHTTPClient()
    client.streamResponses["https://example.test/model"] = StreamFixture(data: full)
    let current = ModelPartialIdentity(
        provider: .huggingFace,
        repoID: "org/model",
        commitSHA: testCommit,
        path: "model.safetensors",
        expectedSize: Int64(full.count),
        expectedSHA256: sha256(full),
        etag: nil
    )

    _ = try await ResumableFileDownloader(httpClient: client).download(
        ResumableDownloadRequest(
            urlRequest: URLRequest(url: URL(string: "https://example.test/model")!),
            identity: current,
            destination: destination
        )
    )

    #expect(client.streamRequests.single?.range == nil)
    #expect(try Data(contentsOf: destination) == full)
}

@Test func modelScopeResolverPinsMasterToAdvertisedCommitBeforeListingFiles() async throws {
    let client = FakeModelDownloadHTTPClient()
    let commit = String(repeating: "b", count: 40)
    client.dataResponses[
        "https://www.modelscope.test/org/model.git/info/refs?service=git-upload-pack"
    ] = .success(Data("003f\(commit) refs/heads/master\u{0}report-status\n".utf8))
    client.dataResponses[
        "https://api.modelscope.test/org/model/repo/files?Revision=\(commit)&Recursive=true"
    ] = .success(Data("""
    {
      "Success": true,
      "Data": {
        "Files": [
          {"Path":"config.json","Type":"blob","Size":2,"Sha256":"\(sha256(Data("{}".utf8)))"},
          {"Path":"model.safetensors","Type":"blob","Size":7,"Sha256":"\(sha256(Data("weights".utf8)))"}
        ]
      }
    }
    """.utf8))
    let resolver = ModelRepositoryResolver(
        httpClient: client,
        huggingFaceEndpoint: URL(string: "https://huggingface.test")!,
        modelScopeAPIEndpoint: URL(string: "https://api.modelscope.test")!,
        modelScopeGitEndpoint: URL(string: "https://www.modelscope.test")!
    )

    let repository = try await resolver.resolve(provider: .modelScope, repoID: "org/model", token: nil)

    #expect(repository.commitSHA == commit)
    #expect(repository.requestedRevision == "master")
    #expect(repository.files.map(\.path) == ["config.json", "model.safetensors"])
    let request = try resolver.request(for: repository.files[0], repository: repository, token: nil)
    #expect(request.url?.absoluteString.contains("Revision=\(commit)") == true)
}

@Test func fullLoadVerificationRejectsCorruptedPublishedShardAndMarksItCorrupt() throws {
    let root = try temporaryDirectory()
    let snapshot = try writeVerifiedTestSnapshot(
        root: root,
        provider: .huggingFace,
        repoID: "org/model",
        files: [
            "config.json": Data(#"{"model_type":"llama"}"#.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    try Data("damaged".utf8).write(to: snapshot.appendingPathComponent("model.safetensors"))

    #expect(throws: ModelSnapshotVerificationError.self) {
        try LocalModelScanner(rootURL: root).verifiedModelPath(
            for: "org/model",
            fullChecksum: true
        )
    }
    let record = try ModelSnapshotVerifier().loadIntegrityRecord(at: snapshot)
    #expect(record.state == .corrupt)
    #expect(LocalModelScanner(rootURL: root).resolveModelPath(for: "org/model") == nil)
}

@Test func defaultLoadVerificationUsesFastStructuralChecksOnly() throws {
    let root = try temporaryDirectory()
    let snapshot = try writeVerifiedTestSnapshot(
        root: root,
        provider: .huggingFace,
        repoID: "org/model",
        files: [
            "config.json": Data(#"{"model_type":"llama"}"#.utf8),
            "model.safetensors": Data("weights".utf8),
        ]
    )
    try Data("damaged".utf8).write(to: snapshot.appendingPathComponent("model.safetensors"))

    let path = try LocalModelScanner(rootURL: root).verifiedModelPath(for: "org/model")

    #expect(path == snapshot.path)
}

private struct AcceptingMetadataPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        ModelMetadataPreflightResult(
            modelType: "llama",
            artifactRole: "base",
            quantization: nil
        )
    }
}

private struct AcceptingLayaMetadataPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory: URL) async throws -> ModelMetadataPreflightResult {
        #expect(FileManager.default.fileExists(atPath: metadataDirectory.appendingPathComponent("mlx_config.json").path))
        #expect(FileManager.default.fileExists(atPath: metadataDirectory.appendingPathComponent("tokenizer/tokenizer.json").path))
        return ModelMetadataPreflightResult(modelType: "laya_multilingual_mlx", artifactRole: "decision", quantization: nil)
    }
}

private struct AcceptingQwenImageMetadataPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory: URL) async throws -> ModelMetadataPreflightResult {
        for path in [
            "model_index.json",
            "processor/tokenizer.json",
            "scheduler/scheduler_config.json",
            "text_encoder/config.json",
            "transformer/config.json",
            "vae/config.json",
        ] {
            #expect(FileManager.default.fileExists(atPath: metadataDirectory.appendingPathComponent(path).path))
        }
        return ModelMetadataPreflightResult(
            modelType: "qwen_image_2_1",
            artifactRole: ModelArtifactRole.imageGeneration,
            quantization: nil
        )
    }
}

@Test func qwenImageDownloadPreservesNestedComponentsAndAllWeights() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "mlx-community/Qwen-Image-2.1-MLX-4bit"
    let client = FakeModelDownloadHTTPClient()
    let textWeights = Data("text weights".utf8)
    let transformerWeights = Data("transformer weights".utf8)
    let vaeWeights = Data("vae weights".utf8)
    let files: [(path: String, data: Data, sha256: String?)] = [
        ("model_index.json", Data(#"{"_class_name":"QwenImage21Pipeline"}"#.utf8), nil),
        ("processor/tokenizer.json", Data("{}".utf8), nil),
        ("processor/tokenizer_config.json", Data("{}".utf8), nil),
        ("scheduler/scheduler_config.json", Data("{}".utf8), nil),
        ("text_encoder/config.json", Data(#"{"architectures":["Qwen3VLForConditionalGeneration"]}"#.utf8), nil),
        ("transformer/config.json", Data(#"{"_class_name":"QwenImage21Transformer2DModel"}"#.utf8), nil),
        ("vae/config.json", Data(#"{"_class_name":"AutoencoderKLQwenImage21"}"#.utf8), nil),
        ("text_encoder/model.safetensors", textWeights, sha256(textWeights)),
        ("transformer/model.safetensors", transformerWeights, sha256(transformerWeights)),
        ("vae/model.safetensors", vaeWeights, sha256(vaeWeights)),
    ]
    configureHuggingFace(client, repoID: repoID, files: files)
    let service = ModelDownloadService(
        rootURL: root,
        httpClient: client,
        metadataPreflight: AcceptingQwenImageMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        telemetryLogger: { _ in }
    )

    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)

    #expect(result.success, "\(result)")
    let repository = try ModelRepositoryLayout.repositoryRoot(
        rootURL: root, provider: .huggingFace, repoID: repoID
    )
    let snapshot = repository.appendingPathComponent("snapshots/\(testCommit)")
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(Set(manifest.files.map(\.path)) == Set(files.map(\.path)))
    #expect(manifest.compatibility.artifactRole == ModelArtifactRole.imageGeneration)
    #expect(manifest.resources.weightBytes == Int64(textWeights.count + transformerWeights.count + vaeWeights.count))
    let model = try #require(LocalModelScanner(rootURL: root).scan().first { $0.id == repoID })
    #expect(model.type == "image_generation")
    #expect(model.capabilities?.runtimeKind == "image_generation")
    #expect(model.readiness?.isLoadable == true)
}

@Test func layaDownloadPreservesNestedMetadataAndIdentifiesDecisionModel() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "aac6fef/laya-multilingual-mlx"
    let client = FakeModelDownloadHTTPClient()
    let weights = Data("laya weights".utf8)
    let files: [(path: String, data: Data, sha256: String?)] = [
        ("mlx_config.json", Data(#"{"format":"laya-mlx","format_version":1,"repository":"aac6fef/laya-multilingual-mlx","dtype":"float16"}"#.utf8), nil),
        ("encoder/config.json", Data(#"{"model_type":"modernbert"}"#.utf8), nil),
        ("rl_agent_config.json", Data(#"{"max_len":1024,"head_max_len":256}"#.utf8), nil),
        ("tokenizer/tokenizer.json", Data("{}".utf8), nil),
        ("tokenizer/tokenizer_config.json", Data("{}".utf8), nil),
        ("LICENSE", Data("license".utf8), nil),
        ("NOTICE", Data("notice".utf8), nil),
        ("README.md", Data("readme".utf8), nil),
        ("model.safetensors", weights, sha256(weights)),
    ]
    configureHuggingFace(client, repoID: repoID, files: files)
    let service = ModelDownloadService(
        rootURL: root, httpClient: client, metadataPreflight: AcceptingLayaMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in }
    )
    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(result.success, "\(result)")
    let repository = try ModelRepositoryLayout.repositoryRoot(rootURL: root, provider: .huggingFace, repoID: repoID)
    let snapshot = repository.appendingPathComponent("snapshots/\(testCommit)")
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(Set(manifest.files.map(\.path)) == Set(files.map(\.path)))
    #expect(manifest.compatibility.artifactRole == "decision")
    let scanner = LocalModelScanner(rootURL: root)
    let model = try #require(scanner.scan().first { $0.id == repoID })
    #expect(model.type == "decision")
    #expect(model.capabilities?.runtimeKind == "decision")
    let staleGenerationSettings = BackendSamplingDefaults(
        defaultMaxOutputTokens: 512, temperature: 0.7, topP: 0.9, topK: 40, repetitionPenalty: 1.1
    )
    #expect(staleGenerationSettings.filtered(for: model.capabilities) == .empty)
    #expect(model.readiness?.isLoadable == true)
    #expect(scanner.resolveModelPath(for: repoID) != nil)
}

private struct AcceptingDFlash2MetadataPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        ModelMetadataPreflightResult(
            modelType: "qwen3",
            artifactRole: ModelArtifactRole.dflash2Drafter,
            quantization: nil
        )
    }
}

private struct RejectingMetadataPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        throw ModelMetadataPreflightError.rejected("unsupported architecture")
    }
}

private struct StreamFixture {
    var data: Data
    var statusCode = 200
    var headers: [String: String] = [:]
    var error: (any Error)? = nil
}

private struct RecordedStreamRequest {
    var url: String
    var range: String?
    var ifRange: String?
}

private final class FakeModelDownloadHTTPClient: ModelDownloadHTTPClient, @unchecked Sendable {
    var dataResponses: [String: Result<Data, Error>] = [:]
    var streamResponses: [String: StreamFixture] = [:]
    private(set) var dataRequests: [String] = []
    private(set) var dataAuthorizationHeaders: [String?] = []
    private(set) var streamRequests: [RecordedStreamRequest] = []
    private let lock = NSLock()

    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let key = try requestKey(request)
        lock.withLock {
            dataRequests.append(key)
            dataAuthorizationHeaders.append(request.value(forHTTPHeaderField: "Authorization"))
        }
        guard let result = lock.withLock({ dataResponses[key] }) else {
            throw URLError(.fileDoesNotExist)
        }
        return (try result.get(), response(for: request, statusCode: 200))
    }

    func stream(
        for request: URLRequest,
        onResponse: @escaping @Sendable (HTTPURLResponse) async throws -> Void,
        onData: @escaping @Sendable (Data) async throws -> Void
    ) async throws {
        let key = try requestKey(request)
        lock.withLock {
            streamRequests.append(
                RecordedStreamRequest(
                    url: key,
                    range: request.value(forHTTPHeaderField: "Range"),
                    ifRange: request.value(forHTTPHeaderField: "If-Range")
                )
            )
        }
        guard let fixture = lock.withLock({ streamResponses[key] }) else {
            throw URLError(.fileDoesNotExist)
        }
        try await onResponse(
            response(
                for: request,
                statusCode: fixture.statusCode,
                headers: fixture.headers
            )
        )
        try await onData(fixture.data)
        if let error = fixture.error { throw error }
    }

    private func requestKey(_ request: URLRequest) throws -> String {
        try #require(request.url).absoluteString
    }

    private func response(
        for request: URLRequest,
        statusCode: Int,
        headers: [String: String] = [:]
    ) -> HTTPURLResponse {
        HTTPURLResponse(
            url: request.url!,
            statusCode: statusCode,
            httpVersion: nil,
            headerFields: headers
        )!
    }
}

private final class CancellableHuggingFaceSearchHTTPClient:
    ModelDownloadHTTPClient,
    @unchecked Sendable
{
    private let resolutionStarted: StreamingSignal

    init(resolutionStarted: StreamingSignal) {
        self.resolutionStarted = resolutionStarted
    }

    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: 200,
            httpVersion: nil,
            headerFields: nil
        )!
        if request.url?.query?.contains("search=") == true {
            return (
                Data(
                    #"[{"id":"mlx-community/MiniCPM-V-4.6-bf16","downloads":123}]"#
                        .utf8
                ),
                response
            )
        }

        await resolutionStarted.signal()
        try await Task.sleep(nanoseconds: 30_000_000_000)
        throw URLError(.timedOut)
    }

    func stream(
        for _: URLRequest,
        onResponse _: @escaping @Sendable (HTTPURLResponse) async throws -> Void,
        onData _: @escaping @Sendable (Data) async throws -> Void
    ) async throws {
        throw URLError(.unsupportedURL)
    }
}

private actor StreamingResponseCollector {
    private var statusCode: Int?
    private var body = Data()
    private var callbackCount = 0

    func record(statusCode: Int) {
        self.statusCode = statusCode
    }

    func append(_ data: Data) {
        body.append(data)
        callbackCount += 1
    }

    func result() -> (statusCode: Int?, body: Data, callbackCount: Int) {
        (statusCode, body, callbackCount)
    }
}

private enum StreamingResponseTestError: Error {
    case rejectedChunk
}

private actor StreamingSignal {
    private var continuation: CheckedContinuation<Void, Never>?
    private var signalled = false

    func signal() {
        signalled = true
        continuation?.resume()
        continuation = nil
    }

    func wait() async {
        guard !signalled else {
            return
        }
        await withCheckedContinuation { continuation in
            self.continuation = continuation
        }
    }
}

private actor BlockingMetadataPreflight: ModelMetadataPreflighting {
    private var calls = 0
    private var activeCalls = 0
    private var maximumCalls = 0
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var releaseAllRequested = false

    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        calls += 1
        activeCalls += 1
        maximumCalls = max(maximumCalls, activeCalls)
        if !releaseAllRequested {
            await withCheckedContinuation { continuation in
                waiters.append(continuation)
            }
        }
        activeCalls -= 1
        try Task.checkCancellation()
        return ModelMetadataPreflightResult(
            modelType: "llama",
            artifactRole: "base",
            quantization: nil
        )
    }

    func totalCalls() -> Int {
        calls
    }

    func maximumConcurrentCalls() -> Int {
        maximumCalls
    }

    func releaseOne() {
        guard !waiters.isEmpty else {
            return
        }
        waiters.removeFirst().resume()
    }

    func releaseAll() {
        releaseAllRequested = true
        let pending = waiters
        waiters.removeAll()
        for waiter in pending {
            waiter.resume()
        }
    }
}

private enum DownloadQueueTestError: Error {
    case timedOut
}

private func waitForDownloadCondition(
    attempts: Int = 300,
    condition: @escaping @Sendable () async -> Bool
) async throws {
    for _ in 0 ..< attempts {
        if await condition() {
            return
        }
        try await Task.sleep(for: .milliseconds(10))
    }
    throw DownloadQueueTestError.timedOut
}

private extension UInt64 {
    var littleEndianData: Data {
        var value = littleEndian
        return Data(bytes: &value, count: MemoryLayout<UInt64>.size)
    }
}

private final class ChunkedDownloadURLProtocol: URLProtocol, @unchecked Sendable {
    static let chunks = [
        Data(repeating: 0x11, count: 32 * 1_024),
        Data(repeating: 0x22, count: 48 * 1_024),
        Data(repeating: 0x33, count: 64 * 1_024),
    ]
    static let body = chunks.reduce(into: Data()) { $0.append($1) }

    override class func canInit(with _: URLRequest) -> Bool {
        true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: 200,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Length": String(Self.body.count)]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        for chunk in Self.chunks {
            client?.urlProtocol(self, didLoad: chunk)
        }
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

private final class SuspendedDownloadURLProtocol: URLProtocol, @unchecked Sendable {
    private var completionWorkItem: DispatchWorkItem?

    override class func canInit(with _: URLRequest) -> Bool {
        true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: 200,
            httpVersion: "HTTP/1.1",
            headerFields: nil
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(repeating: 0x44, count: 64 * 1_024))
        let workItem = DispatchWorkItem { [weak self] in
            guard let self else {
                return
            }
            client?.urlProtocolDidFinishLoading(self)
        }
        completionWorkItem = workItem
        DispatchQueue.global().asyncAfter(deadline: .now() + 10, execute: workItem)
    }

    override func stopLoading() {
        completionWorkItem?.cancel()
        completionWorkItem = nil
    }
}

private func configureHuggingFace(
    _ client: FakeModelDownloadHTTPClient,
    repoID: String,
    files: [(path: String, data: Data, sha256: String?)]
) {
    let siblings = files.map { file -> [String: Any] in
        var value: [String: Any] = [
            "rfilename": file.path,
            "size": file.data.count,
            "blobId": gitBlobSHA1(file.data),
        ]
        if let sha256 = file.sha256 {
            value["lfs"] = ["sha256": sha256, "size": file.data.count]
        }
        return value
    }
    let info: [String: Any] = ["sha": testCommit, "siblings": siblings]
    let api = "https://huggingface.co/api/models/\(repoID)?blobs=true"
    client.dataResponses[api] = .success(try! JSONSerialization.data(withJSONObject: info))
    if repoID == "mlx-community/IndexTTS-2.5-fp16" {
        let revision = try! AudioResourceProfile().source.revision
        client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(revision)?blobs=true"] =
            .success(try! JSONSerialization.data(withJSONObject: info))
    }
    for file in files {
        let url = "https://huggingface.co/\(repoID)/resolve/\(testCommit)/\(file.path)"
        if file.sha256 == nil {
            client.dataResponses[url] = .success(file.data)
        } else {
            client.streamResponses[url] = StreamFixture(data: file.data)
        }
    }
}

@discardableResult
private func configureTinyHuggingFace(
    _ client: FakeModelDownloadHTTPClient,
    repoID: String
) -> Int64 {
    let files: [(path: String, data: Data, sha256: String?)] = [
        ("config.json", Data(#"{"model_type":"llama"}"#.utf8), nil),
        ("tokenizer.json", Data("{}".utf8), nil),
        ("model.safetensors", Data("weights".utf8), sha256(Data("weights".utf8))),
    ]
    configureHuggingFace(client, repoID: repoID, files: files)
    return files.reduce(Int64(0)) { $0 + Int64($1.data.count) }
}

private func sha256(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func gitBlobSHA1(_ data: Data) -> String {
    var digest = Insecure.SHA1()
    digest.update(data: Data("blob \(data.count)\0".utf8))
    digest.update(data: data)
    return digest.finalize().map { String(format: "%02x", $0) }.joined()
}

private extension Array {
    var single: Element? {
        count == 1 ? self[0] : nil
    }
}

private func indexTTSFiles() throws -> [(path: String, data: Data, sha256: String?)] {
    let weights = ["gpt", "codec", "s2mel", "bigvgan"]
    let manifest: [String: Any] = [
        "format_version": 1, "model_family": "IndexTTS", "model_version": "2.5",
        "components": Dictionary(uniqueKeysWithValues: weights.map {
            ($0, ["file": "\($0).safetensors", "bytes": 7] as [String: Any])
        }),
        "tokenizer": ["type": "tiktoken", "filename": "vocab.tiktoken"],
        "required_auxiliary_resources": ["facebook/w2v-bert-2.0", "funasr/campplus"],
    ]
    var files: [(path: String, data: Data, sha256: String?)] = [
        ("config.json", Data(#"{"version":2.5,"dataset":{"tokenizer_type":"tiktoken","bpe_model":"vocab.tiktoken"},"spk_matrix":"feat1.pt","emo_matrix":"feat2.pt","w2v_stat":"wav2vec2bert_stats.pt"}"#.utf8), nil),
        ("model_manifest.json", try JSONSerialization.data(withJSONObject: manifest), nil),
        ("config.yaml", Data("version: 2.5".utf8), nil),
        ("vocab.tiktoken", Data("YQ== 0".utf8), nil),
        ("README.md", Data("IndexTTS".utf8), nil),
        ("LICENSE", Data("model license".utf8), nil),
    ]
    for path in weights.map({ "\($0).safetensors" }) + ["model.safetensors", "feat1.pt", "feat2.pt", "wav2vec2bert_stats.pt"] {
        let data = Data("weights".utf8)
        files.append((path, data, sha256(data)))
    }
    return files
}

@Test func indexTTSDownloadPublishesAllComponentsAndPreservesTTSReadiness() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "mlx-community/IndexTTS-2.5-fp16"
    let files = try indexTTSFiles()
    configureHuggingFace(client, repoID: repoID, files: files)
    let preparer = RecordingAudioPreparer()
    let service = ModelDownloadService(
        rootURL: root, httpClient: client, metadataPreflight: RejectingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), audioPreparer: preparer, telemetryLogger: { _ in }
    )
    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(result.success, "\(result)")
    #expect(await preparer.calls == 1)
    let repository = try ModelRepositoryLayout.repositoryRoot(rootURL: root, provider: .huggingFace, repoID: repoID)
    let snapshot = repository.appendingPathComponent("snapshots/\(testCommit)")
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(Set(manifest.files.map(\.path)) == Set(files.map(\.path)))
    #expect(manifest.compatibility.artifactRole == "tts")
    #expect(manifest.compatibility.externalResources == ["facebook/w2v-bert-2.0", "funasr/campplus"])
    #expect(manifest.resources.weightBytes == 35)
    let model = try #require(LocalModelScanner(rootURL: root).scan(loadedModels: []).first { $0.id == repoID })
    #expect(model.type == "tts")
    #expect(Set(model.downloadInfo?.files.map(\.path) ?? []) == Set(files.map(\.path)))
    #expect(model.downloadInfo?.externalResources == manifest.compatibility.externalResources)
    let payload = try #require(JSONSerialization.jsonObject(with: JSONEncoder().encode(model)) as? [String: Any])
    let downloadInfo = try #require(payload["download_info"] as? [String: Any])
    #expect(downloadInfo["external_resources"] as? [String] == manifest.compatibility.externalResources)
    #expect(try JSONDecoder().decode(LocalModel.self, from: JSONEncoder().encode(model)) == model)
    #expect(model.readiness?.isLoadable == false)
    #expect(model.readiness?.reasonCode == "unsupported_audio_profile")
}

private actor RecordingAudioPreparer: AudioResourcePreparing {
    var calls = 0
    var failures: Int
    init(failures: Int = 0) { self.failures = failures }
    func prepare(snapshot: URL, token: String?,
                 progress: @escaping @Sendable (String, Int64, Int64) async -> Void) async throws -> BackendAudioResources {
        calls += 1
        #expect(FileManager.default.fileExists(atPath: snapshot.appendingPathComponent("model.safetensors").path))
        await progress("Audio resources", 0, 1)
        if failures > 0 {
            failures -= 1
            throw URLError(.networkConnectionLost)
        }
        return BackendAudioResources(derivedResources: "derived", resourceLock: "lock", wetextFsts: "fst", unidicDir: "dictionary")
    }
}

@Test func indexTTSDownloadRequiresResourcesAndRetriesAfterSnapshotPublication() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "org/tts"
    configureHuggingFace(client, repoID: repoID, files: try indexTTSFiles())
    let preparer = RecordingAudioPreparer(failures: 1)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
                                      metadataPreflight: RejectingMetadataPreflight(),
                                      fileDownloader: ResumableFileDownloader(httpClient: client),
                                      audioPreparer: preparer, telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    let previousRequests = client.streamRequests.count
    #expect((await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await preparer.calls == 2)
    #expect(client.streamRequests.count == previousRequests)
}

@Test(arguments: ["codec.safetensors", "model.safetensors", "vocab.tiktoken", "feat1.pt", "config.yaml"])
func indexTTSDownloadRejectsMissingResourcesBeforeWeights(missing: String) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "org/tts"
    configureHuggingFace(client, repoID: repoID, files: try indexTTSFiles().filter { $0.path != missing })
    let service = ModelDownloadService(
        rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in }
    )
    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(!result.success)
    #expect(result.code == "unsupported_model_metadata")
    #expect(client.streamRequests.isEmpty)
    let repository = try ModelRepositoryLayout.repositoryRoot(rootURL: root, provider: .huggingFace, repoID: repoID)
    #expect(!FileManager.default.fileExists(atPath: repository.appendingPathComponent("refs/main").path))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["IRONMLX_TEST_DOWNLOAD_INDEXTTS"] == "1"))
func indexTTSLiveDownloadUsingAppService() async throws {
    let backend = try #require(ProcessInfo.processInfo.environment["IRONMLX_TEST_DOWNLOAD_BACKEND"])
    let root = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["IRONMLX_TEST_DOWNLOAD_ROOT"]))
    let client = URLSessionModelDownloadHTTPClient()
    let service = ModelDownloadService(
        rootURL: root, httpClient: client,
        fileDownloader: ProviderModelFileDownloader(httpClient: client, executableURL: URL(fileURLWithPath: backend))
    )
    let result = await service.downloadHuggingFace(repoID: "mlx-community/IndexTTS-2.5-fp16", token: nil)
    #expect(result.success, "\(result)")
    let repository = try ModelRepositoryLayout.repositoryRoot(
        rootURL: root, provider: .huggingFace, repoID: "mlx-community/IndexTTS-2.5-fp16"
    )
    let commit = try String(contentsOf: repository.appendingPathComponent("refs/main"), encoding: .utf8)
        .trimmingCharacters(in: .whitespacesAndNewlines)
    let snapshot = repository.appendingPathComponent("snapshots/\(commit)")
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.compatibility.artifactRole == "tts")
    #expect(manifest.files.filter { $0.path.hasSuffix(".safetensors") }.count == 5)
    let scanner = LocalModelScanner(rootURL: root)
    let model = try #require(scanner.model(for: "mlx-community/IndexTTS-2.5-fp16"))
    #expect(model.readiness?.isLoadable == true, "\(String(describing: model.readiness))")
    #expect(model.capabilities?.runtimeKind == "tts")
    #expect(try scanner.audioResources(for: model.id) != nil)
    print("Verified IndexTTS snapshot: \(snapshot.path), files=\(manifest.files.count), bytes=\(manifest.files.reduce(Int64(0)) { $0 + $1.size })")
}

@Test(arguments: ["version", "component_size", "tokenizer_path", "corrupt_auxiliary"])
func indexTTSDownloadRejectsInconsistentMetadataAndCorruptAuxiliary(fault: String) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    var files = try indexTTSFiles()
    if fault == "corrupt_auxiliary" {
        let index = try #require(files.firstIndex { $0.path == "feat1.pt" })
        files[index].sha256 = String(repeating: "0", count: 64)
    } else {
        let index = try #require(files.firstIndex { $0.path == "model_manifest.json" })
        var manifest = try #require(JSONSerialization.jsonObject(with: files[index].data) as? [String: Any])
        switch fault {
        case "version": manifest["model_version"] = "3.0"
        case "tokenizer_path": manifest["tokenizer"] = ["type": "tiktoken", "filename": "../vocab.tiktoken"]
        default:
            var components = try #require(manifest["components"] as? [String: [String: Any]])
            components["gpt"]?["bytes"] = 999
            manifest["components"] = components
        }
        files[index].data = try JSONSerialization.data(withJSONObject: manifest)
    }
    let repoID = "org/tts"
    configureHuggingFace(client, repoID: repoID, files: files)
    let service = ModelDownloadService(
        rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in }
    )
    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(!result.success)
    let repository = try ModelRepositoryLayout.repositoryRoot(rootURL: root, provider: .huggingFace, repoID: repoID)
    #expect(!FileManager.default.fileExists(atPath: repository.appendingPathComponent("refs/main").path))
    #expect(!client.streamRequests.contains { $0.url.hasSuffix(".safetensors") })
}

private struct AcceptingEmbeddingMetadataPreflight: ModelMetadataPreflighting {
    func validate(metadataDirectory _: URL) async throws -> ModelMetadataPreflightResult {
        ModelMetadataPreflightResult(modelType: "embedding_gemma2", artifactRole: "embedding", quantization: nil)
    }
}

@Test func embeddingDownloadRevalidatesOldFileOnlySnapshotWithoutTransferringWeights() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "mlx-community/embeddinggemma-2-bf16"
    let client = FakeModelDownloadHTTPClient()
    configureDownloadOnlyFixture(client, repoID: repoID)
    let previous = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await previous.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await previous.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await previous.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(
        provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let count = client.streamRequests.count
    let verifier = ModelSnapshotVerifier()
    let originalIntegrity = try verifier.loadIntegrityRecord(at: snapshot)
    let current = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: AcceptingEmbeddingMetadataPreflight(), telemetryLogger: { _ in })
    let result = await current.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(result.success)
    #expect(result.downloadOnly != true)
    #expect(client.streamRequests.count == count)
    let manifest = try verifier.loadManifest(at: snapshot)
    #expect(manifest.compatibility.artifactRole == "embedding")
    #expect(manifest.compatibility.downloadOnly == nil)
    #expect(manifest.compatibility.runtimeSupportError == nil)
    #expect(try verifier.loadIntegrityRecord(at: snapshot) == originalIntegrity)
}

private func componentDownloadFiles(
    modelType: String = "breeze_tts", shardedCodec: Bool = false, includeCodec: Bool = true
) -> [(path: String, data: Data, sha256: String?)] {
    let directory = modelType == "qwen3_tts" ? "speech_tokenizer" : "audio_tokenizer"
    let weights = Data("weights".utf8)
    let codec = Data("codec weights".utf8)
    var files: [(path: String, data: Data, sha256: String?)] = [
        ("config.json", Data("{\"model_type\":\"\(modelType)\"}".utf8), nil),
        ("model.safetensors.index.json", Data(#"{"weight_map":{"main":"model.safetensors"}}"#.utf8), nil),
        ("model.safetensors", weights, sha256(weights)),
        (directory + "/config.json", Data("{}".utf8), nil),
    ]
    if modelType == "qwen3_tts" {
        files += [("vocab.json", Data("{}".utf8), nil), ("merges.txt", Data("#version: 0.2".utf8), nil),
                  ("tokenizer_config.json", Data("{}".utf8), nil), ("preprocessor_config.json", Data("{}".utf8), nil)]
    } else { files.append(("tokenizer.json", Data("{}".utf8), nil)) }
    if includeCodec {
        let name = shardedCodec ? "codec-00001-of-00001.safetensors" : "model.safetensors"
        files.append((directory + "/" + name, codec, sha256(codec)))
        if shardedCodec {
            files.append((directory + "/model.safetensors.index.json",
                          Data("{\"weight_map\":{\"codec\":\"\(name)\"}}".utf8), nil))
        }
    }
    return files
}

@Test(arguments: ["breeze_tts", "qwen3_tts"])
func componentCodecDownloadOnlyIncludesIndependentWeights(modelType: String) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "org/component-codec"
    let files = componentDownloadFiles(modelType: modelType, shardedCodec: true)
    configureHuggingFace(client, repoID: repoID, files: files)
    client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"] =
        client.dataResponses["https://huggingface.co/api/models/\(repoID)?blobs=true"]
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: DownloadOnlyRejectingPreflight(message: "Error: unsupported model_type: \(modelType)"),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(client.streamRequests.isEmpty)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(Set(manifest.files.map(\.path)) == Set(files.map(\.path)))
    #expect(manifest.compatibility.downloadOnly == true)
    #expect(client.streamRequests.count == 2)
    #expect(manifest.resources.weightBytes == files.filter { $0.sha256 != nil }.reduce(0) { $0 + Int64($1.data.count) })
}

@Test func componentMissingCodecIsRejectedBeforeAnyWeightDownload() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    configureHuggingFace(client, repoID: "org/incomplete", files: componentDownloadFiles(includeCodec: false))
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: AcceptingMetadataPreflight(), telemetryLogger: { _ in })
    let result = await service.downloadHuggingFace(repoID: "org/incomplete", token: nil)
    #expect(!result.success)
    #expect(result.code == "repo_broken_shards")
    #expect(result.error?.contains("audio_tokenizer/model.safetensors") == true)
    #expect(client.streamRequests.isEmpty)
}

@Test(arguments: [false, true])
func componentRepairReusesGoodWeightsAndKeepsOldSnapshotUntilPublish(corruptMain: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/old-component"
    let files = componentDownloadFiles()
    let oldFiles = Dictionary(uniqueKeysWithValues: files.filter { $0.path != "audio_tokenizer/model.safetensors" }.map { ($0.path, $0.data) })
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: repoID, files: oldFiles)
    try ModelDownloadStore.atomicWrite(ModelSnapshotIntegrityRecord(provider: .huggingFace, repoID: repoID,
        commitSHA: testCommit, state: .verified), to: snapshot.appendingPathComponent(ModelSnapshotIntegrityRecord.filename))
    #expect(throws: ModelSnapshotVerificationError.self) { try ModelSnapshotVerifier().verifyStructure(snapshot: snapshot) }
    #expect(throws: ModelSnapshotVerificationError.self) { try ModelSnapshotVerifier().verify(snapshot: snapshot) }
    let incomplete = try #require(LocalModelScanner(rootURL: root).scan().first)
    #expect(incomplete.readiness?.status == "incomplete")
    #expect(incomplete.readiness?.missingFiles.contains("audio_tokenizer/model.safetensors") == true)
    if corruptMain { try Data("damaged".utf8).write(to: snapshot.appendingPathComponent("model.safetensors")) }
    let client = FakeModelDownloadHTTPClient()
    configureHuggingFace(client, repoID: repoID, files: files)
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    let result = await service.downloadHuggingFace(repoID: repoID, token: nil)
    #expect(result.success)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.files.contains { $0.path == "audio_tokenizer/model.safetensors" })
    #expect(client.streamRequests.count == (corruptMain ? 2 : 1))
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == Data("weights".utf8))
}

@Test(arguments: [false, true])
func componentOptionalMTPDoesNotGateBaseAndCanRepairOldManifest(includeMTP: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/optional-mtp"
    let weights = Data("weights".utf8)
    var files: [(path: String, data: Data, sha256: String?)] = [
        ("config.json", Data(#"{"model_type":"llama","mtp_file":"optiq/mtp.safetensors"}"#.utf8), nil),
        ("tokenizer.json", Data("{}".utf8), nil), ("model.safetensors", weights, sha256(weights)),
    ]
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: repoID,
        files: Dictionary(uniqueKeysWithValues: files.map { ($0.path, $0.data) }))
    try ModelDownloadStore.atomicWrite(ModelSnapshotIntegrityRecord(provider: .huggingFace, repoID: repoID,
        commitSHA: testCommit, state: .verified), to: snapshot.appendingPathComponent(ModelSnapshotIntegrityRecord.filename))
    if includeMTP { files.append(("optiq/mtp.safetensors", weights, sha256(weights))) }
    let client = FakeModelDownloadHTTPClient()
    configureHuggingFace(client, repoID: repoID, files: files)
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(await service.downloadHuggingFace(repoID: repoID, token: nil).success)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.files.contains { $0.path == "optiq/mtp.safetensors" } == includeMTP)
    #expect(client.streamRequests.count == (includeMTP ? 1 : 0))
}

@Test func componentBadCodecDoesNotReplaceAnOldPublishedSnapshot() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/corrupt-codec"
    let files = componentDownloadFiles()
    let snapshot = try writeVerifiedTestSnapshot(root: root, repoID: repoID,
        files: Dictionary(uniqueKeysWithValues: files.filter { $0.path != "audio_tokenizer/model.safetensors" }.map { ($0.path, $0.data) }))
    let original = try Data(contentsOf: snapshot.appendingPathComponent(ModelSnapshotManifest.filename))
    let client = FakeModelDownloadHTTPClient()
    configureHuggingFace(client, repoID: repoID, files: files)
    client.streamResponses["https://huggingface.co/\(repoID)/resolve/\(testCommit)/audio_tokenizer/model.safetensors"] =
        StreamFixture(data: Data("wrong weights".utf8))
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await service.downloadStatuses().first?.status == "corrupt")
    #expect(try Data(contentsOf: snapshot.appendingPathComponent(ModelSnapshotManifest.filename)) == original)
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == Data("weights".utf8))
    #expect(!FileManager.default.fileExists(atPath: snapshot.appendingPathComponent("audio_tokenizer/model.safetensors").path))
}

@Test func componentDownloadUsesTheSameSelectionForModelScope() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "org/modelscope-components"
    let files = componentDownloadFiles()
    let api = URL(string: "https://api.modelscope.test")!
    let git = URL(string: "https://git.modelscope.test")!
    client.dataResponses["\(git.absoluteString)/\(repoID).git/info/refs?service=git-upload-pack"] =
        .success(Data("003f\(testCommit) refs/heads/master\u{0}report-status\n".utf8))
    let entries = files.map { file in
        ["Path": file.path, "Type": "blob", "Size": file.data.count, "Sha256": sha256(file.data)] as [String: Any]
    }
    client.dataResponses["\(api.absoluteString)/\(repoID)/repo/files?Revision=\(testCommit)&Recursive=true"] =
        .success(try JSONSerialization.data(withJSONObject: ["Success": true, "Data": ["Files": entries]]))
    let resolver = ModelRepositoryResolver(httpClient: client, huggingFaceEndpoint: URL(string: "https://huggingface.test")!,
        modelScopeAPIEndpoint: api, modelScopeGitEndpoint: git)
    let remoteFiles = files.map { RemoteModelFile(path: $0.path, size: Int64($0.data.count), sha256: sha256($0.data), blobID: nil, etag: nil) }
    let repository = ResolvedModelRepository(provider: .modelScope, repoID: repoID, requestedRevision: "master",
        commitSHA: testCommit, files: remoteFiles)
    for (file, remote) in zip(files, remoteFiles) {
        let request = try resolver.request(for: remote, repository: repository, token: nil)
        client.streamResponses[request.url!.absoluteString] = StreamFixture(data: file.data)
    }
    let service = ModelDownloadService(rootURL: root, httpClient: client, modelScopeEndpoint: api, modelScopeGitEndpoint: git,
        metadataPreflight: AcceptingMetadataPreflight(), fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(await service.startModelScopeDownload(repoID: repoID).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .modelScope, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(Set(manifest.files.map(\.path)) == Set(files.map(\.path)))
}

@Test func componentRepairProgressCountsReusedWeightsBeforeCodecCompletes() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/component-progress"
    let files = componentDownloadFiles()
    try writeVerifiedTestSnapshot(root: root, repoID: repoID,
        files: Dictionary(uniqueKeysWithValues: files.filter { $0.path != "audio_tokenizer/model.safetensors" }.map { ($0.path, $0.data) }))
    let client = FakeModelDownloadHTTPClient()
    configureHuggingFace(client, repoID: repoID, files: files)
    client.streamResponses["https://huggingface.co/\(repoID)/resolve/\(testCommit)/audio_tokenizer/model.safetensors"] =
        StreamFixture(data: Data("codec".utf8), statusCode: 200, headers: [:], error: URLError(.networkConnectionLost))
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    let status = try #require(await service.downloadStatuses().first)
    #expect(status.status == "interrupted")
    #expect(status.currentFile == "audio_tokenizer/model.safetensors")
    #expect(status.remainingBytes == 8) // 13 codec bytes minus 5 committed bytes; main weights already exist.
    let total = try #require(status.totalBytes)
    #expect(abs(status.progressPct - Double(total - 8) / Double(total) * 100) < 0.001)
    #expect(client.streamRequests.count == 1)
}

@Test func componentPausedProgressRestoresClonesAndOnlyCommittedRustRanges() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/legacy-progress"
    let files = componentDownloadFiles()
    let store = ModelDownloadStore(rootURL: root)
    let staging = try store.prepareStaging(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    for file in files where file.path != "audio_tokenizer/model.safetensors" {
        let destination = staging.appendingPathComponent(file.path)
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try file.data.write(to: destination)
    }
    let codec = Data("codec weights".utf8)
    let digest = sha256(codec)
    let identity = ModelPartialIdentity(provider: .huggingFace, repoID: repoID, commitSHA: testCommit,
        path: "audio_tokenizer/model.safetensors", expectedSize: Int64(codec.count), expectedSHA256: digest, etag: digest)
    let cache = staging.appendingPathComponent(identity.path).appendingPathExtension("hf-transfer")
    try ModelDownloadStore.atomicWrite(identity, to: cache.appendingPathComponent("identity.json"))
    let partial = cache.appendingPathComponent("models--org--legacy-progress/blobs/\(digest).sync.part")
    try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
    try (codec + UInt64(5).littleEndianData).write(to: partial)
    let total = files.reduce(Int64(0)) { $0 + Int64($1.data.count) }
    var reminder = ModelDownloadRecoveryReminder(provider: .huggingFace, repoID: repoID,
        queueOrder: 0, previousStatus: "paused", usedCredential: false)
    reminder.pausedStatus = ModelDownloadStatus(repoID: repoID, provider: "huggingface", status: "paused",
        progressPct: 10, currentFile: identity.path, commitSHA: testCommit,
        totalBytes: total, remainingBytes: 15)
    try ModelDownloadQueueReminderStore(rootURL: root).save([reminder])
    let service = ModelDownloadService(rootURL: root)
    #expect(await service.downloadStatuses().first?.remainingBytes == 8)
    await service.cancelAllDownloads()
    let restored = ModelDownloadService(rootURL: root)
    #expect(await restored.downloadStatuses().first?.remainingBytes == 8)
}

@Test func recoverableBytesCountFinishedFilesAndTheCommittedRustPrefixAfterARestart() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/restarted"
    let store = ModelDownloadStore(rootURL: root)
    let staging = try store.prepareStaging(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let config = Data(#"{"model_type":"llama"}"#.utf8)
    try config.write(to: staging.appendingPathComponent("config.json"))
    let weights = Data(repeating: 7, count: 64)
    let digest = sha256(weights)
    let identity = ModelPartialIdentity(provider: .huggingFace, repoID: repoID, commitSHA: testCommit,
        path: "model.safetensors", expectedSize: Int64(weights.count), expectedSHA256: digest, etag: digest)
    let cache = staging.appendingPathComponent(identity.path).appendingPathExtension("hf-transfer")
    try ModelDownloadStore.atomicWrite(identity, to: cache.appendingPathComponent("identity.json"))
    let partial = cache.appendingPathComponent("models--org--restarted/blobs/\(digest).sync.part")
    try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
    try (weights + UInt64(40).littleEndianData).write(to: partial)
    // No task or reminder survives: the App quit while downloading.
    let service = ModelDownloadService(rootURL: root)
    #expect(await service.recoverableDownloadBytes(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
        == Int64(config.count) + 40)
    #expect(await service.recoverableDownloadBytes(provider: .huggingFace, repoID: "org/other", commitSHA: testCommit) == 0)
}

// Mirror fixtures deliberately provide no official-host responses, so any
// accidental source switch fails instead of reaching the network.
private func mirrorHuggingFaceFixtures(_ client: FakeModelDownloadHTTPClient) {
    client.dataResponses = Dictionary(uniqueKeysWithValues: client.dataResponses.map {
        ($0.key.replacingOccurrences(of: "https://huggingface.co", with: "https://hf-mirror.com"), $0.value)
    })
    client.streamResponses = Dictionary(uniqueKeysWithValues: client.streamResponses.map {
        ($0.key.replacingOccurrences(of: "https://huggingface.co", with: "https://hf-mirror.com"), $0.value)
    })
}

@Test func huggingFaceMirrorSearchAndDownloadKeepCanonicalModelIdentity() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let repoID = "org/mirror-model"
    configureTinyHuggingFace(client, repoID: repoID)
    client.dataResponses["https://huggingface.co/api/models?search=mirror&sort=downloads&direction=-1&limit=20&filter=mlx&full=true"] =
        .success(Data("[{\"id\":\"org/mirror-model\"}]".utf8))
    mirrorHuggingFaceFixtures(client)
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    let results = try await service.searchHuggingFace(query: "mirror", sort: "downloads", token: nil, useHfMirror: true)
    #expect(results.first?.sha == testCommit)
    let result = await service.downloadHuggingFace(repoID: repoID, token: nil, useHfMirror: true)
    #expect(result.success)
    #expect(client.dataRequests.allSatisfy { $0.hasPrefix("https://hf-mirror.com/") })
    #expect(client.streamRequests.count == 1)
    #expect(client.streamRequests.allSatisfy { $0.url.hasPrefix("https://hf-mirror.com/") })
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    #expect(try Data(contentsOf: snapshot.appendingPathComponent("model.safetensors")) == Data("weights".utf8))
    #expect(await service.downloadStatuses().first?.useHfMirror == true)
}

@Test func huggingFaceMirrorRequiresTokenConsentBeforeAnyRequest() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let client = FakeModelDownloadHTTPClient()
    let service = ModelDownloadService(rootURL: root, httpClient: client)
    await #expect(throws: HuggingFaceMirrorError.self) {
        try await service.searchHuggingFace(query: "model", sort: "downloads", token: "hf_secret", useHfMirror: true)
    }
    let response = await service.startHuggingFaceDownload(repoID: "org/model", token: "hf_secret", useHfMirror: true)
    #expect(!response.success)
    #expect(response.code == "mirror_token_consent_required")
    #expect(client.dataRequests.isEmpty)
    #expect(client.streamRequests.isEmpty)
    client.dataResponses["https://hf-mirror.com/api/models?search=model&sort=downloads&direction=-1&limit=20&filter=mlx&full=true"] = .success(Data("[]".utf8))
    _ = try await service.searchHuggingFace(query: "model", sort: "downloads", token: "hf_secret", useHfMirror: true, mirrorTokenConfirmed: true)
    #expect(client.dataAuthorizationHeaders == ["Bearer hf_secret"])
}

@Test func huggingFaceMirrorPausedTaskRestoresSourceAndResumesAfterRestart() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/paused-mirror"
    let client = FakeModelDownloadHTTPClient()
    configureTinyHuggingFace(client, repoID: repoID)
    client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"] =
        client.dataResponses["https://huggingface.co/api/models/\(repoID)?blobs=true"]
    mirrorHuggingFaceFixtures(client)
    let staging = try ModelDownloadStore(rootURL: root).stagingSnapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
    let partial = staging.appendingPathComponent("model.safetensors.partial")
    try Data("wei".utf8).write(to: partial)
    try ModelDownloadStore.atomicWrite(ModelPartialIdentity(provider: .huggingFace, repoID: repoID,
        commitSHA: testCommit, path: "model.safetensors", expectedSize: 7,
        expectedSHA256: sha256(Data("weights".utf8)), etag: nil), to: partial.appendingPathExtension("meta.json"))
    var reminder = ModelDownloadRecoveryReminder(provider: .huggingFace, repoID: repoID,
        queueOrder: 0, previousStatus: "paused", usedCredential: false)
    reminder.useHfMirror = true
    reminder.pausedStatus = ModelDownloadStatus(repoID: repoID, provider: "huggingface", status: "paused",
        progressPct: 40, commitSHA: testCommit, useHfMirror: true)
    try ModelDownloadQueueReminderStore(rootURL: root).save([reminder])
    client.streamResponses["https://hf-mirror.com/\(repoID)/resolve/\(testCommit)/model.safetensors"] =
        StreamFixture(data: Data("ghts".utf8), statusCode: 206, headers: ["Content-Range": "bytes 3-6/7"])
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(await service.downloadStatuses().first?.useHfMirror == true)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    #expect(client.streamRequests.last?.range == "bytes=3-")
    #expect(client.dataRequests.allSatisfy { $0.hasPrefix("https://hf-mirror.com/") })
    #expect(await service.downloadStatuses().first?.useHfMirror == true)
}

// MARK: - Starter downloads pinned by the bundled catalogue

private let pinnedConfig = Data(#"{"model_type":"llama"}"#.utf8)
private let pinnedTokenizer = Data("{}".utf8)
private let pinnedWeights = Data("weights".utf8)

/// Serves a tiny repository at `testCommit`, reachable by its pinned revision URL.
private func configurePinnedRepository(
    _ client: FakeModelDownloadHTTPClient,
    repoID: String,
    servedWeights: Data = pinnedWeights,
    servedConfig: Data = pinnedConfig
) {
    configureHuggingFace(client, repoID: repoID, files: [
        ("config.json", servedConfig, nil),
        ("tokenizer.json", pinnedTokenizer, nil),
        ("model.safetensors", servedWeights, sha256(pinnedWeights)),
    ])
    client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"] =
        client.dataResponses.removeValue(forKey: "https://huggingface.co/api/models/\(repoID)?blobs=true")
}

private func pinnedFiles(
    config: Data = pinnedConfig,
    weights: Data = pinnedWeights,
    omitting: String? = nil
) -> [PinnedModelFile] {
    [
        PinnedModelFile(path: "config.json", size: Int64(config.count), sha256: sha256(config)),
        PinnedModelFile(path: "tokenizer.json", size: Int64(pinnedTokenizer.count), sha256: sha256(pinnedTokenizer)),
        PinnedModelFile(path: "model.safetensors", size: Int64(weights.count), sha256: sha256(weights)),
    ].filter { $0.path != omitting }
}

private func expectNotInstalled(root: URL, repoID: String) throws {
    let repository = try ModelRepositoryLayout.repositoryRoot(rootURL: root, provider: .huggingFace, repoID: repoID)
    #expect(!FileManager.default.fileExists(atPath: repository.appendingPathComponent("snapshots/\(testCommit)").path))
    #expect(!FileManager.default.fileExists(atPath: repository.appendingPathComponent("refs/main").path))
    #expect((try? LocalModelScanner(rootURL: root).verifiedModelPath(for: repoID)) == nil)
}

@Test(arguments: ["content", "metadata", "file_list"])
func pinnedHashMismatchFailsBeforeInstall(fault: String) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/pinned-starter"
    let client = FakeModelDownloadHTTPClient()
    // "content": the host serves bytes that differ from the pinned weights.
    // "metadata": the host's API reports a hash that differs from the pin.
    // "file_list": the host lists a file the catalogue does not pin.
    configurePinnedRepository(client, repoID: repoID,
                              servedWeights: fault == "content" ? Data("corrupt".utf8) : pinnedWeights)
    let pins: [PinnedModelFile] = switch fault {
    case "metadata": pinnedFiles(weights: Data("Weights".utf8))
    case "file_list": pinnedFiles(omitting: "tokenizer.json")
    default: pinnedFiles()
    }
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })

    let result = await service.downloadHuggingFace(
        repoID: repoID, token: nil, revision: testCommit, pinnedFiles: pins
    )

    #expect(!result.success)
    #expect(result.code == "starter_hash_mismatch")
    try expectNotInstalled(root: root, repoID: repoID)
    if fault != "content" {
        #expect(client.streamRequests.isEmpty, "A pin mismatch in the listing must stop before any transfer")
    }
}

@Test(arguments: [false, true])
func pinnedHashesVerifyNonLFSFiles(matching: Bool) async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/pinned-metadata"
    let client = FakeModelDownloadHTTPClient()
    // config.json has no LFS hash, so only the catalogue pin can catch a
    // host that serves a different (but self-consistent) file.
    let served = matching ? pinnedConfig : Data(#"{"model_type":"llamb"}"#.utf8)
    configurePinnedRepository(client, repoID: repoID, servedConfig: served)
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })

    let result = await service.downloadHuggingFace(
        repoID: repoID, token: nil, revision: testCommit, pinnedFiles: pinnedFiles()
    )

    if matching {
        #expect(result.success)
        let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
        let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot, expectedProvider: .huggingFace, expectedRepoID: repoID)
        #expect(manifest.files.first { $0.path == "config.json" }?.sha256 == sha256(pinnedConfig))
        #expect(client.dataRequests.contains("https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"))
    } else {
        #expect(!result.success)
        #expect(result.code == "starter_hash_mismatch")
        #expect(client.streamRequests.isEmpty)
        try expectNotInstalled(root: root, repoID: repoID)
    }
}

@Test func pinnedDownloadReportsByteProgress() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/pinned-progress"
    let client = FakeModelDownloadHTTPClient()
    configurePinnedRepository(client, repoID: repoID)
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    let recorder = ProgressRecorder()
    let result = await service.downloadHuggingFace(
        repoID: repoID, token: nil, revision: testCommit, pinnedFiles: pinnedFiles(),
        progress: { await recorder.record($0) }
    )
    #expect(result.success)
    let total = Int64(pinnedConfig.count + pinnedTokenizer.count + pinnedWeights.count)
    let last = try #require(await recorder.values.last)
    #expect(last.totalBytes == total)
    #expect(last.bytes == total)
}

private actor ProgressRecorder {
    private(set) var values: [ModelDownloadProgress] = []
    func record(_ value: ModelDownloadProgress) { values.append(value) }
}

@Test func restartedPausedStarterDownloadStillVerifiesCatalogPins() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/restarted-starter"
    let client = FakeModelDownloadHTTPClient()
    // The host serves a self-consistent config.json that differs from the pin.
    configurePinnedRepository(client, repoID: repoID, servedConfig: Data(#"{"model_type":"llamb"}"#.utf8))
    var reminder = ModelDownloadRecoveryReminder(provider: .huggingFace, repoID: repoID,
        queueOrder: 0, previousStatus: "paused", usedCredential: false)
    reminder.pausedStatus = ModelDownloadStatus(repoID: repoID, provider: "huggingface", status: "paused",
        progressPct: 40, commitSHA: testCommit)
    try ModelDownloadQueueReminderStore(rootURL: root).save([reminder])
    // A fresh service, as after an App restart: no pins in memory, only the catalogue.
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        catalogPinnedFiles: [repoID: [testCommit: pinnedFiles()]], telemetryLogger: { _ in })

    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID).success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.errorCode != nil }
    #expect(await service.downloadStatuses().first?.errorCode == "starter_hash_mismatch")
    #expect(client.streamRequests.isEmpty)
    try expectNotInstalled(root: root, repoID: repoID)
}

@Test func catalogPinsApplyOnlyToTheirPinnedCommit() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/catalog-other-commit"
    let client = FakeModelDownloadHTTPClient()
    configureTinyHuggingFace(client, repoID: repoID)
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client),
        catalogPinnedFiles: [repoID: [String(repeating: "b", count: 40): pinnedFiles(weights: Data("other".utf8))]],
        telemetryLogger: { _ in })
    #expect(await service.downloadHuggingFace(repoID: repoID, token: nil).success)
}

@Test func pinnedRequestDoesNotPiggybackOnAnActiveDownload() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/busy-starter"
    let client = FakeModelDownloadHTTPClient()
    configurePinnedRepository(client, repoID: repoID)
    client.dataResponses["https://huggingface.co/api/models/\(repoID)?blobs=true"] =
        client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"]
    let preflight = BlockingMetadataPreflight()
    let service = ModelDownloadService(rootURL: root, httpClient: client, metadataPreflight: preflight,
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    // An unpinned Dashboard download of the same repository is running.
    #expect(await service.startHuggingFaceDownload(repoID: repoID, token: nil).success)
    try await waitForDownloadCondition { await preflight.totalCalls() == 1 }

    let pinned = await service.downloadHuggingFace(
        repoID: repoID, token: nil, revision: testCommit, pinnedFiles: pinnedFiles()
    )

    #expect(!pinned.success)
    #expect(pinned.code == "starter_download_busy")
    await preflight.releaseAll()
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
}

@Test func cancellingARestoredStarterDownloadDiscardsIt() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let paused = "org/paused-starter"
    let interrupted = "org/interrupted-starter"
    var pausedReminder = ModelDownloadRecoveryReminder(provider: .huggingFace, repoID: paused,
        queueOrder: 0, previousStatus: "paused", usedCredential: false)
    pausedReminder.useHfMirror = true
    pausedReminder.pausedStatus = ModelDownloadStatus(repoID: paused, provider: "huggingface", status: "paused",
        progressPct: 40, commitSHA: testCommit)
    var interruptedReminder = ModelDownloadRecoveryReminder(provider: .huggingFace, repoID: interrupted,
        queueOrder: 1, previousStatus: "downloading", usedCredential: false)
    interruptedReminder.useHfMirror = true
    try ModelDownloadQueueReminderStore(rootURL: root).save([pausedReminder, interruptedReminder])
    let service = ModelDownloadService(rootURL: root, httpClient: FakeModelDownloadHTTPClient(), telemetryLogger: { _ in })
    #expect(await service.downloadStatuses().map(\.repoID) == [paused])

    // A later one-click start must probe afresh instead of reusing the old host.
    await service.cancelStarterDownload(repoID: paused)
    await service.cancelStarterDownload(repoID: interrupted)

    let snapshot = await service.downloadQueueSnapshot()
    #expect(snapshot.tasks.isEmpty)
    #expect(snapshot.recoveryReminders.isEmpty)
}

@Test func downloadOnlySelectsOneDemucsVariantAndReusesItsVerifiedSnapshot() async throws {
    let root = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let repoID = "org/separators"
    let client = FakeModelDownloadHTTPClient()
    var files: [(path: String, data: Data, sha256: String?)] = []
    for variant in ["htdemucs", "htdemucs_ft"] {
        let config = #"{"model_name":"\#(variant)","sub_model_class":"HTDemucsMLX","kwargs":{"sources":["vocals","other"]}}"#
        let weights = Data(variant.utf8)
        files.append((variant + "_config.json", Data(config.utf8), nil))
        files.append((variant + ".safetensors", weights, sha256(weights)))
    }
    configureHuggingFace(client, repoID: repoID, files: files)
    client.dataResponses["https://huggingface.co/api/models/\(repoID)/revision/\(testCommit)?blobs=true"] =
        client.dataResponses["https://huggingface.co/api/models/\(repoID)?blobs=true"]
    let service = ModelDownloadService(rootURL: root, httpClient: client,
        metadataPreflight: AcceptingMetadataPreflight(),
        fileDownloader: ResumableFileDownloader(httpClient: client), telemetryLogger: { _ in })
    #expect(!(await service.downloadHuggingFace(repoID: repoID, token: nil)).success)
    #expect(await service.downloadStatuses().first?.variantConfigs == ["htdemucs_config.json", "htdemucs_ft_config.json"])
    #expect(!(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true)).success)
    #expect(client.streamRequests.isEmpty)
    #expect(await service.resumeDownload(provider: .huggingFace, repoID: repoID, downloadOnly: true,
                                         selectedConfig: "htdemucs_ft_config.json").success)
    try await waitForDownloadCondition { await service.downloadStatuses().first?.status == "completed" }
    let snapshot = try ModelDownloadStore(rootURL: root).snapshotURL(provider: .huggingFace, repoID: repoID, commitSHA: testCommit)
    let manifest = try ModelSnapshotVerifier().verify(snapshot: snapshot)
    #expect(manifest.files.map(\.path) == ["htdemucs_ft.safetensors", "htdemucs_ft_config.json"])
    #expect(manifest.modelFiles == [.init(config: "htdemucs_ft_config.json", weights: ["htdemucs_ft.safetensors"])])
    #expect(manifest.compatibility.modelType == "htdemucs")
    #expect(await service.downloadHuggingFace(repoID: repoID, token: nil).downloadOnly == true)
    #expect(client.streamRequests.count == 1)
    let model = try #require(LocalModelScanner(rootURL: root).scan().first)
    #expect(model.type == "audio_separation")
    #expect(model.readiness?.reasonCode == "download_only_model")
    #expect(model.capabilities == nil)
}
