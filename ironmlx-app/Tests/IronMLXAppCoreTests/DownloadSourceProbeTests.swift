import Foundation
import Testing

@testable import IronMLXAppCore

private struct FakeSourceProbe: ModelSourceProbing {
    var reachable: Set<DownloadSource>

    func isReachable(_ source: DownloadSource, repoID _: String, revision _: String) async -> Bool {
        reachable.contains(source)
    }
}

/// Counts the probes in flight. A probe stays in until `count` of them are,
/// so probes run one after the other never meet and each gives up.
private actor ProbeOverlap {
    private var inFlight = 0
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private(set) var met = false

    func enter(until count: Int) async {
        inFlight += 1
        if inFlight >= count {
            met = true
            release()
        } else {
            await withCheckedContinuation { waiters.append($0) }
        }
        inFlight -= 1
    }

    func release() {
        waiters.forEach { $0.resume() }
        waiters = []
    }
}

/// A probe that answers once both sources' probes are in flight, or after
/// `patience` when the other never starts beside it.
private struct OverlappingSourceProbe: ModelSourceProbing {
    let overlap: ProbeOverlap
    var patience: Duration = .seconds(10)

    func isReachable(_: DownloadSource, repoID _: String, revision _: String) async -> Bool {
        let giveUp = Task {
            try await Task.sleep(for: patience)
            await overlap.release()
        }
        await overlap.enter(until: 2)
        giveUp.cancel()
        return false
    }
}

private final class ProbeHTTPClient: ModelDownloadHTTPClient, @unchecked Sendable {
    private let lock = NSLock()
    private var urls: [String] = []
    let succeed: Set<String>
    let hang: Bool

    init(succeed: Set<String> = [], hang: Bool = false) {
        self.succeed = succeed
        self.hang = hang
    }

    var requestedURLs: [String] { lock.withLock { urls } }

    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let url = request.url!.absoluteString
        lock.withLock { urls.append(url) }
        if hang { try await Task.sleep(for: .seconds(30)) }
        guard succeed.contains(url) else { throw ModelDownloadHTTPError(statusCode: 404) }
        return (Data("{}".utf8), HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!)
    }

    func stream(
        for _: URLRequest,
        onResponse _: @escaping @Sendable (HTTPURLResponse) async throws -> Void,
        onData _: @escaping @Sendable (Data) async throws -> Void
    ) async throws {
        throw URLError(.unsupportedURL)
    }
}

@Suite("Download source selection")
struct DownloadSourceProbeTests {
    private let repo = "mlx-community/Qwen3.5-2B-4bit"
    private let revision = String(repeating: "a", count: 40)

    @Test func officialFirstWhenBothReachable() async {
        let sources = await chooseDownloadSource(
            probe: FakeSourceProbe(reachable: [.huggingFace, .hfMirror]), repoID: repo, revision: revision
        )
        #expect(sources == [.huggingFace, .hfMirror])
    }

    @Test func mirrorOnlyWhenOfficialUnreachable() async {
        let sources = await chooseDownloadSource(
            probe: FakeSourceProbe(reachable: [.hfMirror]), repoID: repo, revision: revision
        )
        #expect(sources == [.hfMirror])
    }

    @Test func emptyWhenNothingReachable() async {
        let sources = await chooseDownloadSource(
            probe: FakeSourceProbe(reachable: []), repoID: repo, revision: revision
        )
        #expect(sources.isEmpty)
    }

    @Test func probesRunConcurrently() async {
        // Both probes have to be in flight at once, however late the
        // scheduler runs them: no wall-clock bound to miss under load.
        let overlap = ProbeOverlap()
        let sources = await chooseDownloadSource(
            probe: OverlappingSourceProbe(overlap: overlap), repoID: repo, revision: revision
        )
        #expect(await overlap.met)
        #expect(sources.isEmpty)
    }

    @Test func probesRunOneAfterTheOtherDoNotCountAsConcurrent() async {
        // The check above can fail: two probes in sequence never meet.
        let overlap = ProbeOverlap()
        let probe = OverlappingSourceProbe(overlap: overlap, patience: .milliseconds(50))
        _ = await probe.isReachable(.huggingFace, repoID: repo, revision: revision)
        _ = await probe.isReachable(.hfMirror, repoID: repo, revision: revision)
        #expect(await overlap.met == false)
    }

    @Test func probeRequestsPinnedRevisionMetadataOnEachHost() async {
        let official = "https://huggingface.co/api/models/\(repo)/revision/\(revision)"
        let client = ProbeHTTPClient(succeed: [official])
        let probe = DownloadSourceProbe(httpClient: client)
        #expect(await probe.isReachable(.huggingFace, repoID: repo, revision: revision))
        #expect(await probe.isReachable(.hfMirror, repoID: repo, revision: revision) == false)
        #expect(client.requestedURLs == [
            official,
            "https://hf-mirror.com/api/models/\(repo)/revision/\(revision)",
        ])
    }

    @Test func probeGivesUpAfterItsTimeout() async {
        let probe = DownloadSourceProbe(httpClient: ProbeHTTPClient(hang: true), timeout: .milliseconds(200))
        let clock = ContinuousClock()
        let start = clock.now
        #expect(await probe.isReachable(.huggingFace, repoID: repo, revision: revision) == false)
        #expect(clock.now - start < .seconds(2))
    }

    @Test func defaultTimeoutIsThreeSeconds() {
        #expect(DownloadSourceProbe.defaultTimeout == .seconds(3))
    }
}
