import Darwin
import Foundation
import Testing

@testable import IronMLXAppCore

@MainActor
private class FakeBackendChildProcess: BackendChildProcess {
    var isRunning: Bool
    let processIdentifier: Int32
    private(set) var terminateCalled = false

    init(processIdentifier: Int32 = 1234, isRunning: Bool = true) {
        self.processIdentifier = processIdentifier
        self.isRunning = isRunning
    }

    func terminate() {
        terminateCalled = true
    }
}

@Test @MainActor
func appQuitTerminatesAndForceKillsStillRunningBackend() async {
    let child = FakeBackendChildProcess()
    var kills: [(pid: pid_t, signal: Int32)] = []
    let terminator = BackendProcessTerminator(
        killSignal: { pid, signal in
            kills.append((pid, signal))
            child.isRunning = false
            return 0
        },
        sleep: { _ in }
    )

    await terminator.stop(child, forceAfter: 0)

    #expect(child.terminateCalled)
    #expect(kills.count == 1)
    #expect(kills.first?.pid == 1234)
    #expect(kills.first?.signal == SIGKILL)
}

@Test @MainActor
func appQuitDoesNotForceKillBackendThatStopsGracefully() async {
    final class GracefulChildProcess: FakeBackendChildProcess {
        override func terminate() {
            super.terminate()
            isRunning = false
        }
    }

    let child = GracefulChildProcess()
    var killCount = 0
    let terminator = BackendProcessTerminator(
        killSignal: { _, _ in
            killCount += 1
            return 0
        },
        sleep: { _ in }
    )

    await terminator.stop(child, forceAfter: 0)

    #expect(child.terminateCalled)
    #expect(killCount == 0)
}

@Test @MainActor
func stopReturnsWhenBackendExitsWithinGraceWithoutKillingOrNotifying() async {
    let child = FakeBackendChildProcess()
    var kills = 0
    var notices = 0
    var slept: TimeInterval = 0
    let terminator = BackendProcessTerminator(
        killSignal: { _, _ in
            kills += 1
            return 0
        },
        sleep: { interval in
            slept += interval
            if slept >= 0.5 { child.isRunning = false }
        }
    )

    await terminator.stop(child, forceAfter: 16, noticeAfter: 1, onSlow: { notices += 1 })

    #expect(kills == 0)
    #expect(notices == 0)
    #expect(slept < 0.6)
}

@Test @MainActor
func slowStopNotifiesOnceAndKillsOnlyAfterGrace() async {
    let child = FakeBackendChildProcess()
    var kills: [Int32] = []
    var notices = 0
    var slept: TimeInterval = 0
    var sleptAtNotice: TimeInterval?
    let terminator = BackendProcessTerminator(
        killSignal: { _, signal in
            kills.append(signal)
            if signal == SIGKILL { child.isRunning = false }
            return 0
        },
        sleep: { slept += $0 }
    )

    await terminator.stop(child, forceAfter: 16, noticeAfter: 1) {
        notices += 1
        sleptAtNotice = slept
    }

    #expect(notices == 1)
    #expect(abs((sleptAtNotice ?? 0) - 1) < 0.06)
    #expect(abs(slept - 16) < 0.001)
    #expect(kills == [SIGKILL])
}

@Test @MainActor
func hurrySendsSecondTermOnlyToRunningBackend() {
    let child = FakeBackendChildProcess()
    var signals: [Int32] = []
    let terminator = BackendProcessTerminator(
        killSignal: { _, signal in
            signals.append(signal)
            return 0
        },
        sleep: { _ in }
    )

    terminator.hurry(child)
    child.isRunning = false
    terminator.hurry(child)

    #expect(signals == [SIGTERM])
}

@Test
func ordinaryStopsWaitForCacheWritesAndFailureCleanupDoesNot() {
    for intent in [BackendStopIntent.userStop, .appQuit, .plannedRestart, .benchmarkExclusive, .schedulerProfileGeneration] {
        #expect(intent.gracePeriod > 15)
    }
    for intent in [BackendStopIntent.startupFailureCleanup, .recoveryFailureCleanup, .unexpected] {
        #expect(intent.gracePeriod <= 1)
    }
}
