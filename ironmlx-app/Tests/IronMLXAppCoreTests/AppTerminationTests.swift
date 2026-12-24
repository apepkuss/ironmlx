import Foundation
import Testing

@testable import IronMLXAppCore

/// `NSApp.terminate` waits in a nested event loop for the reply that
/// `applicationShouldTerminate` promised, and a main-actor task sends that reply.
@MainActor
@Test func quitRequestedInsideATaskStillLetsTheReplyTaskRun() async {
    let replied = await withCheckedContinuation { continuation in
        Task { @MainActor in
            AppTermination.request {
                var replied = false
                Task { @MainActor in replied = true }
                let deadline = Date(timeIntervalSinceNow: 2)
                while !replied, Date() < deadline {
                    RunLoop.main.run(mode: .default, before: Date(timeIntervalSinceNow: 0.02))
                }
                continuation.resume(returning: replied)
            }
        }
    }
    #expect(replied)
}
