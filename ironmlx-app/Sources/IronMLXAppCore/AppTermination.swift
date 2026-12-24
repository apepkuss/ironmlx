import AppKit

/// Quits the App from code that may be running inside a main-actor task.
@MainActor
enum AppTermination {
    /// `NSApp.terminate` waits in a nested event loop until the delegate
    /// replies, and that reply comes from a main-actor task. Called from
    /// another main-actor task it blocks the main queue, so the reply never
    /// runs and the App hangs. The run loop calls it outside any task.
    static func request(
        _ terminate: @escaping @MainActor @Sendable () -> Void = { NSApp.terminate(nil) }
    ) {
        RunLoop.main.perform(inModes: [.default]) {
            MainActor.assumeIsolated { terminate() }
        }
    }
}
