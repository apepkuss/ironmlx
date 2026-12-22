import Foundation
import Testing

@testable import IronMLXAppCore

@Test func backendRuntimeFailureCodeDetectsOnlyStableInstanceMarker() {
    #expect(
        BackendRuntimeFailureCode.detect(
            in: "Error: ironmlx_instance_already_running: another backend owns the lock"
        ) == .instanceAlreadyRunning
    )
    #expect(BackendRuntimeFailureCode.detect(in: "address already in use") == nil)
}

@Test func startupLoadFailureIsReadFromTheTaggedLine() {
    let log = """
    INFO loading
    ironmlx_startup_load_failed {"code":"total_memory_limit_exceeded","message":"Total \\"limit\\" reached"}
    Error: engine pool total memory limit exceeded
    """
    #expect(BackendStartupLoadFailure.detect(in: log)
        == BackendStartupLoadFailure(code: "total_memory_limit_exceeded", message: "Total \"limit\" reached"))
    #expect(BackendStartupLoadFailure.detect(in: "ironmlx_startup_load_failed {oops") == nil)
    #expect(BackendStartupLoadFailure.detect(in: "Error: disk on fire") == nil)
}

@Test func backendInstanceConflictTextIsLocalized() {
    #expect(
        BackendInstanceConflictPresentation.text(language: "zh-Hans").title
            == "已有 IronMLX 实例正在运行"
    )
    #expect(
        BackendInstanceConflictPresentation.text(language: "en").message
            .contains("Only one IronMLX backend")
    )
}
