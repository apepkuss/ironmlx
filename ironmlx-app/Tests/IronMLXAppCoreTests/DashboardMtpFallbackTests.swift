import AppKit
import Foundation
import Testing
import WebKit

@testable import IronMLXAppCore

@MainActor
@Test func dashboardMtpFallbackKeepsPreferenceAndClearsOnRecovery() async throws {
    // The backend keeps the requested draft directory for the next load.
    // Neither the health bridge nor the dashboard may infer "enabled" from it.
    let requested = BackendLoadedModelInfo(
        id: "qwen", model: "qwen", path: "/models/qwen", architecture: "qwen4_moe",
        isDefault: true, maxPositionEmbeddings: 262144, mtpEnabled: true,
        mtpModelDir: "/models/qwen", mtpDraftTokens: 3
    )
    let encoder = JSONEncoder()
    let normal = try encoder.encode(requested)
    var payload = try #require(JSONSerialization.jsonObject(with: normal) as? [String: Any])
    payload["mtp_enabled"] = false
    payload["mtp_disabled_for_memory"] = true
    let fallback = try JSONDecoder().decode(
        BackendLoadedModelInfo.self, from: JSONSerialization.data(withJSONObject: payload))
    #expect(fallback.mtpDisabledForMemory && !fallback.mtpEnabled)
    #expect(fallback.mtpModelDir == requested.mtpModelDir)
    #expect(fallback.mtpDraftTokens == requested.mtpDraftTokens)
    #expect(try !JSONDecoder().decode(BackendLoadedModelInfo.self, from: normal).mtpDisabledForMemory)

    let config = WKWebViewConfiguration()
    config.userContentController.addUserScript(WKUserScript(
        source: try DashboardWindowController.bootstrapScript(config: AppConfig(), route: .status),
        injectionTime: .atDocumentStart, forMainFrameOnly: true
    ))
    let view = WKWebView(frame: NSRect(x: 0, y: 0, width: 1000, height: 700), configuration: config)
    let html = URL(fileURLWithPath: "Sources/IronMLXAppCore/Resources/dashboard2.html").standardizedFileURL
    view.loadFileURL(html, allowingReadAccessTo: html.deletingLastPathComponent())
    let deadline = Date().addingTimeInterval(12)
    while Date() < deadline {
        if (try? await view.evaluateJavaScript("typeof renderRuntimeModels === 'function' && document.readyState === 'complete'")) as? Bool == true { break }
        try await Task.sleep(for: .milliseconds(50))
    }
    let loaded = String(decoding: try encoder.encode(fallback), as: UTF8.self)
    let ok = try await view.evaluateJavaScript("""
        (() => {
          currentLang = 'zh-Hans';
          const model = { id: 'qwen', mtp: { status: 'available', candidates: [{id:'qwen'}] } };
          window.__MODEL_PARAMS__ = { qwen: { mtp_enabled: true, mtp_model_id: 'qwen' } };
          window.__LOCAL_MODELS__ = { qwen: model };
          renderRuntimeModels([\(loaded)]);
          openParamsModal('qwen');
          const saved = document.getElementById('modal-mtp-enabled');
          const reason = document.getElementById('modal-mtp-memory');
          const card = document.getElementById('runtime-model-health');
          return saved.checked && !reason.hidden && reason.textContent.includes('内存不足')
            && card.textContent.includes('内存不足') && !card.querySelector('.badge-mtp-enabled')
            && modelsTagsHTML(model, 'loaded').includes('内存不足');
        })()
        """)
    #expect(ok as? Bool == true)
    let restored = try await view.evaluateJavaScript("""
        (() => {
          renderRuntimeModels([\(String(decoding: normal, as: UTF8.self))]);
          refreshOpenParamsSchedulerProfile();
          return document.getElementById('modal-mtp-enabled').checked
            && document.getElementById('modal-mtp-memory').hidden
            && !!document.querySelector('#runtime-model-health .badge-mtp-enabled')
            && !document.querySelector('#runtime-model-health .badge-mtp-memory');
        })()
        """)
    #expect(restored as? Bool == true)
}
