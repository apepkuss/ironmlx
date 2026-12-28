import AppKit
import Foundation
import Testing
import WebKit

@testable import IronMLXAppCore

@MainActor
@Test func dashboardDownloadOnlyFlowUsesExplicitChoiceAndKeepsModelUnavailable() async throws {
    let configuration = WKWebViewConfiguration()
    configuration.websiteDataStore = .nonPersistent()
    configuration.userContentController.addUserScript(WKUserScript(
        source: try DashboardWindowController.bootstrapScript(config: AppConfig(), route: .status),
        injectionTime: .atDocumentStart, forMainFrameOnly: true
    ))
    let view = WKWebView(frame: NSRect(x: 0, y: 0, width: 1200, height: 800), configuration: configuration)
    let html = URL(fileURLWithPath: "Sources/IronMLXAppCore/Resources/dashboard2.html").standardizedFileURL
    view.loadFileURL(html, allowingReadAccessTo: html.deletingLastPathComponent())
    let deadline = Date().addingTimeInterval(15)
    while Date() < deadline {
        if (try? await view.evaluateJavaScript("typeof settingsBaseline !== 'undefined' && settingsBaseline !== null")) as? Bool == true { break }
        try await Task.sleep(for: .milliseconds(100))
    }
    let result = try await view.evaluateJavaScript("""
    (() => {
      const check = (value, message) => { if (!value) throw new Error(message); };
      const requests = [];
      apiPost = (path, body) => requests.push({path, body});
      setLanguage('zh-Hans'); navigateTo('models'); switchToTab('models-download');
      const task = {provider:'huggingface', repo_id:'mlx-community/embeddinggemma-2-bf16',
        status:'rejected', error_code:'unsupported_model_metadata', can_continue_download:true,
        error:'Error: unsupported model_type: embedding_gemma2 (expected llama)'};
      renderDownloadQueue({tasks:[task]});
      const buttons = [...document.querySelectorAll('.download-task-action')];
      check(buttons.map(button => button.textContent).join('|') === '查看支持模型|仍然下载|删除任务', 'action order');
      check(document.querySelector('.download-task').textContent.includes('当前版本无法加载运行'), 'file-only explanation');
      buttons[1].click();
      check(requests.length === 1 && requests[0].path.endsWith('/resume') && requests[0].body.download_only === true, 'explicit download-only request');
      buttons[1].click(); check(requests.length === 1, 'duplicate clicks are ignored');
      renderDownloadQueue({tasks:[{...task, status:'completed', download_only:true}]});
      check(document.querySelector('.download-task-status').textContent === '已下载 · 当前不支持运行', 'completion status');
      const model = {id:task.repo_id, repo_id:task.repo_id, source:'hf', type:'embedding', size_mb:1,
        readiness:{status:'unsupported', reason_code:'download_only_model'},
        integrity:{state:'verified'}};
      onLocalModelsScanned(JSON.stringify([model]));
      switchToTab('models-manage');
      const row = document.querySelector('#models-list .ds-model-row');
      const primary = row.querySelector('[data-model-primary]');
      check(primary && primary.dataset.kind === 'unavailable' && primary.getAttribute('aria-disabled') === 'true' && !primary.onclick,
        'load button stays unavailable after integrity verification');
      check(row.querySelector('.ds-model-detail').textContent.includes('已保存 · 当前不支持运行'), 'local model status');
      row.querySelector('.model-more').click();
      check(!document.querySelector('.model-more-menu .model-more-default'), 'cannot be set as the default model');
      const files = [...document.querySelectorAll('.model-more-menu button')].find(button => button.textContent === '查看模型文件');
      check(!!files, 'file access remains available');
      files.click(); check(requests.at(-1).path === '/admin/api/models/reveal', 'reveal request');
      const choice = {...task, repo_id:'org/demucs', variant_configs:['a_config.json','b_config.json']};
      renderDownloadQueue({tasks:[choice]});
      const button = document.querySelector('[data-download-action="continue"]');
      const picker = document.querySelector('.download-variant');
      check(button.disabled && picker.value === '', 'no guessed variant');
      picker.value = 'b_config.json';
      picker.dispatchEvent(new Event('change'));
      button.click();
      check(requests.at(-1).body.selected_config === 'b_config.json', 'submit only the chosen variant');
      const audio = ['htdemucs','bandit_v2'].map(id => ({...model,id,type:'audio_separation'}));
      onLocalModelsScanned(JSON.stringify([...audio,{...model,id:'other',type:'llm'}]));
      document.querySelector('[data-category="audio"]').click();
      const rows = [...document.querySelectorAll('#models-list .ds-model-row')];
      check(rows.length === 2 && rows.every(r => r.textContent.includes('音源分离')), 'audio separation filter');
      check(rows.every(r => r.querySelector('[data-model-primary]').dataset.kind === 'unavailable'), 'storage only');
      const bandit = {...audio[1], readiness:{status:'ready'}, capabilities:{runtime_kind:'audio_separation'}};
      onLocalModelsScanned(JSON.stringify([audio[0],bandit]));
      const action = id => document.querySelector('#models-list [data-model-primary][data-model="' + id + '"]');
      check(action('htdemucs').dataset.kind === 'unavailable', 'unqualified Demucs stays file-only');
      check(action('bandit_v2').dataset.kind === 'load', 'qualified Bandit offers loading');
      check(!document.querySelector('#models-list [data-model-params][data-model="bandit_v2"]'), 'no chat sampling controls');
      onLocalModelsScanned(JSON.stringify([audio[0],{...bandit,loaded:true}]));
      check(action('bandit_v2').dataset.kind === 'unload', 'loaded Bandit offers unloading');
      return true;
    })()
    """)
    #expect(result as? Bool == true)
}
