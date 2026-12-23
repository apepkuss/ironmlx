const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname,
  '../../ironmlx-app/Sources/IronMLXAppCore/Resources/dashboard2.html'), 'utf8');
const extract = (start, end) => html.slice(html.indexOf(`  function ${start}(`),
  html.indexOf(`  function ${end}(`));

function dashboard() {
  let payload;
  const modelID = 'mlx-community/Qwen3.5-4B-4bit';
  const context = {
    closeParamsModal() {},
    window: {
      __CURRENT_PARAM_MODEL__: modelID,
      __LOCAL_MODELS__: { [modelID]: { capabilities: { supports_mtp: false } } },
      webkit: { messageHandlers: {
        saveModelParams: { postMessage(value) { payload = JSON.parse(value); } },
      } },
    },
    document: { getElementById(id) {
      return { value: id === 'modal-max-tokens' ? '4096'
        : id === 'modal-max-output-tokens' ? '1024'
        : id === 'modal-context-size' ? '262144' : '', checked: false };
    } },
    I18N: { en: {
      err_settings_persist_failed: html.match(/err_settings_persist_failed: "(IronMLX 无法保存[^"\n]+)"/)[1],
      err_model_parameters_invalid: html.match(/err_model_parameters_invalid: "(模型参数无效[^"\n]+)"/)[1],
    } },
    currentLang: 'en',
    parsePositiveInteger: value => /^\d+$/.test(value) && Number(value) > 0 ? Number(value) : null,
    showToast(message) { throw Error(message); },
    localizeBackendErrorMessage: value => value,
  };
  vm.createContext(context);
  vm.runInContext(extract('saveModelParams', 'onModelParamsSaved'), context);
  vm.runInContext(extract('localizeErrorResult', 'localizeWarningResult'), context);
  return { context, get payload() { return payload; } };
}

test('saving an ordinary model keeps output budget separate from the context limit', () => {
  const page = dashboard();
  vm.runInContext('saveModelParams()', page.context);
  assert.equal(page.payload.mtp_model_id, null);
  assert.equal(page.payload.dflash2_model_id, null);
  assert.equal(page.payload.dflash2_block_size, '', 'block size follows the draft and is never saved');
  assert.match(html, /<input type="text" id="modal-dflash2-block-size" readonly>/);
  assert.equal(page.payload.max_tokens, '4096');
  assert.equal(page.payload.max_output_tokens, '1024');
  assert.ok(!Object.hasOwn(page.payload, 'model_type'), 'readonly display must not save a type override');
});

test('sampling updates and degraded reloads report the effective result', () => {
  const start = html.indexOf('  const I18N =');
  const I18N = vm.runInNewContext(html.slice(start, html.indexOf('\n  };', start) + 5) + '\nI18N');
  const notices = [];
  const page = vm.createContext({
    I18N, currentLang: 'zh-Hans', syncModelList() {},
    t: key => I18N['zh-Hans'][key],
    showToast: (message, level) => notices.push([message, level]),
  });
  vm.runInContext(extract('localizeWarningResult', 'localizeBackendErrorMessage'), page);
  vm.runInContext(extract('onModelParamsReloaded', 'refreshModelList'), page);
  page.onModelParamsReloaded(JSON.stringify({ success: true, status: 'sampling_updated' }));
  page.onModelParamsReloaded(JSON.stringify({
    success: true, status: 'reloaded', warning_code: 'qwen4_experts_paged', warning: 'SSD',
  }));
  page.clearServerBanner = () => {};
  vm.runInContext(extract('onModelLoaded', 'localizeErrorResult'), page);
  const fallback = JSON.stringify({
    success: true, status: 'reloaded', warning_code: 'mtp_disabled_for_memory', warning: 'memory',
  });
  page.onModelParamsReloaded(fallback);
  page.onModelLoaded(fallback, 'qwen');
  assert.deepEqual(notices, [
    ['采样参数已生效。', 'success'],
    ['Qwen4 专家权重已改用 SSD，M5 专用通道已停用。', 'info'],
    [I18N['zh-Hans'].warn_mtp_disabled_for_memory, 'warn'],
    [I18N['zh-Hans'].warn_mtp_disabled_for_memory, 'warn'],
  ]);
  for (const lang of ['en', 'zh-Hans', 'zh-Hant', 'ja', 'ko']) {
    assert.match(I18N[lang].mtp_memory_badge, /MTP/);
    assert.match(I18N[lang].warn_mtp_disabled_for_memory, /MTP/);
  }
});

test('model parameter help explains the three capacity fields in each language', () => {
  const start = html.indexOf('  const I18N =');
  const dictionary = html.slice(start, html.indexOf('\n  };', start) + 5);
  const translations = vm.runInNewContext(`${dictionary}\nI18N`, {});
  const fields = ['context_size', 'max_context_tokens', 'default_max_output_tokens'];
  for (const field of fields) {
    assert.ok(html.includes(`data-i18n-aria-label="${field}_help_label"`));
    assert.ok(html.includes(`data-i18n="${field}_help"`));
    for (const language of ['en', 'zh-Hans', 'zh-Hant', 'ja', 'ko']) {
      assert.ok(translations[language][`${field}_help_label`], `${language} ${field} label`);
      assert.ok(translations[language][`${field}_help`], `${language} ${field} help`);
    }
  }
  assert.match(translations.en.context_size_help, /Read-only/i);
  for (const language of ['en', 'zh-Hans', 'zh-Hant', 'ja', 'ko']) {
    assert.equal(translations[language].default_max_output_tokens === 'MAX OUTPUT TOKENS', language === 'en');
    for (const detail of ['budget', 'priority', 'scope']) {
      assert.ok(translations[language][`default_max_output_tokens_help_${detail}`],
        `${language} output budget ${detail}`);
    }
  }
});

test('model parameters retain generation rows and a separate hidden ASR section', () => {
  const rows = [...html.matchAll(/<div class="modal-row model-params-setting-row[^>]*>/g)]
    .filter(row => row.index > html.indexOf('<!-- Model Params Modal -->'));
  const expected = [
    ['modal-alias-input', 'modal-model-type', 'modal-context-size'],
    ['modal-reasoning-capability', 'modal-reasoning-efforts', 'modal-reasoning-default'],
    ['modal-asr-duration', 'modal-asr-output-tokens'],
    ['modal-max-tokens', 'modal-max-output-tokens', 'modal-max-sequences'],
    ['modal-temperature', 'modal-top-p', 'modal-top-k', 'modal-repeat-penalty'],
  ];
  assert.equal(rows.length, expected.length);
  assert.match(rows[1][0], /id="modal-reasoning-metadata-row" hidden/);
  const asrSection = html.indexOf('<div class="model-params-output-section" id="modal-asr-settings" style="display:none">');
  const outputSection = html.indexOf('<div class="model-params-output-section" id="modal-generation-settings">');
  assert.ok(asrSection > rows[1].index && asrSection < rows[2].index);
  assert.ok(outputSection > rows[2].index && outputSection < rows[3].index);
  assert.ok(html.includes('.model-params-output-section {\n    border-top: 0.5px solid var(--border);'));
  for (let index = 0; index < rows.length; index++) {
    const end = index + 1 < rows.length
      ? rows[index + 1].index : html.indexOf('<div id="modal-mtp-section"', rows[index].index);
    const row = html.slice(rows[index].index, end);
    const positions = expected[index].map(id => row.indexOf(`id="${id}"`));
    assert.equal((row.match(/class="modal-field"/g) || []).length, expected[index].length);
    assert.ok(positions.every(position => position >= 0));
    assert.ok(positions.every((position, field) => field === 0 || positions[field - 1] < position));
    assert.equal((row.match(/class="profile-help-trigger"/g) || []).length, [1, 1, 2, 3, 0][index]);
  }
});

test('ASR parameter save uses model defaults, supports overrides and resets without generation settings', () => {
  const cases = [
    { duration: '600', tokens: '2048', defaults: [1200, 1024], expected: [600, 2048] },
    { duration: '', tokens: '2048', defaults: [900, 512], expected: [900, 2048] },
    { duration: '600', tokens: '', defaults: [900, 512], expected: [600, 512] },
    { duration: '', tokens: '', defaults: [1200, 1024], expected: null },
  ];
  for (const { duration, tokens, defaults, expected } of cases) {
    const page = dashboard();
    const model = page.context.window.__CURRENT_PARAM_MODEL__;
    Object.assign(page.context.window.__LOCAL_MODELS__[model], {
      capabilities: { runtime_kind: 'asr' },
      asr_defaults: { max_audio_duration_seconds: defaults[0], max_output_tokens: defaults[1] },
    });
    page.context.document.getElementById = id => ({ value: {
      'modal-alias-input': 'Speech recognition',
      'modal-asr-duration': duration,
      'modal-asr-output-tokens': tokens,
    }[id] });
    page.context.saveModelParams();
    assert.deepEqual(page.payload, { model_id: model, alias: 'Speech recognition',
      asr: expected && { max_audio_duration_seconds: expected[0], max_output_tokens: expected[1] } });
  }
});

test('parameter validation identifies the field without suggesting filesystem repair', () => {
  const { context } = dashboard();
  assert.equal(context.localizeErrorResult({ code: 'model_parameters_invalid', field: 'max_tokens' }),
    '模型参数无效：max_tokens，未保存更改。');
  assert.equal(context.localizeErrorResult({ code: 'settings_persist_failed' }),
    'IronMLX 无法保存应用设置，请检查文件权限和可用磁盘空间。');
});

test('decision runtime status uses persistent metrics without increasing poll frequency', () => {
  const start = html.indexOf('  const I18N =');
  const dictionary = html.slice(start, html.indexOf('\n  };', start) + 5);
  const translations = vm.runInNewContext(`${dictionary}\nI18N`, {});
  const keys = [
    'runtime_state_recent',
    'runtime_decision_performance',
    'runtime_decision_completed',
    'runtime_decision_errors',
    'runtime_decision_latency',
    'runtime_decision_input_rate',
    'runtime_decision_question_rate',
    'runtime_decision_performance_window',
    'runtime_decision_performance_empty',
  ];
  for (const language of ['en', 'zh-Hans', 'zh-Hant', 'ja', 'ko']) {
    for (const key of keys) {
      assert.ok(translations[language][key], `${language} ${key}`);
    }
  }

  const stateFunction = extract('runtimeOperationalState', 'renderRuntimeModels');
  const stateContext = { Date };
  vm.createContext(stateContext);
  vm.runInContext(
    `const DECISION_RECENT_ACTIVITY_MS = 2500;\n${stateFunction}`,
    stateContext
  );
  assert.equal(stateContext.runtimeOperationalState({
    runtime_kind: 'decision',
    active_requests: 1,
    decision_metrics: { last_request_unix_ms: 999_900 },
  }, 1_000_000), 'busy');
  assert.equal(stateContext.runtimeOperationalState({
    runtime_kind: 'decision',
    decision_metrics: { last_request_unix_ms: 999_000 },
  }, 1_000_000), 'recent');
  assert.equal(stateContext.runtimeOperationalState({
    runtime_kind: 'decision',
    decision_metrics: { last_request_unix_ms: 997_000 },
  }, 1_000_000), 'idle');
  assert.equal(stateContext.runtimeOperationalState({
    runtime_kind: 'causal',
    decision_metrics: { last_request_unix_ms: 999_000 },
  }, 1_000_000), 'idle');

  const render = extract('renderRuntimeModels', 'onApiFetchResult');
  assert.match(render, /model\.runtime_kind === 'decision'/);
  assert.match(render, /model\.decision_metrics/);
  assert.match(stateFunction, /last_request_unix_ms/);
  assert.match(render, /runtime-state-recent/);
  assert.match(render, /recent_completed_requests/);
  assert.match(render, /input_tokens_per_second/);
  assert.match(render, /questions_per_second/);
  assert.match(html, /const STATUS_POLL_MS = 2000;/);
});

test('embedding parameter save sends the alias without generation settings', () => {
  const page = dashboard();
  const model = page.context.window.__CURRENT_PARAM_MODEL__;
  page.context.window.__LOCAL_MODELS__[model].capabilities.runtime_kind = 'embedding';
  page.context.document.getElementById = id => ({ value: id === 'modal-alias-input' ? 'Search vectors' : '' });
  vm.runInContext('saveModelParams()', page.context);
  assert.deepEqual(JSON.parse(JSON.stringify(page.payload)), { model_id: model, alias: 'Search vectors' });
});

test('embedding cards show vector metrics in every language and retain generation cards', () => {
  const start = html.indexOf('  const I18N =');
  const dictionary = html.slice(start, html.indexOf('\n  };', start) + 5);
  const translations = vm.runInNewContext(`${dictionary}\nI18N`, {});
  const keys = ['performance', 'completed', 'completed_help', 'errors', 'errors_help',
    'latency', 'latency_help', 'input_rate', 'input_rate_help', 'vector_rate', 'vector_rate_help',
    'performance_window', 'performance_empty'];
  const card = { style: {} };
  const container = { innerHTML: '', querySelectorAll() { return []; } };
  const context = {
    I18N: translations, currentLang: 'en', window: {}, Date,
    DECISION_RECENT_ACTIVITY_MS: 2500,
    runtimeActiveKvOpenModelIds: new Set(),
    captureRuntimeActiveKvOpenState() {}, renderActiveKvIncident() {},
    escapeAttr: String,
    document: { getElementById(id) { return id === 'runtime-model-health-card' ? card : container; } },
  };
  vm.createContext(context);
  vm.runInContext(extract('runtimeOperationalState', 'renderRuntimeModels')
    + extract('renderRuntimeModels', 'onApiFetchResult'), context);
  const model = { id: 'embeddinggemma-2', runtime_kind: 'embedding', supports_audio: true, queue_capacity: 8,
    usage: { cumulative_tokens: 120, performance: { live_decode_tokens_per_second: 987.6 } },
    embedding_metrics: { window_seconds: 60, completed_requests: 7, failed_requests: 1,
      recent_completed_requests: 4, latency_ms_p50: 18.5, input_tokens_per_second: 1200,
      vectors_per_second: 41.2 } };
  for (const language of ['en', 'zh-Hans', 'zh-Hant', 'ja', 'ko']) {
    const dict = translations[language];
    for (const key of keys) assert.ok(dict[`runtime_embedding_${key}`], `${language} ${key}`);
    context.currentLang = language;
    context.renderRuntimeModels([model]);
    assert.ok(container.innerHTML.includes(dict.catalog_audio_embedding), `${language} audio capability`);
    for (const key of ['performance', 'completed', 'errors', 'latency', 'input_rate', 'vector_rate']) {
      assert.ok(container.innerHTML.includes(dict[`runtime_embedding_${key}`]), `${language} ${key}`);
    }
    assert.match(container.innerHTML, /1,200/);
    assert.match(container.innerHTML, /41\.2/);
    assert.match(container.innerHTML, /vec\/s/);
    assert.doesNotMatch(container.innerHTML, /987\.6/);
    for (const key of ['runtime_live_decode_rate', 'runtime_prefill_rate', 'runtime_ttft']) {
      assert.ok(!container.innerHTML.includes(dict[key]), `${language} hides ${key}`);
    }
  }
  context.currentLang = 'en';
  context.renderRuntimeModels([{ ...model, supports_audio: false }]);
  assert.ok(!container.innerHTML.includes(translations.en.catalog_audio_embedding));
  context.renderRuntimeModels([{ ...model, embedding_metrics: { completed_requests: 0, failed_requests: 0 } }]);
  assert.ok(container.innerHTML.includes(translations.en.runtime_embedding_performance_empty));
  assert.doesNotMatch(container.innerHTML, /NaN|undefined/);
  context.renderRuntimeModels([{ ...model, embedding_metrics: undefined }]);
  assert.doesNotMatch(container.innerHTML, /NaN|undefined/);
  context.renderRuntimeModels([{ ...model, runtime_kind: 'causal' }]);
  assert.ok(container.innerHTML.includes(translations.en.runtime_live_decode_rate));
  assert.ok(container.innerHTML.includes(translations.en.runtime_prefill_rate));
  assert.ok(container.innerHTML.includes(translations.en.runtime_ttft));
  assert.match(container.innerHTML, /987\.6/);
  assert.equal(context.runtimeOperationalState({ runtime_kind: 'embedding', active_requests: 1 }, 10000), 'busy');
  assert.equal(context.runtimeOperationalState({ runtime_kind: 'embedding', embedding_metrics: { last_request_unix_ms: 9000 } }, 10000), 'recent');
  assert.equal(context.runtimeOperationalState({ runtime_kind: 'embedding', embedding_metrics: { last_request_unix_ms: 7000 } }, 10000), 'idle');
});

test('the parameter dialog closes only from its own controls and keeps unsaved edits', () => {
  assert.ok(!html.includes("getElementById('model-params-modal').addEventListener('click'"),
    'a click outside the dialog must not close it');
  const controls = [{ type: 'text', value: '4096' }, { type: 'checkbox', checked: false }];
  const hint = { hidden: true };
  const overlay = { classList: { open: true, remove() { this.open = false; } } };
  const dialog = { scrollHeight: 900, scrollTop: 0, querySelectorAll: () => controls };
  const context = {
    window: {},
    document: {
      getElementById: id => id === 'modal-params-unsaved-hint' ? hint : overlay,
      querySelector: () => dialog,
    },
  };
  vm.createContext(context);
  vm.runInContext(extract('closeParamsModal', 'saveModelParams'), context);
  context.window.__PARAMS_MODAL_OPENED_STATE__ = context.paramsModalFormState();

  controls[1].checked = true;
  context.requestCloseParamsModal();
  assert.equal(overlay.classList.open, true, 'the close button must not discard edits');
  assert.equal(hint.hidden, false);
  assert.equal(dialog.scrollTop, 900, 'Save and Cancel are scrolled into view');

  context.closeParamsModal();
  assert.equal(overlay.classList.open, false, 'Cancel discards the edits');
  assert.equal(hint.hidden, true);

  overlay.classList.open = true;
  controls[1].checked = false;
  context.requestCloseParamsModal();
  assert.equal(overlay.classList.open, false, 'an unchanged dialog closes at once');

  const start = html.indexOf('  const I18N =');
  const translations = vm.runInNewContext(
    `${html.slice(start, html.indexOf('\n  };', start) + 5)}\nI18N`, {});
  for (const [language, dictionary] of Object.entries(translations)) {
    assert.ok(dictionary.params_unsaved_changes, `${language} explains the unsaved changes`);
  }
});

test('sampling values equal to the model defaults are not saved as overrides', () => {
  const page = dashboard();
  const fields = {
    'modal-temperature': { value: '0', dataset: { modelDefault: '0' } },
    'modal-top-p': { value: '0.90', dataset: { modelDefault: '0.9' } },
    'modal-top-k': { value: '40', dataset: { modelDefault: '20' } },
    'modal-repeat-penalty': { value: '1.1', dataset: { modelDefault: '' } },
  };
  const fallback = page.context.document.getElementById;
  page.context.document.getElementById = id => fields[id] || fallback(id);
  vm.runInContext('saveModelParams()', page.context);
  assert.equal(page.payload.temperature, '', 'greedy without a generation config follows the model');
  assert.equal(page.payload.top_p, '', 'equal values compare as numbers');
  assert.equal(page.payload.top_k, '40');
  assert.equal(page.payload.repeat_penalty, '1.1');
});

test('the temperature field shows greedy when the checkpoint names no temperature', () => {
  const open = extract('openParamsModal', 'renderParamsSchedulerProfile');
  assert.match(open, /\['modal-temperature', saved\.temperature, generationDefaults\.temperature \?\? 0\]/);
  assert.match(html, /<input type="text" placeholder="0" id="modal-temperature">/);
});

test('the K/V precision choice shows for models whose backend offers it', () => {
  const start = html.indexOf('  const I18N =');
  const I18N = vm.runInNewContext(html.slice(start, html.indexOf('\n  };', start) + 5) + '\nI18N');
  const element = extra => ({ style: {}, hidden: true, textContent: '', value: '', ...extra });
  const select = Object.assign({
    items: [],
    set innerHTML(text) {
      this.items = [...text.matchAll(/value="([^"]+)"/g)].map(match => ({ value: match[1], textContent: '' }));
    },
    get options() { return this.items; },
  }, element());
  const nodes = {
    'modal-kv-precision': select,
    'modal-kv-precision-section': element(),
    'modal-kv-precision-status': element(),
    'modal-ngram-table-section': element(),
    'model-params-modal': { classList: { contains: () => true } },
  };
  const page = vm.createContext({
    I18N, currentLang: 'zh-Hans', escapeAttr: value => value, dshModelCapacities: new Map(),
    apiPost() {}, apiFetch() {}, paramsModalFormState: () => select.value,
    document: { getElementById: id => nodes[id] },
    window: { __CURRENT_PARAM_MODEL__: 'm', __MODEL_PARAMS__: {}, __PARAMS_MODAL_OPENED_STATE__: '' },
  });
  vm.runInContext(extract('resetModelStorageParams', 'renderDFlash2Params')
    + extract('kvPrecisionParam', 'onModelParamsSaved'), page);
  const section = nodes['modal-kv-precision-section'];
  const line = nodes['modal-kv-precision-status'];

  page.resetModelStorageParams('m');
  page.onModelOptionsResult({ success: true, model: 'm', options: { resident_components: [] } });
  assert.equal(section.style.display, 'none');
  assert.equal(page.kvPrecisionParam('m'), '');

  const options = { resident_components: [], kv_precision: { options: ['bf16', 'int8'], default: 'int8' } };
  page.onModelOptionsResult({ success: true, model: 'm', options });
  assert.equal(section.style.display, '');
  assert.deepEqual([...select.items].map(item => item.textContent), ['16 位', '8 位']);
  assert.equal(select.value, 'int8');
  assert.equal(page.window.__PARAMS_MODAL_OPENED_STATE__, 'int8', 'filling the field is not an edit');
  assert.equal(page.kvPrecisionParam('m'), '', 'the default is not stored');
  assert.equal(line.hidden, true, 'nothing is loaded');
  select.value = 'bf16';
  assert.equal(page.kvPrecisionParam('m'), 'bf16');

  page.window.__MODEL_PARAMS__ = { m: { kv_precision: 'bf16' } };
  page.onModelOptionsResult({ success: true, model: 'm', options });
  assert.equal(select.value, 'bf16');
  const shown = report => {
    page.window.__RUNTIME_MODELS__ = report.runtime ? [{ id: 'm', kv_precision: report.runtime }] : [];
    page.dshModelCapacities = new Map([['m', { kvPrecision: report.dflash2 }]]);
    page.renderKvPrecision('m');
    return line.hidden ? null : line.textContent;
  };
  assert.equal(shown({ runtime: { requested: 'int8', mode: 'int8' } }), '当前加载：8 位');
  assert.equal(shown({ dflash2: { requested: 'int8', mode: 'int8' } }), '当前加载：8 位');
  assert.equal(shown({ runtime: { requested: 'bf16', mode: 'bf16' } }), '当前加载：16 位');
  assert.match(shown({ runtime: { requested: 'int8', mode: 'bf16' } }), /16 位，因为/);

  for (const language of ['en', 'zh-Hans', 'zh-Hant', 'ja', 'ko']) {
    for (const key of ['mode', 'help_label', 'help', 'bf16', 'int8', 'now_bf16', 'now_int8', 'now_fallback']) {
      assert.ok(I18N[language][`kv_precision_${key}`], `${language} ${key}`);
    }
    assert.ok(!('kv_quant_int8' in I18N[language]));
    assert.doesNotMatch(I18N[language].kv_quant_desc, /Qwen4/);
  }
  assert.doesNotMatch(html.match(/<select id="cfg-kv-quant".*?<\/select>/)[0], /int8/);
});
