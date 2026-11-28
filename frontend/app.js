/* Voxel Studio PRO — Settings, Secrets & Runtime Health Store (`app.js`)
 * Cleanly decoupled from legacy Wizard Mode (`#classicShell` retired).
 */
const el = id => document.getElementById(id);

let currentConfig = null;
let secretFlags = {};
let toastTimer = null;

function showError(id, message) {
  const target = el(id);
  if (!target) return;
  target.textContent = message;
  target.hidden = !message;
}

function toast(message) {
  const target = el('toast');
  if (!target) return;
  target.textContent = message;
  target.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { target.hidden = true; }, 2800);
}

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    const message = Array.isArray(detail)
      ? detail.map(item => `${item.loc?.slice(-2).join('.') || '参数'}：${item.msg}`).join('；')
      : detail || `请求失败（${response.status}）`;
    throw new Error(message);
  }
  return data;
}

const SETTINGS_DRAFT_KEY = 'vas_settings_draft_v2';
const SETTINGS_SECRET_SESSION_KEY = 'vas_settings_secret_draft_v2';
const NON_SECRET_CFG_IDS = [
  'cfgBaseUrl', 'cfgModel', 'cfgTtsProvider', 'cfgZhProvider', 'cfgEnProvider',
  'cfgVolcAppId', 'cfgElevenlabsModel', 'cfgEdgeVoice', 'cfgI2vBase', 'cfgI2vModel',
  'cfgMcHost', 'cfgMcPort', 'cfgMcWindow',
];
const SECRET_CFG_IDS = [
  'cfgApiKey', 'cfgI2vKey', 'cfgElevenlabsKey', 'cfgFishKey',
  'cfgVolcToken', 'cfgMinimaxKey', 'cfgMireloKey', 'cfgFalKey',
];

function setSettingsDirtyState(isDirty) {
  const badge = el('cfgDirtyBadge');
  if (!badge) return;
  badge.textContent = isDirty ? '● 有未保存草稿（切换页面不丢失）' : '✓ 已与本机配置同步';
  badge.className = `vas-badge ${isDirty ? 'vas-badge-miss' : 'vas-badge-hit'}`;
}

function saveSettingsDraftToStorage() {
  try {
    const draft = {};
    for (const id of NON_SECRET_CFG_IDS) if (el(id)) draft[id] = el(id).value;
    localStorage.setItem(SETTINGS_DRAFT_KEY, JSON.stringify(draft));
    const secDraft = {};
    for (const id of SECRET_CFG_IDS) if (el(id) && el(id).value) secDraft[id] = el(id).value;
    sessionStorage.setItem(SETTINGS_SECRET_SESSION_KEY, JSON.stringify(secDraft));
    setSettingsDirtyState(true);
  } catch (_) {}
}

function clearSettingsDraftStorage() {
  try {
    localStorage.removeItem(SETTINGS_DRAFT_KEY);
    sessionStorage.removeItem(SETTINGS_SECRET_SESSION_KEY);
  } catch (_) {}
  setSettingsDirtyState(false);
}

function restoreSettingsDraftFromStorage() {
  let restored = false;
  try {
    const raw = JSON.parse(localStorage.getItem(SETTINGS_DRAFT_KEY) || 'null');
    if (raw && typeof raw === 'object') {
      for (const [id, val] of Object.entries(raw)) {
        if (el(id) && val !== undefined) { el(id).value = val; restored = true; }
      }
    }
    const sraw = JSON.parse(sessionStorage.getItem(SETTINGS_SECRET_SESSION_KEY) || 'null');
    if (sraw && typeof sraw === 'object') {
      for (const [id, val] of Object.entries(sraw)) {
        if (el(id) && val) { el(id).value = val; restored = true; }
      }
    }
  } catch (_) {}
  if (restored) setSettingsDirtyState(true);
}

function updateSecretIndicators() {
  for (const [name, id] of [
    ['OPENAI_API_KEY', 'llmKeyStatus'],
    ['I2V_API_KEY', 'i2vKeyStatus'],
    ['ELEVENLABS_API_KEY', 'elevenlabsKeyStatus'],
    ['FISH_AUDIO_API_KEY', 'fishKeyStatus'],
    ['VOLCENGINE_ACCESS_TOKEN', 'volcKeyStatus'],
    ['MINIMAX_API_KEY', 'minimaxKeyStatus'],
    ['MIRELO_API_KEY', 'mireloKeyStatus'],
    ['FAL_API_KEY', 'falKeyStatus'],
  ]) {
    const node = el(id);
    if (!node) continue;
    const ok = Boolean(secretFlags[name]);
    node.textContent = ok ? '✓ 已配置密钥' : '未配置';
    if (node.classList.contains('vas-badge')) {
      node.className = `vas-badge ${ok ? 'vas-badge-hit' : 'vas-badge-miss'}`;
    }
  }
  window.__vasHasLlmKey = Boolean(secretFlags.OPENAI_API_KEY);
}

function fillSettings(discardDraft = false) {
  if (!currentConfig) return;
  if (el('cfgBaseUrl')) el('cfgBaseUrl').value = currentConfig.llm.base_url || '';
  if (el('cfgModel')) el('cfgModel').value = currentConfig.llm.model || '';
  if (el('cfgTtsProvider')) el('cfgTtsProvider').value = currentConfig.tts.provider || 'edge_tts';
  if (el('cfgElevenlabsModel')) el('cfgElevenlabsModel').value = currentConfig.tts.elevenlabs_model_id || 'eleven_v3';
  if (el('cfgDraftFreeTts')) el('cfgDraftFreeTts').checked = currentConfig.tts.draft_free_tts !== false;
  if (el('cfgElevenAutoSfx')) el('cfgElevenAutoSfx').checked = currentConfig.tts.elevenlabs_auto_sfx !== false;
  const av2 = currentConfig.audio_v2 || {};
  if (el('cfgZhProvider')) el('cfgZhProvider').value = av2.zh_provider || 'auto';
  if (el('cfgEnProvider')) el('cfgEnProvider').value = av2.en_provider || 'auto';
  if (el('cfgVolcAppId')) el('cfgVolcAppId').value = av2.volcengine_app_id || '';
  if (el('cfgDualMasterDefault')) el('cfgDualMasterDefault').checked = av2.dual_master_default !== false;
  if (el('cfgDemucsSplitCheck')) el('cfgDemucsSplitCheck').checked = av2.enable_demucs_stem_split !== false;
  if (el('vasDualMasterCheck')) el('vasDualMasterCheck').checked = av2.dual_master_default !== false;
  const vmap = currentConfig.tts.elevenlabs_voice_map || {};
  document.querySelectorAll('[data-el-role]').forEach(inp => {
    inp.value = vmap[inp.dataset.elRole] || '';
  });
  if (el('cfgEdgeVoice')) el('cfgEdgeVoice').value = currentConfig.tts.edge_voice || '';
  if (el('cfgI2vBase')) el('cfgI2vBase').value = currentConfig.i2v.i2v_api_base || '';
  if (el('cfgI2vModel')) el('cfgI2vModel').value = currentConfig.i2v.i2v_model || '';
  if (el('cfgMcHost')) el('cfgMcHost').value = currentConfig.mc_server.default_host || '';
  if (el('cfgMcPort')) el('cfgMcPort').value = currentConfig.mc_server.default_port || 25565;
  if (el('cfgMcWindow')) el('cfgMcWindow').value = currentConfig.mc_server.window_title || '';
  for (const id of SECRET_CFG_IDS) if (el(id)) el(id).value = '';
  for (const id of ['clearLlmKey', 'clearI2vKey', 'clearElevenlabsKey', 'clearFishKey', 'clearVolcKey', 'clearMinimaxKey']) {
    if (el(id)) el(id).checked = false;
  }
  updateSecretIndicators();
  if (discardDraft) {
    clearSettingsDraftStorage();
  } else {
    restoreSettingsDraftFromStorage();
  }
}

async function saveSettings() {
  if (!currentConfig) return;
  showError('cfgError', '');
  const config = structuredClone(currentConfig);
  config.llm.base_url = el('cfgBaseUrl')?.value.trim() || '';
  config.llm.model = el('cfgModel')?.value.trim() || '';
  config.llm.api_key = el('cfgApiKey')?.value.trim() || '';
  config.tts.provider = el('cfgTtsProvider')?.value || 'edge_tts';
  if (el('cfgElevenlabsModel')) config.tts.elevenlabs_model_id = el('cfgElevenlabsModel').value;
  if (el('cfgDraftFreeTts')) config.tts.draft_free_tts = Boolean(el('cfgDraftFreeTts').checked);
  if (el('cfgElevenAutoSfx')) config.tts.elevenlabs_auto_sfx = Boolean(el('cfgElevenAutoSfx').checked);
  config.audio_v2 = config.audio_v2 || {};
  if (el('cfgZhProvider')) config.audio_v2.zh_provider = el('cfgZhProvider').value;
  if (el('cfgEnProvider')) config.audio_v2.en_provider = el('cfgEnProvider').value;
  if (el('cfgVolcAppId')) config.audio_v2.volcengine_app_id = el('cfgVolcAppId').value.trim();
  if (el('cfgDualMasterDefault')) config.audio_v2.dual_master_default = Boolean(el('cfgDualMasterDefault').checked);
  if (el('cfgDemucsSplitCheck')) config.audio_v2.enable_demucs_stem_split = Boolean(el('cfgDemucsSplitCheck').checked);
  if (el('cfgVolcToken')) config.audio_v2.volcengine_access_token = el('cfgVolcToken').value.trim();
  if (el('cfgMinimaxKey')) config.audio_v2.minimax_api_key = el('cfgMinimaxKey').value.trim();
  if (el('cfgMireloKey')) config.audio_v2.mirelo_api_key = el('cfgMireloKey').value.trim();
  if (el('cfgFalKey')) config.audio_v2.fal_api_key = el('cfgFalKey').value.trim();
  const roleMap = {};
  document.querySelectorAll('[data-el-role]').forEach(inp => {
    const v = inp.value.trim();
    if (v) roleMap[inp.dataset.elRole] = v;
  });
  config.tts.elevenlabs_voice_map = roleMap;
  if (el('cfgEdgeVoice')) config.tts.edge_voice = el('cfgEdgeVoice').value.trim();
  if (el('cfgElevenlabsKey')) config.tts.elevenlabs_api_key = el('cfgElevenlabsKey').value.trim();
  if (el('cfgFishKey')) config.tts.fish_audio_api_key = el('cfgFishKey').value.trim();
  if (el('cfgI2vBase')) config.i2v.i2v_api_base = el('cfgI2vBase').value.trim();
  if (el('cfgI2vModel')) config.i2v.i2v_model = el('cfgI2vModel').value.trim();
  if (el('cfgI2vKey')) config.i2v.i2v_api_key = el('cfgI2vKey').value.trim();
  config.mc_server.default_host = el('cfgMcHost')?.value.trim() || '127.0.0.1';
  config.mc_server.default_port = Number(el('cfgMcPort')?.value) || 25565;
  config.mc_server.window_title = el('cfgMcWindow')?.value.trim() || 'Minecraft';
  const clear_secrets = [
    ['clearLlmKey', 'OPENAI_API_KEY'], ['clearI2vKey', 'I2V_API_KEY'],
    ['clearElevenlabsKey', 'ELEVENLABS_API_KEY'], ['clearFishKey', 'FISH_AUDIO_API_KEY'],
    ['clearVolcKey', 'VOLCENGINE_ACCESS_TOKEN'], ['clearMinimaxKey', 'MINIMAX_API_KEY'],
  ].filter(([id]) => el(id)?.checked).map(([, key]) => key);
  const button = el('saveCfgBtn');
  if (button) {
    button.disabled = true;
    button.textContent = '正在保存…';
  }
  try {
    const result = await api('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config, clear_secrets }),
    });
    currentConfig = result.config;
    secretFlags = result.secrets;
    fillSettings(true);
    toast('设置已保存并写入本机配置');
  } catch (error) {
    showError('cfgError', error.message);
  } finally {
    if (button) {
      button.disabled = false;
      button.textContent = '✓ 保存全部设置';
    }
  }
}

async function initialize() {
  try {
    const [health, settings] = await Promise.all([
      api('/api/health'),
      api('/api/config'),
    ]);
    currentConfig = settings.config;
    secretFlags = settings.secrets;
    fillSettings();
    const runtime = health.runtimes || {};
    const ready = runtime.blender && runtime.ffmpeg;
    const rt = el('runtimeStatus');
    if (rt) {
      rt.title = ready ? 'Blender 5.3 与 FFmpeg 便携运行环境已就绪' : '部分运行组件未就绪';
      rt.textContent = ready ? '渲染环境就绪' : '部分运行组件未就绪';
      rt.classList.add(ready ? 'is-ready' : 'is-error');
    }
  } catch (_) {
    const rt = el('runtimeStatus');
    if (rt) {
      rt.title = '后端连接异常';
      rt.classList.add('is-error');
    }
  }
}

el('openSettingsBtn')?.addEventListener('click', () => {
  if (typeof window.__openDedicatedSettingsPage === 'function') {
    window.__openDedicatedSettingsPage();
  }
});
el('resetCfgDraftBtn')?.addEventListener('click', () => {
  fillSettings(true);
  toast('已恢复为本机已保存的设置');
});
for (const id of [...NON_SECRET_CFG_IDS, ...SECRET_CFG_IDS]) {
  el(id)?.addEventListener('input', saveSettingsDraftToStorage);
  el(id)?.addEventListener('change', saveSettingsDraftToStorage);
}
document.querySelectorAll('.js-toggle-secret').forEach(btn => {
  btn.addEventListener('click', () => {
    const input = el(btn.dataset.target);
    if (!input) return;
    const reveal = input.type === 'password';
    input.type = reveal ? 'text' : 'password';
    btn.textContent = reveal ? '隐藏' : '显示';
  });
});
el('saveCfgBtn')?.addEventListener('click', saveSettings);
initialize();
