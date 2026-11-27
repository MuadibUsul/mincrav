const el = id => document.getElementById(id);
const make = (tag, className = '', value = '') => {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = String(value);
  return node;
};

let currentConfig = null;
let secretFlags = {};
let packs = [];
let selectedPackId = '';
let currentScript = null;
let jobs = [];
let selectedJobId = '';
let activeSocket = null;
let pollTimer = null;
let shownVideoJobId = '';
let toastTimer = null;

const statusNames = {queued:'排队中',audio:'生成配音',rendering:'渲染画面',compositing:'合成视频',completed:'已完成',failed:'失败'};
const engineNames = {blender:'Blender 3D',ai_video:'AI 视频',mc_bot:'MC Bot'};
const cameraNames = {wide:'远景',close_up:'特写',over_shoulder:'肩后',slow_push_in:'缓慢推进',shake:'手持晃动'};

function stageText(job) {
  if (job.status === 'queued') return '正在等待前面的任务完成。';
  if (job.status === 'audio') return '正在生成配音、口型与字幕。';
  if (job.status === 'completed') return '视频制作完成，可以预览和下载。';
  if (job.status === 'failed') return '制作失败，请查看下方原因。';
  if (job.status === 'compositing') return '正在合成画面、音频与字幕。';
  const match = /Shot (\d+)\/(\d+)/.exec(job.stage_message || '');
  if (match) return `正在渲染第 ${match[1]} / ${match[2]} 个镜头。`;
  return job.stage_message || '正在准备制作。';
}

function showError(id, message) {
  const target = el(id);
  target.textContent = message;
  target.hidden = !message;
}

function toast(message) {
  const target = el('toast');
  target.textContent = message;
  target.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => target.hidden = true, 2800);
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

function setStep(step) {
  if (step === 'storyboard' && !currentScript) {
    toast('请先生成分镜');
    return;
  }
  for (const name of ['brief','storyboard','render']) {
    el(`stage${name[0].toUpperCase()}${name.slice(1)}`).hidden = name !== step;
  }
  const order = ['brief','storyboard','render'];
  document.body.classList.toggle('is-working',step !== 'brief');
  document.querySelectorAll('.step').forEach(button => {
    const index = order.indexOf(button.dataset.step);
    button.classList.toggle('is-active',button.dataset.step === step);
    button.classList.toggle('is-done',index < order.indexOf(step));
    button.setAttribute('aria-current',button.dataset.step === step ? 'step' : 'false');
  });
  window.scrollTo({top:0,behavior:'instant'});
}

function applyPack(packId) {
  const pack = packs.find(item => item.manifest.pack_id === packId);
  if (!pack) return;
  selectedPackId = packId;
  document.querySelectorAll('.pack-card').forEach(card => {
    const active = card.dataset.packId === packId;
    card.classList.toggle('is-selected',active);
    card.setAttribute('aria-pressed',String(active));
  });
  const scenes = pack.assets.scenes?.length ? pack.assets.scenes : [pack.manifest.default_scene];
  el('sceneSelect').replaceChildren(...scenes.map(scene => new Option(scene,scene)));
}

function renderPacks() {
  el('packCountLabel').textContent = `${packs.length} 个素材包`;
  const cards = packs.map(pack => {
    const card = make('button','pack-card');
    card.type = 'button';
    card.dataset.packId = pack.manifest.pack_id;
    card.append(make('span','pack-glyph'),make('strong','',pack.manifest.name),make('small','',pack.manifest.category || '视觉素材包'));
    card.addEventListener('click',() => applyPack(pack.manifest.pack_id));
    return card;
  });
  el('packGrid').replaceChildren(...cards);
  if (cards.length) applyPack(packs.some(pack => pack.manifest.pack_id === selectedPackId) ? selectedPackId : (packs.find(pack => pack.manifest.pack_id === 'minecraft_voxel') || packs[0]).manifest.pack_id);
}

function persistDraft() {
  try { localStorage.setItem('mc-autostudio-draft',JSON.stringify(currentScript)); } catch (_) {}
}

function syncScript() {
  if (!currentScript) return;
  el('scriptEditor').value = JSON.stringify(currentScript,null,2);
  persistDraft();
  renderStoryboard();
  renderTimeline();
}

function renderTimeline() {
  const shots = Array.isArray(currentScript?.shots) ? currentScript.shots : [];
  const total = shots.reduce((sum,shot) => sum + Number(shot.duration_sec || 0),0);
  el('scriptMeta').textContent = `${shots.length} 个镜头 · 约 ${total.toFixed(1)} 秒 · ${currentScript?.title || '未命名故事'}`;
  el('timelineBar').replaceChildren(...shots.map((shot,index) => {
    const row = make('div',`timeline-shot ${['blender','ai_video','mc_bot'].includes(shot.engine) ? shot.engine : 'blender'}`);
    row.append(make('span','',`${String(index+1).padStart(2,'0')}  ${engineNames[shot.engine] || shot.engine}`),make('strong','',`${shot.duration_sec}s`));
    return row;
  }));
}

function optionSelect(options, value) {
  const select = make('select');
  for (const [key,label] of Object.entries(options)) select.add(new Option(label,key));
  select.value = value;
  return select;
}

function field(labelText, control, extraClass = '') {
  const wrapper = make('div',extraClass);
  const label = make('label','',labelText);
  const id = `shot-field-${Math.random().toString(36).slice(2)}`;
  control.id = id;
  label.htmlFor = id;
  wrapper.append(label,control);
  return wrapper;
}

function renderStoryboard() {
  const shots = Array.isArray(currentScript?.shots) ? currentScript.shots : [];
  const cards = shots.map((shot,index) => {
    const card = make('article','shot-card');
    const head = make('div','shot-head');
    const title = make('div','shot-title');
    title.append(make('span','shot-index',String(index+1).padStart(2,'0')),make('strong','',shot.dialogue?.character || shot.actors?.[0]?.name || '无对白'));
    const duration = make('span','shot-duration',`${shot.duration_sec}s`);
    const remove = make('button','shot-remove','删除');
    remove.type = 'button';
    remove.disabled = shots.length < 2;
    remove.setAttribute('aria-label',`删除第 ${index+1} 个镜头`);
    remove.addEventListener('click',() => {
      currentScript.shots.splice(index,1);
      currentScript.shots.forEach((item,i) => item.shot_id = i+1);
      syncScript();
    });
    head.append(title,duration,remove);

    const fields = make('div','shot-fields');
    const engine = optionSelect(engineNames,shot.engine || 'blender');
    engine.addEventListener('change',() => {
      shot.engine = engine.value;
      if (engine.value === 'ai_video' && !shot.ai_config) shot.ai_config = {
        image_prompt:`Cinematic 3D still of ${currentScript.title}, shot ${shot.shot_id}`,
        motion_prompt:'smooth slow camera push-in',mode:'ken_burns_static',disable_native_audio:true
      };
      if (engine.value === 'mc_bot' && !shot.mc_bot_config) shot.mc_bot_config = {
        server_host:currentConfig?.mc_server?.default_host || '127.0.0.1',
        server_port:Number(currentConfig?.mc_server?.default_port || 25565),
        capture_mode:'mock',bot_actions:[{bot:shot.actors?.[0]?.name || 'Steve',cmd:'walk_to',pos:[10,64,5]}]
      };
      syncScript();
    });
    const camera = optionSelect(cameraNames,shot.camera?.preset || 'wide');
    camera.addEventListener('change',() => { shot.camera.preset = camera.value; persistDraft(); el('scriptEditor').value = JSON.stringify(currentScript,null,2); });
    const dialogue = make('input');
    dialogue.type = 'text';
    dialogue.value = shot.dialogue?.text || '';
    dialogue.placeholder = '这个镜头没有对白';
    dialogue.addEventListener('change',() => {
      const value = dialogue.value.trim();
      shot.dialogue = value ? {...(shot.dialogue || {character:shot.actors?.[0]?.name || 'Steve',emotion:'neutral'}),text:value} : null;
      syncScript();
    });
    fields.append(field('画面引擎',engine),field('镜头方式',camera),field('对白',dialogue,'shot-dialogue'));
    const actors = make('div','actor-list');
    for (const actor of (Array.isArray(shot.actors) ? shot.actors : [])) actors.append(make('span','actor-chip',`${actor.name} · ${actor.action}`));
    card.append(head,fields,actors);
    return card;
  });
  el('storyboardView').replaceChildren(...cards);
}

function applyJson() {
  try {
    const parsed = JSON.parse(el('scriptEditor').value);
    if (!Array.isArray(parsed.shots) || !parsed.shots.length) throw new Error('至少需要一个镜头');
    currentScript = parsed;
    showError('scriptError','');
    syncScript();
    return true;
  } catch (error) {
    showError('scriptError',`JSON 无法应用：${error.message}`);
    return false;
  }
}

function setEditorMode(mode) {
  if (mode === 'visual' && !el('jsonView').hidden && !applyJson()) return;
  el('storyboardView').hidden = mode !== 'visual';
  el('jsonView').hidden = mode !== 'json';
  el('addShotBtn').hidden = mode === 'json';
  el('formatJsonBtn').hidden = mode !== 'json';
  el('tabStoryboard').classList.toggle('is-active',mode === 'visual');
  el('tabJson').classList.toggle('is-active',mode === 'json');
  el('tabStoryboard').setAttribute('aria-selected',String(mode === 'visual'));
  el('tabJson').setAttribute('aria-selected',String(mode === 'json'));
}

async function generateScript() {
  const idea = el('ideaInput').value.trim();
  if (idea.length < 3) return showError('briefError','请先写下至少 3 个字的故事想法。');
  showError('briefError','');
  const button = el('generateBtn');
  button.disabled = true;
  button.textContent = '正在生成分镜…';
  try {
    const [width,height] = el('resolutionSelect').value.split('x').map(Number);
    const result = await api('/api/director/generate',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({idea,asset_pack:selectedPackId,render_preset:el('presetSelect').value,resolution:[width,height],scene_asset:el('sceneSelect').value})
    });
    currentScript = result.script;
    syncScript();
    setEditorMode('visual');
    setStep('storyboard');
    toast(result.used_llm ? '模型分镜已生成' : '离线分镜已生成');
  } catch (error) {
    showError('briefError',error.message);
  } finally {
    button.disabled = false;
    button.textContent = '生成分镜';
  }
}

function clearConnection() {
  if (activeSocket) { activeSocket.onclose = null; activeSocket.close(); activeSocket = null; }
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

function updateJob(job) {
  if (job.job_id !== selectedJobId) return;
  const done = job.status === 'completed' || job.status === 'failed';
  const percent = Math.max(0,Math.min(100,Number(job.progress) || 0));
  const status = el('jobStatus');
  status.textContent = statusNames[job.status] || job.status || '暂无任务';
  status.classList.toggle('failed',job.status === 'failed');
  el('jobPercent').textContent = `${Math.round(percent)}%`;
  el('jobProgressBar').style.width = `${percent}%`;
  el('jobProgressBar').parentElement.setAttribute('aria-valuenow',String(Math.round(percent)));
  el('jobStageMsg').textContent = stageText(job);
  showError('renderError',job.status === 'failed' ? (job.error || '制作失败') : '');
  const preview = el('videoPreview');
  const completed = job.status === 'completed' && Boolean(job.output_url);
  if (completed && shownVideoJobId !== job.job_id) {
    preview.src = job.output_url;
    shownVideoJobId = job.job_id;
  }
  preview.hidden = !completed;
  el('videoEmpty').hidden = completed;
  el('downloadLink').hidden = !completed;
  if (completed) el('downloadLink').href = job.output_url;
  if (done) clearConnection();
}

function renderJobs() {
  const list = el('jobsList');
  if (!jobs.length) {
    list.replaceChildren(make('p','empty-jobs','还没有制作记录。生成分镜后即可开始第一支视频。'));
    return;
  }
  list.replaceChildren(...jobs.map(job => {
    const row = make('button','job-row');
    row.type = 'button';
    row.classList.toggle('is-selected',job.job_id === selectedJobId);
    const info = make('span');
    info.append(make('span','job-row-title',job.title),make('span','job-row-meta',job.job_id));
    row.append(info,make('span','job-row-status',statusNames[job.status] || job.status));
    row.addEventListener('click',() => selectJob(job.job_id));
    return row;
  }));
}

async function loadJobs() {
  try {
    jobs = await api('/api/jobs');
    renderJobs();
    if (!selectedJobId && jobs.length) await selectJob(jobs[0].job_id);
  } catch (error) {
    showError('renderError',error.message);
  }
}

async function selectJob(jobId) {
  clearConnection();
  selectedJobId = jobId;
  renderJobs();
  try {
    const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
    updateJob(job);
    if (!['completed','failed'].includes(job.status)) connectJob(jobId);
  } catch (error) {
    showError('renderError',error.message);
  }
}

function connectJob(jobId) {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(`${protocol}//${location.host}/ws/jobs/${encodeURIComponent(jobId)}`);
  activeSocket = socket;
  socket.onmessage = event => {
    try {
      const job = JSON.parse(event.data);
      updateJob(job);
      if (['completed','failed'].includes(job.status)) loadJobs();
    } catch (_) {}
  };
  socket.onclose = () => {
    if (selectedJobId !== jobId || pollTimer) return;
    pollTimer = setInterval(async () => {
      try {
        const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
        updateJob(job);
        if (['completed','failed'].includes(job.status)) loadJobs();
      } catch (_) {}
    },2500);
  };
  socket.onerror = () => socket.close();
}

async function startRender() {
  if (!currentScript) return;
  if (!el('jsonView').hidden && !applyJson()) return;
  showError('scriptError','');
  const button = el('renderBtn');
  button.disabled = true;
  button.textContent = '正在提交…';
  try {
    const job = await api('/api/jobs',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({script:currentScript})
    });
    selectedJobId = job.job_id;
    shownVideoJobId = '';
    updateJob(job);
    setStep('render');
    connectJob(job.job_id);
    loadJobs();
    toast('任务已加入制作队列');
  } catch (error) {
    showError('scriptError',error.message);
  } finally {
    button.disabled = false;
    button.textContent = '开始制作视频';
  }
}

const SETTINGS_DRAFT_KEY = 'vas_settings_draft_v2';
const SETTINGS_SECRET_SESSION_KEY = 'vas_settings_secret_draft_v2';
const NON_SECRET_CFG_IDS = ['cfgBaseUrl','cfgModel','cfgTtsProvider','cfgZhProvider','cfgEnProvider','cfgVolcAppId','cfgElevenlabsModel','cfgEdgeVoice','cfgI2vBase','cfgI2vModel','cfgMcHost','cfgMcPort','cfgMcWindow'];
const SECRET_CFG_IDS = ['cfgApiKey','cfgI2vKey','cfgElevenlabsKey','cfgFishKey','cfgVolcToken','cfgMinimaxKey','cfgMireloKey','cfgFalKey'];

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
  for (const [name,id] of [
    ['OPENAI_API_KEY','llmKeyStatus'],
    ['I2V_API_KEY','i2vKeyStatus'],
    ['ELEVENLABS_API_KEY','elevenlabsKeyStatus'],
    ['FISH_AUDIO_API_KEY','fishKeyStatus'],
    ['VOLCENGINE_ACCESS_TOKEN','volcKeyStatus'],
    ['MINIMAX_API_KEY','minimaxKeyStatus'],
    ['MIRELO_API_KEY','mireloKeyStatus'],
    ['FAL_API_KEY','falKeyStatus'],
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
  if (el('directorModeBadge')) {
    el('directorModeBadge').textContent = secretFlags.OPENAI_API_KEY ? '将使用已配置的模型生成分镜。' : '未设置模型密钥时，会使用离线模板生成分镜。';
  }
}

function fillSettings(discardDraft = false) {
  if (!currentConfig) return;
  el('cfgBaseUrl').value = currentConfig.llm.base_url || '';
  el('cfgModel').value = currentConfig.llm.model || '';
  el('cfgTtsProvider').value = currentConfig.tts.provider || 'edge_tts';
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
  el('cfgEdgeVoice').value = currentConfig.tts.edge_voice || '';
  el('cfgI2vBase').value = currentConfig.i2v.i2v_api_base || '';
  el('cfgI2vModel').value = currentConfig.i2v.i2v_model || '';
  el('cfgMcHost').value = currentConfig.mc_server.default_host || '';
  el('cfgMcPort').value = currentConfig.mc_server.default_port || 25565;
  el('cfgMcWindow').value = currentConfig.mc_server.window_title || '';
  for (const id of SECRET_CFG_IDS) if (el(id)) el(id).value = '';
  for (const id of ['clearLlmKey','clearI2vKey','clearElevenlabsKey','clearFishKey','clearVolcKey','clearMinimaxKey']) {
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
  showError('cfgError','');
  const config = structuredClone(currentConfig);
  config.render_preset = el('presetSelect').value;
  config.llm.base_url = el('cfgBaseUrl').value.trim();
  config.llm.model = el('cfgModel').value.trim();
  config.llm.api_key = el('cfgApiKey').value.trim();
  config.tts.provider = el('cfgTtsProvider').value;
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
  config.tts.edge_voice = el('cfgEdgeVoice').value.trim();
  config.tts.elevenlabs_api_key = el('cfgElevenlabsKey').value.trim();
  config.tts.fish_audio_api_key = el('cfgFishKey').value.trim();
  config.i2v.i2v_api_base = el('cfgI2vBase').value.trim();
  config.i2v.i2v_model = el('cfgI2vModel').value.trim();
  config.i2v.i2v_api_key = el('cfgI2vKey').value.trim();
  config.mc_server.default_host = el('cfgMcHost').value.trim() || '127.0.0.1';
  config.mc_server.default_port = Number(el('cfgMcPort').value) || 25565;
  config.mc_server.window_title = el('cfgMcWindow').value.trim() || 'Minecraft';
  const clear_secrets = [
    ['clearLlmKey','OPENAI_API_KEY'],['clearI2vKey','I2V_API_KEY'],
    ['clearElevenlabsKey','ELEVENLABS_API_KEY'],['clearFishKey','FISH_AUDIO_API_KEY'],
    ['clearVolcKey','VOLCENGINE_ACCESS_TOKEN'],['clearMinimaxKey','MINIMAX_API_KEY'],
  ].filter(([id]) => el(id)?.checked).map(([,key]) => key);
  const button = el('saveCfgBtn');
  button.disabled = true;
  button.textContent = '正在保存…';
  try {
    const result = await api('/api/config',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({config,clear_secrets})
    });
    currentConfig = result.config;
    secretFlags = result.secrets;
    fillSettings(true);
    toast('设置已保存并写入本机配置');
  } catch (error) {
    showError('cfgError',error.message);
  } finally {
    button.disabled = false;
    button.textContent = '✓ 保存全部设置';
  }
}

async function initialize() {
  try {
    const [health,packData,settings] = await Promise.all([
      api('/api/health'),api('/api/packs'),api('/api/config')
    ]);
    packs = packData;
    currentConfig = settings.config;
    secretFlags = settings.secrets;
    renderPacks();
    fillSettings();
    el('presetSelect').value = currentConfig.render_preset;
    const runtime = health.runtimes || {};
    const ready = runtime.blender && runtime.ffmpeg;
    el('runtimeStatus').textContent = ready ? '渲染环境就绪' : '部分运行组件未就绪';
    el('runtimeStatus').classList.add(ready ? 'is-ready' : 'is-error');
    try {
      const draft = JSON.parse(localStorage.getItem('mc-autostudio-draft'));
      if (draft?.shots?.length) { currentScript = draft; syncScript(); toast('已恢复上次编辑的分镜'); }
    } catch (_) {}
  } catch (error) {
    el('runtimeStatus').textContent = '连接失败';
    el('runtimeStatus').classList.add('is-error');
    showError('briefError',`无法加载工作台：${error.message}`);
  }
  await loadJobs();
}

document.querySelectorAll('.step').forEach(button => button.addEventListener('click',() => setStep(button.dataset.step)));
el('sampleIdeaBtn').addEventListener('click',() => { el('ideaInput').value = '史蒂夫在暴风雨中的村庄发现一扇神秘传送门，僵尸突然逼近，他必须在闪电落下前逃进下界。'; el('ideaInput').focus(); });
el('generateBtn').addEventListener('click',generateScript);
el('tabStoryboard').addEventListener('click',() => setEditorMode('visual'));
el('tabJson').addEventListener('click',() => setEditorMode('json'));
el('formatJsonBtn').addEventListener('click',applyJson);
el('addShotBtn').addEventListener('click',() => {
  if (!currentScript?.shots?.length) return;
  const last = currentScript.shots.at(-1);
  const next = structuredClone(last);
  next.shot_id = last.shot_id + 1;
  next.dialogue = null;
  currentScript.shots.push(next);
  syncScript();
});
el('renderBtn').addEventListener('click',startRender);
el('renderAgainBtn').addEventListener('click',() => setStep('storyboard'));
el('refreshJobsBtn').addEventListener('click',loadJobs);
el('openSettingsBtn').addEventListener('click',() => {
  if (typeof window.__openDedicatedSettingsPage === 'function') {
    window.__openDedicatedSettingsPage();
  }
});
el('resetCfgDraftBtn')?.addEventListener('click',() => {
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
el('saveCfgBtn').addEventListener('click',saveSettings);
initialize();
