/* AI-Native Voxel Animation Studio v1 Cinema Workbench */
(() => {
  const q = id => document.getElementById(id);

  let v1Projects = [];
  let activeProject = null;
  let activeVsdl = null;
  let activeForecast = {};
  let activeSceneFilter = 'ALL';
  let activeJobTimer = null;
  let activeMasterLang = 'zh';

  const PRESETS = {
    boss_cat_2d: {
      title: '橘猫老大的午后廊台 · 2.5D 水彩短片',
      prompt: '阳光明媚的吉卜力水彩木廊台上，胖橘猫老大叉腰训话质问谁没带烤鱼，随后亮出铁爪挥击，看到美味烤鱼后瞬间眼冒爱心大快朵颐。',
      duration: '240',
      char: 'boss_orange_cat',
      env: 'ghibli_veranda_stage',
    },
    shonen_duel_2d: {
      title: '疾风一闪 · 三渲二剑戟对决',
      prompt: '暮色竹林神社前落叶静止，少年剑客影刃按刀蓄势，眼神特写微凝后化作残影疾冲拔刀一闪，收刀入鞘。',
      duration: '240',
      char: 'shonen_swordsman_vrm',
      env: 'anime_shrine_forest_01',
    },
    red_door: {
      title: 'The Red Door (红门)',
      prompt: '雨夜森林与木屋，镜头推近；小探险家走向木屋停步回头，随后看到门缝渗出红光，犹豫伸手推开红门，红光暴涨切黑。',
      duration: '720',
      char: 'boy_explorer_001',
      env: 'cabin_wood_001',
    },
    snow: {
      title: '暴风雪哨所 · Winter Watch',
      prompt: '鹅毛大雪笼罩高山哨所，森林游侠顶风走向温暖门廊，回头望向迷雾后推门进入木屋。',
      duration: '360',
      char: 'ranger_002',
      env: 'snowy_outpost_008',
    },
    library: {
      title: '奥术藏书阁 · Arcane Sanctum',
      prompt: '静谧藏书阁内烛火摇曳，奥术学者缓步走向古籍书桌，凝视发光秘典后伸手翻阅。',
      duration: '360',
      char: 'mage_scholar_003',
      env: 'library_sanctum_010',
    },
  };

  const STATE_LABELS = {
    CREATED: '已创建',
    PLANNING: 'Agent 编排中',
    COMPILING: '已编译就绪',
    PREVIEW_RENDERING: '预览渲染中',
    REVIEW: '待审片',
    REVISION_REQUESTED: '定点修订',
    FINAL_RENDERING: '终渲制作中',
    COMPLETED: '已成片就绪',
    BLOCKED: '需人工介入',
    FAILED: '渲染异常',
  };

  function esc(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function v1Api(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const d = data.detail;
      const msg = typeof d === 'object' ? (d.message || JSON.stringify(d)) : (d || `请求异常 (${resp.status})`);
      throw new Error(msg);
    }
    return data;
  }

  function notify(msg) {
    const t = q('toast');
    if (!t) return;
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(notify._timer);
    notify._timer = setTimeout(() => { t.hidden = true; }, 3200);
  }

  let previousViewBeforeSettings = { tab: 'project' };
  let currentV1Tab = 'project';
  let currentDeckView = 'script';
  let hasInitialAgentSynced = false;

  function syncBodyScrollClass() {
    const shouldScroll = currentV1Tab !== 'project';
    document.body.classList.toggle('is-scrollable-pane', shouldScroll);
  }

  function switchV1Subtab(tab) {
    if (tab === 'telemetry') tab = 'settings';
    if (tab !== 'settings') {
      previousViewBeforeSettings = { tab };
    }
    currentV1Tab = tab;
    for (const key of ['hub', 'project', 'casting', 'assets', 'settings']) {
      const pane = q(`vasPane_${key}`);
      const btn = q(`vasTab_${key}`);
      if (pane) pane.hidden = key !== tab;
      if (btn) btn.classList.toggle('is-active', key === tab);
    }
    syncBodyScrollClass();
    if (tab === 'hub') window.VASHubLibrary?.loadProjectsHub?.();
    if (tab === 'casting') window.VASHubLibrary?.loadVoiceCastingBoard?.();
    if (tab === 'assets') {
      loadAssetBrowser();
      window.VASHubLibrary?.loadUniversalAudioLibrary?.();
      window.VASHubLibrary?.load2DSourceArtLibrary?.();
    }
    if (tab === 'settings') loadTelemetry();
    if (tab === 'project' && currentDeckView === 'canvas' && window.VASInfiniteCanvas) {
      setTimeout(() => window.VASInfiniteCanvas.fitToScreen(), 40);
    }
  }

  window.__openDedicatedSettingsPage = () => {
    switchV1Subtab('settings');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  function setDeckView(view) {
    currentDeckView = view;
    const isScript = view === 'script';
    const isCanvas = view === 'canvas';
    const isTable = view === 'table';
    const isCards = view === 'cards';
    const isYaml = view === 'yaml';
    if (q('vasScriptDeck')) q('vasScriptDeck').hidden = !isScript;
    if (q('vasCanvasDeck')) q('vasCanvasDeck').hidden = !isCanvas;
    if (q('vasTableDeck')) q('vasTableDeck').hidden = !isTable;
    if (q('vasCardsDeck')) q('vasCardsDeck').hidden = !isCards;
    if (q('vasYamlDeck')) q('vasYamlDeck').hidden = !isYaml;
    q('vasViewScriptBtn')?.classList.toggle('is-active', isScript);
    q('vasViewCanvasBtn')?.classList.toggle('is-active', isCanvas);
    q('vasViewTableBtn')?.classList.toggle('is-active', isTable);
    q('vasViewYamlBtn')?.classList.toggle('is-active', isYaml);
    if (isScript) {
      renderLaperScriptFlow();
    } else if (isCanvas && window.VASInfiniteCanvas && activeProject) {
      window.VASInfiniteCanvas.loadProject(activeProject.project_id).then(() => {
        if (activeSceneFilter && activeSceneFilter !== 'ALL') {
          window.VASInfiniteCanvas.focusSceneLane(activeSceneFilter);
        }
      });
    } else if (isTable) {
      renderLaperTable();
    }
  }

  async function syncAgentDiskProjects(showNotice = true) {
    try {
      const res = await v1Api('/v1/agent/sync-disk', { method: 'POST' });
      if (showNotice) {
        notify(`已同步磁盘工程 ${res.synced_count || 0} 个（Codex / Claude / Antigravity / CLI 共享可见）`);
      }
      await refreshV1All();
    } catch (err) {
      if (showNotice) notify(`磁盘同步失败：${err.message}`);
    }
  }

  async function refreshV1All() {
    try {
      if (!hasInitialAgentSynced) {
        hasInitialAgentSynced = true;
        try { await v1Api('/v1/agent/sync-disk', { method: 'POST' }); } catch (_) { /* ignore */ }
      }
      const res = await v1Api('/v1/projects');
      v1Projects = res.items || [];
      renderProjectSelect();
      const urlPid = new URLSearchParams(window.location.search).get('project');
      if (!activeProject && v1Projects.length) {
        const preferred =
          (urlPid && v1Projects.find(p => p.project_id === urlPid)) ||
          v1Projects.find(p => p.project_id === 'legend_of_herobrine_90s') ||
          v1Projects.find(p => p.project_id === 'the_red_door_30s') ||
          v1Projects[0];
        await selectProject(preferred.project_id);
      } else if (activeProject) {
        await selectProject(activeProject.project_id);
      } else {
        renderEmptyProjectState();
      }
    } catch (err) {
      notify(`加载工程列表失败：${err.message}`);
    }
  }

  function renderProjectSelect() {
    const sel = q('vasProjectSelect');
    if (!v1Projects.length) {
      sel.innerHTML = '<option value="">尚未创建工程</option>';
      return;
    }
    sel.innerHTML = v1Projects.map(p => {
      const st = STATE_LABELS[p.state] || p.state;
      const selected = activeProject?.project_id === p.project_id ? 'selected' : '';
      return `<option value="${esc(p.project_id)}" ${selected}>${esc(p.title)} · ${esc(st)} (Rev ${p.current_revision})</option>`;
    }).join('');
  }

  function renderEmptyProjectState() {
    q('vasStateBadge').textContent = '待新建';
    q('vasDeckSummary').textContent = '分镜轨道与定点审片';
    q('vasShotsGrid').innerHTML = `
      <div class="vas-empty-card">
        <strong>尚未生成分镜轨道</strong>
        <p>填写上方故事构思并点击「✦ 7-Agent 生成分镜」，系统将自动完成编剧、分镜、场景锚点匹配与 VSDL 编译。</p>
      </div>`;
    q('vasRevisionsList').innerHTML = '<p class="muted"><small>创建工程后将在此记录每次修订与缓存命中情况。</small></p>';
  }

  async function selectProject(projectId) {
    if (!projectId) return;
    activeProject = await v1Api(`/v1/projects/${encodeURIComponent(projectId)}`);
    renderProjectSelect();
    const stText = STATE_LABELS[activeProject.state] || activeProject.state;
    q('vasStateBadge').textContent = `${stText} · Rev ${activeProject.current_revision}`;
    q('vasCreateNewCheck').checked = false;

    if (activeProject.brief) {
      q('vasTitleInput').value = activeProject.brief.title || activeProject.title;
      q('vasPromptInput').value = activeProject.brief.prompt || '';
      q('vasDurationSelect').value = String(activeProject.brief.duration_frames || 720);
      if (activeProject.brief.preferred_character) q('vasCharSelect').value = activeProject.brief.preferred_character;
      if (activeProject.brief.preferred_environment) q('vasEnvSelect').value = activeProject.brief.preferred_environment;
    }

    if (activeProject.vsdl_yaml) {
      const vData = await v1Api(`/v1/projects/${encodeURIComponent(projectId)}/vsdl`);
      activeVsdl = vData.vsdl;
      q('vasYamlEditor').value = vData.vsdl_yaml;
      const fps = activeVsdl.film?.fps || 24;
      const resArr = activeVsdl.film?.resolution || [1080, 1920];
      const durSec = ((activeVsdl.film?.duration_frames || 0) / fps).toFixed(1);
      q('vasResolutionTag').textContent = `${resArr[0]}×${resArr[1]} · ${fps} FPS · ${durSec}s`;

      try {
        const comp = await v1Api(`/v1/projects/${encodeURIComponent(projectId)}/compile`, { method: 'POST' });
        activeForecast = comp.cache_forecast || {};
      } catch (_) {
        activeForecast = {};
      }
      renderV1Shots();
      if (window.VASInfiniteCanvas) {
        await window.VASInfiniteCanvas.loadProject(projectId);
      }
      renderSceneOutline();
      renderLaperScriptFlow();
      renderLaperTable();
      renderTimelineStrip();
    } else {
      activeVsdl = null;
      q('vasYamlEditor').value = '';
      renderEmptyProjectState();
      renderSceneOutline();
      renderLaperScriptFlow();
      renderLaperTable();
      renderTimelineStrip();
    }

    await loadRevisions(projectId);
    updateMediaPlayers();
    updateSmartTopbarActions();
  }

  function updateSmartTopbarActions() {
    const monBtn = q('vasToggleMonitorBtn');
    const renBtn = q('vasOpenRenderMenuBtn');
    if (!activeProject) return;
    const hasMedia = Boolean(
      activeProject.has_film_mp4 || activeProject.has_preview_mp4 ||
      activeProject.has_film_zh_mp4 || activeProject.has_preview_zh_mp4
    );
    if (monBtn) {
      monBtn.textContent = hasMedia ? '▶ 播放成片' : '▶ 监视器';
    }
    if (renBtn && activeVsdl?.shots?.length) {
      const total = activeVsdl.shots.length;
      const hits = activeVsdl.shots.filter(s => activeForecast[s.id] === 'CACHE_HIT').length;
      const dirty = total - hits;
      if (hasMedia && dirty === 0) {
        renBtn.textContent = '✦ 导出与重混 ▾';
      } else if (hasMedia && dirty > 0) {
        renBtn.textContent = `✦ 增量更新 (${dirty}镜) ▾`;
      } else {
        renBtn.textContent = '✦ 渲染与导出 ▾';
      }
    }
  }

  function renderSceneOutline() {
    const titleEl = q('lpProjectTitleLbl');
    const castEl = q('lpCastStrip');
    const cacheEl = q('lpShotCacheSummary');
    const listEl = q('lpSceneOutlineList');
    if (!listEl) return;

    if (!activeProject || !activeVsdl || !Array.isArray(activeVsdl.shots) || !activeVsdl.shots.length) {
      if (titleEl) titleEl.textContent = activeProject?.title || '未创建影片';
      if (castEl) castEl.innerHTML = '';
      if (cacheEl) cacheEl.textContent = '0 镜';
      listEl.innerHTML = '<div class="muted" style="padding:.6rem;font-size:.76rem">点击顶部「＋ 新建影片」开始创作</div>';
      return;
    }

    const fps = activeVsdl.film?.fps || 24;
    const totalDur = ((activeVsdl.film?.duration_frames || 0) / fps).toFixed(0);
    if (titleEl) titleEl.textContent = activeProject.title || activeVsdl.film?.title || activeProject.project_id;

    // Collect distinct speakers + character/environment assets for consistency anchor strip
    const speakers = [];
    activeVsdl.shots.forEach(s => {
      const sp = s.dialogue?.speaker?.trim();
      if (sp && !speakers.includes(sp)) speakers.push(sp);
    });
    const charAssets = (activeVsdl.assets || []).filter(a => a.type === 'character');
    const envAssets = (activeVsdl.assets || []).filter(a => a.type === 'environment');
    if (castEl) {
      const pills = [];
      if (speakers.length) {
        speakers.slice(0, 4).forEach(sp => pills.push(`<span class="lp-entity-chip is-cast" title="已锁定角色声纹">🎙 ${esc(sp)}</span>`));
      } else {
        charAssets.slice(0, 3).forEach(c => pills.push(`<span class="lp-entity-chip is-cast">🎭 ${esc(c.id)}</span>`));
      }
      if (envAssets.length) {
        pills.push(`<span class="lp-entity-chip is-env" title="主舞台场景">🌲 ${esc(envAssets[0].id)}</span>`);
      }
      castEl.innerHTML = pills.join('');
    }

    const hitCount = activeVsdl.shots.filter(s => activeForecast[s.id] === 'CACHE_HIT').length;
    if (cacheEl) cacheEl.textContent = `${activeVsdl.shots.length} 镜 · ${totalDur}s`;

    // Build ordered scene buckets from `activeVsdl.scenes` or `shot.scene_id`
    const sceneMap = new Map();
    (activeVsdl.scenes || []).forEach(sc => {
      sceneMap.set(sc.scene_id, { scene_id: sc.scene_id, title: sc.title || sc.scene_id, summary: sc.summary || '', shots: [] });
    });
    activeVsdl.shots.forEach(s => {
      const sid = s.scene_id || 'scene_01';
      if (!sceneMap.has(sid)) {
        sceneMap.set(sid, { scene_id: sid, title: sid, summary: '', shots: [] });
      }
      sceneMap.get(sid).shots.push(s);
    });
    const scenes = [...sceneMap.values()].filter(sc => sc.shots.length > 0);
    if (activeSceneFilter !== 'ALL' && !scenes.some(sc => sc.scene_id === activeSceneFilter)) {
      activeSceneFilter = 'ALL';
    }

    const itemsHtml = [
      `<button type="button" class="lp-scene-item ${activeSceneFilter === 'ALL' ? 'is-active' : ''}" data-sc="ALL">
        <span class="lp-sc-idx">ALL</span>
        <span class="lp-sc-name">全部场次总览</span>
        <span class="lp-sc-cnt">${activeVsdl.shots.length}镜</span>
      </button>`,
      ...scenes.map((sc, idx) => {
        const scDur = sc.shots.reduce((acc, s) => acc + ((s.range[1] - s.range[0]) / fps), 0).toFixed(0);
        const cleanTitle = sc.title.replace(/^第[一二三四五六七八九十\d]+[场幕][\s·：:]*/g, '');
        return `
          <button type="button" class="lp-scene-item ${activeSceneFilter === sc.scene_id ? 'is-active' : ''}" data-sc="${esc(sc.scene_id)}" title="${esc(sc.title)}">
            <span class="lp-sc-idx">${String(idx + 1).padStart(2, '0')}</span>
            <span class="lp-sc-name">${esc(cleanTitle || sc.title)}</span>
            <span class="lp-sc-cnt">${sc.shots.length}镜 · ${scDur}s</span>
          </button>
        `;
      }),
    ];
    listEl.innerHTML = itemsHtml.join('');

    listEl.querySelectorAll('[data-sc]').forEach(btn => {
      btn.addEventListener('click', () => {
        const sid = btn.dataset.sc;
        activeSceneFilter = sid;
        listEl.querySelectorAll('.lp-scene-item').forEach(b => b.classList.toggle('is-active', b.dataset.sc === sid));
        if (currentDeckView === 'script') {
          if (sid === 'ALL') {
            q('vasScriptDeck')?.scrollTo({ top: 0, behavior: 'smooth' });
          } else {
            document.getElementById(`lpSceneSec_${sid}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
          document.querySelectorAll('.lp-scene-block').forEach(sec => {
            sec.classList.toggle('is-focused-scene', sid !== 'ALL' && sec.dataset.sceneId === sid);
          });
        } else if (currentDeckView === 'canvas') {
          window.VASInfiniteCanvas?.focusSceneLane(sid);
        } else if (currentDeckView === 'table') {
          renderLaperTable();
        }
      });
    });
  }

  function renderLaperScriptFlow() {
    const wrap = q('lpScriptFlowWrap');
    if (!wrap) return;
    if (!activeProject || !activeVsdl || !Array.isArray(activeVsdl.shots) || !activeVsdl.shots.length) {
      wrap.innerHTML = `
        <div class="lp-empty-hero">
          <h3>从一段故事构想开始创作</h3>
          <p class="muted">系统会自动将剧本拆解为场次与关键分镜，锁定角色模型与豆包 3.0 声纹。</p>
          <button type="button" class="button button-primary" id="lpEmptyNewFilmBtn">＋ 创建第一支影片</button>
        </div>
      `;
      q('lpEmptyNewFilmBtn')?.addEventListener('click', () => openBriefDialog(true));
      return;
    }

    const fps = activeVsdl.film?.fps || 24;
    const totalSec = ((activeVsdl.film?.duration_frames || 0) / fps).toFixed(1);
    const graphNodes = window.VASInfiniteCanvas?.getGraph()?.nodes || [];
    const shotMetaMap = {};
    graphNodes.forEach(n => {
      if (n.kind === 'shot' && n.shot_id) shotMetaMap[n.shot_id] = n;
    });

    const hasMedia = Boolean(
      activeProject.has_film_mp4 || activeProject.has_preview_mp4 ||
      activeProject.has_film_zh_mp4 || activeProject.has_preview_zh_mp4
    );
    const logline = activeProject.brief?.prompt || activeVsdl.film?.title || '';

    // Group shots cleanly by Scene (Screenplay as Single Source of Truth)
    const sceneMap = new Map();
    (activeVsdl.scenes || []).forEach(sc => {
      sceneMap.set(sc.scene_id, { scene_id: sc.scene_id, title: sc.title || sc.scene_id, summary: sc.summary || '', shots: [] });
    });
    activeVsdl.shots.forEach((s, globalIdx) => {
      const sid = s.scene_id || 'scene_01';
      if (!sceneMap.has(sid)) {
        sceneMap.set(sid, { scene_id: sid, title: `场次 · ${sid}`, summary: '', shots: [] });
      }
      sceneMap.get(sid).shots.push({ shot: s, globalIdx });
    });
    const scenes = [...sceneMap.values()].filter(sc => sc.shots.length > 0);

    const is2dProject = (activeVsdl.assets || []).some(a =>
      a.rig_profile === 'npr_biped_v1' || /npr|25d|ghibli|vrm|anime/i.test(`${a.id || ''} ${a.uri || ''}`)
    );
    const pipeTag = is2dProject
      ? '<span class="lp-pipe-badge is-2d">🎨 2D / 2.5D 手绘三渲二管线</span>'
      : '<span class="lp-pipe-badge is-3d">🧊 3D 体素电影管线</span>';

    const anyTriptych = Object.values(shotMetaMap).some(m => m.has_triptych);
    const activeGlobalPhase = window.__lpGlobalPhase || 'mid';
    const phaseBarHtml = anyTriptych ? `
      <div class="lp-phase-global-bar" role="group" aria-label="全片三联帧切换">
        <button type="button" class="lp-gphase-btn ${activeGlobalPhase === 'start' ? 'is-active' : ''}" data-gphase="start">首帧 Start</button>
        <button type="button" class="lp-gphase-btn ${activeGlobalPhase === 'mid' ? 'is-active' : ''}" data-gphase="mid">中帧 Mid</button>
        <button type="button" class="lp-gphase-btn ${activeGlobalPhase === 'end' ? 'is-active' : ''}" data-gphase="end">尾帧 End</button>
      </div>
    ` : '';

    const headerHtml = `
      <header class="lp-script-banner">
        <div class="lp-script-banner-main">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            ${pipeTag}
            <span class="lp-stage-pill">${scenes.length} 场 · ${activeVsdl.shots.length} 镜 · ${totalSec}s</span>
            ${hasMedia ? '<span class="vas-badge vas-badge-hit">✓ 已生成成片</span>' : (anyTriptych ? '<span class="vas-badge vas-badge-hit">✓ 1080p 三联故事板已就绪</span>' : '<span class="vas-badge vas-badge-miss">分镜就绪 · 待渲染成片</span>')}
          </div>
          <h2>${esc(activeProject.title || activeVsdl.film?.title)}</h2>
          <p class="lp-logline">${esc(logline)}</p>
        </div>
        <div class="lp-script-banner-actions">
          ${phaseBarHtml}
          ${hasMedia ? `<button type="button" class="button button-primary button-small" id="lpHeroPlayBtn">▶ 观看全片 (${totalSec}s)</button>` : ''}
          <button type="button" class="button button-quiet button-small" id="lpHeroVoiceCastBtn">🎙 角色配音绑定</button>
          <button type="button" class="button button-quiet button-small" id="lpHeroEditBriefBtn">✎ 修改剧本大纲</button>
        </div>
      </header>
    `;

    const scenesHtml = scenes.map((sc, scIdx) => {
      const scDur = sc.shots.reduce((acc, item) => acc + ((item.shot.range[1] - item.shot.range[0]) / fps), 0).toFixed(1);
      const envRef = sc.shots[0]?.shot?.environment || '';
      const lastShotId = sc.shots[sc.shots.length - 1]?.shot?.id || '';

      const cardsHtml = sc.shots.map(({ shot: s, globalIdx }) => {
        const meta = shotMetaMap[s.id] || {};
        const startSec = (s.range?.[0] || 0) / fps;
        const durSec = (((s.range?.[1] || 48) - (s.range?.[0] || 0)) / fps).toFixed(1);
        const tc = (meta.timecode || formatSmpte(startSec, fps)).split('–')[0].trim();
        const cont = meta.continuity || {};
        const contCls = cont.status === 'warn' ? 'is-warn' : (cont.status === 'fx' ? 'is-fx' : 'is-ok');
        const fov = Math.round(s.camera?.focal_length_mm ?? 35);
        const contLabel = cont.label || `${s.camera?.rig?.shot_scale || 'MS'} · ${fov}mm`;
        const tri = meta.triptych_urls || null;
        const thumbUrl = (tri && tri[activeGlobalPhase]) || meta.thumbnail_url || meta.thumb_url || `/v1/projects/${encodeURIComponent(activeProject.project_id)}/shots/${encodeURIComponent(s.id)}/thumbnail`;
        const prebuiltVoice = meta.prebuilt_voice_url || '';
        const dlg = s.dialogue;
        const cleanDlg = dlg?.text ? dlg.text.replace(/\[[^\]]+\]\s*/g, '') : '';
        const actClip = s.characters?.[0]?.actions?.[0]?.clip || 'idle';
        const exprKfs = (s.characters?.[0]?.expression_keyframes || []).map(x => x[1]).filter(Boolean);
        const celVfx = (s.events || []).filter(e => e.kind === 'cel_vfx').map(e => e.params?.effect).filter(Boolean);
        const fxBadges = [
          ...(exprKfs.length ? [`<span class="lp-2d-chip">😊 表情: ${esc(exprKfs.join('→'))}</span>`] : []),
          ...(celVfx.length ? [`<span class="lp-2d-chip is-vfx">💥 2D特效: ${esc(celVfx.join(', '))}</span>`] : []),
        ].join('');
        const triPillsHtml = tri ? `
          <div class="lp-tri-pills" title="切换本镜首帧 / 中帧 / 尾帧 1080p 故事板">
            <button type="button" class="lp-tri-btn ${activeGlobalPhase === 'start' ? 'is-active' : ''}" data-phase="start" data-url="${esc(tri.start)}">首</button>
            <button type="button" class="lp-tri-btn ${activeGlobalPhase === 'mid' ? 'is-active' : ''}" data-phase="mid" data-url="${esc(tri.mid)}">中</button>
            <button type="button" class="lp-tri-btn ${activeGlobalPhase === 'end' ? 'is-active' : ''}" data-phase="end" data-url="${esc(tri.end)}">尾</button>
          </div>
        ` : '';

        return `
          <article class="lp-shot-card" data-shot-id="${esc(s.id)}" data-start="${startSec.toFixed(3)}">
            <div class="lp-shot-media js-lp-inspect" data-shot="${esc(s.id)}">
              <img src="${esc(thumbUrl)}" alt="${esc(s.id)}" loading="lazy" onerror="this.style.opacity='0.2'">
              <div class="lp-shot-top">
                <span class="lp-shot-num">#${String(globalIdx + 1).padStart(2, '0')} · ${esc(tc)}</span>
                <span class="sp-cont-chip ${contCls}">${esc(contLabel)}</span>
              </div>
              ${triPillsHtml}
              <span class="lp-shot-dur">${durSec}s</span>
              <div class="lp-shot-hover">
                <button type="button" class="ic-hover-btn js-lp-play" data-sec="${startSec.toFixed(3)}">▶ 播放本镜</button>
                <button type="button" class="ic-hover-btn js-lp-sketch" data-shot="${esc(s.id)}">⚡ 刷新画面</button>
              </div>
            </div>
            <div class="lp-shot-content js-lp-inspect" data-shot="${esc(s.id)}">
              ${fxBadges ? `<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:2px">${fxBadges}</div>` : ''}
              ${dlg
                ? `<div class="lp-shot-speaker"><strong>${esc(dlg.speaker)}</strong><span>${esc(dlg.emotion || 'neutral')}</span></div>
                   <p class="lp-shot-line">「${esc(cleanDlg || dlg.text)}」</p>`
                : `<div class="lp-shot-speaker"><span class="muted">动作镜头 · ${esc(actClip)}</span></div>
                   <p class="lp-shot-line is-silent">（无台词 · 环境与角色肢体叙事）</p>`
              }
            </div>
            <div class="lp-shot-foot">
              ${dlg ? `<button type="button" class="lp-foot-btn js-lp-tts" data-prebuilt="${esc(prebuiltVoice)}" data-spk="${esc(dlg.speaker)}" data-emo="${esc(dlg.emotion || 'determined')}" data-txt="${esc(dlg.text)}">🎧 试听配音</button>` : `<span class="lp-foot-muted">🎥 ${fov}mm</span>`}
              <button type="button" class="lp-foot-btn is-edit js-lp-inspect" data-shot="${esc(s.id)}">✎ 调整台词与机位</button>
            </div>
            <audio class="js-lp-audio" controls style="width:100%;height:26px;padding:0 8px 4px" hidden></audio>
          </article>
        `;
      }).join('');

      return `
        <section id="lpSceneSec_${esc(sc.scene_id)}" class="lp-scene-block" data-scene-id="${esc(sc.scene_id)}">
          <div class="lp-scene-head">
            <div>
              <div style="display:flex;align-items:center;gap:8px">
                <span class="lp-scene-tag">SCENE ${String(scIdx + 1).padStart(2, '0')}</span>
                <h3>${esc(sc.title)}</h3>
                <span class="lp-scene-meta">${esc(envRef)} · ${sc.shots.length} 镜 · ${scDur}s</span>
              </div>
              ${sc.summary ? `<p class="lp-scene-beat">${esc(sc.summary)}</p>` : ''}
            </div>
            <button type="button" class="button button-quiet button-small js-lp-add-shot" data-after="${esc(lastShotId)}">＋ 本场加镜</button>
          </div>
          <div class="lp-shot-grid">${cardsHtml}</div>
        </section>
      `;
    }).join('');

    wrap.innerHTML = headerHtml + scenesHtml;

    q('lpHeroPlayBtn')?.addEventListener('click', () => window.__vasBridge?.seekMonitorToSec(0));
    q('lpHeroVoiceCastBtn')?.addEventListener('click', () => switchV1Subtab('casting'));
    q('lpHeroEditBriefBtn')?.addEventListener('click', () => openBriefDialog(false));

    wrap.querySelectorAll('.js-lp-play').forEach(btn => {
      btn.addEventListener('click', ev => {
        ev.stopPropagation();
        window.__vasBridge?.seekMonitorToSec(parseFloat(btn.dataset.sec || '0'));
      });
    });

    wrap.querySelectorAll('.js-lp-inspect').forEach(el => {
      el.addEventListener('click', () => {
        const shotId = el.dataset.shot;
        wrap.querySelectorAll('.lp-shot-card').forEach(c => c.classList.toggle('is-selected', c.dataset.shotId === shotId));
        window.VASInfiniteCanvas?.focusShotNode(shotId);
      });
    });

    wrap.querySelectorAll('.lp-gphase-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        window.__lpGlobalPhase = btn.dataset.gphase || 'mid';
        renderLaperScriptFlow();
      });
    });

    wrap.querySelectorAll('.lp-tri-btn').forEach(btn => {
      btn.addEventListener('click', ev => {
        ev.stopPropagation();
        const card = btn.closest('.lp-shot-card');
        const img = card?.querySelector('.lp-shot-media img');
        if (img && btn.dataset.url) {
          img.src = btn.dataset.url;
          img.style.opacity = '1';
        }
        card?.querySelectorAll('.lp-tri-btn').forEach(b => b.classList.toggle('is-active', b === btn));
      });
    });

    wrap.querySelectorAll('.js-lp-tts').forEach(btn => {
      btn.addEventListener('click', async ev => {
        ev.stopPropagation();
        const card = btn.closest('.lp-shot-card');
        const aud = card?.querySelector('.js-lp-audio');
        if (btn.dataset.prebuilt && aud) {
          aud.src = btn.dataset.prebuilt;
          aud.hidden = false;
          aud.play().catch(() => {});
          notify('✓ 正在播放本镜专属渲染音轨');
          return;
        }
        if (window.VASInfiniteCanvas?.auditionVoiceLine) {
          await window.VASInfiniteCanvas.auditionVoiceLine(btn.dataset.spk, btn.dataset.txt, btn.dataset.emo, '', btn, aud);
        }
      });
    });

    wrap.querySelectorAll('.js-lp-sketch').forEach(btn => {
      btn.addEventListener('click', async ev => {
        ev.stopPropagation();
        const shotId = btn.dataset.shot;
        const card = btn.closest('.lp-shot-card');
        const orig = btn.textContent;
        btn.disabled = true;
        btn.textContent = '渲染中…';
        try {
          const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/shots/${encodeURIComponent(shotId)}/render-frame`, {
            method: 'POST',
          });
          const img = card?.querySelector('img');
          if (img && res.thumbnail_url) {
            img.src = `${res.thumbnail_url}?t=${Date.now()}`;
            img.style.opacity = '1';
          }
          notify(`已刷新 ${shotId} 画面帧`);
        } catch (err) {
          notify(`单帧渲染失败：${err.message}`);
        } finally {
          btn.disabled = false;
          btn.textContent = orig;
        }
      });
    });

    wrap.querySelectorAll('.js-lp-add-shot').forEach(btn => {
      btn.addEventListener('click', async () => {
        const afterId = btn.dataset.after;
        if (!afterId) return;
        await window.VASInfiniteCanvas?.mutateCanvas('insert_shot_after', { shot_id: afterId });
      });
    });
  }

  function openBriefDialog(isNewFilm = false) {
    const dlg = q('vasBriefDialog');
    if (!dlg) return;
    q('vasCreateNewCheck').checked = Boolean(isNewFilm);
    if (isNewFilm) {
      q('lpBriefDialogHeading').textContent = '创建新影片工程';
      q('vasTitleInput').value = `未命名短片 ${v1Projects.length + 1}`;
    } else {
      q('lpBriefDialogHeading').textContent = `编辑影片立项 · ${activeProject?.title || ''}`;
    }
    dlg.showModal();
  }

  function formatSmpte(seconds, fps = 24) {
    const safe = Math.max(0, Number(seconds) || 0);
    const totalFrames = Math.floor(safe * fps);
    const ff = totalFrames % fps;
    const totalSecs = Math.floor(totalFrames / fps);
    const ss = totalSecs % 60;
    const mm = Math.floor(totalSecs / 60);
    return `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}:${String(ff).padStart(2, '0')}`;
  }

  function renderTimelineStrip() {
    const strip = q('vasTimelineStrip');
    if (!strip) return;
    if (!activeVsdl || !Array.isArray(activeVsdl.shots) || !activeVsdl.shots.length) {
      strip.innerHTML = '';
      if (q('vasActivePlayingShotLbl')) q('vasActivePlayingShotLbl').textContent = '—';
      return;
    }
    const fps = activeVsdl.film?.fps || 24;
    strip.innerHTML = activeVsdl.shots.map((s, idx) => {
      const lenF = Math.max(12, (s.range?.[1] || 48) - (s.range?.[0] || 0));
      const startSec = (s.range?.[0] || 0) / fps;
      const endSec = (s.range?.[1] || 48) / fps;
      const isHit = activeForecast[s.id] === 'CACHE_HIT';
      const spk = s.dialogue?.speaker ? ` · ${s.dialogue.speaker}` : '';
      return `<button type="button" class="sp-tl-seg ${isHit ? '' : 'is-miss'}" style="flex:${lenF} 1 0%" data-shot="${esc(s.id)}" data-start="${startSec.toFixed(3)}" data-end="${endSec.toFixed(3)}" title="#${String(idx + 1).padStart(2, '0')} ${esc(s.id)} (${formatSmpte(startSec, fps)})${esc(spk)}"></button>`;
    }).join('');
    strip.querySelectorAll('.sp-tl-seg').forEach(seg => {
      seg.addEventListener('click', () => {
        const sec = parseFloat(seg.dataset.start || '0');
        window.__vasBridge?.seekMonitorToSec(sec);
        window.VASInfiniteCanvas?.focusShotNode(seg.dataset.shot);
      });
    });
  }

  function renderLaperTable() {
    const wrap = q('vasLaperTableWrap');
    const badge = q('vasTableStatsBadge');
    if (!wrap) return;
    if (!activeProject || !activeVsdl || !Array.isArray(activeVsdl.shots) || !activeVsdl.shots.length) {
      if (badge) badge.textContent = '0 镜';
      wrap.innerHTML = '<div style="padding:2rem;text-align:center" class="muted">当前工程暂无镜头，请先在底部导演舱生成或切换工程。</div>';
      return;
    }
    const fps = activeVsdl.film?.fps || 24;
    const graphNodes = window.VASInfiniteCanvas?.getGraph()?.nodes || [];
    const shotMetaMap = {};
    graphNodes.forEach(n => {
      if (n.kind === 'shot' && n.shot_id) shotMetaMap[n.shot_id] = n;
    });

    const hitCount = activeVsdl.shots.filter(s => activeForecast[s.id] === 'CACHE_HIT').length;
    if (badge) badge.textContent = `全片 ${activeVsdl.shots.length} 镜 · 缓存命中 ${hitCount}/${activeVsdl.shots.length}`;

      const sourceShots = activeSceneFilter && activeSceneFilter !== 'ALL'
        ? activeVsdl.shots.filter(s => (s.scene_id || 'scene_01') === activeSceneFilter)
        : activeVsdl.shots;

      const rowsHtml = sourceShots.map((s) => {
      const idx = activeVsdl.shots.indexOf(s);
      const meta = shotMetaMap[s.id] || {};
      const startSec = (s.range?.[0] || 0) / fps;
      const durSec = (((s.range?.[1] || 48) - (s.range?.[0] || 0)) / fps).toFixed(1);
      const tc = meta.timecode || formatSmpte(startSec, fps);
      const cont = meta.continuity || {};
      const contStatus = cont.status || 'ok';
      const contCls = contStatus === 'warn' ? 'is-warn' : (contStatus === 'fx' ? 'is-fx' : 'is-ok');
      const rigScale = s.camera?.rig?.shot_scale || 'MS';
      const axisSide = s.camera?.rig?.axis_side || 'right';
      const fov = Math.round(s.camera?.focal_length_mm ?? 35);
      const contLabel = cont.label || `${rigScale} · ${fov}mm · ${axisSide}轴`;
      const isHit = activeForecast[s.id] === 'CACHE_HIT';
      const thumbUrl = meta.thumbnail_url || meta.board_url || `/v1/projects/${encodeURIComponent(activeProject.project_id)}/shots/${encodeURIComponent(s.id)}/thumbnail`;
      const speaker = s.dialogue?.speaker || '';
      const emotion = s.dialogue?.emotion || 'determined';
      const text = s.dialogue?.text || '';

      return `
        <tr data-shot="${esc(s.id)}" data-start="${startSec.toFixed(3)}">
          <td>
            <div style="display:flex;align-items:center;gap:6px">
              <strong>#${String(idx + 1).padStart(2, '0')}</strong>
              <span class="vas-badge ${isHit ? 'vas-badge-hit' : 'vas-badge-miss'}" title="SHA-256 增量缓存状态">${isHit ? 'HIT' : 'NEW'}</span>
            </div>
            <div class="muted" style="font-size:.68rem;margin-top:2px"><code>${esc(s.id)}</code></div>
          </td>
          <td>
            <img class="sp-tbl-thumb js-tbl-play" src="${esc(thumbUrl)}" alt="${esc(s.id)}" title="点击唤起监视器从此镜起播" onerror="this.style.opacity='0.22'">
          </td>
          <td>
            <div><span class="sp-tc-pill">${esc(tc)}</span> · <strong>${durSec}s</strong></div>
            <div class="muted" style="font-size:.7rem;margin-top:3px">场次: <code>${esc(s.scene_id || 'scene_01')}</code></div>
          </td>
          <td>
            <span class="sp-cont-chip ${contCls}">${esc(contLabel)}</span>
            <div style="display:flex;gap:4px;margin-top:5px;align-items:center">
              <input type="number" class="sp-tbl-input js-tbl-fov" value="${fov}" min="12" max="200" style="width:62px" title="焦距 (mm)">
              <span class="muted" style="font-size:.7rem">mm</span>
            </div>
          </td>
          <td style="min-width:290px">
            <div style="display:flex;gap:5px;margin-bottom:4px">
              <input type="text" class="sp-tbl-input js-tbl-spk" value="${esc(speaker)}" placeholder="说话角色 (如 史蒂夫)" style="width:118px">
              <select class="sp-tbl-select js-tbl-emo" style="width:112px">
                ${['neutral', 'determined', 'fearful', 'urgent', 'awe', 'somber', 'angry', 'whisper'].map(em => `<option value="${em}" ${emotion === em ? 'selected' : ''}>${em}</option>`).join('')}
              </select>
            </div>
            <input type="text" class="sp-tbl-input js-tbl-txt" value="${esc(text)}" placeholder="输入台词（留空则为纯画面叙事镜头）" style="width:100%">
          </td>
          <td style="white-space:nowrap">
            <div style="display:flex;gap:5px;flex-wrap:wrap">
              <button type="button" class="button button-quiet button-small js-tbl-play" title="在悬浮监视器定位播放">▶ 审看</button>
              <button type="button" class="button button-quiet button-small js-tbl-tts" title="调用豆包 3.0 实时试听此句配音">🎧 试音</button>
              <button type="button" class="button button-quiet button-small js-tbl-sketch" title="Blender 单帧速写刷新缩略图">⚡ 速写</button>
              <button type="button" class="button button-primary button-small js-tbl-save" title="仅更新本镜哈希并保存 VSDL">✓ 保存</button>
            </div>
            <audio class="js-tbl-audio" controls style="height:26px;width:210px;margin-top:4px" hidden></audio>
          </td>
        </tr>
      `;
    }).join('');

    wrap.innerHTML = `
      <table class="sp-laper-table">
        <thead>
          <tr>
            <th>镜号 / 缓存</th>
            <th>画面帧</th>
            <th>时间码 / 场次</th>
            <th>180° 连戏与焦段</th>
            <th>角色、情绪与豆包 3.0 台词精修</th>
            <th>审片与局部操作</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;

    wrap.querySelectorAll('.js-tbl-play').forEach(el => {
      el.addEventListener('click', () => {
        const tr = el.closest('tr');
        window.__vasBridge?.seekMonitorToSec(parseFloat(tr.dataset.start || '0'));
      });
    });

    wrap.querySelectorAll('.js-tbl-tts').forEach(btn => {
      btn.addEventListener('click', async () => {
        const tr = btn.closest('tr');
        const spk = tr.querySelector('.js-tbl-spk').value.trim() || '史蒂夫';
        const emo = tr.querySelector('.js-tbl-emo').value || 'determined';
        const txt = tr.querySelector('.js-tbl-txt').value.trim();
        const aud = tr.querySelector('.js-tbl-audio');
        if (!txt) return notify('请先填写台词文本再试音');
        if (window.VASInfiniteCanvas?.auditionVoiceLine) {
          await window.VASInfiniteCanvas.auditionVoiceLine(spk, txt, emo, aud, btn);
        }
      });
    });

    wrap.querySelectorAll('.js-tbl-sketch').forEach(btn => {
      btn.addEventListener('click', async () => {
        const tr = btn.closest('tr');
        const shotId = tr.dataset.shot;
        btn.disabled = true;
        btn.textContent = '速写中…';
        try {
          const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/canvas/sketch`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ shot_id: shotId }),
          });
          const img = tr.querySelector('img.sp-tbl-thumb');
          if (img && res.board_url) {
            img.src = `${res.board_url}?t=${Date.now()}`;
            img.style.opacity = '1';
          }
          notify(`已刷新 ${shotId} 单帧速写`);
        } catch (err) {
          notify(`速写失败：${err.message}`);
        } finally {
          btn.disabled = false;
          btn.textContent = '⚡ 速写';
        }
      });
    });

    wrap.querySelectorAll('.js-tbl-save').forEach(btn => {
      btn.addEventListener('click', async () => {
        const tr = btn.closest('tr');
        const shotId = tr.dataset.shot;
        const fov = parseFloat(tr.querySelector('.js-tbl-fov').value) || 35;
        const speaker = tr.querySelector('.js-tbl-spk').value.trim();
        const emotion = tr.querySelector('.js-tbl-emo').value;
        const text = tr.querySelector('.js-tbl-txt').value.trim();
        btn.disabled = true;
        try {
          await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/canvas/mutate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              op: 'update_shot',
              shot_id: shotId,
              payload: {
                focal_length_mm: fov,
                speaker: speaker || '旁白',
                emotion,
                dialogue_text: text,
              },
            }),
          });
          notify(`已保存 ${shotId}（仅此镜重算哈希，其余镜头 0.0s 复用缓存）`);
          await selectProject(activeProject.project_id);
        } catch (err) {
          notify(`保存失败：${err.message}`);
        } finally {
          btn.disabled = false;
        }
      });
    });
  }

  function updateMediaPlayers() {
    const vid = q('vasVideoPlayer');
    const empty = q('vasVideoPlaceholder');
    const dlZip = q('vasExportZipLink');
    const dlMp4 = q('vasDirectMp4Link');
    const dlMp4En = q('vasDirectMp4EnLink');
    const langBar = q('vasMasterLangBar');
    const btnZh = q('vasSwitchMasterZhBtn');
    const btnEn = q('vasSwitchMasterEnBtn');
    if (!activeProject) return;

    const hasDual = Boolean(
      (activeProject.has_film_zh_mp4 && activeProject.has_film_en_mp4) ||
      (activeProject.has_preview_zh_mp4 && activeProject.has_preview_en_mp4)
    );
    if (langBar) {
      langBar.hidden = !hasDual;
      btnZh?.classList.toggle('is-active', activeMasterLang === 'zh');
      btnEn?.classList.toggle('is-active', activeMasterLang === 'en');
    }

    if (hasDual || activeProject.has_film_mp4 || activeProject.has_preview_mp4) {
      let kind = activeProject.has_film_mp4 ? 'film' : 'preview';
      if (hasDual) {
        if (activeMasterLang === 'en') {
          kind = activeProject.has_film_en_mp4 ? 'film_en' : 'preview_en';
        } else {
          kind = activeProject.has_film_zh_mp4 ? 'film_zh' : 'preview_zh';
        }
      }
      const mediaUrl = `/v1/projects/${encodeURIComponent(activeProject.project_id)}/media/${kind}`;
      vid.src = `${mediaUrl}?rev=${activeProject.current_revision}&lang=${activeMasterLang}`;
      vid.hidden = false;
      empty.hidden = true;
      dlZip.href = `/v1/projects/${encodeURIComponent(activeProject.project_id)}/export.zip`;
      dlZip.hidden = false;
      dlMp4.href = mediaUrl;
      dlMp4.download = hasDual ? `film_${activeMasterLang}.mp4` : 'film.mp4';
      dlMp4.textContent = hasDual ? `单独下载当前母带 (film_${activeMasterLang}.mp4)` : '单独下载 MP4 视频';
      dlMp4.hidden = false;
      if (dlMp4En) {
        if (hasDual) {
          const enKind = activeProject.has_film_en_mp4 ? 'film_en' : 'preview_en';
          dlMp4En.href = `/v1/projects/${encodeURIComponent(activeProject.project_id)}/media/${enKind}`;
          dlMp4En.hidden = activeMasterLang === 'en';
        } else {
          dlMp4En.hidden = true;
        }
      }
    } else {
      vid.removeAttribute('src');
      vid.hidden = true;
      empty.hidden = false;
      dlZip.hidden = true;
      dlMp4.hidden = true;
      if (dlMp4En) dlMp4En.hidden = true;
    }
  }

  function renderV1Shots() {
    const grid = q('vasShotsGrid');
    if (!activeVsdl || !Array.isArray(activeVsdl.shots) || !activeVsdl.shots.length) {
      renderEmptyProjectState();
      return;
    }
    const fps = activeVsdl.film?.fps || 24;
    const hashes = activeProject?.shot_hashes || {};
    const scenesList = Array.isArray(activeVsdl.scenes) ? activeVsdl.scenes : [];
    const sceneBar = q('vasSceneFilterBar');
    if (sceneBar) {
      if (scenesList.length > 1) {
        if (activeSceneFilter !== 'ALL' && !scenesList.some(sc => sc.scene_id === activeSceneFilter)) {
          activeSceneFilter = 'ALL';
        }
        sceneBar.hidden = false;
        sceneBar.innerHTML = [
          `<button type="button" class="vas-chip-btn ${activeSceneFilter === 'ALL' ? 'is-active' : ''}" data-sc="ALL">全部 (${activeVsdl.shots.length}镜)</button>`,
          ...scenesList.map(sc => `<button type="button" class="vas-chip-btn ${activeSceneFilter === sc.scene_id ? 'is-active' : ''}" data-sc="${esc(sc.scene_id)}">${esc(sc.title)}</button>`),
        ].join('');
        sceneBar.querySelectorAll('[data-sc]').forEach(b => {
          b.addEventListener('click', () => {
            activeSceneFilter = b.dataset.sc;
            renderV1Shots();
          });
        });
      } else {
        activeSceneFilter = 'ALL';
        sceneBar.hidden = true;
      }
    }

    const hitCount = activeVsdl.shots.filter(s => activeForecast[s.id] === 'CACHE_HIT').length;
    const scLabel = scenesList.length > 1 ? `${scenesList.length} 场 · ` : '';
    q('vasDeckSummary').textContent = `分镜轨道 (${scLabel}${activeVsdl.shots.length} 镜 · ${hitCount}/${activeVsdl.shots.length} 命中缓存)`;

    const visibleShots = (activeSceneFilter === 'ALL'
      ? activeVsdl.shots
      : activeVsdl.shots.filter(s => s.scene_id === activeSceneFilter)
    ).slice(0, 60);

    grid.innerHTML = visibleShots.map((s, idx) => {
      const isHit = activeForecast[s.id] === 'CACHE_HIT';
      const badgeCls = isHit ? 'vas-badge-hit' : 'vas-badge-miss';
      const badgeTxt = isHit ? '● 缓存命中 0.0s' : '◐ 待渲染更新';
      const dur = ((s.range[1] - s.range[0]) / fps).toFixed(1);
      const camPos = (s.camera?.position || [0, -4, 1.6]).map(n => Number(n).toFixed(2)).join(', ');
      const fov = s.camera?.focal_length_mm ?? 35;
      const rollDeg = s.camera?.roll_deg ?? 0;
      const swayAmt = s.camera?.handheld_sway ?? 0.18;
      const exp = s.lighting?.exposure ?? 0.15;
      const ch0 = s.characters?.[0] || {};
      const actions = ch0.actions || [];
      const boneKfs = ch0.keyframes || [];
      const camKfs = s.camera?.keyframes || [];
      const polish = ch0.polish || { overlap_frames: 2, overshoot_factor: 0.14, breathing_intensity: 0.35 };
      const shortHash = (hashes[s.id] || '').slice(0, 8) || 'new';
      const dialogueHtml = s.dialogue
        ? `<div class="vas-shot-quote"><strong>${esc(s.dialogue.speaker)}：</strong>「${esc(s.dialogue.text)}」</div>`
        : `<div class="vas-shot-quote is-muted">环境视觉叙事镜头（无台词对白）</div>`;

      const rigSpec = s.camera?.rig;
      const rigChip = rigSpec
        ? `<span class="vas-tag">🎥 Rig: ${esc(rigSpec.preset)} · ${esc(rigSpec.shot_scale || 'MS')} · ${esc(rigSpec.axis_side || 'right')}轴</span>`
        : '';
      const chipsHtml = [
        ...(rigChip ? [rigChip] : []),
        ...actions.map(a => `<span class="vas-tag">${esc(a.clip)} · ${a.range[0]}–${a.range[1]}f</span>`),
        `<span class="vas-tag">骨骼 K帧: ${boneKfs.length} · 镜头 K帧: ${camKfs.length}</span>`,
        `<span class="vas-tag is-subtle">重叠 ${polish.overlap_frames ?? 2}f · 过冲 ${Math.round((polish.overshoot_factor ?? 0.14) * 100)}%</span>`,
        `<span class="vas-tag is-subtle">#${esc(shortHash)}</span>`,
      ].join('');

      const kfJsonText = JSON.stringify(boneKfs, null, 2);
      const camKfJsonText = JSON.stringify(camKfs, null, 2);

      return `
        <article class="vas-shot-card" data-shot="${esc(s.id)}">
          <div class="vas-shot-header">
            <div class="vas-shot-title-group">
              <span class="vas-shot-num">${String(idx + 1).padStart(2, '0')}</span>
              <div>
                <strong>${esc(s.id)}</strong>
                <span class="vas-shot-meta">帧 [${s.range[0]}, ${s.range[1]}) · ${dur}s</span>
              </div>
            </div>
            <span class="vas-badge ${badgeCls}">${badgeTxt}</span>
          </div>

          ${dialogueHtml}
          <div class="vas-tag-row">${chipsHtml}</div>

          <div class="vas-inspector-tray vas-inspector-tray-4">
            <div class="vas-field">
              <label>摄像机坐标 (X, Y, Z)</label>
              <input type="text" class="js-cam-pos" value="${esc(camPos)}">
            </div>
            <div class="vas-field">
              <label>焦距 (mm)</label>
              <input type="number" step="1" min="10" max="250" class="js-cam-fov" value="${esc(fov)}">
            </div>
            <div class="vas-field">
              <label>镜头倾斜 Roll (°)</label>
              <input type="number" step="0.5" min="-45" max="45" class="js-cam-roll" value="${esc(rollDeg)}">
            </div>
            <div class="vas-field">
              <label>曝光补偿 (EV)</label>
              <input type="number" step="0.05" min="-5" max="5" class="js-cam-exp" value="${esc(exp)}">
            </div>
          </div>

          <details class="vas-kf-drawer">
            <summary>✦ 关键帧与曲线编辑器 (骨骼 Pose K帧 ${boneKfs.length} 组 · 摄像机多段 K帧 ${camKfs.length} 组 · 手持呼吸 ${esc(swayAmt)})</summary>
            <div class="vas-kf-Presets">
              <span class="muted"><small>一键注入动画师 K 帧模板：</small></span>
              <button type="button" class="vas-chip-btn js-kf-tpl" data-tpl="snap_look">+ 惊觉回头过冲 (Overshoot)</button>
              <button type="button" class="vas-chip-btn js-kf-tpl" data-tpl="coil_push">+ 蓄力前推预备 (Anticipation)</button>
              <button type="button" class="vas-chip-btn js-kf-tpl" data-tpl="saccade_brow">+ 卡点眉眼凝视 (Stepped)</button>
              <button type="button" class="vas-chip-btn js-kf-tpl" data-tpl="dolly_zoom">+ 希区柯克滑动变焦 (Dolly-Zoom)</button>
            </div>
            <div class="vas-kf-editors">
              <div class="vas-field">
                <label>角色骨骼 K 帧 JSON (支持 <code>bezier</code> / <code>overshoot</code> / <code>anticipation</code> / <code>stepped</code>)</label>
                <textarea class="js-bone-kfs vas-mini-code" rows="5" spellcheck="false">${esc(kfJsonText)}</textarea>
              </div>
              <div class="vas-field">
                <label>摄像机多段运镜 / 变焦 K 帧 JSON (支持逐帧焦距与荷兰角)</label>
                <textarea class="js-cam-kfs vas-mini-code" rows="5" spellcheck="false">${esc(camKfJsonText)}</textarea>
              </div>
            </div>
          </details>

          <div class="vas-review-footer">
            <input type="text" class="js-rev-note" placeholder="输入审片与 K 帧微调说明（仅此镜头重算哈希，其余镜头 0s 复用缓存）…">
            <button type="button" class="button button-small button-quiet js-btn-approve" data-shot="${esc(s.id)}">✓ 通过</button>
            <button type="button" class="button button-small button-primary js-btn-revise" data-shot="${esc(s.id)}">↻ 应用 K帧并修订</button>
          </div>
        </article>
      `;
    }).join('');

    grid.querySelectorAll('.js-kf-tpl').forEach(btn => {
      btn.addEventListener('click', () => {
        const card = btn.closest('.vas-shot-card');
        const shotObj = activeVsdl.shots.find(x => x.id === card.dataset.shot);
        const sLen = shotObj ? (shotObj.range[1] - shotObj.range[0]) : 96;
        const mid = Math.max(8, Math.floor(sLen * 0.5));
        const boneBox = card.querySelector('.js-bone-kfs');
        const camBox = card.querySelector('.js-cam-kfs');
        const tpl = btn.dataset.tpl;
        if (tpl === 'snap_look') {
          boneBox.value = JSON.stringify([
            { frame: Math.max(2, mid - 8), bone: 'torso', rot_deg: [2, -4, 0], interp: 'anticipation' },
            { frame: mid, bone: 'head', rot_deg: [3, 22, -3], interp: 'overshoot' },
            { frame: mid - 2, bone: 'eye_l', loc: [-0.014, 0, 0], interp: 'stepped' },
            { frame: mid - 2, bone: 'eye_r', loc: [-0.014, 0, 0], interp: 'stepped' },
            { frame: sLen - 4, bone: 'head', rot_deg: [0, 0, 0], interp: 'bezier' },
          ], null, 2);
          notify('已填入「惊觉回头过冲 K 帧」，点击右下角「↻ 应用 K帧并修订」即可写入该镜头');
        } else if (tpl === 'coil_push') {
          boneBox.value = JSON.stringify([
            { frame: 8, bone: 'torso', rot_deg: [6, -6, 0], interp: 'anticipation' },
            { frame: 26, bone: 'torso', rot_deg: [-10, 8, 0], interp: 'overshoot' },
            { frame: 26, bone: 'arm_r', rot_deg: [12, 0, 3], interp: 'overshoot' },
          ], null, 2);
          notify('已填入「蓄力前推预备 K 帧」');
        } else if (tpl === 'saccade_brow') {
          boneBox.value = JSON.stringify([
            { frame: 10, bone: 'brow_l', rot_deg: [0, -12, 0], loc: [0, 0, 0.012], interp: 'stepped' },
            { frame: 10, bone: 'brow_r', rot_deg: [0, 12, 0], loc: [0, 0, 0.012], interp: 'stepped' },
            { frame: mid, bone: 'brow_l', rot_deg: [0, 10, 0], interp: 'overshoot' },
            { frame: mid, bone: 'brow_r', rot_deg: [0, -10, 0], interp: 'overshoot' },
          ], null, 2);
          notify('已填入「卡点眉眼凝视 K 帧」');
        } else if (tpl === 'dolly_zoom' && shotObj) {
          const p = shotObj.camera?.position || [1.48, -0.14, 1.42];
          const l = shotObj.camera?.look_at || [0.06, -0.52, 1.30];
          camBox.value = JSON.stringify([
            { frame: 1, position: p, look_at: l, focal_length_mm: 36.0, roll_deg: 0.0, interp: 'ease_in_out' },
            { frame: sLen, position: [Number((p[0] * 0.76).toFixed(2)), p[1], p[2]], look_at: l, focal_length_mm: 21.0, roll_deg: -2.5, interp: 'ease_in_out' },
          ], null, 2);
          notify('已填入「希区柯克滑动变焦 (Dolly-Zoom) 摄像机 K 帧」');
        }
      });
    });

    grid.querySelectorAll('.js-btn-approve').forEach(btn => {
      btn.addEventListener('click', async () => {
        const card = btn.closest('.vas-shot-card');
        const note = card.querySelector('.js-rev-note').value.trim() || '镜头审核通过';
        await submitShotReview(btn.dataset.shot, 'approve', note, null);
      });
    });

    grid.querySelectorAll('.js-btn-revise').forEach(btn => {
      btn.addEventListener('click', async () => {
        const card = btn.closest('.vas-shot-card');
        const posParts = card.querySelector('.js-cam-pos').value.split(',').map(v => parseFloat(v.trim()));
        const fov = parseFloat(card.querySelector('.js-cam-fov').value);
        const roll = parseFloat(card.querySelector('.js-cam-roll').value);
        const exp = parseFloat(card.querySelector('.js-cam-exp').value);
        let boneKfsParsed = undefined;
        let camKfsParsed = undefined;
        try {
          boneKfsParsed = JSON.parse(card.querySelector('.js-bone-kfs').value || '[]');
          camKfsParsed = JSON.parse(card.querySelector('.js-cam-kfs').value || '[]');
        } catch (err) {
          notify(`K 帧 JSON 格式错误：${err.message}`);
          return;
        }
        const note = card.querySelector('.js-rev-note').value.trim() || '定点更新 K 帧与镜头曲线';
        await submitShotReview(btn.dataset.shot, 'request_revision', note, {
          camera_position: posParts.length === 3 && posParts.every(Number.isFinite) ? posParts : undefined,
          focal_length_mm: Number.isFinite(fov) ? fov : undefined,
          roll_deg: Number.isFinite(roll) ? roll : undefined,
          exposure: Number.isFinite(exp) ? exp : undefined,
          bone_keyframes: boneKfsParsed,
          camera_keyframes: camKfsParsed,
        });
      });
    });
  }

  async function submitShotReview(shotId, decision, notes, overrides) {
    if (!activeProject) return;
    try {
      const res = await v1Api(`/v1/shots/${encodeURIComponent(shotId)}/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: activeProject.project_id,
          decision,
          notes,
          ...(overrides || {}),
        }),
      });
      const changed = (res.changed_shots || []).join(', ') || '无';
      const cached = (res.cached_shots || []).join(', ') || '全部保留';
      notify(`已记录 ${shotId} 审片 · 待重算: [${changed}] · 缓存保留: [${cached}]`);
      await selectProject(activeProject.project_id);
    } catch (err) {
      notify(`提交审片失败：${err.message}`);
    }
  }

  async function loadRevisions(projectId) {
    const res = await v1Api(`/v1/projects/${encodeURIComponent(projectId)}/revisions`);
    const box = q('vasRevisionsList');
    const revs = res.revisions || [];
    if (!revs.length) {
      box.innerHTML = '<p class="muted"><small>暂无版本记录</small></p>';
      return;
    }
    box.innerHTML = revs.slice().reverse().map(r => {
      const ch = (r.changed_shots || []).length ? r.changed_shots.join(', ') : '无变更';
      const ca = (r.cached_shots || []).length ? r.cached_shots.join(', ') : '冷启动基线';
      return `
        <div class="vas-rev-item">
          <div class="vas-rev-head">
            <strong>Revision ${r.revision}</strong>
            <span class="vas-mono-tag">${esc(r.kind)}</span>
          </div>
          <p class="vas-rev-summary">${esc(r.summary)}</p>
          <div class="vas-rev-diff">
            <span class="is-changed">重算: ${esc(ch)}</span>
            <span class="is-cached">复用: ${esc(ca)}</span>
          </div>
        </div>
      `;
    }).join('');
  }

  async function createAndPlanProject() {
    const title = q('vasTitleInput').value.trim() || 'The Red Door (红门)';
    const prompt = q('vasPromptInput').value.trim() || '雨夜森林深处，小探险家走向木屋，犹豫后推开透出暗红微光的木门。';
    const duration_frames = parseInt(q('vasDurationSelect').value, 10) || 720;
    const director_skill = q('vasDirectorSkillSelect')?.value || 'squared_cinematic';
    const preferred_character = q('vasCharSelect').value || null;
    const preferred_environment = q('vasEnvSelect').value || null;

    const btn = q('vasPlanBtn');
    btn.disabled = true;
    btn.textContent = window.__vasHasLlmKey ? 'AI 导演实时编排中（约 1–4 分钟）…' : '编排编译中…';
    try {
      const brief = {
        title,
        prompt,
        director_skill,
        duration_frames,
        fps: 24,
        resolution: [1080, 1920],
        preferred_character,
        preferred_environment,
      };
      let pid = activeProject?.project_id;
      const forceNew = !pid || q('vasCreateNewCheck').checked || pid === 'the_red_door_30s' || pid === 'red_door_p0_slice';
      if (forceNew) {
        const created = await v1Api('/v1/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title, brief }),
        });
        pid = created.project_id;
      } else {
        await v1Api(`/v1/projects/${encodeURIComponent(pid)}/brief`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ brief }),
        });
      }

      const castCount = parseInt(q('vasCastCountSelect')?.value || '1', 10) || 1;
      const useEpisodic = duration_frames > 1440 || castCount >= 2;
      if (useEpisodic) {
        const epPlanned = await v1Api(`/v1/projects/${encodeURIComponent(pid)}/plan-episodic`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            render_mode: 'preview',
            use_live_llm: Boolean(window.__vasHasLlmKey),
            cast_count: castCount,
            scene_duration_sec: duration_frames >= 7200 ? 45.0 : 25.0,
            target_duration_frames: duration_frames,
          }),
        });
        activeProject = { project_id: pid };
        activeSceneFilter = 'ALL';
        notify(`幕-场-镜长片编排完成 (${epPlanned.acts_count}幕 · ${epPlanned.scenes_count}场 · ${epPlanned.shots_count}镜 · ${castCount}角色)`);
      } else {
        const planned = await v1Api(`/v1/projects/${encodeURIComponent(pid)}/plan`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ render_mode: 'preview', use_live_llm: Boolean(window.__vasHasLlmKey) }),
        });
        activeProject = { project_id: pid };
        const tel = planned.telemetry || {};
        const liveN = tel.live_llm_calls || 0;
        const llmNote = tel.llm_plan_fallback
          ? '大模型方案未通过校验，已自动回退到确定性导演方案'
          : (liveN > 0 ? `大模型实时参与 ${liveN}/7 个 Agent` : '离线确定性导演方案');
        notify(`7-Agent 编排完成 (${planned.status} · ${llmNote} · 自动修复 ${planned.repair_rounds_used} 轮)`);
      }
      await refreshV1All();
      await selectProject(pid);
      q('vasBriefDialog')?.close();
    } catch (err) {
      notify(`编排失败：${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = '✦ 生成剧本与分镜';
    }
  }

  async function saveManualVsdl() {
    if (!activeProject) return;
    try {
      const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/vsdl`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ vsdl_yaml: q('vasYamlEditor').value, summary: '手动修订 VSDL 源码' }),
      });
      notify(`VSDL 校验通过 · 变更镜头: [${res.changed_shots.join(', ') || '无'}]`);
      await selectProject(activeProject.project_id);
      setDeckView('script');
    } catch (err) {
      notify(`VSDL 校验未通过：${err.message}`);
    }
  }

  async function triggerV1Render(stage) {
    if (!activeProject) return notify('请先创建或选择工程');
    try {
      const dualMaster = Boolean(q('vasDualMasterCheck')?.checked);
      const endpoint = stage === 'final' ? 'render' : 'preview';
      const job = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dual_master: dualMaster }),
      });
      const modeLabel = `${dualMaster ? '中英双母带独立成片 · ' : ''}${stage === 'final' ? '1080×1920 终渲' : '540×960 预览'}`;
      notify(`已加入渲染队列 (${modeLabel} · ${job.job_id})`);
      pollV1Job(job.job_id);
    } catch (err) {
      notify(`提交渲染失败：${err.message}`);
    }
  }

  function pollV1Job(jobId) {
    clearInterval(activeJobTimer);
    const bar = q('vasJobBanner');
    bar.hidden = false;
    activeJobTimer = setInterval(async () => {
      try {
        const j = await v1Api(`/v1/jobs/${encodeURIComponent(jobId)}`);
        bar.textContent = `渲染任务 ${j.job_id} [${j.stage}] · ${j.status} (${Math.round(j.progress || 0)}%) — ${j.message || ''}`;
        if (j.status === 'COMPLETED' || j.status === 'FAILED') {
          clearInterval(activeJobTimer);
          if (activeProject) await selectProject(activeProject.project_id);
        }
      } catch (_) {
        clearInterval(activeJobTimer);
      }
    }, 2000);
  }

  async function loadAssetBrowser() {
    const query = q('vasAssetSearchInput').value.trim();
    const type = q('vasAssetTypeSelect').value || null;
    const styleFilter = q('vasAssetStyleSelect')?.value || '';
    const commercial_only = q('vasCommercialOnly').checked;
    const res = await v1Api('/v1/assets/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, type, commercial_only, limit: 150 }),
    });
    let items = res.items || [];
    const isItem2d = a => a.rig_profile === 'npr_biped_v1' || /npr|25d|2\.5d|ghibli|vrm|anime|cel_shaded/i.test(`${a.asset_id} ${(a.tags || []).join(' ')}`);
    if (styleFilter === '2d_npr') items = items.filter(isItem2d);
    if (styleFilter === '3d_voxel') items = items.filter(a => !isItem2d(a));
    const motions = res.motion_clips || [];
    q('vasAssetStats').textContent = `模型 ${items.length} 项 · 动作 ${res.motion_clips_count} 个`;

    const typeLabels = { character: '角色', environment: '场景', prop: '道具' };
    q('vasAssetsGrid').innerHTML = items.map(a => {
      const comm = a.license?.commercial_use;
      const is2d = isItem2d(a);
      const anchors = Object.keys(a.anchors || {});
      const canSwap = activeProject && activeVsdl && (a.type === 'character' || a.type === 'environment');
      const thumbUrl = a.thumbnail_url || `/v1/assets/${encodeURIComponent(a.asset_id)}/thumbnail`;
      return `
        <article class="vas-asset-card">
          <div class="vas-asset-thumb">
            <img src="${esc(thumbUrl)}" alt="${esc(a.asset_id)}" loading="lazy">
            <div class="vas-asset-head">
              <span class="lp-pipe-badge ${is2d ? 'is-2d' : 'is-3d'}">${is2d ? '🎨 2D/NPR' : '🧊 3D体素'} · ${esc(typeLabels[a.type] || a.type)}</span>
              <span class="vas-badge ${comm ? 'vas-badge-hit' : 'vas-badge-miss'}">${esc(a.license?.type || 'Custom')}</span>
            </div>
          </div>
          <div class="vas-asset-body">
            <strong class="vas-asset-name" title="${esc(a.asset_id)}">${esc(a.asset_id)}</strong>
            <code class="vas-uri-pill" title="${esc(a.uri)}">${esc(a.uri)}</code>
            <div class="vas-asset-meta">
              <span>锚点: ${esc(anchors.join(', ') || '无')}</span>
              <span>SHA: ${esc(a.content_sha256.slice(0, 10))}…</span>
            </div>
            ${canSwap ? `<button type="button" class="button button-small button-quiet button-wide js-swap-asset" data-type="${esc(a.type)}" data-uri="${esc(a.uri)}">替换至当前工程</button>` : ''}
          </div>
        </article>
      `;
    }).join('');

    q('vasAssetsGrid').querySelectorAll('.js-swap-asset').forEach(btn => {
      btn.addEventListener('click', async () => {
        const targetRef = (activeVsdl?.assets || []).find(x => x.type === btn.dataset.type);
        if (!targetRef) return;
        try {
          await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/swap-asset`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ asset_ref_id: targetRef.id, new_asset_uri: btn.dataset.uri }),
          });
          notify(`资产已替换：${targetRef.id} → ${btn.dataset.uri}`);
          switchV1Subtab('project');
          await selectProject(activeProject.project_id);
        } catch (err) {
          notify(`替换失败：${err.message}`);
        }
      });
    });

    q('vasMotionsGrid').innerHTML = motions.map(m => `
      <div class="vas-motion-chip">
        <strong>${esc(m.clip_id)}</strong>
        <small>${esc(m.category || 'motion')} · ${m.cycle_frames}f · ${m.body_mask || 'full'}${m.requires_anchor ? ' · 需锚点' : ''}</small>
      </div>
    `).join('');
  }

  async function loadTelemetry() {
    try {
      const man = await v1Api('/v1/agent/manifest');
      const hub = q('vasAgentHubSummary');
      if (hub && man) {
        const agentsBadges = (man.supported_agents || []).map(a => `<span class="vas-badge vas-badge-hit">✓ ${esc(a)}</span>`).join(' ');
        const cliRows = (man.cli_examples || []).map(cmd => `<div style="margin-bottom:4px"><code>${esc(cmd)}</code></div>`).join('');
        const mcpRows = (man.mcp_tools || []).map(t => `
          <tr>
            <td><code>${esc(t.name)}</code></td>
            <td>${esc(t.description)}</td>
          </tr>
        `).join('');
        hub.innerHTML = `
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:.85rem">${agentsBadges}</div>
          <div class="vas-kpi-grid" style="margin-bottom:.95rem">
            <div class="vas-kpi"><span>统一 JSON CLI 入口</span><strong><code>python studio.py --json</code></strong></div>
            <div class="vas-kpi"><span>标准 MCP Server 协议</span><strong><code>.mcp.json</code> · ${man.mcp_tools?.length || 11} Tools</strong></div>
            <div class="vas-kpi"><span>跨 Agent 自发现规范</span><strong><code>AGENTS.md</code> + <code>CLAUDE.md</code></strong></div>
            <div class="vas-kpi"><span>Web 导演台职责边界</span><strong>审片 · 资产声纹 · 全局设置</strong></div>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1.2fr;gap:1rem;align-items:start">
            <div class="vas-settings-block" style="margin:0">
              <h4 style="margin:0 0 .5rem">任意 Agent / 终端零配置命令示例</h4>
              <div style="font-size:.76rem;line-height:1.6">${cliRows}</div>
              <p class="muted" style="margin:.55rem 0 0"><small>提示：无论您在 Claude Code、Codex 还是 Antigravity 中生成或修订了分镜，点击顶部「🔄 同步磁盘」即可在 Web 画布实时审片。</small></p>
            </div>
            <div class="vas-table-wrap" style="max-height:240px;overflow-y:auto">
              <table class="vas-table">
                <thead><tr><th>MCP Tool 名称</th><th>标准化能力说明</th></tr></thead>
                <tbody>${mcpRows}</tbody>
              </table>
            </div>
          </div>
        `;
      }
    } catch (_) { /* ignore if agent manifest unavailable */ }

    const data = await v1Api('/v1/telemetry/summary');
    const sec = data.security_and_license_audit || {};
    q('vasSecuritySummary').innerHTML = `
      <div class="vas-kpi-grid">
        <div class="vas-kpi"><span>沙箱与路径边界审计</span><strong>${sec.passed ? 'PASSED · 全绿' : '需关注'}</strong></div>
        <div class="vas-kpi"><span>SHA-256 完整性校验</span><strong>${sec.hash_verified_assets} / ${sec.total_assets_scanned}</strong></div>
        <div class="vas-kpi"><span>CC0 原创商用安全资产</span><strong>${sec.commercial_safe_assets} 项 (100%)</strong></div>
        <div class="vas-kpi"><span>ADR-010 零任意代码执行</span><strong>${sec.adr010_no_arbitrary_exec ? '已锁定验证' : '异常'}</strong></div>
      </div>
    `;
    const runs = data.measured_render_benchmarks || [];
    q('vasBenchmarksTable').innerHTML = runs.length ? `
      <table class="vas-table">
        <thead>
          <tr>
            <th>工程标识</th>
            <th>画幅分辨率</th>
            <th>总帧数</th>
            <th>单帧 P50 / P95</th>
            <th>总 GPU 耗时</th>
            <th>缓存命中状态</th>
            <th>成片体积</th>
          </tr>
        </thead>
        <tbody>
          ${runs.map(r => `
            <tr>
              <td><strong>${esc(r.project_id || '-')}</strong></td>
              <td>${(r.resolution || []).join(' × ')}</td>
              <td>${r.duration_frames || '-'}</td>
              <td><code>${r.median_frame_sec}s / ${r.p95_frame_sec}s</code></td>
              <td><strong>${r.total_gpu_sec}s</strong></td>
              <td><span class="vas-badge vas-badge-hit">${r.cache_hits} HIT</span> <span class="vas-badge vas-badge-miss">${r.cache_misses} MISS</span></td>
              <td>${((r.film_mp4_bytes || 0) / 1048576).toFixed(2)} MB</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    ` : '<p class="muted">暂无实测渲染基准数据</p>';
  }

  function bindEvents() {
    if (!q('vasStudioShell')) return;
    for (const key of ['hub', 'project', 'casting', 'assets', 'settings']) {
      q(`vasTab_${key}`)?.addEventListener('click', () => switchV1Subtab(key));
    }

    // Segmented Sub-Tabs inside Assets Pillar
    document.querySelectorAll('.js-asset-subtab').forEach(btn => {
      btn.addEventListener('click', () => {
        const sub = btn.dataset.asub;
        document.querySelectorAll('.js-asset-subtab').forEach(b => b.classList.toggle('is-active', b.dataset.asub === sub));
        for (const k of ['models', 'audio', 'source_art', 'motions']) {
          const sec = q(`lpAssetSub_${k}`);
          if (sec) sec.hidden = k !== sub;
        }
        if (sub === 'audio') window.VASHubLibrary?.loadUniversalAudioLibrary?.();
        if (sub === 'source_art') window.VASHubLibrary?.load2DSourceArtLibrary?.();
      });
    });

    q('lpToggleSidebarBtn')?.addEventListener('click', () => {
      const sb = q('lpOutlineSidebar');
      if (sb) sb.hidden = !sb.hidden;
      if (currentDeckView === 'canvas' && window.VASInfiniteCanvas) {
        setTimeout(() => window.VASInfiniteCanvas.fitToScreen(), 50);
      }
    });

    q('vasViewScriptBtn')?.addEventListener('click', () => setDeckView('script'));
    q('vasViewCanvasBtn')?.addEventListener('click', () => setDeckView('canvas'));
    q('vasViewTableBtn')?.addEventListener('click', () => setDeckView('table'));
    q('vasViewYamlBtn')?.addEventListener('click', () => setDeckView('yaml'));
    q('vasSyncAgentDiskBtn')?.addEventListener('click', () => syncAgentDiskProjects(true));
    q('vasSyncAgentDiskHubBtn')?.addEventListener('click', () => syncAgentDiskProjects(true));
    q('vasProjectSelect').addEventListener('change', e => selectProject(e.target.value));
    q('vasNewProjBtn')?.addEventListener('click', () => openBriefDialog(true));
    q('vasEditBriefBtn')?.addEventListener('click', () => openBriefDialog(false));
    q('closeBriefDialogBtn')?.addEventListener('click', () => q('vasBriefDialog')?.close());

    // Render Delivery Popover Menu
    q('vasOpenRenderMenuBtn')?.addEventListener('click', e => {
      e.stopPropagation();
      const pop = q('vasRenderMenuPopover');
      if (pop) pop.hidden = !pop.hidden;
    });
    document.addEventListener('click', e => {
      const pop = q('vasRenderMenuPopover');
      if (pop && !pop.hidden && !pop.contains(e.target) && e.target !== q('vasOpenRenderMenuBtn')) {
        pop.hidden = true;
      }
    });

    // Floating Cinema Monitor & Synchronized Timeline
    const toggleTheater = (forceOpen) => {
      const dr = q('vasTheaterDrawer');
      if (!dr) return;
      dr.hidden = typeof forceOpen === 'boolean' ? !forceOpen : !dr.hidden;
      q('vasToggleMonitorBtn')?.classList.toggle('is-active', !dr.hidden);
    };
    q('vasToggleMonitorBtn')?.addEventListener('click', () => toggleTheater());
    q('vasCloseTheaterBtn')?.addEventListener('click', () => toggleTheater(false));
    q('vasTheaterTabVideoBtn')?.addEventListener('click', () => {
      q('vasTheaterPaneVideo').hidden = false;
      q('vasTheaterPaneRev').hidden = true;
      q('vasTheaterTabVideoBtn').classList.add('is-active');
      q('vasTheaterTabRevBtn').classList.remove('is-active');
    });
    q('vasTheaterTabRevBtn')?.addEventListener('click', () => {
      q('vasTheaterPaneVideo').hidden = true;
      q('vasTheaterPaneRev').hidden = false;
      q('vasTheaterTabVideoBtn').classList.remove('is-active');
      q('vasTheaterTabRevBtn').classList.add('is-active');
    });
    window.addEventListener('keydown', e => {
      const tag = (e.target?.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.target?.isContentEditable) return;
      if (e.key === 'm' || e.key === 'M') {
        e.preventDefault();
        toggleTheater();
      }
    });

    q('vasVideoPlayer')?.addEventListener('timeupdate', () => {
      const vid = q('vasVideoPlayer');
      if (!vid || !activeVsdl) return;
      const t = vid.currentTime || 0;
      const fps = activeVsdl.film?.fps || 24;
      if (q('vasTimecodeReadout')) q('vasTimecodeReadout').textContent = formatSmpte(t, fps);
      window.VASInfiniteCanvas?.highlightPlayingShot(t);
      const segs = q('vasTimelineStrip')?.querySelectorAll('.sp-tl-seg') || [];
      let activeId = '—';
      segs.forEach(seg => {
        const s0 = parseFloat(seg.dataset.start || '0');
        const s1 = parseFloat(seg.dataset.end || '0');
        const on = t >= s0 && t < s1;
        seg.classList.toggle('is-active', on);
        if (on) activeId = seg.dataset.shot;
      });
      if (q('vasActivePlayingShotLbl')) q('vasActivePlayingShotLbl').textContent = activeId;
      document.querySelectorAll('.lp-shot-card').forEach(card => {
        card.classList.toggle('is-playing-now', card.dataset.shotId === activeId);
      });
    });

    document.querySelectorAll('.vas-chip-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        q('vasTitleInput').value = p.title;
        q('vasPromptInput').value = p.prompt;
        q('vasDurationSelect').value = p.duration;
        q('vasCharSelect').value = p.char;
        q('vasEnvSelect').value = p.env;
        q('vasCreateNewCheck').checked = true;
        notify(`已载入「${p.title}」预设模板`);
      });
    });

    const skillMap = {
      squared_cinematic: 'Squared Media 叙事电影导演 + Disney 12 法则体素 K 帧动画师（预备蓄力 · 14% 过冲回弹 · 脊柱/头部 2 帧重叠跟随 · 柔和手持呼吸感）',
      action_choreography: 'Black Plasma 高燃动作张力导演（广角急推 K 帧 · ±5.5° Dutch Roll 倾斜构图 · 22% 强力爆发过冲 · 3 帧重叠跟随）',
      suspense_thriller: '希区柯克悬疑滑动变焦导演（高潮镜头自动生成 Dolly-Zoom 滑动变焦 · 2 帧极速瞳孔微跳 · 浅景深剪影反差）',
    };
    q('vasDirectorSkillSelect')?.addEventListener('change', e => {
      const span = q('vasSkillHighlights')?.querySelector('span');
      if (span && skillMap[e.target.value]) span.textContent = skillMap[e.target.value];
    });

    q('vasPlanBtn').addEventListener('click', createAndPlanProject);
    q('vasSaveYamlBtn').addEventListener('click', saveManualVsdl);
    q('vasPreviewBtn').addEventListener('click', () => triggerV1Render('preview'));
    q('vasFinalRenderBtn').addEventListener('click', () => triggerV1Render('final'));
    q('vasSwitchMasterZhBtn')?.addEventListener('click', () => {
      activeMasterLang = 'zh';
      updateMediaPlayers();
    });
    q('vasSwitchMasterEnBtn')?.addEventListener('click', () => {
      activeMasterLang = 'en';
      updateMediaPlayers();
    });
    q('vasAssetSearchBtn').addEventListener('click', loadAssetBrowser);
    q('vasAssetTypeSelect').addEventListener('change', loadAssetBrowser);
    q('vasAssetStyleSelect')?.addEventListener('change', loadAssetBrowser);
    q('vasCommercialOnly').addEventListener('change', loadAssetBrowser);

    // Minecraft Save (.mca) & Mineways (.obj) Import Dialog
    const mcDialog = q('vasMcImportDialog');
    if (mcDialog) {
      q('vasOpenMcImportBtn')?.addEventListener('click', () => {
        q('mcImportStatus').hidden = true;
        mcDialog.showModal();
      });
      q('closeMcImportBtn')?.addEventListener('click', () => mcDialog.close());
      // Prevent accidental backdrop-click dismissal so typed paths are never lost
      mcDialog.addEventListener('cancel', e => e.preventDefault());
      q('vasFillSampleMcBtn')?.addEventListener('click', () => {
        q('mcSourcePath').value = 'examples/mc-anvil-sample';
        q('mcAssetId').value = 'mc_village_outpost_01';
        q('mcBboxInput').value = '0,64,0,15,75,15';
        q('mcMoodSelect').value = 'night_fog';
      });
      q('submitMcImportBtn')?.addEventListener('click', async () => {
        const btn = q('submitMcImportBtn');
        const st = q('mcImportStatus');
        const bboxNums = q('mcBboxInput').value.split(',').map(s => parseInt(s.trim(), 10));
        if (bboxNums.length !== 6 || bboxNums.some(Number.isNaN)) {
          st.textContent = '区块坐标需填写 6 个逗号分隔整数：X1,Y1,Z1,X2,Y2,Z2';
          st.hidden = false;
          return;
        }
        btn.disabled = true;
        btn.textContent = '正在解析转换至 Blender…';
        st.textContent = '正在读取区块 / Mineways 图集并在无头 Blender 5.3 中打包像素发光场景…';
        st.hidden = false;
        try {
          const res = await v1Api('/v1/assets/import-minecraft', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              source_path: q('mcSourcePath').value.trim(),
              asset_id: q('mcAssetId').value.trim(),
              bbox: bboxNums,
              mood: q('mcMoodSelect').value,
              build_blend: true,
              commercial_use: q('mcCommercialCheck').checked,
            }),
          });
          // Append newly imported scene into Tab 1 environment selector if not already present
          const envSel = q('vasEnvSelect');
          if (envSel && ![...envSel.options].some(o => o.value === res.asset_id)) {
            envSel.add(new Option(`MC 导入 · ${res.asset_id}`, res.asset_id));
          }
          if (!res.commercial_use) q('vasCommercialOnly').checked = false;
          await loadAssetBrowser();
          mcDialog.close();
          notify(`Minecraft 世界「${res.asset_id}」导入成功 (${res.backend_used} · ${res.face_count} 面)`);
        } catch (err) {
          st.textContent = `导入失败：${err.message}`;
          st.hidden = false;
        } finally {
          btn.disabled = false;
          btn.textContent = '开始导入并转换';
        }
      });
    }

    // 64x64 / 64x32 Skin PNG -> 3D Rigged Character Factory Dialog
    const skinDialog = q('vasSkinImportDialog');
    if (skinDialog) {
      let forceSampleSkin = false;
      q('vasOpenSkinImportBtn')?.addEventListener('click', () => {
        q('skinImportStatus').hidden = true;
        forceSampleSkin = false;
        skinDialog.showModal();
      });
      q('closeSkinImportBtn')?.addEventListener('click', () => skinDialog.close());
      skinDialog.addEventListener('cancel', e => e.preventDefault());
      q('vasUseSampleSkinBtn')?.addEventListener('click', () => {
        forceSampleSkin = true;
        q('skinAssetIdInput').value = 'custom_crown_hero_01';
        const st = q('skinImportStatus');
        st.textContent = '已选中内置 64×64 双层皇冠披风英雄皮肤，点击下方按钮即可生成 3D 角色！';
        st.hidden = false;
      });
      q('submitSkinImportBtn')?.addEventListener('click', async () => {
        const btn = q('submitSkinImportBtn');
        const st = q('skinImportStatus');
        const assetId = q('skinAssetIdInput').value.trim();
        const fileEl = q('skinFileInput');
        const fileObj = fileEl?.files?.[0] || null;
        btn.disabled = true;
        btn.textContent = '正在 Blender 5.3 挤出双层外甲与绑定骨骼…';
        st.textContent = '正在解析 64×64 UV、生成立体外层帽兜衣甲、绑定柔性骨骼并渲染影棚缩略图…';
        st.hidden = false;
        try {
          let skin_base64 = null;
          if (fileObj && !forceSampleSkin) {
            skin_base64 = await new Promise((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () => resolve(String(reader.result));
              reader.onerror = () => reject(new Error('读取皮肤 PNG 失败'));
              reader.readAsDataURL(fileObj);
            });
          }
          const res = await v1Api('/v1/assets/import-skin', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              asset_id: assetId,
              skin_base64,
              use_sample_hero_skin: !skin_base64,
              commercial_use: q('skinCommercialCheck').checked,
            }),
          });
          const charSel = q('vasCharSelect');
          if (charSel && ![...charSel.options].some(o => o.value === res.asset_id)) {
            charSel.add(new Option(`皮肤定制 · ${res.asset_id}`, res.asset_id));
          }
          await loadAssetBrowser();
          skinDialog.close();
          notify(`3D 角色「${res.asset_id}」自动造人完成！(双层立体外甲块: ${res.outer_shells_built})`);
        } catch (err) {
          st.textContent = `皮肤造人失败：${err.message}`;
          st.hidden = false;
        } finally {
          btn.disabled = false;
          btn.textContent = '✦ 立即生成 3D 绑定角色';
        }
      });
    }

    // Pure-PC .BVH Motion Capture Retargeter Dialog
    const bvhDialog = q('vasBvhImportDialog');
    if (bvhDialog) {
      let forceSampleBvh = false;
      q('vasOpenBvhImportBtn')?.addEventListener('click', () => {
        q('bvhImportStatus').hidden = true;
        forceSampleBvh = false;
        bvhDialog.showModal();
      });
      q('closeBvhImportBtn')?.addEventListener('click', () => bvhDialog.close());
      bvhDialog.addEventListener('cancel', e => e.preventDefault());
      q('vasUseSampleBvhBtn')?.addEventListener('click', () => {
        forceSampleBvh = true;
        q('bvhClipIdInput').value = 'mocap_heroic_combo_01';
        const st = q('bvhImportStatus');
        st.textContent = '已选中内置 30fps 多关节连斩 .BVH 动捕示例，点击下方按钮即可重定向入库！';
        st.hidden = false;
      });
      q('submitBvhImportBtn')?.addEventListener('click', async () => {
        const btn = q('submitBvhImportBtn');
        const st = q('bvhImportStatus');
        const clipId = q('bvhClipIdInput').value.trim();
        const fileObj = q('bvhFileInput')?.files?.[0] || null;
        btn.disabled = true;
        btn.textContent = '正在重定向骨骼比例与滤波…';
        st.textContent = '正在解析 BVH 层级、匹配 0.675m 腿长比例并消除滑步抖动…';
        st.hidden = false;
        try {
          let bvh_text = null;
          if (fileObj && !forceSampleBvh) {
            bvh_text = await fileObj.text();
          }
          const res = await v1Api('/v1/assets/import-bvh', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              clip_id: clipId,
              bvh_text,
              use_sample_bvh: !bvh_text,
              loop: q('bvhLoopCheck').checked,
            }),
          });
          await loadAssetBrowser();
          bvhDialog.close();
          notify(`动捕片段「${res.clip_id}」重定向成功！(${res.frame_count} 帧 · 覆盖 ${res.bones_retargeted.length} 根骨骼)`);
        } catch (err) {
          st.textContent = `动捕导入失败：${err.message}`;
          st.hidden = false;
        } finally {
          btn.disabled = false;
          btn.textContent = '✦ 立即重定向并入库';
        }
      });
    }

    // ElevenLabs Voice Fetcher + AI SFX & Music Workshop
    q('fetchElevenVoicesBtn')?.addEventListener('click', async () => {
      const btn = q('fetchElevenVoicesBtn');
      btn.disabled = true;
      btn.textContent = '拉取中…';
      try {
        const res = await v1Api('/v1/audio/elevenlabs/voices');
        if (!res.configured) {
          notify('请先粘贴 ElevenLabs API 密钥并点击底部「✓ 保存全部设置」，然后再拉取音色');
          return;
        }
        const dl = q('elevenVoiceDatalist');
        if (dl) {
          dl.innerHTML = (res.voices || []).map(v =>
            `<option value="${esc(v.voice_id)}">${esc(v.name)} (${esc(v.category)})</option>`
          ).join('');
        }
        const qBadge = q('elevenQuotaBadge');
        if (qBadge && res.subscription?.character_limit) {
          qBadge.textContent = `剩余额度: ${res.subscription.remaining_characters.toLocaleString()} / ${res.subscription.character_limit.toLocaleString()} 字符`;
        }
        const details = q('elevenRoleMapDetails');
        if (details) details.open = true;
        notify(`已成功拉取 ${res.count} 个 ElevenLabs 音色！点击角色输入框即可下拉选择`);
      } catch (err) {
        notify(`拉取失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '🔄 拉取音色';
      }
    });

    q('elGenSfxBtn')?.addEventListener('click', async () => {
      const btn = q('elGenSfxBtn');
      const player = q('elSfxPreviewPlayer');
      btn.disabled = true;
      btn.textContent = '🔊 ElevenLabs 生成中…';
      try {
        const res = await v1Api('/v1/audio/elevenlabs/generate-sfx', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            sfx_id: q('elSfxIdInput').value.trim(),
            prompt: q('elSfxPromptInput').value.trim(),
            duration_seconds: parseFloat(q('elSfxDurInput').value) || 3.5,
            loop: Boolean(q('elSfxLoopCheck').checked),
          }),
        });
        if (player) {
          player.src = res.audio_url;
          player.hidden = false;
          player.play().catch(() => {});
        }
        notify(`音效「${res.sfx_id}」已就绪 (${res.cached ? '命中本地缓存 0 扣费' : '新生成落盘'})，可在分镜事件直接引用！`);
      } catch (err) {
        notify(`音效生成失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '✨ 生成并入库音效';
      }
    });

    q('elGenMusicBtn')?.addEventListener('click', async () => {
      const btn = q('elGenMusicBtn');
      const player = q('elMusicPreviewPlayer');
      const applyNow = Boolean(q('elMusicApplyCheck')?.checked) && activeProject?.project_id;
      btn.disabled = true;
      btn.textContent = '🎼 AI 谱曲合成中…';
      try {
        const res = await v1Api('/v1/audio/elevenlabs/generate-music', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            track_id: q('elMusicIdInput').value.trim(),
            prompt: q('elMusicPromptInput').value.trim(),
            duration_sec: parseFloat(q('elMusicDurInput').value) || 30.0,
            force_instrumental: true,
            apply_to_project_id: applyNow ? activeProject.project_id : null,
          }),
        });
        if (player) {
          player.src = res.audio_url;
          player.hidden = false;
          player.play().catch(() => {});
        }
        if (applyNow) {
          try {
            const rm = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/remaster-audio`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ bgm_asset: res.track_id, score_theme: 'none' }),
            });
            await selectProject(activeProject.project_id);
            notify(`原创配乐「${res.track_id}」生成并已秒级重混进成片 (${rm.measured_lufs} LUFS)！`);
            return;
          } catch (_) { /* project not yet rendered to MP4; binding saved in VSDL */ }
        }
        notify(`原创配乐「${res.track_id}」已写入 assets/bgm/ (${res.cached ? '命中缓存' : '新生成'})！`);
      } catch (err) {
        notify(`配乐生成失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '✨ 谱写原创配乐';
      }
    });

    q('vasRemasterAudioBtn')?.addEventListener('click', async () => {
      if (!activeProject) {
        notify('请先选择一个已渲染的工程');
        return;
      }
      const btn = q('vasRemasterAudioBtn');
      btn.disabled = true;
      btn.textContent = '♫ 神经配音与混响合成中…';
      try {
        const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/remaster-audio`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({}),
        });
        notify(`音轨重混完成！综合响度 ${res.measured_lufs} LUFS · 对白 ${res.dialogue_shots} 镜`);
        await selectProject(activeProject.project_id);
      } catch (err) {
        notify(`重混音轨失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '♫ 秒级重混音轨';
      }
    });

    q('vasVisualCriticBtn')?.addEventListener('click', async () => {
      if (!activeProject) {
        notify('请先选择一个工程');
        return;
      }
      const btn = q('vasVisualCriticBtn');
      btn.disabled = true;
      btn.textContent = '👁️ 审片分析中…';
      try {
        const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/critic-review`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ auto_repair: true }),
        });
        const repCnt = (res.repaired_shots || []).length;
        notify(`视觉导演审片完成：全片均分 ${res.average_score} / 100 · ${repCnt ? `已自动修正 ${repCnt} 镜机位 (${res.repaired_shots.join(', ')})` : '全部镜头构图与曝光达标 ✓'}`);
        if (repCnt > 0) await selectProject(activeProject.project_id);
      } catch (err) {
        notify(`视觉审片失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '👁️ 视觉导演自审';
      }
    });

    q('vasExtractVideoMocapBtn')?.addEventListener('click', () => {
      q('vasVideoMocapFileInput')?.click();
    });

    q('vasVideoMocapFileInput')?.addEventListener('change', async (ev) => {
      const f = ev.target.files?.[0];
      if (!f) return;
      const btn = q('vasExtractVideoMocapBtn');
      btn.disabled = true;
      btn.textContent = '🎬 提取 3D 动作中…';
      try {
        const b64 = await new Promise((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => resolve(String(r.result || ''));
          r.onerror = () => reject(new Error('文件读取失败'));
          r.readAsDataURL(f);
        });
        const stem = f.name.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_]+/g, '_').toLowerCase().slice(0, 32) || 'video_mocap_01';
        const res = await v1Api('/v1/assets/extract-video-motion', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ clip_id: `vid_${stem}`, video_base64: b64, max_seconds: 6.0 }),
        });
        await loadAssetBrowser();
        notify(`已从视频提取 3D 动作「${res.clip_id}」(${res.frame_count} 帧 · 能量峰值 ${res.peak_motion_energy})！`);
      } catch (err) {
        notify(`视频动作提取失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '🎬 视频提 .BVH 动作';
        ev.target.value = '';
      }
    });

    window.__vasBridge = {
      reloadActiveProject: async () => {
        if (activeProject) await selectProject(activeProject.project_id);
      },
      refreshProjectListOnly: async () => {
        const res = await v1Api('/v1/projects');
        v1Projects = res.items || [];
        renderProjectSelect();
      },
      openProjectInStudio: async (pid) => {
        switchV1Subtab('project');
        await selectProject(pid);
      },
      getActiveProjectId: () => activeProject?.project_id || null,
      openNewFilmPreset: (presetKey) => {
        const p = PRESETS[presetKey];
        if (p) {
          q('vasTitleInput').value = p.title;
          q('vasPromptInput').value = p.prompt;
          q('vasDurationSelect').value = p.duration;
          q('vasCharSelect').value = p.char;
          q('vasEnvSelect').value = p.env;
        }
        openBriefDialog(true);
      },
      syncDiskProjects: () => syncAgentDiskProjects(true),
      reloadAssetGrid: () => loadAssetBrowser(),
      onCanvasGraphUpdated: () => {
        if (currentDeckView === 'table') renderLaperTable();
        if (currentDeckView === 'script') renderLaperScriptFlow();
      },
      seekMonitorToSec: (sec) => {
        const dr = q('vasTheaterDrawer');
        if (dr) dr.hidden = false;
        q('vasToggleMonitorBtn')?.classList.add('is-active');
        if (q('vasTheaterPaneVideo')) q('vasTheaterPaneVideo').hidden = false;
        if (q('vasTheaterPaneRev')) q('vasTheaterPaneRev').hidden = true;
        q('vasTheaterTabVideoBtn')?.classList.add('is-active');
        q('vasTheaterTabRevBtn')?.classList.remove('is-active');

        const vid = q('vasVideoPlayer');
        if (vid && vid.src && !vid.hidden) {
          vid.currentTime = Math.max(0, Number(sec) || 0);
          vid.play().catch(() => {});
        } else {
          notify('当前工程尚未合成全片视频，可先在分镜卡点击「⚡ 速写」预览单帧或点击右上角渲染出片');
        }
      },
      notify,
    };

    async function refreshRenderChannelStatus() {
      try {
        const st = await v1Api('/v1/render-channels/status');
        const sel = q('vasRenderChannelSelect');
        if (sel && st.active_mode) sel.value = st.active_mode;
        const badge = q('vasDriveSyncBadge');
        if (badge && st.colab_drive) {
          if (st.colab_drive.drive_mounted) {
            badge.textContent = `✓ Google Drive 已挂载 (${st.colab_drive.active_sync_dir})`;
          } else if (st.colab_drive.drive_fs_installed) {
            badge.textContent = 'Google Drive 已安装（启动桌面端即可自动同步）';
          } else {
            badge.textContent = '本地离线打包模式';
          }
        }
      } catch (_) { /* ignore initial status probe failure */ }
    }

    q('vasRenderChannelSelect')?.addEventListener('change', async (ev) => {
      const mode = ev.target.value;
      try {
        const st = await v1Api('/v1/render-channels/config', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode }),
        });
        notify(`渲染渠道已切换为：${st.active_mode}`);
      } catch (err) {
        notify(`切换渠道失败：${err.message}`);
      }
    });

    q('vasColabExportBtn')?.addEventListener('click', async () => {
      if (!activeProject) {
        notify('请先选择一个工程');
        return;
      }
      const btn = q('vasColabExportBtn');
      btn.disabled = true;
      btn.textContent = '☁️ 烘焙配音与打包中…';
      try {
        const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/colab/export`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ include_cached_shots: false }),
        });
        await refreshRenderChannelStatus();
        if (res.synced_to_drive_job_dir) {
          notify(`已自动投递至 Google Drive (${res.shots_exported.length} 镜 · ${res.bundle_size_mb} MB)！直接在 Colab 打开 .ipynb 选 L4 运行即可`);
        } else {
          window.open(res.download_notebook_url, '_blank');
          window.open(res.download_bundle_url, '_blank');
          notify(`已生成 Colab 加速包 (${res.bundle_size_mb} MB)！请启动 Google Drive 桌面端或直接上传下载的 zip 与 ipynb`);
        }
      } catch (err) {
        notify(`导出 Colab 渲染包失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '☁️ 投递 Colab 渲染包';
      }
    });

    q('vasColabImportBtn')?.addEventListener('click', async () => {
      if (!activeProject) {
        notify('请先选择一个工程');
        return;
      }
      const btn = q('vasColabImportBtn');
      btn.disabled = true;
      btn.textContent = '📥 同步校验与终混中…';
      try {
        const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/colab/import`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({}),
        });
        await selectProject(activeProject.project_id);
        notify(`成功从 Google Drive 拉回 ${res.imported_shots.length} 镜${res.finalized_film ? ' 并已秒级压制 1080p 成片！' : '（部分分镜待完成）'}`);
      } catch (err) {
        if (String(err.message || '').includes('尚未在 Google Drive')) {
          q('vasColabZipFileInput')?.click();
          notify('Google Drive 同步目录暂未检测到结果包，可手动选择下载的 colab_results_*.zip 导入');
        } else {
          notify(`拉回 Colab 结果失败：${err.message}`);
        }
      } finally {
        btn.disabled = false;
        btn.textContent = '📥 从 Drive 拉回成片';
      }
    });

    q('vasColabZipFileInput')?.addEventListener('change', async (ev) => {
      const f = ev.target.files?.[0];
      if (!f || !activeProject) return;
      const btn = q('vasColabImportBtn');
      btn.disabled = true;
      btn.textContent = '📥 导入 zip 终混中…';
      try {
        const b64 = await new Promise((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => resolve(String(r.result || ''));
          r.onerror = () => reject(new Error('文件读取失败'));
          r.readAsDataURL(f);
        });
        const res = await v1Api(`/v1/projects/${encodeURIComponent(activeProject.project_id)}/colab/import`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ result_zip_base64: b64 }),
        });
        await selectProject(activeProject.project_id);
        notify(`已导入 ${res.imported_shots.length} 镜并合成最终成片！`);
      } catch (err) {
        notify(`手动导入失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '📥 从 Drive 拉回成片';
        ev.target.value = '';
      }
    });

    refreshRenderChannelStatus();
    refreshV1All();
  }

  document.addEventListener('DOMContentLoaded', bindEvents);
})();
