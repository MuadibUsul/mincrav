/* ==========================================================================
   Voxel Studio PRO — Industrial Spatial Storyboard & Review Canvas (`infinite_canvas.js`)
   Inspired by Google Stitch & Laper.ai:
   - Trackpad 2-Finger Pan vs Pinch/Wheel Cursor-Centered Zoom (`0.18x .. 2.20x`)
   - 3-Tier Semantic Zoom LOD (`macro` | `standard` | `detail`)
   - Magnetic Alignment Snap Laser Guides (8px threshold)
   - Rubber-Band Marquee Multi-Select & Multi-Card Batch Drag
   - SMPTE Timecodes, 180° Continuity Guard Badges & Live Video Playhead Sync
   - Inline Doubao-Seed-TTS-3.0 (`seed-tts-3.0`) Real-Time Line Audition in Inspector
   ========================================================================== */
(() => {
  const q = id => document.getElementById(id);

  const VOICE_OPTIONS = [
    ['', '自动匹配豆包 3.0 角色声纹 (Auto)'],
    ['hero_young', '青年主角 · 23岁电影干音锚点 (shonen_protagonist)'],
    ['blacksmith_heavy', '历战长者 · 浑厚沧桑男中低音 (m191_uranus)'],
    ['warlord_deep', '深渊反派 · 冰冷压迫男低音 (ruyayichen_uranus)'],
    ['ranger_female', '干练女主 · 清亮果敢女声 (vv_uranus)'],
    ['scholar_mage', '温润智者 · 沉稳学者男声'],
    ['narrator_epic', '史诗旁白 · 纪录片磁性低音'],
    ['knight_vanguard', '重甲骑士 · 面甲共鸣声线'],
  ];

  const ENV_OPTIONS = [
    ['fortress_gate_011', '暮色双塔要塞 · fortress_gate_011'],
    ['cabin_wood_001', '雨夜红门木屋 · cabin_wood_001'],
    ['forest_clearing_002', '迷雾林间空地 · forest_clearing_002'],
    ['ancient_ruins_005', '古老祭坛遗迹 · ancient_ruins_005'],
    ['crimson_hall_006', '深红门后大殿 · crimson_hall_006'],
    ['stone_watchtower_003', '石砌瞭望塔 · stone_watchtower_003'],
    ['village_square_004', '古村水井广场 · village_square_004'],
    ['wooden_bridge_ravine_007', '峡谷木桥 · wooden_bridge_ravine_007'],
    ['snowy_outpost_008', '雪山哨所 · snowy_outpost_008'],
    ['harbor_dock_009', '迷雾木码头 · harbor_dock_009'],
    ['library_sanctum_010', '体素藏书阁 · library_sanctum_010'],
  ];

  const RIG_OPTIONS = [
    ['manual', '手动自由机位 (Manual XYZ)'],
    ['establishing_dolly', '远景建立推镜 (Establishing Dolly)'],
    ['lead_follow', '正前方导引跟拍 (Lead Follow)'],
    ['follow_behind', '背影越肩跟随 (Follow Behind)'],
    ['two_shot', '双人对手戏同框 (Two-Shot)'],
    ['ots_dialogue', '双人过肩正反打 (OTS 180°轴线)'],
    ['ots_anchor', '过肩目标凝视 (OTS Anchor)'],
    ['close_up_reaction', '情绪面部特写 (Close-Up Reaction)'],
    ['portal_reveal_ots', '推门揭示过肩 (Portal Reveal)'],
    ['orbit_hero', '英雄环绕升格 (Orbit Hero)'],
  ];

  const LIGHT_OPTIONS = [
    ['epic_godrays', '丁达尔体积神光 · epic_godrays'],
    ['golden_hour', '落日余晖金光 · golden_hour'],
    ['daylight_clear', '晴朗通透日光 · daylight_clear'],
    ['night_rain', '暗夜冷蓝雨雾 · night_rain'],
    ['snow_overcast', '极寒阴云雪原 · snow_overcast'],
    ['interior_red_glow', '室内深红秘境 · interior_red_glow'],
  ];

  const MOTION_OPTIONS = [
    'idle', 'walk', 'walk_slow', 'run', 'sword_slash_combo', 'heavy_overhead_strike',
    'shield_block_impact', 'draw_bow_aim', 'shoot_arrow', 'cast_arcane_spell',
    'ride_mount_gallop', 'brace_wind', 'sow_rally_war_cry', 'stalk_menace',
    'ominous_levitate', 'lantern_scan', 'talk_gesture', 'point_forward',
    'nod', 'shake_head', 'look_at', 'look_back', 'hesitate', 'turn', 'step_back',
    'reach', 'open_door', 'hold_lantern', 'startle', 'sigh', 'cheer',
  ];

  const EMOTION_OPTIONS = [
    'determined', 'serious', 'cautious', 'whisper', 'mysterious', 'cold', 'solemn',
    'startled', 'surprised', 'angry', 'climax', 'smirk', 'relieved', 'sad', 'calm', 'neutral',
  ];

  let state = {
    projectId: null,
    graph: null,
    panX: 48,
    panY: 64,
    zoom: 0.72,
    toolMode: 'select', // 'select' | 'hand'
    selectedId: null,
    multiSelected: new Set(),
    inspectorTab: 'acting', // 'acting' | 'camera' | 'ai'
    playingShotId: null,
    isPanning: false,
    spaceDown: false,
    dragNode: null,
    marquee: null,
    saveTimer: null,
    isFullscreen: false,
  };

  function esc(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function toast(msg) {
    if (window.__vasBridge?.notify) window.__vasBridge.notify(msg);
  }

  async function api(url, opts = {}) {
    const r = await fetch(url, opts);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      const detail = d.detail;
      throw new Error(typeof detail === 'object' ? (detail.message || JSON.stringify(detail)) : (detail || `HTTP ${r.status}`));
    }
    return d;
  }

  function setToolMode(mode) {
    state.toolMode = mode === 'hand' ? 'hand' : 'select';
    q('icToolSelectBtn')?.classList.toggle('is-active', state.toolMode === 'select');
    q('icToolHandBtn')?.classList.toggle('is-active', state.toolMode === 'hand');
    q('icViewport')?.classList.toggle('is-select-mode', state.toolMode === 'select');
  }

  function updateOmniContextChip() {
    const chip = q('vasOmniContextChip');
    if (!chip) return;
    const node = state.graph?.nodes?.find(n => n.id === state.selectedId);
    if (!node) {
      chip.textContent = '@全片剧本';
    } else if (node.kind === 'shot') {
      chip.textContent = `@${node.shot_id}`;
    } else if (node.kind === 'scene') {
      chip.textContent = `@场次:${node.scene_id}`;
    } else {
      chip.textContent = '@剧本总纲';
    }
  }

  function applyTransform() {
    const world = q('icWorld');
    const vp = q('icViewport');
    if (!world || !vp) return;
    world.style.transform = `translate3d(${state.panX}px, ${state.panY}px, 0) scale(${state.zoom})`;

    // 3-Tier Semantic Zoom LOD (`macro` < 0.46 | `standard` | `detail` >= 0.95)
    const lod = state.zoom < 0.46 ? 'macro' : (state.zoom >= 0.95 ? 'detail' : 'standard');
    if (world.dataset.lod !== lod) {
      world.dataset.lod = lod;
    }

    const gridPx = Math.max(14, Math.round(28 * state.zoom));
    vp.style.backgroundSize = `${gridPx}px ${gridPx}px`;
    vp.style.backgroundPosition = `${Math.round(state.panX % gridPx)}px ${Math.round(state.panY % gridPx)}px`;
    const lbl = q('icZoomReadout');
    if (lbl) lbl.textContent = `${Math.round(state.zoom * 100)}%`;
    drawMinimap();
  }

  function zoomAround(newZoom, clientX, clientY) {
    const vp = q('icViewport');
    if (!vp) return;
    const rect = vp.getBoundingClientRect();
    const cx = clientX !== undefined ? (clientX - rect.left) : rect.width * 0.5;
    const cy = clientY !== undefined ? (clientY - rect.top) : rect.height * 0.5;
    const clamped = Math.max(0.18, Math.min(2.20, newZoom));
    const worldX = (cx - state.panX) / state.zoom;
    const worldY = (cy - state.panY) / state.zoom;
    state.zoom = clamped;
    state.panX = cx - worldX * state.zoom;
    state.panY = cy - worldY * state.zoom;
    applyTransform();
    scheduleSaveLayout();
  }

  function fitToScreen() {
    const vp = q('icViewport');
    if (!vp || !state.graph || !state.graph.nodes?.length) return;
    const rect = vp.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 80) return;

    const inspOpen = q('icInspector') && !q('icInspector').hidden;
    const usableW = Math.max(240, rect.width - (inspOpen ? 364 : 24) - 64);
    const usableH = Math.max(200, rect.height - 130);

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of state.graph.nodes) {
      minX = Math.min(minX, n.x);
      minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + (n.w || 300));
      maxY = Math.max(maxY, n.y + (n.h || 240));
    }
    for (const nt of (state.graph.notes || [])) {
      minX = Math.min(minX, nt.x);
      minY = Math.min(minY, nt.y);
      maxX = Math.max(maxX, nt.x + 230);
      maxY = Math.max(maxY, nt.y + 150);
    }
    const spanW = Math.max(400, maxX - minX + 100);
    const spanH = Math.max(300, maxY - minY + 100);
    const z = Math.max(0.22, Math.min(1.02, Math.min(usableW / spanW, usableH / spanH)));
    state.zoom = z;
    state.panX = Math.round(64 + (usableW - (maxX - minX) * z) * 0.5 - minX * z);
    state.panY = Math.round(56 + (usableH - (maxY - minY) * z) * 0.5 - minY * z);
    applyTransform();
  }

  function focusShotNode(shotId) {
    const node = state.graph?.nodes?.find(n => n.kind === 'shot' && n.shot_id === shotId);
    if (!node) return;
    state.selectedId = node.id;
    state.multiSelected = new Set([node.id]);
    q('icInspector')?.removeAttribute('hidden');
    updateSelectionClasses();
    renderInspector();
    updateOmniContextChip();
    const vp = q('icViewport');
    if (vp && vp.offsetParent !== null) {
      const rect = vp.getBoundingClientRect();
      if (rect.width > 100) {
        const targetZ = Math.max(state.zoom, 0.78);
        state.zoom = Math.min(1.05, targetZ);
        state.panX = Math.round((rect.width - 340) * 0.5 - (node.x + (node.w || 280) * 0.5) * state.zoom);
        state.panY = Math.round(rect.height * 0.5 - (node.y + (node.h || 240) * 0.5) * state.zoom);
        applyTransform();
      }
    }
  }

  function focusSceneLane(sceneId) {
    if (!state.graph?.nodes) return;
    if (!sceneId || sceneId === 'ALL') {
      fitToScreen();
      return;
    }
    const lane = state.graph.nodes.find(n => n.kind === 'scene' && n.scene_id === sceneId);
    const vp = q('icViewport');
    if (!lane) return;
    state.selectedId = lane.id;
    state.multiSelected = new Set([lane.id]);
    updateSelectionClasses();
    renderInspector();
    if (vp && vp.offsetParent !== null) {
      const rect = vp.getBoundingClientRect();
      const usableW = Math.max(320, rect.width - (q('icInspector')?.hidden ? 40 : 370));
      const usableH = Math.max(260, rect.height - 60);
      const z = Math.max(0.55, Math.min(0.92, Math.min(usableW / Math.max(400, lane.w + 80), usableH / Math.max(280, lane.h + 80))));
      state.zoom = z;
      state.panX = Math.round(32 + (usableW - lane.w * z) * 0.5 - lane.x * z);
      state.panY = Math.round(52 + (usableH - lane.h * z) * 0.5 - lane.y * z);
      applyTransform();
    }
  }

  function highlightPlayingShot(currentTimeSec) {
    if (!state.graph?.nodes) return null;
    const hit = state.graph.nodes.find(
      n => n.kind === 'shot' && currentTimeSec >= (n.start_sec ?? 0) && currentTimeSec < (n.end_sec ?? 0)
    );
    const nextId = hit ? hit.shot_id : null;
    if (nextId !== state.playingShotId) {
      state.playingShotId = nextId;
      document.querySelectorAll('.ic-node-shot.is-playing-now').forEach(el => el.classList.remove('is-playing-now'));
      if (nextId) {
        const card = document.querySelector(`.ic-node-shot[data-shot-id="${CSS.escape(nextId)}"]`);
        if (card) card.classList.add('is-playing-now');
      }
    }
    return hit || null;
  }

  function updateSelectionClasses() {
    const world = q('icWorld');
    if (!world) return;
    world.querySelectorAll('.is-selected, .is-multi-selected').forEach(el => {
      el.classList.remove('is-selected', 'is-multi-selected');
    });
    if (state.selectedId) {
      world.querySelectorAll(`[data-node-id="${CSS.escape(state.selectedId)}"]`).forEach(el => el.classList.add('is-selected'));
    }
    for (const mid of state.multiSelected) {
      if (mid !== state.selectedId) {
        world.querySelectorAll(`[data-node-id="${CSS.escape(mid)}"]`).forEach(el => el.classList.add('is-multi-selected'));
      }
    }
  }

  function scheduleSaveLayout() {
    if (!state.projectId || !state.graph) return;
    clearTimeout(state.saveTimer);
    state.saveTimer = setTimeout(async () => {
      try {
        const positions = {};
        for (const n of state.graph.nodes) {
          positions[n.id] = [Math.round(n.x), Math.round(n.y)];
        }
        await api(`/v1/projects/${encodeURIComponent(state.projectId)}/canvas`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            positions,
            notes: state.graph.notes || [],
            viewport: { panX: Math.round(state.panX), panY: Math.round(state.panY), zoom: Number(state.zoom.toFixed(3)) },
          }),
        });
      } catch (_) { /* silent autosave */ }
    }, 520);
  }

  function renderSnapGuides(guides) {
    const svg = q('icSnapGuidesSvg');
    if (!svg) return;
    if (!guides || !guides.length) {
      svg.innerHTML = '';
      return;
    }
    svg.innerHTML = guides.map(g =>
      `<line class="sp-snap-line" x1="${g.x1}" y1="${g.y1}" x2="${g.x2}" y2="${g.y2}"/>`
    ).join('');
  }

  function renderGraph() {
    const lanesEl = q('icLanesLayer');
    const nodesEl = q('icNodesLayer');
    const notesEl = q('icNotesLayer');
    if (!lanesEl || !nodesEl || !notesEl) return;

    if (!state.graph || !state.graph.nodes?.length) {
      lanesEl.innerHTML = '';
      nodesEl.innerHTML = `<div class="ic-empty-hint" style="left:220px;top:180px">尚未加载分镜图谱 — 可在 CLI/MCP 通过任意 Agent 生成，或展开底部导演舱一键创建</div>`;
      notesEl.innerHTML = '';
      renderEdges();
      drawMinimap();
      return;
    }

    const lanesHtml = [];
    const nodesHtml = [];

    for (const n of state.graph.nodes) {
      const isSel = state.selectedId === n.id ? 'is-selected' : (state.multiSelected.has(n.id) ? 'is-multi-selected' : '');
      if (n.kind === 'scene') {
        lanesHtml.push(`
          <div class="ic-scene-lane ${isSel}" data-node-id="${esc(n.id)}" style="left:${n.x}px;top:${n.y}px;width:${n.w}px;height:${n.h}px">
            <div class="ic-lane-header js-drag-handle" data-node-id="${esc(n.id)}">
              <img class="ic-lane-thumb" src="${esc(n.env_thumb_url)}" alt="" loading="lazy">
              <div class="ic-lane-meta">
                <strong>${esc(n.title)}</strong>
                <span>${esc(n.environment_asset_id)} · ${n.shot_count} 镜 · ${n.duration_sec}s</span>
              </div>
              <button type="button" class="ic-mini-btn js-lane-add-shot" data-scene="${esc(n.scene_id)}" title="在本场末尾追加分镜">+ 加镜</button>
            </div>
          </div>
        `);
      } else if (n.kind === 'story') {
        const castAvatars = (n.cast || []).map(c =>
          `<span class="ic-cast-pill" title="${esc(c.asset_id)}"><img src="${esc(c.thumb_url)}" alt="">${esc(c.asset_id.split('_')[0])}</span>`
        ).join('');
        nodesHtml.push(`
          <article class="ic-node ic-node-story ${isSel}" data-node-id="${esc(n.id)}" style="left:${n.x}px;top:${n.y}px;width:${n.w}px">
            <div class="ic-node-bar is-story js-drag-handle" data-node-id="${esc(n.id)}">
              <span>STORY BIBLE · 影片总纲</span>
              <small>${n.resolution[0]}×${n.resolution[1]}</small>
            </div>
            <div class="ic-node-body">
              <h4>${esc(n.title)}</h4>
              <p class="ic-clamp-3">${esc(n.prompt)}</p>
              <div class="ic-cast-row">${castAvatars || '<span class="muted"><small>标准演员组</small></span>'}</div>
              <div class="ic-foot-tags">
                <span>⏱ ${n.duration_sec}s (${n.duration_frames}f)</span>
                <span>♫ ${esc(n.score_theme || '4-Stem Auto')}</span>
              </div>
            </div>
          </article>
        `);
      } else if (n.kind === 'act') {
        nodesHtml.push(`
          <article class="ic-node ic-node-act ${isSel}" data-node-id="${esc(n.id)}" style="left:${n.x}px;top:${n.y}px;width:${n.w}px">
            <div class="ic-node-bar is-act js-drag-handle" data-node-id="${esc(n.id)}">
              <span>ACT · 戏剧幕</span>
              <small>${esc(n.act_id)}</small>
            </div>
            <div class="ic-node-body">
              <h4>${esc(n.title)}</h4>
              <p class="ic-clamp-2">${esc(n.summary || '承接故事总纲，驱动场次情绪递进。')}</p>
            </div>
          </article>
        `);
      } else if (n.kind === 'shot') {
        const isHit = n.cache_status === 'CACHE_HIT';
        const hitCls = isHit ? 'is-cached' : 'is-dirty';
        const hitLabel = isHit ? '● 已缓存' : '◐ 待渲染';
        const playCls = state.playingShotId === n.shot_id ? 'is-playing-now' : '';
        const cont = n.continuity || { status: 'ok', label: `${Math.round(n.camera?.focal_length_mm || 35)}mm` };
        const dlg = n.dialogue;
        const quoteText = dlg
          ? `<strong>${esc(dlg.speaker)}：</strong>「${esc(dlg.text)}」`
          : `<span class="muted">纯视觉动作叙事镜头</span>`;
        const voiceChip = dlg ? `<span class="ic-voice-chip">🎙 ${esc(dlg.emotion || 'neutral')}</span>` : '';
        const act0 = n.characters?.[0]?.actions?.[0]?.clip || 'idle';
        const startSec = Number(n.start_sec ?? (n.range[0] / 24)).toFixed(2);
        const tcText = n.timecode ? n.timecode.split('–')[0].trim() : `${startSec}s`;

        nodesHtml.push(`
          <article class="ic-node ic-node-shot ${hitCls} ${isSel} ${playCls}" data-node-id="${esc(n.id)}" data-shot-id="${esc(n.shot_id)}" style="left:${n.x}px;top:${n.y}px;width:${n.w}px">
            <div class="ic-shot-thumb-wrap js-drag-handle" data-node-id="${esc(n.id)}">
              <img class="ic-shot-img" src="${esc(n.thumb_url)}" alt="${esc(n.shot_id)}" loading="lazy">
              <div class="ic-shot-top-badges">
                <span class="ic-shot-idx">#${String(n.shot_index + 1).padStart(2, '0')} · ${esc(n.shot_id)}</span>
                <span class="ic-cache-pill ${hitCls}">${hitLabel}</span>
              </div>
              <div class="ic-shot-bot-badges">
                <span class="sp-tc-pill">${esc(tcText)} · ${n.duration_sec}s</span>
                <span class="sp-cont-chip is-${esc(cont.status)}">${esc(cont.label)}</span>
              </div>
              <div class="ic-shot-hover-tools">
                <button type="button" class="ic-hover-btn js-shot-play" data-sec="${startSec}" title="打开悬浮监视器并从本镜时间码起播">▶ 审片试看</button>
                <button type="button" class="ic-hover-btn js-shot-sketch" data-shot="${esc(n.shot_id)}" title="无头 Blender 5.3 极速渲染单帧实拍图">⚡ 3D速写</button>
              </div>
            </div>
            <div class="ic-shot-body">
              <div class="ic-shot-chips">
                <span class="ic-act-chip">${esc(act0)}</span>
                ${voiceChip}
              </div>
              <div class="ic-shot-dialogue">${quoteText}</div>
            </div>
            <div class="ic-shot-actions">
              <button type="button" class="ic-act-btn js-shot-op" data-op="move_shot" data-delta="-1" data-shot="${esc(n.shot_id)}" title="前移">←</button>
              <button type="button" class="ic-act-btn js-shot-op" data-op="move_shot" data-delta="1" data-shot="${esc(n.shot_id)}" title="后移">→</button>
              <button type="button" class="ic-act-btn js-shot-op" data-op="duplicate_shot" data-shot="${esc(n.shot_id)}" title="复制镜头">⧉ 复制</button>
              <button type="button" class="ic-act-btn ic-act-primary js-shot-op" data-op="insert_shot_after" data-shot="${esc(n.shot_id)}" title="后插新镜">+ 插镜</button>
              <button type="button" class="ic-act-btn ic-act-danger js-shot-op" data-op="delete_shot" data-shot="${esc(n.shot_id)}" title="删除镜头">✕</button>
            </div>
          </article>
        `);
      }
    }

    lanesEl.innerHTML = lanesHtml.join('');
    nodesEl.innerHTML = nodesHtml.join('');

    notesEl.innerHTML = (state.graph.notes || []).map((nt, idx) => `
      <div class="ic-sticky-note is-${esc(nt.color || 'amber')}" data-note-idx="${idx}" style="left:${nt.x}px;top:${nt.y}px">
        <div class="ic-note-head js-note-drag" data-note-idx="${idx}">
          <span>📌 审片批注</span>
          <div class="ic-note-dots">
            <button type="button" class="ic-color-dot is-amber js-note-color" data-idx="${idx}" data-col="amber"></button>
            <button type="button" class="ic-color-dot is-teal js-note-color" data-idx="${idx}" data-col="teal"></button>
            <button type="button" class="ic-color-dot is-rose js-note-color" data-idx="${idx}" data-col="rose"></button>
            <button type="button" class="ic-note-del js-note-del" data-idx="${idx}">×</button>
          </div>
        </div>
        <textarea class="ic-note-text js-note-input" data-idx="${idx}" rows="4" placeholder="记录审片修改意见、穿模/轴线备注或配音调整…">${esc(nt.text || '')}</textarea>
      </div>
    `).join('');

    renderEdges();
    bindDynamicNodeEvents();
    renderInspector();
    updateOmniContextChip();
    drawMinimap();
  }

  function renderEdges() {
    const svg = q('icEdgesSvg');
    if (!svg || !state.graph) return;
    const map = new Map();
    for (const n of (state.graph.nodes || [])) map.set(n.id, n);

    const defs = `
      <defs>
        <marker id="icArrowSeq" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7c86ef"/>
        </marker>
        <marker id="icArrowHier" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 2 L 8 5 L 0 8 z" fill="#5c6270"/>
        </marker>
      </defs>
    `;

    const paths = [];
    for (const e of (state.graph.edges || [])) {
      const a = map.get(e.from);
      const b = map.get(e.to);
      if (!a || !b) continue;

      let x1, y1, x2, y2;
      if (e.kind === 'scene_entry') {
        x1 = a.x + 28;
        y1 = a.y + 58;
        x2 = b.x;
        y2 = b.y + 84;
      } else if (e.kind === 'scene_transition') {
        x1 = a.x + (a.w || 300);
        y1 = a.y + (a.h || 300) * 0.5;
        x2 = b.x;
        y2 = b.y + 36;
      } else {
        x1 = a.x + (a.w || 280);
        y1 = a.y + (a.kind === 'scene' ? 36 : (a.h || 160) * 0.45);
        x2 = b.x;
        y2 = b.y + (b.kind === 'scene' ? 36 : (b.h || 160) * 0.45);
      }

      const dx = Math.max(48, Math.abs(x2 - x1) * 0.46);
      const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
      const cls = `ic-edge is-${e.kind}`;
      const marker = e.kind === 'shot_sequence' ? 'url(#icArrowSeq)' : 'url(#icArrowHier)';
      paths.push(`<path class="${cls}" d="${d}" marker-end="${marker}"/>`);
    }
    svg.innerHTML = defs + paths.join('');
  }

  function bindDynamicNodeEvents() {
    const world = q('icWorld');
    if (!world) return;

    world.querySelectorAll('[data-node-id]').forEach(el => {
      el.addEventListener('click', ev => {
        if (ev.target.closest('button, input, textarea, select')) return;
        ev.stopPropagation();
        const nid = el.dataset.nodeId;
        if (ev.shiftKey) {
          if (state.multiSelected.has(nid)) state.multiSelected.delete(nid);
          else state.multiSelected.add(nid);
          state.selectedId = nid;
        } else {
          state.selectedId = nid;
          state.multiSelected = new Set([nid]);
        }
        q('icInspector')?.removeAttribute('hidden');
        updateSelectionClasses();
        renderInspector();
        updateOmniContextChip();
      });
    });

    // Drag handles with Multi-Card Batch Drag & 8px Magnetic Snap Guides!
    world.querySelectorAll('.js-drag-handle').forEach(handle => {
      handle.addEventListener('pointerdown', ev => {
        if (ev.button !== 0 || ev.target.closest('button') || state.toolMode === 'hand' || state.spaceDown) return;
        ev.stopPropagation();
        const nodeId = handle.dataset.nodeId;
        const node = state.graph?.nodes?.find(n => n.id === nodeId);
        if (!node) return;

        if (!state.multiSelected.has(nodeId)) {
          state.selectedId = nodeId;
          state.multiSelected = new Set([nodeId]);
          updateSelectionClasses();
          renderInspector();
          updateOmniContextChip();
        }
        handle.setPointerCapture(ev.pointerId);

        const movingSet = new Set(state.multiSelected);
        movingSet.add(node.id);
        if (node.kind === 'scene') {
          state.graph.nodes.filter(s => s.kind === 'shot' && s.scene_id === node.scene_id).forEach(cs => movingSet.add(cs.id));
        }

        const movingNodes = state.graph.nodes.filter(n => movingSet.has(n.id) && n.id !== node.id);
        const startPositions = new Map([[node.id, [node.x, node.y]]]);
        movingNodes.forEach(mn => startPositions.set(mn.id, [mn.x, mn.y]));

        const staticPeers = state.graph.nodes.filter(n => !movingSet.has(n.id) && n.kind === node.kind);

        state.dragNode = {
          pointerId: ev.pointerId,
          startClientX: ev.clientX,
          startClientY: ev.clientY,
          target: node,
          children: movingNodes,
          staticPeers,
          startPositions,
        };
      });
    });

    world.querySelectorAll('.js-shot-play').forEach(btn => {
      btn.addEventListener('click', ev => {
        ev.stopPropagation();
        window.__vasBridge?.seekMonitorToSec(parseFloat(btn.dataset.sec || '0'));
      });
    });

    world.querySelectorAll('.js-shot-sketch').forEach(btn => {
      btn.addEventListener('click', async ev => {
        ev.stopPropagation();
        await triggerSingleFrameSketch(btn.dataset.shot, btn);
      });
    });

    world.querySelectorAll('.js-shot-op').forEach(btn => {
      btn.addEventListener('click', async ev => {
        ev.stopPropagation();
        const op = btn.dataset.op;
        const shotId = btn.dataset.shot;
        const params = { shot_id: shotId };
        if (op === 'move_shot') params.delta = parseInt(btn.dataset.delta || '1', 10);
        await mutateCanvas(op, params);
      });
    });

    world.querySelectorAll('.js-lane-add-shot').forEach(btn => {
      btn.addEventListener('click', async ev => {
        ev.stopPropagation();
        const scId = btn.dataset.scene;
        const scShots = (state.graph?.nodes || []).filter(n => n.kind === 'shot' && n.scene_id === scId);
        const lastShot = scShots[scShots.length - 1] || (state.graph?.nodes || []).filter(n => n.kind === 'shot').pop();
        if (lastShot) {
          await mutateCanvas('insert_shot_after', { shot_id: lastShot.shot_id });
        }
      });
    });

    // Sticky Notes
    world.querySelectorAll('.js-note-drag').forEach(hd => {
      hd.addEventListener('pointerdown', ev => {
        if (ev.button !== 0 || ev.target.closest('button')) return;
        ev.stopPropagation();
        const idx = parseInt(hd.dataset.noteIdx, 10);
        const nt = state.graph?.notes?.[idx];
        if (!nt) return;
        hd.setPointerCapture(ev.pointerId);
        const startX = nt.x, startY = nt.y, cx0 = ev.clientX, cy0 = ev.clientY;
        const onMove = mv => {
          nt.x = Math.round(startX + (mv.clientX - cx0) / state.zoom);
          nt.y = Math.round(startY + (mv.clientY - cy0) / state.zoom);
          const card = hd.closest('.ic-sticky-note');
          if (card) { card.style.left = `${nt.x}px`; card.style.top = `${nt.y}px`; }
          drawMinimap();
        };
        const onUp = () => {
          hd.removeEventListener('pointermove', onMove);
          hd.removeEventListener('pointerup', onUp);
          scheduleSaveLayout();
        };
        hd.addEventListener('pointermove', onMove);
        hd.addEventListener('pointerup', onUp);
      });
    });

    world.querySelectorAll('.js-note-input').forEach(inp => {
      inp.addEventListener('input', () => {
        const nt = state.graph?.notes?.[parseInt(inp.dataset.idx, 10)];
        if (nt) { nt.text = inp.value; scheduleSaveLayout(); }
      });
    });

    world.querySelectorAll('.js-note-color').forEach(b => {
      b.addEventListener('click', ev => {
        ev.stopPropagation();
        const nt = state.graph?.notes?.[parseInt(b.dataset.idx, 10)];
        if (nt) { nt.color = b.dataset.col; renderGraph(); scheduleSaveLayout(); }
      });
    });

    world.querySelectorAll('.js-note-del').forEach(b => {
      b.addEventListener('click', ev => {
        ev.stopPropagation();
        const idx = parseInt(b.dataset.idx, 10);
        state.graph.notes.splice(idx, 1);
        renderGraph();
        scheduleSaveLayout();
      });
    });
  }

  async function triggerSingleFrameSketch(shotId, btnEl) {
    if (!state.projectId || !shotId) return;
    const origTxt = btnEl ? btnEl.textContent : '';
    if (btnEl) { btnEl.disabled = true; btnEl.textContent = '渲染中…'; }
    toast(`正在调用无头 Blender 5.3 为 ${shotId} 渲染实拍分镜图…`);
    try {
      const res = await api(`/v1/projects/${encodeURIComponent(state.projectId)}/shots/${encodeURIComponent(shotId)}/render-frame`, {
        method: 'POST',
      });
      const node = state.graph?.nodes?.find(n => n.kind === 'shot' && n.shot_id === shotId);
      if (node) {
        node.thumb_url = res.thumbnail_url;
        node.has_rendered_frame = true;
      }
      renderGraph();
      toast(`✓ ${shotId} 单帧分镜图已贴回空间画布！`);
    } catch (err) {
      toast(`单帧速写失败：${err.message}`);
    } finally {
      if (btnEl) { btnEl.disabled = false; btnEl.textContent = origTxt; }
    }
  }

  async function auditionVoiceLine(speaker, text, emotion, voiceId, btnEl, playerEl) {
    if (!text || !text.trim()) {
      toast('请先填写本镜对白文本再试听');
      return;
    }
    const orig = btnEl ? btnEl.textContent : '';
    if (btnEl) { btnEl.disabled = true; btnEl.textContent = '🎧 豆包 3.0 合成中…'; }
    try {
      const res = await api('/v1/audio-v2/preview-line', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          speaker: speaker || '史蒂夫',
          text: text.trim(),
          emotion: emotion || 'determined',
          voice_id: voiceId || null,
        }),
      });
      if (playerEl) {
        playerEl.src = `/${res.wav_path}?t=${Date.now()}`;
        playerEl.hidden = false;
        playerEl.play().catch(() => {});
      }
      toast(`✓ 试听就绪 (${res.voice_id_used} · ${res.duration_sec}s${res.cached ? ' · 命中缓存' : ''})`);
    } catch (err) {
      toast(`语音试听失败：${err.message}`);
    } finally {
      if (btnEl) { btnEl.disabled = false; btnEl.textContent = orig; }
    }
  }

  async function mutateCanvas(op, params) {
    if (!state.projectId) return;
    try {
      const res = await api(`/v1/projects/${encodeURIComponent(state.projectId)}/canvas/mutate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ op, params }),
      });
      state.graph = res.canvas;
      const ch = (res.changed_shots || []).length;
      const ca = (res.cached_shots || []).length;
      toast(`已同步 VSDL · 变更 ${ch} 镜 · 缓存 0s 复用 ${ca} 镜`);
      renderGraph();
      if (window.__vasBridge?.reloadActiveProject) {
        await window.__vasBridge.reloadActiveProject();
      }
    } catch (err) {
      toast(`画布修订失败：${err.message}`);
    }
  }

  async function aiExpandNode(mode, targetId, customPrompt = '', btnEl = null) {
    if (!state.projectId) return;
    const effTarget = targetId || state.selectedId || (state.graph?.nodes?.find(n => n.kind === 'shot')?.id) || 'shot_001';
    const origTxt = btnEl ? btnEl.textContent : '';
    if (btnEl) { btnEl.disabled = true; btnEl.textContent = '✨ AI 扩写中…'; }
    try {
      const res = await api(`/v1/projects/${encodeURIComponent(state.projectId)}/canvas/ai-expand`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, target_id: effTarget, custom_prompt: customPrompt }),
      });
      state.graph = res.canvas;
      if (res.created_shot_ids?.length) {
        state.selectedId = `shot:${res.created_shot_ids[0]}`;
        state.multiSelected = new Set([state.selectedId]);
      }
      renderGraph();
      setTimeout(() => fitToScreen(), 60);
      const ca = (res.cached_shots || []).length;
      toast(`${res.summary}（保留缓存 ${ca} 镜）`);
      if (window.__vasBridge?.reloadActiveProject) {
        await window.__vasBridge.reloadActiveProject();
      }
    } catch (err) {
      toast(`AI 局部扩写失败：${err.message}`);
    } finally {
      if (btnEl) { btnEl.disabled = false; btnEl.textContent = origTxt; }
    }
  }

  function renderInspector() {
    const titleEl = q('icInspTitle');
    const kickerEl = q('icInspKicker');
    const box = q('icInspContent');
    if (!box || !titleEl || !kickerEl) return;

    const node = state.graph?.nodes?.find(n => n.id === state.selectedId);
    if (!node) {
      kickerEl.textContent = 'SPATIAL INSPECTOR';
      titleEl.textContent = '点击画布任意节点进行审片与微调';
      box.innerHTML = `<p class="muted"><small>已选中 ${state.multiSelected.size} 个节点。点击任意分镜卡可试听豆包 3.0 台词、校准机位焦段或标记审片意见。</small></p>`;
      return;
    }

    if (node.kind === 'story') {
      kickerEl.textContent = 'STORY BIBLE · 影片总纲';
      titleEl.textContent = node.title;
      box.innerHTML = `
        <div class="vas-field">
          <label>影片标题</label>
          <input id="icStoryTitle" type="text" value="${esc(node.title)}">
        </div>
        <div class="vas-field">
          <label>核心梗概 (Story Logline)</label>
          <textarea id="icStoryPrompt" rows="4">${esc(node.prompt)}</textarea>
        </div>
        <div class="vas-field">
          <label>4 轨动态配乐主题 (Adaptive Score)</label>
          <select id="icStoryScore">
            ${[['auto', '自动四分轨情绪配乐 (Auto)'], ['epic_vanguard', '要塞骑士史诗 · epic_vanguard'], ['mystery_red_door', '悬疑红门惊悚 · mystery_red_door'], ['frost_alliance', '苍茫冰原冒险 · frost_alliance'], ['none', '无配乐']].map(([k, v]) => `<option value="${k}" ${node.score_theme === k ? 'selected' : ''}>${v}</option>`).join('')}
          </select>
        </div>
        <div class="vas-field">
          <label>三维建筑空间混响 (Acoustic IR)</label>
          <select id="icStoryReverb">
            ${[['auto', '按环境自动解算 (Auto)'], ['courtyard_citadel', '石砌要塞庭院 (1.15s)'], ['stone_dungeon', '幽深石室大殿 (1.85s)'], ['wood_cabin', '温暖木屋室内 (0.44s)'], ['forest_valley', '林间山谷开阔 (0.78s)'], ['snow_pass', '积雪高山吸音 (0.52s)']].map(([k, v]) => `<option value="${k}" ${node.reverb_preset === k ? 'selected' : ''}>${v}</option>`).join('')}
          </select>
        </div>
        <button id="icSaveStoryBtn" type="button" class="button button-primary button-small button-wide">✓ 保存影片设定</button>
      `;
      q('icSaveStoryBtn')?.addEventListener('click', () => mutateCanvas('update_story', {
        title: q('icStoryTitle').value,
        prompt: q('icStoryPrompt').value,
        score_theme: q('icStoryScore').value,
        reverb_preset: q('icStoryReverb').value,
      }));
      return;
    }

    if (node.kind === 'act') {
      kickerEl.textContent = 'ACT STRUCTURE · 戏剧幕';
      titleEl.textContent = node.title;
      box.innerHTML = `
        <div class="vas-field">
          <label>幕标题</label>
          <input id="icActTitle" type="text" value="${esc(node.title)}">
        </div>
        <div class="vas-field">
          <label>本幕情绪推进摘要</label>
          <textarea id="icActSummary" rows="4">${esc(node.summary)}</textarea>
        </div>
        <button id="icSaveActBtn" type="button" class="button button-primary button-small button-wide">✓ 保存本幕大纲</button>
      `;
      q('icSaveActBtn')?.addEventListener('click', () => mutateCanvas('update_act', {
        act_id: node.act_id,
        title: q('icActTitle').value,
        summary: q('icActSummary').value,
      }));
      return;
    }

    if (node.kind === 'scene') {
      kickerEl.textContent = 'SCENE SWIMLANE · 场次泳道';
      titleEl.textContent = node.title;
      const envOpts = ENV_OPTIONS.map(([id, lbl]) =>
        `<option value="${id}" ${node.environment_asset_id === id ? 'selected' : ''}>${lbl}</option>`
      ).join('');
      box.innerHTML = `
        <div class="vas-field">
          <label>场次标题</label>
          <input id="icSceneTitle" type="text" value="${esc(node.title)}">
        </div>
        <div class="vas-field">
          <label>本场 3D 舞台环境资产</label>
          <select id="icSceneEnv">${envOpts}</select>
        </div>
        <div class="vas-field">
          <label>场次剧情摘要</label>
          <textarea id="icSceneSummary" rows="3">${esc(node.summary)}</textarea>
        </div>
        <button id="icSaveSceneBtn" type="button" class="button button-primary button-small button-wide">✓ 更新场次与舞台</button>
      `;
      q('icSaveSceneBtn')?.addEventListener('click', () => mutateCanvas('update_scene', {
        scene_id: node.scene_id,
        title: q('icSceneTitle').value,
        environment_asset_id: q('icSceneEnv').value,
        summary: q('icSceneSummary').value,
      }));
      return;
    }

    if (node.kind === 'shot') {
      const tc = node.timecode || `${node.duration_sec}s`;
      kickerEl.textContent = `SHOT #${String(node.shot_index + 1).padStart(2, '0')} · ${tc}`;
      titleEl.textContent = `${node.shot_id} (#${node.shot_hash || 'new'})`;
      const dlg = node.dialogue || {};
      const rig = node.camera?.rig || {};
      const curRig = rig.preset || 'manual';
      const curScale = rig.shot_scale || 'MS';
      const curClip = node.characters?.[0]?.actions?.[0]?.clip || 'idle';
      const camPos = (node.camera?.position || [0, -4.5, 1.4]).map(v => Number(v).toFixed(2)).join(', ');
      const camLook = (node.camera?.look_at || [0, 0, 1.4]).map(v => Number(v).toFixed(2)).join(', ');
      const tab = state.inspectorTab;
      const tri = node.triptych_urls || null;
      const inspPhaseBar = tri ? `
        <div class="lp-phase-global-bar" style="justify-content:center;margin:-2px 0 4px">
          <button type="button" class="lp-gphase-btn js-insp-phase" data-url="${esc(tri.start)}">首帧 Start</button>
          <button type="button" class="lp-gphase-btn js-insp-phase is-active" data-url="${esc(tri.mid)}">中帧 Mid</button>
          <button type="button" class="lp-gphase-btn js-insp-phase" data-url="${esc(tri.end)}">尾帧 End</button>
        </div>
      ` : '';

      box.innerHTML = `
        <img id="icInspPreviewImg" class="ic-insp-preview" src="${esc(node.thumb_url)}" alt="">
        ${inspPhaseBar}
        <div class="ic-insp-2col">
          <button id="icInspPlayShotBtn" type="button" class="button button-quiet button-small">▶ 定位播放</button>
          <button id="icInspSketchBtn" type="button" class="button button-quiet button-small">⚡ 渲染单帧</button>
        </div>

        <div class="sp-insp-subtabs" role="tablist">
          <button type="button" class="sp-insp-tab ${tab === 'acting' ? 'is-active' : ''}" data-itab="acting">🎭 台词与试音</button>
          <button type="button" class="sp-insp-tab ${tab === 'camera' ? 'is-active' : ''}" data-itab="camera">🎥 机位与光影</button>
          <button type="button" class="sp-insp-tab ${tab === 'ai' ? 'is-active' : ''}" data-itab="ai">⚡ 局部裂变</button>
        </div>

        <div id="icTabActing" ${tab !== 'acting' ? 'hidden' : ''} style="display:flex;flex-direction:column;gap:.55rem">
          <div class="ic-insp-2col">
            <div class="vas-field">
              <label>镜头时长 (秒)</label>
              <input id="icShotDur" type="number" step="0.2" min="0.5" max="30" value="${node.duration_sec}">
            </div>
            <div class="vas-field">
              <label>角色主动作</label>
              <select id="icShotClip">
                ${MOTION_OPTIONS.map(m => `<option value="${m}" ${curClip === m ? 'selected' : ''}>${m}</option>`).join('')}
              </select>
            </div>
          </div>
          <div class="ic-insp-2col">
            <div class="vas-field">
              <label>说话角色</label>
              <input id="icShotSpeaker" type="text" value="${esc(dlg.speaker || '史蒂夫')}">
            </div>
            <div class="vas-field">
              <label>情绪张力</label>
              <select id="icShotEmotion">
                ${EMOTION_OPTIONS.map(em => `<option value="${em}" ${(dlg.emotion || 'neutral') === em ? 'selected' : ''}>${em}</option>`).join('')}
              </select>
            </div>
          </div>
          <div class="vas-field">
            <label>豆包 3.0 声纹档案 (CharacterVoiceBank)</label>
            <select id="icShotVoice">
              ${VOICE_OPTIONS.map(([k, v]) => `<option value="${k}" ${(dlg.voice_id || '') === k ? 'selected' : ''}>${v}</option>`).join('')}
            </select>
          </div>
          <div class="vas-field">
            <label>分镜台词（留空则为无对白动作镜）</label>
            <textarea id="icShotText" rows="3" placeholder="输入本镜角色台词…">${esc(dlg.text || '')}</textarea>
          </div>
          <div class="sp-audition-box">
            <button id="icAuditionLineBtn" type="button" class="button button-quiet button-small" style="white-space:nowrap">🎧 豆包 3.0 试听</button>
            <audio id="icAuditionAudio" controls style="height:28px;width:100%" hidden></audio>
          </div>
        </div>

        <div id="icTabCamera" ${tab !== 'camera' ? 'hidden' : ''} style="display:flex;flex-direction:column;gap:.55rem">
          <div class="vas-field">
            <label>语义运镜预设 (Camera Rig)</label>
            <select id="icShotRig">
              ${RIG_OPTIONS.map(([k, v]) => `<option value="${k}" ${curRig === k ? 'selected' : ''}>${v}</option>`).join('')}
            </select>
          </div>
          <div class="ic-insp-3col">
            <div class="vas-field">
              <label>景别</label>
              <select id="icShotScale">
                ${['ELS', 'LS', 'MLS', 'MS', 'MCU', 'CU', 'ECU'].map(sc => `<option value="${sc}" ${curScale === sc ? 'selected' : ''}>${sc}</option>`).join('')}
              </select>
            </div>
            <div class="vas-field">
              <label>焦距 (mm)</label>
              <input id="icShotFov" type="number" step="1" min="12" max="200" value="${Math.round(node.camera?.focal_length_mm || 35)}">
            </div>
            <div class="vas-field">
              <label>荷兰角 (°)</label>
              <input id="icShotRoll" type="number" step="0.5" min="-45" max="45" value="${node.camera?.roll_deg || 0}">
            </div>
          </div>
          <div class="ic-insp-2col">
            <div class="vas-field">
              <label>光影母版</label>
              <select id="icShotLight">
                ${LIGHT_OPTIONS.map(([k, v]) => `<option value="${k}" ${(node.lighting?.preset || '') === k ? 'selected' : ''}>${v}</option>`).join('')}
              </select>
            </div>
            <div class="vas-field">
              <label>天气粒子</label>
              <select id="icShotWeather">
                ${['clear', 'rain', 'snow', 'embers', 'fog'].map(w => `<option value="${w}" ${(node.lighting?.weather || 'clear') === w ? 'selected' : ''}>${w}</option>`).join('')}
              </select>
            </div>
          </div>
          <div class="vas-field">
            <label>摄像机坐标 Position / 目标 LookAt</label>
            <div class="ic-insp-2col">
              <input id="icShotCamPos" type="text" value="${esc(camPos)}">
              <input id="icShotCamLook" type="text" value="${esc(camLook)}">
            </div>
          </div>
        </div>

        <div id="icTabAi" ${tab !== 'ai' ? 'hidden' : ''} style="display:flex;flex-direction:column;gap:.55rem">
          <p class="muted"><small>局部裂变仅重写当前选中镜头，其余全部镜头保持 <code>0.0s</code> SHA-256 缓存命中：</small></p>
          <div class="ic-insp-3col">
            <button id="icInspAiOts" type="button" class="ic-btn">✨ 3镜正反打</button>
            <button id="icInspAiCombat" type="button" class="ic-btn">⚔️ 注入打斗</button>
            <button id="icInspAiFrame" type="button" class="ic-btn">🎯 校构图</button>
          </div>
          <input id="icInspAiPrompt" type="text" placeholder="自定义局部指令：如 推门特写 / 拔剑迎战…">
          <button id="icInspAiCustomBtn" type="button" class="button button-quiet button-small button-wide">✦ 执行局部指令扩写</button>
        </div>

        <button id="icSaveShotBtn" type="button" class="button button-primary button-small button-wide" style="margin-top:.3rem">✓ 保存此镜头修改并同步 VSDL</button>
      `;

      box.querySelectorAll('[data-itab]').forEach(tb => {
        tb.addEventListener('click', () => {
          state.inspectorTab = tb.dataset.itab;
          renderInspector();
        });
      });

      box.querySelectorAll('.js-insp-phase').forEach(pb => {
        pb.addEventListener('click', () => {
          const pImg = q('icInspPreviewImg');
          if (pImg && pb.dataset.url) pImg.src = pb.dataset.url;
          box.querySelectorAll('.js-insp-phase').forEach(b => b.classList.toggle('is-active', b === pb));
        });
      });

      q('icInspPlayShotBtn')?.addEventListener('click', () => {
        window.__vasBridge?.seekMonitorToSec(Number(node.start_sec ?? 0));
      });
      q('icInspSketchBtn')?.addEventListener('click', () => triggerSingleFrameSketch(node.shot_id, q('icInspSketchBtn')));
      q('icAuditionLineBtn')?.addEventListener('click', () => {
        const audEl = q('icAuditionAudio');
        if (node.prebuilt_voice_url && audEl && q('icShotText')?.value?.trim() === (dlg.text || '').trim()) {
          audEl.src = node.prebuilt_voice_url;
          audEl.hidden = false;
          audEl.play().catch(() => {});
          toast('✓ 正在播放本镜专属渲染音轨');
          return;
        }
        auditionVoiceLine(
          q('icShotSpeaker')?.value,
          q('icShotText')?.value,
          q('icShotEmotion')?.value,
          q('icShotVoice')?.value,
          q('icAuditionLineBtn'),
          audEl,
        );
      });
      q('icInspAiOts')?.addEventListener('click', () => aiExpandNode('split_dialogue_ots', node.id, '', q('icInspAiOts')));
      q('icInspAiCombat')?.addEventListener('click', () => aiExpandNode('inject_combat_sequence', node.id, '', q('icInspAiCombat')));
      q('icInspAiFrame')?.addEventListener('click', () => aiExpandNode('auto_fix_framing', node.id, '', q('icInspAiFrame')));
      q('icInspAiCustomBtn')?.addEventListener('click', () => aiExpandNode('custom_prompt', node.id, q('icInspAiPrompt')?.value || '', q('icInspAiCustomBtn')));

      q('icSaveShotBtn')?.addEventListener('click', () => {
        const parseVec = str => {
          if (!str) return undefined;
          const arr = str.split(',').map(s => parseFloat(s.trim()));
          return arr.length === 3 && arr.every(Number.isFinite) ? arr : undefined;
        };
        mutateCanvas('update_shot', {
          shot_id: node.shot_id,
          duration_sec: parseFloat(q('icShotDur').value),
          primary_clip: q('icShotClip').value,
          speaker: q('icShotSpeaker').value,
          emotion: q('icShotEmotion').value,
          voice_id: q('icShotVoice').value,
          dialogue_text: q('icShotText').value,
          rig_preset: q('icShotRig').value,
          shot_scale: q('icShotScale').value,
          focal_length_mm: parseFloat(q('icShotFov').value),
          roll_deg: parseFloat(q('icShotRoll').value),
          lighting_preset: q('icShotLight').value,
          weather: q('icShotWeather').value,
          camera_position: parseVec(q('icShotCamPos').value),
          camera_look_at: parseVec(q('icShotCamLook').value),
        });
      });
    }
  }

  function drawMinimap() {
    const cvs = q('icMinimap');
    const vp = q('icViewport');
    if (!cvs || !vp || !state.graph) return;
    const ctx = cvs.getContext('2d');
    const W = cvs.width, H = cvs.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#090a0d';
    ctx.fillRect(0, 0, W, H);

    const nodes = state.graph.nodes || [];
    if (!nodes.length) return;

    let minX = 0, minY = 0, maxX = 1800, maxY = 900;
    for (const n of nodes) {
      minX = Math.min(minX, n.x - 60);
      minY = Math.min(minY, n.y - 60);
      maxX = Math.max(maxX, n.x + (n.w || 300) + 60);
      maxY = Math.max(maxY, n.y + (n.h || 260) + 60);
    }
    const sc = Math.min(W / Math.max(1, maxX - minX), H / Math.max(1, maxY - minY));
    state._miniBounds = { minX, minY, sc };

    for (const n of nodes) {
      const rx = (n.x - minX) * sc;
      const ry = (n.y - minY) * sc;
      const rw = Math.max(3, (n.w || 280) * sc);
      const rh = Math.max(3, (n.h || 200) * sc);
      if (n.kind === 'scene') {
        ctx.fillStyle = 'rgba(94, 106, 210, 0.12)';
        ctx.strokeStyle = 'rgba(129, 140, 248, 0.32)';
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeRect(rx, ry, rw, rh);
      } else if (n.kind === 'story') {
        ctx.fillStyle = '#818cf8';
        ctx.fillRect(rx, ry, rw, rh);
      } else if (n.kind === 'act') {
        ctx.fillStyle = '#64748b';
        ctx.fillRect(rx, ry, rw, rh);
      } else if (n.kind === 'shot') {
        ctx.fillStyle = state.playingShotId === n.shot_id
          ? '#ffffff'
          : (n.cache_status === 'CACHE_HIT' ? '#4cb782' : '#5e6ad2');
        ctx.fillRect(rx, ry, rw, rh);
      }
    }

    const vRect = vp.getBoundingClientRect();
    if (vRect.width > 0) {
      const vx = ((-state.panX / state.zoom) - minX) * sc;
      const vy = ((-state.panY / state.zoom) - minY) * sc;
      const vw = (vRect.width / state.zoom) * sc;
      const vh = (vRect.height / state.zoom) * sc;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(vx, vy, vw, vh);
    }
  }

  function bindViewportInteractions() {
    const vp = q('icViewport');
    if (!vp) return;

    // Industrial Stitch/Figma Wheel Physics:
    // - Pinch (`ctrlKey`/`metaKey`) or discrete mouse wheel -> cursor-centered zoom
    // - Trackpad 2-finger pan (`abs(deltaX) > 0` without ctrlKey) or Shift+Wheel -> smooth 2D pan!
    vp.addEventListener('wheel', ev => {
      ev.preventDefault();
      const isTrackpadPan = !ev.ctrlKey && !ev.metaKey && (Math.abs(ev.deltaX) > 2 || ev.shiftKey);
      if (isTrackpadPan) {
        state.panX -= ev.shiftKey && Math.abs(ev.deltaX) < 1 ? ev.deltaY : ev.deltaX;
        state.panY -= ev.shiftKey && Math.abs(ev.deltaX) < 1 ? 0 : ev.deltaY;
        applyTransform();
        scheduleSaveLayout();
        return;
      }
      const factor = ev.deltaY < 0 ? 1.10 : 0.91;
      zoomAround(state.zoom * factor, ev.clientX, ev.clientY);
    }, { passive: false });

    // Pointerdown: Shift+Drag -> Rubber-band Marquee Multi-Select; Empty click/drag -> Pan!
    vp.addEventListener('pointerdown', ev => {
      if (ev.target.closest('.ic-minimap-wrap, .ic-hud-hint, .sp-left-rail')) return;
      const onCard = ev.target.closest('.ic-node, .ic-sticky-note, .ic-lane-header');
      if (onCard && ev.button === 0 && !state.spaceDown && state.toolMode !== 'hand') return;

      // Rubber-Band Marquee Multi-Select when holding Shift on empty canvas!
      if (ev.button === 0 && ev.shiftKey && !state.spaceDown && state.toolMode === 'select') {
        const rect = vp.getBoundingClientRect();
        const x0 = ev.clientX - rect.left;
        const y0 = ev.clientY - rect.top;
        const mbox = q('icMarqueeBox');
        vp.setPointerCapture(ev.pointerId);

        const onMarqMove = mv => {
          const x1 = mv.clientX - rect.left;
          const y1 = mv.clientY - rect.top;
          const left = Math.min(x0, x1), top = Math.min(y0, y1);
          const w = Math.abs(x1 - x0), h = Math.abs(y1 - y0);
          if (mbox) {
            mbox.hidden = false;
            mbox.style.left = `${left}px`;
            mbox.style.top = `${top}px`;
            mbox.style.width = `${w}px`;
            mbox.style.height = `${h}px`;
          }
          const wx0 = (left - state.panX) / state.zoom;
          const wy0 = (top - state.panY) / state.zoom;
          const wx1 = ((left + w) - state.panX) / state.zoom;
          const wy1 = ((top + h) - state.panY) / state.zoom;
          const hits = new Set();
          for (const n of (state.graph?.nodes || [])) {
            if (n.kind === 'scene') continue;
            const nx1 = n.x + (n.w || 300), ny1 = n.y + (n.h || 240);
            if (nx1 >= wx0 && n.x <= wx1 && ny1 >= wy0 && n.y <= wy1) {
              hits.add(n.id);
            }
          }
          state.multiSelected = hits;
          if (hits.size) state.selectedId = Array.from(hits)[0];
          updateSelectionClasses();
        };
        const onMarqUp = () => {
          if (mbox) mbox.hidden = true;
          vp.removeEventListener('pointermove', onMarqMove);
          vp.removeEventListener('pointerup', onMarqUp);
          renderInspector();
          updateOmniContextChip();
        };
        vp.addEventListener('pointermove', onMarqMove);
        vp.addEventListener('pointerup', onMarqUp);
        return;
      }

      state.isPanning = true;
      vp.classList.add('is-panning');
      vp.setPointerCapture(ev.pointerId);
      const sx = ev.clientX, sy = ev.clientY, px0 = state.panX, py0 = state.panY;

      const onMove = mv => {
        state.panX = px0 + (mv.clientX - sx);
        state.panY = py0 + (mv.clientY - sy);
        applyTransform();
      };
      const onUp = () => {
        state.isPanning = false;
        vp.classList.remove('is-panning');
        vp.removeEventListener('pointermove', onMove);
        vp.removeEventListener('pointerup', onUp);
        scheduleSaveLayout();
      };
      vp.addEventListener('pointermove', onMove);
      vp.addEventListener('pointerup', onUp);
    });

    // Global pointermove for Node dragging + 8px Magnetic Snap Guides
    window.addEventListener('pointermove', ev => {
      if (!state.dragNode) return;
      const d = state.dragNode;
      let rawX = Math.round(d.startPositions.get(d.target.id)[0] + (ev.clientX - d.startClientX) / state.zoom);
      let rawY = Math.round(d.startPositions.get(d.target.id)[1] + (ev.clientY - d.startClientY) / state.zoom);

      const guides = [];
      const SNAP_PX = 8;
      for (const peer of (d.staticPeers || [])) {
        if (Math.abs(rawX - peer.x) <= SNAP_PX) {
          rawX = peer.x;
          guides.push({ x1: rawX, y1: Math.min(rawY, peer.y) - 40, x2: rawX, y2: Math.max(rawY, peer.y) + 360 });
          break;
        }
      }
      for (const peer of (d.staticPeers || [])) {
        if (Math.abs(rawY - peer.y) <= SNAP_PX) {
          rawY = peer.y;
          guides.push({ x1: Math.min(rawX, peer.x) - 40, y1: rawY, x2: Math.max(rawX, peer.x) + 360, y2: rawY });
          break;
        }
      }
      renderSnapGuides(guides);

      const effDx = rawX - d.startPositions.get(d.target.id)[0];
      const effDy = rawY - d.startPositions.get(d.target.id)[1];
      d.target.x = rawX;
      d.target.y = rawY;
      const el = document.querySelector(`[data-node-id="${CSS.escape(d.target.id)}"]`);
      if (el) { el.style.left = `${d.target.x}px`; el.style.top = `${d.target.y}px`; }

      for (const ch of d.children) {
        const [cx, cy] = d.startPositions.get(ch.id);
        ch.x = Math.round(cx + effDx);
        ch.y = Math.round(cy + effDy);
        const cel = document.querySelector(`[data-node-id="${CSS.escape(ch.id)}"]`);
        if (cel) { cel.style.left = `${ch.x}px`; cel.style.top = `${ch.y}px`; }
      }
      renderEdges();
      drawMinimap();
    });

    window.addEventListener('pointerup', () => {
      if (state.dragNode) {
        state.dragNode = null;
        renderSnapGuides([]);
        scheduleSaveLayout();
      }
    });

    // Commercial Studio Keyboard Shortcuts
    window.addEventListener('keydown', ev => {
      const inInput = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'k') {
        ev.preventDefault();
        q('vasPromptInput')?.focus();
        return;
      }
      if (inInput) return;

      if (ev.code === 'Space') {
        state.spaceDown = true;
      } else if (ev.key === 'v' || ev.key === 'V') {
        setToolMode('select');
      } else if (ev.key === 'h' || ev.key === 'H') {
        setToolMode('hand');
      } else if (ev.key === 'f' || ev.key === 'F') {
        fitToScreen();
      } else if (ev.key === '1') {
        zoomAround(1.0);
      } else if (ev.key === 'n' || ev.key === 'N') {
        q('icAddNoteBtn')?.click();
      } else if (ev.key === 'Escape' && state.isFullscreen) {
        toggleFullscreen(false);
      }
    });
    window.addEventListener('keyup', ev => {
      if (ev.code === 'Space') state.spaceDown = false;
    });

    q('icMinimap')?.addEventListener('click', ev => {
      const b = state._miniBounds;
      if (!b) return;
      const rect = ev.currentTarget.getBoundingClientRect();
      const wx = (ev.clientX - rect.left) / b.sc + b.minX;
      const wy = (ev.clientY - rect.top) / b.sc + b.minY;
      const vpRect = vp.getBoundingClientRect();
      state.panX = Math.round(vpRect.width * 0.5 - wx * state.zoom);
      state.panY = Math.round(vpRect.height * 0.5 - wy * state.zoom);
      applyTransform();
      scheduleSaveLayout();
    });

    q('icToolSelectBtn')?.addEventListener('click', () => setToolMode('select'));
    q('icToolHandBtn')?.addEventListener('click', () => setToolMode('hand'));
    q('icZoomInBtn')?.addEventListener('click', () => zoomAround(state.zoom * 1.18));
    q('icZoomOutBtn')?.addEventListener('click', () => zoomAround(state.zoom * 0.84));
    q('icFitBtn')?.addEventListener('click', () => fitToScreen());
    q('icFullscreenBtn')?.addEventListener('click', () => toggleFullscreen(!state.isFullscreen));
    q('icInspCloseBtn')?.addEventListener('click', () => { q('icInspector').hidden = true; });

    q('icAutoLayoutBtn')?.addEventListener('click', async () => {
      if (!state.projectId) return;
      await api(`/v1/projects/${encodeURIComponent(state.projectId)}/canvas`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reset_positions: true }),
      });
      await loadProject(state.projectId, true);
      toast('✦ 已按「剧本 → 幕 → 场次泳道 → 镜头流」智能重排');
    });

    q('icAddSceneBtn')?.addEventListener('click', async () => {
      await mutateCanvas('add_scene', {
        environment_asset_id: q('vasEnvSelect')?.value || 'fortress_gate_011',
      });
      setTimeout(() => fitToScreen(), 80);
    });
    q('icAiOtsBtn')?.addEventListener('click', () => aiExpandNode('split_dialogue_ots', state.selectedId, '', q('icAiOtsBtn')));
    q('icAiCombatBtn')?.addEventListener('click', () => aiExpandNode('inject_combat_sequence', state.selectedId, '', q('icAiCombatBtn')));

    q('icAddNoteBtn')?.addEventListener('click', () => {
      if (!state.graph) return;
      const vpRect = vp.getBoundingClientRect();
      const wx = Math.round((vpRect.width * 0.42 - state.panX) / state.zoom);
      const wy = Math.round((vpRect.height * 0.36 - state.panY) / state.zoom);
      state.graph.notes = state.graph.notes || [];
      state.graph.notes.push({
        x: wx,
        y: wy,
        color: ['amber', 'teal', 'rose'][state.graph.notes.length % 3],
        text: '审片批注：检查此处角色对白节奏与镜头景别衔接…',
      });
      renderGraph();
      scheduleSaveLayout();
    });
  }

  function toggleFullscreen(force) {
    const deckCard = q('vasStoryboardDeckCard');
    if (!deckCard) return;
    state.isFullscreen = Boolean(force);
    deckCard.classList.toggle('ic-fullscreen-card', state.isFullscreen);
    const btn = q('icFullscreenBtn');
    if (btn) btn.textContent = state.isFullscreen ? '✕' : '⛶';
    setTimeout(() => fitToScreen(), 60);
  }

  async function loadProject(projectId, forceFit = false) {
    if (!projectId) return;
    const switched = state.projectId !== projectId;
    state.projectId = projectId;
    try {
      const graph = await api(`/v1/projects/${encodeURIComponent(projectId)}/canvas`);
      state.graph = graph;
      if (switched || !state.selectedId || !graph.nodes.some(n => n.id === state.selectedId)) {
        const firstShot = graph.nodes.find(n => n.kind === 'shot') || graph.nodes[0];
        state.selectedId = firstShot ? firstShot.id : null;
        state.multiSelected = state.selectedId ? new Set([state.selectedId]) : new Set();
      }
      renderGraph();
      if (forceFit || switched || !graph.viewport) {
        setTimeout(() => fitToScreen(), 40);
      } else if (graph.viewport) {
        state.panX = graph.viewport.panX ?? 48;
        state.panY = graph.viewport.panY ?? 64;
        state.zoom = graph.viewport.zoom ?? 0.72;
        applyTransform();
      }
      if (window.__vasBridge?.onCanvasGraphUpdated) {
        window.__vasBridge.onCanvasGraphUpdated(graph);
      }
    } catch (_) {
      state.graph = null;
      renderGraph();
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    bindViewportInteractions();
  });

  window.VASInfiniteCanvas = {
    loadProject,
    fitToScreen,
    focusShotNode,
    focusSceneLane,
    highlightPlayingShot,
    auditionVoiceLine,
    mutateCanvas,
    aiExpandSelected: (promptText, btnEl) => aiExpandNode('custom_prompt', state.selectedId, promptText, btnEl),
    getGraph: () => state.graph,
  };
})();
