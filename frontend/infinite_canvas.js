/* 2D Infinite Story & Storyboard Canvas (Miro / Figma / Storyboard-Pro Spatial Graph) */
(() => {
  const q = id => document.getElementById(id);

  const VOICE_OPTIONS = [
    ['', '自动匹配角色声线 (Auto)'],
    ['knight_vanguard', '黑铁重甲骑士 (金属面甲共鸣)'],
    ['narrator_epic', '史诗沉稳旁白 (低频磁性)'],
    ['hero_explorer', '少年探险家 (清朗朝气)'],
    ['ranger_female', '精灵女游侠 (清冷果断)'],
    ['scholar_mage', '奥术学者 (温润睿智)'],
    ['blacksmith_heavy', '铁匠大师 (浑厚粗犷)'],
    ['sentinel_guard', '城邦守卫 (威严头盔)'],
    ['companion_bright', '灵动伙伴 (轻快明亮)'],
  ];

  const ENV_OPTIONS = [
    ['fortress_gate_011', '暮色双塔要塞 · fortress_gate_011'],
    ['cabin_wood_001', '雨夜红门木屋 · cabin_wood_001'],
    ['forest_clearing_002', '迷雾林间空地 · forest_clearing_002'],
    ['stone_watchtower_003', '石砌瞭望塔 · stone_watchtower_003'],
    ['village_square_004', '古村水井广场 · village_square_004'],
    ['ancient_ruins_005', '古老祭坛遗迹 · ancient_ruins_005'],
    ['crimson_hall_006', '深红门后大殿 · crimson_hall_006'],
    ['wooden_bridge_ravine_007', '峡谷木桥 · wooden_bridge_ravine_007'],
    ['snowy_outpost_008', '雪山哨所 · snowy_outpost_008'],
    ['harbor_dock_009', '迷雾木码头 · harbor_dock_009'],
    ['library_sanctum_010', '体素藏书阁 · library_sanctum_010'],
  ];

  const RIG_OPTIONS = [
    ['manual', '手动自由机位 (Manual XYZ)'],
    ['establishing_dolly', '远景建立推镜 (Establishing Dolly)'],
    ['lead_follow', '正前方后退导引跟拍 (Lead Follow)'],
    ['follow_behind', '背影越肩跟随 (Follow Behind)'],
    ['two_shot', '双人对手戏同框 (Two-Shot)'],
    ['ots_dialogue', '双人过肩正反打 (OTS 180°轴线)'],
    ['ots_anchor', '过肩交互目标凝视 (OTS Anchor)'],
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
    'idle', 'walk', 'run', 'sword_slash_combo', 'heavy_overhead_strike',
    'shield_block_impact', 'draw_bow_aim', 'shoot_arrow', 'cast_arcane_spell',
    'ride_mount_gallop', 'brace_wind', 'talk_gesture', 'point_forward',
    'nod', 'shake_head', 'look_at', 'turn', 'step_back',
    'reach', 'open_door', 'hold_lantern', 'startle', 'sigh', 'cheer',
  ];

  let state = {
    projectId: null,
    graph: null,
    panX: 36,
    panY: 36,
    zoom: 0.72,
    selectedId: null,
    isPanning: false,
    spaceDown: false,
    dragNode: null,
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

  function applyTransform() {
    const world = q('icWorld');
    const vp = q('icViewport');
    if (!world || !vp) return;
    world.style.transform = `translate3d(${state.panX}px, ${state.panY}px, 0) scale(${state.zoom})`;
    const gridPx = Math.max(12, Math.round(28 * state.zoom));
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
    const clamped = Math.max(0.22, Math.min(1.85, newZoom));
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
    const spanW = Math.max(400, maxX - minX + 120);
    const spanH = Math.max(300, maxY - minY + 120);
    const z = Math.max(0.25, Math.min(1.05, Math.min(rect.width / spanW, rect.height / spanH)));
    state.zoom = z;
    state.panX = Math.round((rect.width - (maxX - minX) * z) * 0.5 - minX * z);
    state.panY = Math.round((rect.height - (maxY - minY) * z) * 0.5 - minY * z);
    applyTransform();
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
      } catch (_) { /* silent background autosave */ }
    }, 550);
  }

  function renderGraph() {
    const lanesEl = q('icLanesLayer');
    const nodesEl = q('icNodesLayer');
    const notesEl = q('icNotesLayer');
    if (!lanesEl || !nodesEl || !notesEl) return;

    if (!state.graph || !state.graph.nodes?.length) {
      lanesEl.innerHTML = '';
      nodesEl.innerHTML = `<div class="ic-empty-hint" style="left:160px;top:120px">尚未编译分镜图谱 — 请在上方输入构思并点击「✦ 7-Agent 生成分镜」</div>`;
      notesEl.innerHTML = '';
      renderEdges();
      drawMinimap();
      return;
    }

    const lanesHtml = [];
    const nodesHtml = [];

    for (const n of state.graph.nodes) {
      const isSel = state.selectedId === n.id ? 'is-selected' : '';
      if (n.kind === 'scene') {
        lanesHtml.push(`
          <div class="ic-scene-lane ${isSel}" data-node-id="${esc(n.id)}" style="left:${n.x}px;top:${n.y}px;width:${n.w}px;height:${n.h}px">
            <div class="ic-lane-header js-drag-handle" data-node-id="${esc(n.id)}">
              <img class="ic-lane-thumb" src="${esc(n.env_thumb_url)}" alt="" loading="lazy">
              <div class="ic-lane-meta">
                <strong>${esc(n.title)}</strong>
                <span>🏞️ ${esc(n.environment_asset_id)} · ${n.shot_count} 镜 · ${n.duration_sec}s</span>
              </div>
              <button type="button" class="ic-mini-btn js-lane-add-shot" data-scene="${esc(n.scene_id)}" title="在本场末尾追加一个分镜卡">+ 加镜</button>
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
              <span>🎬 STORY BIBLE · 剧本总纲</span>
              <small>${n.resolution[0]}×${n.resolution[1]}</small>
            </div>
            <div class="ic-node-body">
              <h4>${esc(n.title)}</h4>
              <p class="ic-clamp-3">${esc(n.prompt)}</p>
              <div class="ic-cast-row">${castAvatars || '<span class="muted"><small>默认演员组</small></span>'}</div>
              <div class="ic-foot-tags">
                <span>⏱ ${n.duration_sec}s (${n.duration_frames}f)</span>
                <span>♫ ${esc(n.score_theme || 'auto')}</span>
              </div>
            </div>
          </article>
        `);
      } else if (n.kind === 'act') {
        nodesHtml.push(`
          <article class="ic-node ic-node-act ${isSel}" data-node-id="${esc(n.id)}" style="left:${n.x}px;top:${n.y}px;width:${n.w}px">
            <div class="ic-node-bar is-act js-drag-handle" data-node-id="${esc(n.id)}">
              <span>🎭 ACT · 戏剧幕结构</span>
              <small>${esc(n.act_id)}</small>
            </div>
            <div class="ic-node-body">
              <h4>${esc(n.title)}</h4>
              <p class="ic-clamp-2">${esc(n.summary || '承接故事总纲，驱动下辖场次情绪递进。')}</p>
            </div>
          </article>
        `);
      } else if (n.kind === 'shot') {
        const isHit = n.cache_status === 'CACHE_HIT';
        const hitCls = isHit ? 'is-cached' : 'is-dirty';
        const hitLabel = isHit ? '● 缓存命中' : '◐ 待渲染';
        const rigName = n.camera?.rig?.preset || n.camera?.movement?.type || 'static';
        const lens = Math.round(n.camera?.focal_length_mm || 35);
        const lightPreset = n.lighting?.preset || 'night_rain';
        const dlg = n.dialogue;
        const quoteText = dlg
          ? `<strong>${esc(dlg.speaker)}：</strong>「${esc(dlg.text)}」`
          : `<span class="muted">纯视觉动作运镜叙事（点击可在右侧添加台词）</span>`;
        const voiceChip = n.voice_profile ? `<span class="ic-voice-chip">🎙 ${esc(n.voice_profile)}</span>` : '';
        const act0 = n.characters?.[0]?.actions?.[0]?.clip || 'idle';
        const startSec = (n.range[0] / (state.graph.nodes[0]?.fps || 24)).toFixed(2);

        nodesHtml.push(`
          <article class="ic-node ic-node-shot ${hitCls} ${isSel}" data-node-id="${esc(n.id)}" data-shot-id="${esc(n.shot_id)}" style="left:${n.x}px;top:${n.y}px;width:${n.w}px">
            <div class="ic-shot-thumb-wrap js-drag-handle" data-node-id="${esc(n.id)}">
              <img class="ic-shot-img" src="${esc(n.thumb_url)}" alt="${esc(n.shot_id)}" loading="lazy">
              <div class="ic-shot-top-badges">
                <span class="ic-shot-idx">#${String(n.shot_index + 1).padStart(2, '0')} · ${esc(n.shot_id)}</span>
                <span class="ic-cache-pill ${hitCls}">${hitLabel}</span>
              </div>
              <div class="ic-shot-bot-badges">
                <span>🎥 ${lens}mm · ${esc(rigName)}</span>
                <span>☀ ${esc(lightPreset)} · ${n.duration_sec}s</span>
              </div>
              <div class="ic-shot-hover-tools">
                <button type="button" class="ic-hover-btn js-shot-play" data-sec="${startSec}" title="在右侧监视器定位播放此镜头">▶ 试看</button>
                <button type="button" class="ic-hover-btn js-shot-sketch" data-shot="${esc(n.shot_id)}" title="调用无头 Blender 5.3 极速渲染本镜头单帧实拍分镜图">⚡ 3D速写</button>
              </div>
            </div>
            <div class="ic-shot-body">
              <div class="ic-shot-chips">
                <span class="ic-act-chip">🏃 ${esc(act0)}</span>
                ${voiceChip}
              </div>
              <div class="ic-shot-dialogue">${quoteText}</div>
            </div>
            <div class="ic-shot-actions">
              <button type="button" class="ic-act-btn js-shot-op" data-op="move_shot" data-delta="-1" data-shot="${esc(n.shot_id)}" title="向前移动镜头顺序">←</button>
              <button type="button" class="ic-act-btn js-shot-op" data-op="move_shot" data-delta="1" data-shot="${esc(n.shot_id)}" title="向后移动镜头顺序">→</button>
              <button type="button" class="ic-act-btn js-shot-op" data-op="duplicate_shot" data-shot="${esc(n.shot_id)}" title="复制当前镜头">⧉ 复制</button>
              <button type="button" class="ic-act-btn ic-act-primary js-shot-op" data-op="insert_shot_after" data-shot="${esc(n.shot_id)}" title="在此镜头后插入新镜头">+ 插镜</button>
              <button type="button" class="ic-act-btn ic-act-danger js-shot-op" data-op="delete_shot" data-shot="${esc(n.shot_id)}" title="删除此镜头">✕</button>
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
          <span>📌 导演便签</span>
          <div class="ic-note-dots">
            <button type="button" class="ic-color-dot is-amber js-note-color" data-idx="${idx}" data-col="amber"></button>
            <button type="button" class="ic-color-dot is-teal js-note-color" data-idx="${idx}" data-col="teal"></button>
            <button type="button" class="ic-color-dot is-rose js-note-color" data-idx="${idx}" data-col="rose"></button>
            <button type="button" class="ic-note-del js-note-del" data-idx="${idx}">×</button>
          </div>
        </div>
        <textarea class="ic-note-text js-note-input" data-idx="${idx}" rows="4" placeholder="记录分镜灵感、台词节奏或美术参考…">${esc(nt.text || '')}</textarea>
      </div>
    `).join('');

    renderEdges();
    bindDynamicNodeEvents();
    renderInspector();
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
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#b7f072"/>
        </marker>
        <marker id="icArrowHier" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 2 L 8 5 L 0 8 z" fill="#63b3a6"/>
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

    // Select node on click
    world.querySelectorAll('[data-node-id]').forEach(el => {
      el.addEventListener('click', ev => {
        if (ev.target.closest('button, input, textarea, select')) return;
        ev.stopPropagation();
        state.selectedId = el.dataset.nodeId;
        q('icInspector')?.removeAttribute('hidden');
        world.querySelectorAll('.is-selected').forEach(x => x.classList.remove('is-selected'));
        world.querySelectorAll(`[data-node-id="${CSS.escape(state.selectedId)}"]`).forEach(x => x.classList.add('is-selected'));
        renderInspector();
      });
    });

    // Drag handles for Story / Act / Scene Swimlane / Shot cards
    world.querySelectorAll('.js-drag-handle').forEach(handle => {
      handle.addEventListener('pointerdown', ev => {
        if (ev.button !== 0 || ev.target.closest('button')) return;
        ev.stopPropagation();
        const nodeId = handle.dataset.nodeId;
        const node = state.graph?.nodes?.find(n => n.id === nodeId);
        if (!node) return;

        state.selectedId = nodeId;
        renderInspector();
        handle.setPointerCapture(ev.pointerId);

        // If dragging a Scene Swimlane header, carry its child shot cards with it!
        const childShots = node.kind === 'scene'
          ? state.graph.nodes.filter(s => s.kind === 'shot' && s.scene_id === node.scene_id)
          : [];
        const startPositions = new Map([[node.id, [node.x, node.y]]]);
        childShots.forEach(cs => startPositions.set(cs.id, [cs.x, cs.y]));

        state.dragNode = {
          pointerId: ev.pointerId,
          startClientX: ev.clientX,
          startClientY: ev.clientY,
          target: node,
          children: childShots,
          startPositions,
        };
      });
    });

    // Quick Play on Shot card
    world.querySelectorAll('.js-shot-play').forEach(btn => {
      btn.addEventListener('click', ev => {
        ev.stopPropagation();
        window.__vasBridge?.seekMonitorToSec(parseFloat(btn.dataset.sec || '0'));
      });
    });

    // Single-Frame 3D Blender Storyboard Sketch!
    world.querySelectorAll('.js-shot-sketch').forEach(btn => {
      btn.addEventListener('click', async ev => {
        ev.stopPropagation();
        await triggerSingleFrameSketch(btn.dataset.shot, btn);
      });
    });

    // Shot Quick Graph Operations (+ Insert, Duplicate, Reorder, Delete)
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

    // Lane "+ 加镜" button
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

    // Sticky Notes drag, edit, color & delete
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
    toast(`正在调用无头 Blender 5.3 为 ${shotId} 渲染实拍光追分镜图…`);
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
      toast(`✓ ${shotId} 单帧分镜速写已生成并贴回画布！`);
    } catch (err) {
      toast(`单帧速写失败：${err.message}`);
    } finally {
      if (btnEl) { btnEl.disabled = false; btnEl.textContent = origTxt; }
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
    if (btnEl) { btnEl.disabled = true; btnEl.textContent = '✨ AI 裂变中…'; }
    try {
      const res = await api(`/v1/projects/${encodeURIComponent(state.projectId)}/canvas/ai-expand`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, target_id: effTarget, custom_prompt: customPrompt }),
      });
      state.graph = res.canvas;
      if (res.created_shot_ids?.length) {
        state.selectedId = `shot:${res.created_shot_ids[0]}`;
      }
      renderGraph();
      setTimeout(() => fitToScreen(), 60);
      const ca = (res.cached_shots || []).length;
      toast(`${res.summary}（保留缓存 ${ca} 镜）`);
      if (window.__vasBridge?.reloadActiveProject) {
        await window.__vasBridge.reloadActiveProject();
      }
    } catch (err) {
      toast(`AI 局部裂变失败：${err.message}`);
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
      kickerEl.textContent = 'NODE INSPECTOR';
      titleEl.textContent = '点击画布节点精修剧本与运镜';
      box.innerHTML = `<p class="muted"><small>点击左侧无限画布中的 <strong>故事总纲、幕结构、场次泳道</strong> 或 <strong>分镜卡</strong>，即可在此可视化编辑台词、角色声线、运镜机位、焦距与神光母版。</small></p>`;
      return;
    }

    if (node.kind === 'story') {
      kickerEl.textContent = 'STORY BIBLE · 剧本总纲';
      titleEl.textContent = node.title;
      box.innerHTML = `
        <div class="vas-field">
          <label>电影标题</label>
          <input id="icStoryTitle" type="text" value="${esc(node.title)}">
        </div>
        <div class="vas-field">
          <label>故事梗概 / 核心冲突 (Story Logline)</label>
          <textarea id="icStoryPrompt" rows="4">${esc(node.prompt)}</textarea>
        </div>
        <div class="vas-field">
          <label>4 轨动态配乐主题 (Adaptive Score)</label>
          <select id="icStoryScore">
            ${[['auto', '自动匹配题材 (Auto)'], ['epic_vanguard', '要塞骑士史诗 · epic_vanguard'], ['mystery_red_door', '悬疑红门惊悚 · mystery_red_door'], ['frost_alliance', '苍茫冰原冒险 · frost_alliance'], ['none', '无配乐']].map(([k, v]) => `<option value="${k}" ${node.score_theme === k ? 'selected' : ''}>${v}</option>`).join('')}
          </select>
        </div>
        <div class="vas-field">
          <label>建筑空间卷积混响 (Acoustic IR)</label>
          <select id="icStoryReverb">
            ${[['auto', '按场景自动解算 (Auto)'], ['courtyard_citadel', '石砌要塞庭院 (1.15s)'], ['stone_dungeon', '幽深石室大殿 (1.85s)'], ['wood_cabin', '温暖木屋室内 (0.44s)'], ['forest_valley', '林间山谷开阔 (0.78s)'], ['snow_pass', '积雪高山吸音 (0.52s)']].map(([k, v]) => `<option value="${k}" ${node.reverb_preset === k ? 'selected' : ''}>${v}</option>`).join('')}
          </select>
        </div>
        <button id="icSaveStoryBtn" type="button" class="button button-primary button-small button-wide">✓ 保存剧本与母带设定</button>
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
          <label>本幕戏剧目标与情绪推进</label>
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
          <label>本场 3D 地图环境资产</label>
          <select id="icSceneEnv">${envOpts}</select>
        </div>
        <div class="vas-field">
          <label>场次剧情摘要</label>
          <textarea id="icSceneSummary" rows="3">${esc(node.summary)}</textarea>
        </div>
        <button id="icSaveSceneBtn" type="button" class="button button-primary button-small button-wide">✓ 更新场次与所属地图</button>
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
      kickerEl.textContent = `SHOT #${String(node.shot_index + 1).padStart(2, '0')} · #${node.shot_hash || 'new'}`;
      titleEl.textContent = `${node.shot_id} (${node.duration_sec}s)`;
      const dlg = node.dialogue || {};
      const rig = node.camera?.rig || {};
      const curRig = rig.preset || 'manual';
      const curScale = rig.shot_scale || 'MS';
      const curClip = node.characters?.[0]?.actions?.[0]?.clip || 'idle';
      const camPos = (node.camera?.position || [0, -4.5, 1.4]).map(v => Number(v).toFixed(2)).join(', ');
      const camLook = (node.camera?.look_at || [0, 0, 1.4]).map(v => Number(v).toFixed(2)).join(', ');

      box.innerHTML = `
        <img class="ic-insp-preview" src="${esc(node.thumb_url)}" alt="">
        <div class="ic-insp-2col">
          <button id="icInspSketchBtn" type="button" class="button button-quiet button-small">⚡ 渲染单帧图</button>
          <button id="icInspInsertBtn" type="button" class="button button-quiet button-small">+ 其后插入新镜</button>
        </div>
        <div class="vas-field" style="padding:8px;border:1px solid rgba(201,242,123,0.22);border-radius:8px;background:rgba(16,32,38,0.55)">
          <label>✨ AI 局部裂变副驾驶（仅扩展本镜，其余镜头 100% 缓存保留）</label>
          <div class="ic-insp-3col" style="margin-bottom:6px">
            <button id="icInspAiOts" type="button" class="ic-btn" title="拆分为 3 镜 180° 双人正反打">✨ 正反打</button>
            <button id="icInspAiCombat" type="button" class="ic-btn" title="注入 3 镜刀剑顿帧与火星特效">⚔️ 打斗流</button>
            <button id="icInspAiFrame" type="button" class="ic-btn" title="自动消除墙壁遮挡并居中主角视线">🎯 校构图</button>
          </div>
          <div class="ic-insp-2col">
            <input id="icInspAiPrompt" type="text" placeholder="如：骑战马冲锋 / 拉弓齐射 / 释放奥术光束…">
            <button id="icInspAiCustomBtn" type="button" class="button button-quiet button-small">✦ 指令裂变</button>
          </div>
        </div>

        <div class="ic-insp-2col">
          <div class="vas-field">
            <label>镜头时长 (秒)</label>
            <input id="icShotDur" type="number" step="0.2" min="0.5" max="30" value="${node.duration_sec}">
          </div>
          <div class="vas-field">
            <label>主角基础动作</label>
            <select id="icShotClip">
              ${MOTION_OPTIONS.map(m => `<option value="${m}" ${curClip === m ? 'selected' : ''}>${m}</option>`).join('')}
            </select>
          </div>
        </div>

        <div class="ic-insp-2col">
          <div class="vas-field">
            <label>说话角色名</label>
            <input id="icShotSpeaker" type="text" value="${esc(dlg.speaker || '旁白')}" placeholder="如：黑铁守誓者 / 旁白">
          </div>
          <div class="vas-field">
            <label>情绪张力 (驱动配乐/语调)</label>
            <select id="icShotEmotion">
              ${['determined', 'neutral', 'calm', 'cautious', 'startled', 'climax', 'angry', 'sad', 'whisper'].map(em => `<option value="${em}" ${(dlg.emotion || 'neutral') === em ? 'selected' : ''}>${em}</option>`).join('')}
            </select>
          </div>
        </div>

        <div class="vas-field">
          <label>神经配音角色档案 (Voice Profile)</label>
          <select id="icShotVoice">
            ${VOICE_OPTIONS.map(([k, v]) => `<option value="${k}" ${(dlg.voice_id || '') === k ? 'selected' : ''}>${v}</option>`).join('')}
          </select>
        </div>

        <div class="vas-field">
          <label>分镜台词对白（留空则为纯视觉动作镜头）</label>
          <textarea id="icShotText" rows="3" placeholder="输入本镜角色台词或旁白…">${esc(dlg.text || '')}</textarea>
        </div>

        <div class="vas-field">
          <label>语义电影运镜模式 (Camera Rig)</label>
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
            <label>摄影布光母版</label>
            <select id="icShotLight">
              ${LIGHT_OPTIONS.map(([k, v]) => `<option value="${k}" ${(node.lighting?.preset || '') === k ? 'selected' : ''}>${v}</option>`).join('')}
            </select>
          </div>
          <div class="vas-field">
            <label>大气天气粒子</label>
            <select id="icShotWeather">
              ${['clear', 'rain', 'snow', 'embers', 'fog'].map(w => `<option value="${w}" ${(node.lighting?.weather || 'clear') === w ? 'selected' : ''}>${w}</option>`).join('')}
            </select>
          </div>
        </div>

        <div class="vas-field">
          <label>机位坐标 Position (X, Y, Z) / 目标 LookAt</label>
          <div class="ic-insp-2col">
            <input id="icShotCamPos" type="text" value="${esc(camPos)}" title="Camera Position">
            <input id="icShotCamLook" type="text" value="${esc(camLook)}" title="Camera LookAt">
          </div>
        </div>

        <button id="icSaveShotBtn" type="button" class="button button-primary button-small button-wide">✓ 应用分镜修改并同步 VSDL</button>
      `;

      q('icInspSketchBtn')?.addEventListener('click', () => triggerSingleFrameSketch(node.shot_id, q('icInspSketchBtn')));
      q('icInspInsertBtn')?.addEventListener('click', () => mutateCanvas('insert_shot_after', { shot_id: node.shot_id }));
      q('icInspAiOts')?.addEventListener('click', () => aiExpandNode('split_dialogue_ots', node.id, '', q('icInspAiOts')));
      q('icInspAiCombat')?.addEventListener('click', () => aiExpandNode('inject_combat_sequence', node.id, '', q('icInspAiCombat')));
      q('icInspAiFrame')?.addEventListener('click', () => aiExpandNode('auto_fix_framing', node.id, '', q('icInspAiFrame')));
      q('icInspAiCustomBtn')?.addEventListener('click', () => aiExpandNode('custom_prompt', node.id, q('icInspAiPrompt')?.value || '', q('icInspAiCustomBtn')));
      q('icSaveShotBtn')?.addEventListener('click', () => {
        const parseVec = str => {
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
    ctx.fillStyle = '#070e12';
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
        ctx.fillStyle = 'rgba(38, 72, 68, 0.36)';
        ctx.strokeStyle = 'rgba(98, 212, 174, 0.45)';
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeRect(rx, ry, rw, rh);
      } else if (n.kind === 'story') {
        ctx.fillStyle = '#75bd9c';
        ctx.fillRect(rx, ry, rw, rh);
      } else if (n.kind === 'act') {
        ctx.fillStyle = '#5fa0d6';
        ctx.fillRect(rx, ry, rw, rh);
      } else if (n.kind === 'shot') {
        ctx.fillStyle = n.cache_status === 'CACHE_HIT' ? '#c9f27b' : '#f4b860';
        ctx.fillRect(rx, ry, rw, rh);
      }
    }

    // Draw active viewport rectangle
    const vRect = vp.getBoundingClientRect();
    if (vRect.width > 0) {
      const vx = ((-state.panX / state.zoom) - minX) * sc;
      const vy = ((-state.panY / state.zoom) - minY) * sc;
      const vw = (vRect.width / state.zoom) * sc;
      const vh = (vRect.height / state.zoom) * sc;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.strokeRect(vx, vy, vw, vh);
    }
  }

  function bindViewportInteractions() {
    const vp = q('icViewport');
    if (!vp) return;

    // Cursor-centered wheel zoom
    vp.addEventListener('wheel', ev => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.11 : 0.90;
      zoomAround(state.zoom * factor, ev.clientX, ev.clientY);
    }, { passive: false });

    // Background / Middle-click / Space+Drag panning
    vp.addEventListener('pointerdown', ev => {
      if (ev.target.closest('.ic-minimap-wrap, .ic-hud-hint')) return;
      const onCard = ev.target.closest('.ic-node, .ic-sticky-note, .ic-lane-header');
      if (onCard && ev.button === 0 && !state.spaceDown) return;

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

    // Global pointermove/up for Node dragging (smooth 60fps DOM + SVG Bezier update!)
    window.addEventListener('pointermove', ev => {
      if (!state.dragNode) return;
      const d = state.dragNode;
      const dx = (ev.clientX - d.startClientX) / state.zoom;
      const dy = (ev.clientY - d.startClientY) / state.zoom;

      const [ox, oy] = d.startPositions.get(d.target.id);
      d.target.x = Math.round(ox + dx);
      d.target.y = Math.round(oy + dy);
      const el = document.querySelector(`[data-node-id="${CSS.escape(d.target.id)}"]`);
      if (el) { el.style.left = `${d.target.x}px`; el.style.top = `${d.target.y}px`; }

      for (const ch of d.children) {
        const [cx, cy] = d.startPositions.get(ch.id);
        ch.x = Math.round(cx + dx);
        ch.y = Math.round(cy + dy);
        const cel = document.querySelector(`[data-node-id="${CSS.escape(ch.id)}"]`);
        if (cel) { cel.style.left = `${ch.x}px`; cel.style.top = `${ch.y}px`; }
      }
      renderEdges();
      drawMinimap();
    });

    window.addEventListener('pointerup', () => {
      if (state.dragNode) {
        state.dragNode = null;
        scheduleSaveLayout();
      }
    });

    window.addEventListener('keydown', ev => {
      if (ev.code === 'Space' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
        state.spaceDown = true;
      } else if (ev.key === 'Escape' && state.isFullscreen) {
        toggleFullscreen(false);
      }
    });
    window.addEventListener('keyup', ev => {
      if (ev.code === 'Space') state.spaceDown = false;
    });

    // Minimap click-to-jump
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

    // Top toolbar buttons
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
      toast('✦ 已按「幕 → 场次泳道 → 镜头流」重新智能排布');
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
        text: '导演批注：注意此处的镜头推拉节奏与配乐情绪递进…',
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
    if (btn) btn.textContent = state.isFullscreen ? '✕ 退出全屏' : '⛶ 全屏画布';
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
      }
      renderGraph();
      if (forceFit || switched || !graph.viewport) {
        setTimeout(() => fitToScreen(), 40);
      } else if (graph.viewport) {
        state.panX = graph.viewport.panX ?? 36;
        state.panY = graph.viewport.panY ?? 36;
        state.zoom = graph.viewport.zoom ?? 0.72;
        applyTransform();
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
  };
})();
