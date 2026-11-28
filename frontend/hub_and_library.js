/* Voxel Studio PRO — Multi-Project Hub, Character Voice Casting & Universal 3D/2D/Audio Library (`hub_and_library.js`) */
(() => {
  const q = id => document.getElementById(id);

  function esc(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function notify(msg) {
    if (window.__vasBridge?.notify) {
      window.__vasBridge.notify(msg);
      return;
    }
    const t = q('toast');
    if (!t) return;
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(notify._t);
    notify._t = setTimeout(() => { t.hidden = true; }, 3000);
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const d = data.detail;
      throw new Error(typeof d === 'object' ? (d.message || JSON.stringify(d)) : (d || `HTTP ${resp.status}`));
    }
    return data;
  }

  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(String(r.result || ''));
      r.onerror = () => reject(new Error('读取本地文件失败'));
      r.readAsDataURL(file);
    });
  }

  // =========================================================================
  // 1. MULTI-PROJECT HUB (`#vasPane_hub`)
  // =========================================================================
  let hubFilterStyle = 'all';
  let hubShowArchived = false;

  async function loadProjectsHub() {
    const grid = q('lpHubGrid');
    if (!grid) return;
    const searchQ = q('lpHubSearchInput')?.value?.trim() || '';
    const params = new URLSearchParams({
      include_archived: String(hubShowArchived),
      style: hubFilterStyle === 'rendered' ? 'all' : hubFilterStyle,
      q: searchQ,
    });

    try {
      const res = await apiJson(`/v1/projects-hub?${params.toString()}`);
      let items = res.items || [];
      if (hubFilterStyle === 'rendered') {
        items = items.filter(x => x.has_rendered_media);
      }

      const c3d = res.counts_by_style?.['3d_voxel'] ?? items.filter(x => x.pipeline_style === '3d_voxel').length;
      const c2d = res.counts_by_style?.['2d_npr'] ?? items.filter(x => x.pipeline_style === '2d_npr').length;
      const cRen = res.counts_by_style?.rendered ?? items.filter(x => x.has_rendered_media).length;

      const kpiBox = q('lpHubKpis');
      if (kpiBox) {
        kpiBox.innerHTML = `
          <div class="vas-kpi"><span>全部项目</span><strong>${res.count} 个</strong></div>
          <div class="vas-kpi"><span>🧊 3D 体素电影</span><strong>${c3d} 个</strong></div>
          <div class="vas-kpi"><span>🎨 2D / 2.5D 动画</span><strong>${c2d} 个</strong></div>
          <div class="vas-kpi"><span>✓ 已输出成片</span><strong>${cRen} 个</strong></div>
        `;
      }

      if (!items.length) {
        grid.innerHTML = `
          <div class="lp-empty-hero" style="grid-column:1/-1">
            <h3>暂无匹配的动画项目</h3>
            <p class="muted">可点击右上角新建 3D 体素或 2D/2.5D 动画，或扫描本地磁盘同步外部 Agent 生成的工程。</p>
          </div>
        `;
        return;
      }

      grid.innerHTML = items.map(p => {
        const is2d = p.pipeline_style === '2d_npr';
        const pipeBadge = is2d
          ? `<span class="lp-pipe-badge is-2d">🎨 2D / 2.5D 动画</span>`
          : `<span class="lp-pipe-badge is-3d">🧊 3D 体素</span>`;
        const mediaBadge = p.has_rendered_media
          ? `<span class="vas-badge vas-badge-hit">✓ 已成片</span>`
          : `<span class="vas-badge vas-badge-miss">分镜草稿</span>`;
        const spkHtml = (p.speakers || []).length
          ? p.speakers.map(s => `<span class="lp-entity-chip is-cast">🎙 ${esc(s)}</span>`).join('')
          : `<span class="muted" style="font-size:.72rem">纯视觉动作短片</span>`;
        const updDate = (p.updated_at || '').slice(0, 16).replace('T', ' ');

        return `
          <article class="lp-hub-card ${p.archived ? 'is-archived' : ''}" data-pid="${esc(p.project_id)}">
            <div class="lp-hub-cover js-hub-open" data-pid="${esc(p.project_id)}">
              <img src="${esc(p.cover_url)}" alt="${esc(p.title)}" loading="lazy" onerror="this.style.opacity='0.2'">
              <div class="lp-shot-top">
                ${pipeBadge}
                ${mediaBadge}
              </div>
              <span class="lp-shot-dur">${p.scenes_count}场 · ${p.shots_count}镜 · ${p.duration_sec}s</span>
            </div>
            <div class="lp-hub-body">
              <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:8px">
                <strong class="lp-hub-title js-hub-open" data-pid="${esc(p.project_id)}">${esc(p.title)}</strong>
                <code class="lp-tiny-code">Rev ${p.current_revision}</code>
              </div>
              <div class="lp-hub-meta">
                <span><code>${esc(p.project_id)}</code></span>
                <span>${p.disk_mb > 0 ? `${p.disk_mb} MB` : '轻量剧本'} · ${esc(updDate)}</span>
              </div>
              <div class="lp-hub-cast">${spkHtml}</div>
            </div>
            <div class="lp-hub-foot">
              <button type="button" class="button button-primary button-small js-hub-open" data-pid="${esc(p.project_id)}">进入剧本审片 →</button>
              <div style="display:flex;gap:4px">
                <button type="button" class="ic-act-btn js-hub-dup" data-pid="${esc(p.project_id)}" data-title="${esc(p.title)}" title="克隆副本">⧉ 克隆</button>
                <button type="button" class="ic-act-btn js-hub-rename" data-pid="${esc(p.project_id)}" data-title="${esc(p.title)}" title="重命名">✎</button>
                <button type="button" class="ic-act-btn js-hub-arch" data-pid="${esc(p.project_id)}" data-arch="${p.archived ? '0' : '1'}" title="${p.archived ? '取消归档' : '归档项目'}">${p.archived ? '恢复' : '归档'}</button>
                <button type="button" class="ic-act-btn ic-act-danger js-hub-del" data-pid="${esc(p.project_id)}" data-title="${esc(p.title)}" title="删除项目">✕</button>
              </div>
            </div>
          </article>
        `;
      }).join('');

      grid.querySelectorAll('.js-hub-open').forEach(el => {
        el.addEventListener('click', () => {
          window.__vasBridge?.openProjectInStudio(el.dataset.pid);
        });
      });

      grid.querySelectorAll('.js-hub-dup').forEach(btn => {
        btn.addEventListener('click', async () => {
          btn.disabled = true;
          try {
            const dup = await apiJson(`/v1/projects/${encodeURIComponent(btn.dataset.pid)}/duplicate`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ new_title: `${btn.dataset.title} (副本)` }),
            });
            notify(`已克隆项目：${dup.title}`);
            await window.__vasBridge?.refreshProjectListOnly?.();
            await loadProjectsHub();
          } catch (err) {
            notify(`克隆失败：${err.message}`);
          } finally {
            btn.disabled = false;
          }
        });
      });

      grid.querySelectorAll('.js-hub-rename').forEach(btn => {
        btn.addEventListener('click', async () => {
          const nextTitle = window.prompt('输入新的影片项目名称：', btn.dataset.title || '');
          if (!nextTitle || !nextTitle.trim()) return;
          try {
            await apiJson(`/v1/projects/${encodeURIComponent(btn.dataset.pid)}/meta`, {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ title: nextTitle.trim() }),
            });
            notify('已更新项目名称');
            await window.__vasBridge?.refreshProjectListOnly?.();
            await loadProjectsHub();
          } catch (err) {
            notify(`重命名失败：${err.message}`);
          }
        });
      });

      grid.querySelectorAll('.js-hub-arch').forEach(btn => {
        btn.addEventListener('click', async () => {
          const toArch = btn.dataset.arch === '1';
          try {
            await apiJson(`/v1/projects/${encodeURIComponent(btn.dataset.pid)}/meta`, {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ archived: toArch }),
            });
            notify(toArch ? '已归档该项目' : '已恢复该项目');
            await window.__vasBridge?.refreshProjectListOnly?.();
            await loadProjectsHub();
          } catch (err) {
            notify(`操作失败：${err.message}`);
          }
        });
      });

      grid.querySelectorAll('.js-hub-del').forEach(btn => {
        btn.addEventListener('click', async () => {
          if (!window.confirm(`确认从工作台移除项目「${btn.dataset.title}」吗？`)) return;
          try {
            await apiJson(`/v1/projects/${encodeURIComponent(btn.dataset.pid)}`, { method: 'DELETE' });
            notify(`已删除项目 ${btn.dataset.title}`);
            await window.__vasBridge?.refreshProjectListOnly?.();
            await loadProjectsHub();
          } catch (err) {
            notify(`删除失败：${err.message}`);
          }
        });
      });
    } catch (err) {
      notify(`加载项目中心失败：${err.message}`);
    }
  }

  // =========================================================================
  // 2. CHARACTER VOICE CASTING & BINDING BOARD (`#vasPane_casting`)
  // =========================================================================
  let cachedCastingData = null;

  function buildVoiceOptionsHtml(selectedVal) {
    if (!cachedCastingData) return '';
    const samples = cachedCastingData.zero_shot_samples || [];
    const officials = cachedCastingData.official_voices || [];
    const sampleOpts = samples.map(s =>
      `<option value="${esc(s.voice_key)}" ${selectedVal === s.voice_key ? 'selected' : ''}>🌟 零样本声纹 · ${esc(s.stem)} (${s.size_kb} KB)</option>`
    ).join('');
    const offOpts = officials.map(v =>
      `<option value="${esc(v.voice_id)}" ${selectedVal === v.voice_id ? 'selected' : ''}>🎙 豆包3.0官方 · ${esc(v.label)}</option>`
    ).join('');
    return `
      <optgroup label="豆包 3.0 官方旗舰声优 (seed-tts-3.0)">${offOpts}</optgroup>
      ${samples.length ? `<optgroup label="本地零样本克隆声纹库 (assets/voices)">${sampleOpts}</optgroup>` : ''}
    `;
  }

  async function loadVoiceCastingBoard() {
    const rosterWrap = q('lpVoiceRosterWrap');
    const samplesWrap = q('lpZeroShotSamplesList');
    const charModelsWrap = q('lpCharVoiceModelsGrid');
    if (!rosterWrap) return;

    try {
      const data = await apiJson('/v1/voice-casting');
      cachedCastingData = data;

      // Populate custom bind target select too
      const addSel = q('lpNewBindVoiceSelect');
      if (addSel) addSel.innerHTML = buildVoiceOptionsHtml('zh_male_taocheng_uranus_bigtts');

      if (samplesWrap) {
        const samples = data.zero_shot_samples || [];
        samplesWrap.innerHTML = samples.length
          ? samples.map(s => `
              <div class="lp-sample-chip">
                <div>
                  <strong><code>${esc(s.voice_key)}</code></strong>
                  <small class="muted" style="margin-left:6px">${s.duration_sec ? `${s.duration_sec}s · ` : ''}${s.size_kb} KB</small>
                </div>
                <audio src="${esc(s.stream_url)}" controls preload="none" style="height:26px;width:190px"></audio>
              </div>
            `).join('')
          : '<p class="muted"><small>尚无自定义声纹样本，可在上方上传任意 5–20 秒干净人声自动启用零样本克隆。</small></p>';
      }

      const roster = data.speakers_roster || [];
      if (!roster.length) {
        rosterWrap.innerHTML = '<p class="muted" style="padding:1rem">暂无剧组说话角色，可在上方新增角色名进行预绑定。</p>';
      } else {
        const rows = roster.map(r => {
          const curTarget = r.binding?.target_voice || r.effective_voice || 'zh_male_taocheng_uranus_bigtts';
          const curEmo = r.binding?.default_emotion || 'determined';
          const isBound = Boolean(r.binding);
          const projsTxt = (r.projects || []).join('、') || '全局通用角色';
          return `
            <tr data-spk="${esc(r.speaker)}">
              <td>
                <div style="display:flex;align-items:center;gap:6px">
                  <strong>${esc(r.speaker)}</strong>
                  <span class="vas-badge ${isBound ? 'vas-badge-hit' : 'vas-badge-miss'}">${isBound ? '✓ 已锁定声纹' : '默认分配'}</span>
                </div>
                <div class="muted" style="font-size:.7rem;margin-top:2px">登场项目：${esc(projsTxt)}</div>
              </td>
              <td style="min-width:185px;max-width:240px">
                <select class="sp-tbl-select js-cast-target" style="width:100%">
                  ${buildVoiceOptionsHtml(curTarget)}
                </select>
              </td>
              <td>
                <select class="sp-tbl-select js-cast-emo" style="width:104px">
                  ${['determined', 'neutral', 'serious', 'angry', 'whisper', 'startled', 'smirk'].map(e => `<option value="${e}" ${curEmo === e ? 'selected' : ''}>${e}</option>`).join('')}
                </select>
              </td>
              <td style="min-width:155px">
                <input type="text" class="sp-tbl-input js-cast-testline" value="我是${esc(r.speaker)}，准备好出发了吗？" style="width:100%">
              </td>
              <td style="white-space:nowrap">
                <div style="display:flex;gap:5px">
                  <button type="button" class="button button-quiet button-small js-cast-audition">🎧 试音</button>
                  <button type="button" class="button button-primary button-small js-cast-save">✓ 绑定</button>
                  ${isBound ? `<button type="button" class="ic-act-btn ic-act-danger js-cast-unbind" title="解除自定义绑定">✕</button>` : ''}
                </div>
                <audio class="js-cast-audio" controls style="height:26px;width:200px;margin-top:4px" hidden></audio>
              </td>
            </tr>
          `;
        }).join('');

        rosterWrap.innerHTML = `
          <table class="sp-laper-table">
            <thead>
              <tr>
                <th>剧组说话人 / 角色名</th>
                <th>绑定专属音色 (豆包 3.0 / 零样本声纹)</th>
                <th>默认情绪</th>
                <th>试音台词</th>
                <th>试听与持久化绑定</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        `;

        rosterWrap.querySelectorAll('.js-cast-audition').forEach(btn => {
          btn.addEventListener('click', async () => {
            const tr = btn.closest('tr');
            const spk = tr.dataset.spk;
            const vid = tr.querySelector('.js-cast-target').value;
            const emo = tr.querySelector('.js-cast-emo').value;
            const txt = tr.querySelector('.js-cast-testline').value.trim() || `我是${spk}。`;
            const aud = tr.querySelector('.js-cast-audio');
            if (window.VASInfiniteCanvas?.auditionVoiceLine) {
              await window.VASInfiniteCanvas.auditionVoiceLine(spk, txt, emo, vid, btn, aud);
            }
          });
        });

        rosterWrap.querySelectorAll('.js-cast-save').forEach(btn => {
          btn.addEventListener('click', async () => {
            const tr = btn.closest('tr');
            const spk = tr.dataset.spk;
            const target_voice = tr.querySelector('.js-cast-target').value;
            const default_emotion = tr.querySelector('.js-cast-emo').value;
            btn.disabled = true;
            try {
              await apiJson('/v1/voice-casting/bind', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ character_key: spk, target_voice, default_emotion }),
              });
              notify(`已将角色「${spk}」永久绑定至 ${target_voice}`);
              await loadVoiceCastingBoard();
            } catch (err) {
              notify(`绑定失败：${err.message}`);
            } finally {
              btn.disabled = false;
            }
          });
        });

        rosterWrap.querySelectorAll('.js-cast-unbind').forEach(btn => {
          btn.addEventListener('click', async () => {
            const spk = btn.closest('tr').dataset.spk;
            await apiJson(`/v1/voice-casting/bind/${encodeURIComponent(spk)}`, { method: 'DELETE' });
            notify(`已恢复「${spk}」为默认音色`);
            await loadVoiceCastingBoard();
          });
        });
      }

      if (charModelsWrap) {
        charModelsWrap.innerHTML = (data.character_assets || []).map(c => {
          const is2d = c.pipeline_style === '2d_npr';
          const curVoice = c.bound_voice || 'zh_male_taocheng_uranus_bigtts';
          return `
            <div class="lp-char-cast-card" data-cid="${esc(c.asset_id)}">
              <img src="${esc(c.thumbnail_url)}" alt="${esc(c.asset_id)}" loading="lazy">
              <div class="lp-char-cast-body">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
                  <strong>${esc(c.asset_id)}</strong>
                  <span class="lp-pipe-badge ${is2d ? 'is-2d' : 'is-3d'}">${is2d ? '2D/NPR' : '3D体素'}</span>
                </div>
                <select class="sp-tbl-select js-model-voice" style="width:100%;margin-top:6px">
                  ${buildVoiceOptionsHtml(curVoice)}
                </select>
                <button type="button" class="button button-quiet button-small button-wide js-model-bind" style="margin-top:6px">
                  ${c.bound_voice ? '✓ 更新模型声纹' : '绑定此模型声纹'}
                </button>
              </div>
            </div>
          `;
        }).join('');

        charModelsWrap.querySelectorAll('.js-model-bind').forEach(btn => {
          btn.addEventListener('click', async () => {
            const card = btn.closest('.lp-char-cast-card');
            const cid = card.dataset.cid;
            const tv = card.querySelector('.js-model-voice').value;
            await apiJson('/v1/voice-casting/bind', {
              method: 'PUT',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ character_key: cid, character_asset_id: cid, target_voice: tv }),
            });
            notify(`已绑定模型 ${cid} 默认声纹`);
            await loadVoiceCastingBoard();
          });
        });
      }
    } catch (err) {
      notify(`加载角色声纹中心失败：${err.message}`);
    }
  }

  // =========================================================================
  // 3. UNIVERSAL AUDIO LIBRARY & 2D SOURCE ART LIBRARY (`#vasPane_assets`)
  // =========================================================================
  let audioCatFilter = 'all';

  async function loadUniversalAudioLibrary() {
    const wrap = q('lpAudioLibTableWrap');
    if (!wrap) return;
    const qStr = q('lpAudioSearchInput')?.value?.trim() || '';
    try {
      const res = await apiJson(`/v1/library/audio?category=${encodeURIComponent(audioCatFilter)}&q=${encodeURIComponent(qStr)}`);
      const badge = q('lpAudioStatsBadge');
      if (badge) {
        badge.textContent = `共 ${res.count} 项 (BGM ${res.counts.bgm} · SFX ${res.counts.sfx} · 声纹 ${res.counts.voices})`;
      }
      const items = res.items || [];
      if (!items.length) {
        wrap.innerHTML = '<p class="muted" style="padding:1.5rem;text-align:center">未找到匹配的音频文件</p>';
        return;
      }
      const catNames = { bgm: '🎼 BGM 配乐', sfx: '🔊 SFX 音效', voices: '🎙 声纹样本' };
      const rows = items.slice(0, 120).map(it => `
        <tr>
          <td><span class="lp-entity-chip ${it.category === 'bgm' ? 'is-cast' : ''}">${catNames[it.category] || it.category}</span></td>
          <td>
            <strong><code>${esc(it.id)}</code></strong>
            ${it.is_sub_stem ? `<span class="muted" style="font-size:.7rem;margin-left:6px">(${esc(it.relpath)})</span>` : ''}
          </td>
          <td>${it.duration_sec ? `${it.duration_sec}s` : '—'} · <span class="muted">${it.size_kb} KB</span></td>
          <td style="min-width:230px">
            <audio src="${esc(it.stream_url)}" controls preload="none" style="height:28px;width:220px"></audio>
          </td>
          <td>
            ${it.category === 'bgm' && !it.is_sub_stem
              ? `<button type="button" class="button button-quiet button-small js-bind-proj-bgm" data-bgm="${esc(it.id)}">设为当前项目配乐</button>`
              : `<span class="muted" style="font-size:.72rem">全局可引用</span>`
            }
          </td>
        </tr>
      `).join('');

      wrap.innerHTML = `
        <table class="sp-laper-table">
          <thead>
            <tr>
              <th>分类</th>
              <th>音频资产标识 (ID)</th>
              <th>时长 / 大小</th>
              <th>在线试听</th>
              <th>快捷操作</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;

      wrap.querySelectorAll('.js-bind-proj-bgm').forEach(btn => {
        btn.addEventListener('click', async () => {
          const pid = window.__vasBridge?.getActiveProjectId?.();
          if (!pid) return notify('请先选择一个活跃项目');
          try {
            await apiJson('/v1/library/audio/bind-project-bgm', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ project_id: pid, bgm_asset: btn.dataset.bgm }),
            });
            notify(`已将配乐「${btn.dataset.bgm}」绑定至当前项目！`);
            await window.__vasBridge?.reloadActiveProject?.();
          } catch (err) {
            notify(`绑定配乐失败：${err.message}`);
          }
        });
      });
    } catch (err) {
      notify(`加载音频库失败：${err.message}`);
    }
  }

  async function load2DSourceArtLibrary() {
    const grid = q('lpSourceArtGrid');
    if (!grid) return;
    try {
      const res = await apiJson('/v1/library/source-art');
      const badge = q('lpSourceArtBadge');
      if (badge) badge.textContent = `${res.count} 个原画/分层部件`;
      const items = res.items || [];
      if (!items.length) {
        grid.innerHTML = '<p class="muted" style="padding:1.5rem">暂无 2D 原画素材，可点击右上角上传背景图、角色部件或透明道具 PNG。</p>';
        return;
      }
      const roleMap = {
        stage_or_prop: '🖼 舞台/道具原画',
        puppet_part: '🧩 2.5D 角色部件',
        face_atlas: '😊 2D 表情切片',
        mesh_3d: '📦 3D/VRM 网格',
      };
      grid.innerHTML = items.map(it => `
        <article class="vas-asset-card">
          <div class="vas-asset-thumb" style="background:#090a0e">
            ${it.preview_url
              ? `<img src="${esc(it.preview_url)}" alt="${esc(it.filename)}" loading="lazy" style="object-fit:contain;padding:4px">`
              : `<div style="display:grid;place-items:center;height:100%" class="muted"><code>${esc(it.filename)}</code></div>`
            }
            <div class="vas-asset-head">
              <span class="vas-badge vas-badge-hit">${roleMap[it.role] || it.role}</span>
            </div>
          </div>
          <div class="vas-asset-body">
            <strong class="vas-asset-name" title="${esc(it.relpath)}">${esc(it.filename)}</strong>
            <code class="vas-uri-pill" title="${esc(it.relpath)}">${esc(it.relpath)}</code>
            <div style="display:flex;gap:5px;margin-top:4px">
              ${it.is_image ? `<button type="button" class="ic-act-btn js-art-to-stage" data-path="${esc(it.relpath)}" style="flex:1">→ 转 2.5D 舞台</button>` : ''}
              ${it.is_image ? `<button type="button" class="ic-act-btn js-art-to-prop" data-path="${esc(it.relpath)}" style="flex:1">→ 转 2D 道具</button>` : ''}
            </div>
          </div>
        </article>
      `).join('');

      grid.querySelectorAll('.js-art-to-stage').forEach(btn => {
        btn.addEventListener('click', () => {
          const dlg = q('vasStage25dDialog');
          if (!dlg) return;
          q('stage25dBgPathInput').value = btn.dataset.path;
          dlg.showModal();
        });
      });

      grid.querySelectorAll('.js-art-to-prop').forEach(btn => {
        btn.addEventListener('click', () => {
          const dlg = q('vasProp2dDialog');
          if (!dlg) return;
          q('prop2dPathInput').value = btn.dataset.path;
          dlg.showModal();
        });
      });
    } catch (err) {
      notify(`加载 2D 素材库失败：${err.message}`);
    }
  }

  // =========================================================================
  // 4. BIND EVENTS FOR HUB, VOICE CASTING, AUDIO UPLOAD & 2D FORGE DIALOGS
  // =========================================================================
  function bindHubAndLibraryEvents() {
    // Hub Filters & Search
    document.querySelectorAll('.js-hub-filter').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.js-hub-filter').forEach(b => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        const f = btn.dataset.hfilter;
        if (f === 'archived') {
          hubShowArchived = true;
          hubFilterStyle = 'all';
        } else {
          hubShowArchived = false;
          hubFilterStyle = f || 'all';
        }
        loadProjectsHub();
      });
    });
    q('lpHubSearchInput')?.addEventListener('input', () => {
      clearTimeout(loadProjectsHub._t);
      loadProjectsHub._t = setTimeout(loadProjectsHub, 200);
    });
    q('lpHubNew3dBtn')?.addEventListener('click', () => window.__vasBridge?.openNewFilmPreset?.('red_door'));
    q('lpHubNew2dBtn')?.addEventListener('click', () => window.__vasBridge?.openNewFilmPreset?.('boss_cat_2d'));
    q('lpHubSyncBtn')?.addEventListener('click', async () => {
      await window.__vasBridge?.syncDiskProjects?.();
      await loadProjectsHub();
    });

    // Voice Casting: Add Custom Character Binding & Upload Voice Sample
    q('lpAddCustomBindBtn')?.addEventListener('click', async () => {
      const spk = q('lpNewBindSpeakerInput')?.value?.trim();
      const tv = q('lpNewBindVoiceSelect')?.value;
      if (!spk || !tv) return notify('请填写角色名并选择绑定音色');
      await apiJson('/v1/voice-casting/bind', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ character_key: spk, target_voice: tv, default_emotion: 'determined' }),
      });
      q('lpNewBindSpeakerInput').value = '';
      notify(`已新增角色「${spk}」的声纹绑定`);
      await loadVoiceCastingBoard();
    });

    q('lpUploadVoiceSampleBtn')?.addEventListener('click', async () => {
      const vid = q('lpSampleIdInput')?.value?.trim();
      const file = q('lpSampleFileInput')?.files?.[0];
      if (!vid || !file) return notify('请填写声纹标识并选择本地 .mp3 / .wav 人声文件');
      const btn = q('lpUploadVoiceSampleBtn');
      btn.disabled = true;
      btn.textContent = '上传转码中…';
      try {
        const b64 = await fileToDataUrl(file);
        const res = await apiJson('/v1/voice-casting/upload-sample', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ voice_id: vid, audio_base64: b64, filename: file.name }),
        });
        q('lpSampleIdInput').value = '';
        q('lpSampleFileInput').value = '';
        notify(`零样本声纹「${res.voice_key}」已入库！现在可绑定给任意角色`);
        await loadVoiceCastingBoard();
      } catch (err) {
        notify(`上传声纹失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '＋ 上传入库';
      }
    });

    // Universal Audio Library Filters & Upload
    document.querySelectorAll('.js-audio-cat').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.js-audio-cat').forEach(b => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        audioCatFilter = btn.dataset.acat || 'all';
        loadUniversalAudioLibrary();
      });
    });
    q('lpAudioSearchInput')?.addEventListener('input', () => {
      clearTimeout(loadUniversalAudioLibrary._t);
      loadUniversalAudioLibrary._t = setTimeout(loadUniversalAudioLibrary, 200);
    });
    q('lpUploadAudioBtn')?.addEventListener('click', async () => {
      const cat = q('lpUploadAudioCatSelect')?.value || 'sfx';
      const itemId = q('lpUploadAudioIdInput')?.value?.trim();
      const file = q('lpUploadAudioFileInput')?.files?.[0];
      if (!itemId || !file) return notify('请填写音频 ID（英文/下划线）并选择音频文件');
      const btn = q('lpUploadAudioBtn');
      btn.disabled = true;
      btn.textContent = '转码入库中…';
      try {
        const b64 = await fileToDataUrl(file);
        await apiJson('/v1/library/audio/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ category: cat, item_id: itemId, audio_base64: b64, filename: file.name }),
        });
        q('lpUploadAudioIdInput').value = '';
        q('lpUploadAudioFileInput').value = '';
        notify(`音频「${itemId}」已标准化转码并入库至 assets/${cat}/`);
        await loadUniversalAudioLibrary();
      } catch (err) {
        notify(`音频上传失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '＋ 上传音频入库';
      }
    });

    // 2D Source Art Upload
    q('lpUploadSourceArtBtn')?.addEventListener('click', async () => {
      const folder = q('lpArtFolderInput')?.value?.trim() || 'custom_2d';
      const file = q('lpArtFileInput')?.files?.[0];
      if (!file) return notify('请先选择要上传的 2D 原画 PNG / WebP / GLB 文件');
      const btn = q('lpUploadSourceArtBtn');
      btn.disabled = true;
      btn.textContent = '上传中…';
      try {
        const b64 = await fileToDataUrl(file);
        const res = await apiJson('/v1/library/source-art/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ folder, filename: file.name, file_base64: b64 }),
        });
        q('lpArtFileInput').value = '';
        notify(`已上传 2D 素材：${res.relpath}`);
        await load2DSourceArtLibrary();
      } catch (err) {
        notify(`上传失败：${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = '＋ 上传 2D 原画素材';
      }
    });

    // 2D / NPR Character Forge Dialog (`#vasNprCharDialog`)
    const nprDlg = q('vasNprCharDialog');
    if (nprDlg) {
      q('vasOpenNprCharBtn')?.addEventListener('click', () => nprDlg.showModal());
      q('closeNprCharBtn')?.addEventListener('click', () => nprDlg.close());
      q('submitNprCharBtn')?.addEventListener('click', async () => {
        const btn = q('submitNprCharBtn');
        const st = q('nprCharStatus');
        btn.disabled = true;
        btn.textContent = '正在 Blender 5.3 构建 2D/NPR 角色…';
        st.textContent = '正在执行轮廓描边、三阶赛璐璐着色与骨骼绑定…';
        st.hidden = false;
        try {
          const mode = q('nprCharModeSelect').value;
          const payload = {
            asset_id: q('nprCharIdInput').value.trim(),
            mode,
            archetype: q('nprCharArchSelect').value,
            parts_dir: mode === 'rig_25d_parts' ? (q('nprPartsDirInput').value.trim() || 'assets/source_art/boss_cat/parts') : null,
            faces_dir: mode === 'rig_25d_parts' ? (q('nprFacesDirInput').value.trim() || 'assets/source_art/boss_cat/faces') : null,
            glb_path: mode === 'import_glb' ? q('nprPartsDirInput').value.trim() : null,
          };
          const res = await apiJson('/v1/assets/forge-npr-character', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          nprDlg.close();
          notify(`2D/NPR 角色「${res.asset_id}」锻造完成！`);
          window.__vasBridge?.reloadAssetGrid?.();
        } catch (err) {
          st.textContent = `生成失败：${err.message}`;
        } finally {
          btn.disabled = false;
          btn.textContent = '✦ 生成 2D/NPR 角色';
        }
      });
    }

    // 2.5D Multiplane Stage Dialog (`#vasStage25dDialog`)
    const stgDlg = q('vasStage25dDialog');
    if (stgDlg) {
      q('vasOpenStage25dBtn')?.addEventListener('click', () => stgDlg.showModal());
      q('closeStage25dBtn')?.addEventListener('click', () => stgDlg.close());
      q('submitStage25dBtn')?.addEventListener('click', async () => {
        const btn = q('submitStage25dBtn');
        const st = q('stage25dStatus');
        btn.disabled = true;
        btn.textContent = '正在构建 2.5D 景深舞台…';
        st.textContent = '正在计算视锥体比例、生成多层视差画布与地面投影捕捉层…';
        st.hidden = false;
        try {
          const res = await apiJson('/v1/world/build-25d-stage', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              asset_id: q('stage25dIdInput').value.trim(),
              bg_image_path: q('stage25dBgPathInput').value.trim() || 'assets/source_art/boss_cat/ghibli_veranda_bg.png',
              focal_length_mm: parseFloat(q('stage25dFovInput').value) || 38.0,
            }),
          });
          stgDlg.close();
          notify(`2.5D 景深舞台「${res.asset_id}」已生成入库！`);
          window.__vasBridge?.reloadAssetGrid?.();
        } catch (err) {
          st.textContent = `构建失败：${err.message}`;
        } finally {
          btn.disabled = false;
          btn.textContent = '✦ 生成 2.5D 舞台';
        }
      });
    }

    // 2D Prop Card Dialog (`#vasProp2dDialog`)
    const prpDlg = q('vasProp2dDialog');
    if (prpDlg) {
      q('vasOpenProp2dBtn')?.addEventListener('click', () => prpDlg.showModal());
      q('closeProp2dBtn')?.addEventListener('click', () => prpDlg.close());
      q('submitProp2dBtn')?.addEventListener('click', async () => {
        const btn = q('submitProp2dBtn');
        btn.disabled = true;
        btn.textContent = '生成中…';
        try {
          const file = q('prop2dFileInput')?.files?.[0];
          const image_base64 = file ? await fileToDataUrl(file) : null;
          const res = await apiJson('/v1/assets/build-npr-prop-card', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              asset_id: q('prop2dIdInput').value.trim(),
              image_path: image_base64 ? null : (q('prop2dPathInput').value.trim() || 'assets/source_art/boss_cat/grilled_fish.png'),
              image_base64,
              width_m: parseFloat(q('prop2dWidthInput').value) || 0.48,
            }),
          });
          prpDlg.close();
          notify(`2D 贴片道具「${res.asset_id}」已入库！`);
          window.__vasBridge?.reloadAssetGrid?.();
        } catch (err) {
          notify(`道具生成失败：${err.message}`);
        } finally {
          btn.disabled = false;
          btn.textContent = '✦ 生成 2D 道具';
        }
      });
    }
  }

  document.addEventListener('DOMContentLoaded', bindHubAndLibraryEvents);

  window.VASHubLibrary = {
    loadProjectsHub,
    loadVoiceCastingBoard,
    loadUniversalAudioLibrary,
    load2DSourceArtLibrary,
  };
})();
