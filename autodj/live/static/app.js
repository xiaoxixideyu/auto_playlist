function fmtTime(s) {
  s = Math.max(0, Math.floor(s || 0));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}
function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function shortTrackLabel(s) {
  let t = String(s || '').trim();
  t = t.replace(/\s*\[\d+\]\s*$/, '');
  const stripped = t.replace(/^(?:\s*[【「\[][^】」\]]+[】」\]]\s*)+/, '').trim();
  return stripped.length >= 3 ? stripped : t;
}
function drawWave(canvasId, wave, progress, accent, mixZone) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!wave || !wave.length) return;
  if (Array.isArray(mixZone) && mixZone.length === 2 && mixZone[1] > mixZone[0]) {
    const zx0 = mixZone[0] * W;
    const zx1 = mixZone[1] * W;
    ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
    ctx.fillRect(zx0, 0, Math.max(2, zx1 - zx0), H);
    ctx.save();
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.75)';
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(zx0, 0);
    ctx.lineTo(zx0, H);
    ctx.stroke();
    ctx.restore();
  }
  const bw = W / wave.length;
  for (let i = 0; i < wave.length; i++) {
    const h = Math.max(3, wave[i].a * (H - 12));
    const x = i * bw;
    const y = (H - h) / 2;
    const played = (progress || 0) > 0 && (i / wave.length) <= progress;
    if (played) ctx.fillStyle = accent;
    else ctx.fillStyle = wave[i].v > 0.45 ? '#64748b' : '#2d3952';
    ctx.fillRect(x, y, Math.max(1.5, bw - 1), h);
  }
  if (progress > 0 && progress <= 1) {
    const px = progress * W;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(px - 1, 0, 2, H);
  }
}
function vuPct(db) { return Math.max(0, Math.min(100, ((db + 60) / 60) * 100)); }

async function api(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: body ? {'Content-Type': 'application/json'} : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}
async function setVol(v) { await api('/api/volume', {gain: parseFloat(v)}); }
async function setVibe(mode) { await api('/api/vibe', {mode}); }
async function mixNow() {
  try {
    await api('/api/mix_now');
  } catch (e) {
    alert(e.message || '无法提前切歌');
  }
}
async function uploadFiles(files) {
  if (!files || !files.length) return;
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  await fetch('/api/upload', {method: 'POST', body: fd});
}
async function forceKeep(id) { await api(`/api/parked/${id}/force`); }
async function removeTrack(id) { await fetch(`/api/queue/${id}`, {method: 'DELETE'}); }
async function pinNextTrack(id) { await api(`/api/queue/${id}/top`); }
async function clearUpcoming() { await api('/api/queue/clear'); }
async function sendFeedback(a, b, liked) { await api('/api/feedback', {from_track: a, to_track: b, liked}); }

let _lxItems = [];
let _recItems = [];
let _historyTransitions = [];
let _lastUpcomingKey = '';
let _lastParkedKey = '';
let _lastHistoryKey = '';
let _libraries = [];
let _isPlaying = false;

async function voteTransition(idx, liked) {
  const t = _historyTransitions[idx];
  if (!t) return;
  t.feedback = liked ? 'up' : 'down';
  _lastHistoryKey = '';
  try {
    await sendFeedback(t.from, t.to, liked);
  } catch (e) {
    alert('提交反馈失败，请稍后重试');
  }
}
let _indexerState = {paused: false, running: false, total: 0, indexed: 0, pending: 0};
let _autoFill = false;
let _rightTab = 'search';
let _recMode = 'all';
let _recLibId = '';
let _recRefresh = 0;
let _recLoadedOnce = false;
let _lastDeckAId = null;
let _lastLibSyncAt = 0;

function openModal(html) {
  document.getElementById('modalBox').innerHTML = html;
  document.getElementById('modalBackdrop').classList.add('open');
}
function closeModal() {
  document.getElementById('modalBackdrop').classList.remove('open');
}

function switchRightTab(tab) {
  _rightTab = tab;
  document.getElementById('tabSearch').classList.toggle('active', tab === 'search');
  document.getElementById('tabRec').classList.toggle('active', tab === 'rec');
  document.getElementById('lxSearchBar').style.display = tab === 'search' ? 'flex' : 'none';
  document.getElementById('lxResults').style.display = tab === 'search' ? 'flex' : 'none';
  document.getElementById('recToolBar').style.display = tab === 'rec' ? 'flex' : 'none';
  document.getElementById('recResults').style.display = tab === 'rec' ? 'flex' : 'none';
  if (tab === 'search') {
    document.getElementById('recAnchorHint').textContent = '本地秒接 + 在线 320k';
  } else if (!_recLoadedOnce) {
    loadRecs(false);
  }
}

function setRecMode(mode) {
  _recMode = mode;
  _recRefresh = 0;
  document.querySelectorAll('.pill-btn[data-rmode]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.rmode === mode);
  });
  updateRecLibFilterVisibility();
  loadRecs(false);
}

function onRecLibChange(val) {
  _recLibId = val || '';
  _recRefresh = 0;
  loadRecs(false);
}

function updateRecLibFilterVisibility() {
  const sel = document.getElementById('recLibFilter');
  if (!sel) return;
  const onlineLibs = _libraries.filter(l => l.online && l.count > 0);
  sel.style.display = (_recMode === 'local' && onlineLibs.length > 1) ? 'inline-block' : 'none';
}

async function loadRecs(nextBatch) {
  if (nextBatch) _recRefresh += 1;
  _recLoadedOnce = true;
  const box = document.getElementById('recResults');
  const hint = document.getElementById('recAnchorHint');
  box.innerHTML = '<div class="empty">正在按当前曲风、BPM 与艺人关系挖掘最搭歌曲…</div>';
  try {
    let url = `/api/recommendations?mode=${encodeURIComponent(_recMode)}&limit=8&refresh=${_recRefresh}`;
    if (_recMode === 'local' && _recLibId) {
      url += `&library_id=${encodeURIComponent(_recLibId)}`;
    }
    const res = await fetch(url);
    const data = await res.json();
    const anc = data.anchor || {};
    if (_rightTab === 'rec') {
      if (anc.title) {
        const parts = [anc.artist || anc.title];
        if (anc.bpm) parts.push(`${anc.bpm} BPM`);
        hint.textContent = '基于：' + parts.join(' · ');
      } else {
        hint.textContent = '按当前情绪模式推荐开场曲';
      }
    }
    const items = data.items || [];
    _recItems = items;
    if (!items.length) {
      const ix = data.indexer || _indexerState || {};
      if (_recMode === 'local') {
        if (!ix.total) {
          box.innerHTML = '<div class="empty">还没有本地音乐，点左上角「📁 + 添加本地曲库」挂载你的音乐目录</div>';
        } else if (ix.pending > 0) {
          box.innerHTML = `<div class="empty">后台正在建立本地 BPM / 曲风索引（${ix.indexed}/${ix.total}），稍候点「换一批」即可匹配</div>`;
        } else {
          box.innerHTML = '<div class="empty">当前曲风 / BPM 范围内暂无更多本地曲目，可切换「全部」或「在线新歌」</div>';
        }
      } else {
        box.innerHTML = '<div class="empty">暂无更多新推荐，可切换筛选或换一批重试</div>';
      }
      return;
    }
    box.innerHTML = items.map((it, idx) => {
      const isLocal = it.kind === 'local';
      let badgeCls = 'tag-online';
      let btnText = '+ 点歌';
      if (isLocal) {
        if (it.ready_level === 'instant') { badgeCls = 'tag-local'; btnText = '⚡ 秒接'; }
        else if (it.ready_level === 'unindexed') { badgeCls = 'tag-unindexed'; btnText = '+ 分析'; }
        else { badgeCls = 'tag-indexed'; btnText = '+ 入队'; }
      }
      const durTxt = it.duration_sec ? ` · ${fmtTime(it.duration_sec)}` : '';
      return `
      <div class="row-item">
        <div class="row-info">
          <div class="row-title">${esc(it.name || it.title)}</div>
          <div class="row-sub"><span class="badge ${badgeCls}">${esc(it.reason || '')}</span> ${esc(it.artist_text || '')}${durTxt}</div>
        </div>
        <button class="sm primary" onclick="addRecIdx(${idx}, this)">${btnText}</button>
      </div>`;
    }).join('');
  } catch (e) {
    box.innerHTML = '<div class="empty">推荐获取失败，请检查网络后重试</div>';
  }
}

async function addRecIdx(idx, btn) {
  const it = _recItems[idx];
  if (!it) return;
  const orig = btn ? btn.textContent : '';
  if (btn) {
    btn.disabled = true;
    btn.textContent = it.kind === 'local' ? '入队中…' : '下载中…';
  }
  try {
    if (it.kind === 'local') {
      await api('/api/enqueue_paths', {paths: [it.path]});
      if (btn) btn.textContent = '已入队';
    } else {
      await api('/api/lx/add', {id: it.id, name: it.name, artist: it.artist_text});
      if (btn) btn.textContent = '已提交';
    }
  } catch (e) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = orig || (it.kind === 'local' ? '+ 入队' : '+ 点歌');
    }
  }
}

async function searchLx() {
  const q = document.getElementById('lxInput').value.trim();
  if (!q) return;
  const box = document.getElementById('lxResults');
  box.innerHTML = '<div class="empty">正在搜索本地曲库与在线音源…</div>';
  try {
    const res = await fetch('/api/search?q=' + encodeURIComponent(q) + '&limit=10');
    const data = await res.json();
    const items = data.items || [];
    _lxItems = items;
    if (!items.length) {
      box.innerHTML = '<div class="empty">本地与在线均未找到匹配歌曲</div>';
      return;
    }
    box.innerHTML = items.map((it, idx) => {
      const isLocal = it.kind === 'local';
      let badgeCls = 'tag-online';
      let btnText = '+ 点歌';
      if (isLocal) {
        if (it.ready_level === 'instant') { badgeCls = 'tag-local'; btnText = '⚡ 秒接'; }
        else if (it.ready_level === 'unindexed') { badgeCls = 'tag-unindexed'; btnText = '+ 入队'; }
        else { badgeCls = 'tag-indexed'; btnText = '+ 入队'; }
      }
      const durTxt = it.duration_sec ? ` · ${fmtTime(it.duration_sec)}` : '';
      return `
      <div class="row-item">
        <div class="row-info">
          <div class="row-title">${esc(it.name || it.title)}</div>
          <div class="row-sub"><span class="badge ${badgeCls}">${esc(it.reason || (isLocal ? '本地曲库' : '在线 320k'))}</span> ${esc(it.artist_text || '')}${durTxt}</div>
        </div>
        <button class="sm primary" onclick="addLxIdx(${idx}, this)">${btnText}</button>
      </div>`;
    }).join('');
  } catch (e) {
    box.innerHTML = '<div class="empty">搜索失败，请检查网络</div>';
  }
}
async function addLxIdx(idx, btn) {
  const it = _lxItems[idx];
  if (!it) return;
  const orig = btn ? btn.textContent : '';
  if (btn) {
    btn.disabled = true;
    btn.textContent = it.kind === 'local' ? '入队中…' : '下载中…';
  }
  try {
    if (it.kind === 'local') {
      await api('/api/enqueue_paths', {paths: [it.path]});
      if (btn) btn.textContent = '已入队';
    } else {
      await api('/api/lx/add', {id: it.id, name: it.name, artist: it.artist_text});
      if (btn) btn.textContent = '已提交';
    }
  } catch (e) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = orig || (it.kind === 'local' ? '+ 入队' : '+ 点歌');
    }
  }
}

// Browser Drag & Drop
const dz = document.getElementById('dropzone');
['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('dragover'); }));
['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('dragover'); }));
dz.addEventListener('drop', e => uploadFiles(e.dataTransfer.files));

// Native Zero-Copy Finder File/Folder Drop Hook (called by Rust host when running inside Auto-DJ.app)
window.__AUTODJ_NATIVE_DROP__ = async (paths) => {
  if (!Array.isArray(paths) || !paths.length) return;
  try {
    const info = await api('/api/inspect_drop', {paths});
    const bigDir = (info.dirs || []).find(d => d.count > 20);
    if (bigDir && info.dirs.length === 1 && info.file_count === 0) {
      openModal(`
        <div class="modal-head">
          <h3>拖入音乐文件夹：${esc(bigDir.name)}</h3>
          <button class="sm" onclick="closeModal()">✕</button>
        </div>
        <div class="modal-path">${esc(bigDir.path)}（共 ${bigDir.count} 首音频）</div>
        <div class="drop-sub">目录歌曲较多，建议挂载为个人曲库：后台空闲时会自动建立 BPM 与曲风索引，并智能挑选最搭的一批开播。</div>
        <div class="modal-row">
          <button class="primary" onclick='mountAndPlaySmart(${JSON.stringify(bigDir.path)}, ${JSON.stringify(bigDir.name)})'>⚡ 挂载为曲库并智能挑 10 首开播（推荐）</button>
          <button onclick='mountOnly(${JSON.stringify(bigDir.path)}, ${JSON.stringify(bigDir.name)})'>📁 仅挂载为曲库</button>
          <button onclick='enqueueDroppedRaw(${JSON.stringify(paths)})'>▶ 全部直接入队</button>
        </div>
      `);
      return;
    }
  } catch (e) {}
  await api('/api/enqueue_any', {paths});
};

async function mountAndPlaySmart(path, name) {
  closeModal();
  const lib = await api('/api/libraries', {path, name, recursive: true, use_for_recommend: true});
  await refreshLibraries();
  if (lib && lib.id) {
    await api(`/api/libraries/${lib.id}/play_smart`, {count: 10});
  }
}
async function mountOnly(path, name) {
  closeModal();
  await api('/api/libraries', {path, name, recursive: true, use_for_recommend: true});
  await refreshLibraries();
}
async function enqueueDroppedRaw(paths) {
  closeModal();
  await api('/api/enqueue_any', {paths});
}

async function refreshLibraries() {
  try {
    const res = await fetch('/api/libraries');
    const data = await res.json();
    _libraries = data.libraries || [];
    if (data.indexer) updateIndexerPill(data.indexer);
    renderLibraries();
  } catch (e) {}
}

function renderLibraries() {
  const el = document.getElementById('presets');
  if (!el) return;
  if (!_libraries.length) {
    el.innerHTML = '<span class="drop-sub">尚未挂载本地曲库，点「📁 + 添加本地曲库」即可自动索引与推荐</span>';
  } else {
    el.innerHTML = _libraries.map(lib => {
      const cls = ['lib-chip'];
      if (!lib.online) cls.push('offline');
      if (!lib.use_for_recommend) cls.push('muted-rec');
      const icon = lib.builtin ? '☁️' : (lib.online ? '📂' : '⚠️');
      let meta = lib.online ? `${lib.count}首` : '离线';
      if (lib.online && lib.count > 0 && lib.indexed_count < lib.count) {
        meta += ` · 索引 ${lib.indexed_count}/${lib.count}`;
      }
      return `<button class="${cls.join(' ')}" onclick='openLibraryModal(${JSON.stringify(lib.id)})'>${icon} ${esc(lib.name)} <span class="lib-meta">${meta}</span></button>`;
    }).join('');
  }

  // 同步更新推荐栏里的曲库筛选下拉
  const sel = document.getElementById('recLibFilter');
  if (sel) {
    const prev = _recLibId;
    const onlineLibs = _libraries.filter(l => l.online && l.count > 0);
    sel.innerHTML = '<option value="">全部曲库</option>' + onlineLibs.map(
      l => `<option value="${esc(l.id)}">${esc(l.name)} (${l.count})</option>`
    ).join('');
    if (onlineLibs.some(l => l.id === prev)) {
      sel.value = prev;
    } else {
      _recLibId = '';
      sel.value = '';
    }
    updateRecLibFilterVisibility();
  }
}

function openLibraryModal(libId) {
  const lib = _libraries.find(l => l.id === libId);
  if (!lib) return;
  const statusTxt = lib.online
    ? `共 ${lib.count} 首 · 已建立推荐索引 ${lib.indexed_count} 首 · 秒接就绪 ${lib.instant_count} 首`
    : '该目录当前不可访问（如移动硬盘未连接），重新连接后自动恢复';
  openModal(`
    <div class="modal-head">
      <h3>${lib.builtin ? '☁️' : '📂'} ${esc(lib.name)}</h3>
      <button class="sm" onclick="closeModal()">✕</button>
    </div>
    <div class="modal-path">${esc(lib.path)}</div>
    <div class="drop-sub">${statusTxt}</div>
    ${lib.online && lib.count > 0 ? `
      <div class="modal-row">
        <button class="primary" onclick='playSmartLib(${JSON.stringify(lib.id)}, 10, null)'>⚡ 智能挑 ${Math.min(10, lib.count)} 首开播</button>
        <button onclick='playAllLib(${JSON.stringify(lib.id)}, ${lib.count})'>▶ 全部入队 (${lib.count}首)</button>
      </div>
    ` : ''}
    <div class="modal-foot">
      <label style="display:flex;align-items:center;gap:6px;font-size:12.5px;cursor:pointer">
        <input type="checkbox" ${lib.use_for_recommend ? 'checked' : ''} onchange='toggleLibRec(${JSON.stringify(lib.id)}, this.checked)'>
        参与本地智能推荐与自动续歌
      </label>
      <div style="display:flex;gap:6px">
        ${lib.online ? `<button class="sm" onclick='rescanLib(${JSON.stringify(lib.id)})'>↻ 重新扫描</button>` : ''}
        ${!lib.builtin ? `<button class="sm danger" onclick='removeLib(${JSON.stringify(lib.id)})'>移除</button>` : ''}
      </div>
    </div>
  `);
}

async function playSmartLib(libId, count, genre) {
  closeModal();
  await api(`/api/libraries/${libId}/play_smart`, {count, genre});
}

async function playAllLib(libId, count) {
  if (count > 25 && !confirm(`该目录包含 ${count} 首歌曲，全部入队会依次分析分轨较耗时，建议用「智能挑 10 首开播」。确定要全部入队吗？`)) {
    return;
  }
  closeModal();
  await api(`/api/libraries/${libId}/play_all`);
}

async function toggleLibRec(libId, enabled) {
  await fetch(`/api/libraries/${libId}`, {
    method: 'PATCH',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({use_for_recommend: enabled}),
  });
  await refreshLibraries();
  if (_rightTab === 'rec') loadRecs(false);
}

async function rescanLib(libId) {
  await api(`/api/libraries/${libId}/rescan`);
  await refreshLibraries();
  openLibraryModal(libId);
}

async function removeLib(libId) {
  closeModal();
  await fetch(`/api/libraries/${libId}`, {method: 'DELETE'});
  await refreshLibraries();
  if (_rightTab === 'rec') loadRecs(false);
}

async function addLibraryFlow() {
  try {
    const res = await fetch('/api/libraries/pick_folder', {method: 'POST'});
    const data = await res.json();
    if (res.ok) {
      if (data.canceled || !data.path) return;
      await api('/api/libraries', {path: data.path, recursive: true, use_for_recommend: true});
      await refreshLibraries();
      if (_rightTab === 'rec') loadRecs(false);
      return;
    }
  } catch (e) {}
  // 兜底：手动输入目录路径弹窗（适用于非 macOS 或远程访问场景）
  openManualPathModal();
}

function openManualPathModal() {
  openModal(`
    <div class="modal-head">
      <h3>📁 添加本地音乐目录</h3>
      <button class="sm" onclick="closeModal()">✕</button>
    </div>
    <div class="drop-sub">输入本机音乐文件夹路径（例如 ~/Music/HipHop），自动递归扫描音频并在空闲时建立 BPM 与曲风索引：</div>
    <input type="text" id="manualLibPath" placeholder="/Users/你的用户名/Music/..." style="width:100%" onkeydown="if(event.key==='Enter')submitManualLib()">
    <input type="text" id="manualLibName" placeholder="显示名称（留空自动取文件夹名）" style="width:100%" onkeydown="if(event.key==='Enter')submitManualLib()">
    <div class="modal-row" style="justify-content:flex-end">
      <button onclick="closeModal()">取消</button>
      <button class="primary" onclick="submitManualLib()">添加并扫描</button>
    </div>
  `);
  setTimeout(() => document.getElementById('manualLibPath')?.focus(), 50);
}

async function submitManualLib() {
  const path = (document.getElementById('manualLibPath')?.value || '').trim();
  const name = (document.getElementById('manualLibName')?.value || '').trim();
  if (!path) return;
  const res = await fetch('/api/libraries', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({path, name: name || null, recursive: true, use_for_recommend: true}),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || '添加曲库失败');
    return;
  }
  closeModal();
  await refreshLibraries();
  if (_rightTab === 'rec') loadRecs(false);
}

function updateIndexerPill(ix) {
  _indexerState = ix || _indexerState;
  const pill = document.getElementById('indexerPill');
  if (!pill) return;
  if (ix && (ix.pending > 0 || ix.running)) {
    pill.style.display = 'inline-flex';
    pill.classList.toggle('paused', !!ix.paused);
    pill.textContent = ix.paused
      ? `⏸ 索引已暂停 (${ix.indexed}/${ix.total})`
      : `🔍 曲库索引 ${ix.indexed}/${ix.total}`;
  } else {
    pill.style.display = 'none';
  }
}

async function toggleIndexerPause() {
  const nextPaused = !_indexerState.paused;
  const ix = await api('/api/libraries/indexer', {paused: nextPaused});
  updateIndexerPill(ix);
}

async function setAutoFillMode(mode) {
  const res = await api('/api/auto_fill', {mode});
  const cur = res.auto_fill_mode || 'off';
  _autoFill = cur !== 'off';
  const sel = document.getElementById('autoFillSelect');
  if (sel) {
    sel.value = cur;
    sel.classList.toggle('toggle-on', _autoFill);
  }
}

refreshLibraries();

function renderState(s) {
  const tel = s.telemetry || {};
  _isPlaying = !!tel.playing;
  const bBadge = document.getElementById('backendBadge');
  bBadge.textContent = tel.backend === 'rust-cpal' ? '🦀 Rust CoreAudio 实时声卡' : (tel.backend || 'offline');
  bBadge.className = 'badge ' + (tel.backend === 'rust-cpal' ? 'rust' : '');
  const cBadge = document.getElementById('criticBadge');
  if (cBadge && s.critic) {
    if (s.critic.active) {
      cBadge.style.display = 'inline-block';
      cBadge.textContent = `🧠 AI裁判 ${s.critic.trained_samples}条`;
    } else {
      cBadge.style.display = 'none';
    }
  }
  document.getElementById('clockBadge').textContent = fmtTime(s.playhead_sec);
  document.getElementById('statusDot').style.background = tel.playing ? 'var(--good)' : 'var(--warn)';

  document.querySelectorAll('.vibe-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.vibe === (s.vibe_mode || 'auto'));
  });
  const afMode = s.auto_fill_mode || (s.auto_fill ? 'hybrid' : 'off');
  _autoFill = afMode !== 'off';
  const afSel = document.getElementById('autoFillSelect');
  if (afSel && document.activeElement !== afSel) {
    afSel.value = afMode;
    afSel.classList.toggle('toggle-on', _autoFill);
  }
  const apPill = document.getElementById('autopilotPill');
  if (apPill) {
    const st = s.autopilot_status || '';
    apPill.style.display = st ? 'inline-flex' : 'none';
    if (st) apPill.textContent = '🎛 ' + st;
  }
  if (s.library_indexer) {
    const prevIndexed = _indexerState.indexed;
    updateIndexerPill(s.library_indexer);
    // 后台索引每有新进展时，最多每 6 秒静默刷新一次曲库徽章数字
    const nowMs = Date.now();
    if (s.library_indexer.indexed !== prevIndexed && nowMs - _lastLibSyncAt > 6000) {
      _lastLibSyncAt = nowMs;
      refreshLibraries();
    }
  }

  const vl = tel.vu_l ?? -60, vr = tel.vu_r ?? -60;
  document.getElementById('vuL').style.width = vuPct(vl) + '%';
  document.getElementById('vuR').style.width = vuPct(vr) + '%';
  document.getElementById('vuLTxt').textContent = vl <= -59 ? '-∞ dB' : vl.toFixed(1) + ' dB';
  document.getElementById('vuRTxt').textContent = vr <= -59 ? '-∞ dB' : vr.toFixed(1) + ' dB';
  document.getElementById('tpTxt').textContent = `${(tel.tp_db ?? -60).toFixed(1)} dBTP · GR ${(tel.gr_db ?? 0).toFixed(1)} dB`;

  const da = s.deck_a;
  if (da) {
    if (da.id && da.id !== _lastDeckAId) {
      _lastDeckAId = da.id;
      if (_rightTab === 'rec') {
        _recRefresh = 0;
        loadRecs(false);
      } else {
        _recLoadedOnce = false;
      }
    }
    document.getElementById('deckATitle').textContent = da.title;
    document.getElementById('deckAMeta').textContent = `${da.bpm || '—'} BPM · 能量 ${da.energy ?? '—'} · ${fmtTime(da.local_sec)}`;
    drawWave('waveA', da.waveform, da.progress, '#38bdf8', da.mix_zone);
  }

  const db = s.deck_b;
  const dbTag = document.getElementById('deckBTag');
  if (db) {
    if (dbTag) {
      if (db.mixing) dbTag.textContent = 'DECK B · 正在混入';
      else if (db.preview) dbTag.textContent = 'DECK B · 最佳候选（动态择优中）';
      else dbTag.textContent = 'DECK B · 已锁定丝滑接管';
    }
    document.getElementById('deckBTitle').textContent = db.title;
    const bTime = db.local_sec != null ? ` · ${fmtTime(db.local_sec)}` : '';
    document.getElementById('deckBMeta').textContent = `${db.bpm || '—'} BPM · 能量 ${db.energy ?? '—'}${bTime}`;
    drawWave('waveB', db.waveform, db.progress || 0, '#f59e0b');
  } else {
    if (dbTag) dbTag.textContent = 'DECK B · 即将丝滑接管';
    document.getElementById('deckBTitle').textContent = '等待下一首锁定…';
    document.getElementById('deckBMeta').textContent = 'BPM — · 能量 —';
    drawWave('waveB', [], 0, '#f59e0b');
  }

  const ut = s.upcoming_transition;
  if (ut) {
    document.getElementById('trCountdown').textContent = ut.countdown_sec > 0 ? `-${ut.countdown_sec.toFixed(1)}s` : 'MIXING…';
    document.getElementById('trTech').textContent = `${ut.tech} · 变速 ${ut.speed_pct >= 0 ? '+' : ''}${ut.speed_pct}%`;
    document.getElementById('trLyric').textContent = ut.first_line ? `首句：“${ut.first_line}”` : '';
  } else if (db && db.preview) {
    document.getElementById('trCountdown').textContent = '择优中';
    document.getElementById('trTech').textContent = '动态优选下一首 · 临近切点自动锁定';
    document.getElementById('trLyric').textContent = '';
  } else {
    document.getElementById('trCountdown').textContent = '--';
    document.getElementById('trTech').textContent = '等待下一首入队';
    document.getElementById('trLyric').textContent = '';
  }

  const up = s.upcoming || [];
  document.getElementById('qCount').textContent = up.length;
  const clearBtn = document.getElementById('clearQueueBtn');
  if (clearBtn) clearBtn.style.display = up.length ? 'inline-block' : 'none';
  const upKey = JSON.stringify(up.map(it => [it.id, it.title, it.bpm, it.energy, !!it.pinned]));
  if (upKey !== _lastUpcomingKey) {
    _lastUpcomingKey = upKey;
    document.getElementById('upcomingList').innerHTML = up.length ? up.map((it, idx) => `
      <div class="row-item">
        <div class="row-info">
          <div class="row-title">${idx + 1}. ${it.pinned ? '📌 ' : ''}${esc(it.title)}</div>
          <div class="row-sub">${it.bpm || '?'} BPM · 能量 ${it.energy ?? '—'}</div>
        </div>
        <div style="display:flex;gap:4px;flex-shrink:0">
          ${idx > 0 ? `<button class="sm" onclick="pinNextTrack('${esc(it.id)}')" title="置顶为下一首">↑</button>` : ''}
          <button class="sm" onclick="removeTrack('${esc(it.id)}')" title="移除">✕</button>
        </div>
      </div>`).join('') : '<div class="empty">队列为空，拖入或在线点播歌曲自动接续</div>';
  }

  const pk = s.parked || [];
  document.getElementById('pCount').textContent = pk.length;
  const pkKey = JSON.stringify(pk.map(it => [it.id, it.title, it.park_reason]));
  if (pkKey !== _lastParkedKey) {
    _lastParkedKey = pkKey;
    document.getElementById('parkedList').innerHTML = pk.length ? pk.map(it => `
      <div class="row-item">
        <div class="row-info">
          <div class="row-title">${esc(it.title)}</div>
          <div class="row-sub" style="color:#fcd34d">${esc(it.park_reason || '风格不搭')}</div>
        </div>
        <button class="sm primary" onclick="forceKeep('${esc(it.id)}')">强行加入</button>
      </div>`).join('') : '<div class="empty">当前曲风和谐，无待定曲目</div>';
  }

  document.getElementById('anaBadge').textContent = s.analyzing_count > 0 ? `后台分析 ${s.analyzing_count} 首…` : '就绪';
  const nowSec = s.playhead_sec ?? 0;
  const trs = (s.transitions || [])
    .filter(t => (t.at ?? 0) <= nowSec + 1.0)
    .slice(-2)
    .reverse();
  const logs = (s.events || []).slice().reverse();
  const histKey = JSON.stringify([
    trs.map(t => [t.from, t.to, t.at, t.tech, t.speed_pct, t.feedback || '']),
    logs.map(l => [l.ts, l.level, l.msg]),
  ]);
  if (histKey !== _lastHistoryKey) {
    _lastHistoryKey = histKey;
    _historyTransitions = trs;
    document.getElementById('historyList').innerHTML =
      trs.map((t, idx) => `
        <div class="row-item" title="${esc(t.from)} → ${esc(t.to)}">
          <div class="row-info">
            <div class="tr-pair">
              <div class="tr-line from"><span class="tr-mark a">从</span><span class="tr-name">${esc(shortTrackLabel(t.from))}</span></div>
              <div class="tr-line to"><span class="tr-mark b">到</span><span class="tr-name">${esc(shortTrackLabel(t.to))}</span></div>
            </div>
            <div class="row-sub">${fmtTime(t.at)} · ${esc(t.tech)} (${t.speed_pct >= 0 ? '+' : ''}${t.speed_pct}%)${t.critic_score != null ? ` · 🧠${Math.round(t.critic_score * 100)}%` : ''}</div>
          </div>
          <div style="display:flex;gap:4px;flex-shrink:0">
            <button class="sm ${t.feedback === 'up' ? 'vote-up' : ''}" onclick="voteTransition(${idx}, true)" title="认可这段衔接">👍</button>
            <button class="sm ${t.feedback === 'down' ? 'vote-down' : ''}" onclick="voteTransition(${idx}, false)" title="不搭，后续避开这对衔接">👎</button>
          </div>
        </div>`).join('') +
      logs.map(l => `<div class="log-line ${l.level}">${esc(l.msg)}</div>`).join('');
  }
}

document.addEventListener('keydown', e => {
  if (e.code !== 'Space' || e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target && e.target.tagName || '').toUpperCase();
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') return;
  e.preventDefault();
  api(_isPlaying ? '/api/pause' : '/api/play').catch(() => {});
});

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.onmessage = e => renderState(JSON.parse(e.data));
  ws.onclose = () => setTimeout(connectWS, 1500);
}
connectWS();
