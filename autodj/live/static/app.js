const TECH_LABELS = {
  vocal_handoff: '人声留白接力',
  vocal_echo_out: '人声回声淡出',
  vocal_over_beat: '人声跨拍承接',
  bass_swap: '低频分层换鼓',
  phrase_drop: '乐句重拍切入',
  blend: '平滑双轨混合',
  tight: '紧致鼓点切入',
  echo_throw: '尾句回声抛接',
  tail_crossfade: '尾段平滑过渡',
  seamless_continue: '无缝直接续播',
};

const VIBE_NOTES = {
  auto: '按能量起伏排歌',
  peak: '高能量、重鼓点优先',
  chill: '舒缓的旋律优先',
  warmup: '从舒缓到高能，逐步升温',
};

function fmtTime(s) {
  s = Math.max(0, Math.floor(s || 0));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}

function setTextIfChanged(element, value) {
  if (!element) return;
  const next = String(value ?? '');
  if (element.textContent !== next) element.textContent = next;
}

function setAttr(el, name, value) {
  if (el.getAttribute(name) !== String(value)) el.setAttribute(name, value);
}

function selectButton(btn, active) {
  btn.classList.toggle('active', active);
  setAttr(btn, 'aria-pressed', active);
}

// A status update must not replace the control between pointerdown and click.
// Keep existing rows connected when adding/removing siblings or updating counts.
function syncRows(parent, items, keyOf, create, update) {
  const focused = parent.contains(document.activeElement) ? document.activeElement : null;
  const nodes = new Map(Array.from(parent.children, node => [node.dataset.key, node]));
  const keys = items.map(item => String(keyOf(item)));
  const keep = new Set(keys);
  for (const [key, node] of nodes) {
    if (!keep.has(key)) node.remove();
  }
  items.forEach((item, i) => {
    const key = keys[i];
    let node = nodes.get(key);
    if (!node) {
      node = create(item);
      node.dataset.key = key;
    }
    update(node, item, i);
    const next = parent.children[i];
    if (node !== next) parent.insertBefore(node, next || null);
  });
  // Moving an existing node with insertBefore can clear keyboard focus.
  if (focused?.isConnected && document.activeElement !== focused) focused.focus({preventScroll: true});
}

function icon(name) {
  return '<svg class="icon" aria-hidden="true"><use href="#i-' + name + '"/></svg>';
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

function splitArtistSong(raw) {
  const clean = shortTrackLabel(raw);
  const idx = clean.indexOf(' - ');
  if (idx > 0) {
    return {
      artist: clean.slice(0, idx).trim(),
      song: clean.slice(idx + 3).trim(),
    };
  }
  const idx2 = clean.indexOf('-');
  if (idx2 > 1 && idx2 < clean.length - 2) {
    return {
      artist: clean.slice(0, idx2).trim(),
      song: clean.slice(idx2 + 1).trim(),
    };
  }
  return { artist: '', song: clean };
}

function techLabel(tech) {
  return TECH_LABELS[tech] || tech || '自动衔接';
}

function showToast(msg, kind) {
  const host = document.getElementById('toastHost');
  const container = modal.open ? modal : document.body;
  if (!host) return;
  if (host.parentElement !== container) container.appendChild(host);
  const el = document.createElement('div');
  el.className = 'toast' + (kind ? ` ${kind}` : '');
  el.textContent = msg;
  host.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity 0.25s';
    setTimeout(() => el.remove(), 260);
  }, 2200);
}

// Canvas dimensions come from layout changes, independently of the 10 Hz audio clock.
const waveFrames = new WeakMap();
const waveObserver = new ResizeObserver(entries => {
  for (const {target, contentRect} of entries) {
    const frame = waveFrames.get(target);
    frame.cssW = Math.round(contentRect.width);
    frame.cssH = Math.round(contentRect.height);
    paintWave(target, frame);
  }
});
function drawWave(canvasId, wave, progress, accent, mixZone) {
  const cv = document.getElementById(canvasId);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let frame = waveFrames.get(cv);
  if (!frame) {
    frame = {cssW: 0, cssH: 0};
    waveFrames.set(cv, frame);
    waveObserver.observe(cv);
  } else if (frame.progress === progress && frame.dpr === dpr &&
      frame.mixZone?.[0] === mixZone?.[0] && frame.mixZone?.[1] === mixZone?.[1] &&
      frame.wave.length === wave.length && wave.every(({a, v}, i) => a === frame.wave[i].a && v === frame.wave[i].v)) {
    return;
  }
  Object.assign(frame, {wave, progress, accent, mixZone, dpr});
  paintWave(cv, frame);
}

function paintWave(cv, {cssW, cssH, dpr, wave, progress, accent, mixZone}) {
  if (!cssW || !cssH) return;
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (cv.width !== targetW || cv.height !== targetH) {
    cv.width = targetW;
    cv.height = targetH;
  }
  const ctx = cv.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const midY = Math.round(cssH * 0.5) + 0.5;

  // Continuous Acoustic Horizon hairline & architectural beat-phrase ticks
  ctx.fillStyle = 'rgba(246, 244, 238, 0.11)';
  ctx.fillRect(0, midY - 0.5, cssW, 1);
  ctx.fillStyle = 'rgba(246, 244, 238, 0.09)';
  const tickCount = 16;
  for (let t = 1; t < tickCount; t++) {
    const tx = Math.round((t / tickCount) * cssW);
    const th = t % 4 === 0 ? 4 : 2;
    ctx.fillRect(tx, midY - th, 1, th * 2);
  }

  if (!wave || !wave.length) {
    ctx.restore();
    return;
  }

  // Elision Handoff Phase Veil (Signature Elision Cobalt)
  if (Array.isArray(mixZone) && mixZone.length === 2 && mixZone[1] > mixZone[0]) {
    const zx0 = mixZone[0] * cssW;
    const zx1 = mixZone[1] * cssW;
    const grad = ctx.createLinearGradient(zx0, 0, zx1, 0);
    grad.addColorStop(0, 'rgba(69, 110, 255, 0.22)');
    grad.addColorStop(1, 'rgba(69, 110, 255, 0.04)');
    ctx.fillStyle = grad;
    ctx.fillRect(zx0, 0, Math.max(2, zx1 - zx0), cssH);
    ctx.save();
    ctx.strokeStyle = 'rgba(112, 147, 255, 0.82)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(zx0 + 0.5, 0);
    ctx.lineTo(zx0 + 0.5, cssH);
    ctx.stroke();
    // Tiny precision horizon phase node on the cut line
    ctx.fillStyle = '#7093FF';
    ctx.beginPath();
    ctx.arc(zx0 + 0.5, midY, 2.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = 'rgba(176, 198, 255, 0.92)';
    ctx.font = '600 8px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.fillText('ELIDE', Math.min(cssW - 30, zx0 + 5), 10);
    ctx.restore();
  }

  // Sculpted asymmetric harmonic filaments (bright upper crest, calmer mirrored reflection below horizon)
  const isCobaltDeck = accent === '#4C78FF';
  const n = wave.length;
  const step = cssW / n;
  const barW = Math.max(1.1, Math.min(2.1, step - 1.15));
  const maxAmp = (cssH - 14) * 0.52;

  for (let i = 0; i < n; i++) {
    const a = wave[i].a;
    const v = wave[i].v;
    const upperH = Math.max(1.5, a * maxAmp);
    const lowerH = Math.max(1.5, a * maxAmp * 0.72);
    const x = i * step;
    const frac = i / n;
    const played = (progress || 0) > 0 && frac <= progress;
    const inMix = Array.isArray(mixZone) && mixZone.length === 2 && frac >= mixZone[0] && frac <= mixZone[1];

    if (played) {
      ctx.fillStyle = inMix ? '#7093FF' : accent;
      ctx.globalAlpha = 0.95;
      ctx.fillRect(x, midY - upperH, barW, upperH);
      ctx.globalAlpha = 0.42;
      ctx.fillRect(x, midY + 1, barW, lowerH);
    } else {
      ctx.fillStyle = inMix
        ? '#4D6CD9'
        : isCobaltDeck
          ? (v > 0.45 ? '#556896' : '#2C344A')
          : (v > 0.45 ? '#6B7184' : '#323644');
      ctx.globalAlpha = inMix ? 0.78 : 0.9;
      ctx.fillRect(x, midY - upperH, barW, upperH);
      ctx.globalAlpha = inMix ? 0.34 : 0.45;
      ctx.fillRect(x, midY + 1, barW, lowerH);
    }
  }
  ctx.globalAlpha = 1;

  if (progress > 0 && progress <= 1) {
    const px = progress * cssW;
    ctx.save();
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(px - 0.6, 2, 1.2, cssH - 4);
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(px, midY, 2.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  ctx.restore();
}

function vuPct(db) { return Math.max(0, Math.min(100, ((db + 60) / 60) * 100)); }

async function api(url, body, method = 'POST') {
  const res = await fetch(url, {
    method,
    headers: body ? {'Content-Type': 'application/json'} : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

let _lastLogKey = '';
let _lastUpcomingKey = '';
let _lastParkedKey = '';
let _lastHistoryKey = '';
let _libraries = [];
let _isPlaying = false;
let _lastVolume = 1.0;
let _isMuted = false;
let _indexerState = {paused: false, running: false, total: 0, indexed: 0, pending: 0};
let _autoFillMode = 'off';
let _pendingAutoFill = null;
let _excludeChinese = false;
let _pendingLanguage = null;
let _lastSearch = '';
let _rightTab = 'search';
let _recMode = 'all';
let _recLibId = '';
let _recRefresh = 0;
let _recLoadedOnce = false;
let _lastDeckAId = null;
let _libraryRequestId = 0;
let _libSyncTimer = 0;
let _hasLiveIndex = false;
let _recommendRequestId = 0;
let _searchRequestId = 0;
let _pendingVolume = null;
let _sendingVolume = false;
let _indexerTogglePending = false;

async function togglePlayPause() {
  try {
    if (_isPlaying) {
      await api('/api/pause');
    } else {
      await api('/api/play');
    }
  } catch (e) {
    showToast(e.message || '播放控制失败', 'warn');
  }
}

// Apply the first adjustment immediately. Keep just the newest value while a
// request is in flight so a slow response cannot undo mute or the final gain.
async function setVol(v) {
  const gain = Math.max(0, Math.min(1.2, Number(v) || 0));
  _isMuted = gain <= 0.001;
  if (!_isMuted) _lastVolume = gain;
  updateVolumeUI(gain);
  _pendingVolume = gain;
  if (_sendingVolume) return;
  _sendingVolume = true;
  try {
    while (_pendingVolume !== null) {
      const next = _pendingVolume;
      _pendingVolume = null;
      try {
        const result = await api('/api/volume', {gain: next});
        if (result.ok === false) throw new Error('音频引擎未连接');
      } catch (e) {
        if (_pendingVolume === null) showToast(e.message || '音量更新失败', 'warn');
      }
    }
  } finally {
    _sendingVolume = false;
  }
}

function toggleMute() {
  const target = _isMuted ? _lastVolume : 0;
  document.getElementById('volSlider').value = target;
  return setVol(target);
}

function updateVolumeUI(gain) {
  const pct = document.getElementById('volPct');
  const btn = document.getElementById('muteBtn');
  setTextIfChanged(pct, `${Math.round(gain * 100)}%`);
  if (btn) {
    const muted = gain <= 0.001;
    const quiet = !muted && gain < 0.5;
    btn.classList.toggle('muted', muted);
    btn.classList.toggle('quiet', quiet);
    btn.setAttribute('aria-pressed', String(muted));
    btn.title = muted ? '恢复音量（M 键）' : '静音（M 键）';
  }
}

async function setVibe(mode) {
  try {
    await api('/api/vibe', {mode});
    showToast(VIBE_NOTES[mode] || '情绪模式已更新', 'good');
  } catch (e) {
    showToast(e.message || '切换失败', 'warn');
  }
}

async function mixNow() {
  try {
    await api('/api/mix_now');
    showToast('已安排在最近的乐句开头切歌', 'good');
  } catch (e) {
    showToast(e.message || '当前没有可切入的下一首歌', 'warn');
  }
}

async function uploadFiles(files) {
  if (!files || !files.length) return;
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  try {
    const res = await fetch('/api/upload', {method: 'POST', body: fd});
    if (!res.ok) throw new Error('歌曲导入失败，请重试');
    const {enqueued} = await res.json();
    showToast(enqueued.length ? `已导入 ${enqueued.length} 首歌曲，正在后台分析…` : noNewTracks());
  } catch (e) {
    showToast(e.message || '歌曲导入失败', 'warn');
  } finally {
    document.getElementById('filePicker').value = '';
  }
}

async function queueAction(url, message, method = 'POST') {
  try {
    const data = await api(url, null, method);
    if (data.enqueued && !data.enqueued.length) showToast(noNewTracks());
    if (message) showToast(message, 'good');
  } catch (e) {
    showToast(e.message || '队列更新失败，请重试', 'warn');
  }
}
function clearUpcoming() { return queueAction('/api/queue/clear', '已清空待播队列'); }

async function sendFeedback(a, b, liked) { await api('/api/feedback', {from_track: a, to_track: b, liked}); }

async function voteTransition(t, liked) {
  try {
    await sendFeedback(t.from, t.to, liked);
    showToast(liked ? '已记住你喜欢这段衔接' : '已记住，后续会避开这对衔接', liked ? 'good' : 'warn');
  } catch (e) {
    showToast('提交反馈失败，请稍后重试', 'warn');
  }
}

const modal = document.getElementById('modalBackdrop');
function openModal(html) {
  const box = document.getElementById('modalBox');
  box.innerHTML = html;
  box.querySelector('h3').id = 'modalTitle';
  box.querySelector('.modal-head button').setAttribute('aria-label', '关闭');
  if (!modal.open) modal.showModal();
  return box;
}
function closeModal() {
  modal.close();
}

function switchQueueTab(tab) {
  selectButton(document.getElementById('tabUpcoming'), tab === 'upcoming');
  selectButton(document.getElementById('tabParked'), tab === 'parked');
  document.getElementById('upcomingList').hidden = tab !== 'upcoming';
  document.getElementById('parkedList').hidden = tab !== 'parked';
  document.getElementById('clearQueueBtn').hidden = tab !== 'upcoming';
  document.getElementById('vibeActiveNote').hidden = tab !== 'upcoming';
}

const searchHint = document.getElementById('recAnchorHint');
const searchNote = searchHint.textContent;
let _recNote = '';
function switchRightTab(tab) {
  _rightTab = tab;
  const search = tab === 'search';
  selectButton(document.getElementById('tabSearch'), search);
  selectButton(document.getElementById('tabRec'), !search);
  document.getElementById('lxSearchBar').hidden = !search;
  document.getElementById('lxResults').hidden = !search;
  document.getElementById('recToolBar').hidden = search;
  document.getElementById('recResults').hidden = search;
  searchHint.textContent = search ? searchNote : _recNote;
  updateRecLibFilterVisibility();
  if (!search && !_recLoadedOnce) return loadRecs(false);
}

function setRecMode(mode) {
  _recMode = mode;
  _recRefresh = 0;
  document.querySelectorAll('.pill-btn[data-rmode]').forEach(btn => selectButton(btn, btn.dataset.rmode === mode));
  updateRecLibFilterVisibility();
  return loadRecs(false);
}

function onRecLibChange(val) {
  _recLibId = val || '';
  _recRefresh = 0;
  return loadRecs(false);
}

function updateRecLibFilterVisibility() {
  const sel = document.getElementById('recLibFilter');
  sel.hidden = _rightTab !== 'rec' || _recMode !== 'local' || sel.options.length <= 2;
}

// 搜索和推荐共享同一首录音的状态。只改按钮文字，保留焦点和点击目标。
const activeResults = new Map();
const pendingResults = new Map();

function updateResultButton(button) {
  const key = button.dataset.recording;
  const pending = pendingResults.get(key);
  const status = activeResults.get(key);
  setTextIfChanged(button, pending || status || button.dataset.action);
  button.classList.toggle('submitted', !!status && !pending);
  if (pending || status) setAttr(button, 'aria-disabled', true);
  else button.removeAttribute('aria-disabled');
  if (pending) setAttr(button, 'aria-busy', true);
  else button.removeAttribute('aria-busy');
}

function refreshResultButtons() {
  document.querySelectorAll('.search-results button[data-recording]').forEach(updateResultButton);
}

function syncResultState(s) {
  activeResults.clear();
  function mark(track, label) {
    if (track?.path) activeResults.set(track.path, label);
    if (track?.lx_id) activeResults.set('lx:' + track.lx_id, label);
  }
  for (const id of s.downloading_ids || []) activeResults.set('lx:' + id, '下载中');
  for (const item of s.analyzing || []) mark(item, '分析中');
  for (const item of s.parked || []) mark(item, '待定区');
  for (const item of s.upcoming || []) mark(item, '已入队');
  const b = s.deck_b;
  if (b) mark(b, b.preview ? '已入队' : b.mixing ? '混入中' : '已锁定');
  mark(s.deck_a, _isPlaying ? '播放中' : '已暂停');
  refreshResultButtons();
}

function renderResults(box, items, emptyText) {
  if (!items.length) {
    box.innerHTML = `<div class="empty">${esc(emptyText)}</div>`;
    return;
  }
  // Bind actions to the displayed recording, never to a changing array index.
  const rows = items.map(item => {
    const local = item.kind === 'local';
    const instant = item.ready_level === 'instant';
    const needsIndex = item.ready_level === 'unindexed';
    const tag = !local ? 'online' : instant ? 'local' : needsIndex ? 'unindexed' : 'indexed';
    const label = local ? (instant ? '秒接' : needsIndex && box.id === 'recResults' ? '分析' : '入队') : '点歌';
    const title = shortTrackLabel(item.name || item.title);
    const reason = item.reason || (local ? '本地曲库' : '在线 320k');
    const detail = [item.artist_text, item.duration_sec && fmtTime(item.duration_sec)].filter(Boolean).join(' · ');
    const row = document.createElement('div');
    row.className = 'row-item';
    row.title = [title, reason, detail].join(' · ');
    row.innerHTML = `<div class="row-info">
      <div class="row-title">${esc(title)}</div>
      <div class="row-sub"><span class="badge tag-${tag}">${esc(reason)}</span><span>${esc(detail)}</span></div>
    </div><button class="sm btn-accent">${label}</button>`;
    const button = row.querySelector('button');
    button.dataset.recording = local ? item.path : 'lx:' + item.id;
    button.dataset.action = label;
    updateResultButton(button);
    button.addEventListener('click', () => addResult(item, button));
    return row;
  });
  box.replaceChildren(...rows);
  box.scrollTop = 0;
}

async function addResult(item, button) {
  const key = button.dataset.recording;
  if (pendingResults.has(key) || activeResults.has(key)) return;
  const local = item.kind === 'local';
  pendingResults.set(key, local ? '入队中…' : '提交中…');
  refreshResultButtons();
  try {
    if (local) {
      const {enqueued} = await api('/api/enqueue_paths', {paths: [item.path]});
      if (!enqueued?.length) throw new Error('未能加入，请检查歌曲是否已在队列中或文件是否可用');
    } else {
      await api('/api/lx/add', {id: item.id, name: item.name, artist: item.artist_text});
    }
    // 只在首个队列快照到达前显示回执，不能覆盖已开始播放等更新的状态。
    if (!activeResults.has(key)) activeResults.set(key, local ? '已入队' : '已提交');
  } catch (e) {
    showToast(e.message || '点歌失败', 'warn');
  } finally {
    pendingResults.delete(key);
    refreshResultButtons();
  }
}

function recEmptyText(ix) {
  if (_excludeChinese && (ix.total || _recMode !== 'local')) return '已开启排除中文歌，暂无匹配歌曲';
  if (_recMode !== 'local') return '暂无新推荐，试试其他筛选条件或换一批';
  if (!ix.total) return '添加本地曲库目录后，即可匹配歌曲';
  if (ix.pending > 0) return `正在建立本地索引（${ix.indexed}/${ix.total}），稍后可点「换一批」`;
  return '暂时没有节奏匹配的本地歌曲，试试「全部」或「在线新歌」';
}

const recBox = document.getElementById('recResults');
function holdingRecommendation() {
  return recBox.querySelector('button') && recBox.matches(':hover, :focus-within');
}
async function loadRecs(nextBatch, background = false) {
  if (nextBatch) _recRefresh += 1;
  _recLoadedOnce = true;
  const requestId = ++_recommendRequestId;
  recBox.setAttribute('aria-busy', 'true');
  if (!background) {
    _recNote = '正在获取推荐…';
    searchHint.textContent = _recNote;
    renderResults(recBox, [], '正在匹配歌曲…');
  }
  try {
    const query = new URLSearchParams({mode: _recMode, limit: 8, refresh: _recRefresh});
    if (_recMode === 'local' && _recLibId) query.set('library_id', _recLibId);
    const res = await fetch('/api/recommendations?' + query);
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (requestId !== _recommendRequestId) return;
    if (background && holdingRecommendation()) {
      _recLoadedOnce = false;
      return;
    }
    const anc = data.anchor || {};
    _recNote = anc.title ? [anc.artist || shortTrackLabel(anc.title), anc.bpm && `${anc.bpm} BPM`]
      .filter(Boolean).join(' · ') : '按当前情绪推荐开场曲';
    if (_rightTab === 'rec') searchHint.textContent = _recNote;
    renderResults(recBox, data.items || [], recEmptyText(data.indexer || _indexerState));
  } catch (e) {
    if (requestId !== _recommendRequestId) return;
    _recNote = '推荐获取失败';
    if (_rightTab === 'rec') searchHint.textContent = _recNote;
    if (!background || !recBox.querySelector('button')) renderResults(recBox, [], '推荐获取失败，请点「换一批」重试');
  } finally {
    if (requestId === _recommendRequestId) recBox.removeAttribute('aria-busy');
  }
}

async function searchLx() {
  const q = document.getElementById('lxInput').value.trim();
  if (!q) return;
  _lastSearch = q;
  const requestId = ++_searchRequestId;
  const box = document.getElementById('lxResults');
  box.setAttribute('aria-busy', 'true');
  renderResults(box, [], '正在搜索本地曲库与在线音源…');
  try {
    const res = await fetch('/api/search?q=' + encodeURIComponent(q) + '&limit=10');
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (requestId !== _searchRequestId) return;
    renderResults(box, data.items || [], _excludeChinese ? '已开启排除中文歌，未找到匹配歌曲' : '本地与在线均未找到匹配歌曲');
  } catch (e) {
    if (requestId === _searchRequestId) renderResults(box, [], '搜索失败，请检查网络后重试');
  } finally {
    if (requestId === _searchRequestId) box.removeAttribute('aria-busy');
  }
}

// Browser Drag & Drop
const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => {
  e.preventDefault();
  dz.classList.add('dragover');
});
dz.addEventListener('dragleave', e => {
  if (!dz.contains(e.relatedTarget)) dz.classList.remove('dragover');
});
dz.addEventListener('drop', e => {
  e.preventDefault();
  dz.classList.remove('dragover');
  uploadFiles(e.dataTransfer.files);
});

// Native Zero-Copy Finder Drop Hook
window.__AUTODJ_NATIVE_DROP__ = async (paths) => {
  if (!Array.isArray(paths) || !paths.length) return;
  try {
    const info = await api('/api/inspect_drop', {paths});
    const bigDir = (info.dirs || []).find(d => d.count > 20);
    if (bigDir && info.dirs.length === 1 && info.file_count === 0) {
      const box = openModal(`
        <div class="modal-head">
          <h3>${icon('folder')} ${esc(bigDir.name)}</h3>
          <button class="sm" onclick="closeModal()">${icon('close')}</button>
        </div>
        <div class="modal-path">${esc(bigDir.path)}</div>
        <div class="panel-sub">目录中有 ${bigDir.count} 首歌。添加为曲库后，空闲时会自动建立索引。</div>
        <div class="modal-row">
          <button class="btn-accent" id="mountSmart">${icon('bolt')} 添加曲库并智能挑 10 首开播</button>
          <button id="mountOnly">${icon('folder')} 仅添加曲库</button>
          <button id="enqueueAll">${icon('plus')} 全部直接入队</button>
        </div>
      `);
      box.querySelector('#mountSmart').onclick = () => mountAndPlaySmart(bigDir.path, bigDir.name);
      box.querySelector('#mountOnly').onclick = () => mountOnly(bigDir.path, bigDir.name);
      box.querySelector('#enqueueAll').onclick = () => enqueueDroppedRaw(paths);
      return;
    }
  } catch (e) {}
  await enqueueDroppedRaw(paths);
};

async function mountAndPlaySmart(path, name) {
  closeModal();
  const lib = await api('/api/libraries', {path, name, recursive: true, use_for_recommend: true});
  await refreshLibraries();
  if (lib && lib.id) {
    await playSmartLib(lib.id, 10, null);
  }
}
async function mountOnly(path, name) {
  closeModal();
  await api('/api/libraries', {path, name, recursive: true, use_for_recommend: true});
  await refreshLibraries();
  showToast(`已挂载曲库「${name}」`, 'good');
}
async function enqueueDroppedRaw(paths) {
  closeModal();
  const {enqueued} = await api('/api/enqueue_any', {paths});
  if (!enqueued?.length) showToast(noNewTracks());
}

async function refreshLibraries() {
  clearTimeout(_libSyncTimer);
  _libSyncTimer = 0;
  const request = ++_libraryRequestId;
  try {
    const res = await fetch('/api/libraries');
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (request !== _libraryRequestId) return;
    _libraries = data.libraries || [];
    // A delayed HTTP response must not overwrite a newer live status.
    if (!_hasLiveIndex && data.indexer) updateIndexerPill(data.indexer);
    renderLibraries();
  } catch (e) {
    if (request === _libraryRequestId) showToast('曲库刷新失败，请检查连接', 'warn');
  }
}

function createLibraryButton(lib) {
  const button = document.createElement('button');
  button.className = 'lib-chip';
  button.type = 'button';
  button.innerHTML = icon(lib.builtin ? 'cloud' : 'folder') +
    '<span class="lib-name"></span><span class="lib-meta"></span><span class="lib-progress" aria-hidden="true"></span>';
  button.addEventListener('click', () => openLibraryModal(lib.id));
  return button;
}

function renderLibraries() {
  const el = document.getElementById('presets');
  const personalLibraries = _libraries.filter(lib => !lib.builtin && !lib.id.startsWith('dev_'));
  if (!personalLibraries.length) {
    if (!el.querySelector('.empty')) el.innerHTML = '<div class="empty">添加曲库目录后，可从这里选歌开播</div>';
  } else {
    syncRows(el, personalLibraries, lib => lib.id, createLibraryButton, (button, lib) => {
      const indexing = lib.online && lib.indexed_count < lib.count && lib.use_for_recommend;
      const count = lib.online ? `${lib.count} 首` : '离线';
      const detail = lib.online ? ` · 已索引 ${lib.indexed_count}/${lib.count}` : '';
      button.classList.toggle('offline', !lib.online);
      button.classList.toggle('muted-rec', !lib.use_for_recommend);
      setAttr(button, 'title', lib.name + ' · ' + count + detail);
      setTextIfChanged(button.querySelector('.lib-name'), lib.name);
      setTextIfChanged(button.querySelector('.lib-meta'), count);
      const progress = button.querySelector('.lib-progress');
      progress.hidden = !indexing;
      if (indexing) progress.style.transform = `scaleX(${lib.indexed_count / lib.count})`;
    });
  }

  const sel = document.getElementById('recLibFilter');
  const online = _libraries.filter(l => l.online && l.count > 0);
  const options = [{id: '', name: '全部曲库'}, ...online];
  syncRows(sel, options, lib => lib.id, lib => new Option('', lib.id), (option, lib) => {
    setTextIfChanged(option, lib.id ? `${lib.name} (${lib.count})` : lib.name);
  });
  if (online.length < 2 || !online.some(l => l.id === _recLibId)) _recLibId = '';
  if (sel.value !== _recLibId) sel.value = _recLibId;
  updateRecLibFilterVisibility();
}

function openLibraryModal(libId) {
  let lib = _libraries.find(l => l.id === libId);
  if (!lib) return;
  const box = openModal(`
    <div class="modal-head">
      <h3>${icon(lib.builtin ? 'cloud' : 'folder')} ${esc(lib.name)}</h3>
      <button class="sm" onclick="closeModal()">${icon('close')}</button>
    </div>
    <div class="modal-path">${esc(lib.path)}</div>
    <div class="panel-sub" id="libSummary"></div>
    <div class="modal-row" id="libActions">
      <button class="btn-accent" id="smartPlay">${icon('bolt')} <span></span></button>
      <button id="playAll">${icon('plus')} <span></span></button>
    </div>
    <div class="modal-foot">
      <label>
        <input type="checkbox" ${lib.use_for_recommend ? 'checked' : ''}>
        参与本地智能推荐与自动续歌
      </label>
      <div>
        <button class="sm" id="rescan">${icon('refresh')} <span>重新扫描</span></button>
        ${!lib.builtin ? '<button class="sm danger" id="removeLib">移除</button>' : ''}
      </div>
    </div>
  `);
  const scan = box.querySelector('#rescan');
  function showDetails() {
    const status = lib.online
      ? `共 ${lib.count} 首 · 已建立推荐索引 ${lib.indexed_count} 首 · 秒接就绪 ${lib.instant_count} 首`
      : '该目录当前不可访问，重新连接后自动恢复';
    setTextIfChanged(box.querySelector('#libSummary'), status);
    box.querySelector('#libActions').hidden = !lib.online || !lib.count;
    setTextIfChanged(box.querySelector('#smartPlay span'), `智能挑 ${Math.min(10, lib.count)} 首开播`);
    setTextIfChanged(box.querySelector('#playAll span'), `全部入队（${lib.count} 首）`);
    scan.hidden = !lib.online;
  }
  showDetails();
  box.querySelector('#smartPlay').onclick = () => playSmartLib(libId, 10, null);
  box.querySelector('#playAll').onclick = () => playAllLib(libId, lib.count);
  box.querySelector('input').onchange = e => toggleLibRec(libId, e.target);
  box.querySelector('#removeLib')?.addEventListener('click', () => removeLib(libId));
  scan.onclick = async () => {
    if (scan.hasAttribute('aria-busy')) return;
    scan.setAttribute('aria-busy', 'true');
    setTextIfChanged(scan.querySelector('span'), '扫描中…');
    try {
      const {library} = await api(`/api/libraries/${libId}/rescan`);
      await refreshLibraries();
      // An earlier scan must never reopen a dismissed dialog or replace another one.
      if (!modal.open || !scan.isConnected) return;
      lib = library;
      showDetails();
      showToast('目录重新扫描完成', 'good');
    } catch (e) {
      showToast(e.message || '曲库扫描失败', 'warn');
    } finally {
      scan.removeAttribute('aria-busy');
      setTextIfChanged(scan.querySelector('span'), '重新扫描');
    }
  };
}

async function playSmartLib(libId, count, genre) {
  closeModal();
  try {
    const {enqueued} = await api(`/api/libraries/${libId}/play_smart`, {count, genre});
    showToast(enqueued.length ? `已精选 ${enqueued.length} 首歌曲入队` : noNewTracks(), enqueued.length ? 'good' : '');
  } catch (e) {
    showToast(e.message || '曲库选歌失败', 'warn');
  }
}

async function playAllLib(libId, count) {
  if (count > 25 && !confirm(`该目录包含 ${count} 首歌曲，全部入队会依次分析分轨较耗时，建议用「智能挑 10 首开播」。确定要全部入队吗？`)) {
    return;
  }
  closeModal();
  await queueAction(`/api/libraries/${libId}/play_all`);
}

async function toggleLibRec(libId, input) {
  const enabled = input.checked;
  try {
    await api(`/api/libraries/${libId}`, {use_for_recommend: enabled}, 'PATCH');
    await refreshLibraries();
    if (_rightTab === 'rec') loadRecs(false);
  } catch (e) {
    input.checked = !enabled;
    showToast(e.message || '未能保存曲库设置', 'warn');
  }
}

async function removeLib(libId) {
  closeModal();
  try {
    await api(`/api/libraries/${libId}`, null, 'DELETE');
    await refreshLibraries();
    if (_rightTab === 'rec') loadRecs(false);
    showToast('已移除本地曲库');
  } catch (e) {
    showToast(e.message || '曲库移除失败', 'warn');
  }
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
      showToast('已添加本地曲库并开始扫描', 'good');
      return;
    }
  } catch (e) {}
  openManualPathModal();
}

function openManualPathModal() {
  openModal(`
    <div class="modal-head">
      <h3>${icon('folder')} 添加本地音乐目录</h3>
      <button class="sm" onclick="closeModal()">${icon('close')}</button>
    </div>
    <div class="panel-sub">输入音乐文件夹的路径。系统会扫描其中的子目录，并在空闲时建立索引。</div>
    <input type="text" id="manualLibPath" aria-label="文件夹路径" autofocus placeholder="/Users/你的用户名/Music/..." style="width:100%" onkeydown="if(event.key==='Enter' && !event.isComposing)submitManualLib()">
    <input type="text" id="manualLibName" aria-label="曲库名称" placeholder="显示名称（留空自动取文件夹名）" style="width:100%" onkeydown="if(event.key==='Enter' && !event.isComposing)submitManualLib()">
    <div class="modal-row" style="justify-content:flex-end">
      <button onclick="closeModal()">取消</button>
      <button class="btn-accent" onclick="submitManualLib()">添加并扫描</button>
    </div>
  `);
}

async function submitManualLib() {
  const path = (document.getElementById('manualLibPath')?.value || '').trim();
  const name = (document.getElementById('manualLibName')?.value || '').trim();
  if (!path) {
    document.getElementById('manualLibPath').focus();
    return;
  }
  try {
    await api('/api/libraries', {path, name: name || null, recursive: true, use_for_recommend: true});
    closeModal();
    await refreshLibraries();
    if (_rightTab === 'rec') loadRecs(false);
    showToast('已添加本地曲库并开始扫描', 'good');
  } catch (e) {
    showToast(e.message || '添加曲库失败', 'warn');
  }
}

function updateIndexerPill(ix) {
  _indexerState = ix;
  const pill = document.getElementById('indexerPill');
  const active = ix.pending > 0 || ix.running || ix.paused;
  const label = ix.paused ? '恢复索引' : active ? '暂停索引' : '已索引';
  const text = ix.total || active ? `${label}  ${ix.indexed}/${ix.total}` : '暂无索引任务';
  if (pill.disabled !== !active) pill.disabled = !active;
  pill.classList.toggle('paused', !!ix.paused);
  setAttr(pill, 'title', active ? label + ' · ' + (ix.current_title || '后台曲库索引') : text);
  setTextIfChanged(pill, text);
}

async function toggleIndexerPause() {
  if (_indexerTogglePending) return;
  _indexerTogglePending = true;
  const pill = document.getElementById('indexerPill');
  pill.setAttribute('aria-busy', 'true');
  try {
    const ix = await api('/api/libraries/indexer', {paused: !_indexerState.paused});
    updateIndexerPill(ix);
  } catch (e) {
    showToast(e.message || '索引状态更新失败', 'warn');
  } finally {
    _indexerTogglePending = false;
    pill.removeAttribute('aria-busy');
  }
}

function noNewTracks() {
  return _excludeChinese ? '已开启排除中文歌，没有可加入的新曲目' : '没有可加入的新曲目';
}

const languageSwitch = document.getElementById('excludeChinese');
function syncLanguageFilter(enabled) {
  if (languageSwitch.checked !== enabled) languageSwitch.checked = enabled;
  if (_excludeChinese === enabled) return;
  _excludeChinese = enabled;
  // 设置变化时淘汰旧请求，避免较晚返回的搜索或推荐再次显示已过滤的歌曲。
  ++_recommendRequestId;
  recBox.removeAttribute('aria-busy');
  _recLoadedOnce = false;
  _recRefresh = 0;
  if (_rightTab === 'rec') loadRecs(false);
  if (_lastSearch) {
    ++_searchRequestId;
    if (_lastSearch === document.getElementById('lxInput').value.trim()) searchLx();
    else {
      const box = document.getElementById('lxResults');
      box.removeAttribute('aria-busy');
      renderResults(box, [], '输入歌名或歌手后搜索');
    }
  }
}

async function setExcludeChinese(enabled) {
  const sending = _pendingLanguage !== null;
  _pendingLanguage = enabled;
  if (sending) return;
  languageSwitch.setAttribute('aria-busy', 'true');
  let saved = _excludeChinese;
  while (_pendingLanguage !== null) {
    const requested = _pendingLanguage;
    try {
      const res = await api('/api/language_filter', {exclude_chinese: requested});
      saved = res.exclude_chinese;
      if (_pendingLanguage === requested) {
        showToast(requested ? '新选的歌曲将排除中文歌，已排好的歌曲不变' : '已关闭排除中文歌');
      }
    } catch (e) {
      if (_pendingLanguage === requested) showToast(e.message || '未能保存语种设置', 'warn');
    }
    if (_pendingLanguage === requested) _pendingLanguage = null;
  }
  syncLanguageFilter(saved);
  languageSwitch.removeAttribute('aria-busy');
}

function displayAutoFill(mode) {
  const sel = document.getElementById('autoFillSelect');
  if (sel.value !== mode) sel.value = mode;
  sel.classList.toggle('toggle-on', mode !== 'off');
}

async function setAutoFillMode(mode) {
  // Keep the native select focused. Commit the latest choice after a slow write.
  displayAutoFill(mode);
  const sending = _pendingAutoFill !== null;
  _pendingAutoFill = mode;
  if (sending) return;
  const sel = document.getElementById('autoFillSelect');
  sel.setAttribute('aria-busy', 'true');
  while (_pendingAutoFill !== null) {
    const requested = _pendingAutoFill;
    try {
      const res = await api('/api/auto_fill', {mode: requested});
      _autoFillMode = res.auto_fill_mode;
    } catch (e) {
      if (_pendingAutoFill === requested) showToast(e.message || '自动续歌设置失败', 'warn');
    }
    if (_pendingAutoFill === requested) _pendingAutoFill = null;
  }
  sel.removeAttribute('aria-busy');
  displayAutoFill(_autoFillMode);
}

function renderDeck(side, track, tag) {
  const el = part => document.getElementById('deck' + side + part);
  const a = side === 'A';
  const {song, artist} = splitArtistSong(track?.title);
  const emptyTitle = a ? '等待播放' : '等待下一首';
  const emptyArtist = a ? '从曲库选歌，或搜索点播' : '系统会从队列中选择下一首';
  const time = track?.local_sec != null ? fmtTime(track.local_sec) : (a ? '00:00' : track ? '待命' : '--:--');
  const energy = track?.energy == null ? null : Math.round(Math.max(0, Math.min(1, track.energy)) * 100);
  el('Card').classList.toggle(a ? 'live-active' : 'live-mixing', a ? !!track && _isPlaying : !!track?.mixing);
  setTextIfChanged(el('Tag'), `DECK ${side} · ${tag}`);
  setTextIfChanged(el('Title'), song || emptyTitle);
  setAttr(el('Title'), 'title', track?.title || '');
  setTextIfChanged(el('Artist'), track ? artist || '本地音轨' : emptyArtist);
  setAttr(el('Artist'), 'title', artist || '');
  setTextIfChanged(el('Time'), time);
  setTextIfChanged(el('Bpm'), track?.bpm || '—');
  setTextIfChanged(el('EnergyVal'), energy == null ? '—' : energy + '%');
  const width = (energy || 0) + '%';
  if (el('EnergyBar').style.width !== width) el('EnergyBar').style.width = width;
}

function renderTransition(ut, next) {
  const mixing = !!ut && ut.countdown_sec <= 0.05;
  const speed = ut ? `变速 ${ut.speed_pct >= 0 ? '+' : ''}${ut.speed_pct}%` : '';
  const pending = next?.preview ? '选曲中' : next ? '准备中' : '—';
  const countdown = ut ? (mixing ? '混入中' : `${ut.countdown_sec.toFixed(1)} s`) : pending;
  const tech = ut ? techLabel(ut.tech) : next?.preview ? '临近切点时锁定下一首' : next ? '正在准备下一处衔接' : '等待下一首入队';
  const lyric = ut?.first_line ? `首句 “${ut.first_line}”` : '';
  document.getElementById('trBox').classList.toggle('mixing-now', mixing);
  setTextIfChanged(document.getElementById('trLabel'), mixing ? '正在衔接' : '距下次衔接');
  setTextIfChanged(document.getElementById('trCountdown'), countdown);
  setTextIfChanged(document.getElementById('trSpeed'), speed);
  setTextIfChanged(document.getElementById('trTech'), tech);
  setAttr(document.getElementById('trTech'), 'title', ut ? ut.tech + ' · ' + speed : tech);
  setTextIfChanged(document.getElementById('trLyric'), lyric);
  setAttr(document.getElementById('trLyric'), 'title', lyric);
}

function queueRow(item, parked) {
  const row = document.createElement('div');
  row.className = 'row-item';
  row.innerHTML = `<div class="row-info"><div class="row-title"></div><div class="row-sub"></div></div>
    <div class="row-actions">${parked ? '<button class="sm btn-accent">强行加入</button>' :
      '<button class="sm pin" title="置顶为下一首">' + icon('up') + '</button>' +
      '<button class="sm remove" title="移除">' + icon('close') + '</button>'}</div>`;
  if (parked) {
    row.querySelector('button').onclick = () => queueAction(`/api/parked/${item.id}/force`, '已将曲目移入待播队列并重排');
  } else {
    row.querySelector('.pin').onclick = () => queueAction(`/api/queue/${item.id}/top`, '已置顶为下一首');
    row.querySelector('.remove').onclick = () => queueAction(`/api/queue/${item.id}`, null, 'DELETE');
  }
  return row;
}

function emptyQueueHint(s) {
  const locked = s.deck_b && !s.deck_b.preview;
  const next = locked ? (s.deck_b.mixing ? 'Deck B 正在混入。' : '下一首已锁定在 Deck B。') : '';
  if (s.analyzing_count > 0) return next + `正在分析 ${s.analyzing_count} 首歌曲…`;
  if (s.deck_a && _autoFillMode !== 'off') {
    return next + (s.autopilot_status ? '正在挑选后续歌曲…' : '自动续歌已开启，等待匹配歌曲。');
  }
  return next + '拖入或点播歌曲后，系统会按节奏与情绪排歌';
}

function renderQueue(items, parked, emptyText) {
  const list = document.getElementById(parked ? 'parkedList' : 'upcomingList');
  const count = document.getElementById(parked ? 'pCount' : 'qCount');
  setTextIfChanged(count, items.length > 999 ? '999+' : items.length);
  setAttr(count, 'title', items.length + ' 首');
  if (parked) count.classList.toggle('has-alert', !!items.length);
  else {
    const clear = document.getElementById('clearQueueBtn');
    if (clear.disabled !== !items.length) clear.disabled = !items.length;
  }
  const key = items.length
    ? JSON.stringify(items.map(it => [it.id, it.title, it.bpm, it.energy, it.pinned, it.park_reason]))
    : emptyText;
  if (key === (parked ? _lastParkedKey : _lastUpcomingKey) || list.querySelector('button:active')) return;
  if (parked) _lastParkedKey = key;
  else _lastUpcomingKey = key;
  if (!items.length) {
    if (!list.querySelector('.empty')) list.innerHTML = '<div class="empty"></div>';
    setTextIfChanged(list.firstElementChild, emptyText);
    return;
  }
  syncRows(list, items, it => it.id, it => queueRow(it, parked), (row, item, idx) => {
    const {song, artist} = splitArtistSong(item.title);
    const title = parked ? shortTrackLabel(item.title) : `${idx + 1}. ${item.pinned ? '已置顶 · ' : ''}${song}`;
    const info = parked ? item.park_reason || '风格不搭' : [artist, `${item.bpm || '?'} BPM`,
      item.energy != null && `能量 ${Math.round(item.energy * 100)}%`].filter(Boolean).join(' · ');
    setAttr(row, 'title', item.title + ' · ' + info);
    setTextIfChanged(row.querySelector('.row-title'), title);
    setTextIfChanged(row.querySelector('.row-sub'), info);
    if (!parked) {
      row.querySelector('.pin').hidden = idx === 0;
      setAttr(row.querySelector('.pin'), 'aria-label', '置顶 ' + song);
      setAttr(row.querySelector('.remove'), 'aria-label', '移除 ' + song);
    }
  });
}

function feedbackRow(t) {
  const row = document.createElement('div');
  row.className = 'row-item';
  row.title = t.from + ' → ' + t.to;
  row.innerHTML = `<div class="row-info">
    <div class="tr-pair">
      <div class="tr-line from"><span class="tr-mark a">从</span><span class="tr-name">${esc(shortTrackLabel(t.from))}</span></div>
      <div class="tr-line to"><span class="tr-mark b">到</span><span class="tr-name">${esc(shortTrackLabel(t.to))}</span></div>
    </div><div class="row-sub"></div></div>
    <div class="row-actions">
      <button class="sm vote-up" title="认可这段衔接">${icon('thumb')}</button>
      <button class="sm vote-down" title="不搭，后续避开这对衔接">${icon('thumb')}</button>
    </div>`;
  row.querySelector('.vote-up').onclick = () => voteTransition(t, true);
  row.querySelector('.vote-down').onclick = () => voteTransition(t, false);
  return row;
}

function renderHistory(s) {
  const badge = document.getElementById('anaBadge');
  const busy = s.analyzing_count > 0;
  setTextIfChanged(badge, busy ? `分析中 · ${s.analyzing_count} 首` : '就绪');
  badge.classList.toggle('busy', busy);
  const trs = (s.transitions || []).filter(t => (t.at ?? 0) <= (s.playhead_sec ?? 0) + 1).slice(-2).reverse();
  const history = document.getElementById('historyList');
  const key = JSON.stringify(trs.map(t => [t.from, t.to, t.at, t.tech, t.speed_pct, t.feedback]));
  if (key !== _lastHistoryKey && !history.querySelector('button:active')) {
    _lastHistoryKey = key;
    if (!trs.length) history.innerHTML = '<div class="empty">等待首次衔接</div>';
    else syncRows(history, trs, t => JSON.stringify([t.at, t.from, t.to]), feedbackRow, (row, t) => {
      const speed = t.speed_pct >= 0 ? '+' + t.speed_pct : t.speed_pct;
      setTextIfChanged(row.querySelector('.row-sub'), `${fmtTime(t.at)} · ${techLabel(t.tech)} (${speed}%)`);
      setAttr(row.querySelector('.vote-up'), 'aria-pressed', t.feedback === 'up');
      setAttr(row.querySelector('.vote-down'), 'aria-pressed', t.feedback === 'down');
    });
  }

  const logs = s.events || [];
  const logKey = JSON.stringify(logs);
  if (_lastLogKey === logKey) return;
  _lastLogKey = logKey;
  const list = document.getElementById('eventList');
  // Anchor a reader to the same visible message even when the oldest log expires.
  const top = list.scrollTop > 0 ? list.getBoundingClientRect().top : null;
  const anchor = top === null ? null : [...list.children].find(el => el.getBoundingClientRect().bottom > top);
  const offset = anchor?.getBoundingClientRect().top;
  syncRows(list, logs.slice().reverse(), l => JSON.stringify([l.ts, l.msg]), () => document.createElement('div'), (line, l) => {
    setAttr(line, 'class', 'log-line ' + l.level);
    setTextIfChanged(line, l.msg);
  });
  if (anchor?.isConnected) list.scrollTop += anchor.getBoundingClientRect().top - offset;
  else if (top === null) list.scrollTop = 0;
}

const autopilotNote = document.getElementById('autopilotPill');
const dropHint = autopilotNote.textContent;

function renderLibraryState(s) {
  if (_pendingLanguage === null) syncLanguageFilter(!!s.exclude_chinese);
  _autoFillMode = s.auto_fill_mode || (s.auto_fill ? 'hybrid' : 'off');
  if (_pendingAutoFill === null && document.activeElement?.id !== 'autoFillSelect') displayAutoFill(_autoFillMode);
  const status = s.autopilot_status || dropHint;
  setTextIfChanged(autopilotNote, status);
  setAttr(autopilotNote, 'title', status);
  autopilotNote.classList.toggle('working', !!s.autopilot_status);
  const ix = s.library_indexer;
  if (!ix) return;
  const changed = _hasLiveIndex && (ix.indexed !== _indexerState.indexed || ix.total !== _indexerState.total);
  _hasLiveIndex = true;
  updateIndexerPill(ix);
  // Coalesce scans, including the final count when updates stop inside the interval.
  if (changed && !_libSyncTimer) _libSyncTimer = setTimeout(refreshLibraries, 1500);
}

function renderState(s) {
  const tel = s.telemetry || {};
  _isPlaying = !!tel.playing;
  const badge = document.getElementById('backendBadge');
  const connected = tel.backend === 'rust-cpal';
  const backend = connected ? 'CoreAudio' : (tel.backend || '未连接');
  setTextIfChanged(badge, backend);
  setAttr(badge, 'title', connected ? 'CoreAudio 实时音频引擎已连接' : backend);
  badge.classList.toggle('rust', connected);
  setTextIfChanged(document.getElementById('clockBadge'), fmtTime(s.playhead_sec));
  document.getElementById('statusDot').classList.toggle('playing', _isPlaying);
  document.getElementById('playPauseBtn').classList.toggle('is-playing', _isPlaying);
  setTextIfChanged(document.getElementById('playPauseLabel'), _isPlaying ? '暂停' : '播放');
  const curVibe = s.vibe_mode || 'auto';
  document.querySelectorAll('.vibe-btn').forEach(btn => selectButton(btn, btn.dataset.vibe === curVibe));
  setTextIfChanged(document.getElementById('vibeActiveNote'), VIBE_NOTES[curVibe] || '');
  renderLibraryState(s);

  for (const side of ['L', 'R']) {
    const db = tel['vu_' + side.toLowerCase()] ?? -60;
    const meter = document.getElementById('vu' + side);
    const scale = `scaleX(${(vuPct(db) / 100).toFixed(3)})`;
    if (meter.style.transform !== scale) meter.style.transform = scale;
    setTextIfChanged(document.getElementById('vu' + side + 'Txt'), db <= -59 ? '−∞' : db.toFixed(1));
  }
  setTextIfChanged(document.getElementById('tpTxt'), `${(tel.tp_db ?? -60).toFixed(1)} dBTP · GR ${(tel.gr_db ?? 0).toFixed(1)} dB`);

  const a = s.deck_a, b = s.deck_b;
  if (a?.id && a.id !== _lastDeckAId) {
    _lastDeckAId = a.id;
    ++_recommendRequestId;
    recBox.removeAttribute('aria-busy');
    _recRefresh = 0;
    _recLoadedOnce = false;
  }
  if (_rightTab === 'rec' && !_recLoadedOnce && !holdingRecommendation()) loadRecs(false, true);
  renderDeck('A', a, !a ? '待命' : _isPlaying ? '正在播放' : '已暂停');
  renderDeck('B', b, !b ? '待命' : b.mixing ? '正在混入' : b.preview ? '候选曲目' : '已锁定接管');
  renderTransition(s.upcoming_transition, b);
  syncResultState(s);
  renderQueue(s.upcoming || [], false, emptyQueueHint(s));
  renderQueue(s.parked || [], true, '暂无待定曲目');
  renderHistory(s);
  drawWave('waveA', a?.waveform ?? [], a?.progress || 0, '#F6F4EE', a?.mix_zone);
  drawWave('waveB', b?.waveform ?? [], b?.progress || 0, '#4C78FF');
}

// Keyboard shortcuts: Space = Play/Pause, M = Mute, Escape = Close Modal
document.addEventListener('keydown', e => {
  if (modal.open || e.isComposing || e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target && e.target.tagName || '').toUpperCase();
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') return;
  if (e.code === 'Space') {
    e.preventDefault();
    togglePlayPause();
  } else if (e.key === 'm' || e.key === 'M') {
    e.preventDefault();
    toggleMute();
  }
});

switchQueueTab('upcoming');
switchRightTab('search');
refreshLibraries();

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.onmessage = e => renderState(JSON.parse(e.data));
  ws.onclose = () => setTimeout(connectWS, 1500);
}
connectWS();
