"""实时智能 DJ 台主控状态机与后台调度器（LiveDJController）。

职责划分：
  - 管理 Deck A / Deck B 状态、待播/待定队列、后台异步分析线程与交接调度循环；
  - 集成个人本地曲库（LibraryManager）与强力自动续歌引擎（AutopilotEngine）；
  - 驱动 Rust CoreAudio 实时声卡引擎（或测试环境的软件时钟兜底）；
  - 严格隔离锁粒度：所有重度计算（Demucs、CLAP、plan_transition、Rubber Band 渲染、
    网络下载）一律在 `self._lock` 之外执行；`_tick_schedule` 与 `mix_now` 通过专用
    `self._render_lock` 互斥，杜绝并发竞态与重复交接记录。
"""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np
import pyloudnorm

from autodj import io, language
from autodj.analyze.asr_phrases import extract_track_asr_phrases, has_cached_asr_phrases
from autodj.analyze.genre import populate_genre_features
from autodj.analyze.stems import has_stems
from autodj.clip import _clip_from_start, _populate_clip_acoustics, choose_clip
from autodj.energy import acoustic_energy_vector
from autodj.live import lx_source, recommend
from autodj.live.audio_bridge import RustAudioBridge, SoftClockBridge
from autodj.live.autopilot import (
    AUTOPILOT_MODES,
    AutopilotContext,
    AutopilotEngine,
    AutopilotPick,
    audition_track,
    compute_centroid_embedding,
)
from autodj.live.critic import TransitionCritic, extract_plan_features
from autodj.live.levels import live_track_gain, live_vocal_balance
from autodj.live.library import BUILTIN_DOWNLOADS_ID, IndexedTrack, LibraryManager
from autodj.live.prefetch import AudioPrefetch
from autodj.live.queue import LiveQueue, QueueItem, TrackStatus
from autodj.live.renderer import (
    DeckRenderState,
    HandoffChunk,
    render_first_deck,
    render_handoff_segment,
    render_short_handoff,
)
from autodj.parallel import together, worker_limit
from autodj.phrases import asr_phrase_scope, recording
from autodj.pipeline import analyze_track
from autodj.performance import Performance, measure
from autodj.preferences import FEEDBACK, accepted_pairs, clean_name, rejected_pairs
from autodj.render import UnstableExitError, plan_transition


_UPGRADE_MAX_ATTEMPTS_LOCAL = 1
_UPGRADE_MAX_ATTEMPTS_ONLINE = 2
_AUTOFILL_TARGET = 4
_AUTOFILL_LOW = 2
_AUTOFILL_HISTORY = 100
_RENDER_RESERVE_SEC = 20.

_RESCUE_LABELS = {
    "relax_seed": "🛡️ 自动续歌防断音（放宽开场风格限制）",
    "recycle_history": "🛡️ 自动续歌防断音（复用早期历史曲目）",
    "relax_all": "🛡️ 自动续歌保底续播（放宽速度与曲风限制）",
    "recycle_history_relaxed": "🛡️ 自动续歌保底续播（复用早期历史并放宽限制）",
}


def _history_recycle_cooldown(history_len: int) -> int:
    """历史曲目复用冷却窗：长场次保留最近 20 首不重复，小曲库至少避开最近一半历史。"""
    if history_len <= 1:
        return 0
    return min(20, max(1, history_len // 2))


def _phrases_ready(track) -> bool:
    # recording 优先使用人工精校。探测时不能因调用者启用了 ASR 就开始慢转写。
    with asr_phrase_scope(False):
        return bool(recording(track)) or has_cached_asr_phrases(track)


def handoff_lock_at(deck: DeckRenderState) -> float:
    """返回成品时轴上的锁歌时间。尾段不稳时，要在最后可用的变速起点前留足渲染时间。"""
    normal = deck.mix_body_start_sec + len(deck.audio) / deck.track.sr - 78.
    last_ramp = deck.last_stable_ramp_mix_sec
    return normal if last_ramp is None else min(normal, last_ramp - _RENDER_RESERVE_SEC)


def _waveform_peaks(track, clip, bins: int = 160) -> list[dict]:
    """生成轻量缩略波形供前端 Canvas 渲染。"""
    c = getattr(track, "curves", None)
    audio = getattr(track, "audio", None)
    sr = getattr(track, "sr", 44100)
    if audio is None or clip is None or clip.end <= clip.start:
        return []
    i0 = max(0, int(clip.start * sr))
    i1 = min(len(audio), int(clip.end * sr))
    seg = audio[i0:i1]
    if len(seg) < bins:
        return []
    mono = io.to_mono(seg)
    edges = np.linspace(0, len(mono), bins + 1, dtype=int)
    peaks = [float(np.sqrt(np.mean(mono[a:b] ** 2))) for a, b in zip(edges[:-1], edges[1:])]
    mx = max(max(peaks), 1e-6)
    times = np.linspace(clip.start, clip.end, bins)
    out = []
    for pk, t in zip(peaks, times):
        voc = 0.0
        if c is not None and len(c.bars):
            bi = int(np.clip(np.searchsorted(c.bars, t) - 1, 0, len(c.bars) - 1))
            voc = float(c.vocal[bi])
        out.append({"a": round(pk / mx, 3), "v": round(voc, 2)})
    return out


class LiveDJController:
    """把 LiveQueue + 后台并发分析 + 自动提前交接渲染 + Rust 实时音频引擎粘合在一起。"""

    def __init__(
        self,
        *,
        sr: int = io.SAMPLE_RATE,
        use_rust_engine: bool = True,
        library_manager: LibraryManager | None = None,
        start_library_indexer: bool = True,
    ):
        self.sr = int(sr)
        self.queue = LiveQueue(clip_target_sec=110.0, enable_genre_gate=True)
        self._lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._feedback_lock = threading.Lock()

        self.deck_a: DeckRenderState | None = None
        self.pending_handoff: HandoffChunk | None = None
        self.pending_deck_b: QueueItem | None = None
        self.transitions: list[dict] = []
        self.events: list[dict] = []
        self._waveforms: dict[str, list[dict]] = {}
        self._stop_flag = threading.Event()
        self._closed = False
        self._asr_wake = threading.Event()
        self._asr_waiting_id: str | None = None
        self._asr_thread: threading.Thread | None = None
        self._preview_order = None
        self._user_paused = False
        self._analyze_queue: list[QueueItem] = []
        self._analyzing_item: QueueItem | None = None
        self._analyze_cond = threading.Condition(self._lock)
        self._downloading_ids: set[str] = set()
        self._rendering_handoff = False
        self._analyzing_active = False
        self.auto_fill_mode = "off"  # off | local | hybrid | online
        self._last_autofill_ts = 0.0
        self._last_autofill_empty_ts = 0.0
        self._last_autofill_empty_log_ts = 0.0
        self._last_upgrade_ts = 0.0
        self._upgrade_attempts: dict[tuple[str, str, str, str, int], int] = {}
        self._upgrade_context_epoch = 0
        self._autofill_in_flight = False
        self._autopilot_status = ""
        self._session_seed_embs: list[np.ndarray] = []

        self.library = library_manager or LibraryManager(on_log=self._log)
        self._downloads_dir = self.library.downloads_dir.resolve()
        self.critic = TransitionCritic()
        self.rl_policy = None
        # 仅在磁盘已存在训练好的路线 B 策略文件时才按需延迟加载 PyTorch，保持服务毫秒级冷启动
        if (self.library.config_dir / "rl_policy.pt").is_file():
            try:
                from autodj.rl.policy import TransitionRLPolicy
                pol = TransitionRLPolicy(model_path=self.library.config_dir / "rl_policy.pt")
                if pol.trained and bool(pol.meta.get("live_deploy_ready", False)):
                    self.rl_policy = pol
            except Exception:
                self.rl_policy = None
        if not self.critic.active and FEEDBACK.is_file():
            try:
                self.critic.fit_from_feedback_file(FEEDBACK, save=False)
            except Exception:
                pass
        self.autopilot = AutopilotEngine(
            self.library,
            on_log=self._log,
            on_status=self._set_autopilot_status,
        )

        self.performance = Performance()
        self._first_frame_since: float | None = None
        rust = RustAudioBridge(sr=self.sr, on_telemetry=self._observe_playhead)
        if use_rust_engine and rust.available and rust.start():
            self.audio = rust
        else:
            self.audio = SoftClockBridge(sr=self.sr)

        self._analyze_thread = threading.Thread(target=self._analyze_loop, daemon=True, name="dj-analyzer")
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True, name="dj-scheduler")
        self._analyze_thread.start()
        self._scheduler_thread.start()
        if start_library_indexer:
            self.library.start_background_indexer(is_busy=self._is_analysis_busy)
            self._asr_thread = threading.Thread(target=self._asr_prewarm_loop, daemon=True, name="dj-asr-prewarmer")
            self._asr_thread.start()

    @property
    def auto_fill(self) -> bool:
        return self.auto_fill_mode != "off"

    @auto_fill.setter
    def auto_fill(self, enabled: bool) -> None:
        self.auto_fill_mode = "hybrid" if enabled else "off"

    @property
    def exclude_chinese(self) -> bool:
        return self.library.exclude_chinese

    def set_exclude_chinese(self, enabled: bool) -> None:
        self.library.set_exclude_chinese(enabled)
        self.notify_queue_context_changed(bump_epoch=True)
        self._log("已开启排除中文歌，已排好的歌曲不变" if enabled else "已关闭排除中文歌")

    def _set_autopilot_status(self, text: str) -> None:
        self._autopilot_status = text

    def _is_analysis_busy(self) -> bool:
        return (
            bool(self._analyze_queue)
            or self._analyzing_active
            or self._rendering_handoff
            or self._autofill_in_flight
        )

    def _log(self, msg: str, level: str = "info") -> None:
        with self._lock:
            self.events.append({"ts": time.time(), "level": level, "msg": msg})
            if len(self.events) > 80:
                self.events = self.events[-80:]

    def _analysis_items_locked(self) -> list[QueueItem]:
        current = self._analyzing_item
        if current is not None and current.status == TrackStatus.ANALYZING:
            return [current, *self._analyze_queue]
        return list(self._analyze_queue)

    def _active_items_locked(self) -> list[QueueItem]:
        decks = [it for it in (self.queue.playing, self.queue.cued) if it is not None]
        return [*decks, *self.queue.upcoming, *self.queue.parked, *self._analysis_items_locked()]

    def _filter_paths(self, paths: list[Path]) -> list[Path]:
        # 读文件标签不占调度锁。异步选曲和点歌完成时按当前开关重新筛选。
        if not self.exclude_chinese:
            return paths
        paths = [p for p in paths if p.suffix.lower() in io.AUDIO_SUFFIXES and p.is_file()]
        kept = [p for p in paths if not language.chinese_file(p.resolve())]
        if len(kept) < len(paths):
            self._log(f"已跳过 {len(paths) - len(kept)} 首中文歌")
        return kept

    def enqueue_paths(
        self,
        paths: list[Path],
        *,
        auto_added: bool = False,
        replaces_id: str | None = None,
        history_cooldown: int | None = _AUTOFILL_HISTORY,
    ) -> list[dict]:
        """将音频文件送入后台分析队列，自动过滤无效文件及同路径/同名（含不同版本搬运）的重复曲目。"""
        return self._queue_filtered(self._filter_paths(paths), auto_added=auto_added,
                                    replaces_id=replaces_id, history_cooldown=history_cooldown)

    def _queue_filtered(self, paths: list[Path], *, auto_added: bool, history_cooldown: int | None,
                        replaces_id: str | None = None) -> list[dict]:
        created = []
        skipped_dup = 0
        with self._analyze_cond:
            active = self._active_items_locked()
            # 异步选曲返回时原先的播放曲目可能已进历史，沿用选歌时的冷却窗重新去重。
            if auto_added:
                active.extend(self.queue.recent_history(history_cooldown))
            active_paths = {str(it.path) for it in active}
            active_titles = [it.title for it in active if it.title]
            for idx, p in enumerate(paths):
                if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
                    continue
                p = p.resolve()
                rp = str(p)
                cand_title = clean_name(p.stem)
                if rp in active_paths or any(recommend.is_same_song(cand_title, t) for t in active_titles):
                    skipped_dup += 1
                    continue
                active_paths.add(rp)
                active_titles.append(cand_title)
                item = self.queue.add_pending(
                    p,
                    auto_added=auto_added,
                    replaces_id=(replaces_id if idx == 0 else None),
                    history_cooldown=history_cooldown if auto_added else None,
                )
                if p.parent == self._downloads_dir:
                    match = re.search(r"\[(\d+)\]$", p.stem)
                    if match:
                        item.lx_id = match[1]
                created.append(item.to_dict())
                self._analyze_queue.append(item)
            if created:
                self._last_autofill_empty_ts = 0.0
                if not auto_added:
                    # 只调整尚未开始的分析任务，组内保持入队顺序，已锁定的 Deck B 不动。
                    if self.queue.playing is not None:
                        self._analyze_queue.sort(key=lambda it: it.auto_added)
                    self._last_autofill_ts = 0.0
                    self._last_upgrade_ts = 0.0
                self._analyze_cond.notify()
        if created and not auto_added:
            self._log(f"已拖入 {len(created)} 首歌曲，正在后台分析节拍、分轨、曲风与句界…")
        elif skipped_dup > 0 and not auto_added:
            self._log(f"忽略 {skipped_dup} 首已在播放或待播队列中的重复曲目")
        return created

    def _observe_playhead(self, telemetry: dict) -> None:
        # Rust 遥测线程以 30 Hz 上报播放进度，无法测到系统和扬声器的物理延迟。
        since = self._first_frame_since
        if since is not None and telemetry.get('playing') and telemetry.get('sample', 0) > 0:
            self._first_frame_since = None
            self.performance.record('enqueue_to_playhead', time.monotonic() - since)

    def _analyze_loop(self) -> None:
        with closing(AudioPrefetch(self.sr)) as reader:
            self._analyze_pending(reader)

    def _prefetch_path(self) -> Path | None:
        with self._lock:
            if self._closed or self._rendering_handoff or not self._analyze_queue:
                return None
            return self._analyze_queue[0].path

    def _analyze_pending(self, reader: AudioPrefetch) -> None:
        meter = pyloudnorm.Meter(self.sr)
        while not self._stop_flag.is_set():
            with self._analyze_cond:
                while not self._analyze_queue and not self._stop_flag.is_set():
                    self._analyze_cond.wait(timeout=0.5)
                if self._stop_flag.is_set():
                    return
                item = self._analyze_queue.pop(0)
                opening = self.deck_a is None
                self._analyzing_item = item
                self._analyzing_active = True
            try:
                t0 = time.monotonic()
                with self.performance.collect(), asr_phrase_scope(True):
                    # 全部重度计算（节拍、分轨、CLAP、LUFS、波形、能量 FFT、音色/9 维律动、首曲渲染）
                    # 一律在 self._lock 之外完成，把锁内临界区从 ~720ms 压到 <2ms，彻底消除 UI 卡顿
                    cold = not has_stems(item.path)
                    # 空台首次分轨优先使用内存。有现成分轨时可在首曲解码后立即准备下一首。
                    decoded = reader.read(item.path, None if opening and cold else self._prefetch_path)
                    if self._stop_flag.is_set():
                        return
                    track = decoded.track or analyze_track(item.path, self.sr, meter, audio=decoded.audio)
                    if self._stop_flag.is_set():
                        return
                    if self.exclude_chinese and language.chinese_track(track):
                        with self._lock:
                            if self.exclude_chinese:
                                self.queue.discard_pending(item)
                                self._log(f"已跳过中文歌「{item.title}」")
                                continue
                    with self._lock:
                        will_be_first = self.deck_a is None and self.queue.playing is None
                        defer_genre = (will_be_first and not item.auto_added and not self.queue.cued
                                       and not self.queue.upcoming and not self.queue.parked)
                    clip = (
                        _clip_from_start(track, self.queue.clip_target_sec)
                        if will_be_first else choose_clip(track, self.queue.clip_target_sec)
                    )

                    def prepare_clip():
                        with measure('prepare_clip'):
                            gain = live_track_gain(track, clip)
                            balance = live_vocal_balance(track, clip)
                            waveform = _waveform_peaks(track, clip)
                            acoustic_energy_vector(track, clip)
                            _populate_clip_acoustics([track], [clip])
                            return gain, balance, waveform

                    if defer_genre:
                        gain, balance, waveform = prepare_clip()
                    else:
                        _, (gain, balance, waveform) = together(
                            lambda: populate_genre_features([track]), prepare_clip,
                            enabled=cold and not self._rendering_handoff and worker_limit() > 1,
                        )
                    pre_first_deck = (
                        render_first_deck(track, item.path, clip, gain, balance)
                        if will_be_first else None
                    )

                    need_first_splice: DeckRenderState | None = None
                    with self._lock:
                        if self._closed:
                            return
                        was_empty = self.deck_a is None
                        if was_empty != will_be_first:
                            clip = (
                                _clip_from_start(track, self.queue.clip_target_sec)
                                if was_empty else choose_clip(track, self.queue.clip_target_sec)
                            )
                            gain = live_track_gain(track, clip)
                            balance = live_vocal_balance(track, clip)
                            waveform = _waveform_peaks(track, clip)
                            pre_first_deck = None
                        registered = self.queue.register_analyzed(
                            item, track, is_first=was_empty,
                            clip=clip, gain=gain, balance=balance,
                            defer_first_genre=defer_genre and was_empty,
                        )
                        # 记录用户手动点播/开场曲的 CLAP 语义作为本场种子锚点（保留最近 3 首手动曲），防止自动续歌步步漂移
                        if not item.auto_added and item.status != TrackStatus.PARKED:
                            emb = getattr(track, "genre_embedding", None)
                            if emb is not None:
                                if was_empty:
                                    self._session_seed_embs = [np.asarray(emb, dtype=np.float32)]
                                else:
                                    self._session_seed_embs.append(np.asarray(emb, dtype=np.float32))
                                    if len(self._session_seed_embs) > 3:
                                        self._session_seed_embs = self._session_seed_embs[-3:]
                            self._last_autofill_ts = 0.0
                            self._last_autofill_empty_ts = 0.0
                            self._last_upgrade_ts = 0.0
                            self._upgrade_context_epoch += 1
                            self._upgrade_attempts.clear()
                        if item.clip is not None:
                            self._waveforms[item.id] = waveform
                        if registered is None:
                            self._log(f"自动续歌跳过重复音源：{item.title}")
                        elif was_empty and self.queue.playing is item:
                            self.deck_a = pre_first_deck or render_first_deck(
                                item.track, item.path, item.clip, item.gain, item.balance
                            )
                            need_first_splice = self.deck_a
                            self._user_paused = False
                            self._last_autofill_ts = 0.0
                            self._log(f"开播 Deck A：{item.title}（{track.grid.bpm:.1f} BPM）")
                        elif item.status == TrackStatus.PARKED:
                            self._log(f"已移入待定区：{item.title} — {item.park_reason}", level="warn")
                        else:
                            replaced_title: str | None = None
                            if item.replaces_id:
                                old_it = next(
                                    (u for u in self.queue.upcoming
                                     if u.id == item.replaces_id and u.id != self.queue.pinned_next_id),
                                    None,
                                )
                                if old_it is not None:
                                    replaced_title = old_it.title
                                    if old_it.track is not None:
                                        old_it.track.audio = None
                                    self._waveforms.pop(old_it.id, None)
                                    self.queue.remove(old_it.id)
                                item.replaces_id = None
                            if replaced_title:
                                self._log(f"✨ 队列优胜劣汰：用「{item.title}」替换掉偏弱曲目「{replaced_title}」")
                            else:
                                self._log(f"就绪：{item.title}（{track.grid.bpm:.1f} BPM · {time.monotonic()-t0:.1f}s）")
                        clip_energy = float(clip.energy)
                    # 首曲 PCM 推入 Rust 声卡也在锁外执行，绝不卡住 WebSocket 推送
                    self.performance.record('track_ready', time.monotonic() - t0)
                    if need_first_splice is not None:
                        self._first_frame_since = item.enqueued_at
                        self.audio.splice(0, need_first_splice.audio)
                        self.audio.play()
                        if defer_genre and not self._stop_flag.is_set():
                            # 已经开播，首次分轨占用的内存也已释放。补齐曲风时可准备下一首。
                            reader.prime(self._prefetch_path())
                            # 曲风不参与首曲选段、配平或渲染。分析线程在这里等齐种子，
                            # 自动续歌和下一首的曲风检查仍使用完整数据。
                            try:
                                populate_genre_features([track])
                            except Exception as exc:
                                self._log(f"开场曲曲风识别失败：{exc}", level="warn")
                            with self._lock:
                                if self.queue.playing is item and track.genre_embedding is not None:
                                    self._session_seed_embs = [np.asarray(track.genre_embedding, dtype=np.float32)]
                    self._asr_wake.set()
                    # 锁外回写曲库 SQLite，把已完整分轨分析的曲目升级为 Tier 2「⚡ 秒接」
                    try:
                        self.library.record_analyzed_track(item.path, track, energy=clip_energy)
                    except Exception:
                        pass
            except Exception as exc:
                item.status = TrackStatus.ERROR
                item.error = str(exc)
                self._log(f"分析失败 {item.title}: {exc}", level="error")
            finally:
                # 过滤或分析失败后，空闲的分析线程也不持有整首 PCM。
                decoded = track = None
                with self._analyze_cond:
                    self._analyzing_item = None
                    self._analyzing_active = False
                    self._analyze_cond.notify_all()

    def _prewarm_one(self) -> bool:
        """优先补齐本次交接两端。批量导入时也为在播曲和队首留出一个 CPU 转写任务。"""
        with self._lock:
            if self._rendering_handoff or self._closed:
                return False
            playing = self.queue.playing if self.pending_handoff is None else None
            depth = 1 if self._is_analysis_busy() else 2
            candidates = (playing, self.queue.cued, *self.queue.upcoming[:depth])
        # 查文件、读句界、转写都在主锁与渲染锁外。每首完成后重新取队列，避免保留过期 PCM。
        for item in candidates:
            if not item or item.track is None or item.asr_retry_at > time.monotonic():
                continue
            track = item.track
            if getattr(track, 'audio', None) is None or getattr(track, 'source_path', None) is None:
                continue
            try:
                if _phrases_ready(track):
                    continue
                with self._lock:
                    if self._closed or self._rendering_handoff:
                        return False
                    if (item is not self.queue.playing and item is not self.queue.cued
                            and not any(item is it for it in self.queue.upcoming[:depth])):
                        continue
                with self.performance.collect(), measure('asr_prewarm'):
                    extract_track_asr_phrases(track)
                if not has_cached_asr_phrases(track):
                    item.asr_retry_at = time.monotonic() + 30.
            except Exception:
                # 单曲故障不能让队首无限重试，也不能让下一首一直等不到转写。
                item.asr_retry_at = time.monotonic() + 30.
                self.performance.count('asr_error')
            return True
        return False

    def _asr_prewarm_loop(self) -> None:
        while not self._stop_flag.is_set():
            self._asr_wake.clear()
            if not self._prewarm_one():
                self._asr_wake.wait(5.)

    def _current_pair(self, deck, nxt) -> bool:
        with self._lock:
            return (not self._closed and self.deck_a is deck and self.queue.cued is nxt
                    and self.pending_handoff is None)

    def _handoff_asr(self, deck, nxt, remaining: float) -> bool | None:
        """True 用现成句界，False 走原短时策略，None 留到下一轮调度。"""
        missing = [tr for tr in (deck.track, nxt.track) if not _phrases_ready(tr)]
        if not missing:
            return True
        # 只在首次决定等待时按原预算估算。已经启动的转写不在下一轮被重复扣除 28 秒。
        required = _RENDER_RESERVE_SEC
        if self._asr_waiting_id != nxt.id:
            required += 28. * len(missing)
        if remaining < required:
            return False
        if self._asr_thread is not None:
            with self._lock:
                if any(it and it.asr_retry_at > time.monotonic() for it in (self.queue.playing, nxt)):
                    return False
                if self._asr_waiting_id != nxt.id:
                    self._asr_waiting_id = nxt.id
                    self._asr_wake.set()
                    self.performance.count('asr_deferred')
            return None
        # 关闭后台索引的嵌入式调用仍可当场补齐，慢操作不占手动切歌的锁。
        for track in missing:
            if not self._current_pair(deck, nxt):
                return None
            try:
                with measure('asr_prewarm'):
                    extract_track_asr_phrases(track)
            except Exception:
                self.performance.count('asr_error')
                return False
        return all(has_cached_asr_phrases(tr) for tr in missing)

    def _scheduler_loop(self) -> None:
        """核心自动 Mix 调度循环：提前预渲染 Deck A → Deck B 并精确 Splice 进 Rust 引擎。"""
        while not self._stop_flag.is_set():
            try:
                with self.performance.collect():
                    self._tick_schedule()
                self._maybe_autofill()
            except Exception as exc:
                self._log(f"自动调度异常: {exc}", level="error")
            self._stop_flag.wait(0.35)

    def _build_autopilot_context_locked(
        self,
        *,
        anchor_override: QueueItem | None = None,
        history_cooldown: int | None = _AUTOFILL_HISTORY,
    ) -> AutopilotContext:
        """为自动续歌构造双锚点上下文：指定锚点（默认队尾）控 BPM 衔接，最近 5 首均值向量防止曲风漂移。"""
        tail_item = (
            anchor_override
            or (self.queue.upcoming[-1] if self.queue.upcoming else None)
            or self.queue.cued
            or self.queue.playing
        )
        anchor = recommend.RecommendAnchor(
            title=tail_item.title if tail_item else "",
            bpm=float(tail_item.track.grid.bpm) if (tail_item and tail_item.track) else None,
            genre=getattr(tail_item.track, "genre_label", None) if (tail_item and tail_item.track) else None,
            vibe_mode=self.queue.vibe_mode,
            exclude_chinese=self.exclude_chinese,
            genre_embedding=getattr(tail_item.track, "genre_embedding", None)
            if (tail_item and tail_item.track) else None,
            vocal_tonal=getattr(tail_item.track, "vocal_tonal", None)
            if (tail_item and tail_item.track) else None,
        )
        recent_chain = [
            it for it in (
                list(self.queue.history[-4:])
                + [self.queue.playing, self.queue.cued]
                + list(self.queue.upcoming)
            )
            if it is not None
        ]
        recent_embs = [
            getattr(it.track, "genre_embedding", None)
            for it in recent_chain[-5:]
            if it.track is not None
        ]
        centroid = compute_centroid_embedding([e for e in recent_embs if e is not None])
        seed_emb = compute_centroid_embedding(self._session_seed_embs)
        recent_artists = [recommend.parse_artist_title(it.title)[0] for it in recent_chain[-6:]]

        all_items = self._active_items_locked() + self.queue.recent_history(history_cooldown)
        return AutopilotContext(
            anchor=anchor,
            session_centroid_emb=centroid,
            session_seed_emb=seed_emb,
            recent_artists=[a for a in recent_artists if a],
            exclude_titles={it.title for it in all_items},
            exclude_paths={str(it.path) for it in all_items},
            exclude_audio=self.queue.audio_profiles(history_limit=history_cooldown),
        )

    @staticmethod
    def _queue_item_as_indexed(it: QueueItem) -> IndexedTrack:
        art, song = recommend.parse_artist_title(it.title)
        t = it.track
        return IndexedTrack(
            path=str(it.path),
            library_id="",
            title=it.title,
            artist=art,
            song=song or it.title,
            norm_key=recommend.normalize_song_key(it.title),
            song_key="",
            duration_sec=None,
            bpm=float(t.grid.bpm) if (t and getattr(t, "grid", None)) else None,
            genre_label=getattr(t, "genre_label", None) if t else None,
            energy=float(it.clip.energy) if it.clip else None,
            clap_emb=getattr(t, "genre_embedding", None) if t else None,
            tier=2,
            vocal_tonal=getattr(t, "vocal_tonal", None) if t else None,
            bpm_conf=float(getattr(t.grid, "confidence", 0.8)) if (t and getattr(t, "grid", None)) else None,
        )

    def notify_queue_context_changed(self, *, bump_epoch: bool = False) -> None:
        """用户切换情绪、置顶/插队/移除待播曲或点 👎 避开后，立即唤醒短板重评，不等 25 秒冷却。"""
        with self._lock:
            self._last_autofill_ts = 0.0
            self._last_autofill_empty_ts = 0.0
            self._last_upgrade_ts = 0.0
            self._preview_order = None
            self._asr_wake.set()
            if bump_epoch:
                self._upgrade_context_epoch += 1
                self._upgrade_attempts.clear()

    def set_vibe_mode(self, mode: str) -> str:
        """切换情绪曲线模式，立即重排待播队列并触发事件驱动短板重评。"""
        with self._lock:
            new_mode = self.queue.set_vibe_mode(mode)
            self.notify_queue_context_changed()
            return new_mode

    def pin_next_item(self, item_id: str) -> bool:
        """置顶下一首待播曲目，并立即对后续新锚点链触发短板重评。"""
        with self._lock:
            ok = self.queue.move_to_front(item_id)
            if ok:
                self.notify_queue_context_changed()
            return ok

    def remove_queue_item(self, item_id: str) -> bool:
        """移除待播或待定曲目，并立即触发缺口补歌或新前驱链短板重评。"""
        with self._lock:
            ok = self.queue.remove(item_id)
            if ok:
                self.notify_queue_context_changed()
            return ok

    def force_enqueue_parked(self, item_id: str) -> bool:
        """将待定区曲目强制加入待播队列，并立即触发短板重评。"""
        with self._lock:
            ok = self.queue.force_enqueue(item_id)
            if ok:
                self.notify_queue_context_changed()
            return ok

    def _upgrade_attempt_key_locked(
        self,
        item: QueueItem,
        prev_anchor: QueueItem | None,
        mode: str,
    ) -> tuple[str, str, str, str, int]:
        return (
            item.id,
            prev_anchor.id if prev_anchor is not None else "",
            self.queue.vibe_mode,
            mode,
            self._upgrade_context_epoch,
        )

    def _exhausted_upgrade_ids_locked(self, mode: str) -> set[str]:
        """返回在当前 `(曲目, 前驱锚点, 情绪模式, 续歌模式, 上下文代数)` 下已用完换血预算的曲目 ID。"""
        max_attempts = (
            _UPGRADE_MAX_ATTEMPTS_LOCAL if mode == "local" else _UPGRADE_MAX_ATTEMPTS_ONLINE
        )
        anchor = self.queue.cued if (self.queue.cued and self.queue.cued.track) else self.queue.playing
        exhausted: set[str] = set()
        for idx, it in enumerate(self.queue.upcoming):
            prev = anchor if idx == 0 else self.queue.upcoming[idx - 1]
            key = self._upgrade_attempt_key_locked(it, prev, mode)
            if self._upgrade_attempts.get(key, 0) >= max_attempts:
                exhausted.add(it.id)
        return exhausted

    def _autofill_depth_locked(self) -> int:
        # Deck B 已经锁定，不占待播名额。分析刚完成的曲目不能在两个区里算两次。
        return len(self.queue.upcoming) + len(self._analysis_items_locked())

    def _enqueue_autofill(
        self, picks: list[AutopilotPick], mode: str, *, tier: str = "", history_cooldown: int = _AUTOFILL_HISTORY,
    ) -> int:
        if not picks:
            return 0
        paths = self._filter_paths([p.path for p in picks])
        with self._lock:
            # 试音期间可能有手动点歌、模式切换或 Deck B 锁定，按提交时的实际缺口补。
            depth = self._autofill_depth_locked()
            if self.auto_fill_mode != mode or depth >= _AUTOFILL_TARGET:
                return 0
            # 紧急续播期间如果已有新的接班曲，就不再缩短冷却窗或放宽速度与曲风限制。
            if tier in ("recycle_history", "relax_all", "recycle_history_relaxed") and (depth or self.queue.cued):
                return 0
            added = self._queue_filtered(
                paths[:_AUTOFILL_TARGET - depth], auto_added=True, history_cooldown=history_cooldown,
            )
        added_paths = {it["path"] for it in added}
        for p in picks:
            if str(p.path.resolve()) in added_paths:
                tag = _RESCUE_LABELS.get(tier, "🌐 在线优选" if p.source == "online" else "⚡ 自动续歌")
                self._log(f"{tag}：{p.title}（{p.reason}）")
        return len(added)

    def _rescue_autofill(self, ctx: AutopilotContext, mode: str, *, want: int, local_only: bool) -> int:
        """优先只放宽开场风格。常规来源都落空且没有接班曲时才启用原有的紧急保底。"""
        recycled_ctx = None
        cooldown = _AUTOFILL_HISTORY
        with self._lock:
            # 在线试音可能跨过一次交接，重新确认 Deck B 和待播，而非沿用选歌前的状态。
            depth = self._autofill_depth_locked()
            if self.auto_fill_mode != mode or depth >= _AUTOFILL_TARGET:
                return 0
            urgent = not local_only and self.queue.cued is None and depth == 0
            if urgent and self.queue.history:
                cooldown = _history_recycle_cooldown(len(self.queue.history))
                recycled_ctx = self._build_autopilot_context_locked(history_cooldown=cooldown)
        extra, tier = self.autopilot.pick_rescue(
            ctx, "local" if local_only else mode, want=want,
            recycled_ctx=recycled_ctx, allow_relax_gates=urgent,
        )
        if not tier.startswith("recycle_history"):
            cooldown = _AUTOFILL_HISTORY
        return self._enqueue_autofill(extra, mode, tier=tier, history_cooldown=cooldown)

    def _maybe_autofill(self) -> None:
        """不足两首时优先补足本地储备，平时按两首一批混排，满四首后才尝试替换短板。"""
        mode = self.auto_fill_mode
        if mode == "off":
            return
        now = time.time()
        with self._lock:
            if (
                self._autofill_in_flight
                or self.deck_a is None
                or len(self._analyze_queue) > 0
                or (now - self._last_autofill_ts) < 6.0
            ):
                return
            if not self.queue.cued and not self.queue.upcoming and self._analyzing_active:
                return
            depth = self._autofill_depth_locked()
            low = depth < _AUTOFILL_LOW
            if not low and (now - self._last_autofill_empty_ts) < 25.0:
                return
            deficit = _AUTOFILL_TARGET - depth

            upgrade_target: tuple[QueueItem, QueueItem | None, float] | None = None
            if deficit <= 0:
                if self._analyzing_active or (now - self._last_upgrade_ts) < 25.0:
                    return
                exhausted_ids = self._exhausted_upgrade_ids_locked(mode)
                upgrade_target = self.queue.weakest_replaceable_upcoming(
                    min_cost=7.5,
                    exclude_ids=exhausted_ids,
                )
                if upgrade_target is None:
                    return
                worst_item, prev_anchor, _ = upgrade_target
                upgrade_key = self._upgrade_attempt_key_locked(worst_item, prev_anchor, mode)
                self._upgrade_attempts[upgrade_key] = self._upgrade_attempts.get(upgrade_key, 0) + 1
                live_ids = {u.id for u in self.queue.upcoming}
                if len(self._upgrade_attempts) > len(live_ids) + 8:
                    self._upgrade_attempts = {
                        k: v for k, v in self._upgrade_attempts.items() if k[0] in live_ids
                    }
                self._last_upgrade_ts = now
                ctx = self._build_autopilot_context_locked(anchor_override=prev_anchor)
                worst_ok, worst_score, _ = audition_track(
                    self._queue_item_as_indexed(worst_item), ctx, already_queued=True,
                )
            else:
                want = deficit if low else min(2, deficit)
                ctx = self._build_autopilot_context_locked()
            self._autofill_in_flight = True
            self._last_autofill_ts = now

        def _worker() -> None:
            try:
                if upgrade_target is not None:
                    picks = self.autopilot.pick_batch(ctx, mode, want=1)
                    if not picks or self.auto_fill_mode != mode:
                        return
                    worst_item = upgrade_target[0]
                    cand = picks[0]
                    # 严格择优门槛：只有新候选显著优于原短板曲（或原短板已不满足新情绪/门禁）才触发换血
                    if worst_ok and cand.score > worst_score - 0.04:
                        return
                    if not self.enqueue_paths([cand.path], auto_added=True, replaces_id=worst_item.id):
                        return
                    self._log(
                        f"✨ 发现更搭替代曲：{cand.title}（{cand.reason}），分析完成后将自动替换「{worst_item.title}」"
                    )
                    return

                # 混排的常规批次会等待整轮在线试音。缺歌时先把能接的本地曲交给分析线程，
                # 下一轮恢复正常混排。若本地一首也没有，仍在本轮尝试在线。
                sources = ("local", mode) if low and mode == "hybrid" else (mode,)
                for source in sources:
                    picks = [p for p in self.autopilot.pick_batch(ctx, source, want=want) if p.path.is_file()]
                    if self.auto_fill_mode != mode:
                        return
                    added = self._enqueue_autofill(picks, mode)
                    if low and len(picks) < want:
                        # 严格匹配只找到一部分时，按同一批的排除项补齐，不让两轮拿到同一录音。
                        added += self._rescue_autofill(
                            ctx.after_picks(picks), mode, want=want - len(picks),
                            local_only=bool(picks) or source != mode,
                        )
                    if added or self.auto_fill_mode != mode:
                        return

                now_empty = time.time()
                with self._lock:
                    self._last_autofill_empty_ts = now_empty
                    if (not self.queue.cued and not self._autofill_depth_locked()
                            and now_empty - self._last_autofill_empty_log_ts >= 60.0):
                        self._last_autofill_empty_log_ts = now_empty
                        self._log(
                            "自动续歌暂未找到可接曲目（曲库已播完或暂无可用音源），可手动点播新歌或添加曲库",
                            level="warn",
                        )
            except Exception as exc:
                self._log(f"自动续歌异常：{exc}", level="warn")
            finally:
                with self._lock:
                    self._autofill_in_flight = False
                    self._autopilot_status = ""

        threading.Thread(target=_worker, daemon=True, name="dj-autopilot").start()

    def _advance_deck_locked(self, next_state: DeckRenderState) -> None:
        """把 Deck B 晋升为 Deck A，并立即释放已播完旧曲目的 PCM 与波形缓存。"""
        self.deck_a = next_state
        _, retired_id = self.queue.advance_to_cued()
        if retired_id is not None:
            self._waveforms.pop(retired_id, None)
        self.pending_handoff = None
        self.pending_deck_b = None
        self._asr_wake.set()

    def _commit_handoff(
        self,
        a_state: DeckRenderState,
        nxt: QueueItem,
        chunk: HandoffChunk,
        cur_sec: float,
        *,
        replace_pending: bool = False,
        critic_meta: dict[str, Any] | None = None,
    ) -> None:
        """在 `_render_lock` 保护下将交接 PCM 送入音频引擎（不持 UI 主锁 `self._lock`），再瞬间更新状态。"""
        splice_sample = int(round(chunk.replace_from_mix_sec * self.sr))
        combined = np.vstack([chunk.ramp_pcm, chunk.crossfade_pcm, chunk.b_body_pcm])
        with self.performance.collect(), measure('send_pcm'):
            self.audio.splice(splice_sample, combined)
        self.performance.record('splice_margin', chunk.replace_from_mix_sec -
                                float(self.audio.telemetry.get('sample', 0)) / self.sr)
        self.performance.count('handoffs')
        if chunk.transition.tech in ('tail_crossfade', 'seamless_continue'):
            self.performance.count(chunk.transition.tech)
        if not self._user_paused:
            self.audio.play()

        tr = chunk.transition
        tr_dict = {
            "from": clean_name(tr.from_track),
            "to": clean_name(tr.to_track),
            "at": round(tr.at, 2),
            "ramp_start": round(tr.ramp_start or tr.at, 2),
            "crossfade_end": round(tr.crossfade_end or tr.at, 2),
            "rhythm_at": round(tr.rhythm_at, 2) if tr.rhythm_at else None,
            "tech": tr.tech,
            "bpm_from": round(tr.bpm_from, 1),
            "bpm_to": round(tr.bpm_to, 1),
            "speed_pct": round((tr.ratio - 1.0) * 100.0, 1),
            "first_line": (tr.vocal_entry or {}).get("phrase_text", ""),
            "first_word_sec": round((tr.vocal_entry or {}).get("mix_sec", 0.0), 2)
            if tr.vocal_entry and tr.vocal_entry.get("mix_sec") else None,
        }
        if critic_meta:
            tr_dict["critic_score"] = critic_meta.get("score")
            tr_dict["critic_candidates"] = critic_meta.get("candidates")
            tr_dict["critic_variant"] = critic_meta.get("variant")
            if critic_meta.get("features"):
                tr_dict["plan_features"] = critic_meta["features"]
        xf_end = tr.crossfade_end or tr.at
        with self._lock:
            if (
                replace_pending
                and self.transitions
                and self.transitions[-1].get("from") == tr_dict["from"]
                and self.transitions[-1].get("to") == tr_dict["to"]
                and float(self.transitions[-1].get("at", 0.0)) > cur_sec - 0.5
            ):
                self.transitions[-1] = tr_dict
            else:
                self.transitions.append(tr_dict)

            if len(chunk.crossfade_pcm) == 0 and cur_sec >= xf_end - 0.05:
                self._advance_deck_locked(chunk.next_state)
                self._log(f"无缝续播：{tr_dict['to']}（当前曲目已播完，直接接续下一首）")
            else:
                self.pending_handoff = chunk
                self.pending_deck_b = nxt
                critic_note = ""
                if critic_meta and critic_meta.get("score") is not None:
                    pct_sc = int(round(float(critic_meta["score"]) * 100))
                    n_cand = int(critic_meta.get("candidates") or 1)
                    critic_note = f"，AI 裁判 {n_cand} 选 1 · {pct_sc}%"
                self._log(
                    f"已锁定丝滑交接：{tr_dict['from']} → {tr_dict['to']} "
                    f"（{tr_dict['tech']}{critic_note}，{tr_dict['speed_pct']:+.1f}%，将于 {int(tr.at)//60}:{int(tr.at)%60:02d} 切入）"
                )

    def _tick_schedule(self) -> None:
        if not self._render_lock.acquire(blocking=False):
            return
        try:
            with self._lock:
                if self._closed or self.deck_a is None:
                    return
                tel = self.audio.telemetry
                playhead_sec = float(tel.get("sample", 0)) / self.sr
                total_sec = float(tel.get("total_samples", 0)) / self.sr

                # 若新音频已拼入但引擎此前在尾端自动停机且非用户暂停，立刻恢复播放
                if not self._user_paused and not tel.get("playing") and playhead_sec + 0.5 < total_sec:
                    self.audio.play()

                # 1. 若已有预渲染交接，且播放头已经越过 crossfade_end，则正式把 Deck B 晋升为 Deck A
                if self.pending_handoff is not None:
                    xf_end = self.pending_handoff.transition.crossfade_end or 0.0
                    if playhead_sec >= xf_end:
                        self._advance_deck_locked(self.pending_handoff.next_state)
                        if self.queue.playing:
                            self._log(f"交接完成，当前主播：{self.queue.playing.title}")
                    return

                # 2. 锁定下一首并预渲染交接。
                if self.queue.cued is None and not self.queue.upcoming:
                    return
                if self.queue.cued is None:
                    if playhead_sec < handoff_lock_at(self.deck_a):
                        # 播放位置不参与排序。同一批曲目排到顺序稳定后，无需每 350ms 在主锁内重算。
                        # 用排序前的顺序做键，顺序有变时下一轮仍会继续检查。锁歌前始终最终重排。
                        key = (self.queue.playing.id if self.queue.playing else None,
                               self.queue.vibe_mode, self.queue.pinned_next_id,
                               tuple(it.id for it in self.queue.upcoming))
                        if key != self._preview_order:
                            self.queue.reorder_upcoming()
                            self._preview_order = key
                        return
                    self.queue.reorder_upcoming()
                nxt = self.queue.cue_next()
                if nxt is None or nxt.track is None or nxt.clip is None:
                    return
                a_state = self.deck_a

        finally:
            self._render_lock.release()

        # 等待转写也不能错过最后的稳定窗口，已锁歌的后续轮询同样要检查。
        deck_a_end_mix = a_state.mix_body_start_sec + len(a_state.audio) / self.sr
        last_ramp = a_state.last_stable_ramp_mix_sec
        deadline = deck_a_end_mix if last_ramp is None else min(deck_a_end_mix, last_ramp)
        use_asr = self._handoff_asr(a_state, nxt, deadline - playhead_sec)
        if use_asr is None or not self._render_lock.acquire(blocking=False):
            return
        try:
            # 此间手动切歌可以抢先提交。过期的自动任务不得覆盖新交接、重放或改动新队列。
            if not self._current_pair(a_state, nxt):
                return
            # 预热期间播放头可能已经前移，必须根据最新位置重算安全的退出下限。
            playhead_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            remaining_mix = deck_a_end_mix - playhead_sec
            cur_local = a_state.body_start_sec + max(0.0, playhead_sec - a_state.mix_body_start_sec)
            safe_floor = max(a_state.a_floor, cur_local + 4.5)

            def _plan_and_render(floor_sec: float) -> tuple[HandoffChunk, dict[str, Any] | None]:
                with asr_phrase_scope(use_asr):
                    b_gain_db = float(20.0 * np.log10(max(nxt.gain, 1e-12)))
                    recent = [t["tech"] for t in self.transitions[-2:]]
                    rl_variant = "baseline"
                    if self.rl_policy is not None and self.rl_policy.trained and bool(self.rl_policy.meta.get("live_deploy_ready", False)):
                        from autodj.rl.env import apply_action_and_plan, extract_pair_state
                        s_vec = extract_pair_state(a_state.track, nxt.track, a_state.clip, nxt.clip)
                        act, _ = self.rl_policy.select_action(s_vec, greedy=True)
                        rl_variant = f"rl:{act.name}"
                        base_plan = apply_action_and_plan(
                            act, a_state.track, nxt.track, a_state.clip, nxt.clip,
                            a_state.gain_db, b_gain_db, floor_sec,
                            a_state.balance, nxt.balance, recent=recent,
                        )
                    else:
                        base_plan = plan_transition(
                            a_state.track, nxt.track, a_state.clip, nxt.clip,
                            a_state.gain_db, b_gain_db, floor_sec,
                            a_state.balance, nxt.balance, recent=recent,
                        )
                    rendered = render_handoff_segment(
                        a_state, nxt.track, nxt.path, nxt.clip,
                        nxt.gain, nxt.balance, base_plan,
                        playhead_sec=float(self.audio.telemetry.get("sample", 0)) / self.sr,
                    )
                    meta: dict[str, Any] | None = None
                    try:
                        # 句界可能在合成后才通过电平检查。评分和反馈要对应实际播放的那版。
                        tr = rendered.transition
                        played = dict(base_plan, vocal_exit=tr.vocal_exit, vocal_entry=tr.vocal_entry,
                                      a_vocal_end_sec=tr.a_vocal_end_sec, b_vocal_start_sec=tr.b_vocal_start_sec,
                                      b_vocal_pickup_sec=tr.b_vocal_pickup_sec)
                        feat = extract_plan_features(
                            a_state.track, nxt.track, played,
                            a_state.gain_db, b_gain_db, a_state.balance, nxt.balance,
                        )
                        sc, _, _ = self.critic.score_features(feat)
                        meta = {
                            "score": round(sc, 4),
                            "candidates": 1,
                            "variant": rl_variant,
                            "features": feat,
                        }
                    except Exception:
                        meta = None
                    return rendered, meta

            self._rendering_handoff = True
            critic_meta: dict[str, Any] | None = None
            try:
                chunk: HandoffChunk | None = None
                if remaining_mix < 2.0:
                    chunk = render_short_handoff(
                        a_state, nxt.track, nxt.path, nxt.clip,
                        nxt.gain, nxt.balance, playhead_sec,
                    )
                else:
                    try:
                        chunk, critic_meta = _plan_and_render(safe_floor)
                    except Exception as exc:
                        if remaining_mix < 25.0 or isinstance(exc, UnstableExitError):
                            if isinstance(exc, UnstableExitError):
                                self._log(f"当前曲目尾段节拍不稳，保留下一首并采用短过渡：{nxt.title}")
                            cur_now = float(self.audio.telemetry.get("sample", 0)) / self.sr
                            chunk = render_short_handoff(
                                a_state, nxt.track, nxt.path, nxt.clip,
                                nxt.gain, nxt.balance, cur_now,
                            )
                        else:
                            with self._lock:
                                if self.queue.cued is nxt:
                                    self.queue.cued = None
                                    nxt.status = TrackStatus.PARKED
                                    nxt.park_reason = f"无法生成稳定交接：{exc}"
                                    self.queue.parked.append(nxt)
                                self._log(f"跳过不可衔接曲目 {nxt.title}: {exc}", level="warn")
                            return

                # 若首次渲染落点略晚于当前播放头但 Deck A 仍有充裕余量（≥22s），
                # 立刻用已热缓存重算 1 次最新 safe_floor（~1.5s），绝不轻率退化为 tail_crossfade。
                cur_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
                if (
                    self.deck_a is a_state
                    and len(chunk.ramp_pcm) + len(chunk.crossfade_pcm) > 0
                    and cur_sec >= chunk.replace_from_mix_sec - 0.3
                    and (deck_a_end_mix - cur_sec) >= 22.0
                ):
                    try:
                        fresh_local = a_state.body_start_sec + max(0.0, cur_sec - a_state.mix_body_start_sec)
                        chunk2, meta2 = _plan_and_render(max(a_state.a_floor, fresh_local + 5.0))
                        cur_sec2 = float(self.audio.telemetry.get("sample", 0)) / self.sr
                        if cur_sec2 < chunk2.replace_from_mix_sec - 0.3:
                            chunk, critic_meta = chunk2, meta2
                    except Exception:
                        pass
            finally:
                self._rendering_handoff = False
                self._asr_wake.set()

            cur_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            if self._closed or self.deck_a is not a_state:
                return
            if cur_sec < chunk.replace_from_mix_sec - 0.3 or (
                len(chunk.ramp_pcm) == 0 and len(chunk.crossfade_pcm) == 0
            ):
                self._commit_handoff(a_state, nxt, chunk, cur_sec, critic_meta=critic_meta)
                return

            fallback = render_short_handoff(
                a_state, nxt.track, nxt.path, nxt.clip,
                nxt.gain, nxt.balance, cur_sec,
            )
            cur_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            if self._closed or self.deck_a is not a_state:
                return
            if len(fallback.crossfade_pcm) > 0 and cur_sec >= fallback.replace_from_mix_sec - 0.1:
                fallback = render_short_handoff(
                    a_state, nxt.track, nxt.path, nxt.clip,
                    nxt.gain, nxt.balance, max(cur_sec, deck_a_end_mix),
                )
            self._commit_handoff(a_state, nxt, fallback, cur_sec)
        finally:
            self._render_lock.release()

    def mix_now(self) -> dict:
        """一键智能提前切歌：锁外规划与渲染，失败自动优雅降级，并原子替换未播到的旧交接。"""
        with self.performance.collect(), measure('mix_now'), self._render_lock:
            with self._lock:
                if self._closed or self.deck_a is None:
                    raise ValueError("当前没有正在播放的曲目")
                playhead_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
                a_state = self.deck_a
                cur_local = a_state.body_start_sec + max(0.0, playhead_sec - a_state.mix_body_start_sec)
                had_pending = self.pending_handoff is not None
                if self.pending_handoff is not None:
                    if playhead_sec >= self.pending_handoff.replace_from_mix_sec - 8.0:
                        return {"status": "already_mixing", "at": self.pending_handoff.transition.at}
                target = self.queue.cued or self.queue.cue_next()
                if target is None or target.track is None or target.clip is None:
                    raise ValueError("队列中没有可切入的下一首曲目")
                recent = [t["tech"] for t in self.transitions[-2:]]

            # 所有耗时规划与分轨渲染全部在 self._lock 之外执行，异常时平滑降级为短淡入淡出
            chunk: HandoffChunk | None = None
            self._rendering_handoff = True
            try:
                use_asr = _phrases_ready(a_state.track) and _phrases_ready(target.track)
                try:
                    with asr_phrase_scope(use_asr):
                        res = self.queue.plan_mix_now(cur_local, a_state.a_floor, recent_techs=recent)
                        if res is not None:
                            target, plan = res
                            cand = render_handoff_segment(
                                a_state, target.track, target.path, target.clip,
                                target.gain, target.balance, plan,
                                playhead_sec=float(self.audio.telemetry.get("sample", 0)) / self.sr,
                            )
                            cur_after = float(self.audio.telemetry.get("sample", 0)) / self.sr
                            if cur_after < cand.replace_from_mix_sec - 0.3:
                                chunk = cand
                except Exception:
                    chunk = None

                if chunk is None:
                    cur_after = float(self.audio.telemetry.get("sample", 0)) / self.sr
                    chunk = render_short_handoff(
                        a_state, target.track, target.path, target.clip,
                        target.gain, target.balance, cur_after,
                    )
            finally:
                self._rendering_handoff = False
                self._asr_wake.set()

            if self._closed or self.deck_a is not a_state:
                return {"status": "already_advanced"}
            cur_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            self._commit_handoff(
                a_state, target, chunk, cur_sec, replace_pending=had_pending
            )
            tr = chunk.transition
            return {"status": "scheduled", "at": round(tr.at, 2), "to": target.title}

    def record_feedback(self, from_track: str, to_track: str, liked: bool) -> None:
        """把用户在 DJ 台上点的 👍/👎 连同本次实际衔接特征原子写盘，并立即增量更新 AI 裁判模型。"""
        vote = "up" if liked else "down"
        plan_features: dict[str, float] | None = None
        with self._lock:
            for tr in reversed(self.transitions):
                if tr.get("from") == from_track and tr.get("to") == to_track:
                    tr["feedback"] = vote
                    if plan_features is None and isinstance(tr.get("plan_features"), dict):
                        plan_features = dict(tr["plan_features"])

        with self._feedback_lock:
            FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
            data = json.loads(FEEDBACK.read_text(encoding="utf-8")) if FEEDBACK.exists() else {"sessions": []}
            obs: dict[str, Any] = {
                "from": from_track,
                "to": to_track,
                "comment": "live_dj_thumbs_up" if liked else "live_dj_thumbs_down",
                "issues": [] if liked else ["pair_mismatch"],
                **({"verdict": "accepted"} if liked else {}),
            }
            if plan_features:
                obs["plan_features"] = plan_features
            data["sessions"].append({
                "baseline": "live_dj_console",
                "date": time.strftime("%Y-%m-%d"),
                "observations": [obs],
            })
            tmp = FEEDBACK.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(FEEDBACK)
            rejected_pairs.cache_clear()
            accepted_pairs.cache_clear()
            # 毫秒级在线 RLHF 增量更新 AI 裁判（仅在真实默认反馈文件或带特征时重训）
            if plan_features:
                try:
                    self.critic.fit_from_feedback_file(FEEDBACK, save=True)
                except Exception:
                    pass

        if not liked:
            with self._lock:
                self.queue.reorder_upcoming()
            self.notify_queue_context_changed(bump_epoch=True)

        self._log(f"已记录偏好：{'👍 认可' if liked else '👎 避开'} {from_track} → {to_track}")

    def state_snapshot(self) -> dict[str, Any]:
        # 锁外读取曲库索引进度，避免主锁嵌套曲库 SQLite 锁
        lib_indexer = self.library.indexer_status()
        with self._lock:
            tel = dict(self.audio.telemetry)
            playhead_sec = float(tel.get("sample", 0)) / self.sr
            q_snap = self.queue.snapshot()
            analyzing = self._analysis_items_locked()
            playing_id = q_snap["playing"]["id"] if q_snap["playing"] else None
            cued_id = q_snap["cued"]["id"] if q_snap["cued"] else None

            deck_a_info = None
            if self.deck_a is not None and q_snap["playing"]:
                local_sec = self.deck_a.body_start_sec + max(0.0, playhead_sec - self.deck_a.mix_body_start_sec)
                clip = self.deck_a.clip
                progress = float(np.clip((local_sec - clip.start) / max(clip.duration, 1e-3), 0.0, 1.0))
                mix_zone = None
                if self.pending_handoff is not None:
                    tr_a = self.pending_handoff.transition
                    if tr_a.a_window and len(tr_a.a_window) == 2:
                        z0 = float(np.clip((tr_a.a_window[0] - clip.start) / max(clip.duration, 1e-3), 0.0, 1.0))
                        z1 = float(np.clip((tr_a.a_window[1] - clip.start) / max(clip.duration, 1e-3), z0, 1.0))
                        if z1 > z0 + 0.005:
                            mix_zone = [round(z0, 4), round(z1, 4)]
                deck_a_info = {
                    **q_snap["playing"],
                    "local_sec": round(local_sec, 2),
                    "progress": round(progress, 4),
                    "mix_zone": mix_zone,
                    "waveform": self._waveforms.get(playing_id, []),
                }

            deck_b_info = None
            upcoming_tr = None
            b_progress = 0.0
            b_local_sec: float | None = None
            b_mixing = False
            if self.pending_handoff is not None:
                tr = self.pending_handoff.transition
                b_clip = self.pending_handoff.next_state.clip
                b_start = float(tr.b_window[0]) if tr.b_window else float(b_clip.start)
                b_pickup = float(tr.b_vocal_pickup_sec or 0.0)
                b_enter_mix = float(tr.at) + max(0.0, float(tr.b_delay_sec or 0.0) - b_pickup)
                if playhead_sec >= float(tr.at):
                    b_mixing = True
                if playhead_sec >= b_enter_mix:
                    b_local_sec = max(float(b_clip.start), b_start - b_pickup) + (playhead_sec - b_enter_mix)
                    b_progress = float(np.clip(
                        (b_local_sec - b_clip.start) / max(b_clip.duration, 1e-3), 0.0, 1.0
                    ))
                upcoming_tr = {
                    "from": clean_name(tr.from_track),
                    "to": clean_name(tr.to_track),
                    "ramp_start": round(tr.ramp_start or tr.at, 2),
                    "at": round(tr.at, 2),
                    "crossfade_end": round(tr.crossfade_end or tr.at, 2),
                    "rhythm_at": round(tr.rhythm_at, 2) if tr.rhythm_at else None,
                    "countdown_sec": round(max(0.0, tr.at - playhead_sec), 1),
                    "tech": tr.tech,
                    "speed_pct": round((tr.ratio - 1.0) * 100.0, 1),
                    "first_line": (tr.vocal_entry or {}).get("phrase_text", ""),
                }
            if q_snap["cued"]:
                deck_b_info = {
                    **q_snap["cued"],
                    "local_sec": round(b_local_sec, 2) if b_local_sec is not None else None,
                    "progress": round(b_progress, 4),
                    "mixing": b_mixing,
                    "preview": False,
                    "waveform": self._waveforms.get(cued_id, []),
                }
            elif q_snap["upcoming"]:
                top = q_snap["upcoming"][0]
                deck_b_info = {
                    **top,
                    "local_sec": None,
                    "progress": 0.0,
                    "mixing": False,
                    "preview": True,
                    "waveform": self._waveforms.get(top["id"], []),
                }

            return {
                "telemetry": tel,
                "playhead_sec": round(playhead_sec, 2),
                "vibe_mode": q_snap["vibe_mode"],
                "auto_fill": self.auto_fill,
                "auto_fill_mode": self.auto_fill_mode,
                "exclude_chinese": self.exclude_chinese,
                "autopilot_status": self._autopilot_status,
                "library_indexer": lib_indexer,
                "critic": self.critic.status(),
                "deck_a": deck_a_info,
                "deck_b": deck_b_info,
                "upcoming_transition": upcoming_tr,
                "upcoming": q_snap["upcoming"],
                "parked": q_snap["parked"],
                "analyzing_count": len(analyzing),
                "analyzing": [{"path": str(it.path), "lx_id": it.lx_id} for it in analyzing],
                "downloading_ids": sorted(self._downloading_ids),
                "transitions": [
                    {k: v for k, v in t.items() if k != "plan_features"}
                    for t in self.transitions[-20:]
                ],
                "events": self.events[-15:],
            }

    def _build_recommend_context_locked(self) -> AutopilotContext:
        # 面板推荐仍按全场排除，只有自动续歌滚动复用历史。
        return self._build_autopilot_context_locked(
            anchor_override=self.queue.playing or self.queue.cued, history_cooldown=None,
        )

    def _recommend_context(self) -> AutopilotContext:
        # 等待时释放主锁，音量、暂停和状态推送不受开场曲分析影响。
        with self._analyze_cond:
            self._analyze_cond.wait_for(lambda: self._closed or self.queue.playing is None
                                        or self._analyzing_item is not self.queue.playing)
            return self._build_recommend_context_locked()

    def play_smart_from_library(
        self,
        lib_id: str,
        *,
        count: int = 10,
        genre: str | None = None,
    ) -> dict[str, Any]:
        """从指定曲库智能精选一批最搭的曲目入队，避免大目录把分析队列塞爆。"""
        ctx = self._recommend_context()
        lib = self.library.get_library(lib_id)
        if lib is None:
            raise KeyError(f"曲库不存在: {lib_id}")
        picked = self.library.pick_smart_batch(
            lib_id,
            count=count,
            vibe_mode=ctx.anchor.vibe_mode,
            genre=genre,
            anchor_bpm=ctx.anchor.bpm,
            anchor_emb=ctx.anchor.genre_embedding,
            exclude_paths=ctx.exclude_paths,
            exclude_chinese=ctx.anchor.exclude_chinese,
        )
        enqueued = self.enqueue_paths(picked)
        if enqueued:
            self._log(f"智能开播：已从「{lib.name}」精选 {len(enqueued)} 首最搭曲目入队")
        return {"enqueued": enqueued, "picked_count": len(picked)}

    def enqueue_lx_async(self, track_id: str, name: str, artist: str) -> None:
        """后台从洛雪音源下载完整 320k MP3 并自动送入智能 DJ 分析与 Mix 队列。"""
        if self.exclude_chinese and language.chinese_title(name):
            raise ValueError("已开启排除中文歌，关闭后可点播此曲")
        with self._lock:
            if track_id in self._downloading_ids or any(it.lx_id == track_id for it in self._active_items_locked()):
                return
            self._downloading_ids.add(track_id)
        label = f"{artist} - {name}" if artist else name
        self._log(f"正在从洛雪音源下载：{label}…")

        def _job() -> None:
            try:
                path = lx_source.download_track(track_id, name, artist)
                try:
                    self.library.scan_library(BUILTIN_DOWNLOADS_ID)
                except Exception:
                    pass
                if self.enqueue_paths([path]):
                    self._log(f"下载完成，开始分析入队：{label}")
            except Exception as exc:
                self._log(f"在线点歌失败 {label}：{exc}", level="error")
            finally:
                with self._lock:
                    self._downloading_ids.discard(track_id)

        threading.Thread(target=_job, daemon=True, name="dj-lx-download").start()

    def recommendations(
        self,
        *,
        mode: str = "all",
        limit: int = 8,
        refresh: int = 0,
        library_id: str | None = None,
    ) -> dict[str, Any]:
        """基于当前播发曲目、BPM、CLAP 曲风与情绪模式生成推荐列表（锁外请求网络）。"""
        ctx = self._recommend_context()

        anchor = ctx.anchor
        items = recommend.recommend_tracks(
            anchor,
            mode=mode,
            exclude_titles=ctx.exclude_titles,
            exclude_paths=ctx.exclude_paths,
            exclude_audio=ctx.exclude_audio,
            limit=limit,
            refresh=refresh,
            library_manager=self.library,
            library_id=library_id or None,
        )
        artist, _ = recommend.parse_artist_title(anchor.title)
        return {
            "anchor": {
                "title": anchor.title,
                "artist": artist,
                "bpm": round(anchor.bpm, 1) if anchor.bpm else None,
                "genre": anchor.genre,
                "vibe_mode": anchor.vibe_mode,
            },
            "mode": mode,
            "items": items,
            "indexer": self.library.indexer_status(),
        }

    def search_unified(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """统一搜索：先毫秒级搜本地已挂载曲库（秒接直连），再合并去重后的在线音源结果。"""
        q = (query or "").strip()
        if not q:
            return []
        local_hits = self.library.search_tracks(q, limit=min(6, limit), exclude_chinese=self.exclude_chinese)
        seen_keys = {it.get("norm_key") for it in local_hits if it.get("norm_key")}
        results: list[dict[str, Any]] = [
            {k: v for k, v in it.items() if k != "norm_key"}
            for it in local_hits
        ]
        online_need = max(0, limit - len(results))
        if online_need > 0:
            try:
                online_hits = self.search_online(q, limit=online_need + 4)
            except Exception:
                online_hits = []
            for s in online_hits:
                k = recommend.normalize_song_key(str(s.get("name") or ""), str(s.get("artist_text") or ""))
                if k and k in seen_keys:
                    continue
                if k:
                    seen_keys.add(k)
                results.append({
                    "kind": "online",
                    "id": s["id"],
                    "name": s["name"],
                    "artist_text": s.get("artist_text") or "",
                    "duration_sec": s.get("duration_sec"),
                    "reason": "在线 320k",
                })
                if len(results) >= limit:
                    break
        return results

    def search_online(self, query: str, *, limit: int) -> list[dict]:
        hits = lx_source.search_tracks(query, limit=limit)
        if self.exclude_chinese:
            hits = [s for s in hits if not language.chinese_title(s.get("name") or "")]
        return hits

    def close(self) -> None:
        with self._analyze_cond:
            self._closed = True
            self._stop_flag.set()
            self._asr_wake.set()
            self._analyze_cond.notify_all()
        self.library.close()
        self.audio.close()
