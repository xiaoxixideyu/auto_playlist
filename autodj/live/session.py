"""边播边算的实时智能 DJ 会话调度器（LiveDJSession）。

负责把「异步后台分析 → 滚动曲风排歌 → 增量逐段渲染 → 实时流式真峰值母带」串成一个
可持续运行、随时可拖歌、随时可 Mix Now 的统一控制器，同时提供离线流式回放验证接口。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from typing import Callable

import numpy as np
import pyloudnorm

from autodj import io
from autodj.live.levels import LIVE_TARGET_LUFS, StreamingTruePeakLimiter
from autodj.live.queue import LiveQueue, QueueItem, TrackStatus
from autodj.live.renderer import (
    DeckRenderState,
    HandoffChunk,
    render_first_deck,
    render_handoff_segment,
)
from autodj.phrases import asr_phrase_scope
from autodj.pipeline import analyze_track
from autodj.render import _fade_out_tail, plan_transition
from autodj.types import Transition


class LiveDJSession:
    """智能 DJ 台主控会话。可驱动实时音频引擎（Rust/WebAudio）或流式写出验证文件。"""

    def __init__(self, *, sr: int = io.SAMPLE_RATE,
                 clip_target_sec: float = 115.0,
                 enable_genre_gate: bool = True,
                 enable_asr_phrases: bool = True,
                 on_event: Callable[[dict], None] | None = None):
        self.sr = int(sr)
        self.enable_asr_phrases = bool(enable_asr_phrases)
        self.queue = LiveQueue(clip_target_sec=clip_target_sec,
                               enable_genre_gate=enable_genre_gate)
        self.limiter = StreamingTruePeakLimiter(sr=self.sr)
        self.deck_state: DeckRenderState | None = None
        self.transitions: list[Transition] = []
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="autodj-analyze")
        self._on_event = on_event
        self._meter = pyloudnorm.Meter(self.sr)

    def _emit(self, kind: str, payload: dict) -> None:
        if self._on_event is not None:
            self._on_event({"type": kind, "ts": time.time(), **payload})

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def ingest_sync(self, paths: list[Path]) -> list[QueueItem]:
        """同步分析并按顺序入队一批歌曲（便于脚本、单元测试和确定性流式渲染验证）。"""
        items: list[QueueItem] = []
        with asr_phrase_scope(self.enable_asr_phrases):
            for idx, p in enumerate(paths):
                item = self.queue.add_pending(p)
                try:
                    track = analyze_track(p, self.sr, self._meter)
                    with self._lock:
                        self.queue.register_analyzed(item, track, is_first=(self.queue.playing is None))
                        if self.deck_state is None and self.queue.playing is item:
                            self.deck_state = render_first_deck(
                                item.track, item.path, item.clip, item.gain, item.balance
                            )
                    self._emit("track_ready", {"item": item.to_dict(), "queue": self.queue.snapshot()})
                except Exception as exc:
                    item.status = TrackStatus.ERROR
                    item.error = str(exc)
                    self._emit("track_error", {"item": item.to_dict()})
                items.append(item)
        return items

    def enqueue_async(self, paths: list[Path]) -> list[QueueItem]:
        """实时拖歌接口：立即返回占位条目，在后台线程异步完成分析与动态插入队列。"""
        items = [self.queue.add_pending(p) for p in paths]

        def _worker(item: QueueItem) -> None:
            meter = pyloudnorm.Meter(self.sr)
            try:
                with asr_phrase_scope(self.enable_asr_phrases):
                    track = analyze_track(item.path, self.sr, meter)
                    with self._lock:
                        self.queue.register_analyzed(item, track, is_first=(self.queue.playing is None))
                        if self.deck_state is None and self.queue.playing is item:
                            self.deck_state = render_first_deck(
                                item.track, item.path, item.clip, item.gain, item.balance
                            )
                self._emit("track_ready", {"item": item.to_dict(), "queue": self.queue.snapshot()})
            except Exception as exc:
                item.status = TrackStatus.ERROR
                item.error = str(exc)
                self._emit("track_error", {"item": item.to_dict()})

        for it in items:
            self._pool.submit(_worker, it)
        return items

    def prepare_next_handoff(self) -> HandoffChunk | None:
        """为当前 Deck A → 下一首 Deck B 规划并增量渲染完整交接块。"""
        with self._lock, asr_phrase_scope(self.enable_asr_phrases):
            if self.deck_state is None:
                return None
            nxt = self.queue.cue_next()
            if nxt is None or nxt.track is None or nxt.clip is None:
                return None
            a_state = self.deck_state
            b_gain_db = float(20.0 * np.log10(max(nxt.gain, 1e-12)))
            recent = [t.tech for t in self.transitions[-2:]]
            plan = plan_transition(
                a_state.track, nxt.track, a_state.clip, nxt.clip,
                a_state.gain_db, b_gain_db, a_state.a_floor,
                a_state.balance, nxt.balance, recent=recent,
            )
            chunk = render_handoff_segment(
                a_state, nxt.track, nxt.path, nxt.clip,
                nxt.gain, nxt.balance, plan,
            )
            self.transitions.append(chunk.transition)
            self.deck_state = chunk.next_state
            self.queue.advance_to_cued()
            self._emit("handoff_ready", {
                "from": a_state.track.name,
                "to": nxt.track.name,
                "at": chunk.transition.at,
                "tech": chunk.transition.tech,
                "queue": self.queue.snapshot(),
            })
            return chunk

    def render_streaming_mix(self, chunk_frames: int = 16384) -> tuple[np.ndarray, list[Transition]]:
        """以纯流式增量方式（逐首渲染 + 实时分块限幅器）产出完整混音，用于验证零倒退。"""
        if self.deck_state is None:
            return np.zeros((0, 2), dtype=np.float32), []
        self.limiter.reset()
        pieces: list[np.ndarray] = []

        def _push_pcm(buf: np.ndarray) -> None:
            for start in range(0, len(buf), chunk_frames):
                pieces.append(self.limiter.process(buf[start:start + chunk_frames]))

        cur_deck = self.deck_state
        while True:
            handoff = self.prepare_next_handoff()
            if handoff is None:
                # 最后一首：加自然指数尾淡出，并把剩余延迟线刷出
                tail = _fade_out_tail(cur_deck.audio.copy(), self.sr, cur_deck.track)
                _push_pcm(tail)
                pieces.append(self.limiter.flush())
                break
            # 先输出 Deck A 在 ramp_at 之前的原速主体，再紧接 ramp + crossfade
            head = cur_deck.audio[:handoff.replace_from_deck_frame]
            if len(head):
                _push_pcm(head)
            _push_pcm(handoff.ramp_pcm)
            _push_pcm(handoff.crossfade_pcm)
            cur_deck = handoff.next_state

        out = np.vstack(pieces) if pieces else np.zeros((0, 2), dtype=np.float32)
        return out.astype(np.float32), list(self.transitions)
