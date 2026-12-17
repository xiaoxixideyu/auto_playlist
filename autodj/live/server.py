"""实时智能 DJ 台本地后端服务（FastAPI + WebSocket + Rust 实时音频引擎驱动）。

运行方式：
  .venv/bin/python -m autodj.live.server --port 8765

打开浏览器访问 http://127.0.0.1:8765 即可：
  - 拖入本地 MP3/WAV/FLAC（或一键导入已有曲库目录）；
  - 实时经由 Rust CoreAudio 引擎零卡顿发声连续自动 Mix；
  - 实时查看双 Deck 波形、曲风标签、BPM、即将到来的过渡时间与首句歌词；
  - 一键 Mix Now（智能提前切歌）、强行加入曲风待定曲、👍/👎 实时反馈记录。
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
import pyloudnorm
import uvicorn

from autodj import io
from autodj.live import lx_source, recommend
from autodj.live.audio_bridge import RustAudioBridge, SoftClockBridge, default_engine_binary
from autodj.live.queue import LiveQueue, QueueItem, TrackStatus
from autodj.live.renderer import (
    DeckRenderState,
    HandoffChunk,
    render_first_deck,
    render_handoff_segment,
    render_short_handoff,
)
from autodj.phrases import asr_phrase_scope
from autodj.pipeline import analyze_track
from autodj.preferences import FEEDBACK, clean_name
from autodj.render import plan_transition

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = ROOT / ".cache/live_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _waveform_peaks(track, clip, bins: int = 160) -> list[dict]:
    """生成轻量四轨能量缩略波形供前端 60fps Canvas 渲染。"""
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
    mono = seg.mean(axis=1)
    edges = np.linspace(0, len(mono), bins + 1, dtype=int)
    peaks = [float(np.sqrt(np.mean(mono[a:b] ** 2))) for a, b in zip(edges[:-1], edges[1:])]
    mx = max(max(peaks), 1e-6)
    times = np.linspace(clip.start, clip.end, bins)
    out = []
    for k, (pk, t) in enumerate(zip(peaks, times)):
        voc = 0.0
        if c is not None and len(c.bars):
            bi = int(np.clip(np.searchsorted(c.bars, t) - 1, 0, len(c.bars) - 1))
            voc = float(c.vocal[bi])
        out.append({"a": round(pk / mx, 3), "v": round(voc, 2)})
    return out


class LiveDJController:
    """把 LiveQueue + 后台并发分析 + 自动提前交接渲染 + Rust 实时音频引擎粘合在一起。"""

    def __init__(self, *, sr: int = io.SAMPLE_RATE, use_rust_engine: bool = True):
        self.sr = int(sr)
        self.queue = LiveQueue(clip_target_sec=110.0, enable_genre_gate=True)
        self._lock = threading.RLock()
        self.deck_a: DeckRenderState | None = None
        self.pending_handoff: HandoffChunk | None = None
        self.pending_deck_b: QueueItem | None = None
        self.transitions: list[dict] = []
        self.events: list[dict] = []
        self._waveforms: dict[str, list[dict]] = {}
        self._stop_flag = threading.Event()
        self._user_paused = False
        self._analyze_queue: list[QueueItem] = []
        self._analyze_cond = threading.Condition()

        rust = RustAudioBridge(sr=self.sr)
        if use_rust_engine and rust.available and rust.start():
            self.audio = rust
        else:
            self.audio = SoftClockBridge(sr=self.sr)

        self._analyze_thread = threading.Thread(target=self._analyze_loop, daemon=True, name="dj-analyzer")
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True, name="dj-scheduler")
        self._analyze_thread.start()
        self._scheduler_thread.start()

    def _log(self, msg: str, level: str = "info") -> None:
        self.events.append({"ts": time.time(), "level": level, "msg": msg})
        if len(self.events) > 80:
            self.events = self.events[-80:]

    def enqueue_paths(self, paths: list[Path]) -> list[dict]:
        created = []
        with self._lock:
            for p in paths:
                if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
                    continue
                item = self.queue.add_pending(p)
                created.append(item.to_dict())
                with self._analyze_cond:
                    self._analyze_queue.append(item)
                    self._analyze_cond.notify_all()
        if created:
            self._log(f"已拖入 {len(created)} 首歌曲，正在后台分析节拍、分轨、曲风与句界…")
        return created

    def _analyze_loop(self) -> None:
        meter = pyloudnorm.Meter(self.sr)
        while not self._stop_flag.is_set():
            with self._analyze_cond:
                while not self._analyze_queue and not self._stop_flag.is_set():
                    self._analyze_cond.wait(timeout=0.5)
                if self._stop_flag.is_set():
                    return
                item = self._analyze_queue.pop(0)
            try:
                t0 = time.time()
                with asr_phrase_scope(True):
                    track = analyze_track(item.path, self.sr, meter)
                    with self._lock:
                        was_empty = self.deck_a is None
                        self.queue.register_analyzed(item, track, is_first=was_empty)
                        if item.clip is not None:
                            self._waveforms[item.id] = _waveform_peaks(track, item.clip)
                        if was_empty and self.queue.playing is item:
                            self.deck_a = render_first_deck(
                                item.track, item.path, item.clip, item.gain, item.balance
                            )
                            self.audio.splice(0, self.deck_a.audio)
                            self._user_paused = False
                            self.audio.play()
                            self._log(f"开播 Deck A：{item.title}（{track.grid.bpm:.1f} BPM · {track.genre_label or '?'}）")
                        elif item.status == TrackStatus.PARKED:
                            self._log(f"已移入待定区：{item.title} — {item.park_reason}", level="warn")
                        else:
                            self._log(f"就绪：{item.title}（{track.grid.bpm:.1f} BPM · {track.genre_label or '?'} · {time.time()-t0:.1f}s）")
            except Exception as exc:
                item.status = TrackStatus.ERROR
                item.error = str(exc)
                self._log(f"分析失败 {item.title}: {exc}", level="error")

    def _scheduler_loop(self) -> None:
        """核心自动 Mix 调度循环：提前预渲染 Deck A → Deck B 并精确 Splice 进 Rust 引擎。"""
        while not self._stop_flag.is_set():
            try:
                self._tick_schedule()
            except Exception as exc:
                self._log(f"自动调度异常: {exc}", level="error")
            time.sleep(0.35)

    def _commit_handoff_locked(
        self, a_state: DeckRenderState, nxt: QueueItem, chunk: HandoffChunk, cur_sec: float
    ) -> None:
        """在持锁状态下把已渲染的交接片段送入音频引擎，并同步队列与日志状态。"""
        splice_sample = int(round(chunk.replace_from_mix_sec * self.sr))
        combined = np.vstack([chunk.ramp_pcm, chunk.crossfade_pcm, chunk.b_body_pcm])
        self.audio.splice(splice_sample, combined)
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
        self.transitions.append(tr_dict)

        # 若 Deck A 刚才已播完导致音频引擎自动停机（且非用户手动暂停），立即续播
        if not self._user_paused and not self.audio.telemetry.get("playing"):
            self.audio.play()

        xf_end = tr.crossfade_end or tr.at
        if len(chunk.crossfade_pcm) == 0 and cur_sec >= xf_end - 0.05:
            self.deck_a = chunk.next_state
            self.queue.advance_to_cued()
            self.pending_handoff = None
            self.pending_deck_b = None
            self._log(f"无缝续播：{tr_dict['to']}（当前曲目已播完，直接接续下一首）")
        else:
            self.pending_handoff = chunk
            self.pending_deck_b = nxt
            self._log(
                f"已锁定丝滑交接：{tr_dict['from']} → {tr_dict['to']} "
                f"（{tr_dict['tech']}，{tr_dict['speed_pct']:+.1f}%，将于 {int(tr.at)//60}:{int(tr.at)%60:02d} 切入）"
            )

    def _tick_schedule(self) -> None:
        with self._lock:
            if self.deck_a is None:
                return
            playhead_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr

            # 1. 若已有预渲染交接，且播放头已经越过 crossfade_end，则正式把 Deck B 晋升为 Deck A
            if self.pending_handoff is not None:
                xf_end = self.pending_handoff.transition.crossfade_end or 0.0
                if playhead_sec >= xf_end:
                    self.deck_a = self.pending_handoff.next_state
                    self.queue.advance_to_cued()
                    self.pending_handoff = None
                    self.pending_deck_b = None
                    if self.queue.playing:
                        self._log(f"交接完成，当前主播：{self.queue.playing.title}")
                return

            # 2. 尚未预备交接且队列有就绪下一首：立刻为当前 Deck A → 下一首 Deck B 规划并渲染交接
            if not self.queue.upcoming:
                return
            self.queue.reorder_upcoming()
            deck_a_end_mix = self.deck_a.mix_body_start_sec + len(self.deck_a.audio) / self.sr
            remaining_mix = deck_a_end_mix - playhead_sec
            nxt = self.queue.cue_next()
            if nxt is None or nxt.track is None or nxt.clip is None:
                return
            a_state = self.deck_a
            # 把当前已播放位置作为安全下界，防止规划出已经播过去的退出点
            cur_local = a_state.body_start_sec + max(0.0, playhead_sec - a_state.mix_body_start_sec)
            safe_floor = max(a_state.a_floor, cur_local + 3.0)

        chunk: HandoffChunk | None = None
        if remaining_mix < 2.0:
            # Deck A 已播完或只剩不到 2 秒：直接做平滑尾段续播，不进入会落到过去时刻的完整 ramp 规划
            chunk = render_short_handoff(
                a_state, nxt.track, nxt.path, nxt.clip,
                nxt.gain, nxt.balance, playhead_sec,
            )
        else:
            # 在锁外做过渡规划与 Rubber Band 分轨渲染，不阻塞 UI 轮询
            try:
                with asr_phrase_scope(True):
                    b_gain_db = float(20.0 * np.log10(max(nxt.gain, 1e-12)))
                    recent = [t["tech"] for t in self.transitions[-2:]]
                    plan = plan_transition(
                        a_state.track, nxt.track, a_state.clip, nxt.clip,
                        a_state.gain_db, b_gain_db, safe_floor,
                        a_state.balance, nxt.balance, recent=recent,
                    )
                    chunk = render_handoff_segment(
                        a_state, nxt.track, nxt.path, nxt.clip,
                        nxt.gain, nxt.balance, plan,
                    )
            except Exception as exc:
                if remaining_mix < 25.0:
                    # 剩余时长不足导致完整规划无法收敛时，优雅降级为尾段平滑交接，绝不把正常曲目踢回待定区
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

        with self._lock:
            cur_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            if self.deck_a is not a_state:
                return
            if cur_sec < chunk.replace_from_mix_sec - 0.3 or (
                len(chunk.ramp_pcm) == 0 and len(chunk.crossfade_pcm) == 0
            ):
                self._commit_handoff_locked(a_state, nxt, chunk, cur_sec)
                return

        # 完整 ramp 落点已晚于当前播放头（常见于曲末才加歌或渲染耗时超过余量）：
        # 绝不反复退回 upcoming 造成死循环抖动，改为轻量尾段平滑交接 / 无缝续播。
        fallback = render_short_handoff(
            a_state, nxt.track, nxt.path, nxt.clip,
            nxt.gain, nxt.balance, cur_sec,
        )
        with self._lock:
            cur_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            if self.deck_a is not a_state:
                return
            if len(fallback.crossfade_pcm) > 0 and cur_sec >= fallback.replace_from_mix_sec - 0.1:
                fallback = render_short_handoff(
                    a_state, nxt.track, nxt.path, nxt.clip,
                    nxt.gain, nxt.balance, max(cur_sec, deck_a_end_mix),
                )
            self._commit_handoff_locked(a_state, nxt, fallback, cur_sec)

    def mix_now(self) -> dict:
        """一键智能提前切歌：以当前播发点 + 2.5s 重新找最近一个稳定小节线丝滑切进下一首。"""
        with self._lock:
            if self.deck_a is None:
                raise ValueError("当前没有正在播放的曲目")
            playhead_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            a_state = self.deck_a
            cur_local = a_state.body_start_sec + max(0.0, playhead_sec - a_state.mix_body_start_sec)
            if self.pending_handoff is not None:
                # 已经在交接途中或距离原 ramp 不足 8 秒，无需重算
                if playhead_sec >= self.pending_handoff.replace_from_mix_sec - 8.0:
                    return {"status": "already_mixing", "at": self.pending_handoff.transition.at}
            target = self.queue.cued or self.queue.cue_next()
            if target is None or target.track is None:
                raise ValueError("队列中没有可切入的下一首曲目")
            recent = [t["tech"] for t in self.transitions[-2:]]
            res = self.queue.plan_mix_now(cur_local, a_state.a_floor, recent_techs=recent)

        chunk: HandoffChunk | None = None
        if res is not None:
            target, plan = res
            try:
                with asr_phrase_scope(True):
                    cand = render_handoff_segment(
                        a_state, target.track, target.path, target.clip,
                        target.gain, target.balance, plan,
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
        with self._lock:
            cur_sec = float(self.audio.telemetry.get("sample", 0)) / self.sr
            self._commit_handoff_locked(a_state, target, chunk, cur_sec)
            tr = chunk.transition
            return {"status": "scheduled", "at": round(tr.at, 2), "to": target.title}

    def record_feedback(self, from_track: str, to_track: str, liked: bool) -> None:
        """把用户在 DJ 台上点的 👍/👎 直接写入 listening-feedback.json。"""
        data = json.loads(FEEDBACK.read_text(encoding="utf-8")) if FEEDBACK.exists() else {"sessions": []}
        obs = {
            "from": from_track,
            "to": to_track,
            "comment": "live_dj_thumbs_up" if liked else "live_dj_thumbs_down",
            "issues": [] if liked else ["pair_mismatch"],
            **({"verdict": "accepted"} if liked else {}),
        }
        data["sessions"].append({
            "baseline": "live_dj_console",
            "date": time.strftime("%Y-%m-%d"),
            "observations": [obs],
        })
        FEEDBACK.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._log(f"已记录偏好：{'👍 认可' if liked else '👎 避开'} {from_track} → {to_track}")

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            tel = dict(self.audio.telemetry)
            playhead_sec = float(tel.get("sample", 0)) / self.sr
            q_snap = self.queue.snapshot()
            playing_id = q_snap["playing"]["id"] if q_snap["playing"] else None
            cued_id = q_snap["cued"]["id"] if q_snap["cued"] else None

            deck_a_info = None
            if self.deck_a is not None and q_snap["playing"]:
                local_sec = self.deck_a.body_start_sec + max(0.0, playhead_sec - self.deck_a.mix_body_start_sec)
                clip = self.deck_a.clip
                progress = float(np.clip((local_sec - clip.start) / max(clip.duration, 1e-3), 0.0, 1.0))
                deck_a_info = {
                    **q_snap["playing"],
                    "local_sec": round(local_sec, 2),
                    "progress": round(progress, 4),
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
                    "waveform": self._waveforms.get(cued_id, []),
                }

            return {
                "telemetry": tel,
                "playhead_sec": round(playhead_sec, 2),
                "vibe_mode": q_snap["vibe_mode"],
                "deck_a": deck_a_info,
                "deck_b": deck_b_info,
                "upcoming_transition": upcoming_tr,
                "upcoming": q_snap["upcoming"],
                "parked": q_snap["parked"],
                "analyzing_count": len(self._analyze_queue),
                "transitions": self.transitions[-20:],
                "events": self.events[-15:],
            }

    def enqueue_lx_async(self, track_id: str, name: str, artist: str) -> None:
        """后台从洛雪音源下载完整 320k MP3 并自动送入智能 DJ 分析与 Mix 队列。"""
        label = f"{artist} - {name}" if artist else name
        self._log(f"正在从洛雪音源下载：{label}…")

        def _job() -> None:
            try:
                path = lx_source.download_track(track_id, name, artist)
                self._log(f"下载完成，开始分析入队：{label}")
                self.enqueue_paths([path])
            except Exception as exc:
                self._log(f"在线点歌失败 {label}：{exc}", level="error")

        threading.Thread(target=_job, daemon=True, name="dj-lx-download").start()

    def recommendations(self, *, mode: str = "all", limit: int = 8, refresh: int = 0) -> dict[str, Any]:
        """基于当前播发曲目、BPM、CLAP 曲风与情绪模式生成推荐列表（锁外请求网络）。"""
        with self._lock:
            anchor_item = (
                self.queue.playing
                or self.queue.cued
                or (self.queue.upcoming[-1] if self.queue.upcoming else None)
            )
            anchor = recommend.RecommendAnchor(
                title=anchor_item.title if anchor_item else "",
                bpm=float(anchor_item.track.grid.bpm) if (anchor_item and anchor_item.track) else None,
                genre=getattr(anchor_item.track, "genre_label", None) if (anchor_item and anchor_item.track) else None,
                vibe_mode=self.queue.vibe_mode,
            )
            all_items = [
                it for it in (
                    [self.queue.playing, self.queue.cued]
                    + list(self.queue.upcoming)
                    + list(self.queue.parked)
                    + list(self.queue.history)
                    + list(self._analyze_queue)
                )
                if it is not None
            ]
            ex_titles = {it.title for it in all_items}
            ex_paths = {str(it.path) for it in all_items}

        items = recommend.recommend_tracks(
            anchor,
            mode=mode,
            exclude_titles=ex_titles,
            exclude_paths=ex_paths,
            limit=limit,
            refresh=refresh,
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
        }

    def close(self) -> None:
        self._stop_flag.set()
        with self._analyze_cond:
            self._analyze_cond.notify_all()
        self.audio.close()


class PathsBody(BaseModel):
    paths: list[str]


class FolderBody(BaseModel):
    folder: str


class VolumeBody(BaseModel):
    gain: float


class FeedbackBody(BaseModel):
    from_track: str
    to_track: str
    liked: bool


class VibeBody(BaseModel):
    mode: str


class LxAddBody(BaseModel):
    id: str
    name: str
    artist: str = ""


def create_app(controller: LiveDJController | None = None) -> FastAPI:
    ctrl = controller or LiveDJController()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        ctrl.close()

    app = FastAPI(title="Auto-DJ Live Console", lifespan=lifespan)
    app.state.controller = ctrl

    @app.get("/", response_class=HTMLResponse)
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            return HTMLResponse("<h1>Auto-DJ Live Console</h1>")
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/state")
    def get_state():
        return ctrl.state_snapshot()

    @app.get("/api/presets")
    def get_presets():
        """列出本机已有曲库目录，支持一键加载试玩。"""
        candidates = [
            ("melodic_trap", "经典 14 首 Melodic Trap", ROOT / "out/melodic_trap/tracks"),
            ("hiphop_fresh", "热门 14 首 Hip-Hop (含 Attachments)", ROOT / "out/hiphop_fresh/tracks"),
            ("hiphop_holdout", "独立 14 首 Trap / Rap", ROOT / "out/hiphop_holdout/tracks"),
            ("music_sum_wav", "主曲库 35 首", ROOT / "music_sum_wav"),
        ]
        return [
            {"id": cid, "label": lbl, "folder": str(p),
             "count": sum(1 for f in p.iterdir() if f.is_file() and f.suffix.lower() in io.AUDIO_SUFFIXES)}
            for cid, lbl, p in candidates if p.is_dir()
        ]

    @app.post("/api/upload")
    async def upload_tracks(files: list[UploadFile] = File(...)):
        saved: list[Path] = []
        for f in files:
            name = Path(f.filename or "track.mp3").name
            dst = UPLOAD_DIR / name
            dst.write_bytes(await f.read())
            saved.append(dst)
        return {"enqueued": ctrl.enqueue_paths(saved)}

    @app.post("/api/enqueue_paths")
    def enqueue_paths(body: PathsBody):
        return {"enqueued": ctrl.enqueue_paths([Path(p) for p in body.paths])}

    @app.post("/api/enqueue_folder")
    def enqueue_folder(body: FolderBody):
        folder = Path(body.folder)
        if not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"目录不存在: {folder}")
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES)
        return {"enqueued": ctrl.enqueue_paths(paths)}

    @app.post("/api/play")
    def play():
        ctrl._user_paused = False
        return {"ok": ctrl.audio.play()}

    @app.post("/api/pause")
    def pause():
        ctrl._user_paused = True
        return {"ok": ctrl.audio.pause()}

    @app.post("/api/volume")
    def set_volume(body: VolumeBody):
        return {"ok": ctrl.audio.set_volume(body.gain)}

    @app.post("/api/mix_now")
    def mix_now():
        try:
            return ctrl.mix_now()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/parked/{item_id}/force")
    def force_enqueue(item_id: str):
        if not ctrl.queue.force_enqueue(item_id):
            raise HTTPException(status_code=404, detail="待定曲目不存在")
        ctrl._log("已手动将待定区曲目加入队列并重新排歌")
        return {"ok": True}

    @app.delete("/api/queue/{item_id}")
    def remove_item(item_id: str):
        if not ctrl.queue.remove(item_id):
            raise HTTPException(status_code=404, detail="曲目不在可移除队列中")
        return {"ok": True}

    @app.post("/api/feedback")
    def feedback(body: FeedbackBody):
        ctrl.record_feedback(body.from_track, body.to_track, body.liked)
        return {"ok": True}

    @app.post("/api/vibe")
    def set_vibe(body: VibeBody):
        try:
            with ctrl._lock:
                mode = ctrl.queue.set_vibe_mode(body.mode)
            labels = {"auto": "智能波浪", "peak": "炸场 Peak", "chill": "氛围 Chill", "warmup": "热身 Warmup"}
            ctrl._log(f"情绪模式已切换为：{labels.get(mode, mode)}，待播队列已自动重排")
            return {"ok": True, "vibe_mode": mode}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/recommendations")
    def get_recommendations(mode: str = "all", limit: int = 8, refresh: int = 0):
        try:
            return ctrl.recommendations(mode=mode, limit=limit, refresh=refresh)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"推荐生成失败: {exc}")

    @app.get("/api/lx/search")
    def lx_search(q: str):
        try:
            return {"items": lx_source.search_tracks(q, limit=8)}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"搜索失败: {exc}")

    @app.post("/api/lx/add")
    def lx_add(body: LxAddBody):
        ctrl.enqueue_lx_async(body.id, body.name, body.artist)
        return {"ok": True}

    @app.post("/api/enqueue_any")
    def enqueue_any(body: PathsBody):
        """支持 Tauri 桌面端把任意文件或整个文件夹直接从 Finder 拖进窗口（零拷贝直读）。"""
        collected: list[Path] = []
        for raw in body.paths:
            p = Path(raw)
            if p.is_dir():
                collected.extend(
                    sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith(".")
                           and f.suffix.lower() in io.AUDIO_SUFFIXES)
                )
            elif p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES:
                collected.append(p)
        return {"enqueued": ctrl.enqueue_paths(collected)}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                await ws.send_json(ctrl.state_snapshot())
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            return

    return app


def _start_stdin_eof_watchdog(ctrl: LiveDJController) -> None:
    """父进程（桌面应用外壳）退出或崩溃导致 stdin 管道关闭时，立刻停音并退出，避免孤儿进程继续放歌。"""

    def _watch() -> None:
        try:
            while True:
                chunk = sys.stdin.buffer.read(1)
                if not chunk:
                    break
        except Exception:
            pass
        try:
            ctrl.close()
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=_watch, daemon=True, name="dj-parent-watchdog").start()


def main(argv: list[str] | None = None) -> int:
    import webbrowser

    ap = argparse.ArgumentParser(description="Auto-DJ 实时智能 DJ 台服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="启动后自动在默认浏览器打开 DJ 台界面")
    ap.add_argument(
        "--exit-on-stdin-eof",
        action="store_true",
        help="当父进程关闭 stdin 管道时自动清理音频引擎并退出（供桌面外壳使用）",
    )
    args = ap.parse_args(argv)
    if args.open:
        url = f"http://{args.host}:{args.port}"
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    ctrl = LiveDJController()
    if args.exit_on_stdin_eof:
        _start_stdin_eof_watchdog(ctrl)
    app = create_app(ctrl)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
