"""实时智能 DJ 台滚动动态排歌器（Rolling Online Queue Planner）。

管理四个状态区：
  - playing : 当前正在 Deck A 播放的曲目（不可改动）；
  - cued    : 已经锁定且预备好过渡方案的 Deck B（不可被后续拖歌打断）；
  - upcoming: 待播队列，随时支持拖入新歌并自动按「BPM + CLAP 曲风 + 声学能量」滚动重排；
  - parked  : 自动识别出的曲风/速度不搭待定区（如 R&B-Slow 孤岛），附原因，用户可一键强行加入。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import uuid

import numpy as np

from autodj.analyze.genre import GENRE_ISOLATION_THRESHOLD, genre_distance, populate_genre_features
from autodj.clip import Clip, _clip_from_start, _populate_clip_features, choose_clip
from autodj.energy import score_batch_energies
from autodj.live.levels import live_track_gain, live_vocal_balance
from autodj.preferences import clean_name
from autodj.render import plan_transition
from autodj.sequence import MAX_NEIGHBOR_LOG2, tempo_distance, transition_cost
from autodj.types import TrackAnalysis


class TrackStatus(str, Enum):
    QUEUED = "queued"
    ANALYZING = "analyzing"
    READY = "ready"
    PARKED = "parked"
    CUED = "cued"
    PLAYING = "playing"
    PLAYED = "played"
    ERROR = "error"


@dataclass
class QueueItem:
    id: str
    path: Path
    title: str
    status: TrackStatus = TrackStatus.QUEUED
    track: TrackAnalysis | None = None
    clip: Clip | None = None
    gain: float = 1.0
    balance: tuple[float, float] = (0.0, 0.0)
    park_reason: str | None = None
    error: str | None = None
    force_keep: bool = False

    def to_dict(self) -> dict:
        t = self.track
        return {
            "id": self.id,
            "title": self.title,
            "path": str(self.path),
            "status": self.status.value,
            "bpm": round(float(t.grid.bpm), 1) if t else None,
            "genre": getattr(t, "genre_label", None) if t else None,
            "vocal_tonal": getattr(t, "vocal_tonal", None) if t else None,
            "energy": round(float(self.clip.energy), 3) if self.clip else None,
            "clip": [round(self.clip.start, 2), round(self.clip.end, 2)] if self.clip else None,
            "park_reason": self.park_reason,
            "error": self.error,
        }


VIBE_MODES = ("auto", "peak", "chill", "warmup")


class LiveQueue:
    """支持实时拖歌、曲风守门、情绪模式动态滚动排序与智能 Mix Now 提前切歌的队列管理器。"""

    def __init__(self, *, clip_target_sec: float = 115.0,
                 enable_genre_gate: bool = True,
                 vibe_mode: str = "auto"):
        self.clip_target_sec = float(clip_target_sec)
        self.enable_genre_gate = bool(enable_genre_gate)
        self.vibe_mode = vibe_mode if vibe_mode in VIBE_MODES else "auto"
        self.playing: QueueItem | None = None
        self.cued: QueueItem | None = None
        self.upcoming: list[QueueItem] = []
        self.parked: list[QueueItem] = []
        self.history: list[QueueItem] = []
        self._items: dict[str, QueueItem] = {}

    def set_vibe_mode(self, mode: str) -> str:
        if mode not in VIBE_MODES:
            raise ValueError(f"不支持的情绪模式: {mode}")
        self.vibe_mode = mode
        self.reorder_upcoming()
        return self.vibe_mode

    def _vibe_target(self, pos: int, total: int) -> float:
        """按当前情绪模式返回队列第 pos 位的目标声学能量 (0.4~1.0)。"""
        u = (pos + 0.5) / max(total, 1)
        if self.vibe_mode == "peak":
            return 0.95 - 0.15 * u  # 立刻把最炸的高驱动力曲提前
        if self.vibe_mode == "chill":
            return 0.42 + 0.16 * u  # 优先舒缓旋律感曲目
        if self.vibe_mode == "warmup":
            return 0.42 + 0.48 * u  # 线性平滑推进
        # auto: 自然起承转合波浪
        from autodj.clip import target_energy
        return target_energy(u)

    def add_pending(self, path: Path) -> QueueItem:
        item = QueueItem(
            id=uuid.uuid4().hex[:10],
            path=path,
            title=clean_name(path.stem),
            status=TrackStatus.ANALYZING,
        )
        self._items[item.id] = item
        return item

    def _active_ready_pool(self) -> list[QueueItem]:
        pool = []
        if self.playing and self.playing.track is not None:
            pool.append(self.playing)
        if self.cued and self.cued.track is not None:
            pool.append(self.cued)
        pool.extend(it for it in self.upcoming if it.track is not None)
        return pool

    def _check_compatibility(self, item: QueueItem,
                             extra_pool: list[QueueItem] | None = None) -> str | None:
        """检查新曲与当前活跃池的曲风+速度相容性；不兼容返回人类可读原因。

        实时流式场景里用户可能分批乱序拖歌：允许跨簇桥梁（±13% 速度宽容，
        供多簇歌单用长 ramp 自然衔接），同时严格拦截同速下的曲风孤岛（如 R&B-Slow
        遇上全员 HardTrap/BounceRap）。
        """
        if not self.enable_genre_gate or item.force_keep or item.track is None:
            return None
        pool = [p for p in self._active_ready_pool() if p.id != item.id and p.track is not None]
        if extra_pool:
            seen = {p.id for p in pool}
            pool.extend(p for p in extra_pool if p.id != item.id and p.id not in seen and p.track is not None)
        # 池子太小（<4 首）时不做自动移入待定区，给用户组新风格的自由
        if len(pool) < 4:
            return None
        t = item.track
        # 1. 速度可达性（支持 13% 跨簇桥梁，避免分批拖入时把相邻簇的歌误拦）
        bridge_log2 = float(np.log2(1.13))
        tempo_nb = [p for p in pool
                    if tempo_distance(t.grid.bpm, p.track.grid.bpm) <= bridge_log2]
        if not tempo_nb:
            nearest = min(pool, key=lambda p: tempo_distance(t.grid.bpm, p.track.grid.bpm))
            return f"速度与当前歌单差距过大（{t.grid.bpm:.0f} BPM，最近为 {nearest.title[:20]} {nearest.track.grid.bpm:.0f} BPM）"
        # 2. 在可接拍速度邻居内检查 CLAP 曲风相容性（优先看 ±10% 舒适近邻，再退回 bridge 邻居）
        tight_nb = [p for p in tempo_nb
                    if tempo_distance(t.grid.bpm, p.track.grid.bpm) <= MAX_NEIGHBOR_LOG2]
        check_nb = tight_nb or tempo_nb
        dists = [(genre_distance(t, p.track), p) for p in check_nb]
        dists = [(d, p) for d, p in dists if d is not None]
        if dists:
            best_d, best_p = min(dists, key=lambda x: x[0])
            if best_d >= GENRE_ISOLATION_THRESHOLD:
                g_self = getattr(t, "genre_label", "?")
                g_nb = getattr(best_p.track, "genre_label", "?")
                return f"曲风与同速曲目不搭（{g_self} vs {g_nb}，曲风距离 {best_d:.2f}）"
        return None

    def _recheck_parked(self) -> int:
        """新歌入队后尝试连锁唤醒 parked 中已搭好速度+曲风桥梁的暂存曲目。"""
        woken = 0
        changed = True
        while changed and self.parked:
            changed = False
            for idx, it in enumerate(list(self.parked)):
                if it.track is None:
                    continue
                reason = self._check_compatibility(it)
                if reason is None:
                    self.parked.remove(it)
                    it.status = TrackStatus.READY
                    it.park_reason = None
                    self.upcoming.append(it)
                    woken += 1
                    changed = True
                    break
                else:
                    it.park_reason = reason
        return woken

    def register_analyzed(self, item: QueueItem, track: TrackAnalysis, *,
                          is_first: bool = False) -> QueueItem:
        """后台分析完成后将曲目注入队列，自动选段、算绝对增益并触发滚动重排。"""
        item.track = track
        populate_genre_features([track])
        if is_first and self.playing is None:
            item.clip = _clip_from_start(track, self.clip_target_sec)
        else:
            item.clip = choose_clip(track, self.clip_target_sec)
        item.gain = live_track_gain(track, item.clip)
        item.balance = live_vocal_balance(track, item.clip)

        reason = self._check_compatibility(item)
        if reason is not None:
            item.status = TrackStatus.PARKED
            item.park_reason = reason
            self.parked.append(item)
            return item

        item.status = TrackStatus.READY
        item.park_reason = None
        if self.playing is None:
            item.status = TrackStatus.PLAYING
            self.playing = item
            self._refresh_pool_energies()
        else:
            self.upcoming.append(item)
            self._recheck_parked()
            self._refresh_pool_energies()
            self.reorder_upcoming()
        return item

    def force_enqueue(self, item_id: str) -> bool:
        """用户手动把待定区曲目强行加入播放队列。"""
        for idx, it in enumerate(self.parked):
            if it.id == item_id:
                it = self.parked.pop(idx)
                it.force_keep = True
                it.park_reason = None
                it.status = TrackStatus.READY
                self.upcoming.append(it)
                self.reorder_upcoming()
                return True
        return False

    def remove(self, item_id: str) -> bool:
        for lst in (self.upcoming, self.parked):
            for idx, it in enumerate(lst):
                if it.id == item_id:
                    lst.pop(idx)
                    self._items.pop(item_id, None)
                    self.reorder_upcoming()
                    return True
        return False

    def _refresh_pool_energies(self) -> None:
        """刷新当前活跃曲池（playing + cued + upcoming）的声学能量与片段特征。"""
        pool = [p for p in self._active_ready_pool() if p.track is not None and p.clip is not None]
        if not pool:
            return
        p_tracks = [p.track for p in pool]
        p_clips = [p.clip for p in pool]
        energies = score_batch_energies(p_tracks, p_clips)
        for p, e in zip(pool, energies):
            p.clip.energy = float(e)
        _populate_clip_features(p_tracks, p_clips)

    def reorder_upcoming(self) -> None:
        """锚定当前已锁定的尾曲（cued 或 playing），对 upcoming 做曲风+速度+能量贪心+2-opt 滚动优化。"""
        ready = [it for it in self.upcoming if it.track is not None and it.clip is not None]
        self._refresh_pool_energies()
        if len(ready) <= 1:
            return

        anchor = self.cued if (self.cued and self.cued.track) else self.playing
        n = len(ready)
        tracks = [it.track for it in ready]

        # 从 anchor 出发做贪心最近邻 + 2-opt（不改变 anchor 本身）
        mat = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i != j:
                    mat[i, j] = transition_cost(tracks[i], tracks[j])
        from_anchor = np.array([
            transition_cost(anchor.track, tracks[i]) if anchor and anchor.track else 0.0
            for i in range(n)
        ], dtype=float)

        # 位置情绪代价矩阵：根据当前 vibe_mode (auto / peak / chill / warmup) 引导队首曲目走向
        vibe_w = 1.6 if self.vibe_mode == "auto" else 2.6
        pos_mat = np.zeros((n, n), dtype=float)
        for k in range(n):
            tgt = self._vibe_target(k, n)
            for i in range(n):
                e = ready[i].clip.energy
                # chill 模式额外偏好人声旋律度高 (vocal_tonal) 的歌靠前
                chill_bonus = (
                    -0.35 * float(getattr(ready[i].track, "vocal_tonal", 0.5) or 0.5)
                    if self.vibe_mode == "chill" and k < max(2, n // 2)
                    else 0.0
                )
                pos_mat[i, k] = abs(e - tgt) * vibe_w + chill_bonus

        def path_cost(seq: list[int]) -> float:
            c = from_anchor[seq[0]] + pos_mat[seq[0], 0]
            for k in range(1, len(seq)):
                c += mat[seq[k - 1], seq[k]] + pos_mat[seq[k], k]
            return float(c)

        # 多起点贪心选最优初始链
        best_seq = list(range(n))
        best_c = path_cost(best_seq)
        for first in range(n):
            seq = [first]
            rem = set(range(n)) - {first}
            while rem:
                last = seq[-1]
                nxt = min(rem, key=lambda j: mat[last, j])
                seq.append(nxt)
                rem.discard(nxt)
            c = path_cost(seq)
            if c < best_c:
                best_seq, best_c = seq, c

        # 2-opt 局部精修
        improved = True
        passes = 0
        while improved and passes < 32:
            improved = False
            passes += 1
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = best_seq[:i] + best_seq[i:j + 1][::-1] + best_seq[j + 1:]
                    c = path_cost(cand)
                    if c < best_c - 1e-9:
                        best_seq, best_c = cand, c
                        improved = True

        self.upcoming = [ready[i] for i in best_seq]

    def cue_next(self) -> QueueItem | None:
        """锁定队列下一首为 Deck B（cued），准备预渲染交接。"""
        if self.cued is not None:
            return self.cued
        if not self.upcoming:
            return None
        nxt = self.upcoming.pop(0)
        nxt.status = TrackStatus.CUED
        self.cued = nxt
        return nxt

    def advance_to_cued(self) -> QueueItem | None:
        """交接完成：旧 playing 进历史，cued 升为新的 playing。"""
        if self.playing is not None:
            self.playing.status = TrackStatus.PLAYED
            self.history.append(self.playing)
        self.playing = self.cued
        self.cued = None
        if self.playing is not None:
            self.playing.status = TrackStatus.PLAYING
        return self.playing

    def plan_mix_now(self, current_playhead_sec: float, a_floor: float,
                     recent_techs: list[str] | None = None) -> tuple[QueueItem, dict] | None:
        """「一键智能提前切歌」：从当前播放位置后找最近一个稳定小节线 + 尾句空隙丝滑切向下一首。"""
        if self.playing is None or self.playing.track is None:
            return None
        target = self.cued or (self.upcoming[0] if self.upcoming else None)
        if target is None or target.track is None:
            return None
        a, b = self.playing.track, target.track
        ca, cb = self.playing.clip, target.clip
        # 从当前播发点往后留 2.5s 渲染与安全余量，找未来 30s 内最近的稳定退出区间
        safe_floor = max(a_floor, current_playhead_sec + 2.5)
        bar_len = a.grid.bar_period
        # 构造一个临时截短的 A 退场视图（约 safe_floor + 16 小节），引导 plan_transition 尽快体面退场
        early_end = min(ca.end, safe_floor + 16.0 * bar_len)
        if early_end - safe_floor < 12.0 * bar_len:
            early_end = ca.end
        short_ca = Clip(ca.start, early_end, max(14, int(round((early_end - ca.start) / max(bar_len, 0.5)))))
        ga_db = float(20.0 * np.log10(max(self.playing.gain, 1e-12)))
        gb_db = float(20.0 * np.log10(max(target.gain, 1e-12)))
        plan = plan_transition(
            a, b, short_ca, cb, ga_db, gb_db, safe_floor,
            self.playing.balance, target.balance, recent=recent_techs or [],
        )
        return target, plan

    def snapshot(self) -> dict:
        return {
            "vibe_mode": self.vibe_mode,
            "playing": self.playing.to_dict() if self.playing else None,
            "cued": self.cued.to_dict() if self.cued else None,
            "upcoming": [it.to_dict() for it in self.upcoming],
            "parked": [it.to_dict() for it in self.parked],
            "history_count": len(self.history),
        }
