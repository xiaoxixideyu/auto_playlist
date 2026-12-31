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
import time
import uuid

import numpy as np

from autodj.analyze.genre import GENRE_ISOLATION_THRESHOLD, genre_distance, populate_genre_features
from autodj.clip import Clip, _clip_from_start, _populate_clip_acoustics, choose_clip
from autodj.energy import score_batch_energies
from autodj.live import recommend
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
    auto_added: bool = False
    replaces_id: str | None = None
    lx_id: str | None = None
    history_cooldown: int | None = None
    enqueued_at: float = field(default_factory=time.monotonic, repr=False, compare=False)
    asr_retry_at: float = field(default=0., repr=False, compare=False)

    def to_dict(self) -> dict:
        t = self.track
        return {
            "id": self.id,
            "title": self.title,
            "path": str(self.path),
            "lx_id": self.lx_id,
            "status": self.status.value,
            "bpm": round(float(t.grid.bpm), 1) if t else None,
            "genre": getattr(t, "genre_label", None) if t else None,
            "vocal_tonal": getattr(t, "vocal_tonal", None) if t else None,
            "energy": round(float(self.clip.energy), 3) if self.clip else None,
            "clip": [round(self.clip.start, 2), round(self.clip.end, 2)] if self.clip else None,
            "park_reason": self.park_reason,
            "error": self.error,
            "auto_added": self.auto_added,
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
        self.pinned_next_id: str | None = None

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

    def add_pending(
        self,
        path: Path,
        *,
        auto_added: bool = False,
        replaces_id: str | None = None,
        history_cooldown: int | None = None,
    ) -> QueueItem:
        item = QueueItem(
            id=uuid.uuid4().hex[:10],
            path=path,
            title=clean_name(path.stem),
            status=TrackStatus.ANALYZING,
            auto_added=bool(auto_added),
            replaces_id=replaces_id,
            history_cooldown=history_cooldown,
        )
        self._items[item.id] = item
        return item

    def discard_pending(self, item: QueueItem) -> None:
        if item.status == TrackStatus.ANALYZING:
            self._items.pop(item.id, None)

    def _active_ready_pool(self) -> list[QueueItem]:
        pool = []
        if self.playing and self.playing.track is not None:
            pool.append(self.playing)
        if self.cued and self.cued.track is not None:
            pool.append(self.cued)
        pool.extend(it for it in self.upcoming if it.track is not None)
        return pool

    def recent_history(self, limit: int | None) -> list[QueueItem]:
        """标题、路径和录音去重共用同一段历史。None 代表全场，0 代表不排除历史。"""
        if limit is None:
            return self.history
        return self.history[-limit:] if limit > 0 else []

    def audio_profiles(self, *, history_limit: int | None = None) -> tuple[recommend.AudioProfile, ...]:
        """快照只引用轻量特征，队列重排或晋升后仍能识别同曲。"""
        hist = self.recent_history(history_limit)
        return tuple(
            (it.track.grid.bpm, it.track.genre_embedding)
            for it in (*self._active_ready_pool(), *self.parked, *hist)
            if it.track is not None and getattr(it.track, "genre_embedding", None) is not None
        )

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
                return f"曲风与同速曲目差异较大（距离 {best_d:.2f}）"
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

    def register_analyzed(
        self,
        item: QueueItem,
        track: TrackAnalysis,
        *,
        is_first: bool = False,
        clip: Clip | None = None,
        gain: float | None = None,
        balance: tuple[float, float] | None = None,
        defer_first_genre: bool = False,
    ) -> QueueItem | None:
        """后台分析完成后将曲目注入队列，自动选段、算绝对增益并触发滚动重排。

        调用方可在锁外提前算好 `clip / gain / balance` 并预热特征缓存，使锁内入队降至 <1ms。
        自动续歌分析期间队列可能已变动，复查发现同曲时返回 None，保留现有队列。
        """
        # 空台手动开场没有其他曲目要比较，主控在开播后、分析下一首之前回填曲风。
        if defer_first_genre:
            if not is_first or item.auto_added or self._active_ready_pool():
                raise ValueError('只有手动开场曲可以延后识别曲风')
        else:
            populate_genre_features([track])
        if item.auto_added and recommend.matches_audio(
            track.grid.bpm,
            getattr(track, "genre_embedding", None),
            self.audio_profiles(history_limit=item.history_cooldown),
        ):
            self._items.pop(item.id, None)
            return None
        item.track = track
        if clip is not None:
            item.clip = clip
        elif is_first and self.playing is None:
            item.clip = _clip_from_start(track, self.clip_target_sec)
        else:
            item.clip = choose_clip(track, self.clip_target_sec)
        item.gain = float(gain) if gain is not None else live_track_gain(track, item.clip)
        item.balance = balance if balance is not None else live_vocal_balance(track, item.clip)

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
                    if self.pinned_next_id == item_id:
                        self.pinned_next_id = None
                    self.reorder_upcoming()
                    return True
        return False

    def move_to_front(self, item_id: str) -> bool:
        """将待播队列中指定曲目置顶为下一首并锁定（不被后续滚动重排移走，直到进 Deck B）。"""
        for idx, it in enumerate(self.upcoming):
            if it.id == item_id:
                self.upcoming.pop(idx)
                self.upcoming.insert(0, it)
                self.pinned_next_id = item_id
                self.reorder_upcoming()
                return True
        return False

    def clear_upcoming(self) -> int:
        """清空全部待播队列（不影响正在播放的 Deck A 与已锁定的 Deck B）。"""
        n = len(self.upcoming)
        for it in self.upcoming:
            self._items.pop(it.id, None)
        self.upcoming.clear()
        self.pinned_next_id = None
        return n

    def weakest_replaceable_upcoming(
        self,
        *,
        min_cost: float = 7.5,
        exclude_ids: set[str] | frozenset[str] | None = None,
    ) -> tuple[QueueItem, QueueItem | None, float] | None:
        """找出待播队列中衔接代价明显偏高的「自动续歌短板曲」，返回 `(短板项, 其前驱锚点, 综合代价)`。

        规则：
          - 绝不替换用户手动拖入/点播的歌（`auto_added=False`）；
          - 绝不替换用户手动 `📌` 置顶的歌（`pinned_next_id`）；
          - 跳过已用完当前上下文换血尝试预算的曲目（`exclude_ids`），避免无解短板饿死后续可改进位置；
          - 当整条队列都已经处于高质量区（所有自动曲目代价 < `min_cost`）时返回 `None`，避免无效刷接口。
        """
        n = len(self.upcoming)
        if n == 0:
            return None
        anchor = self.cued if (self.cued and self.cued.track) else self.playing
        vibe_w = 1.6 if self.vibe_mode == "auto" else 2.6

        worst: tuple[QueueItem, QueueItem | None, float] | None = None
        for idx, it in enumerate(self.upcoming):
            if not it.auto_added or it.id == self.pinned_next_id:
                continue
            if exclude_ids and it.id in exclude_ids:
                continue
            if it.track is None or it.clip is None:
                continue
            prev = anchor if idx == 0 else self.upcoming[idx - 1]
            edge = float(transition_cost(prev.track, it.track)) if (prev and prev.track) else 0.0
            vibe_err = abs(float(it.clip.energy) - self._vibe_target(idx, n)) * vibe_w
            slot_cost = edge + vibe_err
            if slot_cost >= min_cost and (worst is None or slot_cost > worst[2]):
                worst = (it, prev, slot_cost)
        return worst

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
        _populate_clip_acoustics(p_tracks, p_clips)

    def reorder_upcoming(self) -> None:
        """锚定当前已锁定的尾曲（cued 或 playing），对 upcoming 做曲风+速度+能量贪心+2-opt 滚动优化。

        若用户手动置顶了某首下一曲（`pinned_next_id`），该曲固定在队首，其余曲目以它为新锚点重排。
        """
        ready = [it for it in self.upcoming if it.track is not None and it.clip is not None]
        self._refresh_pool_energies()
        if len(ready) <= 1:
            return

        pinned: QueueItem | None = None
        if self.pinned_next_id is not None:
            for idx, it in enumerate(ready):
                if it.id == self.pinned_next_id:
                    pinned = ready.pop(idx)
                    break
            if pinned is None:
                self.pinned_next_id = None
        if len(ready) <= 1:
            self.upcoming = ([pinned] if pinned is not None else []) + ready
            return

        anchor = pinned if pinned is not None else (self.cued if (self.cued and self.cued.track) else self.playing)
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

        self.upcoming = ([pinned] if pinned is not None else []) + [ready[i] for i in best_seq]

    def cue_next(self) -> QueueItem | None:
        """锁定队列下一首为 Deck B（cued），准备预渲染交接。"""
        if self.cued is not None:
            return self.cued
        if not self.upcoming:
            return None
        nxt = self.upcoming.pop(0)
        if nxt.id == self.pinned_next_id:
            self.pinned_next_id = None
        nxt.status = TrackStatus.CUED
        self.cued = nxt
        return nxt

    def advance_to_cued(self) -> tuple[QueueItem | None, str | None]:
        """交接完成：旧 playing 释放完整 PCM 音频内存后进历史，cued 升为新的 playing。

        返回 `(新的 playing, 刚刚退休的 old_playing_id)`，供上层同步释放波形缩略图等缓存。
        """
        retired_id: str | None = None
        if self.playing is not None:
            old = self.playing
            retired_id = old.id
            old.status = TrackStatus.PLAYED
            # 释放已播完曲目的完整立体声 PCM（每首 ~40-60MB），保留轻量特征供历史去重与曲风舵手使用
            if old.track is not None:
                old.track.audio = None
            self._items.pop(old.id, None)
            self.history.append(old)
        self.playing = self.cued
        self.cued = None
        if self.playing is not None:
            self.playing.status = TrackStatus.PLAYING
        return self.playing, retired_id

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
            "upcoming": [{**it.to_dict(), "pinned": it.id == self.pinned_next_id} for it in self.upcoming],
            "parked": [it.to_dict() for it in self.parked],
            "history_count": len(self.history),
        }
