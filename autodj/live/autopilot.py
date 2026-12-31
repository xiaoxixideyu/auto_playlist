"""强力 AI 自动续歌引擎（Autopilot）：小批并发流水线试音 + 择优批选 + 双锚点防漂移。

支持 4 种模式：
  - `off`    : 关闭自动续歌；
  - `local`  : 仅从已挂载的本地曲库（含历史下载缓存）全局择优挑歌，零流量秒接；
  - `hybrid` : 智能混排（默认推荐）—— 本地稳盘 + 穿插在线并发试音挑出的最优新歌；
               本地无合适新歌时自动全走在线挖歌，落选试音曲自动沉淀进本地曲库；
  - `online` : 纯在线无线电台 —— 每次并发下载 4 首候选并流水线做 Tier 1 声学安检，
               优中选优录取最搭的 1~2 首入队；上游音源限流时自动退避并由本地曲库无缝垫场。

核心机制：
  1. 下载 ↔ GPU 流水线重叠：4 线程并发下载 MP3，`as_completed` 谁先下完谁立刻进 GPU
     跑 ~1.2s 的 Tier 1 安检（BPM + 无 Demucs 的 CLAP），其余候选同时在后台下载；
  2. 全局择优批选（Best-of-N + 链式连贯）：不是「撞到第一首及格就上」，而是把整批通过
     安检的候选统一按 BPM 舒适度 + 双锚点 CLAP + 唱腔连贯 + 网格置信度 + 歌手冷却打分，
     连选多首时还兼顾曲目两两之间的顺滑过渡；
  3. 双锚点防漂移 + 音源 60s 退避 + 2GB 缓存 LRU 自动治理。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from autodj import language
from autodj.analyze.genre import GENRE_ISOLATION_THRESHOLD
from autodj.live import lx_source, recommend
from autodj.live.library import BUILTIN_DOWNLOADS_ID, IndexedTrack, LibraryManager
from autodj.preferences import pair_accepted, pair_rejected
from autodj.sequence import COMFORT_LOG2, stretch_ratio, tempo_distance

AUTOPILOT_MODES = ("off", "local", "hybrid", "online")
_TIGHT_BPM_LOG2 = float(np.log2(1.035))  # ±3.5% 黄金无缝区（实测 82% 认可率）
_MAX_BPM_LOG2 = float(np.log2(1.095))    # 严控 ±9.5% 内，保证可走完整分轨交接而非粗暴大拉伸
_ONLINE_CUR_GENRE_LIMIT = 0.36           # 在线挖歌比单曲守门更紧，避免 0.29 级跨界步步漂移
_CENTROID_GENRE_LIMIT = GENRE_ISOLATION_THRESHOLD + 0.04
_SEED_GENRE_LIMIT = 0.34                 # 相对用户手动开场种子曲的绝对防漂移护栏
_DEFAULT_MAX_CACHE_MB = 2048
_ONLINE_BATCH_SIZE = 4


def _max_cache_bytes() -> int:
    raw = os.environ.get("AUTODJ_MAX_DOWNLOAD_CACHE_MB", "").strip()
    try:
        mb = int(raw) if raw else _DEFAULT_MAX_CACHE_MB
    except ValueError:
        mb = _DEFAULT_MAX_CACHE_MB
    return max(256, mb) * 1024 * 1024


def compute_centroid_embedding(embeddings: list[np.ndarray]) -> np.ndarray | None:
    """计算最近若干首曲目的 L2 归一 CLAP 平均向量，作为长时间自动续歌的曲风舵手。"""
    valid = []
    dim = None
    for emb in embeddings:
        if emb is None:
            continue
        arr = np.asarray(emb, dtype=np.float32)
        if arr.ndim != 1 or len(arr) == 0:
            continue
        if dim is None:
            dim = len(arr)
        if len(arr) != dim:
            continue
        n = float(np.linalg.norm(arr))
        if n > 1e-8:
            valid.append(arr / n)
    if not valid:
        return None
    mean = np.mean(np.stack(valid, axis=0), axis=0)
    mn = float(np.linalg.norm(mean))
    if mn < 1e-8:
        return None
    return (mean / mn).astype(np.float32)


@dataclass
class AutopilotContext:
    anchor: recommend.RecommendAnchor
    session_centroid_emb: np.ndarray | None = None
    session_seed_emb: np.ndarray | None = None
    recent_artists: list[str] = field(default_factory=list)
    exclude_titles: set[str] = field(default_factory=set)
    exclude_paths: set[str] = field(default_factory=set)
    exclude_audio: tuple[recommend.AudioProfile, ...] = ()

    def after_picks(self, picks: list[AutopilotPick]) -> AutopilotContext:
        """同一批跨本地、在线和补位三步选曲时保留之前的全部排除项。"""
        return replace(
            self,
            recent_artists=self.recent_artists + [recommend.parse_artist_title(p.title)[0] for p in picks],
            exclude_titles=self.exclude_titles | {p.title for p in picks},
            exclude_paths=self.exclude_paths | {str(p.path.resolve()) for p in picks},
            exclude_audio=self.exclude_audio + tuple((p.bpm, p.clap_emb) for p in picks),
        )


@dataclass(frozen=True)
class AutopilotPick:
    path: Path
    title: str
    source: str  # "local" | "online" | "local_fallback"
    reason: str
    bpm: float | None = None
    genre: str | None = None
    score: float = 0.0
    clap_emb: np.ndarray | None = field(default=None, repr=False, compare=False)


def audition_track(
    tr: IndexedTrack,
    ctx: AutopilotContext,
    *,
    strict_online: bool = False,
    already_queued: bool = False,
    relax_seed: bool = False,
    relax_gates: bool = False,
) -> tuple[bool, float, str]:
    """用真实 BPM + 三锚点 CLAP 门禁（当前/近5首/开场种子）+ 唱腔连贯 + 节拍置信度做声学安检。"""
    if not tr.bpm or tr.bpm <= 0.0:
        return False, 99.0, "未测出有效 BPM"

    if ctx.anchor.title and recommend.is_same_song(ctx.anchor.title, tr.title):
        return False, 99.0, "与当前曲目为同一首歌"
    # 复评已在待播池的曲目时仍检查前驱，不能因它自己在排除名单中就判不合格。
    if not already_queued and any(recommend.is_same_song(tr.title, ex_t) for ex_t in ctx.exclude_titles):
        return False, 99.0, "已在播放队列或历史中"
    if ctx.anchor.title and pair_rejected(ctx.anchor.title, tr.title):
        return False, 99.0, "用户已点 👎 避开此配对"

    td = 0.0
    speed_note = f"{tr.bpm:.1f} BPM"
    if ctx.anchor.bpm and ctx.anchor.bpm > 0:
        td = float(tempo_distance(ctx.anchor.bpm, tr.bpm))
        pct = (float(stretch_ratio(ctx.anchor.bpm, tr.bpm)) - 1.0) * 100.0
        if not relax_gates and td > _MAX_BPM_LOG2:
            return False, 99.0, f"速度跨度过大 ({tr.bpm:.1f} BPM, 需变速 {pct:+.1f}%)"
        speed_note = f"{tr.bpm:.1f} BPM（{pct:+.1f}%）"

    profiles = ((ctx.anchor.bpm, ctx.anchor.genre_embedding),)
    if not already_queued:
        profiles += ctx.exclude_audio
    if recommend.matches_audio(tr.bpm, tr.clap_emb, profiles):
        return False, 99.0, "疑似同一首歌的不同音源版本"
    g_cur = recommend._cosine_distance(ctx.anchor.genre_embedding, tr.clap_emb)
    cur_limit = _ONLINE_CUR_GENRE_LIMIT if strict_online else GENRE_ISOLATION_THRESHOLD
    if not relax_gates and g_cur is not None and g_cur > cur_limit:
        return False, 99.0, f"曲风差异较大（距离 {g_cur:.2f}）"

    g_cen = recommend._cosine_distance(ctx.session_centroid_emb, tr.clap_emb)
    if not relax_gates and g_cen is not None and g_cen > _CENTROID_GENRE_LIMIT:
        return False, 99.0, f"偏离本场主曲风（漂移 {g_cen:.2f}）"

    g_seed = recommend._cosine_distance(ctx.session_seed_emb, tr.clap_emb)
    if not relax_seed and not relax_gates and g_seed is not None and g_seed > _SEED_GENRE_LIMIT:
        return False, 99.0, f"偏离初始开场风格（种子距离 {g_seed:.2f}）"

    vibe_target = recommend._VIBE_TARGET_ENERGY.get(ctx.anchor.vibe_mode, 0.65)
    # 分段速度惩罚：±3.5% 黄金无缝区最平缓，3.5~6% 加倍，超 6% 陡增
    if td <= _TIGHT_BPM_LOG2:
        td_pen = td
    elif td <= COMFORT_LOG2:
        td_pen = _TIGHT_BPM_LOG2 + (td - _TIGHT_BPM_LOG2) * 2.0
    elif td <= _MAX_BPM_LOG2:
        td_pen = _TIGHT_BPM_LOG2 + (COMFORT_LOG2 - _TIGHT_BPM_LOG2) * 2.0 + (td - COMFORT_LOG2) * 3.5
    else:
        td_pen = (
            _TIGHT_BPM_LOG2
            + (COMFORT_LOG2 - _TIGHT_BPM_LOG2) * 2.0
            + (_MAX_BPM_LOG2 - COMFORT_LOG2) * 3.5
            + (td - _MAX_BPM_LOG2) * 5.0
        )
    # 避开半速→倍速向上跳八度（如 70→140 BPM 会使 B 侧 4 小节交接被压到 6~7 秒）
    upward_oct_pen = 0.08 if (ctx.anchor.bpm and ctx.anchor.bpm < 96.0 and tr.bpm > 115.0) else 0.0
    e_pen = abs((tr.energy if tr.energy is not None else 0.5) - vibe_target) * 0.22
    seed_w = 0.45 if (relax_seed and not relax_gates) else 0.30
    g_pen = (
        (g_cur * 0.55 if g_cur is not None else 0.08)
        + (g_cen * 0.25 if g_cen is not None else 0.0)
        + (g_seed * seed_w if g_seed is not None else 0.0)
    )
    vt_pen = 0.0
    if ctx.anchor.vocal_tonal is not None and tr.vocal_tonal is not None:
        vtd = abs(float(ctx.anchor.vocal_tonal) - float(tr.vocal_tonal))
        vt_pen = vtd * 0.35 + max(0.0, vtd - 0.30) * 0.85

    # 偏爱节拍网格规整稳固的曲目，降低中途变拍/松散节拍曲的优先级
    conf_pen = max(0.0, 0.72 - float(tr.bpm_conf)) * 0.40 if tr.bpm_conf is not None else 0.0

    art_low = (tr.artist or "").strip().lower()
    recent_low = [a.strip().lower() for a in ctx.recent_artists if a and a.strip()]
    cooldown_pen = 0.0
    if art_low and art_low in recent_low:
        recency = len(recent_low) - 1 - recent_low[::-1].index(art_low)
        cooldown_pen = 0.06 + 0.02 * (recency / max(len(recent_low), 1))

    liked_bonus = -0.08 if (ctx.anchor.title and pair_accepted(ctx.anchor.title, tr.title)) else 0.0
    score = td_pen + upward_oct_pen + g_pen + vt_pen + e_pen + conf_pen + cooldown_pen + liked_bonus
    return True, score, speed_note


def _select_chain_best(
    scored_pool: list[tuple[float, IndexedTrack, AutopilotPick]],
    want: int,
    *, exclude_chinese: bool = False,
) -> list[AutopilotPick]:
    """从全部通过安检的候选中择优挑出 `want` 首，兼顾单曲匹配度、歌手多样性与曲间顺滑衔接。"""
    if not scored_pool or want <= 0:
        return []
    remaining = sorted(scored_pool, key=lambda x: x[0])
    chosen: list[tuple[IndexedTrack, AutopilotPick]] = []
    chosen_artists: set[str] = set()

    while remaining and len(chosen) < want:
        if not chosen:
            _, tr, pick = remaining.pop(0)
            if exclude_chinese and language.chinese_file(pick.path):
                continue
            chosen.append((tr, pick))
            if tr.artist:
                chosen_artists.add(tr.artist.strip().lower())
            continue

        prev_tr = chosen[-1][0]
        profiles = tuple((t.bpm, t.clap_emb) for t, _ in chosen)
        best_idx = None
        best_val = float("inf")
        for idx, (base_score, tr, _) in enumerate(remaining):
            # 剩余候选按基础代价升序排列，速度、曲风和同歌手惩罚都非负。
            # 相同代价保留原先的首选，因此后续候选已经不可能胜出。
            if base_score >= best_val:
                break
            step_bpm = float(tempo_distance(prev_tr.bpm, tr.bpm)) if (prev_tr.bpm and tr.bpm) else 0.0
            art_low = (tr.artist or "").strip().lower()
            same_art = 0.25 if (art_low and art_low in chosen_artists) else 0.0
            if base_score + step_bpm * 0.45 + same_art >= best_val:
                continue
            if any(recommend.is_same_song(tr.title, t.title) for t, _ in chosen):
                continue
            if recommend.matches_audio(tr.bpm, tr.clap_emb, profiles):
                continue
            step_clap = recommend._cosine_distance(prev_tr.clap_emb, tr.clap_emb) or 0.0
            val = base_score + step_bpm * 0.45 + step_clap * 0.30 + same_art
            if val < best_val:
                best_val = val
                best_idx = idx

        if best_idx is None:
            break
        _, tr, pick = remaining.pop(best_idx)
        if exclude_chinese and language.chinese_file(pick.path):
            continue
        chosen.append((tr, pick))
        if tr.artist:
            chosen_artists.add(tr.artist.strip().lower())

    return [p for _, p in chosen]


def prune_download_cache(
    downloads_dir: Path,
    *,
    protected_paths: set[str] | None = None,
    max_bytes: int | None = None,
) -> int:
    """下载缓存超过上限（默认 2GB）时，按最久未访问顺序清理非在播旧文件，返回删除数。"""
    if not downloads_dir.is_dir():
        return 0
    limit = _max_cache_bytes() if max_bytes is None else max_bytes
    protected = {str(Path(p).resolve()) for p in (protected_paths or set())}

    entries: list[tuple[float, int, Path]] = []
    total = 0
    for p in downloads_dir.iterdir():
        if not p.is_file() or p.name.startswith("."):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        total += st.st_size
        if str(p.resolve()) not in protected:
            entries.append((max(st.st_atime, st.st_mtime), st.st_size, p))

    if total <= limit:
        return 0

    target = int(limit * 0.85)
    entries.sort(key=lambda x: x[0])  # 最久没播过的先清
    removed = 0
    for _, sz, p in entries:
        if total <= target:
            break
        try:
            p.unlink()
            total -= sz
            removed += 1
        except OSError:
            continue
    return removed


class AutopilotEngine:
    """管理自动续歌状态（并发试音流水线、择优批选、本地/在线穿插、音源退避与黑名单）。"""

    def __init__(
        self,
        library: LibraryManager,
        *,
        on_log: Callable[[str, str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        download_fn: Callable[[str, str, str], Path] | None = None,
        online_rec_fn: Callable[..., list[dict]] | None = None,
        index_fn: Callable[[str], bool] | None = None,
        batch_size: int = _ONLINE_BATCH_SIZE,
    ) -> None:
        self.library = library
        self._on_log = on_log
        self._on_status = on_status
        self._download_fn = download_fn or lx_source.download_track
        self._online_rec_fn = online_rec_fn or recommend.recommend_online
        self._index_fn = index_fn or library.index_single_track
        self._batch_size = max(2, min(int(batch_size), 6))

        self._lock = threading.Lock()
        self._local_streak = 0
        self._online_refresh = 0
        self._failed_online_ids: set[str] = set()
        self._audition_skip_ids: dict[str, float] = {}  # id -> skip_until_ts（非种子类安检跳过）
        self._seed_skip_ids: dict[str, float] = {}      # id -> skip_until_ts（仅因开场种子距离跳过）
        self._last_online_anchor = ""
        self._online_backoff_until = 0.0
        self._consecutive_dl_errors = 0

    def _log(self, msg: str, level: str = "info") -> None:
        if self._on_log is not None:
            self._on_log(msg, level)

    def _set_status(self, text: str) -> None:
        if self._on_status is not None:
            self._on_status(text)

    def _record_online_skip(self, sid: str, detail: str, *, ttl_sec: float = 1200.0) -> None:
        if not sid:
            return
        until = time.time() + ttl_sec
        with self._lock:
            if "开场风格" in detail:
                self._seed_skip_ids[sid] = until
            else:
                self._audition_skip_ids[sid] = until

    def _pick_local_batch(
        self,
        ctx: AutopilotContext,
        *,
        want: int = 1,
        relax_seed: bool = False,
        relax_gates: bool = False,
    ) -> list[AutopilotPick]:
        """全量扫描本地曲库做声学安检择优，避免先按单锚点 `limit=16` 截断导致合法候选被裁掉。"""
        if want <= 0:
            return []
        self._set_status("正在从本地曲库全局择优匹配…")
        all_tracks = self.library.query_tracks(only_recommend_enabled=True, min_tier=0)
        if not all_tracks:
            return []

        ex_paths = {str(Path(p).resolve()) for p in ctx.exclude_paths}
        ex_titles = set(ctx.exclude_titles)
        if ctx.anchor.title:
            ex_titles.add(ctx.anchor.title)
        anchor_artist_low = recommend.parse_artist_title(ctx.anchor.title)[0].lower()

        scored: list[tuple[float, IndexedTrack, AutopilotPick]] = []
        fallbacks: list[tuple[float, AutopilotPick]] = []

        for tr in all_tracks:
            rp = tr.path
            if not rp or rp in ex_paths or not Path(rp).is_file():
                continue
            if ctx.anchor.exclude_chinese and language.chinese_file(Path(rp), quick=True):
                continue
            noisy_name = any(ch in tr.title for ch in ("【", "「", "】", "」", "百万级"))
            if tr.bpm and tr.bpm > 0:
                ok, score, detail = audition_track(
                    tr, ctx, relax_seed=relax_seed, relax_gates=relax_gates,
                )
                if not ok:
                    continue
                if tr.tier >= 2:
                    score -= 0.03  # 奖励已有完整分轨缓存的歌
                if noisy_name:
                    score += 0.03
                pick = AutopilotPick(
                    path=Path(rp),
                    title=tr.title,
                    source="local",
                    reason=f"本地{'秒接' if tr.tier >= 2 else '匹配'} · {detail}",
                    bpm=tr.bpm,
                    genre=tr.genre_label,
                    score=round(score, 4),
                    clap_emb=tr.clap_emb,
                )
                scored.append((score, tr, pick))
            else:
                if any(recommend.is_same_song(tr.title, ex_t) for ex_t in ex_titles):
                    continue
                if ctx.anchor.title and pair_rejected(ctx.anchor.title, tr.title):
                    continue
                same_artist = bool(anchor_artist_low and tr.artist and tr.artist.lower() == anchor_artist_low)
                if same_artist or not ctx.anchor.title or relax_gates:
                    fb_score = (0.0 if same_artist else 0.5) + (0.2 if noisy_name else 0.0)
                    fallbacks.append((
                        fb_score,
                        AutopilotPick(
                            path=Path(rp),
                            title=tr.title,
                            source="local",
                            reason="本地同歌手 · 待测速" if same_artist else "本地曲库 · 后台建索引中",
                        ),
                    ))

        # 只为入选曲目打开文件核对语种。若有英文标题但标为中文的曲目，继续挑选补足名额。
        picks = _select_chain_best(scored, want, exclude_chinese=ctx.anchor.exclude_chinese)
        if picks or not fallbacks:
            return picks
        fallbacks.sort(key=lambda x: x[0])
        chosen_fb: list[AutopilotPick] = []
        for _, fb in fallbacks:
            if any(recommend.is_same_song(fb.title, p.title) for p in chosen_fb):
                continue
            if ctx.anchor.exclude_chinese and language.chinese_file(fb.path):
                continue
            chosen_fb.append(fb)
            if len(chosen_fb) >= want:
                break
        return chosen_fb

    def _pick_online_batch(
        self,
        ctx: AutopilotContext,
        *,
        want: int = 1,
        allow_existing_local: bool = True,
        relax_seed: bool = False,
    ) -> list[AutopilotPick]:
        """批量并发下载（默认 4 并发）+ 流水线 GPU 声学安检 + 优中选优挑出 `want` 首。"""
        if want <= 0:
            return []
        now = time.time()
        with self._lock:
            if now < self._online_backoff_until:
                return []
            # 试音跳过记录与当前锚点强相关；切到新锚点后清空，避免上一首的 BPM/曲风拒单锁死后续选曲
            anchor_key = recommend.normalize_song_key(ctx.anchor.title) if ctx.anchor.title else ""
            if anchor_key and anchor_key != self._last_online_anchor:
                self._last_online_anchor = anchor_key
                self._audition_skip_ids.clear()
                self._seed_skip_ids.clear()
            refresh = self._online_refresh
            self._online_refresh += 1
            self._audition_skip_ids = {k: ts for k, ts in self._audition_skip_ids.items() if ts > now}
            self._seed_skip_ids = {k: ts for k, ts in self._seed_skip_ids.items() if ts > now}
            skip_ids = set(self._failed_online_ids) | set(self._audition_skip_ids.keys())
            if not relax_seed:
                skip_ids |= set(self._seed_skip_ids.keys())

        self._set_status("正在在线挖掘同风格候选池…")
        try:
            online_cands = self._online_rec_fn(
                ctx.anchor,
                exclude_titles=ctx.exclude_titles,
                limit=16,
                refresh=refresh,
            )
        except Exception as exc:
            self._log(f"在线续歌检索失败：{exc}", level="warn")
            with self._lock:
                self._online_backoff_until = time.time() + 45.0
            return []

        if not online_cands:
            return []

        # 歌手冷却重排：把最近 4 首刚播过的歌手往后放，优先探索新面孔
        recent_cool = {a.strip().lower() for a in ctx.recent_artists[-4:] if a and a.strip()}
        fresh_cands: list[dict] = []
        cooled_cands: list[dict] = []
        for c in online_cands:
            sid = str(c.get("id") or "")
            if not sid or sid in skip_ids:
                continue
            if ctx.anchor.exclude_chinese and language.chinese_title(c.get("name") or ""):
                continue
            art = (c.get("artist_text") or "").split(",")[0].strip().lower()
            if art and art in recent_cool:
                cooled_cands.append(c)
            else:
                fresh_cands.append(c)
        ordered = fresh_cands + cooled_cands
        if not ordered:
            return []

        local_lookup = self.library.build_local_lookup()
        passing: list[tuple[float, IndexedTrack, AutopilotPick]] = []
        seen_paths: set[str] = set(ctx.exclude_paths)
        dl_queue: list[dict] = []

        # 第 1 步：先把在线池中本地已经有的歌做零下载瞬间安检
        for cand in ordered:
            sid = str(cand.get("id") or "")
            name = str(cand.get("name") or "")
            artist = str(cand.get("artist_text") or "")
            reason_tag = str(cand.get("reason") or "在线发现")
            norm_k = recommend.normalize_song_key(name, artist)

            existing_tr = local_lookup.get(norm_k)
            if ctx.anchor.exclude_chinese and existing_tr and language.chinese_file(Path(existing_tr.path)):
                continue
            if (
                allow_existing_local
                and existing_tr is not None
                and existing_tr.path not in seen_paths
                and Path(existing_tr.path).is_file()
            ):
                if existing_tr.bpm and existing_tr.bpm > 0:
                    ok, score, detail = audition_track(existing_tr, ctx, relax_seed=relax_seed)
                    if ok:
                        seen_paths.add(existing_tr.path)
                        passing.append((
                            score - 0.02,
                            existing_tr,
                            AutopilotPick(
                                path=Path(existing_tr.path),
                                title=existing_tr.title,
                                source="local",
                                reason=f"本地已有 · {reason_tag} · {detail}",
                                bpm=existing_tr.bpm,
                                genre=existing_tr.genre_label,
                                score=round(score, 4),
                                clap_emb=existing_tr.clap_emb,
                            ),
                        ))
                    else:
                        self._record_online_skip(sid, detail)
                    continue
            dl_queue.append(cand)

        # 第 2 步：对在线新歌执行「小批并发下载 + 流水线 GPU 安检」（最多 2 波：4 首 + 补 2 首）
        wave_sizes = (self._batch_size, 2)
        cursor = 0
        new_downloaded_paths: set[str] = set()
        total_audited = 0

        for wave_idx, wave_cap in enumerate(wave_sizes):
            if wave_idx > 0 and len(passing) >= want:
                break
            if cursor >= len(dl_queue):
                break
            with self._lock:
                if time.time() < self._online_backoff_until:
                    break

            # 本波优先选不同主艺人，避免 4 个并发名额全花在同一位歌手上
            wave: list[dict] = []
            wave_artists: set[str] = set()
            deferred: list[dict] = []
            while cursor < len(dl_queue) and len(wave) < wave_cap:
                cand = dl_queue[cursor]
                cursor += 1
                art = (cand.get("artist_text") or "").split(",")[0].strip().lower()
                if art and art in wave_artists:
                    deferred.append(cand)
                    continue
                if art:
                    wave_artists.add(art)
                wave.append(cand)
            while deferred and len(wave) < wave_cap:
                wave.append(deferred.pop(0))
            if not wave:
                break

            n_wave = len(wave)
            self._set_status(f"并发试音 {n_wave} 首中 (0/{n_wave})…")
            wave_ok_dl = 0
            wave_err_dl = 0
            last_err_msg = ""

            def _dl_one(cand: dict) -> tuple[dict, Path]:
                sid = str(cand.get("id") or "")
                name = str(cand.get("name") or "")
                artist = str(cand.get("artist_text") or "")
                return cand, self._download_fn(sid, name, artist)

            done_cnt = 0
            with ThreadPoolExecutor(max_workers=min(4, n_wave), thread_name_prefix="dj-ap-dl") as ex:
                futs = {ex.submit(_dl_one, c): c for c in wave}
                for fut in as_completed(futs):
                    cand = futs[fut]
                    sid = str(cand.get("id") or "")
                    name = str(cand.get("name") or "")
                    artist = str(cand.get("artist_text") or "")
                    reason_tag = str(cand.get("reason") or "在线发现")
                    done_cnt += 1
                    try:
                        _, path = fut.result()
                        wave_ok_dl += 1
                    except Exception as exc:
                        wave_err_dl += 1
                        last_err_msg = str(exc)
                        with self._lock:
                            self._failed_online_ids.add(sid)
                        self._set_status(f"并发试音 {n_wave} 首 ({done_cnt}/{n_wave}，{len(passing)} 首合格)…")
                        continue

                    rp = str(path.resolve())
                    new_downloaded_paths.add(rp)
                    if rp in seen_paths:
                        continue
                    if ctx.anchor.exclude_chinese and language.chinese_file(path):
                        continue

                    # 谁先下完谁立刻过 GPU Tier 1 安检（此时其余候选仍在后台并发下载）
                    try:
                        self.library.scan_library(BUILTIN_DOWNLOADS_ID)
                    except Exception:
                        pass
                    tracks = self.library.query_tracks(
                        library_id=BUILTIN_DOWNLOADS_ID,
                        only_recommend_enabled=False,
                        min_tier=0,
                    )
                    tr = next((t for t in tracks if t.path == rp), None)
                    if tr is None or tr.tier < 1 or not tr.bpm:
                        self._set_status(f"声学安检 ({done_cnt}/{n_wave})：{name}…")
                        self._index_fn(rp)
                        tracks = self.library.query_tracks(
                            library_id=BUILTIN_DOWNLOADS_ID,
                            only_recommend_enabled=False,
                            min_tier=0,
                        )
                        tr = next((t for t in tracks if t.path == rp), None)

                    total_audited += 1
                    if tr is not None and tr.bpm and tr.bpm > 0:
                        ok, score, detail = audition_track(
                            tr, ctx, strict_online=True, relax_seed=relax_seed,
                        )
                        if ok:
                            seen_paths.add(rp)
                            passing.append((
                                score,
                                tr,
                                AutopilotPick(
                                    path=path,
                                    title=tr.title,
                                    source="online",
                                    reason=f"在线优选 · {reason_tag} · {detail}",
                                    bpm=tr.bpm,
                                    genre=tr.genre_label,
                                    score=round(score, 4),
                                    clap_emb=tr.clap_emb,
                                ),
                            ))
                        else:
                            self._record_online_skip(sid, detail)
                            label = f"{artist} - {name}" if artist else name
                            self._log(f"试音跳过 {label}（{detail}，已沉淀进本地库）")
                    else:
                        self._record_online_skip(sid, "未测出有效 BPM")

                    self._set_status(f"并发试音 {n_wave} 首 ({done_cnt}/{n_wave}，{len(passing)} 首合格)…")

            # 仅当本波下载全部失败且累计报错 ≥2 次时才触发 60s 退避，避免单首 VIP 歌误杀整批
            with self._lock:
                if wave_ok_dl > 0:
                    self._consecutive_dl_errors = 0
                elif wave_err_dl > 0:
                    self._consecutive_dl_errors += wave_err_dl
                    if self._consecutive_dl_errors >= 2:
                        self._online_backoff_until = time.time() + 60.0
                        self._consecutive_dl_errors = 0
                        self._log(f"在线音源暂时受限，60 秒内暂停在线挖歌：{last_err_msg}", level="warn")
                        break

        # 整批试音结束后统一做一次下载缓存容量治理
        if new_downloaded_paths:
            try:
                pruned = prune_download_cache(
                    self.library.downloads_dir,
                    protected_paths=ctx.exclude_paths | new_downloaded_paths,
                )
                if pruned > 0:
                    self.library.scan_library(BUILTIN_DOWNLOADS_ID)
            except Exception:
                pass

        if not passing:
            return []

        selected = _select_chain_best(passing, want)
        if total_audited > len(selected):
            self._log(
                f"🎛 并发试音 {total_audited} 首：{len(passing)} 首通过安检，择优录取 {len(selected)} 首"
                f"（其余已沉淀至本地库供秒接）"
            )
        return selected

    def pick_batch(self, ctx: AutopilotContext, mode: str, *, want: int = 2) -> list[AutopilotPick]:
        """按指定模式批量择优挑出 `want` 首自动续歌曲目（全程在锁外异步线程执行）。"""
        want = max(1, min(int(want), 4))
        if mode not in AUTOPILOT_MODES or mode == "off":
            return []
        try:
            if mode == "local":
                picks = self._pick_local_batch(ctx, want=want)
                if picks:
                    with self._lock:
                        self._local_streak += len(picks)
                return picks

            if mode == "online":
                picks = self._pick_online_batch(ctx, want=want, allow_existing_local=False)
                if picks:
                    with self._lock:
                        self._local_streak = 0
                if len(picks) < want:
                    # 在线音源限流或合格不足时，用本地曲库补位不断音
                    fb_list = self._pick_local_batch(ctx.after_picks(picks), want=want - len(picks))
                    for fb in fb_list:
                        picks.append(replace(fb, source="local_fallback", reason=f"在线暂不可用 · 本地垫场（{fb.reason}）"))
                return picks

            # mode == "hybrid"（智能混排）
            if want == 1:
                with self._lock:
                    want_online_turn = self._local_streak >= 2 and time.time() >= self._online_backoff_until
                if want_online_turn:
                    picks = self._pick_online_batch(ctx, want=1, allow_existing_local=True)
                    if picks:
                        with self._lock:
                            self._local_streak = 0 if picks[0].source == "online" else self._local_streak + 1
                        return picks
                    fb = self._pick_local_batch(ctx, want=1)
                    if fb:
                        with self._lock:
                            self._local_streak += 1
                    return fb

                local_picks = self._pick_local_batch(ctx, want=1)
                if local_picks:
                    with self._lock:
                        self._local_streak += 1
                    return local_picks

                online_picks = self._pick_online_batch(ctx, want=1, allow_existing_local=False)
                if online_picks:
                    with self._lock:
                        self._local_streak = 0
                return online_picks

            # want >= 2 的批量混排：1 首在线并发优选 + 其余本地最优（某侧不足自动由另一侧补齐）
            results: list[AutopilotPick] = []
            online_quota = max(1, want // 2)
            local_quota = want - online_quota

            local_picks = self._pick_local_batch(ctx, want=local_quota)
            results.extend(local_picks)

            rem = want - len(results)
            if rem > 0:
                online_picks = self._pick_online_batch(ctx.after_picks(results), want=rem, allow_existing_local=True)
                results.extend(online_picks)

            # 若在线侧受限未凑满，再用本地库补齐
            rem2 = want - len(results)
            if rem2 > 0:
                results.extend(self._pick_local_batch(ctx.after_picks(results), want=rem2))

            with self._lock:
                if any(p.source == "online" for p in results):
                    self._local_streak = 0
                elif results:
                    self._local_streak += len(results)
            return results[:want]
        finally:
            self._set_status("")

    def pick_rescue(
        self,
        ctx: AutopilotContext,
        mode: str,
        *,
        want: int = 1,
        recycled_ctx: AutopilotContext | None = None,
        allow_relax_gates: bool = True,
    ) -> tuple[list[AutopilotPick], str]:
        """保留速度和近场曲风限制时可批量补歌。只有即将断播时才放宽限制救一首。

        返回 `(picks, tier)`：
          - `relax_seed`              : 保留速度与近场曲风门禁，仅将过严的开场种子硬门禁降级为打分引导；
          - `recycle_history`         : 允许复用冷却窗之外的早期历史曲目，仍保持速度与近场曲风门禁；
          - `relax_all`               : 放宽速度与曲风硬门禁（仍按最接近的 BPM+曲风择优）；
          - `recycle_history_relaxed` : 复用早期历史并放宽硬门禁，确保开着自动续歌不会静默停机。
        """
        if mode not in AUTOPILOT_MODES or mode == "off" or want <= 0:
            return [], ""
        want = min(int(want), 4)
        try:
            if ctx.session_seed_emb is not None:
                if mode == "online":
                    picks = self._pick_online_batch(ctx, want=want, allow_existing_local=False, relax_seed=True)
                    if not picks:
                        picks = self._pick_local_batch(ctx, want=want, relax_seed=True)
                else:
                    picks = self._pick_local_batch(ctx, want=want, relax_seed=True)
                    if not picks and mode == "hybrid":
                        picks = self._pick_online_batch(ctx, want=want, allow_existing_local=True, relax_seed=True)
                if picks:
                    return picks, "relax_seed"

            if recycled_ctx is not None:
                picks = self._pick_local_batch(recycled_ctx, want=want, relax_seed=True)
                if picks:
                    return picks, "recycle_history"

            if not allow_relax_gates:
                return [], ""
            picks = self._pick_local_batch(ctx, want=1, relax_seed=True, relax_gates=True)
            if picks:
                return picks, "relax_all"

            if recycled_ctx is not None:
                picks = self._pick_local_batch(recycled_ctx, want=1, relax_seed=True, relax_gates=True)
                if picks:
                    return picks, "recycle_history_relaxed"
            return [], ""
        finally:
            self._set_status("")

    def pick_next(self, ctx: AutopilotContext, mode: str) -> AutopilotPick | None:
        """单首快捷入口（内部复用 `pick_batch(want=1)` 的并发试音择优逻辑）。"""
        picks = self.pick_batch(ctx, mode, want=1)
        return picks[0] if picks else None
