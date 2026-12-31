"""片段选择与整场能量曲线。

从「每首完整播完」改成「每首只用一段」。判据全部用 Sprint 1 的连续曲线,
不用语义标签 —— MSAF 在这批素材上切出 7 段 chorus、6 秒的碎片段,
breakdown 全漏,那条路已经证明不可用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from autodj.types import TrackAnalysis

MIN_SEC, MAX_SEC = 55.0, 175.0
HOT_PCT = 0.6          # 「高能量」的分位门槛(取 8 小节窗口的均值)
HOT_BARS = 8           # 高能段至少要这么多小节

# 一个片段至少要放得下:进场 crossfade + ramp + 退场 crossfade + 尾部余量。
# 按各 8 小节加 2 小节余量算就是 26,取 28 留一点。这不是审美偏好而是硬约束 ——
# 实测一个 8 小节的片段配 6 小节的 crossfade,退出点被迫排到进场点**之前**,
# 成品的过渡时刻于是不再单调递增。
MIN_BARS = 28

# 整场情绪曲线的位置项权重(相对 tempo 代价)。原 3.0 会压住音色项 ——
# 风格很搭但能量不匹配当前曲线位置的歌会被位置项强行推开,而风格差异大但
# 能量适配位置的歌反而被接上(用户感知的「风格差异大的却接上了」)。
# 降到 1.5:让音色与分轨比例(合计 2.5)能盖过位置项,风格匹配优先于
# 贴合曲线。情绪曲线本就是软目标,过渡点位的能量已有 render 的锚点选择
# 在管,排序阶段不必把贴合曲线顶到压过风格。
W_CURVE = 1.5

# **第一首**的最小片段长度。它没有进场过渡(是 set 的开头,不需要和上一首衔接),
# 只需要放得下:退场 ramp(最小 8)+ 退场 crossfade(4)+ TAIL_BARS(2)= 14。
# 用 MIN_BARS=28 会把它卡死在最长的区间:入口分位只累计到早期小节,能量整体
# 偏高(实测 80s 的 28 小节平均分位 0.456 vs 目标 0.359),而目标 warmup 曲线
# 要的是开头的低能量 —— 排名摊开后第一首永远贴不上下行段。
FIRST_MIN_BARS = 14


@dataclass
class Clip:
    """一首歌里实际要用的一段。边界都在小节线上。"""

    start: float
    end: float
    bars: int
    energy: float = 0.0        # 代表能量 0-1,用来贴合整场曲线

    @property
    def duration(self) -> float:
        return self.end - self.start


def hot_windows(percentile: np.ndarray) -> np.ndarray:
    """每个完整窗口的均值。选段和决定实际退场时使用同一口径。"""
    if len(percentile) < HOT_BARS:
        return np.empty(0)
    return np.convolve(percentile, np.ones(HOT_BARS) / HOT_BARS, mode='valid')


def first_hot_end(curves, floor: float, limit: float) -> float | None:
    """在上次交接结束和下个长空场之间，首个完整高能窗口的结束小节线。"""
    lo, hi = np.searchsorted(curves.bars, [floor - 1e-6, limit + 1e-6])
    # bars 只含小节起点。末端必须另有一条不晚于 limit 的小节线。
    if hi - lo <= HOT_BARS:
        return None
    hits = np.flatnonzero(hot_windows(curves.percentile[lo:hi-1]) >= HOT_PCT)
    return float(curves.bars[lo + hits[0] + HOT_BARS]) if len(hits) else None


def choose_clip(a: TrackAnalysis, target_sec: float = 90.0,
                target_pct: float | None = None) -> Clip:
    """挑出这首歌的精华段。

    四条判据:
      必须含一个完整的高能窗口，按 HOT_BARS 个小节的平均分位判断
      片段内 tempo 必须稳定(复用 tempo_stable,和过渡那边同一个判据)
      边界落在乐句头(真正的淡入淡出由进场/退场 crossfade 在乐句头完成,
                      而不是 clip.start —— v50 诊断 F6 指出 -0.4×边界能量在
                      优化不会发生的事,真正的进入点会被推到人声起点,
                      退出点会拉回鼓在响的乐句头,边界能量的「安静」假设是错的)
      长度贴近 target_sec

    找不到满足全部条件的就退化成「最长的 tempo 稳定区间」,而不是硬塞一个
    ——「猜一个总比没有好」在这个项目上错过太多次了。

    `target_pct` 给 0.55 下限:cool down 段不该要求歌曲交出自己平淡的三分之一
    去服务一个排序阶段交付不了的收尾(v50 诊断 F5)。
    """
    c, g = a.curves, a.grid
    edges = g.bars
    n = len(c.bars)
    if n <= MIN_BARS:
        return Clip(float(edges[0]), float(edges[-1]), max(n, 1))

    if target_pct is not None:
        target_pct = max(0.55, target_pct)

    # 「有高能段」用 HOT_BARS 窗口的**均值**分位,不要求每一小节都过线。
    # percentile 是曲内排名,>0.7 的小节按定义只占三成,而且常常散落 —— 要求
    # 连续 8 小节全部过线在这批素材上经常一个都找不到(Wanna Kick It 和
    # ONLY ONE 都因此掉进退化分支,选出连一次 crossfade 都放不下的碎片)。
    hot = hot_windows(c.percentile)

    best = None
    for i in range(n - MIN_BARS):
        for L in range(MIN_BARS, n - i + 1, 2):
            j = i + L
            if j >= len(edges):
                break
            dur = float(edges[j] - edges[i])
            if dur > MAX_SEC:
                break
            if dur < MIN_SEC or not g.tempo_stable(float(edges[i]), float(edges[j])):
                continue
            span = hot[i:max(i + 1, j - HOT_BARS + 1)]
            if not len(span) or span.max() < HOT_PCT:
                continue
            mean_pct = float(c.percentile[i:j].mean())
            # 核心高能 8 小节尽量落在主体区间 [i+6, j-10]，避开进退场过渡窗口，
            # 防止像 v63 审计发现的那样把副歌高潮切在退场之后。
            peak_pos = i + int(np.argmax(span))
            core_bonus = 0.12 if (peak_pos >= i + 6 and peak_pos + HOT_BARS <= j - 10) else 0.0
            # 排好位置之后会带着该位置的目标分位再来一次:cool down 的位置要的
            # 是这首歌里**偏静**的一段,不是它最猛的一段。
            fit = mean_pct if target_pct is None else -2.0 * abs(mean_pct - target_pct)
            score = fit + core_bonus - abs(dur - target_sec) / target_sec
            if best is None or score > best[0]:
                best = (score, i, j)

    if best is None:
        # 退化也必须满足 MIN_BARS,否则后面放不下过渡。取最长的 tempo 稳定
        # 区间,长度不够就整首都用 —— 宁可不剪,不要交一个放不下过渡的碎片。
        for L in range(min(n, len(edges) - 1), MIN_BARS - 1, -1):
            for i in range(0, n - L + 1):
                if g.tempo_stable(float(edges[i]), float(edges[i + L])):
                    return Clip(float(edges[i]), float(edges[i + L]), L)
        return Clip(float(edges[0]), float(edges[-1]), n)

    _, i, j = best
    return Clip(float(edges[i]), float(edges[j]), j - i)


def earlier_phrase_clip(track: TrackAnalysis, clip: Clip, phrases) -> Clip | None:
    """从完整句首的预留字头往前取小节线，平移同样多的小节，保留与原片段的交集。"""
    if clip.bars < MIN_BARS:
        return None
    grid = track.grid
    for phrase in sorted(phrases, key=lambda p: p['at']):
        if phrase['at'] >= clip.start:
            break
        i = int(np.searchsorted(grid.bars, phrase['at'] - phrase['lead'], side='right')) - 1
        j = i + clip.bars
        if i < 0 or j >= len(grid.bars):
            continue
        start, end = float(grid.bars[i]), float(grid.bars[j])
        if (end <= clip.start or end < phrase['end'] or not MIN_SEC <= end-start <= MAX_SEC
                or not grid.tempo_stable(start, clip.end)):
            continue
        if np.any(hot_windows(track.curves.percentile[i:j]) >= HOT_PCT):
            return Clip(start, end, clip.bars)
    return None


def clip_energy(a: TrackAnalysis, clip: Clip, bpm_lo: float = 0.0, bpm_hi: float = 0.0) -> float:
    """片段的代表能量 0-1（倍速不变）。

    不再将原始 BPM 混入能量分数：旧公式与 BPM 的 Spearman 相关高达 0.93~0.97，
    同一音频仅将 BPM 记作半速/倍速就会翻转能量。单曲调用时保留向后兼容签名，
    批内排序统一由 `autodj.energy.score_batch_energies` 计算物理驱动力。
    """
    from autodj.energy import acoustic_energy_vector

    idx = a.curves.bars_in(clip.start, clip.end)
    inner = float(a.curves.percentile[idx].mean()) if len(idx) else 0.5
    vec = acoustic_energy_vector(a, clip)
    if vec is None:
        return inner
    # 单曲无批次参考时，用物理起音率与通量温和调节，仍然完全不依赖 BPM。
    drive = float(np.clip((vec[0] - 0.18) / 0.18 * 0.5 + (vec[1] - 3.0) / 4.0 * 0.5, 0.0, 1.0))
    return 0.4 * inner + 0.6 * drive


def target_energy(u: float) -> float:
    """整场的目标能量走势。u 是在 set 里的相对位置 0-1。

    warm up (0-25%) 0.4→0.6, build (25-60%) 0.6→0.8,
    peak (60-85%) 0.8→1.0, cool (85-100%) 0.7→0.5
    """
    if u < 0.25:
        return 0.4 + 0.2 * (u / 0.25)
    if u < 0.60:
        return 0.6 + 0.2 * ((u - 0.25) / 0.35)
    if u < 0.85:
        return 0.8 + 0.2 * ((u - 0.60) / 0.25)
    return 0.7 - 0.2 * ((u - 0.85) / 0.15)


def order_clips(analyses: list[TrackAnalysis], clips: list[Clip]) -> list[int]:
    """排出播放顺序:tempo 接得上,同时让能量序列贴合目标曲线。

    不再是纯 tempo 的 TSP。位置本身带代价(第几首该多热),所以在
    Held-Karp 的状态里用 popcount(mask) 当位置 —— 那正好是已经排了几首。

    n ≤ 12 用精确解 Held-Karp(O(2^n·n²)),否则用贪心 + 2-opt。
    35 首的 2^35 不可能算完,必须有启发式兜底。

    相邻代价用 `sequence.transition_cost`:tempo + **音色**(片段区间)+
    分轨比例 + 响度 + 置信度。调用前需 `_populate_clip_features` 把
    `clip_timbre` / `clip_stem_ratio` 回填到 analyses 上,否则退化到整曲音色
    (整曲平均在 PLAN 已被证伪:信号反)。
    """
    from autodj.sequence import transition_cost

    n = len(analyses)
    if n <= 2:
        if n == 2 and not np.isfinite(transition_cost(analyses[0], analyses[1])):
            raise ValueError("这对素材已被用户否决相邻播放,请增加或更换素材")
        return list(range(n))

    # 预计算 n×n 过渡代价矩阵：避免 2-opt / Held-Karp 在内层循环里重复调用 transition_cost 数十万次
    trans_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                trans_mat[i, j] = transition_cost(analyses[i], analyses[j])

    pos_mat = np.zeros((n, n), dtype=float)
    for k in range(n):
        tgt = target_energy((k + 0.5) / n)
        for i in range(n):
            pos_mat[i, k] = abs(clips[i].energy - tgt) * W_CURVE

    def trans(i: int, j: int) -> float:
        return float(trans_mat[i, j])

    def pos(i: int, k: int) -> float:
        return float(pos_mat[i, k])

    def _path_cost(order: list[int]) -> float:
        c = pos_mat[order[0], 0]
        for k in range(1, len(order)):
            c += trans_mat[order[k - 1], order[k]] + pos_mat[order[k], k]
        return float(c)

    if n <= 12:
        dp: dict[tuple[int, int], tuple[float, int]] = {}
        for i in range(n):
            dp[(1 << i, i)] = (pos(i, 0), -1)
        for mask in range(1 << n):
            k = bin(mask).count("1")
            for last in range(n):
                cur = dp.get((mask, last))
                if cur is None or not mask & (1 << last):
                    continue
                for nxt in range(n):
                    if mask & (1 << nxt):
                        continue
                    cand = cur[0] + trans(last, nxt) + pos(nxt, k)
                    key = (mask | (1 << nxt), nxt)
                    if key not in dp or cand < dp[key][0]:
                        dp[key] = (cand, last)
        full = (1 << n) - 1
        end = min(range(n), key=lambda i: dp[(full, i)][0])
        if not math.isfinite(dp[(full, end)][0]):
            raise ValueError("素材无法在遵守用户配对否决的前提下排序")
        order, mask, last = [], full, end
        while last != -1:
            order.append(last)
            prev = dp[(mask, last)][1]
            mask ^= 1 << last
            last = prev
        return order[::-1]

    # n > 12:贪心最近邻(每个起点都试) + 2-opt 局部改进
    best: list[int] | None = None
    best_cost = math.inf
    for start in range(n):
        order = [start]
        remaining = set(range(n)) - {start}
        while remaining:
            last = order[-1]
            k = len(order)
            nxt = min(remaining, key=lambda j: trans(last, j) + pos(j, k))
            order.append(nxt)
            remaining.discard(nxt)
        c = _path_cost(order)
        if c < best_cost:
            best, best_cost = order, c

    if best is None:
        raise ValueError("素材无法在遵守用户配对否决的前提下排序")
    order = list(best)
    improved = True
    passes = 0
    while improved and passes < 64:
        improved = False
        passes += 1
        for i in range(len(order) - 1):
            for j in range(i + 2, len(order)):
                cand = order[:i + 1] + order[i + 1:j + 1][::-1] + order[j + 1:]
                c = _path_cost(cand)
                if c < best_cost - 1e-9:
                    order, best_cost = cand, c
                    improved = True
    return order


def repair_rejected_adjacencies(analyses: list[TrackAnalysis],
                                order: list[int], clips: list[Clip]) -> list[int]:
    """复用旧 cue 时只搬动造成已否决相邻的歌,不重排整场或丢歌。"""
    from autodj.preferences import pair_rejected
    from autodj.sequence import transition_cost

    def rejected(path):
        return sum(pair_rejected(analyses[i].name, analyses[j].name)
                   for i, j in zip(path, path[1:]))

    path = list(order)
    for iteration in range(len(path)):
        if not rejected(path):
            return path
        movable = {k for k in range(len(path)) if
                   (k > 0 and pair_rejected(analyses[path[k-1]].name, analyses[path[k]].name))
                   or (k+1 < len(path) and pair_rejected(analyses[path[k]].name, analyses[path[k+1]].name))}
        candidates = []
        for k in movable:
            rest = path[:k] + path[k+1:]
            for j in range(1, len(path)):  # 保留原先的第一首
                cand = rest[:j] + [path[k]] + rest[j:]
                if rejected(cand) >= rejected(path):
                    continue
                cost = sum(transition_cost(analyses[x], analyses[y])
                           for x, y in zip(cand, cand[1:]))
                cost += sum(abs(clips[idx].energy - target_energy((pos+.5)/len(cand)))
                            * W_CURVE for pos, idx in enumerate(cand))
                candidates.append((rejected(cand), cost, abs(k-j), cand))
        if not candidates:
            break
        path = min(candidates, key=lambda c: c[:3])[3]
    raise ValueError("无法用单曲重插解除用户否决的相邻配对")


def _energies(analyses: list[TrackAnalysis], clips: list[Clip]) -> None:
    """按倍速不变的声学驱动力为当前批次片段打分并映射到目标曲线量程 0.4~1.0。"""
    from autodj.energy import score_batch_energies

    scores = score_batch_energies(analyses, clips)
    for c, v in zip(clips, scores):
        c.energy = float(v)


def _clip_from_start(a: TrackAnalysis, want: float,
                     target_pct: float | None = None) -> Clip:
    """从开头选段:第一首歌不需要衔接,应该从开头完整播,不跳过 intro。

    长度按 want 选,边界落在小节线上。如果整曲不够长就整首用。

    `target_pct` 不为 None 时,在「不跳过开头」的约束下选结束位置,让片段的
    平均分位尽量贴近目标 —— 否则第一首永远是「从开头到 want」的完整一段,
    它的能量天然是全场最高(慢热 + 高潮都在里面),而 set 开头要的是 warmup
    的低能量:_energies 的 min-max 摊开后那一个 1.00 把其余 34 首全压进
    0.4~0.6 的窄带,情绪曲线直接失效。开头一段就取前几小节,能量跟着目标走。

    最小长度用 `FIRST_MIN_BARS`(14)而不是 `MIN_BARS`(28):第一首没有进场
    crossfade,只需要退场 ramp + 退场 crossfade + 尾部余量。28 是「进场 +
    ramp + 退场 + 尾部」的总和,套在第一首上会把短片段全排除,只留下入口
    分位累计过高的长段 —— warmup 段永远贴不上(实测第一首 28 小节平均分位
    0.456 vs 目标 0.359,能量 0.612 vs 目标 0.411)。
    """
    g, c = a.grid, a.curves
    edges = g.bars
    if len(edges) < 2:
        return Clip(0.0, float(len(a.audio) / a.sr), 1)
    lo = FIRST_MIN_BARS
    if target_pct is None:
        # 找最接近 want 的小节线作为结束
        j = int(np.argmin(np.abs(edges - want)))
        j = max(j, lo)
        if j >= len(edges):
            j = len(edges) - 1
        return Clip(float(edges[0]), float(edges[j]), j)
    best = None
    for j in range(lo, len(edges)):
        dur = float(edges[j] - edges[0])
        if dur > MAX_SEC * 1.1:
            break
        if not g.tempo_stable(float(edges[0]), float(edges[j])):
            continue
        mean_pct = float(np.mean(c.percentile[:j]))
        fit = -2.0 * abs(mean_pct - target_pct) - abs(dur - want) / max(want, 1e-6)
        if best is None or fit > best[0]:
            best = (fit, j)
    if best is None:
        j = int(np.argmin(np.abs(edges - want)))
        j = max(j, lo)
        if j >= len(edges):
            j = len(edges) - 1
    else:
        j = best[1]
    return Clip(float(edges[0]), float(edges[j]), j)


def _clip_stem_ratio(a: TrackAnalysis, clip: Clip) -> np.ndarray | None:
    """片段区间 vocals/bass/drums 三轨相对整混的电平比例(线性,和为 1)。

    demucs 已经分出三轨、curves 里已存逐小节 dBFS,这里只是把片段区间取中位
    再归一成比例。这是比整曲 MFCC 稳定得多的风格指纹 —— trap 的 bass+drums
    主导、人声被压在底下;boom bap 的 drums+vocals 接近;R&B vocal-led 的
    人声接近整混电平。**跨曲可比**(每首歌的分母是它自己的整混,不受母带响度
    影响),而 MFCC 的整曲平均在 PLAN 上已被证伪(信号反了)。

    返回 None 表示无分轨数据(合成测试信号),transition_cost 那边会跳过。
    """
    if a.curves is None:
        return None
    idx = a.curves.bars_in(clip.start, clip.end)
    if not len(idx):
        return None
    voc = float(np.median(a.curves.vocal_db[idx]))
    bass = float(np.median(a.curves.bass_db[idx]))
    drums = float(np.median(a.curves.drums_db[idx]))
    # -120 是「这一轨空」的哨兵。全空就退不出比例。
    if voc < -110.0 and bass < -110.0 and drums < -110.0:
        return None
    # dB → 线性,裁掉哨兵(-120dB ≈ 1e-6,可忽略),再归一。
    lin = np.array([10.0 ** (x / 20.0) if x > -110.0 else 0.0
                    for x in (voc, bass, drums)])
    s = float(lin.sum())
    if s <= 0.0:
        return None
    return lin / s


def _populate_clip_features(analyses: list[TrackAnalysis],
                            clips: list[Clip]) -> None:
    """选段之后,回填 `clip_timbre`、`clip_stem_ratio`、`clip_style` 和 `clip_bpm`。

    `transition_cost` 优先用这些片段级特征而不是整曲特征 —— 整曲平均会冲掉
    风格信号(抒情段 + 节奏段平均后,最该分开的一对反而最近),片段区间
    算的才是用户感知的「这一段是什么风格」。

    9 维律动与伴奏风格向量每批只按代表片段计算一次并复用磁盘缓存，避免在
    `plan_clips` 迭代中因片段微调反复读盘或引起排序震荡。
    """
    from autodj.analyze.genre import populate_genre_features

    populate_genre_features(analyses)
    _populate_clip_acoustics(analyses, clips)


def _populate_clip_acoustics(analyses: list[TrackAnalysis], clips: list[Clip]) -> None:
    """只写片段属性，可和整曲的曲风推理独立执行。"""
    from autodj.clip_cache import clip_timbre
    from autodj.style import MIN_SCALE, sample_windows

    need_style = any(
        (
            not getattr(a, "_style_computed", False)
            or (len(analyses) >= 3 and getattr(a, "clip_style", None) is None and getattr(a, "_raw_style", None) is not None)
        )
        and getattr(a, "source_path", None) is not None
        and a.sr == 44100 and a.timbre is not None
        for a in analyses
    )
    raw_styles: list[np.ndarray | None] = [None] * len(analyses)
    for idx, (a, c) in enumerate(zip(analyses, clips)):
        if a.audio is None or a.sr is None:
            continue
        # 测试用合成对象里 audio 可能是 zeros,跳过 —— 这种情况下整曲 timbre
        # 也是 None,transition_cost 自然退到无音色项。
        if a.timbre is None:
            continue
        try:
            a.clip_timbre = clip_timbre(a, c)
        except Exception:
            a.clip_timbre = None
        a.clip_stem_ratio = _clip_stem_ratio(a, c)
        # 片段区间内的实际 BPM(对中途变速的曲子这是关键 —— 排序按片段 BPM,
        # 渲染用 bpm_over(片段),两边不一致会让 Nights 那种换拍歌被排进错的
        # tempo 簇、再被 ramp 拉出全场最大的变速,v50 诊断 F9)。
        a.clip_bpm = a.grid.bpm_over(c.start, c.end)
        if need_style and getattr(a, "source_path", None) is not None and a.sr == 44100:
            if getattr(a, "_style_computed", False):
                raw_styles[idx] = getattr(a, "_raw_style", None)
            else:
                a._style_computed = True
                try:
                    wins = sample_windows(a, c, 1.0)
                    vec = np.median(wins, axis=0) if len(wins) else None
                except Exception:
                    vec = None
                a._raw_style = vec
                raw_styles[idx] = vec

    if need_style:
        valid = [i for i, v in enumerate(raw_styles) if v is not None]
        if len(valid) >= 3:
            mat = np.array([raw_styles[i] for i in valid], dtype=float)
            center = np.median(mat, axis=0)
            scale = np.maximum(1.4826 * np.median(np.abs(mat - center), axis=0), MIN_SCALE)
            z = np.clip((mat - center) / scale, -4.0, 4.0)
            for k, i in enumerate(valid):
                analyses[i].clip_style = z[k]


def plan_clips(analyses: list[TrackAnalysis], want: float) -> tuple[list[Clip], list[int]]:
    """选段 + 排序。`want` 是每段的目标长度(秒)。

    顺序和片段互相依赖,必须迭代到收敛:
      排序用每首的「能量」,而能量由选出来的片段决定;片段又因排在
      第几首(目标能量在那里)而不同。只做「选段→排序→再选段」一轮,
      第二轮的片段变了,排序用的却还是旧片段的能量 —— 实测 17/35 处
      偏差 >0.15(HUMBLE 高能 1.000 被排在 build,低能歌却进了 peak),
      情绪曲线就是在这个断点上失真的。

    排序代价里的音色 / 分轨比例也用**已选片段**算(`clip_timbre` /
    `clip_stem_ratio`),不是整曲 —— 整曲平均在 PLAN 已被证伪(信号反)。
    所以每次选段后都要回填这两个字段,再让 `order_clips` 用它们。
    """
    n = len(analyses)
    want = float(np.clip(want, MIN_SEC, MAX_SEC))

    # 第一轮:没有位置信息,先按「各自最精彩的一段」估能量、定一个初始顺序。
    clips = [choose_clip(a, want) for a in analyses]
    _energies(analyses, clips)
    _populate_clip_features(analyses, clips)
    order = order_clips(analyses, clips)

    # 之后:当前位置 → 带目标重选段 → 重排,直到顺序不再变化。
    converged = False
    for _ in range(8):
        for pos, idx in enumerate(order):
            tgt = target_energy((pos + 0.5) / n)
            tgt_pct = 0.35 + 0.45 * (tgt - 0.4) / 0.6
            if pos == 0:
                # 第一首:从开头完整播,不跳过 intro。set 的开始不需要衔接,
                # 用户反馈「开头都不用衔接,怎么第一首开头就切片段了」。
                # 但开头要的是 warmup 的低能量:带目标选结束位置,让第一首的
                # 能量贴近目标,而不是全场最响(见 _clip_from_start 的注)。
                clips[idx] = _clip_from_start(analyses[idx], want, tgt_pct)
                continue
            # 目标能量是跨曲量程(0.4~1.0),片段分位是曲内排名 —— 直接比是两把尺子。
            # 映射到 0.35~0.80:cool down 的位置去找这首歌 35 分位附近的一段。
            clips[idx] = choose_clip(analyses[idx], want, tgt_pct)
        _energies(analyses, clips)
        _populate_clip_features(analyses, clips)
        new_order = order_clips(analyses, clips)
        if new_order == order:
            converged = True
            break
        order = new_order
    if not converged:
        # 迭代达上限时按最终 order 补齐选段，确保只有 pos==0 用 FIRST_MIN_BARS，
        # 所有非首曲都满足 MIN_BARS 硬约束。
        for pos, idx in enumerate(order):
            tgt = target_energy((pos + 0.5) / n)
            tgt_pct = 0.35 + 0.45 * (tgt - 0.4) / 0.6
            clips[idx] = (_clip_from_start(analyses[idx], want, tgt_pct)
                          if pos == 0 else choose_clip(analyses[idx], want, tgt_pct))
        _energies(analyses, clips)
        _populate_clip_features(analyses, clips)
    return clips, order


