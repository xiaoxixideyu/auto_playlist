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
W_CURVE = 3.0          # 贴合情绪曲线的权重(相对 tempo 代价)。2.0 时曲线被 tempo
                       # 项压住,35 首上 peak 段锯齿失真的主因是「贴合项的权重不够」
                       # —— 扫 2.0~6.0,3.0 处贴合偏差从 0.138/0.481 降到
                       # 0.112/0.369,而舒适区外过渡数不变(2/34)。

# 一个片段至少要放得下:进场 crossfade + ramp + 退场 crossfade + 尾部余量。
# 按各 8 小节加 2 小节余量算就是 26,取 28 留一点。这不是审美偏好而是硬约束 ——
# 实测一个 8 小节的片段配 6 小节的 crossfade,退出点被迫排到进场点**之前**,
# 成品的过渡时刻于是不再单调递增。
MIN_BARS = 28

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


def choose_clip(a: TrackAnalysis, target_sec: float = 90.0,
                target_pct: float | None = None) -> Clip:
    """挑出这首歌的精华段。

    四条判据:
      必须含一个连续 ≥8 小节、分位 >0.7 的高能段(否则整段是铺垫,没有看点)
      片段内 tempo 必须稳定(复用 tempo_stable,和过渡那边同一个判据)
      边界尽量落在能量低处(好淡入淡出)
      长度贴近 target_sec

    找不到满足全部条件的就退化成「最长的 tempo 稳定区间」,而不是硬塞一个
    ——「猜一个总比没有好」在这个项目上错过太多次了。
    """
    c, g = a.curves, a.grid
    edges = g.bars
    n = len(c.bars)
    if n <= MIN_BARS:
        return Clip(float(edges[0]), float(edges[-1]), max(n, 1))

    # 「有高能段」用 HOT_BARS 窗口的**均值**分位,不要求每一小节都过线。
    # percentile 是曲内排名,>0.7 的小节按定义只占三成,而且常常散落 —— 要求
    # 连续 8 小节全部过线在这批素材上经常一个都找不到(Wanna Kick It 和
    # ONLY ONE 都因此掉进退化分支,选出连一次 crossfade 都放不下的碎片)。
    k = np.ones(HOT_BARS) / HOT_BARS
    hot = np.convolve(c.percentile, k, mode="valid")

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
            # 排好位置之后会带着该位置的目标分位再来一次:cool down 的位置要的
            # 是这首歌里**偏静**的一段,不是它最猛的一段。
            fit = mean_pct if target_pct is None else -2.0 * abs(mean_pct - target_pct)
            score = (fit - 0.4 * float(c.energy[i] + c.energy[j - 1])
                     - abs(dur - target_sec) / target_sec)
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


def clip_energy(a: TrackAnalysis, clip: Clip, bpm_lo: float, bpm_hi: float) -> float:
    """片段的代表能量 0-1。

    曲内分位只能说明「这是这首歌里响的部分」—— 每首的精华段都会落在
    0.6~0.9,拿它排整场曲线几乎是条平线。所以再掺一份跨曲可比的量:
    折叠后的 BPM。响度不能用,那是 gain staging 要抹平的东西。
    """
    idx = a.curves.bars_in(clip.start, clip.end)
    inner = float(a.curves.percentile[idx].mean()) if len(idx) else 0.5
    span = max(bpm_hi - bpm_lo, 1e-6)
    fast = float(np.clip((a.grid.bpm - bpm_lo) / span, 0.0, 1.0))
    return 0.6 * inner + 0.4 * fast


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

    相邻代价用 `sequence.transition_cost`:tempo + **音色** + 响度 + 置信度。
    sequence 那半边的 order_tracks 是纯 TSP(不考虑位置),在这里被取代;
    但 transition_cost 里的音色项是它留着唯一的意义 —— 整曲音色每首都算了
    缓存了,排序却不参与就等于白算。
    """
    from autodj.sequence import transition_cost

    n = len(analyses)
    if n <= 2:
        return list(range(n))

    def trans(i: int, j: int) -> float:
        return transition_cost(analyses[i], analyses[j])

    def pos(i: int, k: int) -> float:
        return abs(clips[i].energy - target_energy((k + 0.5) / n)) * W_CURVE

    def _path_cost(order: list[int]) -> float:
        c = pos(order[0], 0)
        for k in range(1, len(order)):
            c += trans(order[k - 1], order[k]) + pos(order[k], k)
        return c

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

    order = list(best or [])
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 2, len(order)):
                cand = order[:i + 1] + order[i + 1:j + 1][::-1] + order[j + 1:]
                c = _path_cost(cand)
                if c < best_cost - 1e-9:
                    order, best_cost = cand, c
                    improved = True
    return order


def _energies(analyses: list[TrackAnalysis], clips: list[Clip]) -> None:
    bpms = [a.grid.bpm for a in analyses]
    lo, hi = min(bpms), max(bpms)
    for a, c in zip(analyses, clips):
        c.energy = clip_energy(a, c, lo, hi)
    # 摊到目标曲线的量程上。原始值是「曲内分位 + 折叠 BPM」的加权和,落在
    # 0.3~0.7 的窄带里,而目标曲线要走到 1.0 —— 不摊开的话贴合项对所有顺序
    # 几乎一样大,等于没有这一项。
    #
    # 用**排名**摊而不是 min-max:min-max 会拿极值当分母,任一首的 max(比如
    # 第一首从段首直取、天然偏高)就把其余 34 首全压进 0.4~0.6 的窄带 ——
    # 那是 v38 情绪曲线在 peak 段锯齿失真的直接原因。排名只保留相对次序,
    # 不复刻间距,每首都能占满量程,排序才有得挑。
    e = np.array([c.energy for c in clips])
    if len(e) < 2:
        return
    r = np.argsort(np.argsort(e))
    for c, v in zip(clips, 0.4 + 0.6 * r / max(len(e) - 1, 1)):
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


def plan_clips(analyses: list[TrackAnalysis], want: float) -> tuple[list[Clip], list[int]]:
    """选段 + 排序。`want` 是每段的目标长度(秒)。

    顺序和片段互相依赖,必须迭代到收敛:
      排序用每首的「能量」,而能量由选出来的片段决定;片段又因排在
      第几首(目标能量在那里)而不同。只做「选段→排序→再选段」一轮,
      第二轮的片段变了,排序用的却还是旧片段的能量 —— 实测 17/35 处
      偏差 >0.15(HUMBLE 高能 1.000 被排在 build,低能歌却进了 peak),
      情绪曲线就是在这个断点上失真的。
    """
    n = len(analyses)
    want = float(np.clip(want, MIN_SEC, MAX_SEC))

    # 第一轮:没有位置信息,先按「各自最精彩的一段」估能量、定一个初始顺序。
    clips = [choose_clip(a, want) for a in analyses]
    _energies(analyses, clips)
    order = order_clips(analyses, clips)

    # 之后:当前位置 → 带目标重选段 → 重排,直到顺序不再变化。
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
        new_order = order_clips(analyses, clips)
        if new_order == order:
            break
        order = new_order
    return clips, order


