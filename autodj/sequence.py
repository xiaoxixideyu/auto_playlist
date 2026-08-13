"""歌曲排序。

衔接代价只取决于相邻的一对,所以「怎么排」等价于在有向图上找一条
经过所有节点的最小代价 Hamiltonian path(open TSP)。
歌少时精确解 (Held-Karp),多了退化为贪心 + 2-opt。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from autodj.types import TrackAnalysis

EXACT_LIMIT = 10                              # 超过这个数量改用启发式
COMFORT_PCT = 0.06                            # ±6%,CDJ 默认 pitch range
COMFORT_LOG2 = math.log2(1.0 + COMFORT_PCT)   # 同一阈值在 log2 域的等价值 ≈ 0.0841

# 一首歌如果连**最接近**的同伴都要变速超过这个幅度,就不该进这个 set。
# 阈值不能取舒适区的 6%:实测有首 63.5 BPM 的歌到最近邻要 6.2%,听感是顺的。
# 本批素材里七首 hiphop 的最近邻距离是 0.000~0.087(变速 0~6.2%),而那首
# R&B/SOUL 是 0.229(14.7%),中间有 2.65× 的空隙 —— 10% 落在空隙里。
MAX_NEIGHBOR_PCT = 0.10
MAX_NEIGHBOR_LOG2 = math.log2(1.0 + MAX_NEIGHBOR_PCT)


def tempo_distance(bpm_a: float, bpm_b: float) -> float:
    """log2 域的 tempo 距离,对 2:1 关系宽容。

    70 BPM 的 boom bap 和 140 BPM 的 trap 距离为 0 —— 它们非常好接,
    只要 downbeat 对齐。这是 hiphop 混音的关键性质。
    """
    if bpm_a <= 0 or bpm_b <= 0:
        return 1.0
    r = math.log2(bpm_a / bpm_b)
    return abs(r - round(r))


def stretch_ratio(bpm_from: float, bpm_to: float) -> float:
    """返回**速度倍率** s,使 bpm_from * s 落在 bpm_to 的某个八度上。

    s > 1 表示加速(时长变短)。折叠区间是 [1/√2, √2] 而不是 [0.75, 1.5] ——
    只有前者能保证总是选到 |log2 s| 最小的那个八度;用 1.5 做上界时
    √2 附近的比例会选错方向,反而拉伸得更多。
    """
    if bpm_from <= 0 or bpm_to <= 0:
        return 1.0
    s = bpm_to / bpm_from
    return s * 2.0 ** -round(math.log2(s))


def fold_to(bpm: float, reference: float) -> float:
    """把 bpm 折到 reference 的同一八度内,返回折算后的 BPM。

    检测器给 trap 的 140 和给 boom bap 的 70 其实是同一种律动,
    统一到一个八度后才能比较和对齐。
    """
    if bpm <= 0 or reference <= 0:
        return bpm
    return bpm * 2.0 ** -round(math.log2(bpm / reference))


def common_tempo(analyses: list["TrackAnalysis"]) -> float:
    """整个 set 的共同基准 BPM,取「最大变速幅度最小」的那个。

    直觉上该取中位数,但那是错的:BPM 折叠后常呈双簇分布(hiphop 里
    boom bap 一簇、trap 一簇),中位数恰好落在两簇之间的空隙,
    结果两边都要大幅拉伸。这里改成 minimax —— 在候选基准中选使
    max|log2(bpm_i / target)| 最小的一个,即最坏情况下拉伸最少。

    候选只取各首歌折叠后的 BPM 本身:最优解一定落在其中之一附近,
    而歌曲数量很少,直接全试比解析求解更省事也更好懂。
    """
    if not analyses:
        return 120.0

    ref = analyses[0].grid.bpm
    folded = [fold_to(a.grid.bpm, ref) for a in analyses]
    if len(folded) == 1:
        return folded[0]

    def worst(target: float) -> float:
        return max(abs(math.log2(fold_to(b, target) / target)) for b in folded)

    # 候选加上几何均值 —— 双簇时它往往比任何单首都更居中
    geo = 2.0 ** (sum(math.log2(b) for b in folded) / len(folded))
    return min([*folded, geo], key=worst)


def transition_cost(a: "TrackAnalysis", b: "TrackAnalysis") -> float:
    """A 接 B 的代价。综合考虑 tempo、响度、置信度、频谱匹配。"""
    # tempo:舒适区内线性,超出后陡增 —— 拉伸过头 transient 会糊
    d = tempo_distance(a.grid.bpm, b.grid.bpm)
    if d <= COMFORT_LOG2:
        tempo = d / COMFORT_LOG2
    else:
        tempo = 1.0 + (d - COMFORT_LOG2) * 40.0

    # 响度:短期 LUFS 差,避免忽大忽小
    loudness = abs(a.loudness - b.loudness) / 6.0

    # beat 置信度低的歌放哪都难混,给个固定惩罚
    unreliable = (1.0 - a.grid.confidence) + (1.0 - b.grid.confidence)

    # 音色:整曲特征的距离。相邻两首音色差太远,再怎么对齐也听着不搭。
    # 这里只用整曲平均 —— 过渡点附近的精细匹配由 render 的锚点选择负责,
    # 排序阶段还不知道锚点会落在哪。
    timbre = 0.0
    if a.timbre is not None and b.timbre is not None:
        from autodj.analyze import spectral_distance
        timbre = spectral_distance(a.timbre, b.timbre)

    # 加权:tempo 最重要(3.0),音色次之(1.5),响度和置信度辅助
    return tempo * 3.0 + timbre * 1.5 + loudness + unreliable * 0.5


def filter_incompatible(
    analyses: list["TrackAnalysis"],
) -> tuple[list[int], list[tuple[int, float, int]]]:
    """剔除和整个 set 都对不上速度的歌。

    返回 (保留的下标, 被剔除的 [(下标, 最小变速幅度, 最近邻下标)])。

    注意这里判的**不是曲风** —— 曲风没法直接从音频测出来。试过谐波/打击能量
    比,那首 R&B/SOUL 得 1.00,而一首 trap 得 1.13 反而更高,分不开。

    判的是「它跟谁都接不上」。真正破坏混音的就是这个:一首歌离最近的同伴
    都有 15% 的速度差,那它放在链上任何位置都会毁掉一处过渡 —— 放中间毁两处。
    曲风不合通常正是以这种形式表现出来的(那首 98.4 BPM 的 R&B 比全场第二快
    的还高 17%),所以这个判据抓得住你想剔除的东西,而且它是可测的。

    路径中间仍可能出现较大的跳变(本批有一处 15%,因为 BPM 呈 63~71 和 82~84
    两簇,任何顺序都得跨一次),那个交给 render 拉长 ramp 处理,不在这里剔除
    —— 为一处过渡丢掉两三首歌不值得。
    """
    n = len(analyses)
    if n <= 2:
        return list(range(n)), []

    keep, dropped = [], []
    for i in range(n):
        best_d, best_j = math.inf, -1
        for j in range(n):
            if i == j:
                continue
            d = tempo_distance(analyses[i].grid.bpm, analyses[j].grid.bpm)
            if d < best_d:
                best_d, best_j = d, j
        if best_d > MAX_NEIGHBOR_LOG2:
            r = stretch_ratio(analyses[i].grid.bpm, analyses[best_j].grid.bpm)
            dropped.append((i, abs(r - 1.0), best_j))
        else:
            keep.append(i)

    # 剔到不够混音就整批留下,让调用方去报告问题,而不是这里悄悄给个空结果
    if len(keep) < 2:
        return list(range(n)), []
    return keep, dropped


def _path_cost(order: list[int], cost: np.ndarray) -> float:
    return sum(cost[order[i], order[i + 1]] for i in range(len(order) - 1))


def _held_karp(cost: np.ndarray) -> list[int]:
    """精确解最小代价 Hamiltonian path,起点自由。O(2^n · n^2)。"""
    n = len(cost)
    # dp[(mask, last)] = (代价, 前驱)
    dp: dict[tuple[int, int], tuple[float, int]] = {}
    for i in range(n):
        dp[(1 << i, i)] = (0.0, -1)

    for mask in range(1 << n):
        for last in range(n):
            if not mask & (1 << last) or (mask, last) not in dp:
                continue
            base = dp[(mask, last)][0]
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                nmask = mask | (1 << nxt)
                cand = base + cost[last, nxt]
                cur = dp.get((nmask, nxt))
                if cur is None or cand < cur[0]:
                    dp[(nmask, nxt)] = (cand, last)

    full = (1 << n) - 1
    end = min(range(n), key=lambda i: dp[(full, i)][0])
    order = []
    mask, last = full, end
    while last != -1:
        order.append(last)
        prev = dp[(mask, last)][1]
        mask ^= 1 << last
        last = prev
    return order[::-1]


def _greedy_two_opt(cost: np.ndarray) -> list[int]:
    """贪心最近邻 + 2-opt 局部改进。"""
    n = len(cost)
    best: list[int] | None = None
    best_cost = math.inf

    for start in range(n):
        order = [start]
        remaining = set(range(n)) - {start}
        while remaining:
            last = order[-1]
            nxt = min(remaining, key=lambda j: cost[last, j])
            order.append(nxt)
            remaining.discard(nxt)
        c = _path_cost(order, cost)
        if c < best_cost:
            best, best_cost = order, c

    order = list(best or [])
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 2, len(order)):
                cand = order[:i + 1] + order[i + 1:j + 1][::-1] + order[j + 1:]
                c = _path_cost(cand, cost)
                if c < best_cost - 1e-9:
                    order, best_cost = cand, c
                    improved = True
    return order


def order_tracks(analyses: list["TrackAnalysis"]) -> list[int]:
    """返回最优播放顺序(analyses 的下标)。"""
    n = len(analyses)
    if n <= 2:
        return list(range(n))

    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cost[i, j] = math.inf if i == j else transition_cost(analyses[i], analyses[j])

    return _held_karp(cost) if n <= EXACT_LIMIT else _greedy_two_opt(cost)
