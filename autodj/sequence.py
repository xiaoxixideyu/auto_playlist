"""歌曲排序的公共代价与筛选。

`order_tracks`/Held-Karp/2-opt 已被 `clip.order_clips` 取代(它会带着整场
情绪曲线的位置代价排,这边的纯 TSP 没有位置项),不要重新接回来。这里保留
排序要用到的代价函数,和给 set 剔歌的 `filter_incompatible`。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from autodj.types import TrackAnalysis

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


def transition_cost(a: "TrackAnalysis", b: "TrackAnalysis") -> float:
    """A 接 B 的代价。综合考虑 tempo、响度、置信度、频谱匹配、分轨比例。

    音色与分轨比例都优先用**已选片段**的(`clip_timbre` / `clip_stem_ratio`),
    没有再退化到整曲 —— 整曲平均会把抒情段和节奏段平均掉,在 PLAN 已被
    证伪:最该分开的一对音色代价反而更低(0.62 vs 搭的 1.66,信号反了)。
    片段区间算的特征才是用户感知的「这一段是什么风格」。
    """
    from autodj.preferences import pair_accepted, pair_rejected
    if pair_rejected(a.name, b.name):
        return math.inf
    # tempo:舒适区内线性,超出后陡增 —— 拉伸过头 transient 会糊。
    # 片段区间内的 BPM 优先于 grid.bpm:中途变速的曲子(如 Frank Ocean《Nights》
    # 在 200s 换拍)选中的片段可能完全在后半段,grid.bpm 是前半段的速度,
    # 排序按 grid.bpm 会把它放进错的 tempo 簇、再被 ramp 拉出全场最大变速
    # (v50 诊断 F9)。
    a_bpm = getattr(a, "clip_bpm", None) or a.grid.bpm
    b_bpm = getattr(b, "clip_bpm", None) or b.grid.bpm
    d = tempo_distance(a_bpm, b_bpm)
    if d <= COMFORT_LOG2:
        tempo = d / COMFORT_LOG2
    else:
        tempo = 1.0 + (d - COMFORT_LOG2) * 40.0

    # 响度:短期 LUFS 差,避免忽大忽小
    loudness = abs(a.loudness - b.loudness) / 6.0

    # beat 置信度低的歌放哪都难混,给个固定惩罚
    unreliable = (1.0 - a.grid.confidence) + (1.0 - b.grid.confidence)

    # 音色:优先用已选片段的特征,退化到整曲。过渡点附近的精细匹配由
    # render 的锚点选择负责,排序阶段还不知道锚点会落在哪。
    # 用 getattr 兼容测试 mock(没有这些字段);真实 TrackAnalysis 一定有。
    timbre = 0.0
    ta = getattr(a, "clip_timbre", None)
    if ta is None:
        ta = a.timbre
    tb = getattr(b, "clip_timbre", None)
    if tb is None:
        tb = b.timbre
    if ta is not None and tb is not None:
        from autodj.analyze import spectral_distance
        timbre = spectral_distance(ta, tb)

    # 分轨比例:vocals / bass / drums 三轨相对整混的电平。demucs 直接给、
    # 跨曲可比,是比整曲 MFCC 稳定得多的风格指纹(trap 的 bass+drums 主导、
    # 人声被压在底下;boom bap 的 drums+vocals 接近;R&B vocal-led 的人声
    # 接近整混)。已选片段的比例来自 curves 的逐小节中位 —— 那是该片段
    # 真正在响的东西,不是整曲平均。
    stem = 0.0
    sa = getattr(a, "clip_stem_ratio", None)
    sb = getattr(b, "clip_stem_ratio", None)
    if sa is not None and sb is not None:
        stem = float(np.sqrt(np.mean((sa - sb) ** 2)))

    # 9 维律动与伴奏风格距离：与 style.py 筛歌使用同一把尺子，
    # 在排序阶段就让律动和伴奏相近的曲目靠近（如 Passionfruit 靠向 The Weekend），
    # 而不压过 tempo 舒适区约束。
    style_dist = 0.0
    za = getattr(a, "clip_style", None)
    zb = getattr(b, "clip_style", None)
    if za is not None and zb is not None:
        style_dist = float(np.sqrt(np.mean((za - zb) ** 2)))
        timbre_w = 1.0
    else:
        timbre_w = 1.5

    # CLAP 曲风语义距离：同子流派内（≤0.28）温和，跨子流派（如 R&B-Slow ↔ HardTrap，>0.38）
    # 陡增惩罚，推动排序把同曲风曲目自然聚团、由桥梁曲平滑过渡。
    from autodj.analyze.genre import genre_distance
    gd = genre_distance(a, b)
    genre_cost = 0.0
    if gd is not None:
        genre_cost = gd * 3.5 + max(0.0, gd - 0.35) * 14.0

    # 人声唱腔连贯度（旋律演唱 vs 干硬说唱）：30 对真实实时试听反馈中 AUC=0.738，
    # 5/5 非 blend 负面案例均落在 |Δvocal_tonal| >= 0.31。超过 0.30 后施加陡增惩罚，
    # 让旋律唱腔曲与硬核说唱曲各自成团、避免生硬来回跳跃。
    vt_cost = 0.0
    vta = getattr(a, "vocal_tonal", None)
    vtb = getattr(b, "vocal_tonal", None)
    if vta is not None and vtb is not None:
        vtd = abs(float(vta) - float(vtb))
        vt_cost = vtd * 2.5 + max(0.0, vtd - 0.30) * 6.0

    # 对用户明确 👍 认可过的衔接给予温和奖励（不压过舒适区变速约束）
    liked_bonus = -1.2 if pair_accepted(a.name, b.name) else 0.0

    # 加权:tempo(3.0) + 曲风连贯(genre_cost) + 唱腔连贯(vt_cost) + 音色/9维律动 + 分轨比例 + 响度与置信度
    return max(
        0.0,
        tempo * 3.0 + genre_cost + vt_cost + timbre * timbre_w + style_dist * 0.75
        + stem * 1.0 + loudness + unreliable * 0.5 + liked_bonus,
    )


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
