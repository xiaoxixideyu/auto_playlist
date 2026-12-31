"""混音渲染。

每首歌只放一个片段(`autodj.clip`),片段之间用分轨过渡(`autodj.blend`)。
过渡的做法:把 A 的尾巴沿 S 曲线变速到 B 的速度,让两边小节线对齐,然后
按轨交接 —— 人声一次只有一个,低频一次只有一边。

关键不变式:`cur_origin` 是「当前末尾那首歌的本地时刻 0 落在成品的哪一秒」。
拿歌曲本地时间轴去定位成品位置是错的 —— 成品会持续增长,而且每首歌的尾巴
都被变速过,两个时间轴并不重合。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
import pyloudnorm
import pyrubberband

from autodj.parallel import submit, worker_limit
from autodj.performance import count, measure
from autodj import blend, dynamics, render_cache, tempo
from autodj.analyze.stems import has_stems, slice_stems, slice_vocals
from autodj.analyze.harmony import local_compatibility
from autodj.analyze.rhythm import beat_shift, local_beat_alignment
from autodj.arrangement import arrange_passages
from autodj.clip import Clip, first_hot_end
from autodj.clip_cache import clip_levels
from autodj.handoff import (backing_dropout_cost, double_drop_cost, entry_gain, phrase_entry,
                           plan_vocal_space, restrain_rendered_entry, rhythm_break_cost,
                           rhythm_handoff, short_peak_level, vocal_events, vocal_pickup,
                           vocal_present_near_exit, vocal_release)
from autodj.preferences import accepted_recipe
from autodj.phrases import (complete_phrase, exit_gain, protect_entry, recording, select_exit,
                            space_vocals, vocal_gain)
from autodj.sequence import stretch_ratio
from autodj.types import TrackAnalysis, Transition

TRANSITION_BARS_MIN = 8       # ramp 长度下限(小跳变)
TRANSITION_BARS_MAX = 24      # ramp 长度上限(大跳变)
COMFORT_ZONE_PCT = 6.0        # CDJ ±6% 舒适区,超出此阈值按幅度拉长 ramp
EXIT_CANDIDATES = 24          # 每处过渡在 A 上考察多少个候选退出点。
# 12 太窄:片段从 28 拉到 46 小节时候选数不变,21/34 处 A 还在句中就被交出去。
# 放宽到 24 后,21 处 sustained 里有 13 处能在更宽窗口里找到「已收句 + 乐句头
# + 鼓在响」的替代(v50 诊断 F4);再放宽到 48 只多 2 处,边际收益递减。
TAIL_BARS = 2                 # 过渡须在片段结束前这么多小节完成
MAX_GAIN_DB = 12.0            # 逐首增益的上限,别把安静的歌连底噪一起推上来
DIP_PENALTY = 1.2             # 「退到自己的死尾巴上」的罚,单位是 dB 的倍数

# 电平测量窗的地板(秒)。选锚点和算补偿时量"将要叠在一起的那段"的电平,
# 不能只量 crossfade 那几小节 —— 人耳按十几秒判,而 fade 窗常落在一小段
# 安静嘴上(实测窗内 −26.7dB、之后 10 秒 −11.9dB,差 15.2dB)。窗至少取
# 12 秒,锚点与补偿看到的就是耳朵听到的那个电平。
LEVEL_WINDOW_SEC = 12.0

# `_first_rap_entry` 的进入点电平一致性:B 的进入窗(≥LEVEL_WINDOW_SEC)
# 不得比 B 自己片段的中位电平低超过这么多 dB。低更多说明落进了 intro /
# 安静头,那是让 verify_mix 报 +9dB 的 4:07 型失败 —— 该换一个进入点,
# 而不是在锚点上硬补(曾试图把 quiet 头拉到中位,需 +12.8dB,被上限夹掉)。
ENTRY_LEVEL_MAX_DB = 8.0

# 进入点之后至少要剩这么多小节给退场过渡。退场要放得下 ramp(最少
# TRANSITION_BARS_MIN)+ 退场 crossfade + TAIL_BARS,而进场 crossfade 又
# 占掉最前面 fade 小节。不够时退场会被排到 clip.end 之外 —— Redbone 实测
# 整个片段最后只剩 3 秒。16 覆盖 8 小节 ramp + 4 小节 crossfade 的常见配置。
MIN_ENTRY_TAIL_BARS = 16

# hiphop 的乐句是 4 小节(8/16 是它的倍数)。退出点已经强偏好乐句边界,而进入点
# 一直只要求「有人声的第一个 downbeat」—— 实测 v43 的 34 处过渡里,退出点
# 34/34 落在乐句头,进入点只有 6/34,28 处是「拍对上了但 B 从一句中间进来」。
# 那正是用户报的「明显不搭、硬切」:鼓没错,但 A 在收句、B 从半句起头,
# 听感不是换段而是跳轨。
PHRASE_BARS = 4

# 为了落在乐句头,允许把进入点往后推多少小节。一个 4 小节的乐句最多要等 3 小节
# (约 10 秒),再往后就会推出 rap 的开头、变成「串到中段」——那是这个函数原本
# 要避免的东西,两害相权取其轻。
ENTRY_PHRASE_MAX_SHIFT = 3

# phrase_drop 的 2 小节是「快速落下」而不是固定秒数。B 如果是 60~70 BPM,
# 两小节会变成 7~8 秒,而 A 侧同一个窗口可能只有 4 秒 —— 这不是快速 drop,
# 是把 B 的整段满功率压进 A 的尾巴,正是 v44 22:13 那处 6.9dB 跳变的结构条件。
# 超过这个秒数即使在乐句头也走 drum_bridge,让鼓和旋律有时间交接。
PHRASE_DROP_MAX_SEC = 6.0

# B 若在 phrase 头立即起句,A 的 crossfade 里仍有主唱就不能 phrase_drop。
# 这不是「人声重叠越少越好」的通用评分(那个已在历史反馈上证伪),而是一个
# 方向性约束:不要在 A 的一句还没收完时用快速 drop 把主唱强行换人。该项只在
# B 确实立即起句时,用于在已有的合格 A phrase exit 中优先选收句的位置。
A_VOCAL_TAIL_PENALTY = 2.0
SEG_GAIN_MAX_DB = 6.0         # 分段增益补偿的上限。再大就该换锚点而不是硬推
SEG_GAIN_TRIM_DB = 2.0        # 锚点已选在常规电平上,补偿只做小幅残差修正
SEG_GAIN_BARS = 32            # 补偿退回原样的长度(小节)
SEG_GAIN_KEEP = 0.6           # 退不回到 0,保留这个比例

# 逐首增益里人声电平占的权重,余下给整混 LUFS。0.5 是量出来的:在 0~0.7 上
# 扫过一遍,人声极差随权重下降(10.8→3.2dB)而整混 LUFS 极差上升(0.5→7.5dB),
# 两条曲线在 0.50 交叉,较差的那个取到最小值 5.4dB。
#
# 扫的时候整混一定要用真 LUFS 而不是逐小节 RMS:RMS 不做 K 加权,808 猛的歌
# 会被读得比听感响得多(同一批素材上 RMS 极差 8.3dB 而 LUFS 只有 5.3dB),
# 拿它扫出来的最优点会偏。
# …但 0.5 实测是错的,已改回 0。那个扫描把「整混极差」和「人声极差」当成同等
# 重要来取最小值,而它们的代价根本不对称:整场里某首人声轻 3dB 只是不够突出,
# 而过渡处整混跳 10dB 是明显的「切歌」。按 0.5 渲出来,In My Feelings 的整混
# 成了全场最响(-8.1dB)而人声仍是全场最轻(-23.2dB) —— 推人声把它的 808
# 一起推上去了,两头都更糟,13:34 那处整混跳了 +10.4dB。
#
# 根因是这首歌**没有**一个正确的整体增益:它的人声/整混比是 -17.4dB,而其余
# 十首在 -4.1 ~ -10.3dB,次低的也差它 7.1dB。标量增益动不了曲内的配平,
# 要动就得动分轨 —— 见 `vocal_lift`。
# …回到非零,但只在 `vocal_lift` 的曲内配平**之后**才成立。
#
# 关键是顺序。v19 直接扫权重、没先配平,两个目标是对立的:最优点 0.50 处两者
# 都只能到 5.4 dB,而且渲出来 In My Feelings 整混最响、人声最轻。原因是那时
# 各曲的人声/整混比相差 13 dB,按人声推就必然把伴奏一起推。
#
# 先用 `vocal_lift` 把比值抹平(全场收进 -9.6 ~ -4.1),对立就消失了:同一次
# 扫描下 0.4 处两者**同时**到 2.3 dB,而且 0~0.4 区间里两条曲线一起下降。
# 比值一致之后「对齐人声」和「对齐整混」指的几乎是同一件事。
VOCAL_WEIGHT = 0.4

# 人声电平比整混低十几 dB,直接加权会把混合值整体拉低。减掉这个偏置让两个量
# 大致同量级,于是加权结果仍然是「dB 电平」,可以和另一侧直接相减。
_VOC_OFFSET = -8.0

# 各曲整混电平相对全场中位的允许偏差。1.5dB 意味着任意两首最多差 3dB,
# 而 verify_mix 的电平跳变阈值是 6dB —— 留一倍余量给曲内起伏。
MIX_SPREAD_DB = 1.5

# 曲内人声/伴奏配平的上限(dB,指两者的**比值**变化)。
#
# 原来设 5.0,理由是「再多会把分离残留一起放大」—— 那是猜的,而且猜错了。
# 实测 In My Feelings 的人声轨在唱的时候 -21.0 dB、静默时 -59.6 dB,动态范围
# 38.6 dB,分离得很干净。整体推 8 dB 后静默段仍在 -51.6 dB,听不见。
# 5.0 的上限让这首歌只修了 5 的 7,用户反馈仍然「声音太小」。
VOCAL_BALANCE_MAX_DB = 8.0

# 比值变化里由「压伴奏」承担的比例,其余由「推人声」承担。
#
# 两头分摊而不是只推人声:In My Feelings 的整混是全场最响的(-8.8 dB)而人声
# 是最轻的,压它的伴奏能同时修好这两件事,而且需要的人声推量减半 —— 推得越少,
# 分离残留的风险越小。
BALANCE_CUT_SHARE = 0.4


def _singing_bars(curves: "BarCurves", idx: np.ndarray) -> np.ndarray:
    """返回 `idx` 里「在唱」的小节下标:人声电平 ≥ 该段自己 60 分位的那部分。

    旧的口径用**全部小节**的 `median(vocal_db) − median(rms_db)` 量「人声埋得多深」,
    对有大段无人声的曲子是错的:中位数量的是「有多少段没人唱」,而不是「人声
    在唱的时候比整混低多少」。实测 ICEMAN 用全片段中位被推 +3.7dB 人声(它在唱时
    是 −4.1,本来就够突出),God's Plan 真需要 +3.0 却没拿到;Passionfruit
    −32.3dB 的中位是纯假象,它在唱时是 −9.9。

    在唱小节用「该段自己 60 分位」做门限:跨曲可比(每首歌的分母是它自己),
    不会因为某首 intro 长就被判无人声。和 `phrase_offset` 用置换对照定阈值是
    同一个思路 —— 用曲目自身的分布当参考,不假设一个绝对 dB。
    """
    if not len(idx):
        return idx
    v = curves.vocal_db[idx]
    thr = float(np.percentile(v, 60))
    return idx[v >= thr]


# pyloudnorm.Meter 构造慢,缓存按采样率复用(渲染只一个 sr)。
_meter_cache: dict[int, "pyloudnorm.Meter"] = {}


def _clip_lufs(a: TrackAnalysis, c: "Clip", meter) -> float:
    """clip 段的真 LUFS。比整曲 LUFS 更接近耳朵在成品里听到的电平。

    clip 段常常比整曲静(God's Plan clip 段比整曲静 3.5dB —— 选段落在 verse
    而整曲含更响的 chorus)。按整曲对齐管不了这个落差,正是 v51 电平跳变的
    主因。段长不足 1 秒 pyloudnorm 会返回 -inf,退回整曲 LUFS。
    """
    if a.audio is None or c is None:
        return a.loudness
    i0 = max(0, int(c.start * a.sr))
    i1 = min(len(a.audio), int(c.end * a.sr))
    if i1 - i0 < a.sr:
        return a.loudness
    if a.levels is not None and (a.levels.start, a.levels.end) == (c.start, c.end):
        return a.levels.lufs
    v, a.levels = clip_levels(a, c, i0, i1, meter)
    return v if np.isfinite(v) else a.loudness


def _match_gains(analyses: list[TrackAnalysis],
                 clips: list[Clip] | None = None) -> list[float]:
    """把每首歌的响度对齐到全 set 的中位数,返回各自的线性增益。

    成品最后会整体归一到目标响度,但那只管总电平,管不了曲间落差 ——
    一首 -15.9 LUFS 接一首 -8.3 LUFS,过渡处就是硬跳 8dB。DJ 台上这一步叫
    gain staging,要在混之前做。基准取中位数:这样一半被推、一半被拉,
    单首的幅度最小,推得过猛会把底噪和母带压缩的呼吸声一起放大。

    **mix 用 clip 段的真 LUFS,不是整曲 LUFS。** 早期版本用整曲,但 clip 选段
    常常比整曲静(God's Plan clip 段比整曲静 3.5dB)或响,按整曲对齐后 clip 段
    仍差几 dB —— 这正是 v51 verify_mix 报的电平跳变主因(见 AGENTS「v51 诊断
    发现」)。改用 clip 段 LUFS 后,对齐的就是耳朵实际听到的段。

    口径仍用真 LUFS 而非逐小节 RMS:RMS 不做 K 加权,808 猛的歌会被读得比听感
    响得多(AGENTS 已验证)。
    """
    if clips is not None and len(clips) == len(analyses):
        meter = _meter_cache.get(sr := analyses[0].sr)
        if meter is None:
            meter = pyloudnorm.Meter(sr)
            _meter_cache[sr] = meter
        mix = np.array([
            _clip_lufs(a, c, meter) if a.audio is not None and c is not None
            else (a.loudness if np.isfinite(a.loudness) else np.nan)
            for a, c in zip(analyses, clips)
        ], dtype=float)
    else:
        mix = np.array([a.loudness if np.isfinite(a.loudness) else np.nan
                        for a in analyses], dtype=float)
    if not np.isfinite(mix).any():
        return [1.0] * len(analyses)

    # 人声电平。只对齐整混 LUFS 是不够的:实测 v18 对齐后各片段整混只差
    # 0.4 dB,而**人声**电平仍横跨 10.8 dB(-26.5 ~ -15.7)。耳朵跟着人声走,
    # 于是听感就是「这首人声太小」「那首显得响」。In My Feelings 的人声比
    # 整混低 17.5 dB(其余 10 魩在 -4.1 ~ -10.3),鼓和 808 把人声压在底下。
    #
    # 口径用「在唱小节」(`_singing_bars`)而不是全部小节的中位 —— 后者对
    # 有大段无人声的曲子量的是「没人唱的段数」,而不是「人声埋得多深」,
    # 实测把 ICEMAN 推了不该推的 +3.7dB、God's Plan 该推的没推到
    # (v50 诊断 F8)。
    voc = np.full(len(analyses), np.nan)
    for i, a in enumerate(analyses):
        if a.curves is None:
            continue
        c = clips[i] if clips else None
        idx = (a.curves.bars_in(c.start, c.end) if c is not None
               else np.arange(len(a.curves)))
        sing = _singing_bars(a.curves, idx)
        if len(sing):
            v = float(np.median(a.curves.vocal_db[sing]))
            if v > -110.0:                 # -120 是「这一轨是空的」的哨兵值
                voc[i] = v

    # 两个量各自对本 set 的中位数取偏差,再按权重相加。都是 dB 偏差,可以直接
    # 加权 —— 纯按人声对齐会把鼓声猛的歌整体推上去(In My Feelings 要 +6dB,
    # 连鼓带 808 一起上,它就成了全场最猛的一首),所以只走一半。
    d_mix = np.where(np.isfinite(mix), float(np.nanmedian(mix)) - mix, 0.0)
    w = VOCAL_WEIGHT if np.isfinite(voc).sum() >= 2 else 0.0
    d_voc = np.where(np.isfinite(voc), float(np.nanmedian(voc)) - voc, 0.0) if w else 0.

    db = (1.0 - w) * d_mix + w * d_voc

    # 加权之后要**限制整混电平的残余离散**。按混合量对齐会让纯整混自由漂移:
    # 实测 VOCAL_WEIGHT=0.4 时 Mrs Officer 落在 -13.4dB 而 In My Feelings 在
    # -9.0dB,相邻两首差 4.5dB —— 全场唯一一处超 4dB,正好是 verify_mix 连着
    # 五版报不通过的 14:27。那处的两个锚点各自都在本曲中位的 0.1dB 内,
    # 换任何锚点判据都修不动,因为差的是**整首歌**的电平,不是窗口的选择。
    #
    # 做法是把每首的整混电平夹在全场中位的 ±MIX_SPREAD_DB 内,超出就往回拉。
    # 这样人声仍然对齐(那是主要目标),而整混的漂移有上界。
    mix_after = mix + db
    ref_mix = float(np.nanmedian(mix_after))
    for i, v in enumerate(mix_after):
        if not np.isfinite(v):
            continue
        over = v - ref_mix
        if abs(over) > MIX_SPREAD_DB:
            db[i] -= over - np.sign(over) * MIX_SPREAD_DB

    return [10.0 ** (float(np.clip(x, -MAX_GAIN_DB, MAX_GAIN_DB)) / 20.0) for x in db]


def vocal_lift(analyses: list[TrackAnalysis],
               clips: list[Clip] | None = None) -> list[tuple[float, float]]:
    """每首歌**曲内**要把人声提多少 dB,才和全 set 的人声/整混比一致。

    这是标量增益做不到的那一半。整体增益只能同时推整首(人声、鼓、808 一起),
    而问题出在配平:In My Feelings 的人声比整混低 17.4dB,其余十首在
    -4.1 ~ -10.3dB。推整首会让它的 808 变成全场最猛,推人声轨才对症。

    只提不压:压别人的人声会让那些歌变闷,而且分离残留在压的时候会露出来
    (伴奏里那份漏出去的人声不会跟着变小,比例一变就听得出)。
    """
    rel = np.full(len(analyses), np.nan)
    for i, a in enumerate(analyses):
        if a.curves is None:
            continue
        c = clips[i] if clips else None
        idx = (a.curves.bars_in(c.start, c.end) if c is not None
               else np.arange(len(a.curves)))
        if not len(idx):
            continue
        # 在唱小节里量「人声比整混低多少」。全片段中位会拿无人声段把值拉低,
        # 量的是「有多少段没人唱」,而不是「人声埋得多深」—— 实测 ICEMAN
        # 因此被推 +3.7dB(它在唱时 −4.1,本就够突出)、God's Plan 该推的没推到
        # (v50 诊断 F8)。
        sing = _singing_bars(a.curves, idx)
        if not len(sing):
            continue
        v = float(np.median(a.curves.vocal_db[sing]))
        if v > -110.0:
            rel[i] = v - float(np.median(a.curves.rms_db[sing]))
    if np.isfinite(rel).sum() < 2:
        return [(0.0, 0.0)] * len(analyses)

    ref = float(np.nanmedian(rel))
    out = []
    for r in rel:
        if not np.isfinite(r):
            out.append((0.0, 0.0))
            continue
        # 只往「人声偏轻」的方向修。反方向(人声本来就突出)不动 —— 压那些歌的
        # 人声会让它们变闷,而且伴奏里漏出去的那份人声不会跟着变小,比例一变
        # 就听得出来。
        need = float(np.clip(ref - r, 0.0, VOCAL_BALANCE_MAX_DB))
        out.append((need * (1.0 - BALANCE_CUT_SHARE), -need * BALANCE_CUT_SHARE))
    return out


def _lift_span(audio: np.ndarray, path: Path | None, sr: int, t0: float, t1: float,
               bal: tuple[float, float]) -> np.ndarray:
    """把 [t0, t1) 的人声乘 gv、伴奏乘 gi(`bal` 是这两个的 dB)。

    恒等式:`整混×gi + 人声×(gv − gi)`。整混已经含了一份人声,乘 gi 之后那一份
    是 gi 倍,再补上差额就得到 gv 倍,而伴奏正好是 gi 倍。

    好处是**伴奏从不需要被重建**。若改成「伴奏×gi + 人声×gv」,伴奏得用
    `原混 − 三轨` 算出来,那条路要担分离误差;这里伴奏始终是原始样本的线性缩放,
    逐样本精确。
    """
    seg = audio[max(0, int(t0 * sr)):int(t1 * sr)].astype(np.float32)
    gv, gi = bal
    if (abs(gv) < 0.05 and abs(gi) < 0.05) or path is None or not len(seg):
        return seg
    lv, li = 10.0 ** (gv / 20.0), 10.0 ** (gi / 20.0)
    voc = slice_vocals(path, audio, sr, t0, t1)
    n = min(len(seg), len(voc))
    return (seg[:n] * li + voc[:n] * (lv - li)).astype(np.float32, copy=False)


def equal_power_fade(n: int) -> tuple[np.ndarray, np.ndarray]:
    """等功率交叉淡化曲线。线性淡化在中点的合成功率会掉约 3dB。"""
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)


def _stretch(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """保持音高的恒速变速，供变速诊断工具构造对照。"""
    if abs(rate - 1.) < tempo.BYPASS or not len(audio):
        return audio
    return _restore_level(audio, tempo.process(audio, sr, round(len(audio) / rate)))


def _restore_level(src: np.ndarray, out: np.ndarray) -> np.ndarray:
    """把变速后的段落拉回变速前的 RMS。

    rubberband 会让电平掉下来,而且**掉多少不是常数**:实测同一批素材上
    Mrs Officer 掉 2.8dB、Wanna Kick It 只掉 0.36dB,倍率从 0.90 到 1.10 之间
    几乎不影响掉的量 —— 所以这不是拉伸幅度的副作用,而是随素材而异的增益,
    没法用一个常数补,只能逐段量。

    这就是「过渡处能听出切歌」的真正病因,也是为什么 verify_mix 在每个版本、
    每一处过渡上报的跳变**全都是正的**:A 的尾巴总要经过 ramp,B 从来不经过。
    实测 14:27 那处 A 的素材本身是 -13.5dB(和本曲中位一致)、成品里的 ramp 段
    却只有 -22.8dB,而 crossfade 之后 B 到了 -13.7dB —— 于是听感是 A 先陷下去
    一块,然后 B 砸上来。
    """
    if not len(src) or not len(out):
        return out
    a = float(np.sqrt((src.astype(np.float64) ** 2).mean()))
    b = float(np.sqrt((out.astype(np.float64) ** 2).mean()))
    if a <= 1e-9 or b <= 1e-9:
        return out
    return (out * (a / b)).astype(np.float32)


def _outgoing(ramp: np.ndarray, tail: np.ndarray, sr: int, rate: float,
              tail_frames: int, *, frozen: bool = False,
              shift_sec: float = 0.,
              timing: render_cache.StretchTiming | None = None) -> tuple[np.ndarray, np.ndarray]:
    """渐变速与施过分轨包络的 A 尾段一次连续变速，按映射里的目标帧拆开。

    在交接起点重启变速器会丢失前半段的相位和瞬态上下文。两段独立恢复
    RMS 还会令同一声鼓突然变响。B 不参加这次变速，仍按自己的网格入场。
    """
    if abs(rate - 1.) < tempo.BYPASS:
        return ramp, tail
    mapping = tempo.ramp_map(len(ramp), sr, rate)
    if frozen:
        # 仅用于复现已试听认可的旧配方，包括当时的 R3 量化和分段方式。
        seg = pyrubberband.timemap_stretch(ramp, sr, mapping.tolist(), rbargs={'-3': ''})
        out = pyrubberband.time_stretch(tail, sr, rate, rbargs={'-3': ''})
        return _restore_level(ramp, seg), _restore_level(tail, out)
    split = int(mapping[-1, 1])
    src = np.concatenate((ramp, tail)).astype(np.float32, copy=False)
    dest = split + tail_frames
    mapping = np.vstack((mapping, [len(src), dest]))
    mapping = tempo.shift_handoff(mapping, round(shift_sec * sr))
    out = _restore_level(src, render_cache.stretch(src, sr, dest, mapping, timing))
    # 入口仍接原速原声。前 12ms 的速度差可忽略，让变速器平滑接管，
    # 避免把首个分析帧的淡入/相位差接到非零的干声上。
    m = min(int(.012 * sr), len(ramp), split)
    if m > 1:
        wet = blend._smoothstep(np.linspace(0., 1., m))[:, None]
        out[:m] = ramp[:m] * (1.-wet) + out[:m] * wet
    return out[:split], out[split:]


def _ramp_bars(ratio: float) -> int:
    """按变速幅度决定 **ramp** 长度(只有 A 在响的那段)。

    小跳变 8 小节就够;大跳变要摊长,不然听感是「一段很急的变速」。
    实测 +15% 在 8 小节内滑完会被听成赶,拉到 18 小节后可接受。
    """
    pct = abs(ratio - 1.0) * 100.0
    if pct <= COMFORT_ZONE_PCT:
        return TRANSITION_BARS_MIN
    grow = (pct - COMFORT_ZONE_PCT) / (20.0 - COMFORT_ZONE_PCT)
    return min(TRANSITION_BARS_MIN + int(grow * (TRANSITION_BARS_MAX
                                                 - TRANSITION_BARS_MIN)),
               TRANSITION_BARS_MAX)


def _vocal_timing(curves: "BarCurves", t0: float, t1: float,
                  lift_db: float = 0.0) -> tuple[bool, str]:
    """主唱时序:窗口内人声是否立即完整存在,或快速淡去 / 延后起入。

    返回 (主唱活跃, 时序描述)。不是"人声重叠评分",而是回答操作性事实:
      - A 在实际 crossfade 内仍留有完整主唱吗?
      - B 从窗口第 0 秒就有完整主唱吗,还是有延后?

    选型保留窗口中位数对“主导主唱”的判据,再补回中位数会漏掉的短尾词。
    精确起音/收尾另读vocal_events,不能把远处一个短词也判成整窗持续主唱。
    """
    f=curves.frames_in(t0,t1)
    if len(f)<4:
        return False,'unknown'
    v=f+lift_db
    head=float(np.median(v[:min(16,len(v)//2)]))
    tail=float(np.median(v[min(16,len(v)//2):])) if len(v)>16 else head
    if head>-22. and tail>-22.:
        return True,'sustained'
    if head>-22. and tail<head-8.:
        return True,'clearing'
    if head<-30. and tail>-22.:
        return True,'delayed'
    if tail>-22.:
        return True,'sustained'
    event=vocal_events(curves,t0,t1,lift_db,floor_db=-22.)
    if event['active'] and event['onset_sec']<.4 and event['last_sec']<.8:
        return True,'clearing'
    return False,'absent'


def _b_entry_role(b: "TrackAnalysis", b_start: float, bars: int = 2) -> str:
    """B 进入段的角色:B 的 phrase 头里**有什么**,决定该用什么手法。

    乐句头只是「节拍对上了」,不等于「这里适合用这套手法」。B 的头是纯鼓 /
    有人声起音 / 空拍,续下去的对策完全不同 —— 用户反馈后段 7 连 drum_bridge
    的根因就是只判断了「能否接」没判断「为什么这样接」。用已有的分轨曲线分:
      vocal 段(人声起音) —— 适合 phrase_drop(A 让位、B 落句)或紧切;
      纯鼓段              —— 适合 bass_swap(B 的鼓分层进,和 A 鼓逐步交接);
      空拍段              —— 两边都没有要立即交给对方的,慢 blend 最稳。
    """
    idx = b.curves.take(b_start, bars)
    if not len(idx):
        return "sparse"
    voc = float(np.median(b.curves.vocal_db[idx]))
    drum = float(np.median(b.curves.rhythm()[idx]))
    if voc > -25.0:
        return "vocal"
    if drum > -30.0:
        return "instrumental"
    return "sparse"


def _pick_technique(a_pct: float, b_pct: float, ratio: float = 1.0,
                    a_drums_db: float = -20.0, b_drums_db: float = -20.0,
                    a_mix_db: float = -15.0, b_mix_db: float = -15.0,
                    b_on_phrase: bool = True,
                    b_bar: float = 0.0,
                    b_role: str = "instrumental",
                    a_tail_active: bool = False,
                    b_immediate_vocal: bool = True,
                    a_tail_phase: str = "absent",
                    recent: list[str] | None = None,
                    allow_phrase_drop: bool = True) -> tuple[int, str]:
    """按素材相性、B 的进入角色、主唱时序和最近序列选手法,返回 (fade 小节数, 手法)。

    v45 的问题用一句话说:手法选择退化成「phrased_drop 条件不满足就
    drum_bridge」,后段 7 连 drum_bridge —— 每一处单独不坏,连起来就是一台
    自动混音。v46 的 bass_swap 修掉了鼓和低频,但 phrase_drop 仍在人声未收句
    时把旧主唱强行关掉(22:42 Fade → TINTS)。这里四层递进:

    1. 主唱安全:phrase_drop 只在 A 已收句 + B 立即起句时用;否则 A 还在唱、
       又把它掐断,听成切歌。
    2. 角色:先问 B 这个 phrase 头是鼓是词还是空拍(vocal→落句/紧切,
       纯鼓→分层鼓桥,空拍→慢 blend)。
    3. 相性:phrase_drop 只在「A 满鼓 + B 满鼓 + 电平匹配 + B 在乐句头 +
       B 是小节」时用 —— 这些是 v17 用户说好的那处的条件。
    4. 序列约束:同一种手法最多连续 2 次。连续之后的优先候选换成同角色下
       可接受的另一种手法 —— 让后半场有变化,而不是学会系统的固定行为。
    5. 大变速 >10% 仍走 blend:A 的尾巴必须先 ramp 到 B 的速度,不能瞬切。
    """
    pct = abs(ratio - 1.0) * 100.0
    if pct > 10.0:
        return 4, "blend"
    a_drums_on = a_drums_db > -30.0
    b_drums_on = b_drums_db > -30.0
    level_match = abs(a_mix_db - b_mix_db) < 4.0

    # 角色 → 手法:先定「这一段该用什么」。
    #
    # 关键判断在 A 的鼓:**A 的满鼓还在响时,B 的任何进场都不能把整套鼓从第 0 秒
    # 满功率压进来** —— 那正是 v45 后段 7 连 drum_bridge 的根因。此时只有两个
    # 出口:phrase_drop(B 满足一切砸进来的条件,A 快速让位)或 bass_swap(B 的
    # 鼓由高频 percussion 起、主 kick 延后,和 A 逐步交接)。A 的鼓已经停了
    # (breakdown / 清场)时,才让 B 干净落地(tight / blend)。
    #
    # v46 → v47:增加主唱安全前提。phrase_drop 必须 A 已收句 + B 立即起句,
    # 否则听成切歌。"A tail active + B immediate vocal" 路由到专门的
    # vocal_handoff,不走 bass_swap 的快速主唱换边。
    if b_role == "sparse":
        # 空拍:没有要立即交给对方的鼓/词,慢 blend 让 A 让位最稳
        tech = "blend"
        fade = 4
    elif a_tail_active and b_role == "vocal" and not b_immediate_vocal:
        # A 仍在收句、B 虽然这两小节总体有人声但不是从入口立刻起句 →
        # 不要提前把 B 的词推上来,保留 A 尾句并用 blend 等 B 自己的起音。
        # 这是 v46 好案例 ICEMAN → Ice Frozen 的结构;v47 第一版把它误路由到
        # vocal_handoff / bass_swap,反而破坏了原本自然的长交接。
        tech = "blend"
        fade = 4
    elif a_drums_on:
        # A 的满鼓还在响 —— 不能让 B 的整套 beat 提前硬塞进来
        if (allow_phrase_drop and b_role == "vocal" and b_drums_on and level_match and b_on_phrase
                and (b_bar <= 0.0 or 2.0 * b_bar <= PHRASE_DROP_MAX_SEC)
                and not a_tail_active and b_immediate_vocal):
            # B 是人声起音 + B 满鼓 + 电平匹配 + 乐句头 + 短句
            # **且 A 已收句、B 立即起句** → B 直接砸进来,A 在一小节内让位。
            # 这是 v17 用户说好的那处的条件 + v47 的主唱安全条件。
            tech = "phrase_drop"
            fade = 2
        elif a_tail_active and b_immediate_vocal:
            # A 主唱还在、B 主唱也立刻进 → 专门的主唱交接,不是快速换边。
            #
            # 再按 A 尾句的时序分两路(v50 诊断 F4):
            #   "clearing" —— A 正在收句(前半在唱、后半降 8dB),用 vocal_handoff
            #      让 A 自然收完,B 在 VOCAL_HANDOFF_U 后接上。
            #   "sustained" —— A 一直唱不肯收,素材里没有干净的收句出口,
            #      用 echo_throw:把 A 的最后一句叠回声散掉,不硬闸(v50 试听
            #      确认这 7 对硬出口歌 echo_throw 比 vocal_handoff 顺)。
            #
            # echo_throw 的隐含前提:A 散掉时 B 只铺底(B 鼓轻)。若 B 鼓重 + B
            # 立即起句,A 的回声会叠在 B 完整 beat 上 + B 主唱,三层打架(用户
            # 报 #25 Young Thug→Anderson .Paak「很不搭」)。此时若 A 鼓在响
            # 且明显比 B 鼓轻(A 弱 beat 没法主导交接),改走 bass_swap:B 鼓分层
            # 进、主 kick 延后,A 弱鼓自然退、A 人声在 phrase 头让位 —— 鼓的
            # 交接连续,不会三层叠。A 鼓已停(< -30)时仍走 echo_throw(A 没
            # beat 要交,B 鼓进得干净);A 鼓不弱(≥ B 鼓)时也保持(A 能主导)。
            if a_tail_phase == "sustained":
                b_heavy_a_weak = (b_drums_on and b_drums_db > -18.0
                                  and a_drums_on and a_drums_db < b_drums_db - 3.0)
                if b_heavy_a_weak:
                    tech = "bass_swap"
                    fade = 4
                else:
                    tech = "echo_throw"
                    fade = 4
            else:
                tech = "vocal_handoff"
                fade = 4
        else:
            # 其余情况(A 的 beat 还在)一律分层鼓桥:B 的鼓从高频 percussion
            # 起、主 kick / bass 延后,与 A 的鼓逐步交接;B 的人在 phrase 头
            # 完整出现。替换掉 drum_bridge 的「B 鼓从第 0 秒满功率压进来」。
            tech = "bass_swap"
            fade = 4
    elif b_role == "vocal":
        if not a_tail_active and b_immediate_vocal:
            # A 的鼓已经停了,B 是人声起音,A 也已收句 → A 已让出舞台,B 干净落地(紧切)。
            # 不用 bass_swap:A 没有鼓要和 B 交接,分层反而拖沓。
            tech = "tight"
            fade = 4
        elif a_tail_active:
            # A 主唱还在,但 A 鼓已停 → blend 让 A 收完
            tech = "blend"
            fade = 4
        else:
            tech = "tight"
            fade = 4
    else:
        # A 停了、B 是纯鼓/器乐 → B 的鼓补上这块空白(分层鼓桥省得硬切)
        tech = "bass_swap"
        fade = 4

    # 序列约束:同一种手法最多连续 2 次。打破连击时换同角色下可接受的候选。
    # v47:主唱安全否决权高于多样性 —— vocal_handoff **仍然豁免**,因为它是
    # 主唱时序的硬否决:在 A tail active + B immediate vocal 的结构下,别的手法
    # 会把 A 的主唱拖到 crossfade 里和 B 主唱并排响。v50 诊断 F3 指出 vocal_handoff
    # 占 16/34(47%),但根因不在豁免 —— 而在 `_b_entry_role` / `b_immediate_vocal`
    # 的判据几乎恒真(31/34 是 vocal)。把入口候选扩到「人声起点前 4/8 小节的
    # 乐句头」(纯鼓进场),`b_immediate_vocal` 自然分叉,vocal_handoff 占比下降;
    # 豁免改成不豁免会让单处的主唱硬切合法化,代价不对称。
    last2 = tuple((recent or [])[-2:])
    if len(last2) == 2 and last2[0] == last2[1] == tech and tech != "vocal_handoff":
        if tech == "bass_swap":
            alt = ("tight", 4) if a_drums_on and b_role == "instrumental" \
                else ("blend", 4)
            tech, fade = alt
        elif tech == "tight":
            tech, fade = "blend", 4
        elif tech == "phrase_drop":
            tech, fade = "tight", 4
        elif tech == "echo_throw":
            tech, fade = "blend", 4
        else:
            tech, fade = "bass_swap", 4
    return fade, tech


def lift_mix_bump(c, t0: float, t1: float, bal: tuple[float, float]) -> float:
    """人声乘 gv、伴奏乘 gi 之后,整混电平变化多少 dB。

    人声和伴奏不相干,功率可加:新功率 = 伴奏功率×gi² + 人声功率×gv²。
    不算这一份的话,选锚点看到的电平和渲染出来的就不一致 —— 配平过的那首歌
    会被判成偏轻,分段补偿再推一次,推成两头都过。
    """
    gv, gi = bal
    if abs(gv) < 0.05 and abs(gi) < 0.05:
        return 0.0
    idx = c.bars_in(t0, t1)
    if not len(idx):
        return 0.0
    m = 10.0 ** (float(np.median(c.rms_db[idx])) / 10.0)
    v = min(10.0 ** (float(np.median(c.vocal_db[idx])) / 10.0), m)
    rest = max(m - v, 0.0)               # 伴奏的功率
    new = rest * 10.0 ** (gi / 10.0) + v * 10.0 ** (gv / 10.0)
    return 10.0 * np.log10(new / m) if m > 0 and new > 0 else 0.0


def _level_of(c, t0: float, t1: float, lift_db: float = 0.0,
              mix_bump: float = 0.0) -> tuple[float, float, float]:
    """[t0, t1) 内的 (人声加权电平 dB, 中位分位, 整混电平 dB)。

    取逐小节电平的**中位数**,不取整段 RMS。RMS 会被窗口里最响的那一小段
    支配:实测 In My Feelings 的退出点前 10 秒里,头 4 秒是 -13dB、后 6 秒
    只有 -29dB(尾巴已经在淡出),整段 RMS 却报 -18dB,把「这里其实已经没
    声音了」整个藏掉 —— 于是渲染以为两侧只差 0.4dB,成品实测跳了 +4.6dB。
    """
    idx = c.bars_in(t0, t1)
    if not len(idx):
        i = int(np.argmin(np.abs(c.bars - t0)))
        idx = np.array([i])
    mix = float(np.median(c.rms_db[idx])) + mix_bump
    voc = float(np.median(c.vocal_db[idx])) + lift_db
    # 和 `_match_gains` 用同一个加权。两边口径必须一致 —— 否则逐首增益按人声
    # 把一首 808 猛、人声轻的歌推上去,而这里按整混 RMS 判它「太响」,过渡处
    # 的补偿又把那份推力抵掉。实测 v19 有两处补偿因此顶到 ±6dB 的上限。
    pct = float(np.median(c.percentile[idx]))
    if voc <= -110.0:                    # 这一轨是空的(合成信号)
        return mix, pct, mix
    lvl = (1.0 - VOCAL_WEIGHT) * mix + VOCAL_WEIGHT * (voc - _VOC_OFFSET)
    # 第三个返回值是**纯整混**电平。挑锚点该用混合量(它更接近听感),但分段
    # 增益补偿必须用纯整混 —— 补偿要抹平的是「整混跳变」,拿混合量算出来的
    # 补偿抹不平它。实测 VOCAL_WEIGHT 一变成非零,14:18 那处就跳了 +6.4dB。
    return lvl, pct, mix


def _pick_exit(grid, clip: Clip, bars: int, fade: int, bar: float,
               floor: float, a_fade_sec: float | None = None, *,
               early_exit: float | None = None,
               stable_only: bool = False) -> list[tuple[float, float, float]]:
    """在 A 的片段里挑候选退出锚点(A 的本地时间轴),返回
    [(退出时刻, 该处本地 bar 长度, ramp 起点)]。

    实时调度预估最后一次退场机会时用 stable_only，不能把兜底的试算点当作可用窗口。

    `floor` 是 A **自己进场的 crossfade 结束**的本地时刻。退出点必须在它之后,
    否则 ramp 会去切一段还没放出来的素材,成品的过渡时刻就不再单调递增 ——
    这不是理论顾虑,v18 第一版实测出现过 2:58 之后接 2:38。

    `a_fade_sec` 是 A 侧 crossfade 源片段的时长(秒)。八度折叠时它**不等于**
    `fade × a_bar`:`a_len = fade × b_bar × ratio`,折掉的 2 的幂要还回长度上。
    旧版用 `bar × fade` 预留,半速/倍速过渡上 5/34 处在音频层面断开 ——
    A 包络中途硬截或 B 中间被剪掉几秒。

    整个 ramp + crossfade 窗口都要落在 tempo 稳定区里:crossfade 期间 A 仍在
    响,它那一段如果换了拍,照样对不上 B。

    ramp 起点钉在网格上:从退出点往回数 `bars` 个小节就是 `ramp_at`。早期用
    `t_exit - bar_period*bars` 算,bar_period 带 10ms 级抖动(3.0000→3.0100),
    累计 8~16 小节后 ramp 起点偏离小节线最大 15.9% —— 变速从半拍外开始。
    """
    local = grid.bars
    if a_fade_sec is None:
        a_fade_sec = bar * fade
    want = clip.end - a_fade_sec - bar * TAIL_BARS
    lo = max(clip.start, floor) + bar * bars
    cand = local[(local >= lo) & (local <= want + bar)]
    if not len(cand):
        if stable_only:
            return []
        # 没有候选:floor 太靠后(此前进入点选得过晚)。退回 clip 末尾附近
        # 的 last resort。可能偏离网格 —— anchor_error 会记下,verify_mix
        # 的锚点检查就真的能失败。
        t0 = float(np.clip(want, max(lo, clip.start), clip.end - a_fade_sec))
        p = grid.bar_period_over(t0, t0 + grid.local_bar_period(t0) * fade)
        return [(t0, p, t0 - p * bars)]

    def _snap(t0: float) -> float | None:
        """t0 往回数 bars 个小节,作为 ramp 起点;放不下返回 None。"""
        i_t = int(np.searchsorted(local, t0, side="right")) - 1
        i_ramp = i_t - bars
        if i_ramp < 0:
            return None
        ramp_at = float(local[i_ramp])
        if ramp_at < clip.start - 1e-6 or ramp_at < floor - bar * 0.1:
            return None
        return ramp_at

    stable = []
    for t0 in cand[::-1]:
        ramp_at = _snap(t0)
        if ramp_at is None:
            continue
        # 小节长度要代表整个区间,不能只看锚点那一瞬间 —— 紧邻 tempo 突变时
        # 后者会取到突变另一侧的值,和后面算比例用的 bpm_over 对不上。
        # 2:1 八度折叠时实际 A 侧窗口长达 a_fade_sec(可能等于 2 × p × fade)，
        # 必须按真实窗口 span 校验 tempo_stable，与 plan_transition 终点检查一致。
        p = grid.bar_period_over(t0, t0 + max(grid.local_bar_period(t0) * fade, a_fade_sec))
        span = max(p * fade, a_fade_sec)
        if grid.tempo_stable(ramp_at, t0 + span):
            stable.append((float(t0), p, float(ramp_at)))
            # 长片段可能整个候选池都在长空段之后。再保留空段前的一个乐句，
            # 让排序有机会在节奏中断以前完成交接。
            if len(stable) >= EXIT_CANDIDATES and (early_exit is None or t0 <= early_exit):
                break
    if stable or stable_only:
        return stable

    # 全都不稳定:退回**偏离最少**的那个,而不是默认位置。早期版本直接取默认
    # 位置,那等于放弃检查 —— 实测一首中途变速的歌因此拿到一个横跨突变点的
    # 窗口,而它前面明明有两百多秒的稳定素材可用。
    scored = []
    for t0 in cand[::-1]:
        ramp_at = _snap(t0)
        if ramp_at is None:
            continue
        p = grid.bar_period_over(t0, t0 + max(grid.local_bar_period(t0) * fade, a_fade_sec))
        span = max(p * fade, a_fade_sec)
        n, bad, run = grid.gap_stats(ramp_at, t0 + span)
        scored.append((bad, run, -t0, float(t0), p, float(ramp_at)))
    scored.sort()
    return [(s[3], s[4], s[5]) for s in scored[:EXIT_CANDIDATES]]


def phrase_offset(c: "BarCurves", t0: float, t1: float) -> int:
    """[t0, t1) 里,乐句头落在 `bar_index % PHRASE_BARS` 的哪一个余数上。

    **不能假定 bar 0 就是乐句头。** 网格给的是小节线,而第一条小节线落在
    intro 的哪一拍是任意的 —— 直接用 `i % 4 == 0` 当乐句头,等于把 3/4 的歌
    判错相位,比不判更糟。

    判据:乐句头那一小节要「重新起势」—— 鼓和人声在那里进来。所以对四个候选
    余数各求一次 `drums_db + vocal_db` 的均值,取最大的那个。

    **带对照**:如果四个余数的分差小于 `_PHRASE_MIN_SPREAD_DB`,说明这首歌在
    这个量上分不开相位(常见于全程铺满的 trap),返回 0 —— 那时下游的乐句偏好
    退化成「任意小节都算乐句头」,即原来的行为,不会比现在更差。
    """
    idx = c.bars_in(t0, t1)
    if len(idx) < PHRASE_BARS * 4:
        return 0
    val = c.rhythm()[idx] + c.vocal_db[idx]
    pos = idx % PHRASE_BARS

    def spread(v: np.ndarray) -> tuple[float, int]:
        m = [float(np.mean(v[pos == o])) if np.any(pos == o) else -np.inf
             for o in range(PHRASE_BARS)]
        return max(m) - min(m), int(np.argmax(m))

    obs, best = spread(val)

    # **对照组**:把同一组数值打乱后重测。用固定阈值是错的 —— 试过 0.5dB,
    # 而纯噪声(每小节 σ=2dB,这批素材的常态)就能造出 1.97dB 的分差、报出一个
    # 假相位。实测那一版在 35 首上把 23 首都判成余数 3,那不是「大家碰巧一致」,
    # 那是 argmax 在噪声上的输出。
    #
    # 阈值必须跟着**这首歌自己的**逐小节起伏走:只有真序分差超过打乱后的
    # 95 分位,才说明「按 4 小节分组」这件事本身携带信息。
    rng = np.random.default_rng(0)
    null = np.empty(_PHRASE_PERMUTATIONS)
    v = val.copy()
    for i in range(_PHRASE_PERMUTATIONS):
        rng.shuffle(v)
        null[i] = spread(v)[0]
    return best if obs > float(np.percentile(null, 95)) else 0


# 打乱多少次来估「没有乐句结构时分差能有多大」。200 次够定 95 分位,而这个函数
# 只在规划阶段每首跑一次(35 首约 0.2 秒),不在渲染热路径上。
_PHRASE_PERMUTATIONS = 200


def _first_rap_entry(b: TrackAnalysis, b_clip: Clip, fade: int,
                     level_check: bool = True) -> float:
    """B 的第一个「有人声」的稳定 downbeat —— 也就是 B 的 rap/verse 起点。

    用户反馈过:希望「A 唱完马上接 B 的 rap 开始那里」。从这种位置进,听感
    是「接下一首的开头」,而不是「串台到中段」。这里直接返回最早的合格点,
    不参与电平匹配 —— 进入点的电平由分段增益补偿处理,不该让电平把进入点
    带去中段。

    判据:
    - 该 downbeat 的**起始那一小节**人声电平 ≥ -22dB。rap 开始处的第一
      小节一定有人在唱( voc_db ≈ -20dB);intro/器乐段的小节 voc_db ≤ -28dB
      (分离残留底噪)。用 `take(t, 1)` 量,不按时间窗 `bars_in(t, t+p)`:后者
      的 p 带 10ms 级抖动(3.0000→3.0100),会多吃进下一个小节,把低音段拖进
      来 —— Redbone 的人声中位 −24.8dB、片段内只有两小节勉强过线,被抖动的
      双小节窗刷掉后,函数一路走到片段最后一个小节(离 clip.end 只有 3 秒)。
    - 进入点之后至少要剩 MIN_ENTRY_TAIL_BARS 小节,否则退场过渡排不下,
      a_floor 会超过 clip.end(Redbone 整段只剩 3 秒就是这个后果)。
    - 进入点前 ≥LEVEL_WINDOW_SEC 的电平窗不得比 B 片段中位低超过
      ENTRY_LEVEL_MAX_DB:低这么多说明落进了 intro / 安静头,听感是"B 很轻"
      (4:07 那处窗内 −26.7dB、之后 −11.9dB,verify 报 +9.2dB)。
    """
    cands = _entry_candidates(b, b_clip, fade, level_check=level_check)
    return cands[0][0] if cands else float(b_clip.start)


# 进入点的候选角色。v50 诊断 F3 / F6 指出:`_first_rap_entry` 钉死人声起点之后,
# `b_immediate_vocal` 几乎恒真(31/34),`_b_entry_role` 退化成只剩 vocal,
# vocal_handoff 吃掉 47%。把候选扩到「人声起点前 4 / 8 小节的乐句头」,
# 才会有「纯鼓进场」「人声延后」的分叉,手法选型才有真分叉。
#   "vocal"      —— B 从人声起句(原行为)
#   "instrumental" —— B 从纯鼓/器乐乐句头进场,人声延后若干小节
# 每首歌最多 2 个候选:人声起点 + 它前面 4 小节的乐句头(如果有鼓在响)。
ENTRY_CANDIDATE_LOOKBACK_BARS = (4, 8)


def _entry_candidates(b: TrackAnalysis, b_clip: Clip, fade: int,
                      level_check: bool = True, *, off: int | None = None) -> list[tuple[float, str]]:
    """B 的进入点候选列表,返回 [(时刻, 角色), ...]。第一个是 vocal 起点,
    其余是它前面 4/8 小节的乐句头(纯鼓进场)。

    只在「那一段鼓在响 + tempo 稳定 + 留得下退场」时才加 instrumental 候选 ——
    鼓不在响的纯静音段接进去等于串到 breakdown,不是「B 从开头进」。
    """
    g, c = b.grid, b.curves
    clip_end = b_clip.end
    bars = g.bars[(g.bars >= b_clip.start) & (g.bars < clip_end)]
    if not len(bars):
        return [(float(b_clip.start), "vocal")]
    med = float(np.median(c.rms_db[c.bars_in(b_clip.start, clip_end)]))
    if off is None:
        off = phrase_offset(c, b_clip.start, clip_end)
    first_ok: float | None = None
    vocal_t: float | None = None
    for t in bars:
        p = g.bar_period_over(float(t), float(t) + g.local_bar_period(float(t)) * fade)
        if not g.tempo_stable(float(t), float(t) + p * fade):
            continue
        if t > clip_end - p * (MIN_ENTRY_TAIL_BARS + fade):
            continue
        idx = c.take(float(t), 1)
        if not len(idx):
            continue
        if float(np.median(c.vocal_db[idx])) < -22.0:
            continue
        if level_check:
            n_win = max(fade, int(np.ceil(LEVEL_WINDOW_SEC / max(p, 1e-3))))
            widx = c.take(float(t) + p * fade, n_win)
            if len(widx) and float(np.median(c.rms_db[widx])) < med - ENTRY_LEVEL_MAX_DB:
                continue
        if first_ok is None:
            first_ok = float(t)
        i_bar = int(np.argmin(np.abs(c.bars - float(t))))
        if i_bar % PHRASE_BARS != off:
            if float(t) - first_ok <= p * ENTRY_PHRASE_MAX_SHIFT:
                continue
            break
        vocal_t = float(t)
        break
    if vocal_t is None:
        vocal_t = float(first_ok) if first_ok is not None else float(b_clip.start)

    cands: list[tuple[float, str]] = [(vocal_t, "vocal")]
    # 若最早人声入口落进无鼓对白/清唱前戏（如 Holdout #8 Life Is Good），
    # 额外补充片段内首个「满鼓 + 有人声」的乐句头作为可选入口，避免被迫接进对白停顿。
    v_drum_idx = c.take(vocal_t, 2)
    if len(v_drum_idx) and float(np.median(c.rhythm()[v_drum_idx])) < -26.0:
        for t in bars[bars > vocal_t + 0.5]:
            p = g.bar_period_over(float(t), float(t) + g.local_bar_period(float(t)) * fade)
            if not g.tempo_stable(float(t), float(t) + p * fade):
                continue
            if t > clip_end - p * (MIN_ENTRY_TAIL_BARS + fade):
                break
            idx1 = c.take(float(t), 1)
            idx2 = c.take(float(t), 2)
            if not len(idx1) or not len(idx2):
                continue
            if float(np.median(c.vocal_db[idx1])) < -22.0 or float(np.median(c.rhythm()[idx2])) < -22.0:
                continue
            i_bar = int(np.argmin(np.abs(c.bars - float(t))))
            if i_bar % PHRASE_BARS != off and float(t) - vocal_t < p * PHRASE_BARS * 4:
                continue
            cands.append((float(t), "vocal"))
            break
    # 加「人声起点前 4 / 8 小节的乐句头」作为纯鼓进场候选。
    i_v = int(np.argmin(np.abs(c.bars - vocal_t)))
    for back in ENTRY_CANDIDATE_LOOKBACK_BARS:
        j = i_v - back
        if j < 0:
            continue
        t0 = float(c.bars[j])
        if t0 < b_clip.start - 1e-6:
            continue
        p = g.bar_period_over(t0, t0 + g.local_bar_period(t0) * fade)
        if not g.tempo_stable(t0, t0 + p * fade):
            continue
        if t0 > clip_end - p * (MIN_ENTRY_TAIL_BARS + fade):
            continue
        # 鼓在响(否则是 breakdown,不是 intro)
        d_idx = c.take(t0, 2)
        if not len(d_idx) or float(np.median(c.rhythm()[d_idx])) < -30.0:
            continue
        # 人声确实延后(那几小节不在唱)
        v_idx = c.take(t0, back)
        if len(v_idx) and float(np.median(c.vocal_db[v_idx])) > -22.0:
            continue
        # 候选不重复
        if any(abs(t0 - ct) < 0.5 for ct, _ in cands):
            continue
        cands.append((t0, "instrumental"))
    return cands




def _measure(c: "BarCurves", t0: float, fade: int, bar: float) -> tuple[float, float]:
    """电平测量的时间窗。fade 小节,但至少 LEVEL_WINDOW_SEC。

    选锚点和算补偿都量「将要叠在一起的那段」的电平,而人耳按十几秒判 ——
    只量 crossfade 那几小节会落在一小段安静嘴上(实测窗内 −26.7dB、之后
    10 秒 −11.9dB)。用 `take` 取连续小节,不因 bar 周期抖动多吃/少吃小节。
    """
    n = max(fade, 1, int(np.ceil(LEVEL_WINDOW_SEC / max(bar, 1e-3))))
    idx = c.take(t0, n)
    if not len(idx):
        return float(t0), float(t0 + fade * bar)
    last = idx[-1]
    t1 = (c.bars[last + 1] if last + 1 < len(c.bars) else c.bars[last] + bar)
    return float(c.bars[idx[0]]), float(t1)


def _measure_after(c: "BarCurves", t0: float, fade: int, bar: float,
                   sec: float = LEVEL_WINDOW_SEC) -> tuple[float, float]:
    """crossfade **之后**那一段的电平窗(verify_mix 的 after 窗就是这里)。

    耳朵在混音落定之后第一个持续接收的电平,不在 crossfade 里 —— 那段时间
    A 还在响,安静段被混音盖住了。逐段补偿和进入点判据都该量这一窗:
    B 的进入段正常、之后 10 秒掉到 −25dB 的失败,量进入段本身是看不到的。
    """
    t_start = t0 + fade * bar
    n = max(1, int(np.ceil(sec / max(bar, 1e-3))))
    idx = c.take(t_start, n)
    if not len(idx):
        return float(t_start), float(t_start + sec)
    last = idx[-1]
    t1 = (c.bars[last + 1] if last + 1 < len(c.bars) else c.bars[last] + bar)
    return float(c.bars[idx[0]]), float(t1)


def refine_phrase_transition(a: TrackAnalysis, b: TrackAnalysis, b_clip: Clip,
                              plan: dict, ga_db: float, gb_db: float,
                              bal_a: tuple[float, float], bal_b: tuple[float, float]) -> dict:
    """全部曲对共用的短句时序,不读取曲名/反馈。认可旧配方可在入口单独复用。"""
    p = dict(plan)
    at, entry, bar, fade = p['t_exit'], p['b_start'], p['b_bar'], p['fade']
    ratio, duration = p['ratio'], fade*bar
    ae = vocal_events(a.curves, at, at+p['a_fade_sec'], ga_db+bal_a[0])
    be = vocal_events(b.curves, entry, entry+duration, gb_db+bal_b[0])
    p.update(a_vocal_event=ae, b_vocal_event=be)
    if ae['phase'] == 'unknown' or be['phase'] == 'unknown':
        return p
    if fade < 4:
        # 紧落的安全入口在选型前校验;不在短窗口里凭空插入数秒延后。
        return p
    release = vocal_release(a.curves, at, min(a.grid.bar_period*1.5,
                                               duration*ratio*.45))
    onset = be['onset_sec']
    if (vocal_present_near_exit(a.curves, at) and release is not None
            and onset is not None and onset >= bar
            and release/ratio+.10+bar/4. <= onset):
        # B源片段确有纯伴奏前奏:A在B的新节拍上唱完,不静音掉B的头几个词。
        p.update(tech='vocal_over_beat', a_vocal_end_sec=release/ratio,
                 b_delay_sec=0., b_vocal_start_sec=max(0., onset-.1),
                 b_vocal_pickup_sec=0., swap=.25, hybrid_low=True)
        return p
    if be['active'] and onset is not None and onset < .4:
        if p['tech'] == 'blend':
            # 宽幅混合已由素材角色选出,不因检测到B在唱就把全场都改成留白接力。
            return p
        space = plan_vocal_space(a, b, at, entry, bar, ratio, fade, ga_db, gb_db,
                                  bal_a, bal_b,
                                  lift_mix_bump(a.curves, at-4., at, bal_a),
                                  lift_mix_bump(b.curves, entry, entry+2., bal_b),
                                  force_space=True)
        if release is None:
            # 无短句空隙时明确使用人声回声退出,不回声鼓/808,不伪称自然收句。
            space.update(a_vocal_end_sec=min(bar*.5, duration*.2), b_delay_sec=bar*2.)
            p.update(tech='vocal_echo_out', vocal_effect='echo', echo_tail_sec=bar/2.)
        elif space['b_delay_sec'] > 0. and vocal_present_near_exit(a.curves,at) and release>0.:
            p['tech'] = 'vocal_handoff'
        elif p['tech']=='echo_throw':
            p['tech']='bass_swap'
        delay = space['b_delay_sec']
        if delay > 0.:
            available = max(0., delay-(space['a_vocal_end_sec'] or 0.)-.1-bar/4.)
            changed_entry, pickup = phrase_entry(b, entry, b_clip.start, bar, fade, available, b_clip.end)
            if changed_entry != entry:
                entry = changed_entry
                # 用新入口重算临时增益;A的收尾和留白仍在原来的成品位置。
                trim = plan_vocal_space(a,b,at,entry,bar,ratio,fade,ga_db,gb_db,
                                        bal_a,bal_b,force_space=True)['entry_trim_db']
                space['entry_trim_db'] = trim
            evidence = vocal_pickup(b.curves, entry, available)
            p.update(space, b_start=entry, b_vocal_pickup_sec=pickup,
                     b_vocal_start_sec=delay-pickup,
                     entry_uncertain=evidence is None)
            p['b_vocal_event'] = vocal_events(b.curves,entry,entry+duration,gb_db+bal_b[0])
    elif onset is not None:
        # B本来有空拍,包络必须在起音前升满,不能再等窗口中点。
        p['b_vocal_start_sec'] = p.get('b_delay_sec', 0.) + max(0., onset-.1)
        if release is not None:
            p['a_vocal_end_sec'] = release/ratio
    return p


def _align_phrase_entry(a, b, clip, plan, ga_db, gb_db, bal_a, bal_b, *, allow_earlier=False):
    """首句太晚或已经错过时，在同一片段内找更贴近它的伴奏入口。"""
    p = protect_entry(a, b, clip, plan)
    entry, bar, fade = p['b_start'], p['b_bar'], p['fade']
    delay = p.get('b_delay_sec', 0.)
    duration = fade * bar
    first = p['vocal_entry'].get('source_sec')
    # 慢混的前段会挡住 B 唯一的句首。能保留 A 尾句并且留出至少一拍时，
    # 让 B 整段晚一小节再进，仍然要求同一录音中有完整的句首与句尾。
    if (first is None and p['tech'] == 'blend' and fade >= 4
            and recording(b).get('starts') and not p.get('accepted_recipe_reused')):
        space = plan_vocal_space(a, b, p['t_exit'], entry, bar, p['ratio'], fade,
                                  ga_db, gb_db, bal_a, bal_b, force_space=True)
        if space.get('b_delay_sec', 0.) > 0.:
            q = protect_entry(a, b, clip, dict(p, tech='vocal_handoff', **space))
            if q['vocal_entry'].get('source_sec') is not None:
                return q
    if not recording(b).get('starts') or p.get('accepted_recipe_reused'):
        return p
    within = first is not None and first <= entry + duration - delay
    rhythm = b.curves.rhythm()
    def beat_at(t):
        idx = b.curves.take(t, 1)
        return float(rhythm[idx[0]] + gb_db + bal_b[1]) if len(idx) else -120.

    # B 的词还没开门时，入口的节奏必须能独立承接。弱拍或长等待时才
    # 移动伴奏，仍保留同一句歌词和原来的抢拍相位。
    def late(t):
        return first is not None and first-t+delay > .80*duration

    if within and (not late(entry) or (beat_at(entry) > -18. and not delay)):
        return p
    if fade < 4:
        return p

    # 先沿用向后查找的结果。只有全段将被消去主唱时，才允许退回片段内
    # 更早的小节线。已有句首的交接仍只向后移动，不更换歌词。
    latest = clip.end - (MIN_ENTRY_TAIL_BARS + fade) * bar
    bars = b.grid.bars
    eligible = bars > entry
    if first is not None:
        latest = min(latest, first + delay, entry + 3 * PHRASE_BARS * bar)
    elif allow_earlier:
        eligible |= (bars >= clip.start) & (bars < entry)
    off = phrase_offset(b.curves, clip.start, clip.end)
    choices = []
    for t in bars[eligible & (bars <= latest + 1e-6)]:
        t = float(t)
        period = b.grid.bar_period_over(t, t + duration)
        # 只允许小节网格的量化抖动。若周期略变，所有时长、速度、留白
        # 一起按新网格更新，并重新核对两侧窗口。
        if (abs(period-bar) > .011 or not b.grid.tempo_stable(t, t+fade*period)
                or (p.get('echo_tail_sec') and abs(period-bar) > 1e-6)
                or t + (MIN_ENTRY_TAIL_BARS+fade)*period > clip.end + 1e-6):
            continue
        bpm = b.grid.bpm_over(t, t + fade * period)
        rate = stretch_ratio(p['bpm_from'], bpm) if 'bpm_from' in p else p['ratio']
        a_len = fade * period * rate
        if (abs(rate-p['ratio']) > .006 or abs(a_len-p['a_fade_sec']) > .05
                or _ramp_bars(rate) != _ramp_bars(p['ratio'])
                or not a.grid.tempo_stable(p.get('ramp_at', p['t_exit']), p['t_exit'] + a_len)):
            continue
        q = dict(p, b_start=t, b_bar=period, bpm_to=bpm, ratio=rate, a_fade_sec=a_len,
                 b_delay_sec=delay*period/bar)
        if p.get('a_vocal_end_sec') is not None:
            q['a_vocal_end_sec'] = p['a_vocal_end_sec'] * p['ratio']/rate
        q = protect_entry(a, b, clip, q)
        onset = q['vocal_entry'].get('source_sec')
        if (onset is None or onset > t + fade*period - q['b_delay_sec']
                or (first is not None and onset != first)):
            continue
        if (within and late(t)) or ((within or t < entry) and beat_at(t) < -28.):
            continue
        i = int(np.argmin(np.abs(b.curves.bars - t)))
        # 先保留完整句，再考虑有无鼓、首字与交接点的距离和乐句位置。
        wait = (onset-t+q['b_delay_sec'])/period
        choices.append(((t < entry, onset, beat_at(t) < -28., wait > .8*fade,
                         i % PHRASE_BARS != off, abs(wait-.5*fade), t), q))
    if not choices:
        return p
    _, q = min(choices, key=lambda choice: choice[0])
    t, at, bar = q['b_start'], q['t_exit'], q['b_bar']
    duration, delay = fade * bar, q['b_delay_sec']
    q['b_vocal_event'] = vocal_events(b.curves, t, t + duration - delay, gb_db + bal_b[0])
    _, q['b_onset_phase'] = _vocal_timing(b.curves, t, t + duration - delay, gb_db + bal_b[0])
    w = _measure(b.curves, t, fade, bar)
    _, q['b_pct'], q['b_db'] = _level_of(b.curves, *w, bal_b[0],
                                        lift_mix_bump(b.curves, *w, bal_b))
    q['entry_trim_db'] = plan_vocal_space(
        a, b, at, t, bar, q['ratio'], fade, ga_db, gb_db, bal_a, bal_b,
        lift_mix_bump(a.curves, at-4., at, bal_a),
        lift_mix_bump(b.curves, t, t+2., bal_b))['entry_trim_db']
    return q


class _PlanMeasurements:
    """只在一次规划内共享。原曲、网格和曲线全程只读，试选段的浅拷贝也共用它们。

    只记与增益和曲序无关的标量。两轮即使选中同一个窗口，也会按新配平重算交接。
    """
    def __init__(self):
        self._alignment = {}
        self._peaks = {}
        self._offsets = {}

    def off_beat(self, track, start, stop):
        audio, sr, bars = getattr(track, 'audio', None), getattr(track, 'sr', 0), track.grid.bars
        key = (id(audio), sr, id(bars), start, stop)
        if key not in self._alignment:
            scores = local_beat_alignment(audio, sr, bars, start, stop)
            self._alignment[key] = scores is not None and scores[0] < scores[1] * .98
        return self._alignment[key]

    def peak_level(self, track, start, stop):
        key = (id(getattr(track, 'audio', None)), getattr(track, 'sr', 0), start, stop)
        if key not in self._peaks:
            self._peaks[key] = short_peak_level(track, start, stop)
        return self._peaks[key]

    def offset(self, curves, clip):
        key = (id(curves), clip.start, clip.end)
        if key not in self._offsets:
            self._offsets[key] = phrase_offset(curves, clip.start, clip.end)
        return self._offsets[key]


class UnstableExitError(ValueError):
    """当前曲目的变速和交接窗口不稳定，不能据此判定下一首不可用。"""


@measure('plan_transition')
def plan_transition(a: TrackAnalysis, b: TrackAnalysis, a_clip: Clip, b_clip: Clip,
                    ga_db: float, gb_db: float, a_floor: float = 0.0,
                    bal_a: tuple[float, float] = (0.0, 0.0),
                    bal_b: tuple[float, float] = (0.0, 0.0),
                    recent: list[str] | None = None, *, allow_earlier: bool = False,
                    measurements: _PlanMeasurements | None = None) -> dict:
    """决定一处过渡的全部参数,都在各自的本地时间轴上。

    单独成函数是因为验证脚本原本复制了这段逻辑,复制品跟着漂了 —— 它漏掉了
    能量匹配那一步,于是报出渲染其实没用过的窗口。一个和被测对象说不上话的
    检查器,给出的「通不过」和「通过」同样没有意义。

    ramp 长度、crossfade 长度、变速比例三者互相依赖:比例要在锚点处才算得准,
    锚点的候选窗口大小取决于长度,而长度又要看锚点两侧的能量。这里迭代到
    稳定为止,并且**用最终长度重新验证**tempo 稳定性。
    """
    accepted = accepted_recipe(a.name, b.name, a_clip, b_clip, a_floor,
                               recordings=(getattr(a, 'pcm_sha256', None),
                                           getattr(b, 'pcm_sha256', None)))
    if accepted is not None:
        accepted['accepted_recipe_reused'] = True
        return protect_entry(a, b, b_clip, accepted, accepted=True)
    ratio = stretch_ratio(a.grid.bpm, b.grid.bpm)
    bars = _ramp_bars(ratio)
    ia = a.curves.bars_in(a_clip.end - 30.0, a_clip.end)
    ib = b.curves.bars_in(b_clip.start, b_clip.start + 30.0)
    a_pct = float(np.median(a.curves.percentile[ia])) if len(ia) else 0.5
    b_pct = float(np.median(b.curves.percentile[ib])) if len(ib) else 0.5
    fade, tech = _pick_technique(a_pct, b_pct, ratio)

    # B 的进入点候选。旧版只取 B 的第一个 rap phrase(v50 诊断 F3 / F6),
    # 导致 `_b_entry_role` 几乎恒真(31/34 是 vocal),`b_immediate_vocal` 也恒真,
    # vocal_handoff 吃掉 47%。把候选扩到「人声起点前 4/8 小节的乐句头」(纯鼓
    # 进场),`b_immediate_vocal` 和 `_b_entry_role` 才有真分叉 —— 联合网格
    # (exit × entry) 选最优组合,约 24 × 3 = 72 个候选,很便宜。
    measurements = measurements or _PlanMeasurements()
    a_phrase_off = measurements.offset(a.curves, a_clip)
    b_off = measurements.offset(b.curves, b_clip)
    entry_cands = _entry_candidates(b, b_clip, fade, off=b_off)
    b_start_fixed = entry_cands[0][0]

    # 八度折叠时 A 侧 crossfade 的源片段长度 = `fade × b_bar × ratio`,
    # 不是 `fade × a_bar`。折掉的 2 的幂要还回长度上,否则两侧长度不一致,
    # `min(...)` 截断会硬切 A 包络中途或剪掉 B 中间几秒。
    # 第一次循环 b_bar / ratio 都还没有,先用 B clip 起点的本地 bar 长度估。
    b_bar = b.grid.bar_period_over(
        b_start_fixed, b_start_fixed + b.grid.local_bar_period(b_start_fixed) * fade)
    a_fade_sec = fade * b_bar * ratio

    source_levels = getattr(a, 'levels', None)
    target_levels = getattr(b, 'levels', None)
    breaks = (source_levels.quiet_runs(max(a_floor, a_clip.start), a_clip.end)
              if source_levels else [])
    # 空场之前连续没有节奏的几个小节也不适合当鼓桥。
    for n, (start, stop) in enumerate(breaks):
        before = a.curves.bars_in(max(a_floor, start-4*a.grid.bar_period), start)
        for idx in reversed(before):
            if a.curves.rhythm()[idx] + ga_db + bal_a[1] > -35.:
                break
            start = float(a.curves.bars[idx])
        breaks[n] = (start, stop)
    visited: set[tuple[int, int]] = set()
    allow_phrase_drop = True
    bars_locked = False
    off_beat = measurements.off_beat

    for iteration in range(12):
        want = a_clip.end - a_fade_sec - a.grid.bar_period * TAIL_BARS
        bar_here = a.grid.local_bar_period(want)
        # ramp 长度不能超过片段实际放得下的:大跳变要 24 小节的 ramp,而一段
        # 100 秒的素材在扣掉进场 crossfade 和尾部余量后可能只剩十几小节。
        room = (a_clip.end - max(a_clip.start, a_floor)) / bar_here - fade - TAIL_BARS
        bars = int(np.clip(bars, 4, max(4, int(room))))
        state = (bars, fade)
        if state in visited:
            # 2 小节选到 bass_swap、4 小节又选回 phrase_drop 时会震荡。
            # 保留长窗口,重新用该窗口测素材并选手法,不混用旧 fade 与新 tech。
            if not allow_phrase_drop:
                raise RuntimeError(f"过渡规划未收敛: {a.name} → {b.name}, {state}")
            allow_phrase_drop = False
            visited.clear()
            fade = 4
            entry_cands = _entry_candidates(b, b_clip, fade, off=b_off)
            b_start_fixed = entry_cands[0][0]
            b_bar = b.grid.bar_period_over(
                b_start_fixed, b_start_fixed + b.grid.local_bar_period(b_start_fixed) * fade)
            a_fade_sec = fade * b_bar * ratio
            continue
        visited.add(state)
        early = next((start - a_fade_sec - PHRASE_BARS * bar_here for start, end in breaks
                      if start > a_floor + (bars + fade + 4) * bar_here), None)
        exits = _pick_exit(a.grid, a_clip, bars, fade, bar_here, a_floor,
                           a_fade_sec=a_fade_sec, early_exit=early)
        # 进退场会实际缩短选中的片段。只保护交接前确实能放完的高能段，
        # 不能为了它跨过长空场或挤占上一首的尾音。
        limit = max((t for t, _, _ in exits), default=a_floor)
        if breaks:
            limit = min(limit, breaks[0][0])
        hot_end = first_hot_end(a.curves, max(a_floor, a_clip.start), limit)
        a_med = float(np.median(a.curves.rms_db)) + lift_mix_bump(
            a.curves, float(a.curves.bars[0]), float(a.curves.bars[-1]), bal_a)
        best = None  # (cost, t_exit, p, ramp_at, b_start, b_bar, b_role,
                    #  a_pct_here, a_mix, b_mix, b_pct, b_db,
                    #  a_tail_active, a_tail_phase, b_immediate_vocal,
                    #  b_onset_phase, b_on_phrase, b_vocal_active, b_drum)
        risks = {}
        for b_start, b_role_guess in entry_cands:
            b_bar = b.grid.bar_period_over(
                b_start, b_start + b.grid.local_bar_period(b_start) * fade)
            b_w0, b_w1 = _measure(b.curves, b_start, fade, b_bar)
            bump_b = lift_mix_bump(b.curves, b_w0, b_w1, bal_b)
            b_db, b_pct, b_mix = _level_of(b.curves, b_w0, b_w1, bal_b[0], bump_b)
            b_vocal_active, b_onset_phase = _vocal_timing(
                b.curves, b_start, b_start + b_bar * fade, gb_db + bal_b[0])
            b_immediate_vocal = (b_vocal_active and b_onset_phase != "delayed")
            b_i = int(np.argmin(np.abs(b.curves.bars - b_start)))
            b_on_phrase = (b_i % PHRASE_BARS == b_off)
            # 小节头可能落在半句中间。快速落下只允许有完整起音证据的入口。
            if len(b.curves.frame_t) >= 8:
                lead = vocal_pickup(b.curves, b_start, .2)
                b_on_phrase = b_on_phrase and lead is not None
            entry_ib = b.curves.bars_in(b_start, b_start + b_bar * fade)
            b_drum = (float(np.median(b.curves.rhythm()[entry_ib]))
                      if len(entry_ib) else -80)
            b_role = _b_entry_role(b, b_start)
            b_align_pen = 0.0
            if (b_drum + gb_db + bal_b[1] >= -24.0
                    and off_beat(b, b_start, b_start + b_bar * max(fade, 4))):
                b_align_pen = 1.8
            after = []
            if target_levels is not None:
                start = b_start + fade * b_bar
                for j in range(3):
                    pair = target_levels.levels(start + 10*j, start + 10*j + 10)
                    if pair is not None:
                        after.append(pair)
            for t_exit, p, ramp_at in exits:
                # A 侧电平量退出点**之前**的那段(fade 窗够短):那是耳朵在过渡
                # 前听到的 A 的尾巴。量窗口拖长会把前 12 秒的正常电平混进中位数,
                # 把「A 的尾巴在往下走」整个藏掉 —— 三处 verify 报 +7dB 的失败
                # 里两处是 A 死尾巴:窗口 −22dB、之前 10 秒只有 −12dB。
                # 窗长用 a_fade_sec(= fade × b_bar × ratio),这是 A 侧 crossfade
                # 的源片段长度,变速后会铺满整个 crossfade;用 p × fade 会在
                # 半速/倍速过渡上量错窗口(长度对不上实际播放的那段)。
                a_dip0, a_dip1 = t_exit - a_fade_sec, t_exit
                bump_a = lift_mix_bump(a.curves, a_dip0, a_dip1, bal_a)
                a_db, a_pct_here, a_mix = _level_of(a.curves, a_dip0, a_dip1,
                                                    bal_a[0], bump_a)
                # 退出点是不是 phrase 边界。A / B 都用同一个经过排列对照验证过的
                # phrase_offset,不能 B 用实测相位、A 却硬假定 bar 0 是乐句头。
                bar_idx = int(np.argmin(np.abs(a.curves.bars - t_exit)))
                is_phrase = (bar_idx % PHRASE_BARS == a_phrase_off)
                # 退出点处 A 的鼓在不在响(用退出窗口的中位 drums_db)
                # 窗长用 a_fade_sec:A 侧 crossfade 源片段在本地时间轴上的长度。
                exit_idx = a.curves.bars_in(t_exit, t_exit + a_fade_sec)
                drums_here = (float(np.median(a.curves.rhythm()[exit_idx]))
                             if len(exit_idx) else -80)
                drums_on = drums_here + ga_db + bal_a[1] > -30
                # A 尾是否仍在唱(真实增益):`b_immediate_vocal` 时才罚
                a_tail_here, a_phase_here = _vocal_timing(
                    a.curves, t_exit, t_exit + a_fade_sec, ga_db + bal_a[0])
                # 进入点代价:vocal 候选本身不罚,instrumental 候选罚一个固定量
                # —— 它放弃了「接 B 的开头」这个用户明确要的性质,但让手法
                # 选型有真分叉。罚值取 0.6,小于 phrase 边界 2.0、A 鼓 1.5:
                # 选它通常是 vocal 候选的代价过大的情形,不该被一票否决。
                entry_cost = 0.0 if b_role_guess == "vocal" else 0.6
                # 纯鼓进场 + A 尾仍在唱 → 这是 bass_swap / vocal_handoff 的本意,
                # 不再因 b_immediate_vocal 触发主唱安全罚(A 的主唱让位给 B 的鼓,
                # B 的人声稍后才起,没冲突)。
                vocal_tail_penalty = (A_VOCAL_TAIL_PENALTY
                                      if b_immediate_vocal and a_tail_here else 0.0)
                release = vocal_release(a.curves, t_exit, min(p * 1.5, a_fade_sec * 0.45))
                # 整窗中位数不能代表「词说完了」。无短句空隙的出口应让位给
                # 相邻可保留完整尾句的出口,而不是让 bass_swap 在 10% 处硬闸。
                release_cost = (4.0 if release is None else release * 1.0) \
                    if b_immediate_vocal else 0.0
                if t_exit not in risks:
                    before = source_levels.levels(t_exit-10., t_exit) if source_levels else None
                    risk = dynamics.exit_risk(source_levels, t_exit, a_fade_sec,
                                              ramp_at, a_floor, p, breaks)
                    if fade >= 4:
                        risk += rhythm_break_cost(a.curves, t_exit, p, a_fade_sec,
                                                  ga_db + bal_a[1])
                        risk += backing_dropout_cost(a, t_exit, a_fade_sec)
                    if hot_end is not None and t_exit < hot_end:
                        risk += 1.5
                    risks[t_exit] = (risk, before)
                risk, before = risks[t_exit]
                # 持续说唱的末尾只能被淡化时，优先检查附近有真实收句的乐句。
                if not b_immediate_vocal and release is None and a_tail_here:
                    risk += 2.6
                a_align_pen = 0.0
                if drums_on and off_beat(a, t_exit, t_exit + max(a_fade_sec, 4.0 * p)):
                    a_align_pen = 1.5
                dd_cost = double_drop_cost(a, b, t_exit, b_start, p, b_bar,
                                           a_fade_sec, fade, ga_db, gb_db, bal_a, bal_b,
                                           peak_level=measurements.peak_level)
                gain_delta = gb_db + bump_b - (ga_db + bump_a)
                cost = (risk + dd_cost + b_align_pen + a_align_pen
                        + dynamics.sustained_risk(after, before, gain_delta)
                        + abs(a_mix - a_med) * DIP_PENALTY
                        + abs((a_mix + ga_db) - (b_mix + gb_db)) * 0.3
                        # phrase 边界强偏好:不在边界罚 2.0(压过电平项)
                        + (0.0 if is_phrase else 2.0)
                        # A 鼓在响强偏好:鼓停了罚 1.5(没有节拍可以衔接 B)
                        + (0.0 if drums_on else 1.5)
                        # 只有 B 立即起句时,才偏好 A 已收句的退出位置
                        + vocal_tail_penalty
                        + release_cost
                        + entry_cost
                        + (exits[0][0] - t_exit) * 0.025)
                if best is None or cost < best[0]:
                    best = (cost, t_exit, p, ramp_at, b_start, b_bar, b_role,
                            a_pct_here, a_mix, b_mix, b_pct, b_db,
                            a_tail_here, a_phase_here, b_immediate_vocal,
                            b_onset_phase, b_on_phrase, b_vocal_active, b_drum)
        if best is None:
            t_exit = exits[0][0] if exits else float(a_clip.end)
            p = exits[0][1] if exits else bar_here
            ramp_at = exits[0][2] if exits else t_exit - p * bars
            b_start = b_start_fixed
            b_bar = b.grid.bar_period_over(
                b_start, b_start + b.grid.local_bar_period(b_start) * fade)
            a_pct_here = a_pct
            a_mix = b_mix = -60.0
            a_tail_active = False
            a_tail_phase = "unknown"
            b_immediate_vocal = False
            b_onset_phase = "unknown"
            b_on_phrase = True
            b_vocal_active = False
            b_drum = -80.0
            b_role = "vocal"
        else:
            (best_cost, t_exit, p, ramp_at, b_start, b_bar, b_role,
             a_pct_here, a_mix, b_mix, b_pct, b_db,
             a_tail_active, a_tail_phase, b_immediate_vocal,
             b_onset_phase, b_on_phrase, b_vocal_active, b_drum) = best
        a_bar = p
        if ramp_at is None:
            ramp_at = t_exit - a_bar * bars

        # 比例要按**被变速的那段素材**的实际速度算。全局 BPM 在中途变速的曲子
        # 上是错的(本批有一首 220s 处从 71.6 跳到 108);只取锚点一瞬间又容易
        # 被网格修复的残留带偏。区间必须取 [ramp 起点, 退出点 + crossfade]
        # 整段:ramp 拉伸的是退出点**之前**那 bars 个小节,只看退出点之后就会
        # 张冠李戴 —— 实测一处过渡的 ramp 素材在 108 BPM,而比例按退出点之后的
        # 72.9 算,于是那段被按错了将近 1.5 倍的比例拉伸。
        bpm_from = a.grid.bpm_over(ramp_at, t_exit + a_fade_sec)
        bpm_to = b.grid.bpm_over(b_start, b_start + b_bar * fade)
        ratio = stretch_ratio(bpm_from, bpm_to)
        nxt_bars = bars if bars_locked else int(np.clip(_ramp_bars(ratio), 4, max(4, int(room))))
        # A 侧鼓再算一次:best 没存这个字段,但循环里已算过同样的量。
        # 这里直接复算,代价低(一次 median)。
        exit_ia = a.curves.bars_in(t_exit, t_exit + a_fade_sec)
        a_drum = float(np.median(a.curves.rhythm()[exit_ia])) if len(exit_ia) else -80
        nxt_fade, tech = _pick_technique(
            a_pct_here, b_pct, ratio,
            a_drums_db=a_drum + ga_db + bal_a[1], b_drums_db=b_drum + gb_db + bal_b[1],
            a_mix_db=a_mix + ga_db, b_mix_db=b_mix + gb_db,
            b_on_phrase=b_on_phrase, b_bar=b_bar,
            b_role=b_role,
            a_tail_active=a_tail_active,
            b_immediate_vocal=b_immediate_vocal,
            a_tail_phase=a_tail_phase,
            recent=recent, allow_phrase_drop=allow_phrase_drop)

        # a_fade_sec 必须和 plan 里最终存下的 b_bar / ratio / fade 自洽 ——
        # 循环开始时用的是上一轮的估算值,存进 plan 会差出几十 ms,verify_mix
        # 的 crossfade 长度一致性检查就会误报。存之前用最终值重算一遍。
        prev_a_fade = a_fade_sec
        a_fade_sec = fade * b_bar * ratio
        if nxt_bars == bars and nxt_fade == fade:
            stable_exit = a.grid.tempo_stable(ramp_at, t_exit + a_fade_sec)
            if not stable_exit or not b.grid.tempo_stable(b_start, b_start + fade * b_bar):
                if a_fade_sec > prev_a_fade + 1e-4:
                    # 最终精确倍率使窗口略微变长并越过一条小节线时，用更新后的真实
                    # a_fade_sec 再筛一轮候选，不放宽 tempo_stable 门禁。
                    visited.discard(state)
                    continue
                error = ValueError if stable_exit else UnstableExitError
                raise error(f"过渡最终窗口速度不稳定: {a.name} → {b.name}")
            space = (plan_vocal_space(a, b, t_exit, b_start, b_bar, ratio, fade,
                                      ga_db, gb_db, bal_a, bal_b,
                                      lift_mix_bump(a.curves, t_exit-4., t_exit, bal_a),
                                      lift_mix_bump(b.curves, b_start, b_start+2., bal_b))
                     if tech in ("bass_swap", "tight", "vocal_handoff", "echo_throw")
                     else {})
            if space.get("b_delay_sec", 0.0) > 0.0:
                tech = "vocal_handoff"
            plan = {"t_exit": t_exit, "a_bar": a_bar, "b_start": b_start, "b_bar": b_bar,
                "ramp_at": ramp_at,
                "bpm_from": bpm_from, "bpm_to": bpm_to, "ratio": ratio,
                "bars": bars, "fade": fade, "tech": tech,
                "a_pct": a_pct_here, "b_pct": b_pct, "a_db": a_mix, "b_db": b_mix,
                "a_tail_phase": a_tail_phase, "b_onset_phase": b_onset_phase,
                "a_fade_sec": a_fade_sec, **space}
            plan = refine_phrase_transition(a, b, b_clip, plan, ga_db, gb_db, bal_a, bal_b)
            plan = _align_phrase_entry(a, b, b_clip, plan, ga_db, gb_db, bal_a, bal_b,
                                       allow_earlier=allow_earlier)
            # 曲线预估的入口衰减来自 B 源头两秒。若这些词根本不播放，
            # 只用合成后的真实入口复核，不让静音掉的词把鼓也压下去。
            if (plan.get('b_vocal_start_sec') or 0.) > plan.get('b_delay_sec', 0.) + 2.:
                plan['entry_trim_db'] = 0.
            return phase2_plan(a, b, plan)
        # 同一 fade 下若 ramp 小节数因 0.2 BPM 微抖动在相邻整数间乒乓（如 11↔12），
        # 锁定较长的那一侧（更平缓的变速斜率）并按该窗口重新验证 tempo_stable 后收敛。
        if not bars_locked and nxt_fade == fade and (nxt_bars, fade) in visited and abs(nxt_bars - bars) <= 2:
            bars_locked = True
            bars = max(bars, nxt_bars)
            visited.discard((bars, fade))
            continue
        bars, fade = nxt_bars, nxt_fade
        # fade 变了,进入点也要重新算(fade 影响稳定窗口和 voc 测量长度)
        entry_cands = _entry_candidates(b, b_clip, fade, off=b_off)
        b_start_fixed = entry_cands[0][0]
        # a_fade_sec 也要重算(fade 改了)
        b_bar = b.grid.bar_period_over(
            b_start_fixed, b_start_fixed + b.grid.local_bar_period(b_start_fixed) * fade)
        a_fade_sec = fade * b_bar * ratio
    raise RuntimeError(f"过渡规划超过迭代上限: {a.name} → {b.name}")


def phase2_plan(a: TrackAnalysis, b: TrackAnalysis, plan: dict) -> dict:
    """分轨低频归并与局部旋律让位。显式写进plan,旧cue/认可配方保持原声。"""
    p = dict(plan)
    p['hybrid_low'] = p['tech'] in ('bass_swap', 'vocal_handoff', 'vocal_over_beat', 'vocal_echo_out')
    end = p['b_start'] + p['fade']*p['b_bar'] - p.get('b_delay_sec', 0.)
    compat = local_compatibility(a.curves, p['t_exit'], p['t_exit']+p['a_fade_sec'],
                                 b.curves, p['b_start'], end)
    p['harm_compat'] = compat
    # 只在有可靠局部音高且两侧可听时缩短other重叠;不改变顺序或主唱时序。
    melodic_mode = p['tech'] in ('blend', 'tight', 'bass_swap', 'vocal_handoff',
                                'vocal_over_beat', 'vocal_echo_out')
    p['melody_span'] = .30 if melodic_mode and compat is not None and compat < .55 else 1.
    p['melody_carve_db'] = 2. if p['melody_span'] < 1. else 0.
    return p


def plan_all(analyses: list[TrackAnalysis], order: list[int], clips: list[Clip],
             gdb: list[float],
             bal: list[tuple[float, float]] | None = None, *,
             allow_earlier: bool = True,
             measurements: _PlanMeasurements | None = None,
             retained: dict[tuple[int, int], dict] | None = None) -> list[dict]:
    """把整条链上每处过渡都规划一遍。不碰音频,只查网格和曲线,所以很快。"""
    from autodj.preferences import pair_rejected
    plans = []
    measurements = measurements or _PlanMeasurements()
    bal = bal or [(0.0, 0.0)] * len(order)
    floor = clips[order[0]].start
    recent: list[str] = []
    for k in range(1, len(order)):
        a, b = analyses[order[k - 1]], analyses[order[k]]
        if pair_rejected(a.name, b.name):
            raise ValueError(f"用户已否决相邻播放: {a.name} → {b.name}")
        # 筛过旧场次后，只沿用已核验的同向原窗口。接缝、首句和下一处余量仍重新检查。
        p = (retained or {}).get((order[k-1], order[k]))
        if p is None or p['ramp_at'] < floor - 1.e-6:
            p = plan_transition(a, b, clips[order[k - 1]], clips[order[k]],
                                gdb[k - 1], gdb[k], floor, bal[k - 1], bal[k],
                                recent=recent, allow_earlier=allow_earlier, measurements=measurements)
        plans.append(p)
        recent = (recent + [p["tech"]])[-2:]   # 序列约束只看最近两处
        floor = (p["b_start"] + p["fade"] * p["b_bar"] - p.get("b_delay_sec", 0.0)
                 + p.get('echo_tail_sec', 0.))
        # 刚唱出的首句可能跨过交接接缝。只在仍放得下正常退场时，为它预留原速段。
        end = p.get('vocal_entry', {}).get('phrase_end_sec', floor)
        if end > floor and end + MIN_ENTRY_TAIL_BARS * p['b_bar'] <= clips[order[k]].end:
            floor = end
    ordered, selected = [analyses[j] for j in order], [clips[j] for j in order]
    resolved = _finalize_entries(ordered, selected, plans)
    arranged = arrange_passages(ordered, selected, resolved, gdb, bal)
    # 先确定真实可用的前曲鼓段，再成对选择收尾和开口。不会改变下次 ramp。
    return [space_vocals(ordered[i], ordered[i+1], selected[i+1], p)
            for i, p in enumerate(arranged)]


def _finalize_entries(ordered, clips, plans):
    """下一首的退出点在整场规划结束后才确定，首句和退出点都用歌曲本地秒数。"""
    resolved = []
    for k, p in enumerate(plans, 1):
        limit = plans[k]['ramp_at'] if k < len(plans) else clips[k].end
        q = protect_entry(ordered[k-1], ordered[k], clips[k], p,
                          accepted=p.get('accepted_recipe_reused', False),
                          play_until=limit)
        # 首句先定，再用它给上一首留尾句。外部计划也必须重新绑定录音。
        q.pop('vocal_exit', None)
        extension = q.pop('vocal_extension_from', None)
        gate = select_exit(ordered[k-1], q, resolved[-1]['vocal_entry'] if resolved else None)
        if gate:
            q['vocal_exit'] = gate
            if extension:
                q = space_vocals(ordered[k-1], ordered[k], clips[k], q)
        resolved.append(q)
    return resolved


def predict_duration(order: list[int], clips: list[Clip], plans: list[dict],
                     sr: int = 44100) -> float:
    """按规划算出成品时长,精确到 ramp 的压缩量。

    渲染一次要几十秒,而 `--minutes` 需要反复试算才能落在目标上。这个函数和
    `render` 拼接的是同一套长度:A 的原速段 + ramp 压缩后的长度 + crossfade,
    最后加上末首的尾巴。
    """
    total = 0.0
    prev = clips[order[0]].start
    for p in plans:
        ramp_at = p.get("ramp_at", p["t_exit"] - p["a_bar"] * p["bars"])
        total += max(0.0, ramp_at - prev)
        frames = round((p["t_exit"] - ramp_at) * sr)
        total += int(tempo.ramp_map(frames, sr, p["ratio"])[-1, 1]) / sr
        total += p["fade"] * p["b_bar"]
        prev = p["b_start"] + p["fade"] * p["b_bar"] - p.get("b_delay_sec", 0.0)
    return total + max(0.0, clips[order[-1]].end - prev)


def _entry_drop(ordered, clips, plans, gdb, bal, k):
    """估计 A 退出前与 B 正文开头的落差。只看实际有空间播放的原曲窗口。"""
    p = plans[k]
    a, b = ordered[k:k+2]
    start = p['b_start'] + p['fade'] * p['b_bar'] - p.get('b_delay_sec', 0.)
    limit = plans[k+1]['ramp_at'] if k+1 < len(plans) else clips[k+1].end
    end = start + LEVEL_WINDOW_SEC
    if (end > limit or p['t_exit'] < LEVEL_WINDOW_SEC or not has_stems(b.source_path)
            or (k and plans[k-1]['vocal_entry']['evidence'] == 'instrumental')):
        return None
    before = _lift_span(a.audio, a.source_path, a.sr, p['t_exit']-LEVEL_WINDOW_SEC,
                        p['t_exit'], bal[k])
    gate = p['vocal_entry']
    if gate['evidence'] == 'instrumental':
        # 整混的响度会把清唱当成有伴奏。与成品一样，用同一帧的原混减去人声。
        vocals = slice_vocals(b.source_path, b.audio, b.sr, start, end)
        i = int(start * b.sr)
        after = (b.audio[i:i+len(vocals)] - vocals) * 10.**(bal[k+1][1]/20.)
    elif gate['source_sec'] <= start:
        after = _lift_span(b.audio, b.source_path, b.sr, start, end, bal[k+1])
    else:
        return None
    return ((dynamics.median_rms_db(before, a.sr) + gdb[k])
            - (dynamics.median_rms_db(after, b.sr) + gdb[k+1]))


@measure('recover_entries')
def _recover_entries(analyses, order, clips, plans, gdb, bal, target, *, measurements=None):
    """只在自动选段后重试一次。向前移整段时同时复核本场配平、前后交接和首句。"""
    from copy import copy
    from autodj.clip import _energies, _populate_clip_acoustics, earlier_phrase_clip

    ordered = [analyses[j] for j in order]
    selected = [clips[j] for j in order]
    rewind = set()
    changes = {}
    for k, p in enumerate(plans):
        if (p['vocal_entry']['evidence'] != 'instrumental'
                or any(q.get('accepted_recipe_reused') for q in plans[k:k+2])):
            continue
        b, clip = ordered[k+1], selected[k+1]
        starts = [v for v in recording(b).get('starts', []) if complete_phrase(v)]
        if (p['fade'] >= 4 and p['b_start'] > clip.start and
                any(clip.start <= v['at'] <= p['b_start'] + p['fade'] * p['b_bar']
                    and v['end'] <= clip.end for v in starts)):
            rewind.add(k)
            continue
        alternative = earlier_phrase_clip(b, clip, starts)
        if alternative is None:
            continue
        drop = _entry_drop(ordered, selected, plans, gdb, bal, k)
        if drop is not None and drop > ENTRY_LEVEL_MAX_DB:
            changes[k] = alternative
    if not rewind and not changes:
        return clips, plans

    # 试算的 LUFS 曲线不能泄漏回原方案。音频数组只读，共用同一份。
    trial = [copy(c) for c in clips]
    tracks = [copy(a) for a in analyses]
    for k, candidate in changes.items():
        trial[order[k+1]] = candidate
    oa = [tracks[j] for j in order]
    oc = [trial[j] for j in order]
    trial_db = [20.*np.log10(g) for g in _match_gains(oa, oc)]
    balances = vocal_lift(oa, oc)
    # 换段会改变全批中位数。即使认可配方仍能命中，也不能让它的两侧换一套增益。
    for k, p in enumerate(plans):
        if p.get('accepted_recipe_reused') and (
                trial_db[k:k+2] != gdb[k:k+2] or balances[k:k+2] != bal[k:k+2]):
            return clips, plans
    try:
        revised = plan_all(tracks, order, trial, trial_db, balances, measurements=measurements)
    except (ValueError, RuntimeError):
        return clips, plans
    for old, new in zip(plans, revised):
        if ((old.get('accepted_recipe_reused') and not new.get('accepted_recipe_reused'))
                or (old['vocal_entry']['evidence'] == 'phrase_catalog'
                    and new['vocal_entry']['evidence'] != 'phrase_catalog')):
            return clips, plans
    recovered = {k for k in rewind | changes.keys()
                 if revised[k]['vocal_entry']['evidence'] == 'phrase_catalog'}
    if not recovered or changes.keys() - recovered:
        return clips, plans
    for k in changes:
        drop = _entry_drop(oa, oc, revised, trial_db, balances, k)
        if drop is None or not np.isfinite(drop) or abs(drop) >= ENTRY_LEVEL_MAX_DB:
            return clips, plans
    error = abs(predict_duration(order, trial, revised, oa[0].sr) - target)
    # 已经达到目标的场次须保持 15 秒内。原本达不到的只容许一小节量化余量。
    old_error = abs(predict_duration(order, clips, plans, oa[0].sr) - target)
    budget = 15. if old_error <= 15. else old_error + max(revised[k]['b_bar'] for k in recovered)
    if error > budget:
        return clips, plans
    if changes:
        _energies(analyses, trial)
        _populate_clip_acoustics(analyses, trial)
    for a, t in zip(analyses, tracks):
        a.levels = t.levels
    return trial, revised


@measure('plan_set')
def plan_set(analyses: list[TrackAnalysis], total_sec: float | None = None,
             tries: int = 6, *, style_filter: bool = True,
             report: dict | None = None) -> tuple[list[Clip], list[int], list[dict], list[int]]:
    """选段 + 排序 + 规划过渡,并把总时长收敛到 total_sec 附近。

    片段长度和实际损耗是互相依赖的:crossfade 多长要看两侧的能量分档,而
    片段该多长又要扣掉 crossfade。所以按预测时长反复调整每段的目标长度,
    而不是拿一个固定的「每处叠加 25 秒」去估 —— 那个估法实测差了 3.5 分钟。

    返回 (clips, order, plans, kept):`kept` 是剔掉不兼容歌后保留下的
    analyses 下标(没剔就是全下标),渲染要按它取 analyses,否则 order 的下标
    就对不上了。
    """
    from autodj.clip import MAX_SEC, MIN_SEC, plan_clips
    from autodj.style import select_tracks

    kept = select_tracks(analyses, style_filter=style_filter, report=report)
    analyses = [analyses[i] for i in kept]
    if total_sec is None:
        total_sec = max(1200., len(kept) * 80.)

    for i, a in enumerate(analyses):
        c = a.curves
        if c is None:
            continue
        # 选歌标准用「在唱小节」的人声/整混比,不是全片段中位 —— 后者把长 intro
        # 的歌误判成「人声太轻」(Passionfruit 报 −32.3dB,在唱时其实 −9.9)。
        # v50 诊断 F8:旧口径把 7/35 首标成「低于 −13dB」,换在唱小节只剩 3 首。
        sing = _singing_bars(c, np.arange(len(c)))
        if not len(sing):
            continue
        v = float(np.median(c.vocal_db[sing]))
        m = float(np.median(c.rms_db[sing]))
        if v > -110.0 and v - m < -13.0:
            print(f"⚠ {a.name[:44]} 人声比整混低 {v - m:+.1f}dB"
                  f"(选歌标准:低于 -13dB 不适合进 set)", flush=True)

    n = len(analyses)
    if n < 2:
        raise ValueError(f"筛选后只剩 {n} 首,没法排 set")
    want = float(np.clip(total_sec / n + 25.0, MIN_SEC, MAX_SEC))
    best = None
    measurements = _PlanMeasurements()
    for _ in range(tries):
        clips, order = plan_clips(analyses, want)
        oa, oc = [analyses[i] for i in order], [clips[i] for i in order]
        gdb = [20.0 * np.log10(g) for g in _match_gains(oa, oc)]
        bal = vocal_lift(oa, oc)
        # 先收敛时长，再找回错过的首句。否则一个入口提前会让下一轮重选全场片段。
        plans = plan_all(analyses, order, clips, gdb, bal, allow_earlier=False,
                         measurements=measurements)
        dur = predict_duration(order, clips, plans, oa[0].sr)
        if best is None or abs(dur - total_sec) < abs(best[0] - total_sec):
            best = (dur, clips, order, plans, gdb, bal)
        if abs(dur - total_sec) < 15.0:
            break
        nxt = float(np.clip(want + (total_sec - dur) / n, MIN_SEC, MAX_SEC))
        if abs(nxt - want) < 0.5:        # 已经顶到 MIN/MAX,再调也不会动
            break
        want = nxt
    _, clips, order, plans, gdb, bal = best
    clips, plans = _recover_entries(analyses, order, clips, plans, gdb, bal, total_sec,
                                    measurements=measurements)
    dur = predict_duration(order, clips, plans, analyses[0].sr)
    if dur > total_sec + 30.0:
        print(f"\n目标 {total_sec / 60:g} 分钟，{n} 首扣掉 {len(plans)} 处过渡重叠后，"
              f"预计 {dur / 60:.2f} 分钟。可调大 --minutes 或减少歌曲。")
    return clips, order, plans, kept


@dataclass
class _Ramp:
    """一处交接从前一次渲染继承的全部输入，已包含上一处真实入口补偿和回声。"""
    audio: np.ndarray
    carry_gain: float
    mute: bool

    def matches(self, other):
        return (self.mute == other.mute and self.carry_gain == other.carry_gain
                and self.audio.dtype == other.audio.dtype and self.audio.shape == other.audio.shape
                and np.array_equal(self.audio.view('u1'), other.audio.view('u1')))


@dataclass
class _Passage:
    seg: np.ndarray
    region: np.ndarray
    tail: np.ndarray
    tail_gain: np.ndarray
    transition: Transition


@measure('render')
def render(analyses: list[TrackAnalysis], order: list[int], clips: list[Clip],
           paths: list[Path] | None = None, target_lufs: float = -14.0,
           tease: bool = False, plans: list[dict] | None = None,
           stems: bool = True, *,
           preserve_accepted: bool = True,
           use_full_batch_levels: bool = False) -> tuple[np.ndarray, list[Transition]]:
    """按 order 把各自的片段混成一条连续音轨,返回 (音频, 过渡记录)。

    每首歌的主体保持**原速零失真**,只在过渡窗口内把 A 的尾巴沿 S 曲线变速
    到 B 的速度。这样即使整个 set 的 tempo 跨度很大(本例 63→98 BPM),
    每首听起来仍是原样。旧调用的 tease 参数仅保留签名兼容，传入任何值都不插播。
    """
    if not order:
        return np.zeros((0, 2), dtype=np.float32), []

    sr = analyses[order[0]].sr
    ordered = [analyses[i] for i in order]
    oclips = [clips[i] for i in order]
    # 删歌重放时沿用原批次的中位数，避免分轨配平改变其余每一首的音色。
    if use_full_batch_levels:
        reference = _match_gains(analyses, clips)
        gains = [reference[i] for i in order]
    else:
        gains = _match_gains(ordered, oclips)
    gdb = [20.0 * np.log10(g) for g in gains]
    stems = stems and paths is not None
    # 曲内人声配平。标量增益只能同时推整首,而这批素材里有一首的人声/整混比
    # 比其余十首低 7dB —— 推整首会让它的 808 变成全场最猛。见 `vocal_lift`。
    if stems and use_full_batch_levels:
        balances = vocal_lift(analyses, clips)
        bal = [balances[i] for i in order]
    else:
        bal = vocal_lift(ordered, oclips) if stems else [(0.0, 0.0)] * len(ordered)
    if plans is None and stems:
        plans = plan_all(analyses, order, clips, gdb, bal)
    elif stems:
        # 旧 cue、试听工具或调用者给的计划也必须重新核对录音与句界。
        plans = _finalize_entries(ordered, oclips, plans)

    def source_end(plan):
        delay = plan.get('b_delay_sec', 0.) if stems else 0.
        return plan['b_start'] + plan['fade'] * plan['b_bar'] - delay

    def entry_levels(k, plan):
        b, b_clip = ordered[k], oclips[k]
        b_start, b_bar, fade = plan['b_start'], plan['b_bar'], plan['fade']
        b_delay = plan.get('b_delay_sec', 0.) if stems else 0.
        body = plan.get('body_bars', fade) if stems else fade
        body_stop = b_start + body * b_bar - b_delay
        played_end = plans[k]['ramp_at'] if plans is not None and k < len(plans) else b_clip.end
        entry_trim = plan.get('entry_trim_db', 0.)
        # 只延留鼓时，新歌旋律和主唱仍从原来的位置进入主体。曲内配平也
        # 绑定这个源位置，避免一处鼓长短的调整改变下一次已认可的交接。
        b_after0, b_after1 = _measure_after(b.curves, b_start - b_delay, body, b_bar)
        bump_b = lift_mix_bump(b.curves, b_after0, b_after1, bal[k])
        b_mix_db = _level_of(b.curves, b_after0, b_after1, 0.0, bump_b)[2]
        # 补偿只处理「B 这一段相对 B 自己偏轻 / 偏响」,不去追平 A。
        #
        # 追平 A 是错的:A 的退出点常常落在它自己偏静的段落(-18.7dB,而全场
        # 约 -17),于是补偿把 B 往上推 +2.8dB —— 测出来的落差是抹平了,B 的
        # 绝对电平却被推成全场最响,听感上换成了「这首歌太大声」。实测 16:11
        # 那处因此跳到 +7.2dB,而两首歌整段的电平差其实只有 2.8dB。
        #
        # 逐首增益已经把各曲对齐过了(v22 起人声与 LUFS 极差都在 2.5dB 内),
        # 所以这里只剩曲内起伏要管:B 的进场段比 B 自己的中位电平差多少,补它。
        # 锚点选择已经把两侧都挑在各自的常规电平上了,所以这里只剩一点残差要
        # 修 —— 上限压到 2dB。放 6dB 的时候它会去追平 A 的死尾巴,把 B 推成
        # 全场最响(实测 16:11 因此跳 +7.2dB,而两首整段的差只有 2.8dB)。
        b_med = float(np.median(b.curves.rms_db)) + lift_mix_bump(
            b.curves, float(b.curves.bars[0]), float(b.curves.bars[-1]), bal[k])
        corr_db = float(np.clip(b_med - b_mix_db, -SEG_GAIN_TRIM_DB,
                                SEG_GAIN_TRIM_DB))
        if not plan.get('accepted_recipe_reused'):
            corr_db, entry_trim = dynamics.reconcile_entry(
                getattr(b, 'levels', None), body_stop, played_end, corr_db, entry_trim)

        return corr_db, entry_trim

    def is_frozen(plan):
        return (preserve_accepted and plan.get('accepted_recipe_reused', False)
                and not plan.get('continuous_recipe'))

    def ramp_input(k, plan, ramp, begin, idx, tail_frame, tail_gain, mute):
        a = ordered[k-1]
        a_path = paths[order[k-1]] if paths else None
        exit_gate = plan.get('vocal_exit') if stems else None
        t_exit = plan['t_exit']
        if exit_gate:
            end = exit_gate['phrase_end_sec']
            if end < t_exit:
                # 原速整混的帧起点沿用 _lift_span 的截整，避免一帧错位导致相消不净。
                # 只撤去已结束的人声，保留伴奏和上一处实际的曲内、分段配平。
                src = tail_frame + begin
                offset = max(0, int(end * sr) - src)
                if offset < len(ramp):
                    dry = slice_stems(a_path, a.audio, sr, (src+offset+.5)/sr,
                                      (src+len(ramp)+.5)/sr)['vocals']
                    gv = 1. if max(map(abs, bal[k-1])) < .05 else 10.**(bal[k-1][0]/20.)
                    weight = 1. - exit_gain(exit_gate, (src+offset)/sr, len(dry), sr)
                    if tail_gain is not None:
                        weight *= tail_gain[begin+offset:begin+len(ramp)]
                    ramp = ramp.copy()
                    ramp[offset:] -= dry * (weight * gains[k-1] * gv)[:, None]
        frozen = is_frozen(plan)
        # 上一处给这首歌的补偿，在 A 改用分轨时仍然有效。继承接缝处的
        # 实际倍率，避免低频在非零采样处突然跳回未补偿电平。
        carry_gain = 1.
        if tail_gain is not None and len(tail_gain) and not frozen:
            carry_gain = float(tail_gain[min(max(0, idx), len(tail_gain)-1)])

        return _Ramp(ramp, carry_gain, mute)

    def make_body(k, plan, n, corr_db, entry_trim, echo_carry):
        b, b_clip = ordered[k], oclips[k]
        b_path = paths[order[k]] if paths else None
        b_start, b_bar, fade = plan['b_start'], plan['b_bar'], plan['fade']
        b_delay = plan.get('b_delay_sec', 0.) if stems else 0.
        b_source_end = source_end(plan)
        body = plan.get('body_bars', fade) if stems else fade
        body_stop = b_start + body * b_bar - b_delay
        gate = plan.get('vocal_entry') if stems else None
        b_vocal_start = plan.get('b_vocal_start_sec') if stems else None
        # A 独奏段不再回写。B 只从本次正式交接进入，抢拍字头与首句连续。
        mute_outgoing = bool(gate and gate['evidence'] == 'instrumental')
        b_tail = _lift_span(b.audio, b_path if stems else None, sr, b_source_end, b_clip.end, bal[k])
        if gate:
            # 整混里已有一份人声。用相同的原曲帧和增益消掉尚未开门的部分,
            # 过了首字后继续用未重建的整混。此处不能只处理交接窗口。
            count = len(b_tail) if mute_outgoing else min(len(b_tail), max(0, int(np.ceil(
                (b_vocal_start+gate['rise_sec']-n/sr)*sr))))
            if count:
                dry = slice_stems(b_path, b.audio, sr, b_source_end,
                                  b_source_end+(count+1)/sr)['vocals'][:count]
                gv = 1. if max(map(abs, bal[k])) < .05 else 10.**(bal[k][0]/20.)
                b_tail = b_tail.copy()
                b_tail[:count] -= dry * (gv * (1.-vocal_gain(plan, count, sr, n/sr)))[:, None]
        b_tail = b_tail * gains[k]
        tail_gain = entry_gain(len(b_tail), sr, entry_trim, b_bar,
                               offset=b_source_end - b_start)
        b_tail *= tail_gain[:, None]
        # B 在原旋律窗口后已经开始恢复增益。新增的两小节与后续干声
        # 从同一个源帧起算，共用一条衰减曲线，短片段也不能分两次取长度。
        overlap = int(b_source_end*sr) - int(body_stop*sr)
        decay = _decay(len(b_tail) + overlap, sr, corr_db, b_bar, SEG_GAIN_BARS)
        overlap_gain, decay = decay[:overlap], decay[overlap:]
        b_tail *= decay
        tail_gain = tail_gain * decay[:, 0]
        if echo_carry is not None:
            carry_len = min(len(b_tail), len(echo_carry))
            b_tail[:carry_len] += echo_carry[:carry_len]
        return b_tail, tail_gain, overlap_gain

    def mix_pair(k, plan, incoming):
        a, b = ordered[k-1:k+1]
        a_path = paths[order[k-1]] if paths else None
        b_path = paths[order[k]] if paths else None
        ramp, carry_gain, mute_outgoing = incoming.audio, incoming.carry_gain, incoming.mute
        frozen = is_frozen(plan)
        t_exit, a_bar = plan["t_exit"], plan["a_bar"]
        b_start, b_bar = plan["b_start"], plan["b_bar"]
        ratio, bars, fade = plan["ratio"], plan["bars"], plan["fade"]
        b_delay = plan.get("b_delay_sec", 0.0) if stems else 0.0
        a_vocal_end = plan.get("a_vocal_end_sec") if stems else None
        exit_gate = plan.get('vocal_exit') if stems else None
        b_vocal_pickup = plan.get("b_vocal_pickup_sec", 0.0) if stems else 0.0
        instrumental_handoff = plan.get("instrumental_handoff", False) if stems else False
        hybrid_low = plan.get('hybrid_low', False) if stems else False
        melody_span = plan.get('melody_span', 1.)
        melody_carve_db = plan.get('melody_carve_db', 0.)
        b_vocal_start = plan.get('b_vocal_start_sec') if stems else None
        gate = plan.get('vocal_entry') if stems else None
        echo_tail_sec = plan.get('echo_tail_sec', b_bar/2. if plan['tech']=='echo_throw' else 0.) if stems else 0.
        echo_carry = None
        if not 0.0 <= b_vocal_pickup <= min(b_delay, b_start):
            raise ValueError("B 人声起音必须放在已有入口留白里,且源时间不得为负")
        b_source_end = source_end(plan)
        body = plan.get('body_bars', fade) if stems else fade
        if body != fade and (body != 4 or fade != 6 or plan.get('rhythm_bars') != 5
                             or not hybrid_low or not exit_gate or plan.get('accepted_recipe_reused')):
            raise ValueError('延留节奏需要四小节旋律、确认的尾句与六小节分轨窗口')
        ramp_at = plan.get('ramp_at', t_exit - a_bar * bars)
        a_fade_sec = plan.get('a_fade_sec', fade * a_bar)
        if exit_gate:
            a_vocal_end = (exit_gate['phrase_end_sec'] - t_exit) / ratio
        corr_db, entry_trim = entry_levels(k, plan)
        n_fade = int(round(fade * b_bar * sr))

        # A 侧 crossfade 源片段长度 = fade × b_bar × ratio(八度折叠后两侧等长)。
        # 旧版用 fade × a_bar,半速/倍速过渡上两侧长度不一致 → min() 截断 →
        # A 包络中途硬截或 B 中间被剪掉几秒(v50 诊断 F2)。
        a_len = a_fade_sec

        # 不变式:八度折叠后 A 侧变速后的长度 = B 侧长度。若不等说明两侧
        # 取的长度不一致,`min()` 会截断 → A 包络中途硬截或 B 中间被剪掉几秒
        # (v50 诊断 F2)。允许 1 样本容差(浮点四舍五入)。
        _a_post = a_len / ratio if ratio > 1e-6 else a_len
        assert abs(_a_post - fade * b_bar) <= 1.0 / sr + 1e-6, (
            f"crossfade 两侧长度不一致:{a.name[:20]}→{b.name[:20]} "
            f"a_len={a_len:.3f}s / ratio={ratio:.4f} = {_a_post:.3f}s, "
            f"B 侧 {fade * b_bar:.3f}s,差 {abs(_a_post - fade * b_bar):.3f}s")

        gb_lin = gains[k] * 10.0 ** (corr_db / 20.0)
        tech = plan["tech"]
        # 交接点:phrase_drop 的交接点在窗口前半(A 在那淡完,B 从起点满);
        # blend/drop_cut/tight 吸到小节中点
        swap = plan.get('swap', 0.25 if tech == "phrase_drop" else (fade // 2) / fade)
        if b_delay > 0.0:
            # B 整段延后一条小节线时,低频也等 B 的第一小节结束再交出。
            swap = max(swap, (b_delay + b_bar) / (fade * b_bar))
        mode = tech if tech in ("phrase_drop", "bass_swap", "vocal_handoff",
                                "drum_bridge", "drop_cut", "tight",
                                "echo_throw", "vocal_over_beat", "vocal_echo_out") else "blend"
        shift_sec = 0.
        return_trim = 0.
        bass_release = 0.

        if stems:
            # 承接上一段实际增益，B 按入场时的分轨配平与分段修正计算。
            # 两边的主唱和旋律始终沿用 swap。鼓的高通与低频共用 rhythm_swap。
            swap = blend.swap_position(mode, swap)
            rhythm_swap = rhythm_handoff(
                a.curves, b.curves, plan, swap,
                gdb[k-1] + bal[k-1][1] + 20. * np.log10(carry_gain),
                gdb[k] + bal[k][1] + corr_db + entry_trim)
            # crossfade 本来就是分轨合成的,直接把两个系数乘到对应轨上,
            # 不必走 `_lift_span` 那条「整混加差额」的恒等式。
            def _g(side: tuple[float, float], name: str) -> float:
                return 10.0 ** ((side[0] if name == "vocals" else side[1]) / 20.0)

            sa = slice_stems(a_path, a.audio, sr, t_exit, t_exit + a_len)
            sa = {kk: vv * gains[k - 1] * _g(bal[k - 1], kk) for kk, vv in sa.items()}
            if mute_outgoing:
                sa['vocals'].fill(0.)
            sb = slice_stems(b_path, b.audio, sr, b_start, b_source_end)
            opening = entry_gain(len(sb['vocals']), sr, entry_trim, b_bar)[:, None]
            sb = {kk: vv * gb_lin * _g(bal[k], kk) * opening for kk, vv in sb.items()}
            if body < fade:
                rhythm_swap = blend.late_beat_center(sb, sr, plan, rhythm_swap)
            # 用真实入场片段，不能把延后入场的补零区算成空拍。只校正原本就要变速的 A。
            if abs(ratio - 1.) >= tempo.BYPASS and len(ramp) >= sr:
                shift_sec = beat_shift(sa, sb, sr, plan, carry_gain)
            return_trim = blend.returning_bass_trim(sa, sb, sr, plan, carry_gain, rhythm_swap)
            return_at = b_delay * ratio
            if not return_trim:
                return_trim = blend.downbeat_bass_trim(ramp, sa, sr, plan, carry_gain)
                return_at = 0.
            if not return_trim:
                bass_release = blend.bass_release(sa, sb, sr, plan, carry_gain, rhythm_swap)
            low_swap = blend.bass_handoff(sb, sr, plan, rhythm_swap, bass_release)
            low_swap, low_span = blend.requested_low_handoff(plan, low_swap)
            n_delay = int(round(b_delay * sr))
            if n_delay:
                sb = {kk: np.pad(vv, ((n_delay, 0), (0, 0))) for kk, vv in sb.items()}
            if b_vocal_pickup > 0.0:
                # downbeat 前的起句只补人声,节拍位置与 b_tail 接缝不动。
                pickup = slice_stems(b_path, b.audio, sr,
                                     b_start - b_vocal_pickup, b_start)["vocals"]
                n_pickup = min(len(pickup), n_delay)
                offset = -n_pickup / sr
                sb["vocals"][n_delay-n_pickup:n_delay] = (
                    pickup[-n_pickup:] * gb_lin * _g(bal[k], "vocals")
                    * entry_gain(n_pickup, sr, entry_trim, b_bar, offset=offset)[:, None])
            if tech in ("bass_swap", "vocal_handoff", "vocal_over_beat", "vocal_echo_out") and not hybrid_low:
                # B 的鼓只从高频 percussion 进来 —— 主 kick / 低频等交接点才开。
                # 包络管「B 鼓多响」,这里管「B 鼓的内容到哪」,两个一起才有
                # 「后一首的身份逐层被引进」的效果。vocal_handoff 保留这一层,
                # 只把主唱时序拉开。
                sb["drums"] = blend.drums_open(sb["drums"], sr, handoff=rhythm_swap)

            n_a = min(len(next(iter(sa.values()))), int(round(a_len * sr)))
            env_a = blend.envelopes(n_a, swap, sr, mode=mode,
                                   rhythm_swap=rhythm_swap, body_end=body/fade, low_swap=low_swap,
                                   low_span=low_span,
                                   a_vocal_end=(a_vocal_end / (fade * b_bar)
                                                if a_vocal_end is not None else None),
                                   b_delay=b_delay / (fade * b_bar),
                                   b_vocal_pickup=b_vocal_pickup / (fade * b_bar),
                                   instrumental_handoff=instrumental_handoff,
                                   melody_span=melody_span,
                                   b_vocal_start=(b_vocal_start/(fade*b_bar)
                                                  if b_vocal_start is not None else None))
            extension = plan.get('vocal_extension_from')
            if exit_gate:
                env_a['a_vocal'] = exit_gain(extension or exit_gate, int(t_exit * sr)/sr, n_a, sr)
            if melody_carve_db > 0. and not hybrid_low:
                sa['other'] = blend.carve_other(sa['other'][:n_a], sr, env_a, melody_carve_db)
            a_mix = (blend.apply_hybrid(sa, 'a', env_a, n_a, sr, rhythm_swap, melody_carve_db,
                                        return_trim_db=return_trim, return_at=return_at,
                                        release_db=bass_release)
                     if hybrid_low else blend.apply(sa, "a", env_a, n_a))
            if plan.get('vocal_effect') == 'echo' or tech=='echo_throw':
                vocal = sa['vocals'][:n_a]*env_a['a_vocal'][:n_a,None]
                wet = blend.vocal_echo_wet(vocal,sr,b_bar/4.*ratio,
                                            tail_sec=echo_tail_sec*ratio)
                a_mix = np.pad(a_mix,((0,len(wet)-len(a_mix)),(0,0)))+wet
            if tech == "filter_swap":
                a_mix = blend.sweep_filter(a_mix, sr, "highpass", 60.0, 1200.0)
            seg, a_mix = _outgoing(ramp, a_mix * carry_gain, sr, ratio,
                                   n_fade + round(echo_tail_sec * sr), frozen=frozen,
                                   shift_sec=shift_sec)
            if extension:
                # 只补原来淡掉的那部分主唱。同一时间映射，原鼓和伴奏的变速分析、
                # RMS 恢复都不受新增歌词影响。两条人声包络相加恰好等于新包络。
                diff = exit_gain(exit_gate, int(t_exit * sr)/sr, n_a, sr) - env_a['a_vocal']
                extra = sa['vocals'][:n_a] * (diff * carry_gain)[:, None]
                _, voice = _outgoing(np.zeros_like(ramp), extra.astype(np.float32), sr,
                                     ratio, n_fade, shift_sec=shift_sec)
                a_mix += voice
            if echo_tail_sec > 0.:
                echo_carry = a_mix[n_fade:n_fade+int(round(echo_tail_sec*sr))].copy()

            n = min(len(a_mix), n_fade, len(next(iter(sb.values()))))
            env_b = blend.envelopes(n, swap, sr, mode=mode,
                                   rhythm_swap=rhythm_swap, body_end=body/fade, low_swap=low_swap,
                                   low_span=low_span,
                                   a_vocal_end=(a_vocal_end / (fade * b_bar)
                                                if a_vocal_end is not None else None),
                                   b_delay=b_delay / (fade * b_bar),
                                   b_vocal_pickup=b_vocal_pickup / (fade * b_bar),
                                   instrumental_handoff=instrumental_handoff,
                                   melody_span=melody_span,
                                   b_vocal_start=(b_vocal_start/(fade*b_bar)
                                                  if b_vocal_start is not None else None))
            if gate:
                env_b['b_vocal'] = vocal_gain(plan, n, sr)
            b_mix = (blend.apply_hybrid(sb, 'b', env_b, n, sr, rhythm_swap)
                     if hybrid_low else blend.apply(sb, "b", env_b, n))[:n]
            extra_trim = restrain_rendered_entry(a_mix[:n], b_mix, seg, sr,
                                                b_delay - b_vocal_pickup,
                                                b_bar, 4.0 + entry_trim)
            if extra_trim < -0.01:
                # 在 B 源时间轴上施加同一条恢复曲线,接 b_tail 时连续。
                b_mix *= entry_gain(n, sr, extra_trim, b_bar, offset=-b_delay)[:, None]
                entry_trim += extra_trim
            if gate and b_vocal_start is not None and b_vocal_start < 0.:
                # 无整段延后的短落。只在已检查静音的 A 尾部补 B 的抢拍字头,
                # 保持变速后原长,人声不经过 A 的变速器。
                lead = slice_stems(b_path, b.audio, sr, b_start+b_vocal_start,
                                   b_start)['vocals']
                if not len(lead) or len(lead) > len(seg) or b_delay:
                    raise ValueError('短落前的起句不能完整放入 ramp')
                gain = vocal_gain(plan, len(lead), sr, -len(lead)/sr)
                seg = seg.copy()
                seg[-len(lead):] += lead * gain[:, None] * (gb_lin * _g(bal[k], 'vocals')
                                                            * 10.**(entry_trim/20.))
            region = a_mix[:n] + b_mix
        else:
            # 没有分轨可用(合成信号的验证脚本)时退化为 equal-power crossfade。
            # 走的仍是这条渲染路径,所以那些脚本量到的摆位就是真实摆位。
            i0 = int(round(t_exit * sr))
            tail = a.audio[i0:i0 + round(a_len * sr)].astype(np.float32)
            seg, a_seg = _outgoing(ramp, tail * (gains[k - 1] * carry_gain), sr,
                                   ratio, n_fade)
            j0 = int(round(b_start * sr))
            b_seg = b.audio[j0:j0 + n_fade].astype(np.float32) * gb_lin
            n = min(len(a_seg), len(b_seg), n_fade)
            fo, fi = equal_power_fade(n)
            region = a_seg[:n] * fo[:, None] + b_seg[:n] * fi[:, None]

        b_tail, tail_gain, overlap_gain = make_body(k, plan, n, corr_db, entry_trim, echo_carry)
        overlap = len(overlap_gain)
        if overlap:
            region[-overlap:] = (a_mix[n-overlap:n] + b_mix[-overlap:]
                                 * (overlap_gain / 10.**(corr_db/20.)))

        # 这里只算局部偏移。主线程统一写入交接、主唱和节拍的成品时刻。
        # 锚点误差:ramp 起点与退出点对 A 真实小节线的偏离。ramp 起点在
        # `_pick_exit` 里钉在网格上,这里只是如实记录 —— 退场兜底分支走
        # off-grid 位置时它大于 1%,verify_mix 的锚点检查就该真的报出来。
        ga = a.grid
        ne = float(ga.bars[np.argmin(np.abs(ga.bars - ramp_at))])
        ae1 = 100.0 * abs(ramp_at - ne) / max(a_bar, 1e-9)
        nt = float(ga.bars[np.argmin(np.abs(ga.bars - t_exit))])
        ae2 = 100.0 * abs(t_exit - nt) / max(a_bar, 1e-9)
        anchor_error = float(max(ae1, ae2))

        tr = Transition(
            from_track=a.name, to_track=b.name, at=0., bars=bars, fade=fade,
            accepted_recipe_reused=bool(plan.get('accepted_recipe_reused')),
            frozen_audio=bool(frozen),
            bpm_from=plan["bpm_from"], bpm_to=plan["bpm_to"], ratio=ratio,
            anchor_error=anchor_error, tech=plan["tech"], corr_db=corr_db,
            vocal_entry=gate, vocal_exit=exit_gate,
            a_window=(ramp_at, t_exit + a_len),
            b_window=(b_start, b_source_end),
            a_bar=a_bar, b_bar=b_bar,
            a_fade_sec=a_len,
            a_tail_phase=plan.get("a_tail_phase", "unknown"),
            b_onset_phase=plan.get("b_onset_phase", "unknown"),
            body_bars=body,
            rhythm_at=(int(rhythm_swap * n) / sr if stems else None),
            low_at=(int(low_swap * n) / sr if stems else None),
            a_beat_shift_sec=shift_sec,
            a_bass_return_db=return_trim, a_bass_release_db=bass_release,
            b_delay_sec=b_delay, a_vocal_end_sec=a_vocal_end,
            entry_trim_db=entry_trim, b_vocal_pickup_sec=b_vocal_pickup,
            instrumental_handoff=instrumental_handoff, hybrid_low=hybrid_low,
            harm_compat=plan.get('harm_compat'), melody_span=melody_span,
            melody_carve_db=melody_carve_db, b_vocal_start_sec=b_vocal_start,
            echo_tail_sec=echo_tail_sec, a_vocal_event=plan.get('a_vocal_event'),
            b_vocal_event=plan.get('b_vocal_event'), entry_uncertain=plan.get('entry_uncertain',False))
        return _Passage(seg, region, b_tail, tail_gain, tr)

    def prepare_pair(k):
        # 上一处渲染后的额外衰减尚未知。先用同一套主体和包络计算候选，
        # 只在实际继承的波形、声部门控和增益逐位吻合时复用。
        prev, plan = plans[k-2:k]
        start = source_end(prev)
        begin = round((plan['ramp_at'] - start) * sr)
        end = round((plan['t_exit'] - start) * sr)
        n = round(prev['fade'] * prev['b_bar'] * sr)
        corr_db, trim = entry_levels(k-1, prev)
        tail, gains_in, _ = make_body(k-1, prev, n, corr_db, trim, None)
        mute = (prev.get('vocal_entry') or {}).get('evidence') == 'instrumental'
        incoming = ramp_input(k, plan, tail[begin:end].copy(), begin, end, int(start * sr), gains_in, mute)
        del tail, gains_in
        return incoming, mix_pair(k, plan, incoming)

    first, fclip = ordered[0], clips[order[0]]
    # 只保留末曲主体供下一次截取。已定段按成品帧数定位，整场只在最后合并一次。
    parts: list[np.ndarray] = []
    fixed_frames = 0
    current = _lift_span(first.audio, paths[order[0]] if stems else None, sr,
                         fclip.start, fclip.end, bal[0]) * gains[0]
    cur_origin = -fclip.start          # 本地 0 落在成品的第几秒
    a_floor = fclip.start              # A 自己进场的 crossfade 结束的本地时刻
    transitions: list[Transition] = []
    prev_region_end = 0.0             # 上一处 crossfade 结束的成品时刻
    mute_outgoing = False
    tail_gain = None
    tail_frame = int(fclip.start * sr)

    # 只让已有分轨缓存的相邻歌曲并发。冷缓存、短交接、历史回切使用原有顺序。
    workers = min(worker_limit(), len(ordered)-1) if stems and len(ordered) > 2 else 1
    count(f'render_workers_{workers}')
    pending = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='dj-pair') as pool:
        for k in range(1, len(ordered)):
            a, b = ordered[k - 1], ordered[k]
            a_clip, b_clip = clips[order[k - 1]], clips[order[k]]
            # 复用 plan_set 已经算过的规划:重算一遍不但浪费,还会因为 a_floor
            # 的传递方式稍有不同而算出和时长预测不一致的窗口。
            plan = (plans[k - 1] if plans is not None else
                    plan_transition(a, b, a_clip, b_clip, gdb[k - 1], gdb[k], a_floor,
                                    bal[k - 1], bal[k],
                                    recent=[t.tech for t in transitions[-2:]]))

            t_exit = plan['t_exit']
            ramp_at = plan.get('ramp_at', t_exit - plan['a_bar'] * plan['bars'])
            # ---- A 侧 ----
            i_ramp = int(round((ramp_at + cur_origin) * sr))
            i_fade = int(round((t_exit + cur_origin) * sr))
            # 旧时间轴或退化选点可能略微回切上一段的尾部，此时保留原来的全局切片语义。
            if i_ramp < fixed_frames or i_fade < fixed_frames:
                current = np.concatenate([*parts, current])
                parts.clear()
                fixed_frames = 0
            head = current[:i_ramp - fixed_frames]
            head_frames = fixed_frames + len(head)
            ramp = current[i_ramp - fixed_frames:i_fade - fixed_frames]
            prev_frame = round(prev_region_end * sr)
            incoming = ramp_input(k, plan, ramp, i_ramp - prev_frame, i_fade - prev_frame,
                                  tail_frame, tail_gain, mute_outgoing)
            # 窗口始终只保留 workers 个任务（含当前），不会随歌单长度增长。
            for j in range(k+1, min(k+workers, len(ordered))):
                if j in pending:
                    continue
                prev, nxt = plans[j-2:j]
                start = source_end(prev)
                if (nxt.get('ramp_at', -1.) < start + prev.get('echo_tail_sec', 0.)
                        or abs(nxt['ratio'] - 1.) < tempo.BYPASS or is_frozen(prev) or is_frozen(nxt)
                        or not all(has_stems(paths[order[t]]) for t in (j-1, j))):
                    continue
                pending[j] = submit(pool, prepare_pair, j)
            piece = None
            if k in pending:
                try:
                    candidate, prepared = pending.pop(k).result()
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                    # 预计算失败不影响原路径，真实输入失败仍由 mix_pair 抛出。
                    count('parallel_error')
                else:
                    if incoming.matches(candidate):
                        piece = prepared
                        count('parallel_hit')
                    else:
                        count('parallel_retry')
                    del candidate, prepared
            if piece is None:
                piece = mix_pair(k, plan, incoming)
            seg, region, tr = piece.seg, piece.region, piece.transition
            n = len(region)
            b_start, b_source_end = tr.b_window
            b_delay, echo_tail_sec = tr.b_delay_sec, tr.echo_tail_sec
            b_tail, tail_gain = piece.tail, piece.tail_gain
            tail_frame = int(b_source_end * sr)
            gate = tr.vocal_entry
            mute_outgoing = bool(gate and gate['evidence'] == 'instrumental')
            a_at = (head_frames + len(seg)) / sr
            if gate and not mute_outgoing:
                tr.vocal_entry = dict(gate, mix_sec=a_at+b_delay+gate['source_sec']-b_start,
                                      mix_end_sec=a_at+b_delay+gate['phrase_end_sec']-b_start)
            if transitions and a_at <= transitions[-1].at:
                # 不单调就说明退出点排到了进场点之前。宁可炸掉也别交一个成品:
                # v18 第一版就静默产出过 2:58 之后接 2:38。
                raise AssertionError(
                    f"过渡时刻不单调:{a_at:.2f}s 不晚于上一处 {transitions[-1].at:.2f}s "
                    f"({a.name[:30]} 退出点 {t_exit:.2f}s,进场结束 {a_floor:.2f}s)")
            # head、seg 都可能是视图，按段收拢后即可释放未播放的尾巴。
            parts.append(np.concatenate((head, seg, region)))
            fixed_frames = head_frames + len(seg) + n
            current = b_tail.astype(np.result_type(parts[-1], b_tail), copy=False)
            cur_origin = a_at + n / sr - b_source_end
            a_floor = b_source_end+echo_tail_sec
            prev_region_end = a_at + n / sr

            tr.at = a_at
            tr.ramp_start = i_ramp / sr
            tr.crossfade_end = fixed_frames / sr
            if stems:
                tr.rhythm_at += a_at
                tr.low_at += a_at
            transitions.append(tr)

    out = np.concatenate([*parts, current]) if parts else current
    parts.clear()
    if stems and transitions:
        dynamics.balance_regions(out, sr, transitions,
                                 [p.get('accepted_recipe_reused', False) for p in plans])
    return _normalize(_fade_out_tail(out, sr, ordered[-1]), sr, target_lufs), transitions


def _fade_out_tail(audio: np.ndarray, sr: int,
                   last: TrackAnalysis, bars: int = 8) -> np.ndarray:
    """最后一首的结尾淡出。clip.end 不是歌曲自然结尾时会硬截断 —— 加一个
    8 小节的指数淡出,让 set 慢慢结束而不是戛然而止。用户反馈:「最后很舒缓,
    如果能慢慢结束就更完美了」。

    指数淡出(不是线性):自然音乐淡出的形状,听感比线性更顺。
    """
    if last.curves is None or len(last.curves.bars) < bars + 1:
        return audio
    bar = last.grid.bar_period
    n_fade = int(bars * bar * sr)
    n_fade = min(n_fade, len(audio) // 2)   # 别超过一半
    if n_fade < sr:
        return audio
    # 指数淡出:从 1.0 平滑降到 0,前半段几乎不降,最后几小节才明显淡
    u = np.linspace(0.0, 1.0, n_fade)
    env = np.exp(-3.0 * u ** 2)
    # 最后一小节将指数残留的 -26dB 平滑收至数字零。
    env *= 1. - blend._smoothstep((u - .875) / .125)
    audio[-n_fade:] *= env[:, None]
    return audio


def _decay(n: int, sr: int, corr_db: float, bar: float, bars: int) -> np.ndarray:
    """分段增益补偿的包络:过渡处给足,之后**部分**退回并保持。

    早先是 8 小节内退回到 0。但两首歌的电平差往往是整段性的(不是过渡那一瞬
    才差),退回到 0 就等于把差异原样放回来 —— 用户对 11:11 的原话正是
    「音量差别大**且持续时间长**就能听出切歌」,那听到的就是这个退回过程。

    所以退得更慢(32 小节)、而且只退掉一部分,留下 SEG_GAIN_KEEP。剩下的
    这一档不会累积成漂移:它是相对该首自己的逐首增益的偏移,下一首重新算。
    """
    g = np.full(n, 1.0, dtype=np.float32)
    if abs(corr_db) < 0.05 or n == 0:
        return g[:, None]
    lin = 10.0 ** (corr_db / 20.0)
    keep = 10.0 ** (corr_db * SEG_GAIN_KEEP / 20.0)
    m = min(n, int(bars * bar * sr))
    if m > 1:
        u = np.linspace(0.0, 1.0, m)
        g[:m] = lin + (keep - lin) * (u * u * (3.0 - 2.0 * u))
    g[m:] = keep
    return g[:, None]


@measure('mastering')
def _normalize(audio: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    """归一到目标响度，并用已耳测认可的透明 4× 过采样线性前瞻限幅器保护 -1.0 dBTP 真峰值。

    与 v53 被否决的逐样本非线性 tanh 软限不同：55 分钟实测 99.87% 样本增益严格为 1.000，
    仅对极少数采样间真峰值瞬态做平滑纯线性标量包络衰减（HF≥4kHz 占比差异 0.00000%），
    彻底消除 WAV 0.99 采样峰下的 +1.19 dBTP 采样间过载。
    """
    from autodj.mastering import master_normalize

    meter = _meter_cache.get(sr)
    if meter is None:
        meter = pyloudnorm.Meter(sr)
        _meter_cache[sr] = meter
    return master_normalize(audio, sr, target_lufs, meter)
