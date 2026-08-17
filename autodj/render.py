"""混音渲染。

每首歌只放一个片段(`autodj.clip`),片段之间用分轨过渡(`autodj.blend`)。
过渡的做法:把 A 的尾巴沿 S 曲线变速到 B 的速度,让两边小节线对齐,然后
按轨交接 —— 人声一次只有一个,低频一次只有一边。

关键不变式:`cur_origin` 是「当前末尾那首歌的本地时刻 0 落在成品的哪一秒」。
拿歌曲本地时间轴去定位成品位置是错的 —— 成品会持续增长,而且每首歌的尾巴
都被变速过,两个时间轴并不重合。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm
import pyrubberband

from autodj import blend
from autodj.analyze.stems import slice_stems
from autodj.clip import Clip
from autodj.sequence import stretch_ratio
from autodj.types import TrackAnalysis, Transition

TRANSITION_BARS_MIN = 8       # ramp 长度下限(小跳变)
TRANSITION_BARS_MAX = 24      # ramp 长度上限(大跳变)
COMFORT_ZONE_PCT = 6.0        # CDJ ±6% 舒适区,超出此阈值按幅度拉长 ramp
EXIT_CANDIDATES = 12          # 每处过渡在 A 上考察多少个候选退出点
TAIL_BARS = 2                 # 过渡须在片段结束前这么多小节完成
MAX_GAIN_DB = 12.0            # 逐首增益的上限,别把安静的歌连底噪一起推上来
RAMP_KEYFRAMES_PER_SEC = 20   # time map 的关键帧密度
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
SEG_GAIN_MAX_DB = 6.0         # 分段增益补偿的上限。再大就该换锚点而不是硬推
SEG_GAIN_TRIM_DB = 2.0        # 锚点已选在常规电平上,补偿只做小幅残差修正
SEG_GAIN_BARS = 32            # 补偿退回原样的长度(小节)
SEG_GAIN_KEEP = 0.6           # 退不回到 0,保留这个比例

TEASE_BARS_BEFORE = 12        # 预告放在交接点前多少小节
TEASE_LEN_BARS = 2            # 预告露多少小节
TEASE_DB = -14.0              # 预告的音量
TEASE_MIN_SPACING = 90.0      # 两次预告的最短间隔(秒)。毎处过渡都做预告,
                              # 平均 54 秒一次,手法就成了背景噪声 —— 隔开。
TEASE_AFTER_CROSSFADE = 2.0   # 预告必须落在上一处 crossfade 结束这么久之后,
                              # 否则正赶上两首歌交接,第三首人声插进来就是串台。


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


def _match_gains(analyses: list[TrackAnalysis],
                 clips: list[Clip] | None = None) -> list[float]:
    """把每首歌的响度对齐到全 set 的中位数,返回各自的线性增益。

    成品最后会整体归一到目标响度,但那只管总电平,管不了曲间落差 ——
    一首 -15.9 LUFS 接一首 -8.3 LUFS,过渡处就是硬跳 8dB。DJ 台上这一步叫
    gain staging,要在混之前做。基准取中位数:这样一半被推、一半被拉,
    单首的幅度最小,推得过猛会把底噪和母带压缩的呼吸声一起放大。
    """
    mix = np.array([a.loudness if np.isfinite(a.loudness) else np.nan
                    for a in analyses], dtype=float)
    if not np.isfinite(mix).any():
        return [1.0] * len(analyses)

    # 人声电平。只对齐整混 LUFS 是不够的:实测 v18 对齐后各片段整混只差
    # 0.4 dB,而**人声**电平仍横跨 10.8 dB(-26.5 ~ -15.7)。耳朵跟着人声走,
    # 于是听感就是「这首人声太小」「那首显得响」。In My Feelings 的人声比
    # 整混低 17.5 dB(其余 10 首在 -4.1 ~ -10.3),鼓和 808 把人声压在底下。
    voc = np.full(len(analyses), np.nan)
    for i, a in enumerate(analyses):
        if a.curves is None:
            continue
        c = clips[i] if clips else None
        idx = (a.curves.bars_in(c.start, c.end) if c is not None
               else np.arange(len(a.curves)))
        if len(idx):
            v = float(np.median(a.curves.vocal_db[idx]))
            if v > -110.0:                 # -120 是「这一轨是空的」的哨兵值
                voc[i] = v

    # 两个量各自对本 set 的中位数取偏差,再按权重相加。都是 dB 偏差,可以直接
    # 加权 —— 纯按人声对齐会把鼓声猛的歌整体推上去(In My Feelings 要 +6dB,
    # 连鼓带 808 一起上,它就成了全场最猛的一首),所以只走一半。
    d_mix = np.where(np.isfinite(mix), float(np.nanmedian(mix)) - mix, 0.0)
    w = VOCAL_WEIGHT if np.isfinite(voc).sum() >= 2 else 0.0
    d_voc = np.where(np.isfinite(voc), float(np.nanmedian(voc)) - voc, 0.0)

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
        v = float(np.median(a.curves.vocal_db[idx]))
        if v > -110.0:
            rel[i] = v - float(np.median(a.curves.rms_db[idx]))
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
    voc = slice_stems(path, audio, sr, t0, t1)["vocals"]
    n = min(len(seg), len(voc))
    return (seg[:n] * li + voc[:n] * (lv - li)).astype(np.float32)


def equal_power_fade(n: int) -> tuple[np.ndarray, np.ndarray]:
    """等功率交叉淡化曲线。线性淡化在中点的合成功率会掉约 3dB。"""
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)


def _rb_args() -> dict[str, str]:
    """R3 引擎。默认的 R2 更快,但这批素材是密集鼓组,R3 的 transient
    处理明显更干净。变速只发生在过渡窗口,慢一点无所谓。"""
    return {"-3": ""}


def _stretch(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """保持音高的恒速变速。rate > 1 为加速,时长变为原来的 1/rate。"""
    if abs(rate - 1.0) < 1e-3 or not len(audio):
        return audio
    out = pyrubberband.time_stretch(audio, sr, rate, rbargs=_rb_args())
    out = out if out.ndim == 2 else np.repeat(out[:, None], 2, axis=1)
    return _restore_level(audio, out)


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


def _ramp(audio: np.ndarray, sr: int, rate_end: float) -> np.ndarray:
    """把整段 audio 从原速平滑变速到 rate_end。

    做法是给 rubberband 一张 time map,整段**只做一次**变速,速度沿 smoothstep
    连续变化。早期版本把这段切成几百个小片、每片按不同倍率单独 _stretch 再拼
    —— rubberband 每次只看到 60ms(两三个分析帧,不够它判断 transient),而且
    25 秒里留下 400 个拼接点。实测听感是毛躁、杂音、卡顿,幅度越大越明显。
    连续变速必须交给变速器一次算完,不能靠拼接近似。
    """
    if abs(rate_end - 1.0) < 1e-3 or not len(audio):
        return audio
    n = len(audio)
    steps = max(8, int(n / sr * RAMP_KEYFRAMES_PER_SEC))
    u = np.linspace(0.0, 1.0, steps + 1)
    speed = 1.0 + (rate_end - 1.0) * (u * u * (3.0 - 2.0 * u))

    # 输出位置是 1/速度 沿输入的积分(dy/dx = 1/s),梯形法累积
    src = u * n
    inv = 1.0 / speed
    dst = np.concatenate([[0.0], np.cumsum(np.diff(src) * 0.5 * (inv[:-1] + inv[1:]))])
    src_i = np.maximum.accumulate(np.round(src).astype(int))
    dst_i = np.maximum.accumulate(np.round(dst).astype(int))
    src_i[-1] = n                      # timemap_stretch 要求末项等于输入长度
    out = pyrubberband.timemap_stretch(
        audio, sr, list(zip(src_i.tolist(), dst_i.tolist())), rbargs=_rb_args())
    out = out if out.ndim == 2 else np.repeat(out[:, None], 2, axis=1)
    return _restore_level(audio, out)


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


def _pick_technique(a_pct: float, b_pct: float, ratio: float = 1.0,
                    a_drums_db: float = -20.0, b_drums_db: float = -20.0,
                    a_mix_db: float = -15.0, b_mix_db: float = -15.0,
                    b_on_phrase: bool = True,
                    b_bar: float = 0.0) -> tuple[int, str]:
    """按素材和两边相性选手法,返回 (crossfade 小节数, 手法名)。

    手法根据两边的「鼓在不在响 + 能量匹配」选,不是一种打天下 ——
    用户反馈:「很多 DJ 手法是多样的,Mix 还是突然切歌,完全根据歌曲风格
    和节奏来的」。

    phrase_drop(B 砸进来)只在**两边都猛 + 鼓都在响 + 能量匹配**时用:
      这正是用户说好的 #5(PlaqueBoy→Beat Switch)的情形 —— 两边鼓都在响,
      能量差 0.8dB,B 满功率砸进来自然衔接。
    否则退回 blend(让 A 的旋律/层慢慢交出去):
      用户否的 #2(Ice Frozen→Wanna Kick It)就是反例 —— A 退出段鼓停了
      (只有「呜呜呜」旋律),B 进入段鼓和贝斯又没起来,硬砸 = 串台。

    大变速 >10% 也走 blend:A 的尾巴必须先 ramp 到 B 的速度,不能瞬切。
    """
    pct = abs(ratio - 1.0) * 100.0
    if pct > 10.0:
        return 4, "blend"
    # 两边鼓都在响(>-30dB)且能量差 <4dB → phrase_drop(B 砸进来)
    a_drums_on = a_drums_db > -30.0
    b_drums_on = b_drums_db > -30.0
    level_match = abs(a_mix_db - b_mix_db) < 4.0
    # `b_on_phrase` 是新加的必要条件。gain staging 之后「鼓都在响 + 电平差<4dB」
    # 几乎恒真,于是 v43 有 21/34 处都判成 phrase_drop —— 而它只有 2 小节 fade、
    # B 从起点满功率,B 若不在乐句头,这个手法就是把「跳轨」放大成一记硬砸。
    # 不满足就退到 drum_bridge:B 的鼓先接上,A 的旋律有半程交出去,乐句错位
    # 被鼓的连续性盖住,不会听成切歌。
    if a_drums_on and b_drums_on and level_match and b_on_phrase:
        # 2 小节对慢歌也可能是 8 秒以上的长叠加。跨过八度关系时 B 的
        # 实际小节很长、A 的 ramp 又只覆盖 4 秒左右,phrase_drop 会把 B
        # 的整句满功率塞进一个很短的 A 尾巴,听成硬砸。此时 drum_bridge
        # 反而更像正常的 half-time / double-time 交接。
        if b_bar <= 0.0 or 2 * b_bar <= PHRASE_DROP_MAX_SEC:
            return 2, "phrase_drop"
        return 4, "drum_bridge"
    # phrase_drop 不满足 → drum_bridge(B 鼓先接,A 旋律不直接撞 B 内容)
    return 4, "drum_bridge"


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
              mix_bump: float = 0.0) -> tuple[float, float]:
    """[t0, t1) 内的 (中位小节电平 dB, 中位分位)。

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
               floor: float) -> list[tuple[float, float, float]]:
    """在 A 的片段里挑候选退出锚点(A 的本地时间轴),返回
    [(退出时刻, 该处本地 bar 长度, ramp 起点)]。

    `floor` 是 A **自己进场的 crossfade 结束**的本地时刻。退出点必须在它之后,
    否则 ramp 会去切一段还没放出来的素材,成品的过渡时刻就不再单调递增 ——
    这不是理论顾虑,v18 第一版实测出现过 2:58 之后接 2:38。

    整个 ramp + crossfade 窗口都要落在 tempo 稳定区里:crossfade 期间 A 仍在
    响,它那一段如果换了拍,照样对不上 B。

    ramp 起点钉在网格上:从退出点往回数 `bars` 个小节就是 `ramp_at`。早期用
    `t_exit - bar_period*bars` 算,bar_period 带 10ms 级抖动(3.0000→3.0100),
    累计 8~16 小节后 ramp 起点偏离小节线最大 15.9% —— 变速从半拍外开始。
    """
    local = grid.bars
    want = clip.end - bar * (fade + TAIL_BARS)
    lo = max(clip.start, floor) + bar * bars
    cand = local[(local >= lo) & (local <= want + bar)]
    if not len(cand):
        # 没有候选:floor 太靠后(此前进入点选得过晚)。退回 clip 末尾附近
        # 的 last resort。可能偏离网格 —— anchor_error 会记下,verify_mix
        # 的锚点检查就真的能失败。
        t0 = float(np.clip(want, max(lo, clip.start), clip.end - bar * fade))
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
        p = grid.bar_period_over(t0, t0 + grid.local_bar_period(t0) * fade)
        if grid.tempo_stable(ramp_at, t0 + p * fade):
            stable.append((float(t0), p, float(ramp_at)))
            if len(stable) >= EXIT_CANDIDATES:
                break
    if stable:
        return stable

    # 全都不稳定:退回**偏离最少**的那个,而不是默认位置。早期版本直接取默认
    # 位置,那等于放弃检查 —— 实测一首中途变速的歌因此拿到一个横跨突变点的
    # 窗口,而它前面明明有两百多秒的稳定素材可用。
    scored = []
    for t0 in cand[::-1]:
        ramp_at = _snap(t0)
        if ramp_at is None:
            continue
        p = grid.bar_period_over(t0, t0 + grid.local_bar_period(t0) * fade)
        n, bad, run = grid.gap_stats(ramp_at, t0 + p * fade)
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
    val = c.drums_db[idx] + c.vocal_db[idx]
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
    g, c = b.grid, b.curves
    clip_end = b_clip.end
    bars = g.bars[(g.bars >= b_clip.start) & (g.bars < clip_end)]
    if not len(bars):
        return float(b_clip.start)
    med = float(np.median(c.rms_db[c.bars_in(b_clip.start, clip_end)]))
    off = phrase_offset(c, b_clip.start, clip_end)
    first_ok: float | None = None
    for t in bars:
        p = g.bar_period_over(float(t), float(t) + g.local_bar_period(float(t)) * fade)
        if not g.tempo_stable(float(t), float(t) + p * fade):
            continue
        if t > clip_end - p * (MIN_ENTRY_TAIL_BARS + fade):
            continue
        # 量起始**那一小节**的人声 —— rap 第一拍就在唱;窗口太长会把 intro
        # 后面的 rap 拉进来,误判 intro 为 rap 起点
        idx = c.take(float(t), 1)
        if not len(idx):
            continue
        if float(np.median(c.vocal_db[idx])) < -22.0:
            continue
        if level_check:
            # 量 crossfade **之后**那一段的电平 —— 那是耳朵在混音落定后
            # 第一个持续接收的内容,verify_mix 的 after 窗就是这里。进入段
            # 本身正常、之后 10 秒却掉到 −25dB 的失败,量进入段的中位数是
            # 看不见的(实测那里 entry 窗 −8.8dB、之后 −23.7dB)。
            n_win = max(fade, int(np.ceil(LEVEL_WINDOW_SEC / max(p, 1e-3))))
            widx = c.take(float(t) + p * fade, n_win)
            if len(widx) and float(np.median(c.rms_db[widx])) < med - ENTRY_LEVEL_MAX_DB:
                continue
        # 四条硬判据都过了。再要求它落在**乐句头**上 —— 否则 B 从一句中间进来,
        # 拍是对的而乐句错位,听感就是「硬切、不搭」(v43 有 28/34 处如此)。
        # 记下第一个合格点当兜底:等乐句头最多等 ENTRY_PHRASE_MAX_SHIFT 小节,
        # 再往后就会推出 rap 的开头,那比乐句错位更糟。
        if first_ok is None:
            first_ok = float(t)
        i_bar = int(np.argmin(np.abs(c.bars - float(t))))
        if i_bar % PHRASE_BARS != off:
            if float(t) - first_ok <= p * ENTRY_PHRASE_MAX_SHIFT:
                continue
            break              # 等太久了,用兜底那个
        return float(t)
    return float(first_ok) if first_ok is not None else float(b_clip.start)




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


def plan_transition(a: TrackAnalysis, b: TrackAnalysis, a_clip: Clip, b_clip: Clip,
                    ga_db: float, gb_db: float, a_floor: float = 0.0,
                    bal_a: tuple[float, float] = (0.0, 0.0),
                    bal_b: tuple[float, float] = (0.0, 0.0)) -> dict:
    """决定一处过渡的全部参数,都在各自的本地时间轴上。

    单独成函数是因为验证脚本原本复制了这段逻辑,复制品跟着漂了 —— 它漏掉了
    能量匹配那一步,于是报出渲染其实没用过的窗口。一个和被测对象说不上话的
    检查器,给出的「通不过」和「通过」同样没有意义。

    ramp 长度、crossfade 长度、变速比例三者互相依赖:比例要在锚点处才算得准,
    锚点的候选窗口大小取决于长度,而长度又要看锚点两侧的能量。这里迭代到
    稳定为止,并且**用最终长度重新验证**tempo 稳定性。
    """
    ratio = stretch_ratio(a.grid.bpm, b.grid.bpm)
    bars = _ramp_bars(ratio)
    ia = a.curves.bars_in(a_clip.end - 30.0, a_clip.end)
    ib = b.curves.bars_in(b_clip.start, b_clip.start + 30.0)
    a_pct = float(np.median(a.curves.percentile[ia])) if len(ia) else 0.5
    b_pct = float(np.median(b.curves.percentile[ib])) if len(ib) else 0.5
    fade, tech = _pick_technique(a_pct, b_pct, ratio)
    plan = {}

    # B 的进入点直接定为 B 的第一个 rap phrase —— 用户明确要「接下一首的
    # 开头」,而不是电平最匹配的中段。进入点的电平由分段增益补偿处理。
    b_start_fixed = _first_rap_entry(b, b_clip, fade)

    for _ in range(4):
        want = a_clip.end - a.grid.bar_period * (bars + TAIL_BARS)
        bar_here = a.grid.local_bar_period(want)
        # ramp 长度不能超过片段实际放得下的:大跳变要 24 小节的 ramp,而一段
        # 100 秒的素材在扣掉进场 crossfade 和尾部余量后可能只剩十几小节。
        room = (a_clip.end - max(a_clip.start, a_floor)) / bar_here - fade - TAIL_BARS
        bars = int(np.clip(bars, 4, max(4, int(room))))
        exits = _pick_exit(a.grid, a_clip, bars, fade, bar_here, a_floor)
        # 进入点固定为 B 的第一个 rap phrase,只在 A 侧选退出点来匹配它
        b_start = b_start_fixed
        b_bar = b.grid.bar_period_over(b_start, b_start + b.grid.local_bar_period(b_start) * fade)
        b_w0, b_w1 = _measure(b.curves, b_start, fade, b_bar)
        bump_b = lift_mix_bump(b.curves, b_w0, b_w1, bal_b)
        b_db, b_pct, b_mix = _level_of(b.curves, b_w0, b_w1, bal_b[0], bump_b)
        # A 的退出点:优先 **phrase 边界**(每 4 个 downbeat)+ **A 鼓还在响**
        # (drums_db > -30)。用户反馈「前一首还在唱,突然就切,没有鼓点衔接」——
        # 退出点选在 breakdown(鼓停)处,B 进来时没有节拍可以接,当然生硬。
        # phrase 边界让退出落在乐句收尾(听众在等下一段),鼓在响让节拍可以连续。
        best = None
        for t_exit, p, ramp_at in exits:
            # A 侧电平量退出点**之前**的那段(fade 窗够短):那是耳朵在过渡
            # 前听到的 A 的尾巴。量窗口拖长会把前 12 秒的正常电平混进中位数,
            # 把「A 的尾巴在往下走」整个藏掉 —— 三处 verify 报 +7dB 的失败
            # 里两处是 A 死尾巴:窗口 −22dB、之前 10 秒只有 −12dB。
            a_dip0, a_dip1 = t_exit - p * fade, t_exit
            bump_a = lift_mix_bump(a.curves, a_dip0, a_dip1, bal_a)
            a_db, a_pct_here, a_mix = _level_of(a.curves, a_dip0, a_dip1,
                                                bal_a[0], bump_a)
            a_med = float(np.median(a.curves.rms_db)) + lift_mix_bump(
                a.curves, float(a.curves.bars[0]), float(a.curves.bars[-1]), bal_a)
            # 退出点是不是 phrase 边界(每 4 个 downbeat)
            bar_idx = int(np.argmin(np.abs(a.curves.bars - t_exit)))
            is_phrase = (bar_idx % 4 == 0)
            # 退出点处 A 的鼓在不在响(用退出窗口的中位 drums_db)
            exit_idx = a.curves.bars_in(t_exit, t_exit + p * fade)
            drums_here = float(np.median(a.curves.drums_db[exit_idx])) if len(exit_idx) else -80
            drums_on = drums_here > -30
            cost = (abs(a_mix - a_med) * DIP_PENALTY
                    + abs(a_mix - b_mix) * 0.3
                    # phrase 边界强偏好:不在边界罚 2.0(压过电平项)
                    + (0.0 if is_phrase else 2.0)
                    # A 鼓在响强偏好:鼓停了罚 1.5(没有节拍可以衔接 B)
                    + (0.0 if drums_on else 1.5)
                    + (exits[0][0] - t_exit) * 0.01)
            if best is None or cost < best[0]:
                best = (cost, t_exit, p, ramp_at, a_pct_here, a_mix)
        if best is None:
            t_exit = exits[0][0] if exits else float(a_clip.end)
            p = exits[0][1] if exits else bar_here
            ramp_at = exits[0][2] if exits else t_exit - p * bars
            a_pct_here = a_pct
            a_mix = b_mix
        else:
            _, t_exit, p, ramp_at, a_pct_here, a_mix = best
        a_bar = p
        if ramp_at is None:
            ramp_at = t_exit - a_bar * bars

        # 比例要按**被变速的那段素材**的实际速度算。全局 BPM 在中途变速的曲子
        # 上是错的(本批有一首 220s 处从 71.6 跳到 108);只取锚点一瞬间又容易
        # 被网格修复的残留带偏。区间必须取 [ramp 起点, 退出点 + crossfade]
        # 整段:ramp 拉伸的是退出点**之前**那 bars 个小节,只看退出点之后就会
        # 张冠李戴 —— 实测一处过渡的 ramp 素材在 108 BPM,而比例按退出点之后的
        # 72.9 算,于是那段被按错了将近 1.5 倍的比例拉伸。
        bpm_from = a.grid.bpm_over(ramp_at, t_exit + a_bar * fade)
        bpm_to = b.grid.bpm_over(b_start, b_start + b_bar * fade)
        ratio = stretch_ratio(bpm_from, bpm_to)
        nxt_bars = int(np.clip(_ramp_bars(ratio), 4, max(4, int(room))))
        # 手法根据两边的实际状态选:A/B 退出进入段的鼓 + 能量匹配
        exit_ia = a.curves.bars_in(t_exit, t_exit + a_bar * fade)
        a_drum = float(np.median(a.curves.drums_db[exit_ia])) if len(exit_ia) else -80
        b_drum = float(np.median(b.curves.drums_db[ib])) if len(ib) else -80
        # B 的进入点到底有没有落在乐句头 —— `_first_rap_entry` 会尽力,但等不到
        # 就用兜底点。手法要按**实际**的进入点来选,不能假定它总在乐句头。
        b_off = phrase_offset(b.curves, b_clip.start, b_clip.end)
        b_i = int(np.argmin(np.abs(b.curves.bars - b_start)))
        b_on_phrase = (b_i % PHRASE_BARS == b_off)
        nxt_fade, tech = _pick_technique(
            a_pct_here, b_pct, ratio,
            a_drums_db=a_drum, b_drums_db=b_drum,
            a_mix_db=a_mix, b_mix_db=b_mix,
            b_on_phrase=b_on_phrase, b_bar=b_bar)

        plan = {"t_exit": t_exit, "a_bar": a_bar, "b_start": b_start, "b_bar": b_bar,
                "ramp_at": ramp_at,
                "bpm_from": bpm_from, "bpm_to": bpm_to, "ratio": ratio,
                "bars": bars, "fade": fade, "tech": tech,
                "a_pct": a_pct_here, "b_pct": b_pct, "a_db": a_mix, "b_db": b_mix}
        if nxt_bars == bars and nxt_fade == fade:
            break
        bars, fade = nxt_bars, nxt_fade
        # fade 变了,进入点也要重新算(fade 影响稳定窗口和 voc 测量长度)
        b_start_fixed = _first_rap_entry(b, b_clip, fade)
    return plan


def plan_all(analyses: list[TrackAnalysis], order: list[int], clips: list[Clip],
             gdb: list[float],
             bal: list[tuple[float, float]] | None = None) -> list[dict]:
    """把整条链上每处过渡都规划一遍。不碰音频,只查网格和曲线,所以很快。"""
    plans = []
    bal = bal or [(0.0, 0.0)] * len(order)
    floor = clips[order[0]].start
    for k in range(1, len(order)):
        a, b = analyses[order[k - 1]], analyses[order[k]]
        p = plan_transition(a, b, clips[order[k - 1]], clips[order[k]],
                            gdb[k - 1], gdb[k], floor, bal[k - 1], bal[k])
        plans.append(p)
        floor = p["b_start"] + p["fade"] * p["b_bar"]
    return plans


def predict_duration(order: list[int], clips: list[Clip], plans: list[dict]) -> float:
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
        total += (p["t_exit"] - ramp_at) / p["ratio"]
        total += p["fade"] * p["b_bar"]
        prev = p["b_start"] + p["fade"] * p["b_bar"]
    return total + max(0.0, clips[order[-1]].end - prev)


def plan_set(analyses: list[TrackAnalysis], total_sec: float,
             tries: int = 6) -> tuple[list[Clip], list[int], list[dict], list[int]]:
    """选段 + 排序 + 规划过渡,并把总时长收敛到 total_sec 附近。

    片段长度和实际损耗是互相依赖的:crossfade 多长要看两侧的能量分档,而
    片段该多长又要扣掉 crossfade。所以按预测时长反复调整每段的目标长度,
    而不是拿一个固定的「每处叠加 25 秒」去估 —— 那个估法实测差了 3.5 分钟。

    返回 (clips, order, plans, kept):`kept` 是剔掉不兼容歌后保留下的
    analyses 下标(没剔就是全下标),渲染要按它取 analyses,否则 order 的下标
    就对不上了。
    """
    from autodj.clip import MAX_SEC, MIN_SEC, plan_clips
    from autodj.sequence import filter_incompatible

    # 先剔除和整个 set 都对不上速度的歌。它们放在任何位置都会毁掉一处过渡
    # (放中间毁两处),而且是现成的「丢掉几首」路径:35 首 × MIN_SEC 的
    # 理论最短 27 分钟,--minutes 20 根本要不到,只能少放几首。filter_incompatible
    # 之前没接进流水线,sequence 那半边的 TSP/音色代价也被 clip.order_clips
    # 取代,悬着的那半边在这里落地。
    kept, dropped = filter_incompatible(analyses)
    if dropped:
        print(f"剔除 {len(dropped)} 首与整个 set 对不上速度的歌:", flush=True)
        for i, r, j in dropped:
            print(f"  · {analyses[i].name[:40]}  最近邻要变速 {r * 100:+.1f}%"
                  f"(对 {analyses[j].name[:20]})")
        analyses = [analyses[i] for i in kept]

    for i, a in enumerate(analyses):
        c = a.curves
        if c is None:
            continue
        v = float(np.median(c.vocal_db))
        m = float(np.median(c.rms_db))
        if v > -110.0 and v - m < -13.0:
            print(f"⚠ {a.name[:44]} 人声比整混低 {v - m:+.1f}dB"
                  f"(选歌标准:低于 -13dB 不适合进 set)", flush=True)

    n = len(analyses)
    if n < 2:
        raise ValueError(f"筛选后只剩 {n} 首,没法排 set")
    want = float(np.clip(total_sec / n + 25.0, MIN_SEC, MAX_SEC))
    best = None
    for _ in range(tries):
        clips, order = plan_clips(analyses, want)
        oa, oc = [analyses[i] for i in order], [clips[i] for i in order]
        gdb = [20.0 * np.log10(g) for g in _match_gains(oa, oc)]
        plans = plan_all(analyses, order, clips, gdb, vocal_lift(oa, oc))
        dur = predict_duration(order, clips, plans)
        if best is None or abs(dur - total_sec) < abs(best[0] - total_sec):
            best = (dur, clips, order, plans)
        if abs(dur - total_sec) < 15.0:
            break
        nxt = float(np.clip(want + (total_sec - dur) / n, MIN_SEC, MAX_SEC))
        if abs(nxt - want) < 0.5:        # 已经顶到 MIN/MAX,再调也不会动
            break
        want = nxt
    dur = best[0]
    if dur > total_sec + 30.0:
        print(f"\n目标 {total_sec / 60:.0f} 分钟达不到:碎片最长就 MIN_SEC=55 秒,"
              f"{len(analyses)} 首扣掉 {len(best[3])} 处过渡重叠后,"
              f"最短也得 {dur / 60:.0f} 分钟。要么把 --minutes 调大,"
              f"要么源目录少放几首。")
    return best[1], best[2], best[3], kept


def find_hook(b: TrackAnalysis, clip: Clip, bars: int = TEASE_LEN_BARS) -> float:
    """B 的 hook 起点:片段内人声最突出的那几小节。

    用人声轨的电平而不是整混能量 —— 整混的最高点常常是纯器乐的 drop,
    预告那种东西听众认不出是「另一首歌」。要露的是能被认出来的人声。
    """
    c = b.curves
    idx = c.bars_in(clip.start, clip.end)
    if len(idx) < bars + 1:
        return float(clip.start)
    score = np.array([c.vocal_db[idx[i:i + bars]].mean()
                      for i in range(len(idx) - bars)])
    return float(c.bars[idx[int(np.argmax(score))]])


def _tease(out: np.ndarray, sr: int, at: float, hook: np.ndarray,
           ratio: float) -> np.ndarray:
    """在 A 还在放的时候,把 B 的 hook 低音量叠进去,然后撤掉。

    hook 要先变速对齐到 A 当时的速度,否则听感是「串台」而不是「有意为之」。
    两端各留一小段淡化,免得突然出现一个硬边。
    """
    seg = _stretch(hook, sr, 1.0 / ratio) if abs(ratio - 1.0) > 1e-3 else hook
    i0 = int(round(at * sr))
    n = min(len(seg), len(out) - i0)
    if n <= sr // 4:
        return out
    w = min(int(0.25 * sr), n // 3)
    env = np.ones(n, dtype=np.float32)
    env[:w] = np.linspace(0.0, 1.0, w)
    env[-w:] = np.linspace(1.0, 0.0, w)
    out[i0:i0 + n] += seg[:n] * (env[:, None] * 10.0 ** (TEASE_DB / 20.0))
    return out


def render(analyses: list[TrackAnalysis], order: list[int], clips: list[Clip],
           paths: list[Path] | None = None, target_lufs: float = -14.0,
           tease: bool = True, plans: list[dict] | None = None,
           stems: bool = True) -> tuple[np.ndarray, list[Transition]]:
    """按 order 把各自的片段混成一条连续音轨,返回 (音频, 过渡记录)。

    每首歌的主体保持**原速零失真**,只在过渡窗口内把 A 的尾巴沿 S 曲线变速
    到 B 的速度。这样即使整个 set 的 tempo 跨度很大(本例 63→98 BPM),
    每首听起来仍是原样。
    """
    if not order:
        return np.zeros((0, 2), dtype=np.float32), []

    sr = analyses[order[0]].sr
    ordered = [analyses[i] for i in order]
    oclips = [clips[i] for i in order]
    gains = _match_gains(ordered, oclips)
    gdb = [20.0 * np.log10(g) for g in gains]
    stems = stems and paths is not None
    # 曲内人声配平。标量增益只能同时推整首,而这批素材里有一首的人声/整混比
    # 比其余十首低 7dB —— 推整首会让它的 808 变成全场最猛。见 `vocal_lift`。
    bal = vocal_lift(ordered, oclips) if stems else [(0.0, 0.0)] * len(ordered)

    first, fclip = ordered[0], clips[order[0]]
    out = (_lift_span(first.audio, paths[order[0]] if stems else None, sr,
                      fclip.start, fclip.end, bal[0]) * gains[0]).copy()
    cur_origin = -fclip.start          # 本地 0 落在成品的第几秒
    a_floor = fclip.start              # A 自己进场的 crossfade 结束的本地时刻
    transitions: list[Transition] = []
    last_tease_at = float("-inf")     # 上一次预告的成品时刻(限流)
    prev_region_end = 0.0             # 上一处 crossfade 结束的成品时刻

    for k in range(1, len(ordered)):
        a, b = ordered[k - 1], ordered[k]
        a_path = paths[order[k - 1]] if paths else None
        b_path = paths[order[k]] if paths else None
        a_clip, b_clip = clips[order[k - 1]], clips[order[k]]
        # 复用 plan_set 已经算过的规划:重算一遍不但浪费,还会因为 a_floor
        # 的传递方式稍有不同而算出和时长预测不一致的窗口。
        plan = (plans[k - 1] if plans is not None else
                plan_transition(a, b, a_clip, b_clip, gdb[k - 1], gdb[k], a_floor))

        t_exit, a_bar = plan["t_exit"], plan["a_bar"]
        b_start, b_bar = plan["b_start"], plan["b_bar"]
        ratio, bars, fade = plan["ratio"], plan["bars"], plan["fade"]
        ramp_at = plan.get("ramp_at", t_exit - a_bar * bars)   # A 本地,钉在网格上
        at_candidate = float(ramp_at + cur_origin - a_bar * TEASE_BARS_BEFORE)

        # 分段增益:把两侧「将要叠在一起的那段」的电平差补掉一半,过渡后
        # 在 SEG_GAIN_BARS 小节内平滑退回原样。逐首增益按整曲响度算,管不了
        # 曲内起伏 —— 那正是用户说「第三首对比第四首有点小」的原因。
        # 整个差值都加在 B 上,不是一半。补偿只施加于 B 这一侧,取一半就只补了
        # 一半的落差 —— 实测 15:15 那处差 6.3dB,按一半补完仍然跳 6.3dB。
        # plan["a_db"] / plan["b_db"] 是人声/整混的加权值,用来选窗口;gain 补偿
        # 要的是**整混跳变**,所以用 _level_of 回传的纯整混分量重算一遍。
        # A 侧量退出点前的尾巴,这是「A 死尾巴」类失败的窗口(见 plan_transition
        # 里同一处);B 侧量 **crossfade 之后** 的一段 —— verify 的 after 窗
        # 就是它:耳朵在混音落定后第一个持续接到的电平,补偿要对上那个。
        a_dip0, a_dip1 = t_exit - a_bar * fade, t_exit
        bump_a = lift_mix_bump(a.curves, a_dip0, a_dip1, bal[k - 1])
        a_mix_db = _level_of(a.curves, a_dip0, a_dip1, 0.0, bump_a)[2]
        b_after0, b_after1 = _measure_after(b.curves, b_start, fade, b_bar)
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

        n_fade = int(round(fade * b_bar * sr))

        # ---- A 侧 ----
        i_ramp = int(round((ramp_at + cur_origin) * sr))
        i_fade = int(round((t_exit + cur_origin) * sr))
        seg = _ramp(out[i_ramp:i_fade], sr, ratio)

        a_len = fade * a_bar
        gb_lin = gains[k] * 10.0 ** (corr_db / 20.0)
        tech = plan["tech"]
        # 交接点:phrase_drop 的交接点在窗口前半(A 在那淡完,B 从起点满);
        # blend/drop_cut/tight 吸到小节中点
        swap = 0.25 if tech == "phrase_drop" else (fade // 2) / fade
        mode = tech if tech in ("phrase_drop", "drum_bridge", "drop_cut", "tight") else "blend"

        if stems:
            # crossfade 本来就是分轨合成的,直接把两个系数乘到对应轨上,
            # 不必走 `_lift_span` 那条「整混加差额」的恒等式。
            def _g(side: tuple[float, float], name: str) -> float:
                return 10.0 ** ((side[0] if name == "vocals" else side[1]) / 20.0)

            sa = slice_stems(a_path, a.audio, sr, t_exit, t_exit + a_len)
            sa = {kk: vv * gains[k - 1] * _g(bal[k - 1], kk) for kk, vv in sa.items()}
            sb = slice_stems(b_path, b.audio, sr, b_start, b_start + fade * b_bar)
            sb = {kk: vv * gb_lin * _g(bal[k], kk) for kk, vv in sb.items()}

            n_a = min(len(next(iter(sa.values()))), int(round(a_len * sr)))
            env_a = blend.envelopes(n_a, swap, sr, mode=mode)
            a_mix = blend.apply(sa, "a", env_a, n_a)
            if tech == "filter_swap":
                a_mix = blend.sweep_filter(a_mix, sr, "highpass", 60.0, 1200.0)
            a_mix = _stretch(a_mix, sr, ratio)

            n = min(len(a_mix), n_fade, len(next(iter(sb.values()))))
            env_b = blend.envelopes(n, swap, sr, mode=mode)
            region = a_mix[:n] + blend.apply(sb, "b", env_b, n)[:n]
        else:
            # 没有分轨可用(合成信号的验证脚本)时退化为 equal-power crossfade。
            # 走的仍是这条渲染路径,所以那些脚本量到的摆位就是真实摆位。
            i0 = int(round(t_exit * sr))
            a_seg = _stretch(a.audio[i0:i0 + int(round(a_len * sr))].astype(np.float32)
                             * gains[k - 1], sr, ratio)
            j0 = int(round(b_start * sr))
            b_seg = b.audio[j0:j0 + n_fade].astype(np.float32) * gb_lin
            n = min(len(a_seg), len(b_seg), n_fade)
            fo, fi = equal_power_fade(n)
            region = a_seg[:n] * fo[:, None] + b_seg[:n] * fi[:, None]

        # ---- 预告:在 A 还在独奏时露一下 B 的 hook ----
        # 限流两条:上一处 crossfade 必须已经结束(不然正赶上两首歌交接,再插
        # 第三首人声就是串台),且和上一次预告拉开 TEASE_MIN_SPACING(毎处过渡
        # 都做预告,平均 54 秒一次,手法就成了背景噪声)。
        head = out[:i_ramp]
        tease_at = 0.0
        if tease and stems and tech != "drop_cut" \
                and at_candidate - last_tease_at >= TEASE_MIN_SPACING:
            hook_at = find_hook(b, b_clip)
            hs = slice_stems(b_path, b.audio, sr, hook_at,
                             hook_at + TEASE_LEN_BARS * b_bar)
            # 预告放在 ramp 起点之前若干小节 —— 那一段还没被变速,吸到 A 的
            # 小节线上就是真的落在小节线上。
            at = float(ramp_at + cur_origin - a_bar * TEASE_BARS_BEFORE)
            grid_out = a.grid.bars + cur_origin
            near = grid_out[(grid_out > prev_region_end + TEASE_AFTER_CROSSFADE)
                            & (grid_out < (i_ramp / sr))]
            if len(near):
                at = float(near[np.argmin(np.abs(near - at))])
                head = _tease(head.copy(), sr, at,
                              hs["vocals"] * gains[k], b_bar / a_bar)
                tease_at = at
                last_tease_at = at

        b_tail = _lift_span(b.audio, b_path if stems else None, sr,
                            b_start + fade * b_bar, b_clip.end,
                            bal[k]) * gains[k]
        a_at = (len(head) + len(seg)) / sr
        if transitions and a_at <= transitions[-1].at:
            # 不单调就说明退出点排到了进场点之前。宁可炸掉也别交一个成品:
            # v18 第一版就静默产出过 2:58 之后接 2:38。
            raise AssertionError(
                f"过渡时刻不单调:{a_at:.2f}s 不晚于上一处 {transitions[-1].at:.2f}s "
                f"({a.name[:30]} 退出点 {t_exit:.2f}s,进场结束 {a_floor:.2f}s)")
        out = np.concatenate([head, seg, region, b_tail * _decay(
            len(b_tail), sr, corr_db, b_bar, SEG_GAIN_BARS)])
        cur_origin = a_at + n / sr - (b_start + fade * b_bar)
        a_floor = b_start + fade * b_bar
        prev_region_end = a_at + n / sr

        # 锚点误差:ramp 起点与退出点对 A 真实小节线的偏离。ramp 起点在
        # `_pick_exit` 里钉在网格上,这里只是如实记录 —— 退场兜底分支走
        # off-grid 位置时它大于 1%,verify_mix 的锚点检查就该真的报出来。
        ga = a.grid
        ne = float(ga.bars[np.argmin(np.abs(ga.bars - ramp_at))])
        ae1 = 100.0 * abs(ramp_at - ne) / max(a_bar, 1e-9)
        nt = float(ga.bars[np.argmin(np.abs(ga.bars - t_exit))])
        ae2 = 100.0 * abs(t_exit - nt) / max(a_bar, 1e-9)
        anchor_error = float(max(ae1, ae2))

        transitions.append(Transition(
            from_track=a.name, to_track=b.name, at=a_at, bars=bars, fade=fade,
            bpm_from=plan["bpm_from"], bpm_to=plan["bpm_to"], ratio=ratio,
            anchor_error=anchor_error, tech=plan["tech"], corr_db=corr_db,
            tease_at=tease_at,
            a_window=(ramp_at, t_exit + a_len),
            b_window=(b_start, b_start + fade * b_bar),
            a_bar=a_bar, b_bar=b_bar))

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
    env = np.exp(-3.0 * u ** 2)   # 指数曲线,前缓后陡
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


def _normalize(audio: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    """归一到目标响度,并留 headroom 防削波。"""
    meter = pyloudnorm.Meter(sr)
    current = meter.integrated_loudness(audio)
    if not np.isfinite(current):
        return audio.astype(np.float32)
    out = audio * 10.0 ** ((target_lufs - current) / 20.0)
    peak = float(np.abs(out).max())
    if peak > 0.99:
        out *= 0.99 / peak
    return out.astype(np.float32)
