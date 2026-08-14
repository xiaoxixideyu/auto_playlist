"""跨模块共享的数据结构。

单独成模块是为了打破 sequence 与 render 之间的循环依赖。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autodj.analyze import BeatGrid
from autodj.analyze.curves import BarCurves


@dataclass
class TrackAnalysis:
    """一首歌的分析结果 + 解码后的音频。"""

    name: str
    audio: np.ndarray      # (n, 2) float32
    sr: int
    grid: BeatGrid
    loudness: float        # LUFS
    timbre: np.ndarray | None = None   # 整曲音色特征,用于排序时判断两首搭不搭
    curves: BarCurves | None = None    # 逐小节的人声 / 能量曲线

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr


@dataclass
class Transition:
    """一次过渡的记录,用于 cue sheet 和调试。"""

    from_track: str
    to_track: str
    at: float              # 过渡开始处,成品时间轴(秒)
    bars: int              # ramp 长度(小节)
    fade: int              # crossfade 长度(小节)
    bpm_from: float        # A 的原始 BPM(ramp 之前)
    bpm_to: float          # B 的 BPM;B 全程原速播放,所以这也是它的实际速度
    ratio: float           # 施加在 **A 的尾巴** 上的速度倍率,>1 为加速
    anchor_error: float = 0.0  # 过渡锚点偏离 A 真实小节线的距离(% of 一小节)
    tech: str = "blend"    # 实际用的手法:blend / tight / drop_cut / filter_swap
    corr_db: float = 0.0   # 分段增益补偿,加在 B 侧
    tease_at: float = 0.0  # 预告出现的成品时刻,0 表示这处没做预告
    # 下面四个是渲染实际用的窗口,记在**各自歌曲的本地时间轴**上。
    # 验证脚本据此复查,而不是自己重算一遍 —— 重算需要复现成品时间轴的
    # 累积状态(A 的 origin、之前每次 crossfade 的位移),做不到就会算出
    # 渲染从未用过的窗口,报出的问题和放过的问题都不可信。
    a_window: tuple[float, float] = (0.0, 0.0)   # A 侧 ramp+crossfade 覆盖区间
    b_window: tuple[float, float] = (0.0, 0.0)   # B 侧 crossfade 覆盖区间
    a_bar: float = 0.0   # 实际用的 A 侧小节长度(crossfade 窗内中位)
    b_bar: float = 0.0   # 实际用的 B 侧小节长度(crossfade 窗内中位)

