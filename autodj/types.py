"""跨模块共享的数据结构。

单独成模块是为了打破 sequence 与 render 之间的循环依赖。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
from pathlib import Path

import numpy as np

from autodj.analyze import BeatGrid
from autodj.analyze.curves import BarCurves
from autodj.dynamics import ClipLevels


def pcm_fingerprint(audio: np.ndarray) -> str:
    """录音指纹基于解码后的双声道 float32，不依赖文件名或容器。"""
    return hashlib.sha256(np.ascontiguousarray(audio, dtype='<f4')).hexdigest()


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
    clip_timbre: np.ndarray | None = None  # 已选片段的音色特征,排序时优先用它
    clip_stem_ratio: np.ndarray | None = None  # 已选片段的 [vocal,bass,drums] 相对能量
    clip_style: np.ndarray | None = None  # 已选片段的 9 维律动与伴奏风格向量(批内标准化)
    clip_bpm: float | None = None  # 已选片段区间内的实际 BPM(过渡用同一值)
    genre_embedding: np.ndarray | None = None  # CLAP 512 维曲风语义向量
    genre_label: str | None = None  # 零样本主曲风标签（如 R&B-Slow / HardTrap / MelodicTrap）
    vocal_tonal: float | None = None  # 人声分轨谐波占比（区分演唱与干说唱）

    levels: ClipLevels | None = None  # 当前选段的短时电平，与 clip LUFS 同窗
    source_path: Path | None = None  # 按窗口读分轨，不在内存中常驻整首分轨

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr

    @cached_property
    def pcm_sha256(self) -> str:
        """绑定同一份解码录音。改名可复用,剪辑版、不同前置静音都要重新定位。"""
        return pcm_fingerprint(self.audio)


@dataclass
class Transition:
    """一次过渡的记录,用于 cue sheet 和调试。"""

    from_track: str
    to_track: str
    at: float              # crossfade 起点,成品时间轴(秒),ramp 已结束
    bars: int              # ramp 长度(小节)
    fade: int              # crossfade 长度(小节)
    bpm_from: float        # A 的原始 BPM(ramp 之前)
    bpm_to: float          # B 的 BPM;B 全程原速播放,所以这也是它的实际速度
    ratio: float           # 施加在 **A 的尾巴** 上的速度倍率,>1 为加速
    anchor_error: float = 0.0  # 过渡锚点偏离 A 真实小节线的距离(% of 一小节)
    tech: str = "blend"    # 实际用的手法:blend / tight / drop_cut / filter_swap
    corr_db: float = 0.0   # 分段增益补偿,加在 B 侧
    tease_at: float = 0.0  # 兼容历史 cue，新渲染始终为 0
    # 下面四个是渲染实际用的窗口,记在**各自歌曲的本地时间轴**上。
    # 验证脚本据此复查,而不是自己重算一遍 —— 重算需要复现成品时间轴的
    # 累积状态(A 的 origin、之前每次 crossfade 的位移),做不到就会算出
    # 渲染从未用过的窗口,报出的问题和放过的问题都不可信。
    a_window: tuple[float, float] = (0.0, 0.0)   # A 侧 ramp+crossfade 覆盖区间
    b_window: tuple[float, float] = (0.0, 0.0)   # B 侧 crossfade 覆盖区间
    a_bar: float = 0.0   # 实际用的 A 侧小节长度(crossfade 窗内中位)
    b_bar: float = 0.0   # 实际用的 B 侧小节长度(crossfade 窗内中位)
    # A 侧 crossfade 源片段在本地时间轴上的长度(秒)。八度折叠时它 ≠ fade×a_bar:
    # = fade × b_bar × ratio,变速后铺满整个 crossfade。用于 verify_mix 校验
    # 两侧长度一致(v50 诊断 F2)。
    a_fade_sec: float = 0.0
    # 主唱时序决策。不是人声重叠质量分,而是「A 是否仍在收句 / B 是否立即起句」
    # 这两个事件决定 phrase_drop 是否会听成硬切。
    a_tail_phase: str = "unknown"
    b_onset_phase: str = "unknown"
    ramp_start: float | None = None  # ramp 起点,成品时间轴;直接记录实际样本位置
    crossfade_end: float | None = None  # region → b_tail 接缝,成品时间轴
    b_delay_sec: float = 0.0  # B 整段延后入场;不是静音掉 B 的开头
    a_vocal_end_sec: float | None = None  # A 当前短句结束,相对 crossfade 起点
    entry_trim_db: float = 0.0  # B 开口突出的临时衰减,8 小节内平滑归回
    b_vocal_pickup_sec: float = 0.0  # 小节线前的完整起句,只补人声,节拍仍按 b_delay
    instrumental_handoff: bool = False  # 旋律分开交出,中间由鼓承接
    hybrid_low: bool = False  # 所有非人声分轨的低频统一交出
    harm_compat: float | None = None  # 局部旋律证据,不用于配对否决
    melody_span: float = 1.0  # 旋律换边占crossfade比例
    melody_carve_db: float = 0.0  # 旋律重叠期间A的中频轻收,不影响主唱/鼓/低频
    b_vocal_start_sec: float | None = None  # 音源起音前包络升起,不吞首字
    echo_tail_sec: float = 0.0  # 可延续进b_tail的纯人声回声长度
    a_vocal_event: dict | None = None
    b_vocal_event: dict | None = None
    entry_uncertain: bool = False  # 没找到可靠起句空隙,交由试听而非伪称安全
    vocal_entry: dict | None = None   # 原曲起音、证据类型、淡入长度、成品起音
    tease_window: tuple[float, float] | None = None  # 兼容历史 cue，新渲染始终为 None
    level_bridge_db: float = 0.0  # 交接前 A 的缓变修正量，交接后 B 取反
    accepted_recipe_reused: bool = False
    frozen_audio: bool = False  # 保留已认可配方原有的分段变速处理
    rhythm_at: float | None = None  # 鼓交接的成品秒数，低频一般同步
    a_beat_shift_sec: float = 0.  # A 的局部拍点修正。负数表示提前
    a_bass_return_db: float = 0.  # A 停鼓后低频回归时的局部让位量
    vocal_exit: dict | None = None  # 退出侧已核对的源句、淡出余量
    late_trim_db: float = 0.  # 交接落定后，主段持续变响时的局部修正
    a_bass_release_db: float = 0.  # 进入轻伴奏前逐步释放的低频增益
    body_bars: int | None = None  # 主体旋律交接和分段增益使用的小节数
    low_at: float | None = None  # 所有非人声分轨的低频交接中心，成品秒数
