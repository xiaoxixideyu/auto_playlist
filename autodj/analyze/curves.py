"""逐小节特征曲线。

放弃语义标签(verse / chorus)。上一轮 MSAF 在 11 首素材上切出 7 段 chorus、
6 秒的碎片段,breakdown 全部漏检,还要手工打四处 scipy 补丁 —— 不可用。而
选段、drop cut、滤波交换真正要的是连续量:「这一小节人声多不多、能量在
全曲排第几」。有了连续量就不必先分类。

人声密度改成直接量**人声轨**的响度,而不是 PLAN 原定的「HPSS 谐波在
200-3500Hz 的占比」。后者在单曲内部几乎是条直线(量到的是这首歌的混音亮度,
不是某一小节有没有人在唱),五处已知答案上分不开好坏 —— 详见
`autodj/analyze/stems.py` 的模块注释和 `tools/metric_search.py`。

曲线定义在已经验证过的节拍网格上(beat_this,8 首全部通过对齐度检查),
第 i 个值描述 [bars[i], bars[i+1]) 这一个小节。
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from autodj.analyze.harmony import bar_chroma
from autodj.analyze.rhythm import rhythm_levels

# 人声相对整混的电平,映射到 0-1 活跃度的两端。取值是在本批 11 首素材上
# 量出来的分布(见 tools/inspect_curves.py 打印的分位数):没人唱的小节
# 落在 -30dB 以下,人声当主角的小节在 -8dB 附近。
VOCAL_FLOOR_DB = -30.0
VOCAL_FULL_DB = -8.0

FRAME_HOP = 0.05        # 帧级曲线的步长(秒)。一个 70BPM 的小节里 68 帧,
                        # 足够看出「一问一答」这种小节内的错落


@dataclass
class BarCurves:
    """一首歌的逐小节曲线。所有 bar 数组等长,第 i 项对应第 i 个小节。"""

    bars: np.ndarray          # 小节起点(秒)
    vocal: np.ndarray         # 0-1,人声活跃度(人声轨相对整混的电平映射而来)
    energy: np.ndarray        # 0-1,能量(相对全曲 95 分位归一)
    percentile: np.ndarray    # 0-1,该小节能量在全曲所有小节里的分位
    rms_db: np.ndarray        # 整混该小节的 RMS,dBFS
    vocal_db: np.ndarray      # 人声轨该小节的 RMS,dBFS。冲突要用绝对电平
    bass_db: np.ndarray       # 贝斯轨,dBFS。低频交换要看这个
    drums_db: np.ndarray      # 鼓轨,dBFS
    frame_t: np.ndarray       # 帧时刻(秒)
    frame_vocal: np.ndarray   # 逐帧人声电平,dBFS
    beat_db: np.ndarray | None = None  # 鼓轨 + bass中有起音证据的节奏
    harmonic_chroma: np.ndarray | None = None  # 每小节12维,局部旋律交接证据
    harmonic_db: np.ndarray | None = None  # other旋律电平,避免把纯808当和声

    def __len__(self) -> int:
        return len(self.bars)

    def bars_in(self, t0: float, t1: float) -> np.ndarray:
        """起点落在 [t0, t1) 内的小节下标。"""
        return np.flatnonzero((self.bars >= t0) & (self.bars < t1))

    def take(self, t0: float, n: int) -> np.ndarray:
        """从最接近 t0 的小节开始,连续 n 个小节的下标。

        过渡两侧要逐小节配对比较,双方各取 fade 个小节 —— 用时间区间去截会
        因为两边小节长度不同而取到不同的个数,配不上对。
        """
        if not len(self.bars):
            return np.zeros(0, dtype=int)
        i = int(np.argmin(np.abs(self.bars - t0)))
        return np.arange(i, min(i + n, len(self.bars)))

    def frames_in(self, t0: float, t1: float) -> np.ndarray:
        i0, i1 = np.searchsorted(self.frame_t, [t0, t1])
        return self.frame_vocal[i0:i1]

    def run_from(self, i: int, lo: float) -> int:
        """从第 i 小节起,percentile ≥ lo 能连续维持多少小节。片段选择要用。"""
        n = 0
        while i + n < len(self.percentile) and self.percentile[i + n] >= lo:
            n += 1
        return n

    def rhythm(self) -> np.ndarray:
        """旧缓存/合成数据没有新字段时保持原鼓轨口径。"""
        return self.drums_db if self.beat_db is None else self.beat_db


def _rms_db(mono: np.ndarray, sr: int, edges: np.ndarray) -> np.ndarray:
    """按给定的样本边界逐段算 RMS(dBFS)。"""
    out = np.full(len(edges) - 1, -120.0)
    for i in range(len(out)):
        seg = mono[edges[i]:edges[i + 1]]
        if len(seg):
            r = float(np.sqrt((seg.astype(np.float64) ** 2).mean()))
            if r > 1e-9:
                out[i] = 20.0 * np.log10(r)
    return out


def compute_curves(audio: np.ndarray, sr: int, bars: np.ndarray,
                   stems: dict[str, np.ndarray] | None = None) -> BarCurves:
    """算出一首歌的曲线。`stems` 由 `autodj.analyze.stems.separate` 提供。

    人声活跃度取「人声轨相对整混的电平」而不是人声轨的绝对电平:后者跟着
    mastering 响度走,跨曲不可比;前者问的是「这一小节里人声占多大分量」,
    正是要区分的东西。绝对电平另存 `vocal_db`,渲染时加上逐首增益就是它在
    成品里的真实电平 —— 冲突判定要用那个。
    """
    bars = np.asarray(bars, dtype=float)
    if len(bars) < 2:
        raise ValueError("至少需要两条小节线才能算曲线")

    mono = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    edges = np.clip((bars * sr).astype(np.int64), 0, len(mono))

    rms_db = _rms_db(mono, sr, edges)
    if stems is None:
        # 合成信号(click track 等)没有分轨可分,给一条恒定的静音人声线。
        # 那些验证脚本量的是摆位而不是人声,不需要真的分离;这里退化而不是
        # 报错,是为了让它们仍然能跑在**渲染真正用的那条**代码路径上。
        vocal_db = bass_db = drums_db = np.full_like(rms_db, -120.0)
        beat_db = drums_db.copy()
        harmonic_chroma = np.zeros((len(rms_db), 12))
        harmonic_db = np.full_like(rms_db, -120.)
    else:
        vocal_db = _rms_db(stems["vocals"].mean(axis=1), sr, edges)
        bass_db = _rms_db(stems["bass"].mean(axis=1), sr, edges)
        drums_db = _rms_db(stems["drums"].mean(axis=1), sr, edges)
        beat_db = rhythm_levels(stems, sr, bars, drums_db, bass_db)
        harmonic_chroma = bar_chroma(stems["other"]+stems["bass"], sr, bars)
        harmonic_db = _rms_db(stems["other"].mean(axis=1), sr, edges)

    rel = vocal_db - rms_db
    vocal = np.clip((rel - VOCAL_FLOOR_DB) / (VOCAL_FULL_DB - VOCAL_FLOOR_DB), 0.0, 1.0)

    rms = 10.0 ** (rms_db / 20.0)
    p95 = float(np.percentile(rms, 95))
    energy = np.clip(rms / p95, 0.0, 1.0) if p95 > 0 else np.zeros_like(rms)
    percentile = np.argsort(np.argsort(rms)) / max(len(rms) - 1, 1)

    # 帧级人声电平。小节均值会把「A 唱一句 B 答一句」平均掉,而那正是用户说
    # 「重叠了但没打架」的情形,必须能看见。
    step = max(1, int(FRAME_HOP * sr))
    vmono = mono if stems is None else stems["vocals"].mean(axis=1)
    n_frames = len(vmono) // step
    fedges = np.arange(n_frames + 1) * step
    frame_vocal = _rms_db(vmono, sr, fedges)
    frame_t = (fedges[:-1] + step / 2) / sr

    return BarCurves(
        bars=bars[:-1], vocal=vocal, energy=energy, percentile=percentile,
        rms_db=rms_db, vocal_db=vocal_db, bass_db=bass_db, drums_db=drums_db,
        frame_t=frame_t, frame_vocal=frame_vocal,
        beat_db=beat_db, harmonic_chroma=harmonic_chroma, harmonic_db=harmonic_db,
    )


def curves_to_arrays(c: BarCurves) -> dict[str, np.ndarray]:
    return {f.name: getattr(c, f.name) for f in fields(c) if getattr(c, f.name) is not None}


def curves_from_arrays(d: dict[str, np.ndarray]) -> BarCurves:
    keep = {f.name for f in fields(BarCurves)}
    return BarCurves(**{k: np.asarray(v) for k, v in d.items() if k in keep})
