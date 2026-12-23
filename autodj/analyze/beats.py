"""节拍分析。

优先用 beat_this(ISMIR 2024)—— 它直接输出 downbeat,不需要猜。
低频能量启发式在实测中 5/8 首判错小节头(低码率素材 + 808 密集 +
非量化鼓组),那条路走不通,只留作 beat_this 不可用时的降级。
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

BEATS_PER_BAR = 4
_SUPPORT_WIN = 8.0        # 统计支持度的时间窗,单位为小节
_SUPPORT_TOL = 0.15       # 落在网格上的容差,单位为小节
_f2b = None


@dataclass
class BeatGrid:
    """一首歌的节拍网格。"""

    bpm: float
    beats: np.ndarray          # 每拍时间点(秒)
    bars: np.ndarray           # 小节线时间点(秒)
    confidence: float          # 0-1,小节间隔的规整程度
    source: str                # 'beat_this' 或 'librosa'

    @property
    def beat_period(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_period(self) -> float:
        return self.beat_period * BEATS_PER_BAR

    def downbeats(self) -> np.ndarray:
        return self.bars

    def nearest_downbeat(self, t: float) -> float:
        if not len(self.bars):
            return t
        return float(self.bars[np.argmin(np.abs(self.bars - t))])

    def local_bar_period(self, t: float, span: int = 4) -> float:
        """t 附近的小节长度,取 ±span 个间隔的中位数。

        整首歌只有一个 bpm 是不够的:本批素材里有一首在 220s 处从 71.6 跳到
        107 BPM(所谓 beat switch)。拿全局 bpm 去算过渡处的变速比例,方向和
        幅度都会错 —— 那首歌的过渡实测被推成了「A 先对上 B、然后突然快一截」。
        """
        if len(self.bars) < 3:
            return self.bar_period
        gaps = np.diff(self.bars)
        i = int(np.argmin(np.abs(self.bars[:-1] - t)))
        lo, hi = max(0, i - span), min(len(gaps), i + span + 1)
        p = float(np.median(gaps[lo:hi]))
        return p if p > 0 else self.bar_period

    def local_bpm(self, t: float, span: int = 4) -> float:
        """t 附近的实际 BPM。"""
        p = self.local_bar_period(t, span)
        return BEATS_PER_BAR * 60.0 / p if p > 0 else self.bpm

    def bar_period_over(self, t0: float, t1: float) -> float:
        """[t0, t1] 区间内的小节长度,取该区间所有间隔的中位数。

        和 `local_bar_period` 的区别是取整段而不是锚点附近 ±4 个间隔。紧邻
        tempo 突变时,后者会取到突变另一侧的值 —— 实测某处锚点算出 107 BPM,
        而同一处按整个 crossfade 区间算是 72.9 BPM(锚点正好落在快段的末尾,
        往后就回到慢段了)。这两个数会分别去定位 ramp 和计算变速比例,
        对不上就等于自相矛盾。
        """
        if len(self.bars) < 3 or t1 <= t0:
            return self.bar_period
        gaps = np.diff(self.bars)
        sel = (self.bars[:-1] >= t0) & (self.bars[:-1] <= t1)
        g = gaps[sel]
        if len(g) < 2:
            return self.local_bar_period((t0 + t1) / 2)
        p = float(np.median(g))
        return p if p > 0 else self.bar_period

    def bpm_over(self, t0: float, t1: float) -> float:
        """[t0, t1] 区间内的 BPM,取该区间所有间隔的中位数。

        比 `local_bpm` 的 ±4 个间隔更稳。过渡真正关心的是「整个 crossfade
        期间这首歌多快」,而不是锚点那一瞬间 —— 而锚点常常正好落在曲子开头,
        那里的网格最容易有修复残留(实测某首前 4 小节里 3 个坏间隔,按 ±4
        取中位数得出 61.5 BPM,真实值是 69)。
        """
        if len(self.bars) < 3 or t1 <= t0:
            return self.bpm
        gaps = np.diff(self.bars)
        sel = (self.bars[:-1] >= t0) & (self.bars[:-1] <= t1)
        g = gaps[sel]
        if len(g) < 2:
            return self.local_bpm((t0 + t1) / 2)
        p = float(np.median(g))
        return BEATS_PER_BAR * 60.0 / p if p > 0 else self.bpm

    def gap_stats(self, t0: float, t1: float,
                  tol: float = 0.06) -> tuple[int, int, int]:
        """[t0, t1] 内小节间隔的一致性。

        返回 (间隔总数, 偏离中位数的个数, 最长连续偏离段)。判据和诊断共用
        这一个函数,免得两边各写一套然后打架 —— 之前就是渲染按「最长连续段」
        判、检查脚本按「偏离个数」判,同一个窗口一个说稳一个说不稳。
        """
        if len(self.bars) < 3 or t1 <= t0:
            return 0, 0, 0
        gaps = np.diff(self.bars)
        sel = (self.bars[:-1] >= t0) & (self.bars[:-1] <= t1)
        g = gaps[sel]
        if len(g) < 2:
            return len(g), 0, 0
        med = float(np.median(g))
        if med <= 0:
            return len(g), 0, 0

        bad = np.abs(g - med) / med > tol
        run = best = 0
        for flag in bad:
            run = run + 1 if flag else 0
            best = max(best, run)
        return len(g), int(bad.sum()), int(best)

    def tempo_stable(self, t0: float, t1: float, tol: float = 0.06,
                     max_run: int = 2, max_bad: int = 1) -> bool:
        """[t0, t1] 内 tempo 是否稳定。

        过渡窗口跨过 tempo 突变点时,A 的尾巴只能整体施加一个变速比例,
        突变之后那一半必然对不上 B —— 所以锚点要挑在稳定区里。

        两个条件都要满足:没有过长的**连续**偏离段(max_run),且偏离的总占比
        不超过 max_frac。前后试过三版更简单的写法,都不行:

        - 按单个间隔判(任一间隔超标即不稳定):太脆。网格修复会留下一两个
          孤立的坏间隔(实测某首 41 小节里有 2 个,是补漏的残留),按单点判
          会把整首歌判死,锚点一路退到开头,总时长少了近 3 分钟。
        - 按前半 / 后半的中位间隔比:太钝。突变点落在窗口末尾时,受影响的
          间隔只占少数(实测 32 个里 2 个),后半段的中位数几乎不动,照样
          判成稳定 —— 而那正是要拦住的情形。
        - 只按最长连续段:漏。一个窗口可以「一头一尾各偏离几个、中间是另一个
          速度」,每段连续长度都不超标,但整个窗口其实横跨了两种速度。
        - 偏离个数按比例给上限(如 15%)、再取 `max(2, ...)` 做下限:那个下限
          恰好放过了要拦的东西 —— 实测一个 13 个间隔的窗口,11 个在 108 BPM、
          2 个在 72.9 BPM,`bad=2` 正好卡在下限上、`run=2` 正好卡在 max_run 上,
          两个条件同时擦边通过。

        所以偏离个数的上限就取 1:一个孤立的坏间隔是网格修复的残留(全批素材
        里最多见到 2 个,且分散在整首歌里,不会同时落进一个过渡窗口),两个
        以上就该怀疑是真的换了速度。
        """
        n, bad, run = self.gap_stats(t0, t1, tol)
        if n < 4:
            return True
        return bool(run <= max_run and bad <= max_bad)


from autodj.analyze.gpu_lock import GPU_LOCK


@contextmanager
def _quiet():
    """beat_this 会往 stdout 打进度百分比,污染 CLI 输出；同时串行化 MPS 调用防止多线程竞态。"""
    with GPU_LOCK, open(os.devnull, "w") as null:
        old, sys.stdout = sys.stdout, null
        try:
            yield
        finally:
            sys.stdout = old


def _get_f2b():
    global _f2b
    with GPU_LOCK:
        if _f2b is None:
            import torch
            from beat_this.inference import File2Beats
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            _f2b = File2Beats(device=device)
        return _f2b


def _regularity(gaps: np.ndarray) -> float:
    """间隔的规整程度,0-1。

    用中位数绝对偏差而非标准差:检测器偶尔会在 breakdown 或 intro 处
    漏掉/多出一条小节线,那几个离群间隔会把标准差拉爆,让一首网格
    其实很规整的歌得到 0 分。MAD 对少量离群值不敏感。
    """
    if len(gaps) < 2:
        return 0.0
    med = float(np.median(gaps))
    if med <= 0:
        return 0.0
    mad = float(np.median(np.abs(gaps - med)))
    return float(np.clip(1.0 - (mad / med) * 10.0, 0.0, 1.0))


def _repair_bars(bars: np.ndarray) -> tuple[np.ndarray, float]:
    """剔除虚假小节线、补回漏检的,**保留检测到的真实位置**。

    早期版本是拿中位周期 + 相位圆均值重建一条严格等距的网格,那是错的:
    圆均值要求中位周期恰好等于真周期,只要差 0.5%,`bars % period` 在几十
    个小节里就会绕满一圈,平均下来的相位近乎随机 —— 实测在一首 tempo
    完全恒定的歌上,重建网格与真实小节线偏离达 99%(半个小节)。

    检测器给出的单条小节线本身是准的,问题只在于偶尔多检(间隔 0.1~1.2s,
    而中位数 3.5s)或漏检。所以这里只做增删,不动位置 —— 顺带也就保住了
    真的会中途变速的曲子(本批素材里就有一首 beat switch)。

    返回 (修复后的小节线, 内点比例)。内点比例表示有多少检测被采信,
    是比间隔规整度更诚实的可靠性信号 —— 修复后的间隔当然都是规整的。
    """
    if len(bars) < 3:
        return bars, 1.0

    period = float(np.median(np.diff(bars)))
    if period <= 0:
        return bars, 0.0

    # 支持度:落在 ±k·period 上的邻居数。真实小节线彼此对得上,
    # 虚假的那条谁也对不上。只在时间窗内统计,中途变速时窗内仍近似恒速。
    d = bars[:, None] - bars[None, :]
    near = np.abs(d) <= _SUPPORT_WIN * period
    off = np.abs(d - np.round(d / period) * period) / period
    support = ((off < _SUPPORT_TOL) & near).sum(axis=1) - 1.0

    keep = support >= max(2.0, float(np.median(support)) * 0.5)
    kept, sup = bars[keep], support[keep]
    if len(kept) < 3:
        return bars, 0.0

    # 仍然挨得太近的(半小节歧义等),留支持度高的那条
    picked = [0]
    for i in range(1, len(kept)):
        if kept[i] - kept[picked[-1]] < 0.6 * period:
            if sup[i] > sup[picked[-1]]:
                picked[-1] = i
        else:
            picked.append(i)
    kept = kept[picked]

    inlier = len(kept) / len(bars)

    # 漏检的按比例插回,让 `_snap` 在任何位置都能找到小节线
    period = float(np.median(np.diff(kept)))
    out = [float(kept[0])]
    for t in kept[1:]:
        gap = float(t) - out[-1]
        n = int(round(gap / period)) if period > 0 else 1
        for m in range(1, max(n, 1)):
            out.append(out[-1] + gap / n)
        out.append(float(t))
    return np.array(out), inlier


def _grid_from(beats: np.ndarray, bars: np.ndarray, source: str) -> BeatGrid:
    beats = np.asarray(beats, dtype=float)
    bars = np.asarray(bars, dtype=float)

    if len(bars) >= 2:
        bars, inlier = _repair_bars(bars)
        gaps = np.diff(bars)
        bpm = BEATS_PER_BAR * 60.0 / float(np.median(gaps))
        confidence = _regularity(gaps) * inlier
    elif len(beats) >= 2:
        gaps = np.diff(beats)
        bpm = 60.0 / float(np.median(gaps))
        confidence = _regularity(gaps)
    else:
        raise ValueError("检测不到节拍")

    return BeatGrid(
        bpm=bpm,
        beats=beats,
        bars=bars,
        confidence=confidence,
        source=source,
    )



def analyze_beats_file(path: Path) -> BeatGrid:
    """从文件路径分析。beat_this 自己读文件,不用先解码。"""
    try:
        with _quiet():
            beats, bars = _get_f2b()(str(path))
        if len(bars) >= 2:
            return _grid_from(beats, bars, "beat_this")
    except Exception:
        pass  # 降级到 librosa

    y, sr = librosa.load(str(path), sr=None, mono=True)
    return analyze_beats(np.repeat(y[:, None], 2, axis=1), sr)


def analyze_beats(audio: np.ndarray, sr: int) -> BeatGrid:
    """降级路径:librosa 只给 beat,小节头靠低频能量猜(准确率有限)。"""
    mono = audio.mean(axis=1).astype(np.float32)
    tempo, beats = librosa.beat.beat_track(y=mono, sr=sr, units="time")
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 2:
        raise ValueError("检测不到节拍")

    offset = _guess_downbeat_offset(mono, sr, beats)
    return _grid_from(beats, beats[offset::BEATS_PER_BAR], "librosa")


def _guess_downbeat_offset(y: np.ndarray, sr: int, beats: np.ndarray) -> int:
    """按低频能量猜小节头。实测区分度不足,仅作兜底。"""
    if len(beats) < BEATS_PER_BAR * 2:
        return 0
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = S[(freqs >= 40) & (freqs <= 120)].sum(axis=0)
    times = librosa.frames_to_time(np.arange(len(low)), sr=sr, hop_length=512)

    scores = []
    for offset in range(BEATS_PER_BAR):
        idx = np.searchsorted(times, beats[offset::BEATS_PER_BAR])
        idx = idx[idx < len(low)]
        scores.append(low[idx].mean() if len(idx) else 0.0)
    return int(np.argmax(scores))
