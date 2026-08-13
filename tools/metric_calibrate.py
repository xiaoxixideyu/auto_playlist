"""在真实素材上标定节拍咬合指标。

合成 click track 上任何指标都好看,那说明不了什么。这里拿两首真歌渲染
两次 —— 一次正常,一次把 B 的网格故意挪半拍(音频不动,只改标注,于是
渲染层会照着错误标注摆位,产生一次货真价实的错位)—— 看哪个指标能把
这两者分开。分不开的指标就不该写进验证脚本。
"""

from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.analyze import analyze_beats_file
from autodj.render import render
from autodj.types import TrackAnalysis

SR = 44100


def env_of(audio, sr, t0, t1, band: str = "full"):
    """onset 包络。`band='low'` 只看底鼓所在的低频 —— 那里的能量最稀疏、
    最锁在拍上,而宽带包络混进了人声和 hi-hat 的碎音符。"""
    i0, i1 = max(0, int(t0 * sr)), min(len(audio), int(t1 * sr))
    if i1 - i0 < sr:
        return None, None
    mono = audio[i0:i1].mean(axis=1)
    if band == "low":
        mel = librosa.feature.melspectrogram(y=mono, sr=sr, fmin=20, fmax=200,
                                             n_mels=16)
        env = librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=sr)
    else:
        env = librosa.onset.onset_strength(y=mono, sr=sr)
    return env, librosa.times_like(env, sr=sr)


def mag(env, times, period):
    e = env - env.mean()
    return float(abs(np.sum(e * np.exp(2j * np.pi * times / period))))


def m_fraction(env, times, beat):
    """基频分量 / 总波动量。"""
    e = env - env.mean()
    d = np.abs(e).sum()
    return mag(env, times, beat) / d if d > 0 else 0.0


def m_prominence(env, times, beat):
    """基频分量 / 邻近频率的中位分量 —— 「节拍在频谱上有多突出」。"""
    ref = np.median([mag(env, times, beat / f)
                     for f in np.linspace(0.55, 1.45, 25) if abs(f - 1) > 0.08])
    return mag(env, times, beat) / ref if ref > 0 else 0.0


def m_vs_half(env, times, beat):
    """基频 / 二倍频。错开半拍时两条网格叠成双倍密度,能量正好从基频搬到二倍频。"""
    two = mag(env, times, beat / 2)
    return mag(env, times, beat) / two if two > 0 else 0.0


def m_lattice(env, times, beat, anchor=0.0):
    """匹配滤波:能量是否压在渲染层**声称**的那条节拍格上。

    与前几个指标的区别在于它有自己的基准 —— 把格子整体平移一圈,看 0 相位
    处的能量比平均高多少。不依赖「B 独奏」段,而那段的疏密本来就因歌而异。
    """
    shifts = np.linspace(0, beat, 24, endpoint=False)
    vals = []
    for s in shifts:
        grid = np.arange(anchor + s, times[-1], beat)
        idx = np.searchsorted(times, grid)
        idx = idx[(idx > 0) & (idx < len(env))]
        vals.append(env[idx].mean() if len(idx) else 0.0)
    vals = np.array(vals)
    return float(vals[0] / vals.mean()) if vals.mean() > 0 else 0.0


METRICS = [("宽带-占比", m_fraction), ("宽带-格点", None),
           ("低频-占比", m_fraction), ("低频-格点", None)]
BANDS = ["full", "full", "low", "low"]


def score_pair(pa, pb, shift_beats: float, cache: dict) -> list[float]:
    analyses = []
    for name, p in (("A", pa), ("B", pb)):
        if p not in cache:
            cache[p] = (io.load_audio(p, SR), analyze_beats_file(p))
        audio, grid = cache[p]
        if name == "B" and shift_beats:
            off = shift_beats * grid.beat_period
            grid = type(grid)(bpm=grid.bpm, beats=grid.beats + off,
                              bars=grid.bars + off, confidence=grid.confidence,
                              source=grid.source)
        analyses.append(TrackAnalysis(name, audio, SR, grid, -14.0))

    from autodj.analyze.curves import compute_curves
    from autodj.clip import Clip
    clips = []
    for a in analyses:
        a.curves = compute_curves(a.audio, SR, a.grid.bars)
        clips.append(Clip(float(a.grid.bars[0]), float(a.grid.bars[-1]),
                          len(a.grid.bars) - 1))
    out, tr = render(analyses, [0, 1], clips)
    t = tr[0]
    beat = 60.0 / max(t.bpm_from * t.ratio, t.bpm_to)
    span = t.bars * 4 * 60.0 / t.bpm_to

    vals = []
    for (name, fn), band in zip(METRICS, BANDS):
        t0 = t.at + span * .25
        e_mix, x_mix = env_of(out, SR, t0, t.at + span * .75, band)
        e_solo, x_solo = env_of(out, SR, t.at + span, t.at + span * 1.5, band)
        if e_mix is None or e_solo is None:
            vals.append(float("nan"))
            continue
        if fn is None:
            # 格点匹配自带基准,直接用淡化区的绝对值;格子锚在过渡点上
            vals.append(m_lattice(e_mix, x_mix + t0, beat, anchor=t.at))
            continue
        s = fn(e_solo, x_solo, beat)
        vals.append(fn(e_mix, x_mix, beat) / s if s > 1e-9 else 0.0)
    return vals


def main() -> int:
    files = sorted(Path("music_wav").glob("*.wav"))
    pairs = [(files[i], files[i + 1]) for i in range(len(files) - 1)]
    cache: dict = {}

    # 每对渲染三次:正常 / 挪 1/4 拍 / 挪 1/2 拍
    shifts = [("正常", 0.0), ("挪1/4拍", 0.25), ("挪1/2拍", 0.5)]
    table: dict[str, list[list[float]]] = {lab: [] for lab, _ in shifts}

    for pa, pb in pairs:
        print(f"· {pa.stem.replace('[DLBunny.com][bilibili]', '')[:24]:<24}"
              f" → {pb.stem.replace('[DLBunny.com][bilibili]', '')[:24]}", flush=True)
        for lab, sh in shifts:
            table[lab].append(score_pair(pa, pb, sh, cache))

    print(f"\n{len(pairs)} 对素材,每对三种摆位。指标 = 淡化区相干度 / B 独奏相干度\n")
    print(f"{'指标':<14} " + " ".join(f"{lab:>22}" for lab, _ in shifts))
    for k, (name, _) in enumerate(METRICS):
        cells = []
        for lab, _ in shifts:
            v = np.array([row[k] for row in table[lab]], dtype=float)
            v = v[np.isfinite(v)]
            cells.append(f"中位{np.median(v):5.2f} 幅{v.min():5.2f}~{v.max():5.2f}")
        print(f"{name:<14} " + " ".join(f"{c:>22}" for c in cells))

    print("\n判据:『正常』的最小值要明显高于『挪1/2拍』的最大值,阈值取中间。")
    for k, (name, _) in enumerate(METRICS):
        ok = np.array([row[k] for row in table["正常"]], dtype=float)
        bad = np.array([row[k] for row in table["挪1/2拍"]], dtype=float)
        ok, bad = ok[np.isfinite(ok)], bad[np.isfinite(bad)]
        gap = ok.min() / bad.max() if bad.max() > 1e-9 else float("inf")
        print(f"  {name:<14} 正常最小 {ok.min():5.2f}  错位最大 {bad.max():5.2f}  "
              f"间隙 {gap:5.2f}×  {'✓ 可用' if gap > 1.5 else '✗ 分不开'}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
