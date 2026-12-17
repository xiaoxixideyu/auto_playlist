"""量化「毛躁/杂音/卡顿」,免得每次都要靠耳朵回归。

拼接产生的 artifact 在波形上是**样点间的突跳** —— 两个独立变速的片段接在
一起,边界处相位对不上,留下一个陡沿。陡沿在频域是宽带噪声,听感就是
「咔」「毛」。这里数的就是这种突跳:一阶差分超过局部 RMS 若干倍的样点。

判据是同一段音频、同一个变速幅度,只换渐变速的实现。素材本身的鼓点
transient 两边都有,所以差值才有意义 —— 单看绝对值说明不了什么。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.render import _outgoing, _stretch

SR = 44100


def old_ramp(audio: np.ndarray, sr: int, rate_end: float) -> tuple[np.ndarray, int]:
    """旧实现:切片 → 逐片恒速变速 → 拼接。留作对照。"""
    if abs(rate_end - 1.0) < 1e-3 or len(audio) == 0:
        return audio, 0
    seconds = len(audio) / sr
    per_sec = 4 + int(abs(rate_end - 1.0) * 80)
    steps = max(8, int(seconds * per_sec))
    chunk = len(audio) // steps
    if chunk < sr // 20:
        return _stretch(audio, sr, rate_end), 0
    pieces = []
    for i in range(steps):
        t = (i + 0.5) / steps
        s = t * t * (3.0 - 2.0 * t)
        lo = i * chunk
        hi = len(audio) if i == steps - 1 else lo + chunk
        pieces.append(_stretch(audio[lo:hi], sr, 1.0 + (rate_end - 1.0) * s))
    return np.concatenate(pieces), steps - 1


def click_rate(audio: np.ndarray, sr: int, thresh: float = 6.0) -> float:
    """每秒的突跳次数:|一阶差分| 超过局部 RMS 的 thresh 倍。"""
    mono = audio.mean(axis=1).astype(np.float64)
    d = np.abs(np.diff(mono))
    if not len(d):
        return 0.0
    # 局部 RMS:20ms 滑动窗
    w = int(0.02 * sr)
    k = np.ones(w) / w
    local = np.sqrt(np.convolve(mono ** 2, k, mode="same")) + 1e-9
    hits = d > thresh * local[:len(d)]
    return float(hits.sum()) / (len(mono) / sr)


def phase_jumps(audio: np.ndarray, sr: int) -> float:
    """相位突变的强度。

    拼接处的 artifact 不是波形上的硬沿(值是连续的),而是**相位**接不上:
    两个独立变速的片段各自从头累积相位,边界处每个频段的相位推进都断一下。
    所以看 STFT 沿时间的相位二阶差分 —— 稳态信号里它接近 0,拼接处会整帧
    一起跳。取各帧的中位绝对偏差,再统计高于本底的帧占比。
    """
    mono = audio.mean(axis=1)
    n_fft, hop = 1024, 256
    win = np.hanning(n_fft)
    frames = 1 + (len(mono) - n_fft) // hop
    if frames < 8:
        return 0.0
    S = np.empty((n_fft // 2 + 1, frames), dtype=complex)
    for i in range(frames):
        S[:, i] = np.fft.rfft(mono[i * hop:i * hop + n_fft] * win)

    ph = np.angle(S)
    d1 = np.diff(ph, axis=1)
    d2 = np.diff(d1, axis=1)
    d2 = np.angle(np.exp(1j * d2))              # 绕回 [-π, π]
    # 只看有能量的频段,静音处的相位是噪声
    mag = np.abs(S[:, 2:])
    w = mag / (mag.sum(axis=0, keepdims=True) + 1e-12)
    per_frame = (np.abs(d2) * w).sum(axis=0)    # 每帧的加权相位突变量(弧度)
    return float(per_frame.mean())


def main() -> int:
    # 取一首真素材的一段,用三处过渡的实际变速幅度各跑一遍
    p = sorted(Path("music_wav").glob("*.wav"))[2]
    audio = io.load_audio(p, SR)
    seg = audio[60 * SR:85 * SR]        # 25 秒,与实际 ramp 段长度相当
    tail = audio[85 * SR:93 * SR]       # 与渲染器一样，让变速器连续处理尾段

    print(f"素材 {p.stem.replace('[DLBunny.com][bilibili]', '')[:40]}  段长 25s\n")
    base = phase_jumps(seg, SR)
    print(f"{'变速':>8} {'实现':<12} {'相位突变(弧度)':>14} {'相对原始':>9} {'拼接点':>7}")
    print(f"{'原始':>8} {'—':<12} {base:14.4f} {1.0:8.2f}× {0:7}")

    worse = 0
    for rate, label in [(1.062, "+6.2%"), (1.151, "+15.1%"), (1.172, "+17.2%")]:
        old, steps = old_ramp(seg, SR, rate)
        new, _ = _outgoing(seg, tail, SR, rate, round(len(tail) / rate))
        po, pn = phase_jumps(old, SR), phase_jumps(new, SR)
        if pn > po:
            worse += 1
        print(f"{label:>8} {'旧(拼接)':<12} {po:14.4f} {po / base:8.2f}× {steps:7}")
        print(f"{'':>8} {'新(timemap)':<12} {pn:14.4f} {pn / base:8.2f}× {0:7}")

    print("\n相位突变 = STFT 相位沿时间的二阶差分,按频段能量加权的均值。"
          "\n原始音频是本底;变速必然抬高它,关键看抬多少。")
    print(f"{'新实现全面优于旧实现' if worse == 0 else f'{worse} 项变差'}")
    return 1 if worse else 0


if __name__ == "__main__":
    raise SystemExit(main())
