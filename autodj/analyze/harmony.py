"""局部旋律交接证据,不估整曲调性,不用于否决曲对或替代试听。"""

import numpy as np
from scipy import signal


def bar_chroma(audio: np.ndarray, sr: int, bars: np.ndarray) -> np.ndarray:
    """65–3000Hz频谱按音高类投影,返回每小节归一化12维向量。"""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    target = 11025
    if sr != target:
        from math import gcd
        div = gcd(sr, target)
        mono = signal.resample_poly(mono, target//div, sr//div)
    nfft, hop = 4096, 1024
    if len(mono) < nfft:
        return np.zeros((len(bars)-1, 12))
    freq, time, spec = signal.stft(mono, target, nperseg=nfft, noverlap=nfft-hop,
                                    boundary='zeros', padded=False)
    keep = (freq >= 65.) & (freq <= 3000.)
    pitch = 69.+12.*np.log2(freq[keep]/440.)
    # 轻微detune容错在相邻pitch class间分摊,不循环移动整首以伪造相容。
    base = np.floor(pitch).astype(int)
    fraction = pitch-base
    weights = np.zeros((12, len(pitch)))
    for j in range(len(pitch)):
        weights[base[j] % 12, j] += 1.-fraction[j]
        weights[(base[j]+1) % 12, j] += fraction[j]
    # 线性频谱在高音区包含更多bin;不除掉投影带宽,白噪声也会被投成固定和弦。
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    frames = weights @ np.abs(spec[keep])**2
    out = np.zeros((len(bars)-1, 12))
    for i, (start, end) in enumerate(zip(bars, bars[1:])):
        selected = (time >= start) & (time < end)
        if not np.any(selected):
            continue
        values = np.mean(frames[:, selected], axis=1)
        if np.std(values) < .25*max(float(np.mean(values)), 1e-12):
            continue  # 无明确音高的宽带噪声/打击乐,不伪造旋律相异证据
        # 宽带噪声不带可靠音高:减去各音高共用底部,避免任意噪声都相容。
        values = np.maximum(values-np.percentile(values, 20), 0.)
        norm = float(np.linalg.norm(values))
        if norm > 1e-10:
            out[i] = values/norm
    return out


def local_compatibility(a, a_start: float, a_end: float,
                        b, b_start: float, b_end: float) -> float | None:
    """只在两侧都有可听旋律时返回局部chroma余弦,否则不触发雕刻。"""
    vectors = []
    for curves, start, end in ((a, a_start, a_end), (b, b_start, b_end)):
        chroma = getattr(curves, 'harmonic_chroma', None)
        level = getattr(curves, 'harmonic_db', None)
        if chroma is None or level is None:
            return None
        idx = curves.bars_in(start, end)
        if not len(idx):
            return None
        # 只看本地旋律相对于同窗整混是否可听,不跨曲比较裸电平。
        audible = idx[level[idx] > curves.rms_db[idx]-18.]
        if not len(audible):
            return None
        v = np.mean(chroma[audible], axis=0)
        norm = float(np.linalg.norm(v))
        if norm < 1e-8:
            return None
        vectors.append(v/norm)
    return float(np.clip(np.dot(*vectors), 0., 1.))
