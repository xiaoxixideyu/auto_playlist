"""倍速不变的声学驱动力模型。

原 clip_energy 将原始 BPM 混入能量分数，导致：
  1. 跨曲能量与 BPM 的 Spearman 相关高达 0.93~0.97；
  2. 同一音频仅把 BPM 记成半速或倍速（150→75 或 60→120），能量分数会直接翻转。

这里所有特征都定义在**绝对物理时间尺度**和**响度归一波形**上，完全不读取 BPM。
BPM 只在 sequence.py 中负责接拍兼容性，不参与判断音乐有多激烈。
"""

from __future__ import annotations

import numpy as np
from scipy import fft, signal

from autodj.io import to_mono

# 各维特征的最小尺度，防止高度同质的歌单在 MAD 接近 0 时放大噪声。
# [flux, onset_rate, hi_ratio_db, low_pulse, vocal_active, vocal_mod, beat_rel_db]
MIN_SCALE = np.array([0.025, 0.55, 3.0, 0.15, 0.12, 0.25, 2.5], dtype=float)
WEIGHTS = np.array([0.24, 0.20, 0.10, 0.08, 0.10, 0.10, 0.18], dtype=float)
_VEC_CACHE: dict[tuple, np.ndarray | None] = {}


def _window_features(mono: np.ndarray, sr: int) -> tuple[float, float, float, float] | None:
    """单个物理时间窗口的响度无关驱动力：[flux, onset_rate, hi_ratio_db, low_pulse]。"""
    hop = max(1, round(sr * 0.01))
    size = max(64, round(sr * 0.046))
    if len(mono) < size * 4:
        return None
    rms = float(np.sqrt(np.mean(mono * mono, dtype=np.float64)))
    if not np.isfinite(rms) or rms < 1e-6:
        return None
    norm = (mono / rms).astype(np.float32, copy=False)
    win = np.hanning(size).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(norm, size)[::hop]
    if len(frames) < 6:
        return None
    mag = np.abs(fft.rfft(frames * win, axis=1))
    freq = fft.rfftfreq(size, 1.0 / sr)

    lmag = np.log1p(10.0 * mag)
    flux = np.mean(np.maximum(lmag[2:] - lmag[:-2], 0.0), axis=1)
    mean_flux = float(np.mean(flux))

    thr = float(np.median(flux) + 0.8 * np.std(flux))
    peaks, _ = signal.find_peaks(flux, distance=8, height=thr)
    onset_rate = float(len(peaks) / max(len(norm) / sr, 1e-6))

    power = mag * mag
    p_all = float(np.mean(np.sum(power, axis=1))) + 1e-12
    hi_mask = (freq >= 3500.0) & (freq < min(10000.0, sr * 0.45))
    p_hi = float(np.mean(np.sum(power[:, hi_mask], axis=1))) if np.any(hi_mask) else 0.0
    hi_ratio_db = float(10.0 * np.log10(max(p_hi / p_all, 1e-6)))

    lo_mask = (freq >= 30.0) & (freq < 250.0)
    if np.any(lo_mask):
        lo_e = np.sqrt(np.sum(power[:, lo_mask], axis=1)) + 1e-9
        low_pulse = float(np.percentile(lo_e, 90) / max(float(np.percentile(lo_e, 50)), 1e-9))
    else:
        low_pulse = 1.0
    return mean_flux, onset_rate, hi_ratio_db, low_pulse


def acoustic_energy_vector(track, clip) -> np.ndarray | None:
    """提取片段的 7 维物理驱动力特征。无真实音频（合成/mock 测试）时返回 None。"""
    audio = getattr(track, "audio", None)
    sr = getattr(track, "sr", None)
    if audio is None or sr is None or sr <= 0 or len(audio) < sr:
        return None
    start = max(0.0, float(clip.start))
    end = min(float(clip.end), len(audio) / sr)
    dur = end - start
    if dur < 2.0:
        return None
    sha = getattr(track, "pcm_sha256", None)
    cache_key = (sha, round(start, 3), round(end, 3), sr) if sha else None
    if cache_key is not None and cache_key in _VEC_CACHE:
        return _VEC_CACHE[cache_key]

    win_sec = min(6.0, dur * 0.6)
    samples = []
    for frac in (0.18, 0.38, 0.58, 0.78):
        t0 = max(start, min(end - win_sec, start + frac * dur - win_sec * 0.5))
        i0, i1 = int(t0 * sr), int(min(end, t0 + win_sec) * sr)
        seg = audio[i0:i1]
        mono = to_mono(seg)
        feat = _window_features(mono, sr)
        if feat is not None:
            samples.append(feat)
    if not samples:
        return None
    flux, onset_rate, hi_ratio_db, low_pulse = np.median(samples, axis=0)

    c = getattr(track, "curves", None)
    v_active, v_mod, beat_rel = 0.0, 0.0, -12.0
    if c is not None:
        fv = c.frames_in(start, end)
        if len(fv) >= 12 and len(c.frame_vocal) >= 12:
            v_thr = max(-45.0, float(np.percentile(c.frame_vocal, 95)) - 12.0)
            v_active = float(np.mean(fv > v_thr))
            active_mask = fv[:-1] > (v_thr - 6.0)
            if np.any(active_mask):
                v_mod = float(np.mean(np.maximum(np.diff(fv), 0.0)[active_mask]))
        # 节奏相对整混电平（无量纲 dB 差）。用等长物理采样区间，避免受小节线疏密影响。
        idx = c.bars_in(start, end)
        if len(idx):
            r = c.rhythm()[idx]
            m = c.rms_db[idx]
            valid = (r > -110.0) & (m > -110.0)
            if np.any(valid):
                beat_rel = float(np.median(r[valid] - m[valid]))

    vec = np.array([flux, onset_rate, hi_ratio_db, low_pulse,
                    v_active, v_mod, beat_rel], dtype=float)
    res = vec if np.all(np.isfinite(vec)) else None
    if cache_key is not None:
        if len(_VEC_CACHE) > 2048:
            _VEC_CACHE.clear()
        _VEC_CACHE[cache_key] = res
    return res


def score_batch_energies(analyses: list, clips: list) -> np.ndarray:
    """为整批片段生成跨曲可比、倍速不变的能量分数（映射到 0.4~1.0）。"""
    n = len(analyses)
    if n == 0:
        return np.empty(0, dtype=float)
    inner = np.empty(n, dtype=float)
    for i, (a, c) in enumerate(zip(analyses, clips)):
        if a.curves is not None:
            idx = a.curves.bars_in(c.start, c.end)
            inner[i] = float(a.curves.percentile[idx].mean()) if len(idx) else 0.5
        else:
            inner[i] = 0.5

    vecs = [acoustic_energy_vector(a, c) for a, c in zip(analyses, clips)]
    valid = [i for i, v in enumerate(vecs) if v is not None]
    if len(valid) < 2:
        # 合成测试或纯曲线对象：退回曲内分位排序，仍不依赖原始 BPM。
        if n < 2:
            return np.clip(inner, 0.4, 1.0)
        rank = np.argsort(np.argsort(inner))
        return 0.4 + 0.6 * rank / max(n - 1, 1)

    mat = np.array([vecs[i] for i in valid], dtype=float)
    med = np.median(mat, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(mat - med), axis=0), MIN_SCALE)
    z = np.clip((mat - med) / scale, -3.0, 3.0)
    raw = z @ WEIGHTS

    # 85% 跨曲声学驱动力 + 15% 曲内相对分位（同一首歌选高能段仍略高于选静段）。
    acoustic = np.zeros(n, dtype=float)
    for k, i in enumerate(valid):
        acoustic[i] = raw[k]
    a_rank = np.argsort(np.argsort(acoustic)) / max(n - 1, 1)
    i_rank = np.argsort(np.argsort(inner)) / max(n - 1, 1)
    combined = 0.85 * a_rank + 0.15 * i_rank
    final_rank = np.argsort(np.argsort(combined))
    return 0.4 + 0.6 * final_rank / max(n - 1, 1)
