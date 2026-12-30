"""母带透明真峰值控制：4× 过采样真峰值检测 + 线性前瞻包络限幅。

严格区别于 v53 被否决的逐样本非线性 tanh 软限（那会扭曲波形、产生大量奇次谐波）：
  1. 用 4× 过采样检测采样点间的真实峰值（True Peak，ITU-R BS.1770 思路），解决
     WAV 采样峰 0.99 却仍存在 +1.1 dBTP 采样间过载的问题；
  2. 先将全局线性推动上限约束为「最坏真峰值最多超过目标上限 2.5 dB」，绝不对
     高动态峰段强压 4~5 dB；
  3. 对极少数超过 ceiling(-1.0 dBTP) 的瞬态尖峰，仅施加一条 5ms 前瞻、80ms 释放
     的光滑纯线性标量包络（左右声道同增益，保住声像），99% 以上时间增益严格为 1.0。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from scipy import ndimage, signal

DEFAULT_CEILING_DBTP = -1.0    # 留足 1 dBTP 余量，供 MP3/AAC 编码不发生重建削波
MAX_LIMITER_GR_DB = 2.5        # 单点最大允许压限量，高于此值宁可下调全局增益
LOOKAHEAD_MS = 5.0
RELEASE_MS = 80.0
_CHUNK_FRAMES = 44100 * 10     # 每块 10 秒，避免对 55 分钟音频分配 4 倍峰值内存
_PAD_FRAMES = 256


def _tp_chunk(audio: np.ndarray, start: int, end: int, oversample: int) -> tuple[int, int, np.ndarray]:
    n = len(audio)
    p0 = max(0, start - _PAD_FRAMES)
    p1 = min(n, end + _PAD_FRAMES)
    chunk = np.asarray(audio[p0:p1], dtype=np.float32)
    up = signal.resample_poly(chunk, oversample, 1, axis=0)
    lead = (start - p0) * oversample
    need = (end - start) * oversample
    body = np.abs(up[lead:lead + need])
    if body.ndim == 2:
        body = np.max(body, axis=1)
    if len(body) < need:
        body = np.pad(body, (0, need - len(body)))
    tp = body[:need].reshape(end - start, oversample).max(axis=1)
    raw = np.max(np.abs(audio[start:end]), axis=1) if audio.ndim == 2 else np.abs(audio[start:end])
    return start, end, np.maximum(tp, raw).astype(np.float32)


def true_peak_envelope(audio: np.ndarray, *, oversample: int = 4) -> np.ndarray:
    """按原始采样率返回每一帧的立体声最大 4× 过采样真峰值包络（多核分块并发，float32）。"""
    n = len(audio)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    ranges = [(s, min(n, s + _CHUNK_FRAMES)) for s in range(0, n, _CHUNK_FRAMES)]
    env = np.empty(n, dtype=np.float32)
    if len(ranges) <= 1:
        s, e, res = _tp_chunk(audio, ranges[0][0], ranges[0][1], oversample)
        env[s:e] = res
        return env
    workers = min(len(ranges), max(2, min(8, os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for s, e, res in ex.map(lambda r: _tp_chunk(audio, r[0], r[1], oversample), ranges):
            env[s:e] = res
    return env


def true_peak_dbtp(audio: np.ndarray, *, oversample: int = 4) -> float:
    """返回整段音频的真峰值（dBTP）。"""
    if len(audio) == 0:
        return -120.0
    tp = float(np.max(true_peak_envelope(audio, oversample=oversample)))
    return float(20.0 * np.log10(max(tp, 1e-12)))


def _smooth_gain(raw_gain: np.ndarray, sr: int,
                 lookahead_ms: float = LOOKAHEAD_MS,
                 release_ms: float = RELEASE_MS) -> np.ndarray:
    """对瞬时目标增益做前瞻最小包络 + 光滑攻击/释放滤波。

    仅在 raw_gain < 1.0 的极少数脉冲附近平滑拉低，非触顶区保持严格 1.0。
    """
    n = len(raw_gain)
    if n == 0 or float(np.min(raw_gain)) >= 1.0 - 1e-7:
        return np.ones(n, dtype=np.float32)

    la = max(1, int(round(sr * lookahead_ms / 1000.0)))
    # 1. 前瞻最小窗：确保增益在瞬态峰值到来之前已经降到位
    held = ndimage.minimum_filter1d(raw_gain, size=2 * la + 1, mode="nearest")

    # 2. 对平滑攻击（对称三角/汉宁核，宽约 lookahead）与指数释放（只允许向下瞬时、向上缓释）
    # 最小值只从原样本中取值。缩到 1ms 块后再转双精度递推，不复制整场来补齐尾块。
    hop = max(1, sr // 1000)  # 1ms 步进
    blk = np.minimum.reduceat(held, np.arange(0, n, hop)).astype(np.float64)
    del held
    if n % hop:
        blk[-1] = min(blk[-1], 1.0)
    m = len(blk)

    # 块级快攻慢放（单位 1ms）：向右做释放平滑，向左做前瞻平滑
    alpha_rel = float(np.exp(-1.0 / max(release_ms, 1.0)))
    alpha_att = float(np.exp(-1.0 / max(lookahead_ms * 0.5, 0.5)))

    fwd = blk.copy()
    for i in range(1, m):
        prev = fwd[i - 1]
        if fwd[i] > prev:
            fwd[i] = prev * alpha_rel + fwd[i] * (1.0 - alpha_rel)
    bwd = fwd.copy()
    for i in range(m - 2, -1, -1):
        nxt = bwd[i + 1]
        if bwd[i] > nxt:
            bwd[i] = nxt * alpha_att + bwd[i] * (1.0 - alpha_att)

    # 用短汉宁窗在 1ms 尺度微柔化转角（消除一阶导数折点）
    k_win = max(3, int(round(lookahead_ms)) | 1)
    kern = np.hanning(k_win + 2)[1:-1]
    kern /= kern.sum()
    smooth_blk = np.minimum(bwd, np.convolve(bwd, kern, mode="same"))

    # 使用同一条全局曲线、绝对帧下标。只分块生成插值结果，不在块边界重置包络。
    x_blk = (np.arange(m, dtype=np.float64) + 0.5) * hop
    gain = np.empty(n, dtype=np.float32)
    for start in range(0, n, _CHUNK_FRAMES):
        stop = min(start + _CHUNK_FRAMES, n)
        block = np.interp(np.arange(start, stop, dtype=np.float64), x_blk, smooth_blk)
        block[block > 1.0 - 1e-6] = 1.0
        gain[start:stop] = block
    return gain


def master_normalize(audio: np.ndarray, sr: int, target_lufs: float,
                     meter, *, ceiling_dbtp: float = DEFAULT_CEILING_DBTP,
                     max_gr_db: float = MAX_LIMITER_GR_DB) -> np.ndarray:
    """响度对齐 + 透明线性前瞻真峰值保护。"""
    if len(audio) == 0:
        return audio.astype(np.float32)
    current = float(meter.integrated_loudness(audio))
    if not np.isfinite(current):
        return audio.astype(np.float32)

    ceiling = float(10.0 ** (ceiling_dbtp / 20.0))
    max_over = float(10.0 ** (max_gr_db / 20.0))

    # 1. 目标线性增益
    want_lin = float(10.0 ** ((target_lufs - current) / 20.0))
    tp_env = true_peak_envelope(audio)
    max_tp = float(np.max(tp_env))
    if max_tp <= 1e-12:
        return audio.astype(np.float32)

    # 2. 硬限制最坏瞬态超限不超过 max_gr_db（2.5 dB），绝不强压高动态峰
    safe_lin = min(want_lin, (ceiling * max_over) / max_tp)
    out = (audio * np.float32(safe_lin)).astype(np.float32, copy=False)
    tp_env *= np.float32(safe_lin)

    if float(np.max(tp_env)) <= ceiling:
        return out

    # 3. 在真峰值缓冲区内换算所需增益，避免同时保存多条全长曲线。
    np.maximum(tp_env, 1e-12, out=tp_env)
    np.divide(ceiling, tp_env, out=tp_env)
    np.minimum(tp_env, 1.0, out=tp_env)
    gain = _smooth_gain(tp_env, sr)
    del tp_env
    if out.ndim == 2:
        out *= gain[:, None]
    else:
        out *= gain
    del gain

    # 4. 二次真峰值硬安全兜底（应对极端波形过采样微残余，确保严格 ≤ ceiling）
    final_tp = float(np.max(true_peak_envelope(out)))
    if final_tp > ceiling:
        out *= np.float32(ceiling / final_tp)
    return out
