"""分轨标签以外的节奏证据。持续贝斯本身不能证明有鼓点。"""

import numpy as np
from scipy.ndimage import uniform_filter1d


def rhythm_levels(stems: dict[str, np.ndarray], sr: int, bars: np.ndarray,
                  drums_db: np.ndarray, bass_db: np.ndarray) -> np.ndarray:
    """原鼓轨为基线;只有明确的幅度起音才把 bass 中的打击节奏补进来。"""
    audio = stems["bass"].astype(np.float64)
    power = np.mean(audio**2, axis=1)
    # 40ms 功率平滑抑制55Hz持续音的波形起伏,10ms采样保留kick起音。
    hop = max(1, int(.01*sr))
    env = np.sqrt(np.maximum(uniform_filter1d(power, max(1, int(.04*sr)))[::hop], 0.))
    rise = np.maximum(np.diff(env, prepend=env[:1]), 0.)
    beat = np.asarray(drums_db, dtype=float).copy()
    edges = np.clip((np.asarray(bars)*sr/hop).astype(int), 0, len(env))
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        e, r = env[lo:hi], rise[lo:hi]
        if len(e) < 4 or np.max(e) <= 1e-7:
            continue
        # 多帧起音证据,单样本尖峰经过40ms平滑后不能冒充整小节满鼓。
        top = np.sort(r)[-max(2, int(.03*len(r))):]
        onset = float(np.mean(top)/max(float(np.percentile(e, 95)), 1e-9))
        confidence = np.clip(6.*onset, 1e-6, 1.)
        beat[i] = max(beat[i], float(bass_db[i])+20*np.log10(confidence))
    return beat


def pulse_offset(stems, sr: int, bar: float, gain: float = 1.) -> float | None:
    """测量连续拍点相对小节网格的起音偏差。散拍、安静段和不稳定起音不作校正。"""
    beat = bar / 4.
    pulse = (stems['drums'] + stems['bass']).mean(axis=1)
    beats = round(len(pulse) / (sr * beat))
    if beats < 8 or np.mean(pulse**2) * gain**2 < 10.**(-30./10.):
        return None
    # 窗中心对准真实采样时刻。每 2ms 比较相隔 8ms 的频谱，只看增量。
    # 首拍缺上文，不能把裁切出的边界当作鼓点。
    hop, size = max(1, round(.002 * sr)), max(16, round(.023 * sr))
    window = np.hanning(size)
    radius = min(60, int(.22 * beat * sr / hop))
    offsets = []
    for k in range(1, beats):
        lo = round(k * beat * sr) - (radius + 2) * hop - size // 2
        hi = lo + 2 * (radius + 2) * hop + size
        if lo < 0 or hi > len(pulse):
            continue
        frames = np.lib.stride_tricks.sliding_window_view(pulse[lo:hi], size)[::hop]
        spec = np.sqrt(np.abs(np.fft.rfft(frames * window, axis=1)[:, 1:240]))
        flux = np.maximum(spec[4:] - spec[:-4], 0.).sum(axis=1)
        peak = int(np.argmax(flux))
        if flux[peak] > 3. * np.median(flux):
            offsets.append((peak - radius) * hop / sr)
    if not offsets:
        return None
    center = float(np.median(offsets))
    agree = np.abs(np.asarray(offsets) - center) <= .012
    if np.count_nonzero(agree) < max(6, .6 * (beats - 1)) or abs(center) > .060:
        return None
    return float(np.median(np.asarray(offsets)[agree]))


def beat_shift(sa, sb, sr, plan, carry_gain=1.) -> float:
    """仅在两侧多次起音都偏向同一相位时，给正在变速的 A 一个小幅修正。"""
    if (plan.get('accepted_recipe_reused') or 'swap' in plan or plan['fade'] < 4
            or plan['tech'] not in ('bass_swap', 'vocal_handoff', 'blend')
            or abs(plan['a_bar'] / plan['ratio'] - plan['b_bar']) > .05):
        return 0.
    a = pulse_offset(sa, sr, plan['a_bar'], carry_gain)
    if a is None:
        return 0.
    b = pulse_offset(sb, sr, plan['b_bar'])
    if b is None:
        return 0.
    delta = b - a / plan['ratio']
    if not .030 <= abs(delta) <= .060:
        return 0.
    # A 尚未收句时不能向后挤占 B 的首字留白。
    if delta > 0. and plan.get('a_vocal_end_sec') != 0.:
        return 0.
    return round(delta * sr) / sr


def local_beat_alignment(audio: np.ndarray, sr: int, bars: np.ndarray,
                         t0: float, t1: float) -> tuple[float, float] | None:
    """测量局部窗口 [t0, t1] 内正拍起音能量 vs 半拍错位对照。

    与 tools/grid_audio_check.py 同一物理口径，但只扫局部 10~16 秒窗口，
    用于选点期识别整曲网格正常、局部却落进空拍/错拍的候选（如 Holdout #8）。
    """
    if audio is None or sr <= 0 or len(audio) < sr or t1 - t0 < 2.0:
        return None
    i0, i1 = max(0, int(t0 * sr)), min(len(audio), int(t1 * sr))
    seg = audio[i0:i1]
    if len(seg) < sr:
        return None
    mono = seg.mean(axis=1).astype(np.float32) if seg.ndim == 2 else seg.astype(np.float32)
    if float(np.sqrt(np.mean(mono * mono))) < 1e-5:
        return None
    # 10ms 步进、23ms 窗的高频/宽带半波整流谱通量，速度极快（<1.5ms/窗）
    hop, size = max(1, round(sr * 0.01)), max(64, round(sr * 0.023))
    if len(mono) < size * 8:
        return None
    win = np.hanning(size).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(mono, size)[::hop]
    mag = np.abs(np.fft.rfft(frames * win, axis=1))
    flux = np.maximum(mag[1:] - mag[:-1], 0.0).mean(axis=1)
    ref = float(np.mean(flux))
    if not np.isfinite(ref) or ref <= 1e-9:
        return None
    env = flux / ref

    # 在 [t0, t1] 内的小节线间等分出 4 拍，计算正拍与错位半拍的均值比
    in_bars = bars[(bars >= t0 - 1e-3) & (bars <= t1 + 1e-3)]
    if len(in_bars) < 2:
        return None
    beats = []
    for a_b, b_b in zip(in_bars[:-1], in_bars[1:]):
        for q in range(4):
            beats.append(a_b + (b_b - a_b) * (q / 4.0))
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 4:
        return None

    def _sample(times: np.ndarray) -> float:
        vals = []
        rad = 2  # ±20ms 窗口取峰值，兼容微小演奏律动
        for t in times:
            k = int(round((t - i0 / sr) * sr / hop)) - 1
            if rad <= k < len(env) - rad:
                vals.append(float(np.max(env[k - rad:k + rad + 1])))
        return float(np.mean(vals)) if vals else float("nan")

    on_score = _sample(beats)
    half_shift = 0.5 * float(np.median(np.diff(beats)))
    off_score = _sample(beats + half_shift)
    if not (np.isfinite(on_score) and np.isfinite(off_score)):
        return None
    return on_score, off_score
