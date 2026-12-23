"""24 维抗作弊衔接音频表征（直接从任意 20 秒立体声衔接片段提取）。

设计原则（防判别器作弊）：
  1. 同一口径：专业人类 DJ Mix 切出的 20 秒片段与 Auto-DJ 渲染出的 20 秒片段走完全相同的测量代码；
  2. 响度无关：所有电平类指标均为区段相对差（before / center / after），绝对母带响度完全抵消；
  3. 编码器/EQ 无关：频谱指标限制在 10 kHz 以下且取相对比值（center vs outer），128k AAC 与无损 FLAC
     残差极小；
  4. 歌手身份无关：CLAP 仅计算「测地线三角超额量」 `d(before, center) + d(center, after) - d(before, after)`，
     只衡量过渡是否沿两首歌的自然路径平滑演进，绝不泄露是否换了歌手。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import fft, signal

from autodj.analyze.gpu_lock import GPU_LOCK
from autodj.analyze.genre import _load_clap
from autodj.analyze.stems import _separator

AUDIO_FEATURE_NAMES: tuple[str, ...] = (
    # 1. 节拍相位与律动连贯（4 维）
    "beat_tempo_drift_pct",    # 前后半段局部节拍速率相对偏移 (%)
    "beat_center_jitter",      # 中央 8 秒拍距 MAD/中位 比（捕获错拍/双鼓打架）
    "beat_jitter_ratio",       # 中央拍距抖动相对外围的倍率
    "onset_clarity_ratio",     # 中央 8 秒低中频瞬态清晰度相对外围的比值（双鼓糊在一起时下降）
    # 2. 低频 (<180Hz) 换边干净度（4 维）
    "low_rms_jump_db",         # |after_low - before_low| (dB)
    "low_center_dip_db",       # min(center_low) - min(before_low, after_low) (负值=低音塌陷)
    "low_center_mud_db",       # p90(center_low) - max(before_low, after_low) (正值=双 808 叠浑)
    "low_pulse_ratio",         # 中央低频脉冲尖锐度 / 外围低频脉冲尖锐度
    # 3. 整体响度与包络平滑（4 维）
    "mix_rms_jump_db",         # |after_rms - before_rms| (dB)
    "mix_center_dip_db",       # min(center_rms) - min(before_rms, after_rms) (负值=断层/塌陷)
    "mix_center_spike_db",     # max(center_rms) - max(before_rms, after_rms) (正值=叠加突响)
    "env_roughness_ratio",     # 中央 50ms 响度导数 p95 / 外围 p95（捕获硬切/突兀断崖）
    # 4. Demucs 人声轨词句呼吸与碰撞几何（6 维）
    "voc_center_active",       # 中央 8 秒人声活跃占比 (0..1)
    "voc_center_gap_sec",      # 中央 8 秒最长连续人声空隙 (秒, 上限 6s)
    "voc_abrupt_drop_db",      # 中央人声 20ms 最大陡降 (dB, 捕获半句硬切)
    "voc_spectral_entropy_d",  # 中央人声 300-3400Hz 频谱熵 - 外围平均熵（双主唱重叠时熵升高）
    "voc_balance_shift_db",    # |(voc_after-mix_after) - (voc_before-mix_before)| (dB)
    "voc_reentry_slope_db",    # 人声重新开口时的平滑度（最大 20ms 陡升 dB）
    # 5. 中频伴奏拥挤度与语义测地线平滑（4 维）
    "mid_clutter_db",          # 中央 250-3000Hz 能量相对 before/after 线性插值的超额 (dB)
    "flux_continuity_ratio",   # 中央频谱通量相对外围的比值
    "stereo_width_jump",       # |side/mid(after) - side/mid(before)|
    "clap_geodesic_excess",    # d(before,center) + d(center,after) - d(before,after)
    # 6. 接缝与波形完整性（2 维）
    "seam_max_step_ratio",     # 中央 10 秒最大逐样本台阶 / p99 正常斜率（捕获咔哒/相位跳变）
    "crest_shift_db",          # |crest(center) - crest(outer)| (dB)
)

CLIP_SEC = 20.0


def _rms_db_series(mono: np.ndarray, sr: int, win_sec: float = 0.5, hop_sec: float = 0.25) -> np.ndarray:
    win = max(16, int(round(win_sec * sr)))
    hop = max(8, int(round(hop_sec * sr)))
    if len(mono) < win:
        return np.array([-80.0], dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(mono, win)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-12)
    return 20.0 * np.log10(np.maximum(rms, 1e-6))


def _bandpass(mono: np.ndarray, sr: int, lo: float | None, hi: float | None) -> np.ndarray:
    nyq = sr * 0.5
    if lo is None and hi is not None:
        sos = signal.butter(4, min(hi, nyq * 0.95), btype="lowpass", fs=sr, output="sos")
    elif lo is not None and hi is None:
        sos = signal.butter(4, max(lo, 5.0), btype="highpass", fs=sr, output="sos")
    else:
        sos = signal.butter(4, [max(lo or 20.0, 5.0), min(hi or 8000.0, nyq * 0.95)],
                            btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, mono.astype(np.float64)).astype(np.float32)


def _onset_envelope(mono: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """轻量 10ms 步进带限（60-6000Hz）log-flux 起音包络，抗编码器高频截止干扰。"""
    y11 = signal.resample_poly(mono, 1, 4).astype(np.float32) if sr == 44100 else mono.astype(np.float32)
    sr_eff = sr / 4.0 if sr == 44100 else float(sr)
    hop = max(1, int(round(sr_eff * 0.01)))
    size = max(64, int(round(sr_eff * 0.046)))
    if len(y11) < size * 4:
        return np.zeros(4, dtype=np.float32), 0.01
    win = np.hanning(size).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(y11, size)[::hop]
    mag = np.abs(fft.rfft(frames * win, axis=1))
    freqs = fft.rfftfreq(size, 1.0 / sr_eff)
    mask = (freqs >= 60.0) & (freqs <= min(5000.0, sr_eff * 0.45))
    lmag = np.log1p(10.0 * mag[:, mask])
    flux = np.mean(np.maximum(lmag[1:] - lmag[:-1], 0.0), axis=1).astype(np.float32)
    return flux, hop / sr_eff


def _beat_stats(flux: np.ndarray, hop_sec: float) -> tuple[float, float, float]:
    """从局部起音包络估计 (主拍间隔秒, 拍距抖动 MAD/med, 瞬态峰值清晰度 p95/p50)。"""
    if len(flux) < 20:
        return 0.5, 0.25, 1.0
    med = float(np.median(flux)) + 1e-6
    clarity = float(np.percentile(flux, 95) / med)
    thr = float(np.median(flux) + 0.65 * np.std(flux))
    min_dist = max(4, int(round(0.24 / hop_sec)))
    peaks, _ = signal.find_peaks(flux, distance=min_dist, height=thr)
    if len(peaks) < 4:
        return 0.5, 0.25, clarity
    gaps = np.diff(peaks) * hop_sec
    med_g = float(np.median(gaps))
    if med_g <= 1e-3:
        return 0.5, 0.25, clarity
    mad = float(np.median(np.abs(gaps - med_g)))
    return med_g, float(np.clip(mad / med_g, 0.0, 1.0)), clarity


def _spectral_entropy(mono: np.ndarray, sr: int, lo: float = 300.0, hi: float = 3400.0) -> float:
    """计算人声核心频段平均帧频谱熵（双主唱同时发声时频谱更密集平坦，熵上升）。"""
    y11 = signal.resample_poly(mono, 1, 4).astype(np.float32) if sr == 44100 else mono.astype(np.float32)
    sr_eff = sr / 4.0 if sr == 44100 else float(sr)
    size = 512
    hop = 256
    if len(y11) < size * 2:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(y11, size)[::hop]
    win = np.hanning(size).astype(np.float32)
    pwr = np.abs(fft.rfft(frames * win, axis=1)) ** 2
    freqs = fft.rfftfreq(size, 1.0 / sr_eff)
    mask = (freqs >= lo) & (freqs <= min(hi, sr_eff * 0.45))
    sub = pwr[:, mask]
    tot = np.sum(sub, axis=1, keepdims=True)
    active = (tot[:, 0] > 1e-7)
    if not np.any(active):
        return 0.0
    prob = sub[active] / np.maximum(tot[active], 1e-12)
    ent = -np.sum(prob * np.log(np.maximum(prob, 1e-12)), axis=1) / math.log(max(sub.shape[1], 2))
    return float(np.median(ent))


def _separate_vocals_20s(audio: np.ndarray, sr: int) -> np.ndarray:
    """对 20 秒片段直接做 Demucs 人声分离（MPS 上 ~0.5s，走全局 GPU_LOCK 零崩溃）。"""
    import torch

    if sr != 44100:
        from math import gcd
        g = gcd(sr, 44100)
        a44 = signal.resample_poly(audio, 44100 // g, sr // g, axis=0).astype(np.float32)
    else:
        a44 = np.ascontiguousarray(audio, dtype=np.float32)
    if a44.ndim == 1:
        a44 = np.column_stack([a44, a44])
    wav = torch.from_numpy(np.ascontiguousarray(a44.T, dtype=np.float32))
    _, sep = _separator().separate_tensor(wav, 44100)
    voc = sep["vocals"].cpu().numpy().T[: len(a44)].astype(np.float32)
    return voc


def _clap_geodesic_excess(mono: np.ndarray, sr: int) -> float:
    """计算 CLAP 三角测地线超额量 `d(before,center) + d(center,after) - d(before,after)`。

    对平滑桥梁过渡，center 落在 before→after 的语义连线上，超额量接近 0；
    对突兀碰撞/空洞/违和回声，center 偏离连线，超额量显著升高。完全不受绝对音色/编码器/歌手身份影响。
    """
    import torch

    n = len(mono)
    seg_len = int(round(6.0 * sr))
    if n < int(round(14.0 * sr)):
        return 0.0
    s_before = mono[:seg_len]
    mid0 = max(0, n // 2 - seg_len // 2)
    s_center = mono[mid0:mid0 + seg_len]
    s_after = mono[-seg_len:]

    chunks = []
    for seg in (s_before, s_center, s_after):
        if sr == 44100:
            s48 = signal.resample_poly(seg, 160, 147).astype(np.float32)
        elif sr != 48000:
            from math import gcd
            g = gcd(sr, 48000)
            s48 = signal.resample_poly(seg, 48000 // g, sr // g).astype(np.float32)
        else:
            s48 = seg.astype(np.float32)
        chunks.append(s48)

    with GPU_LOCK:
        processor, model, device, _, _ = _load_clap()
        with torch.no_grad():
            ainp = processor(audio=chunks, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
            emb = model.get_audio_features(**ainp)
            if not isinstance(emb, torch.Tensor):
                emb = emb.pooler_output
            emb = emb / emb.norm(dim=-1, keepdim=True)
            e = emb.cpu().numpy().astype(np.float64)

    d_bc = float(np.clip(1.0 - np.dot(e[0], e[1]), 0.0, 2.0))
    d_ca = float(np.clip(1.0 - np.dot(e[1], e[2]), 0.0, 2.0))
    d_ba = float(np.clip(1.0 - np.dot(e[0], e[2]), 0.0, 2.0))
    return float(np.clip(d_bc + d_ca - d_ba, -0.2, 2.0))


def extract_transition_audio_features(
    audio: np.ndarray,
    sr: int = 44100,
    *,
    vocals: np.ndarray | None = None,
    use_clap: bool = True,
    use_demucs: bool = True,
) -> dict[str, float]:
    """从以过渡点为中心的 20 秒立体声片段提取 24 维抗作弊衔接特征。"""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    n = len(arr)
    dur = n / max(sr, 1)
    if dur < 8.0:
        raise ValueError(f"过渡片段过短（{dur:.1f}s < 8.0s）")

    # 统一按本片段自身 RMS 归一，彻底消除绝对响度/母带差异
    rms_all = float(np.sqrt(np.mean(arr * arr, dtype=np.float64)) + 1e-9)
    arr = (arr / rms_all * 0.15).astype(np.float32)
    mono = arr.mean(axis=1)

    # 划分三区：before (前 30%) / center (中间 40%，即 ±4s) / after (后 30%)
    i_b1 = int(round(0.30 * n))
    i_c0 = int(round(0.30 * n))
    i_c1 = int(round(0.70 * n))
    i_a0 = int(round(0.70 * n))

    m_before = mono[:i_b1]
    m_center = mono[i_c0:i_c1]
    m_after = mono[i_a0:]

    # ── 1. 节拍相位与律动连贯 ──────────────────────────────────────────────
    flux_all, hop_s = _onset_envelope(mono, sr)
    fn = len(flux_all)
    fb, fc, fa = flux_all[: int(0.30 * fn)], flux_all[int(0.30 * fn): int(0.70 * fn)], flux_all[int(0.70 * fn):]
    gap_b, jit_b, clr_b = _beat_stats(fb, hop_s)
    gap_c, jit_c, clr_c = _beat_stats(fc, hop_s)
    gap_a, jit_a, clr_a = _beat_stats(fa, hop_s)

    # 折叠八度后的前后拍距漂移
    r_ba = gap_a / max(gap_b, 1e-4)
    r_fold = r_ba * (2.0 ** -round(math.log2(max(r_ba, 1e-4))))
    beat_tempo_drift_pct = float(np.clip(abs(r_fold - 1.0) * 100.0, 0.0, 25.0))
    outer_jit = max(0.5 * (jit_b + jit_a), 0.03)
    beat_jitter_ratio = float(np.clip(jit_c / outer_jit, 0.2, 5.0))
    outer_clr = max(0.5 * (clr_b + clr_a), 0.5)
    onset_clarity_ratio = float(np.clip(clr_c / outer_clr, 0.2, 3.0))

    # ── 2. 低频 (<180Hz) 换边干净度 ─────────────────────────────────────────
    low = _bandpass(mono, sr, None, 180.0)
    low_b = _rms_db_series(low[:i_b1], sr, 0.5, 0.25)
    low_c = _rms_db_series(low[i_c0:i_c1], sr, 0.5, 0.25)
    low_a = _rms_db_series(low[i_a0:], sr, 0.5, 0.25)
    mb_l, ma_l = float(np.median(low_b)), float(np.median(low_a))
    low_rms_jump_db = float(np.clip(abs(ma_l - mb_l), 0.0, 18.0))
    low_center_dip_db = float(np.clip(float(np.min(low_c)) - min(mb_l, ma_l), -24.0, 6.0))
    low_center_mud_db = float(np.clip(float(np.percentile(low_c, 90)) - max(mb_l, ma_l), -12.0, 12.0))

    def _pulse(sig: np.ndarray) -> float:
        s50 = _rms_db_series(sig, sr, 0.05, 0.025)
        return float(np.percentile(s50, 90) - np.percentile(s50, 50))

    p_outer_l = max(0.5 * (_pulse(low[:i_b1]) + _pulse(low[i_a0:])), 1.0)
    low_pulse_ratio = float(np.clip(_pulse(low[i_c0:i_c1]) / p_outer_l, 0.2, 3.0))

    # ── 3. 整体响度与包络平滑 ───────────────────────────────────────────────
    mix_b = _rms_db_series(m_before, sr, 0.5, 0.25)
    mix_c = _rms_db_series(m_center, sr, 0.5, 0.25)
    mix_a = _rms_db_series(m_after, sr, 0.5, 0.25)
    mb_m, ma_m = float(np.median(mix_b)), float(np.median(mix_a))
    mix_rms_jump_db = float(np.clip(abs(ma_m - mb_m), 0.0, 18.0))
    mix_center_dip_db = float(np.clip(float(np.min(mix_c)) - min(mb_m, ma_m), -24.0, 6.0))
    mix_center_spike_db = float(np.clip(float(np.max(mix_c)) - max(mb_m, ma_m), -12.0, 12.0))

    e50_b = _rms_db_series(m_before, sr, 0.05, 0.025)
    e50_c = _rms_db_series(m_center, sr, 0.05, 0.025)
    e50_a = _rms_db_series(m_after, sr, 0.05, 0.025)
    r_outer = max(0.5 * (float(np.percentile(np.abs(np.diff(e50_b)), 95)) + float(np.percentile(np.abs(np.diff(e50_a)), 95))), 0.5)
    env_roughness_ratio = float(np.clip(float(np.percentile(np.abs(np.diff(e50_c)), 95)) / r_outer, 0.2, 5.0))

    # ── 4. Demucs 人声轨词句呼吸与碰撞几何 ──────────────────────────────────
    if vocals is not None:
        v_arr = np.asarray(vocals, dtype=np.float32)
        v_mono = (v_arr.mean(axis=1) if v_arr.ndim == 2 else v_arr) / rms_all * 0.15
    elif use_demucs:
        v_arr = _separate_vocals_20s(arr, sr)
        v_mono = v_arr.mean(axis=1)
    else:
        v_mono = _bandpass(mono, sr, 250.0, 3400.0)

    nv = len(v_mono)
    vb = v_mono[: int(0.30 * nv)]
    vc = v_mono[int(0.30 * nv): int(0.70 * nv)]
    va = v_mono[int(0.70 * nv):]

    v20_all = _rms_db_series(v_mono, sr, 0.04, 0.02)
    v_p90 = float(np.percentile(v20_all, 90))
    v_thr = max(-48.0, v_p90 - 14.0)

    v20_c = _rms_db_series(vc, sr, 0.04, 0.02)
    voc_center_active = float(np.mean(v20_c > v_thr))

    # 中央最长连续人声空隙（秒）
    quiet = v20_c <= v_thr
    max_run = cur_run = 0
    for q in quiet:
        if q:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    voc_center_gap_sec = float(np.clip(max_run * 0.02, 0.0, 6.0))

    dv_c = np.diff(v20_c) if len(v20_c) > 2 else np.array([0.0])
    voc_abrupt_drop_db = float(np.clip(-float(np.min(dv_c)), 0.0, 30.0))
    voc_reentry_slope_db = float(np.clip(float(np.max(dv_c)), 0.0, 30.0))

    ent_outer = 0.5 * (_spectral_entropy(vb, sr) + _spectral_entropy(va, sr))
    voc_spectral_entropy_d = float(np.clip(_spectral_entropy(vc, sr) - ent_outer, -0.5, 0.5))

    vb_db = float(np.median(_rms_db_series(vb, sr, 0.5, 0.25)))
    va_db = float(np.median(_rms_db_series(va, sr, 0.5, 0.25)))
    voc_balance_shift_db = float(np.clip(abs((va_db - ma_m) - (vb_db - mb_m)), 0.0, 18.0))

    # ── 5. 中频伴奏拥挤度与 CLAP 语义测地线平滑 ─────────────────────────────
    mid = _bandpass(mono, sr, 250.0, 3000.0)
    mid_b = float(np.median(_rms_db_series(mid[:i_b1], sr, 0.5, 0.25)))
    mid_c = float(np.median(_rms_db_series(mid[i_c0:i_c1], sr, 0.5, 0.25)))
    mid_a = float(np.median(_rms_db_series(mid[i_a0:], sr, 0.5, 0.25)))
    mid_clutter_db = float(np.clip(mid_c - 0.5 * (mid_b + mid_a), -12.0, 12.0))

    outer_flux = max(0.5 * (float(np.mean(fb)) + float(np.mean(fa))), 1e-5)
    flux_continuity_ratio = float(np.clip(float(np.mean(fc)) / outer_flux, 0.2, 3.0))

    def _side_mid(st: np.ndarray) -> float:
        m = 0.5 * (st[:, 0] + st[:, 1])
        s = 0.5 * (st[:, 0] - st[:, 1])
        return float(np.sqrt(np.mean(s * s) + 1e-12) / (np.sqrt(np.mean(m * m)) + 1e-6))

    stereo_width_jump = float(np.clip(abs(_side_mid(arr[i_a0:]) - _side_mid(arr[:i_b1])), 0.0, 2.0))
    clap_geodesic_excess = _clap_geodesic_excess(mono, sr) if use_clap else 0.0

    # ── 6. 接缝与波峰因子稳定性 ─────────────────────────────────────────────
    c10 = arr[int(0.25 * n): int(0.75 * n)]
    diffs = np.max(np.abs(np.diff(c10, axis=0)), axis=1)
    p99_d = max(float(np.percentile(diffs, 99)), 0.01)
    seam_max_step_ratio = float(np.clip(float(np.max(diffs)) / p99_d, 1.0, 20.0))

    def _crest_db(x: np.ndarray) -> float:
        pk = float(np.percentile(np.abs(x), 99.5)) + 1e-9
        r = float(np.sqrt(np.mean(x * x)) + 1e-9)
        return float(20.0 * math.log10(pk / r))

    crest_outer = 0.5 * (_crest_db(m_before) + _crest_db(m_after))
    crest_shift_db = float(np.clip(abs(_crest_db(m_center) - crest_outer), 0.0, 12.0))

    return {
        "beat_tempo_drift_pct": round(beat_tempo_drift_pct, 4),
        "beat_center_jitter": round(jit_c, 4),
        "beat_jitter_ratio": round(beat_jitter_ratio, 4),
        "onset_clarity_ratio": round(onset_clarity_ratio, 4),
        "low_rms_jump_db": round(low_rms_jump_db, 4),
        "low_center_dip_db": round(low_center_dip_db, 4),
        "low_center_mud_db": round(low_center_mud_db, 4),
        "low_pulse_ratio": round(low_pulse_ratio, 4),
        "mix_rms_jump_db": round(mix_rms_jump_db, 4),
        "mix_center_dip_db": round(mix_center_dip_db, 4),
        "mix_center_spike_db": round(mix_center_spike_db, 4),
        "env_roughness_ratio": round(env_roughness_ratio, 4),
        "voc_center_active": round(voc_center_active, 4),
        "voc_center_gap_sec": round(voc_center_gap_sec, 4),
        "voc_abrupt_drop_db": round(voc_abrupt_drop_db, 4),
        "voc_spectral_entropy_d": round(voc_spectral_entropy_d, 4),
        "voc_balance_shift_db": round(voc_balance_shift_db, 4),
        "voc_reentry_slope_db": round(voc_reentry_slope_db, 4),
        "mid_clutter_db": round(mid_clutter_db, 4),
        "flux_continuity_ratio": round(flux_continuity_ratio, 4),
        "stereo_width_jump": round(stereo_width_jump, 4),
        "clap_geodesic_excess": round(clap_geodesic_excess, 4),
        "seam_max_step_ratio": round(seam_max_step_ratio, 4),
        "crest_shift_db": round(crest_shift_db, 4),
    }


def audio_features_to_vec(feat: dict[str, float]) -> np.ndarray:
    return np.array([float(feat.get(k, 0.0)) for k in AUDIO_FEATURE_NAMES], dtype=np.float32)
