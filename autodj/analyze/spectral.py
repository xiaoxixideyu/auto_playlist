"""频谱和能量特征提取,用于衔接匹配。"""

from __future__ import annotations

import numpy as np
import librosa


def extract_transition_features(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
) -> np.ndarray:
    """提取一段音频的过渡特征向量,用于判断两首歌能否平滑衔接。

    Parameters
    ----------
    audio : (n_samples, 2)
        立体声音频
    sr : int
        采样率
    start_sec, end_sec : float
        要提取的段落时间范围(秒)

    Returns
    -------
    features : (13,)
        特征向量: [RMS能量, spectral_centroid, spectral_rolloff, 10维MFCC均值]
    """
    start = int(start_sec * sr)
    end = int(end_sec * sr)
    segment = audio[start:end]

    if len(segment) < sr // 10:  # 少于0.1秒
        return np.zeros(13)

    # 转单声道
    mono = librosa.to_mono(segment.T)

    # RMS能量
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    rms_mean = float(np.mean(rms))

    # 频谱质心(音色明暗)
    centroid = librosa.feature.spectral_centroid(
        y=mono, sr=sr, n_fft=2048, hop_length=512
    )[0]
    centroid_mean = float(np.mean(centroid))

    # 频谱roll-off(高频能量分布)
    rolloff = librosa.feature.spectral_rolloff(
        y=mono, sr=sr, n_fft=2048, hop_length=512
    )[0]
    rolloff_mean = float(np.mean(rolloff))

    # MFCC前10维(音色轮廓)
    mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=10)
    mfcc_mean = np.mean(mfcc, axis=1)

    return np.concatenate([[rms_mean, centroid_mean, rolloff_mean], mfcc_mean])


def spectral_distance(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    """计算两个特征向量的归一化欧氏距离,范围约[0, 1]。

    各维度加权:
    - RMS能量:权重3.0(能量跳变最明显)
    - spectral centroid:权重2.0(音色明暗很重要)
    - spectral rolloff:权重1.5
    - MFCC 10维:各1.0
    """
    if len(feat_a) != 13 or len(feat_b) != 13:
        return 1.0

    # 各维度归一化因子(经验值,确保各维度量纲可比)
    scales = np.array([
        0.1,      # RMS
        5000.0,   # centroid (Hz)
        5000.0,   # rolloff (Hz)
        *([20.0] * 10),  # MFCC
    ])

    weights = np.array([3.0, 2.0, 1.5] + [1.0] * 10)

    diff = (feat_a - feat_b) / scales
    return float(np.sqrt(np.sum(weights * diff ** 2) / np.sum(weights)))
