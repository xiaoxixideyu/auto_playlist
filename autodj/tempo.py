"""离线变速。A 的渐变速和恒速交接共用一次相位分析，B 始终在原时间轴。"""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from autodj.performance import measure

KEYFRAMES_PER_SEC = 20
BYPASS = 1e-3


def ramp_map(n: int, sr: int, rate: float) -> np.ndarray:
    """源帧 → 成品帧，最后一行同时给时长预测和渲染使用。"""
    if sr <= 0 or not np.isfinite(rate) or rate <= 0 or n < 0:
        raise ValueError('变速参数无效')
    if not n or abs(rate - 1.) < BYPASS:
        return np.array([[0, 0], [n, n]], dtype=np.int64)
    steps = min(n, max(8, int(n / sr * KEYFRAMES_PER_SEC)))
    u = np.linspace(0., 1., steps + 1)
    src = u * n
    inv = 1. / (1. + (rate - 1.) * u * u * (3. - 2. * u))
    dst = np.r_[0., np.cumsum(np.diff(src) * .5 * (inv[:-1] + inv[1:]))]
    return np.rint(np.column_stack((src, dst))).astype(np.int64)


def shift_handoff(mapping: np.ndarray, shift: int) -> np.ndarray:
    """将 A 的相位差摊进渐变速，在交接的最后四分之一平滑归回原时长。"""
    if not shift:
        return mapping
    ramp = mapping[:-1].copy()
    # 入口速度和交接处速度不变。B 的网格、输出长度和两端的采样位置不动。
    u = ramp[:, 0] / ramp[-1, 0]
    ramp[:, 1] += np.rint(shift * u**2 * (3. - 2.*u)).astype(np.int64)
    u = np.linspace(.75, 1., 17)
    tail = mapping[-2] + np.outer(u, mapping[-1] - mapping[-2])
    x = (1. - u) * 4.
    tail[:, 1] += shift * x**2 * (3. - 2.*x)
    return np.vstack((ramp, np.rint(tail).astype(np.int64)))


@measure('rubberband')
def process(audio: np.ndarray, sr: int, frames: int,
            keyframes: np.ndarray | None = None) -> np.ndarray:
    """R3 的文件输入输出都保留浮点余量。超出满幅时重试，不做非线性限制。"""
    if not len(audio) or frames < 1:
        raise ValueError('变速需要正的输入和输出长度')
    peak = float(np.max(np.abs(audio)))
    if not np.isfinite(peak):
        raise ValueError('音频含非有限样本')
    if not peak:
        return np.zeros((frames, *audio.shape[1:]), dtype=np.float32)
    # 源峰值即使小于 1，变速的合成峰值也可能超过 1。使用二的幂缩放，
    # 浮点往返无额外量化。即便写入 FLOAT，也不能让变速器自身触顶。
    scale = 2. ** min(0, int(np.floor(np.log2(.45 / peak))))
    with tempfile.TemporaryDirectory(prefix='autodj-r3-') as tmp:
        src, dst = Path(tmp) / 'in.wav', Path(tmp) / 'out.wav'
        args = ['rubberband', '-q', '-3', '--time', str(frames / len(audio))]
        if keyframes is not None:
            if (tuple(keyframes[-1]) != (len(audio), frames)
                    or np.any(np.diff(keyframes, axis=0) < 0)):
                raise ValueError('变速映射与实际音频长度不符')
            mapping = Path(tmp) / 'timemap.txt'
            # R3 已隐含 (0, 0)。显式再写一次会令首段斜率为 0/0。
            np.savetxt(mapping, keyframes[keyframes[:, 0] > 0], fmt='%d')
            args += ['--timemap', str(mapping)]
        for _ in range(3):
            sf.write(src, audio * scale, sr, subtype='FLOAT')
            subprocess.run([*args, str(src), str(dst)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            out, hz = sf.read(dst, dtype='float32', always_2d=audio.ndim == 2)
            if hz != sr or out.shape[1:] != audio.shape[1:] or abs(len(out)-frames) > 1:
                raise RuntimeError(f'变速输出长度或格式异常 {out.shape}，目标 {frames} 帧')
            if np.max(np.abs(out)) < .999:
                # 浮点倍率可能相差一帧。不能用短的一侧悄悄截掉 B 的节拍。
                if len(out) < frames:
                    out = np.concatenate((out, out[-1:]))
                return out[:frames] / scale
            scale *= .5
    raise RuntimeError('变速输出持续触顶，已停止渲染')

