"""母带透明真峰值前瞻限幅器测试（带 tanh 非线性失真对照）。"""

import unittest

import numpy as np
import pyloudnorm

from autodj.mastering import DEFAULT_CEILING_DBTP, master_normalize, true_peak_dbtp


def _hf_ratio(audio: np.ndarray, sr: int) -> float:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freq = np.fft.rfftfreq(len(mono), 1.0 / sr)
    return float(np.sum(spec[freq >= 4000.0]) / max(float(np.sum(spec)), 1e-12))


class TestMasteringTransparency(unittest.TestCase):
    def test_controls_intersample_true_peak_and_preserves_spectral_transparency(self):
        """必须压住采样间真峰值(≤-1.0 dBTP)，同时在频谱透明性上远优于 tanh 软限。"""
        sr = 44100
        dur = 6.0
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / sr
        # 干净的 440Hz + 880Hz 立体声主体 + 第 3 秒一个短促瞬态尖峰
        sig = (0.18 * np.sin(2 * np.pi * 440.0 * t)
               + 0.08 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)
        spike_env = np.exp(-((t - 3.0) / 0.008) ** 2).astype(np.float32)
        sig += 0.55 * spike_env * np.sin(2 * np.pi * 1000.0 * t)
        audio = np.column_stack([sig, sig * 0.9]).astype(np.float32)

        meter = pyloudnorm.Meter(sr)
        out = master_normalize(audio, sr, -14.0, meter)

        # 1. 真峰值严格 ≤ -1.0 dBTP
        tp = true_peak_dbtp(out)
        self.assertLessEqual(tp, DEFAULT_CEILING_DBTP + 0.02)

        # 2. 立体声左右通道比值严格保持不变（不漂移声像）
        ratio = np.abs(out[sr:2 * sr, 1]).mean() / np.abs(out[sr:2 * sr, 0]).mean()
        self.assertAlmostEqual(ratio, 0.9, places=4)

        # 3. 远离尖峰的主体段（第 0.5~2.0 秒）高频能量占比几乎无变化（零谐波失真）
        hf_in = _hf_ratio(audio[sr // 2:2 * sr], sr)
        hf_out = _hf_ratio(out[sr // 2:2 * sr], sr)
        self.assertLess(abs(hf_out - hf_in), 1e-4)

        # 4. 整段（包含尖峰处）高频失真极低，显著优于逐样本 tanh 软限对照
        tanh_ctrl = np.tanh(audio * 3.0).astype(np.float32)
        self.assertLess(_hf_ratio(out, sr), 0.002)
        self.assertGreater(_hf_ratio(tanh_ctrl, sr), _hf_ratio(out, sr) * 5.0)

    def test_boosts_loudness_closer_to_target_than_naive_peak_scaling(self):
        """存在单点高瞬态峰时，前瞻限幅器能比纯 0.99/peak 更接近目标响度而不破峰。"""
        sr = 44100
        n = 5 * sr
        t = np.arange(n, dtype=np.float32) / sr
        sig = 0.12 * np.sin(2 * np.pi * 300.0 * t)
        sig[2 * sr:2 * sr + 200] += 0.65 * np.sin(2 * np.pi * 1000.0 * t[:200])
        audio = np.column_stack([sig, sig]).astype(np.float32)
        meter = pyloudnorm.Meter(sr)

        out = master_normalize(audio, sr, -14.0, meter)
        naive = audio * (0.89125 / float(np.max(np.abs(audio))))
        self.assertGreater(meter.integrated_loudness(out),
                           meter.integrated_loudness(naive) + 1.5)
        self.assertLessEqual(true_peak_dbtp(out), DEFAULT_CEILING_DBTP + 0.02)


if __name__ == "__main__":
    unittest.main()
