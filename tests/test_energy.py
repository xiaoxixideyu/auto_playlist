"""倍速不变声学能量模型与 9 维风格排序测试。"""

import unittest
from types import SimpleNamespace

import numpy as np

from autodj.analyze.beats import BeatGrid
from autodj.analyze.curves import BarCurves
from autodj.clip import Clip, clip_energy
from autodj.energy import acoustic_energy_vector, score_batch_energies
from autodj.sequence import transition_cost
from autodj.types import TrackAnalysis
from test_invariants import mk_grid


def _synth_track(name: str, bpm: float, *, dense: bool = False,
                 gain: float = 1.0, sr: int = 44100, dur: float = 36.0) -> TrackAnalysis:
    """生成带真实物理起音差异的合成音频（高密度打击乐 vs 缓和长音）。"""
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    if dense:
        # 每秒 6 次锐利起音 + 高频打击 + 强低频脉冲
        env = np.exp(-((t * 6.0) % 1.0) * 14.0)
        rng = np.random.default_rng(7)
        noise = rng.standard_normal(n).astype(np.float32) * 0.25
        sig = (np.sin(2 * np.pi * 65.0 * t) * env
               + 0.4 * np.sin(2 * np.pi * 420.0 * t) * env
               + noise * np.exp(-((t * 12.0) % 1.0) * 20.0))
    else:
        # 缓和持续正弦和弦，无密集起音
        sig = (0.6 * np.sin(2 * np.pi * 220.0 * t)
               + 0.4 * np.sin(2 * np.pi * 330.0 * t)
               + 0.2 * np.sin(2 * np.pi * 110.0 * t))
    audio = np.column_stack([sig, sig]).astype(np.float32) * gain
    bar_sec = 4.0 * 60.0 / bpm
    bars = np.arange(0.0, dur + 1e-6, bar_sec)
    grid = mk_grid(bars, bpm=bpm)
    nb = len(bars) - 1
    step = int(0.05 * sr)
    nf = n // step
    ft = (np.arange(nf) + 0.5) * 0.05
    fv = (-18.0 + 6.0 * np.sin(2 * np.pi * 3.5 * ft)) if dense else np.full(nf, -38.0)
    curves = BarCurves(
        bars=bars[:-1],
        vocal=np.full(nb, 0.7 if dense else 0.1),
        energy=np.full(nb, 0.8 if dense else 0.3),
        percentile=np.linspace(0.2, 0.9, nb),
        rms_db=np.full(nb, -14.0),
        vocal_db=np.full(nb, -18.0 if dense else -32.0),
        bass_db=np.full(nb, -18.0 if dense else -35.0),
        drums_db=np.full(nb, -16.0 if dense else -38.0),
        frame_t=ft,
        frame_vocal=fv,
    )
    return TrackAnalysis(name=name, audio=audio, sr=sr, grid=grid, loudness=-14.0, curves=curves)


class TestAcousticEnergy(unittest.TestCase):
    def test_double_or_half_bpm_notation_does_not_change_energy(self):
        """同一音频改写为半速或倍速，声学能量向量与分数必须保持不变。"""
        a_150 = _synth_track("track_150", bpm=150.0, dense=True)
        a_75 = _synth_track("track_75", bpm=75.0, dense=True)
        # 确保音频与 50ms 帧完全相同，仅网格 BPM 记为一半
        a_75.audio = a_150.audio.copy()
        a_75.curves.frame_t = a_150.curves.frame_t.copy()
        a_75.curves.frame_vocal = a_150.curves.frame_vocal.copy()
        clip = Clip(4.0, 32.0, 14)

        v150 = acoustic_energy_vector(a_150, clip)
        v75 = acoustic_energy_vector(a_75, clip)
        self.assertIsNotNone(v150)
        self.assertIsNotNone(v75)
        np.testing.assert_allclose(v150, v75, atol=1e-4)
        self.assertAlmostEqual(clip_energy(a_150, clip), clip_energy(a_75, clip), delta=0.02)

    def test_loudness_scaling_invariance(self):
        """母带整体缩放 ±12 dB 不改变声学驱动力（响度由 gain staging 单独管）。"""
        quiet = _synth_track("quiet", bpm=90.0, dense=True, gain=0.25)
        loud = _synth_track("loud", bpm=90.0, dense=True, gain=1.0)
        clip = Clip(4.0, 32.0, 14)
        vq = acoustic_energy_vector(quiet, clip)
        vl = acoustic_energy_vector(loud, clip)
        np.testing.assert_allclose(vq, vl, atol=1e-3)

    def test_dense_slow_beats_calm_fast(self):
        """60 BPM 高驱动力 Trap 片段的能量必须高于 120 BPM 缓和长音片段。"""
        banger_60 = _synth_track("banger_60", bpm=60.0, dense=True)
        chill_120 = _synth_track("chill_120", bpm=120.0, dense=False)
        clips = [Clip(4.0, 32.0, 14), Clip(4.0, 32.0, 14)]
        scores = score_batch_energies([banger_60, chill_120], clips)
        self.assertGreater(scores[0], scores[1])

    def test_clip_style_affects_transition_cost(self):
        """同 BPM 下，9 维风格接近的曲对代价必须低于风格迥异的曲对。"""
        a = _synth_track("a", bpm=100.0, dense=False)
        b_near = _synth_track("b_near", bpm=100.0, dense=False)
        b_far = _synth_track("b_far", bpm=100.0, dense=False)
        a.clip_style = np.zeros(9)
        b_near.clip_style = np.full(9, 0.2)
        b_far.clip_style = np.full(9, 2.5)
        self.assertLess(transition_cost(a, b_near), transition_cost(a, b_far))


if __name__ == "__main__":
    unittest.main()
