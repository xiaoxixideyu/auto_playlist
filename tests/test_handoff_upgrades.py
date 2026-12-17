"""Step 2 专项测试：双侧撤鼓防空洞、局部拍点对齐、通用快慢人声语速留白。"""

import unittest
from types import SimpleNamespace

import numpy as np

from autodj import blend
from autodj.analyze.curves import BarCurves
from autodj.analyze.rhythm import local_beat_alignment
from autodj.clip import Clip
from autodj.handoff import (backing_dropout_cost, cadence_drop_detected, double_drop_cost,
                            rhythm_break_cost, vocal_cadence_rate)
from autodj.render import _pick_exit, plan_transition
from autodj.types import TrackAnalysis
from test_invariants import mk_grid
from tools.verify_mix import boundary_click


def _make_track(name: str, bpm: float, drums_seq: np.ndarray, *,
                sr: int = 44100, fast_vocal: bool = False,
                slow_vocal: bool = False, quiet_audio: bool = False) -> TrackAnalysis:
    bar_sec = 4.0 * 60.0 / bpm
    nb = len(drums_seq)
    bars = np.arange(nb + 1, dtype=float) * bar_sec
    dur = float(bars[-1])
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / sr
    if quiet_audio:
        sig = np.full(n, 0.002, dtype=np.float32)
    else:
        # 严格落在 4 分音符正拍上的锐利底鼓脉冲
        beat_sec = bar_sec / 4.0
        phase = (t % beat_sec) / beat_sec
        sig = (0.5 * np.exp(-phase * 28.0) * np.sin(2 * np.pi * 80.0 * t)).astype(np.float32)
    audio = np.column_stack([sig, sig])
    grid = mk_grid(bars, bpm=bpm)
    step = int(0.05 * sr)
    nf = n // step
    ft = (np.arange(nf) + 0.5) * 0.05
    if fast_vocal:
        # 每秒 5 个清晰音节峰（密集快说唱）
        fv = -16.0 + 7.5 * np.sin(2 * np.pi * 5.0 * ft)
    elif slow_vocal:
        # 舒缓长音慢唱（极少突峰）
        fv = -16.0 + 1.2 * np.sin(2 * np.pi * 0.6 * ft)
    else:
        fv = np.full(nf, -45.0)
    curves = BarCurves(
        bars=bars[:-1],
        vocal=np.full(nb, 0.7 if (fast_vocal or slow_vocal) else 0.0),
        energy=np.full(nb, 0.7),
        percentile=np.linspace(0.3, 0.8, nb),
        rms_db=np.full(nb, -14.0),
        vocal_db=np.full(nb, -18.0 if (fast_vocal or slow_vocal) else -45.0),
        bass_db=np.full(nb, -18.0),
        drums_db=drums_seq.astype(float),
        frame_t=ft,
        frame_vocal=fv,
    )
    return TrackAnalysis(name=name, audio=audio, sr=sr, grid=grid, loudness=-14.0, curves=curves)


class TestHandoffUpgrades(unittest.TestCase):
    def test_double_drop_cost_penalizes_dual_dropout_but_allows_normal_and_one_bar_breath(self):
        """双侧连续 ≥2 小节空鼓被重罚；正常有鼓或仅 1 小节呼吸不罚。"""
        # A 前 8 小节满鼓(-14dB)，第 8-11 小节撤鼓(-42dB)
        a_drums = np.array([-14.] * 8 + [-42.] * 4 + [-14.] * 4)
        b_empty = np.array([-42.] * 4 + [-14.] * 8)
        b_breath = np.array([-42., -14., -14., -14.] + [-14.] * 8)
        b_full = np.array([-14.] * 12)

        a = _make_track("A", 120.0, a_drums)
        be = _make_track("Be", 120.0, b_empty, quiet_audio=True)
        bb = _make_track("Bb", 120.0, b_breath)
        bf = _make_track("Bf", 120.0, b_full)

        t_exit = float(a.grid.bars[8])
        c_drop = double_drop_cost(a, be, t_exit, 0.0, 2.0, 2.0, 8.0, 4, 0.0, 0.0, (0., 0.), (0., 0.))
        c_breath = double_drop_cost(a, bb, t_exit, 0.0, 2.0, 2.0, 8.0, 4, 0.0, 0.0, (0., 0.), (0., 0.))
        c_full = double_drop_cost(a, bf, t_exit, 0.0, 2.0, 2.0, 8.0, 4, 0.0, 0.0, (0., 0.), (0., 0.))

        self.assertGreater(c_drop, 5.0)
        self.assertEqual(c_breath, 0.0)
        self.assertEqual(c_full, 0.0)

    def test_rhythm_break_cost_catches_single_long_bar_dropout_in_half_time_octave_fold(self):
        """60 BPM 慢速曲(单小节 4.0s)在 2:1 八度交接里即使只有 1 小节撤鼓也必须被惩罚。"""
        # 60 BPM -> bar=4.0s, 2:1 折叠到 120 BPM 时 4 个 B 小节只对应 2 个 A 小节
        a_drums = np.array([-13., -13., -13., -13., -13., -54., -13., -13.])
        a_slow = _make_track("Slow60", 60.0, a_drums)
        # 在第 4 小节退出：窗内 2 个 A 小节为 [-13, -54]，第 2 小节整整 4 秒无鼓
        c_slow = rhythm_break_cost(a_slow.curves, float(a_slow.grid.bars[4]), 4.0, 8.0, 0.0)
        self.assertGreater(c_slow, 3.0)
        # 对照：120 BPM 快曲(单小节 2.0s)仅 1 小节(2s)短停顿不误罚
        a_fast = _make_track("Fast120", 120.0, a_drums)
        c_fast = rhythm_break_cost(a_fast.curves, float(a_fast.grid.bars[4]), 2.0, 8.0, 0.0)
        self.assertEqual(c_fast, 0.0)

    def test_backing_dropout_cost_catches_sub_bar_acapella_beat_drop(self):
        """小节内 1.5s 纯清唱 Beat-Drop（伴奏掉到 -55dB、人声仍响）必须被检出惩罚，正常满鼓不罚。"""
        sr = 44100
        a = _make_track("BeatDrop", 60.0, np.full(10, -13.0))
        # 用稳定的全频带伴奏模拟正常段（RMS 约 -14dB）
        t = np.arange(len(a.audio), dtype=np.float32) / sr
        bed = (0.28 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
        voc = (0.20 * np.sin(2 * np.pi * 520.0 * t)).astype(np.float32)
        # 在 t = 18.0~19.6s (1.6s) 把伴奏彻底静音，仅保留人声（模拟 20 Min Beat-Drop）
        bed[int(18.0 * sr):int(19.6 * sr)] = 0.0
        mix = bed + voc
        a.audio = np.column_stack([mix, mix])
        # 更新 50ms frame_vocal 为真实人声电平（全程 -17dB，与整混一致）
        step = int(0.05 * sr)
        nf = len(voc) // step
        a.curves.frame_t = (np.arange(nf) + 0.5) * 0.05
        a.curves.frame_vocal = 10.0 * np.log10(
            np.maximum(np.mean(voc[:nf * step].reshape(nf, step).astype(np.float64) ** 2, axis=1), 1e-12)
        )
        # 退出点 t=16.0s（窗内 18.0~19.6s 存在 1.6s 纯清唱黑洞）应被重罚
        self.assertGreater(backing_dropout_cost(a, 16.0, 8.0), 4.0)
        # 退出点 t=24.0s（前后全程满伴奏）应为 0
        self.assertEqual(backing_dropout_cost(a, 24.0, 8.0), 0.0)

    def test_pick_exit_validates_full_octave_folded_a_fade_sec_stability(self):
        """2:1 八度折叠时 _pick_exit 必须按完整 a_fade_sec 检查稳定性，避免踩进尾部速度突变。"""
        # 构造 136 BPM (bar=1.76s) 网格，在第 45-48 小节注入明显速度突变
        gaps = np.full(55, 1.76, dtype=float)
        gaps[44:48] = [1.45, 2.08, 1.46, 2.05]
        bars = np.concatenate([[0.0], np.cumsum(gaps)])
        grid = mk_grid(bars, bpm=136.36)
        clip = Clip(0.0, float(bars[-1]), len(gaps))
        # B 是 68 BPM (bar=3.52s)，fade=4 -> a_fade_sec = 14.08s（等于 8 个 A 小节）
        a_fade_sec = 4 * 3.52
        exits = _pick_exit(grid, clip, bars=8, fade=4, bar=1.76, floor=0.0, a_fade_sec=a_fade_sec)
        self.assertTrue(exits)
        for t_exit, _, ramp_at in exits:
            self.assertTrue(grid.tempo_stable(ramp_at, t_exit + a_fade_sec))

    def test_local_beat_alignment_separates_on_beat_from_half_beat_shift(self):
        """正拍点击信号必须显著高于半拍错位对照；故意错位半拍后结果应翻转。"""
        a = _make_track("A", 120.0, np.full(16, -14.0))
        on_s, off_s = local_beat_alignment(a.audio, a.sr, a.grid.bars, 4.0, 16.0)
        self.assertGreater(on_s, off_s * 1.5)

        # 错位半拍对照：把网格平移 0.25s（120 BPM 下正好半拍）
        shifted_bars = a.grid.bars + 0.25
        on_bad, off_bad = local_beat_alignment(a.audio, a.sr, shifted_bars, 4.25, 16.25)
        self.assertLess(on_bad, off_bad)

    def test_cadence_drop_detected_only_for_fast_rap_to_slow_singing(self):
        """快说唱→慢唱触发通用语速落差，快→快、慢→慢、慢→快均不误触发。"""
        fast = _make_track("Fast", 120.0, np.full(16, -14.0), fast_vocal=True)
        slow = _make_track("Slow", 120.0, np.full(16, -14.0), slow_vocal=True)
        plan = {
            "t_exit": 16.0, "b_start": 4.0,
            "vocal_entry": {"evidence": "phrase_catalog", "phrase_start_sec": 4.0, "phrase_end_sec": 10.0},
        }
        fc, _ = vocal_cadence_rate(fast.curves, 8.0, 16.0)
        sc, _ = vocal_cadence_rate(slow.curves, 4.0, 10.0)
        self.assertGreater(fc, 5.0)
        self.assertLess(sc, 2.5)
        self.assertTrue(cadence_drop_detected(fast, slow, plan))
        self.assertFalse(cadence_drop_detected(fast, fast, plan))
        self.assertFalse(cadence_drop_detected(slow, slow, plan))
        self.assertFalse(cadence_drop_detected(slow, fast, plan))


if __name__ == "__main__":
    unittest.main()
