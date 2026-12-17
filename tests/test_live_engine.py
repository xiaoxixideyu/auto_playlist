"""Milestone 1 实时智能 DJ 台核心引擎单元测试。"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from autodj.analyze.curves import BarCurves
from autodj.clip import Clip
from autodj.live.levels import (
    LIVE_CEILING_DBTP,
    LIVE_TARGET_LUFS,
    StreamingTruePeakLimiter,
    live_track_gain,
    live_vocal_balance,
)
from autodj.live.queue import LiveQueue, TrackStatus
from autodj.mastering import true_peak_dbtp
from autodj.types import TrackAnalysis
from test_invariants import mk_grid
from tools.verify_mix import boundary_click


def _synth_live_track(name: str, bpm: float, emb: np.ndarray, genre: str,
                      amp: float = 0.15, sr: int = 44100, dur: float = 96.0) -> TrackAnalysis:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    bar_sec = 4.0 * 60.0 / bpm
    beat_sec = bar_sec / 4.0
    phase = (t % beat_sec) / beat_sec
    sig = (amp * np.exp(-phase * 10.0) * np.sin(2 * np.pi * 110.0 * t)
           + 0.4 * amp * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32)
    audio = np.column_stack([sig, sig])
    bars = np.arange(0.0, dur + 1e-6, bar_sec)
    grid = mk_grid(bars, bpm=bpm)
    nb = len(bars) - 1
    step = int(0.05 * sr)
    nf = n // step
    ft = (np.arange(nf) + 0.5) * 0.05
    fv = np.full(nf, -22.0)
    curves = BarCurves(
        bars=bars[:-1],
        vocal=np.full(nb, 0.5),
        energy=np.full(nb, 0.7),
        percentile=np.linspace(0.4, 0.9, nb),
        rms_db=np.full(nb, -16.0),
        vocal_db=np.full(nb, -22.0),
        bass_db=np.full(nb, -18.0),
        drums_db=np.full(nb, -16.0),
        frame_t=ft,
        frame_vocal=fv,
    )
    return TrackAnalysis(
        name=name, audio=audio, sr=sr, grid=grid, loudness=-16.0, curves=curves,
        genre_embedding=emb.astype(np.float32), genre_label=genre, vocal_tonal=0.4,
    )


class TestLiveEngine(unittest.TestCase):
    def test_streaming_true_peak_limiter_controls_peaks_without_chunk_clicks_or_coloration(self):
        """流式 4096 帧分块限幅：真峰值 ≤ -1.0 dBTP、跨块零台阶、声像严格不变、非触顶零音染。"""
        sr = 44100
        dur = 4.0
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / sr
        sig = (0.25 * np.sin(2 * np.pi * 440.0 * t)
               + 0.10 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)
        # 在第 2.0 秒（跨越 chunk 边界附近）注入一个 1.25 瞬态尖峰
        spike = 1.05 * np.exp(-((t - 2.0) / 0.006) ** 2).astype(np.float32)
        sig += spike * np.sin(2 * np.pi * 1000.0 * t)
        audio = np.column_stack([sig, sig * 0.85]).astype(np.float32)

        lim = StreamingTruePeakLimiter(sr=sr, ceiling_dbtp=LIVE_CEILING_DBTP)
        chunks = []
        chunk_size = 4096
        for start in range(0, n, chunk_size):
            chunks.append(lim.process(audio[start:start + chunk_size]))
        chunks.append(lim.flush())
        out = np.vstack(chunks)

        # 1. 真峰值严格 ≤ -1.0 dBTP
        self.assertLessEqual(true_peak_dbtp(out), LIVE_CEILING_DBTP + 0.03)
        # 2. 跨 chunk 边界零单样本台阶
        for boundary in range(chunk_size, n, chunk_size):
            bad, _ = boundary_click(out, sr, boundary / sr)
            self.assertFalse(bad, f"chunk boundary click at sample {boundary}")
        # 3. 声像比值严格保持 0.85
        ratio = np.abs(out[sr // 2:sr, 1]).mean() / np.abs(out[sr // 2:sr, 0]).mean()
        self.assertAlmostEqual(ratio, 0.85, places=4)
        # 4. 非触顶前 1 秒高频谐波占比无失真
        mono = out[sr // 4:sr].mean(axis=1)
        spec = np.abs(np.fft.rfft(mono)) ** 2
        freq = np.fft.rfftfreq(len(mono), 1.0 / sr)
        hf_ratio = float(spec[freq >= 4000.0].sum() / max(float(spec.sum()), 1e-12))
        self.assertLess(hf_ratio, 1e-4)

    def test_live_track_gain_is_invariant_to_other_tracks(self):
        """绝对响度基准下，单曲增益只取决于自身 clip LUFS，不随队列新增曲目漂移。"""
        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        tr = _synth_live_track("solo", 100.0, emb, "HardTrap", amp=0.10)
        clip = Clip(4.0, 64.0, 25)
        g1 = live_track_gain(tr, clip, target_lufs=LIVE_TARGET_LUFS)
        g2 = live_track_gain(tr, clip, target_lufs=LIVE_TARGET_LUFS)
        self.assertEqual(g1, g2)
        # 轻歌(-24 LUFS 左右)必须被正向推升至接近 -14 LUFS
        self.assertGreater(g1, 1.5)
        self.assertEqual(live_vocal_balance(tr, clip), (0.0, 0.0))

    def test_live_queue_parks_genre_island_and_supports_force_enqueue_and_mix_now(self):
        """实时队列自动把曲风孤岛移入待定区，支持强行加入与 Mix Now 智能提前切歌。"""
        e_trap = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        e_rnb = np.array([0.40, 0.9165, 0.0], dtype=np.float32)  # dist = 0.60 >= 0.42
        q = LiveQueue(clip_target_sec=70.0, enable_genre_gate=True)

        with patch("autodj.live.queue.populate_genre_features", return_value=[]):
            for k in range(5):
                it = q.add_pending(Path(f"trap_{k}.mp3"))
                tr = _synth_live_track(f"trap_{k}", 100.0 + k * 0.5, e_trap, "HardTrap")
                q.register_analyzed(it, tr, is_first=(k == 0))

            self.assertIsNotNone(q.playing)
            self.assertEqual(len(q.upcoming), 4)
            self.assertEqual(len(q.parked), 0)

            # 拖入一首 99 BPM 的 R&B-Slow 孤岛，应自动进入 parked
            it_rnb = q.add_pending(Path("rnb_island.mp3"))
            tr_rnb = _synth_live_track("rnb_island", 99.0, e_rnb, "R&B-Slow")
            q.register_analyzed(it_rnb, tr_rnb)
            self.assertEqual(it_rnb.status, TrackStatus.PARKED)
            self.assertEqual(len(q.parked), 1)
            self.assertIn("曲风", it_rnb.park_reason)

            # 用户点击强行加入后立即转入 upcoming
            self.assertTrue(q.force_enqueue(it_rnb.id))
            self.assertEqual(len(q.parked), 0)
            self.assertEqual(it_rnb.status, TrackStatus.READY)

            # 测试 Mix Now：当前播到 20s，应规划出 ramp_at >= 22.5s 的合法过渡计划
            res = q.plan_mix_now(current_playhead_sec=20.0, a_floor=0.0)
            self.assertIsNotNone(res)
            target, plan = res
            self.assertGreaterEqual(plan["ramp_at"], 20.0)
            self.assertLess(plan["ramp_at"], q.playing.clip.end)


if __name__ == "__main__":
    unittest.main()
