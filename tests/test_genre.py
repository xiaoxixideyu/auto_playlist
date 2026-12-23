"""CLAP 曲风识别、速度-曲风联合孤岛筛选与曲风感知排序测试。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from autodj.analyze.genre import genre_distance
from autodj.clip import Clip
from autodj.sequence import transition_cost
from autodj.style import select_tracks
from test_invariants import mk_grid


def _mock_track(name: str, bpm: float, emb: np.ndarray, genre: str):
    grid = mk_grid(np.arange(0.0, 120.0, 4.0 * 60.0 / bpm), bpm=bpm)
    return SimpleNamespace(
        name=name,
        audio=np.zeros((44100, 2), dtype=np.float32),
        sr=44100,
        grid=grid,
        loudness=-10.0,
        timbre=None,
        curves=None,
        pcm_sha256=f"sha-{name}",
        genre_embedding=emb.astype(np.float32),
        genre_label=genre,
        vocal_tonal=0.5,
    )


class TestGenreIntegration(unittest.TestCase):
    def test_genre_distance_properties(self):
        """相同嵌入距离为 0，正交嵌入距离为 1，缺失嵌入优雅返回 None。"""
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        a = SimpleNamespace(genre_embedding=v1)
        b = SimpleNamespace(genre_embedding=v1 * 2.0)
        c = SimpleNamespace(genre_embedding=v2)
        d = SimpleNamespace(genre_embedding=None)
        self.assertAlmostEqual(genre_distance(a, b), 0.0, places=6)
        self.assertAlmostEqual(genre_distance(a, c), 1.0, places=6)
        self.assertIsNone(genre_distance(a, d))

    def test_transition_cost_strongly_prefers_same_genre_at_equal_bpm(self):
        """同 BPM 下，同曲风曲对代价必须显著低于跨曲风曲对。"""
        e_trap = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        e_trap2 = np.array([0.96, 0.28, 0.0], dtype=np.float32)
        e_rnb = np.array([0.45, 0.89, 0.0], dtype=np.float32)  # cos=0.45 -> dist=0.55
        a = _mock_track("trap_a", 100.0, e_trap, "HardTrap")
        b_same = _mock_track("trap_b", 100.0, e_trap2, "HardTrap")
        b_diff = _mock_track("rnb_c", 100.0, e_rnb, "R&B-Slow")
        c_same = transition_cost(a, b_same)
        c_diff = transition_cost(a, b_diff)
        self.assertGreater(c_diff - c_same, 4.0)

    def test_transition_cost_prefers_smooth_vocal_tonality_continuity(self):
        """同曲风同 BPM 下，相近唱腔（如旋律唱→旋律唱）代价显著低于干硬说唱↔旋律唱的剧烈跳跃。"""
        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        a = _mock_track("melodic_a", 100.0, emb, "MelodicTrap")
        a.vocal_tonal = 0.72
        b_melodic = _mock_track("melodic_b", 100.0, emb, "MelodicTrap")
        b_melodic.vocal_tonal = 0.65
        b_dry_rap = _mock_track("dry_rap_c", 100.0, emb, "MelodicTrap")
        b_dry_rap.vocal_tonal = 0.14
        self.assertGreater(transition_cost(a, b_dry_rap) - transition_cost(a, b_melodic), 2.0)

    def test_select_tracks_drops_tempo_genre_island_and_respects_protected_and_off_switch(self):
        """同速下无任何曲风同伴的孤岛曲自动跳过；受认可保护或关闭筛选时保留。"""
        e_trap = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        e_rnb = np.array([0.40, 0.9165, 0.0], dtype=np.float32)  # 1 - cos = 0.60 >= 0.42
        # 12 首 100 BPM HardTrap + 1 首 98.5 BPM R&B-Slow 孤岛（模拟 Creepin'）
        tracks = [_mock_track(f"trap_{k}", 100.0 + 0.1 * k, e_trap, "HardTrap") for k in range(12)]
        tracks.append(_mock_track("rnb_island", 98.5, e_rnb, "R&B-Slow"))

        mock_clips = [Clip(0.0, 90.0, 30) for _ in tracks]
        with (patch("autodj.style.set_preferences", return_value=(set(), set())),
              patch("autodj.style.sample_windows", return_value=[])):
            report = {}
            kept = select_tracks(tracks, clips=mock_clips,
                                 gains=[1.0] * len(tracks), style_filter=True, report=report)
            self.assertEqual(kept, list(range(12)))
            self.assertEqual(report["tracks"][12]["reason"], "genre")
            self.assertFalse(report["tracks"][12]["kept"])

            # 关闭 style_filter 时必须全部保留
            kept_off = select_tracks(tracks, clips=mock_clips,
                                     gains=[1.0] * len(tracks), style_filter=False)
            self.assertEqual(kept_off, list(range(13)))

        # 处于 protected 认可保护集时不得自动跳过
        with (patch("autodj.style.set_preferences", return_value=(set(), {12})),
              patch("autodj.style.sample_windows", return_value=[])):
            report_p = {}
            kept_p = select_tracks(tracks, clips=mock_clips,
                                   gains=[1.0] * len(tracks), style_filter=True, report=report_p)
            self.assertEqual(kept_p, list(range(13)))
            self.assertEqual(report_p["tracks"][12]["reason"], "protected")


if __name__ == "__main__":
    unittest.main()
