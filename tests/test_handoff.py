"""人耳反馈引出的入口回归:尾句完整、鼓点留白、B 开头不被吞掉。"""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj.blend import envelopes
from autodj.clip import Clip, order_clips, repair_rejected_adjacencies
from autodj.handoff import (entry_gain, plan_vocal_space, restrain_rendered_entry,
                           short_peak_audio, vocal_pickup, vocal_release)
from autodj.preferences import pair_rejected, reported_issues
from autodj.render import render
from autodj.sequence import transition_cost
from test_invariants import mk_curves, mk_grid


def frames(values):
    c = mk_curves(60)
    c.frame_t = (np.arange(len(values)) + .5) * .05
    c.frame_vocal = np.asarray(values, dtype=float)
    return c


class TestPhraseSpace(TestCase):
    def test_pickup_starts_in_gap_and_does_not_invent_start_in_continuous_vocals(self):
        c = frames(np.r_[np.full(40, -18.), np.full(20, -50.), np.full(140, -18.)])
        pickup, gap = vocal_pickup(c, 4., 2.)
        self.assertAlmostEqual(pickup, 1.1)
        self.assertAlmostEqual(gap, 1.)
        self.assertLess(4.-pickup, 3., "淡入在首字之前完成")
        self.assertIsNone(vocal_pickup(frames(np.full(200, -18.)), 4., 2.))
        self.assertIsNone(vocal_pickup(c, 4., .5), "不够放完整短句时不能随便截头")

    def test_instrumental_handoff_removes_melody_overlap_but_keeps_beat(self):
        env = envelopes(8800, swap=.5, sr=1000, mode="vocal_handoff",
                        a_vocal_end=0., b_delay=.25, b_vocal_pickup=.08,
                        instrumental_handoff=True)
        self.assertEqual(float(np.max(env["a_inst"]*env["b_inst"])), 0.)
        self.assertEqual(env["a_inst"][0], 1.)
        self.assertEqual(env["b_inst"][-1], 1.)
        self.assertGreater(float(np.min(env["a_drums"]**2+env["b_drums"]**2)), .49)
        self.assertEqual(env["b_vocal"][1480], 0.)
        self.assertGreater(env["b_vocal"][1580], .99)
        # 对照:被用户认可的原包络仍保留宽幅旋律交接。
        normal = envelopes(8800, sr=1000, mode="vocal_handoff", b_delay=.25)
        self.assertGreater(float(np.max(normal["a_inst"]*normal["b_inst"])), .3)

    def test_short_last_word_is_preserved_despite_quiet_window_median(self):
        c = frames(np.r_[np.full(26, -18.), np.full(174, -45.)])
        self.assertAlmostEqual(vocal_release(c, 1.0, 3.0), .325, places=3)
        # 对照:仍全程在唱时不能假定 10% 窗口处就已收句。
        self.assertIsNone(vocal_release(frames(np.full(200, -18.)), 1., 3.))

    def test_space_ends_before_b_opens_and_drums_continue(self):
        env = envelopes(12000, swap=.75, sr=1000, mode="vocal_handoff",
                        a_vocal_end=1.3/12, b_delay=3.0/12)
        self.assertGreater(env["a_vocal"][1200], .99)
        self.assertEqual(env["a_vocal"][1500], 0.)
        self.assertEqual(env["b_vocal"][2990], 0.)
        self.assertGreater(env["b_vocal"][3050], .99)
        self.assertGreater(env["a_drums"][2000], .99,
                           "留白是留主唱空间,不能把律动一起关掉")

    def test_entry_trim_has_no_gain_step_at_region_tail_boundary(self):
        region = entry_gain(4000, 1000, -3.0, 3.0)
        tail = entry_gain(24001, 1000, -3.0, 3.0, offset=4.0)
        self.assertLess(abs(region[-1] - tail[0]), 1e-4)
        self.assertAlmostEqual(float(tail[-1]), 1.0)
        self.assertAlmostEqual(float(region[0]), 10 ** (-3/20), places=6)

    def test_loud_incoming_beat_is_restrained_even_when_vocal_levels_match(self):
        a = SimpleNamespace(curves=frames(np.full(200, -18.)), sr=1000,
                            audio=np.ones((10000, 2), dtype=np.float32)*.1,
                            grid=mk_grid(np.arange(61)*3.))
        b = SimpleNamespace(curves=a.curves, sr=1000, audio=a.audio*2., grid=a.grid)
        space = plan_vocal_space(a, b, 4., 0., 3., 1., 4, 0., 0., (0., 0.), (0., 0.))
        self.assertLessEqual(space["entry_trim_db"], -3.9)
        b.audio = a.audio.copy()
        # 对照:一个很短的峰不该造成整段入口 4dB 的缩放。
        b.audio[100] = 1.
        same = plan_vocal_space(a, b, 4., 0., 3., 1., 4, 0., 0., (0., 0.), (0., 0.))
        self.assertEqual(same["entry_trim_db"], 0.)

    def test_final_entry_measurement_accounts_for_the_actual_mixed_signal(self):
        sr = 1000
        before = np.ones((4000, 2), dtype=np.float32)*.1
        a = np.ones((4000, 2), dtype=np.float32)*.025
        b = np.ones((4000, 2), dtype=np.float32)*.13
        trim = restrain_rendered_entry(a, b, before, sr, 0., 3., 4.)
        self.assertLess(trim, -2.)
        mixed = a + b * entry_gain(len(b), sr, trim, 3.)[:, None]
        self.assertLessEqual(short_peak_audio(mixed[:2000], sr), -18.49)
        self.assertEqual(restrain_rendered_entry(a, b*.3, before, sr, 0., 3., 4.), 0.)
        self.assertEqual(restrain_rendered_entry(a*6, b, before, sr, 0., 3., 4.), 0.,
                         "A 自己的起伏不能靠压 B 修复")

    def test_b_source_beginning_and_tail_are_kept_when_entire_entry_is_delayed(self):
        sr = 1000
        n = sr * 180
        sources = [np.zeros((n, 2), dtype=np.float32) for _ in range(2)]
        sources[1][100:200] = .1  # B 第一个字
        sources[1][9000:9100] = .2  # B 后续词,应在尾段连续保留
        tracks = [SimpleNamespace(name=name, audio=audio, sr=sr,
                                  grid=mk_grid(np.arange(61)*3.), curves=mk_curves(60),
                                  loudness=-20.)
                  for name, audio in zip(("A", "B"), sources)]
        plan = {"ramp_at": 12., "t_exit": 36., "a_bar": 3., "b_bar": 3.,
                "b_start": 0., "bars": 8, "fade": 4, "ratio": 1.,
                "bpm_from": 80., "bpm_to": 80., "tech": "vocal_handoff",
                "a_fade_sec": 12., "a_vocal_end_sec": .5, "b_delay_sec": 3.}
        def slice_test(path, audio, sample_rate, start, end):
            seg = audio[int(start*sr):int(end*sr)]
            return {"vocals": seg, **{k: np.zeros_like(seg) for k in ("bass", "drums", "other")}}
        with patch("autodj.render.slice_stems", side_effect=slice_test), \
             patch("autodj.render.protect_entry", side_effect=lambda a, b, c, p, **kw: p), \
             patch("autodj.render._match_gains", return_value=[1., 1.]), \
             patch("autodj.render.vocal_lift", return_value=[(0., 0.), (0., 0.)]), \
             patch("autodj.render._normalize", side_effect=lambda x, *args: x):
            audio, tr = render(tracks, [0, 1], [Clip(0, 180, 60)]*2,
                               [Path("A"), Path("B")], plans=[plan], tease=False)
        self.assertAlmostEqual(float(audio[39150, 0]), .1, places=6)
        self.assertEqual(float(audio[36150, 0]), 0., "B 的开头应后移,不是开头仍在播放")
        self.assertAlmostEqual(float(audio[48050, 0]), .2, places=6)
        self.assertEqual(tr[0].b_window, (0., 9.))
        self.assertEqual(tr[0].crossfade_end, 48.)
        self.assertEqual(len(audio), 219000)

    def test_vocal_pickup_keeps_words_before_downbeat_without_moving_drums_or_tail(self):
        sr, duration = 1000, 180
        audio = np.ones((duration*sr, 2), dtype=np.float32)*.001
        tracks = [SimpleNamespace(name=name, audio=audio.copy(), sr=sr,
                                  grid=mk_grid(np.arange(61)*3.), curves=mk_curves(60),
                                  loudness=-20.) for name in ("A", "B")]
        vocals, drums = np.zeros_like(audio), np.zeros_like(audio)
        vocals[5500:5600] = .1   # downbeat 6s 前的起句
        vocals[6100:6200] = .2
        vocals[15050:15150] = .3  # b_tail 里的后续词
        drums[6100:6200] = .1
        plan = {"ramp_at": 12., "t_exit": 36., "a_bar": 3., "b_bar": 3.,
                "b_start": 6., "bars": 8, "fade": 4, "ratio": 1.,
                "bpm_from": 80., "bpm_to": 80., "tech": "vocal_handoff",
                "a_fade_sec": 12., "a_vocal_end_sec": 0., "b_delay_sec": 3.,
                "b_vocal_pickup_sec": 1.}
        def slice_test(path, source, sample_rate, start, end):
            zero = np.zeros_like(source[int(start*sr):int(end*sr)])
            return {"vocals": vocals[int(start*sr):int(end*sr)] if path.name == "B" else zero,
                    "drums": drums[int(start*sr):int(end*sr)] if path.name == "B" else zero,
                    "bass": zero, "other": zero}
        with patch("autodj.render.slice_stems", side_effect=slice_test), \
             patch("autodj.render.protect_entry", side_effect=lambda a, b, c, p, **kw: p), \
             patch("autodj.render._lift_span", side_effect=lambda source, path, rate, start, end, balance:
                   vocals[int(start*sr):int(end*sr)].copy() if path.name == "B" else source[int(start*sr):int(end*sr)].copy()), \
             patch("autodj.render._match_gains", return_value=[1., 1.]), \
             patch("autodj.render.vocal_lift", return_value=[(0., 0.), (0., 0.)]), \
             patch("autodj.render.restrain_rendered_entry", return_value=0.), \
             patch("autodj.render._normalize", side_effect=lambda x, *args: x):
            mixed, tr = render(tracks, [0, 1], [Clip(0, 180, 60)]*2,
                               [Path("A"), Path("B")], plans=[plan], tease=False)
        self.assertAlmostEqual(float(mixed[38550, 0]), .1, places=6)
        self.assertEqual(float(mixed[36550, 0]), 0.)
        self.assertGreater(float(mixed[39150, 0]), .2)
        self.assertAlmostEqual(float(mixed[48100, 0]), .3, places=6)
        self.assertEqual(tr[0].b_window, (6., 15.))
        self.assertEqual(tr[0].b_vocal_pickup_sec, 1.)
        self.assertEqual(tr[0].crossfade_end, 48.)


class TestPairFeedback(TestCase):
    def test_latest_acceptance_does_not_reuse_old_complaints_or_refine_good_transition(self):
        a = "Joey Bada$$ - Devastated 中英字幕 [OURDEN]"
        b = "【欧美嘻哈新歌速递】Lil Baby & Drake – Yes Indeed（官方音频）"
        self.assertFalse(reported_issues(a, b))
    def test_pair_veto_matches_names_without_downloader_prefix(self):
        a = "Young Thug - Hot ft. Gunna & Travis Scott (Remix)"
        b = "Anderson .Paak - TINTS ft. Kendrick Lamar (Official Lyric Video)"
        self.assertTrue(pair_rejected("[DLBunny.com][bilibili]"+a, b))
        self.assertTrue(pair_rejected(b, a))
        self.assertFalse(pair_rejected(a, "HUMBLE. - Kendrick Lamar"))

    def test_reordering_preserves_all_songs_and_excludes_rejected_pair(self):
        names = ["other", "Young Thug - Hot ft. Gunna & Travis Scott (Remix)",
                 "Anderson .Paak - TINTS ft. Kendrick Lamar (Official Lyric Video)", "last"]
        analyses = [SimpleNamespace(name=name, grid=mk_grid(np.arange(61)*3.),
                                    loudness=-14., timbre=None) for name in names]
        clips = [Clip(0., 120., 40, .6)]*4
        fixed = repair_rejected_adjacencies(analyses, [0, 1, 2, 3], clips)
        self.assertEqual(fixed[0], 0)
        for order in (fixed, order_clips(analyses, clips)):
            self.assertEqual(sorted(order), [0, 1, 2, 3])
            self.assertTrue(all(np.isfinite(transition_cost(analyses[i], analyses[j]))
                                for i, j in zip(order, order[1:])))
        with self.assertRaises(ValueError):
            order_clips(analyses[1:3], clips[1:3])
