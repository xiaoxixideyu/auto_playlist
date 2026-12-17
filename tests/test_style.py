"""曲库筛选、试听反馈与删歌后重放。使用不依赖本地音频的正反例。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from autodj import preferences, style
from autodj.clip import Clip
from tools.replay_mix import preserve_rounding, timeline_plans


def windows(n=15):
    return np.zeros((n, 5, len(style.FEATURES)))


def tracks(n):
    return [SimpleNamespace(name=str(i), pcm_sha256=str(i), grid=SimpleNamespace(bpm=90.))
            for i in range(n)]


class TestFeatures(TestCase):
    def test_cached_windows_follow_grid_and_gain_without_caching_decisions(self):
        grid = SimpleNamespace(bars=np.arange(51)*2., tempo_stable=lambda a, b: True)
        with (TemporaryDirectory() as tmp,
              patch.object(style.cache, 'CACHE_DIR', Path(tmp)),
              patch.object(style, 'slice_stems') as read,
              patch.object(style, '_features', return_value=np.ones(9))):
            path = Path(tmp)/'song.wav'
            path.touch()
            track = SimpleNamespace(source_path=path, sr=44100, audio=None, grid=grid)
            clip = Clip(0., 80., 40)
            first = style.sample_windows(track, clip, .8)
            np.testing.assert_array_equal(style.sample_windows(track, clip, .8), first)
            self.assertEqual(read.call_count, 5)
            style.sample_windows(track, clip, .9)
            style.sample_windows(track, Clip(4., 84., 40), .9)
            self.assertEqual(read.call_count, 15)

    def test_regular_kick_vs_offbeat_and_level_controls(self):
        sr = 22050
        edges = np.arange(9)*2.
        t = np.arange(sr*16)/sr

        def measure(delay, gain):
            u = (t-delay) % .5
            drum = (np.sin(2*np.pi*65*u)*np.exp(-u*30)
                    + .25*np.cos(2*np.pi*5000*u)*np.exp(-u*86))
            stems = {'drums': drum, 'bass': .08*np.sin(2*np.pi*55*t),
                     'other': .05*np.cos(2*np.pi*1000*t)}
            stereo = {k: np.repeat(y[:, None], 2, axis=1).astype('f') for k, y in stems.items()}
            return style._features(stereo, sr, edges, gain)

        on, off = measure(0., .5), measure(.25, .5)
        self.assertEqual(len(on), len(style.FEATURES))
        self.assertGreater(on[0]-off[0], .8)
        self.assertGreater(off[1]-on[1], .8)
        self.assertGreater(on[3]-off[3], .8)
        np.testing.assert_allclose(on, measure(0., 2.), atol=1.e-5)
        self.assertIsNone(measure(0., 0.))

    def test_isolated_and_consistent_across_order(self):
        x = windows()
        x[3] = style.MIN_SCALE*3.
        for order in (np.arange(len(x)), np.random.default_rng(4).permutation(len(x))):
            result = style.compare_windows(x[order])
            self.assertEqual([order[i] for i, row in result.items() if row['audio_outlier']], [3])
            for i, row in result.items():
                self.assertNotIn(i, row['neighbors'])
                self.assertEqual(len(set(row['neighbors'])), 3)

    def test_single_bridge_one_feature_family_and_small_group_are_kept(self):
        for where in ((0, 0, slice(None)), (0, slice(None), slice(5)),
                      (0, slice(None), slice(5, None)), (slice(2), slice(None), slice(None))):
            with self.subTest(where=where):
                x = windows()
                x[where] = 100.
                self.assertFalse(any(z['audio_outlier'] for z in style.compare_windows(x).values()))

    def test_insufficient_data_do_not_count_as_neighbors(self):
        x = list(windows(style.MIN_BATCH+1))
        x[0] = np.ones((3, len(style.FEATURES)))
        self.assertNotIn(0, style.compare_windows(x))
        self.assertFalse(style.compare_windows(x[:-1]))
        self.assertFalse(style.compare_windows(x[2:]))


class TestSelection(TestCase):
    def test_original_indices_survive_both_filters(self):
        x = windows()
        x[1] = style.MIN_SCALE*3.
        batch = tracks(len(x))
        clips = [Clip(i, i+90., 45) for i in range(len(x))]
        report = {}
        with preferences.preference_scope(False), patch.object(style, 'sample_windows', side_effect=x),                 patch.object(style, 'filter_incompatible', return_value=(
                    [0, *range(2, len(x)-1)], [(1, .15, 2)])) as tempo:
            kept = style.select_tracks(batch, clips=clips, gains=np.ones(len(x)), report=report)
        self.assertEqual(kept, [0, *range(3, len(x))])
        self.assertEqual(tempo.call_args.args[0], [batch[0], *batch[2:]])
        self.assertFalse(report['preferences_enabled'])
        self.assertEqual(report['tracks'][1]['reason'], 'style')
        self.assertEqual(report['tracks'][1]['sample_clip'], [1., 91.])
        self.assertEqual(report['tracks'][2]['reason'], 'tempo')
        self.assertEqual(report['tracks'][2]['tempo_neighbor'], 3)

    def test_protection_and_disable_only_automatic_filter(self):
        x = windows()
        x[2] = style.MIN_SCALE*3.
        batch = tracks(len(x))
        with patch.object(style, 'set_preferences', return_value=({3}, {2})):
            with patch.object(style, 'sample_windows', side_effect=x):
                report = {}
                kept = style.select_tracks(batch, clips=[Clip(0., 90., 45)]*len(x),
                                           gains=np.ones(len(x)), report=report)
                self.assertEqual(report['tracks'][2]['reason'], 'protected')
                self.assertIn(2, kept)
            with patch.object(style, 'sample_windows') as extract:
                self.assertEqual(style.select_tracks(batch, style_filter=False), kept)
                extract.assert_not_called()
                self.assertNotIn(3, kept)

    def test_many_isolated_tracks_require_review(self):
        x = windows(12)
        x[0] = style.MIN_SCALE*3.
        x[1] = -x[0]
        x[2] = x[0]*np.array([1,-1,1,-1,1,-1,1,-1,1])
        report = {}
        with patch.object(style, 'sample_windows', side_effect=x):
            kept = style.select_tracks(tracks(len(x)), clips=[Clip(0., 90., 45)]*len(x),
                                       gains=np.ones(len(x)), report=report)
        self.assertTrue(report['ambiguous'])
        self.assertEqual(len(kept), len(x))
        self.assertEqual([r['reason'] for r in report['tracks'][:3]], ['review']*3)

    def test_feedback_uses_batch_and_recording_identity(self):
        sessions = json.loads(preferences.FEEDBACK.read_text())['sessions']
        session = next(s for s in sessions if s['baseline']=='playlist_v67')
        ids = session['set_recordings']
        fade = session['track_observations'][0]['pcm_sha256']
        batch = [SimpleNamespace(name='renamed', pcm_sha256=key) for key in ids]
        self.assertEqual(preferences.set_preferences(batch)[0], {ids.index(fade)})
        self.assertEqual(preferences.set_preferences([batch[ids.index(fade)], *tracks(34)])[0], set())
        a, b = (session['observations'][0][k] for k in ('from', 'to'))
        self.assertTrue(preferences.pair_rejected(a, b))
        self.assertIsNone(preferences.accepted_recipe(a, b, None, None, 0.))
        self.assertNotIn(b, {r['track'] for r in session['track_observations']})
        with preferences.preference_scope(False):
            self.assertEqual(preferences.set_preferences(batch), (set(), set()))
            self.assertFalse(preferences.pair_rejected(a, b))

    def test_only_explicit_acceptance_revokes_pair_veto(self):
        def feedback(issues, **extra):
            return {'observations': [{'from': 'A', 'to': 'B', 'issues': issues, **extra}]}
        sessions = [feedback(['pair_mismatch']), feedback(['entry_level'])]
        self.addCleanup(preferences.rejected_pairs.cache_clear)
        with patch.object(preferences.json, 'loads', return_value={'sessions': sessions}):
            preferences.rejected_pairs.cache_clear()
            self.assertTrue(preferences.pair_rejected('B', 'A'))
            sessions.append(feedback([], verdict='accepted'))
            preferences.rejected_pairs.cache_clear()
            self.assertFalse(preferences.pair_rejected('A', 'B'))


class TestCuratedReplay(TestCase):
    def test_original_window_retained_and_only_new_edge_replanned(self):
        batch = tracks(4)
        clips = [Clip(0., 90., 45)]*4
        saved = [dict(ramp_at=12.+i, t_exit=28., a_fade_sec=8., b_start=3., fade=4,
                      b_bar=2., b_delay_sec=2., tech='blend') for i in range(3)]
        meta = dict(clips=[dict(pcm_sha256=t.pcm_sha256) for t in batch],
                    transitions=[dict(tech='blend', a_window=[12.+i, 36.], b_window=[3., 9.])
                                 for i in range(3)])
        options = dict(order=[0, 2, 3], gains=[1.]*4, balances=[(0., 0.)]*4)
        with patch('autodj.render.plan_transition', return_value=dict(saved[0], ramp_at=11.)) as plan,                 patch('autodj.render.arrange_passages', side_effect=lambda a, c, p, g, b: p):
            got = timeline_plans(meta, saved, batch, clips, **options)
        plan.assert_called_once()
        self.assertEqual(plan.call_args.args[:2], (batch[0], batch[2]))
        self.assertEqual([p['ramp_at'] for p in got], [11., 14.])
        with patch.object(preferences, 'pair_rejected', return_value=True):
            with self.assertRaisesRegex(ValueError, '否决'):
                timeline_plans(meta, saved, batch, clips, **options)

    def test_rounding_follows_relocated_pair_only(self):
        sr = 1000
        pcm = np.arange(sr*8, dtype='int16').reshape(-1, 2)
        meta = {'duration': 4., 'transitions': [{'from': 'A', 'to': 'B', 'ramp_start': 2.}]}
        t = SimpleNamespace(ramp_start=1., crossfade_end=1.5, echo_tail_sec=0.,
                            from_track='A', to_track='B', accepted_recipe_reused=True,
                            vocal_entry={'mix_end_sec': 1.8})
        audio = (pcm[sr:].astype('float32')+1.)/32768.
        before = audio.copy()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'old.wav'
            sf.write(path, pcm, sr)
            self.assertEqual(preserve_rounding(audio, sr, [t], path, reference=meta), 1600)
            np.testing.assert_array_equal(audio[:sr], before[:sr])
            np.testing.assert_array_equal(audio[sr:1800], pcm[2*sr:2800]/32768.)
            np.testing.assert_array_equal(audio[1800:], before[1800:])
