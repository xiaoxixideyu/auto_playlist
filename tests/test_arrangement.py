"""尾句与第一句独立规划。对照包含错误录音、持续重鼓和原速主体不足。"""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import tempfile

import numpy as np
import soundfile as sf

from autodj import blend, dynamics, io, phrases, preferences
from autodj.arrangement import _candidate, _choose, arrange_passages
from autodj.clip import Clip
from autodj.handoff import rhythm_handoff
from autodj.render import _finalize_entries, plan_all, predict_duration, render
from test_invariants import mk_grid, mk_curves
from tools.check_vocal_phrases import validate_exit
from tools.replay_mix import preserve_rounding


def line(at, end):
    return dict(at=at, end=end, tail=.1, boundary='sentence')


def opening(at, end):
    return dict(at=at, end=end, lead=.1, boundary='sentence', text='A whole line.')


def track(key, sr=4000):
    c = mk_curves(40, 2.)
    c.beat_db = np.full(40, -16.)
    return SimpleNamespace(name=key, sr=sr, pcm_sha256=key, duration=80., curves=c,
                           grid=mk_grid(np.arange(41)*2.), audio=np.zeros((sr*80, 2), 'f'))


def anchor():
    return dict(t_exit=40., ramp_at=24., a_bar=2., b_bar=2., bars=8, fade=4,
                b_start=10., ratio=1., a_fade_sec=8., b_delay_sec=2.,
                tech='vocal_handoff', bpm_from=120., bpm_to=120.)


class PhrasePair(TestCase):
    def setUp(self):
        self.a, self.b = track('A'), track('B')
        self.clip = Clip(0., 80., 40)
        self.data = {'A': {'exits': [line(37., 39.7), line(40., 42.), line(42., 45.6)]},
                     'B': {'starts': [opening(14., 15.)]}}
        mock = patch('autodj.phrases.recording', side_effect=lambda t: self.data.get(t.name, {}))
        mock.start()
        self.addCleanup(mock.stop)
        self.p = phrases.protect_entry(self.a, self.b, self.clip, anchor())

    def test_last_full_line_with_space_for_release_and_one_beat(self):
        exit_row = phrases.select_exit(self.a, self.p)
        self.assertEqual(exit_row['phrase_end_sec'], 42.)
        for change in [dict(accepted_recipe_reused=True), dict(tech='phrase_drop'),
                       dict(vocal_effect='echo'), dict(vocal_entry=dict(evidence='instrumental'))]:
            self.assertIsNone(phrases.select_exit(self.a, {**self.p, **change}))
        self.assertIsNone(phrases.select_exit(self.a, self.p, dict(evidence='instrumental')))
        self.assertIsNone(phrases.select_exit(self.b, self.p))

    def test_invalid_boundaries_and_first_word_are_excluded(self):
        for change in [dict(tail=.001), dict(at=42.), dict(end=np.nan), dict(boundary='pause')]:
            self.assertFalse(phrases.complete_exit({**line(38., 42.), **change}))
        self.data['A']['exits'] = [line(36., 39.)]
        previous = dict(evidence='phrase_catalog', phrase_end_sec=37.)
        self.assertIsNone(phrases.select_exit(self.a, self.p, previous))

    def test_cue_must_match_source_end_and_next_vocal(self):
        g = phrases.select_exit(self.a, self.p)
        t = dict(self.p, a_window=[24., 48.], speed_pct=0., a_vocal_end_sec=2., vocal_exit=g)
        clip = dict(start=0., end=80., pcm_sha256='A')
        def check(**kw):
            with patch('tools.check_vocal_phrases.recording', return_value=self.data['A']):
                return list(validate_exit({**t, **kw}, clip, None))
        self.assertFalse(check())
        self.assertTrue(check(vocal_exit=dict(g, recording_sha256='other')))
        self.assertTrue(check(b_vocal_start_sec=2.55))
        self.assertTrue(check(a_vocal_end_sec=1.5))

    def test_actual_samples_across_ramp_and_fade_with_and_without_catalog(self):
        sr = self.a.sr
        self.a.audio.fill(.02)
        self.b.audio.fill(.05)
        def sliced(path, audio, rate, start, end):
            y = audio[int(start*rate):int(end*rate)]
            return {k: y.copy() if k == 'vocals' else np.zeros_like(y)
                    for k in ('vocals', 'drums', 'bass', 'other')}
        for end in (39.6, 39.95, 42.):
            self.data['A']['exits'] = [line(37., end)]
            with patch('autodj.render.slice_stems', side_effect=sliced), \
                 patch('autodj.render._normalize', side_effect=lambda y, *a: y), \
                 patch('autodj.render._match_gains', return_value=[1., 1.]), \
                 patch('autodj.render.vocal_lift', return_value=[(0., 0.)]*2), \
                 patch('autodj.dynamics.balance_regions'):
                def mix():
                    return render([self.a, self.b], [0,1], [self.clip]*2,
                                  [Path('a'), Path('b')], plans=[self.p])[0]
                y = mix()
                self.data['A']['exits'] = []
                original = mix()
            n = round(end*sr)
            np.testing.assert_allclose(y[n-100:n], .02, atol=1e-6)
            np.testing.assert_allclose(y[n+sr//10:45*sr], 0., atol=1e-6)
            np.testing.assert_allclose(y[46*sr:47*sr], .05, atol=1e-6)
            self.assertFalse(np.array_equal(y, original))
            self.assertLess(abs(np.diff(y[n-1:n+sr//10+1,0])).max(), .0001)

    def test_extension_keeps_first_phrase_and_duration(self):
        plans = arrange_passages([self.a, self.b], [self.clip]*2, [self.p], [0., 0.], [(0., 0.)]*2)
        q = plans[0]
        self.assertEqual(q['fade'], 6)
        self.assertEqual(q['vocal_entry'], self.p['vocal_entry'])
        self.assertEqual(rhythm_handoff(None, None, q, .5, 0., 0.), 4/6)
        with self.assertRaises(ValueError):
            rhythm_handoff(None, None, dict(q, rhythm_bars=6), .5, 0., 0.)
        def duration(p):
            return predict_duration([0,1], [self.clip]*2, [p], sr=self.a.sr)
        self.assertAlmostEqual(duration(q), duration(self.p))
        self.assertEqual(self.p['fade'], 4)

    def test_skip_bad_beat_and_protected_neighbors(self):
        def option(next_plan=None, **kw):
            return _candidate(self.a, self.b, self.clip, self.clip, {**self.p, **kw}, next_plan, 0., 0.)
        self.assertIsNotNone(option())
        self.assertIsNone(option(accepted_recipe_reused=True))
        self.assertIsNone(option(dict(ramp_at=60., accepted_recipe_reused=True)))
        self.assertIsNone(option(dict(ramp_at=20.)))
        self.assertIsNone(option(a_bar=4.))
        self.b.curves.beat_db[6] = -8.
        self.assertIsNone(option())
        self.b.curves.beat_db.fill(-16.)
        self.a.curves.beat_db[23] = -34.
        self.assertIsNone(option())

    def test_compare_neighboring_options_globally(self):
        choices = [(2., {}), (3., {}), (2., {}), None, (1., {})]
        self.assertEqual(_choose(choices), {0, 2, 4})
        choices[1] = (5., {})
        self.assertEqual(_choose(choices), {1, 4})


class LateDrums(TestCase):
    def setUp(self):
        self.a, self.b = track('A'), track('B')
        self.a.grid = mk_grid(np.arange(21)*4.)
        self.a.curves = mk_curves(20, 4.)
        self.a.curves.beat_db = np.full(20, -14.)
        self.clip = Clip(0., 80., 40)
        self.b.curves.beat_db[5:10] = -28.
        self.b.curves.drums_db[5:10] = -42
        self.b.curves.drums_db[10:12] = -15
        self.b.curves.bass_db[5:10] = -36
        self.rows = {'A': {'exits': [line(38., 41.)]}, 'B': {'starts': [opening(13., 15.)]}}
        mock = patch('autodj.phrases.recording', side_effect=lambda t: self.rows.get(t.name, {}))
        mock.start()
        self.addCleanup(mock.stop)
        base = dict(anchor(), a_bar=4., bars=4, tech='blend', b_delay_sec=0., bpm_from=60.)
        self.p = phrases.protect_entry(self.a, self.b, self.clip, base, play_until=60.)
        self.p['vocal_exit'] = phrases.select_exit(self.a, self.p)

    def candidate(self, **kw):
        return _candidate(self.a, self.b, self.clip, self.clip, {**self.p, **kw},
                          dict(ramp_at=60., accepted_recipe_reused=True), 0., 0.)

    def vocal_feedback(self):
        self.rows['A']['exits'].extend([line(41.2, 45.), line(45.2, 47.1)])
        self.rows['B']['starts'].append(opening(20.5, 23.))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        feedback = Path(temp.name)/'feedback.json'
        row = {'from': 'A', 'to': 'B', 'pcm_sha256': ['A', 'B'], 'keep': ['backing'],
               't_exit': 40., 'b_start': 10., 'issues': ['vocal_cadence_drop']}
        feedback.write_text(json.dumps({'sessions': [{'observations': [row]}]}))
        mock = patch.object(preferences, 'FEEDBACK', feedback)
        mock.start()
        self.addCleanup(mock.stop)
        self.addCleanup(preferences.rejected_pairs.cache_clear)
        preferences.rejected_pairs.cache_clear()
        return self.candidate()[1]

    def test_cadence_feedback_only_changes_paired_vocals_after_arranging(self):
        original = self.vocal_feedback()
        tracks, clips = [self.a, self.b], [self.clip]*2
        def plan(p):
            return plan_all(tracks, [0, 1], clips, [0., 0.], retained={(0, 1): p})[0]
        q = plan(self.p)
        self.assertEqual(q['vocal_exit']['phrase_end_sec'], 47.1)
        self.assertEqual(q['vocal_entry']['source_sec'], 20.5)
        self.assertEqual(q['vocal_extension_from'], original['vocal_exit'])
        self.assertEqual(plan(q), q)
        self.assertEqual(_finalize_entries(tracks, clips, [q]), [q])
        with preferences.preference_scope(False):
            base = plan(self.p)
            self.assertEqual(base, plan(q))
            self.assertEqual(base['vocal_entry']['source_sec'], 13.)
            self.assertEqual(base['vocal_exit']['phrase_end_sec'], 41.)
        self.assertEqual({k for k in q.keys() | base.keys() if q.get(k) != base.get(k)},
                         {'vocal_extension_from', 'vocal_exit', 'vocal_entry', 'b_vocal_start_sec'})

    def test_skip_unrelated_recording_window_approval_or_missing_complete_lines(self):
        p = self.vocal_feedback()
        def space(**changes):
            return phrases.space_vocals(self.a, self.b, self.clip, {**p, **changes})
        for change in [dict(t_exit=40.2), dict(b_start=9.), dict(accepted_recipe_reused=True),
                       dict(vocal_effect='echo'), dict(vocal_entry=dict(p['vocal_entry'], play_until_sec=22.))]:
            self.assertEqual(space(**change), {**p, **change})
        with patch.object(self.a, 'pcm_sha256', 'other'):
            self.assertEqual(space(), p)
        self.rows['A']['exits'].pop()  # 前一个句尾会留出超过两小节的空白
        self.assertEqual(space(), p)
        self.rows['A']['exits'].append(line(45.2, 47.1))
        self.rows['B']['starts'][-1]['boundary'] = 'word'
        self.assertEqual(space(), p)
        self.rows['B']['starts'][-1] = opening(21.5, 23.)
        self.assertEqual(space(), p)
        self.rows['B']['starts'][-1] = opening(20.5, 23.)
        data = json.loads(preferences.FEEDBACK.read_text())
        data['sessions'][0]['observations'].append({'from':'A', 'to':'B', 'verdict':'accepted', 'issues':[]})
        preferences.FEEDBACK.write_text(json.dumps(data))
        self.assertEqual(space(), p)

    def test_extra_verse_and_backing_in_rendered_samples(self):
        p = self.vocal_feedback()
        q = phrases.space_vocals(self.a, self.b, self.clip, p)
        sr = self.a.sr
        # 左声道只放人声，右声道只放伴奏。B 在首字上有一个短脉冲。
        self.a.audio[:, 0] = .02
        self.b.audio[:, 0] = .04
        self.b.audio[round(20.5*sr), 0] = .13
        self.a.audio[:, 1] = self.b.audio[:, 1] = .04*np.sin(2*np.pi*220*np.arange(80*sr)/sr)
        def sliced(path, audio, rate, start, stop):
            y = audio[int(start*rate):int(stop*rate)]
            return dict(vocals=y*[1, 0], drums=y*[0, 1], other=y*0, bass=y*0)
        def mix(v):
            return render([self.a, self.b], [0,1], [self.clip]*2, [Path('a'), Path('b')], plans=[v])[0]
        with patch('autodj.render.slice_stems', side_effect=sliced), \
             patch('autodj.render._normalize', side_effect=lambda y, *a: y), \
             patch('autodj.render._match_gains', return_value=[1., 1.]), \
             patch('autodj.render.vocal_lift', return_value=[(0., 0.)]*2), \
             patch('autodj.dynamics.balance_regions'):
            old, new = mix(p), mix(q)
        np.testing.assert_array_equal(old[:, 1], new[:, 1])
        np.testing.assert_allclose(new[40*sr:47*sr, 0], .02, atol=1e-6)
        np.testing.assert_array_equal(new[round(47.2*sr):round(50.4*sr), 0], 0.)
        self.assertAlmostEqual(new[round(50.5*sr), 0], .13, places=6)
        np.testing.assert_array_equal(old[round(50.5*sr):], new[round(50.5*sr):])

    def test_six_fast_bars_are_three_slow_bars(self):
        q = self.candidate()[1]
        self.assertEqual((q['body_bars'], q['rhythm_bars'], q['fade']), (4, 5, 6))
        self.assertAlmostEqual(q['a_fade_sec'], 3*q['a_bar'])
        self.assertEqual(q['vocal_entry'], self.p['vocal_entry'])
        self.assertEqual(q['vocal_exit'], self.p['vocal_exit'])
        self.assertIsNone(self.candidate(accepted_recipe_reused=True))
        self.assertIsNone(self.candidate(vocal_exit=None))
        self.assertIsNone(self.candidate(b_delay_sec=.5))
        self.a.curves.beat_db[12] = -35.
        self.assertIsNone(self.candidate())

    def test_ignore_isolated_kick_or_early_bass(self):
        self.b.curves.drums_db[11] = -43
        self.assertIsNone(self.candidate())
        self.b.curves.drums_db[11] = -15
        self.b.curves.bass_db[8] = -12
        self.assertIsNone(self.candidate())

    def test_first_kick_on_downbeat_survives_without_two_basses(self):
        q = self.candidate()[1]
        sr = self.a.sr
        audio = np.zeros((12*sr, 2))
        sb = dict(drums=audio)
        self.assertAlmostEqual(blend.late_beat_center(sb, sr, q, 5/6), 5/6)
        audio[10*sr:10*sr+sr//4] = .4
        pivot = blend.late_beat_center(sb, sr, q, 5/6)
        self.assertAlmostEqual(pivot*6, 4.75)
        e = blend.envelopes(len(audio), rhythm_swap=pivot, body_end=4/6)
        self.assertEqual(e['b_bass'][10*sr], 1.)
        self.assertEqual(e['a_bass'][10*sr], 0.)
        np.testing.assert_allclose(e['a_bass']**2 + e['b_bass']**2, 1.)
        self.assertEqual(e['a_bass'][8*sr], 1.)
        for delay in (0., 2.):
            old = blend.envelopes(8*sr, b_delay=delay/8.)
            new = blend.envelopes(len(audio), rhythm_swap=pivot, body_end=4/6, b_delay=delay/12.)
            for key in ('a_inst', 'b_inst'):
                np.testing.assert_allclose(old[key], new[key][:8*sr], atol=1e-12)

    def test_actual_gain_history_and_following_ramp_match(self):
        sr = self.a.sr
        self.a.audio.fill(.02)
        self.b.audio.fill(.04)
        self.b.curves.rms_db[9:15] -= 1.5
        third = track('C')
        follow = dict(anchor(), ramp_at=60., t_exit=68., bars=4, accepted_recipe_reused=True)
        def sliced(path, audio, rate, start, end):
            y = audio[int(start*rate):int(end*rate)]
            return {k: y.copy() if k == 'drums' else np.zeros_like(y)
                    for k in ('vocals', 'drums', 'bass', 'other')}
        def mix(plan):
            return render([self.a, self.b, third], [0, 1, 2], [self.clip]*3,
                          [Path(s) for s in 'abc'], plans=[plan, follow], preserve_accepted=False)
        with patch('autodj.render.slice_stems', side_effect=sliced), \
             patch('autodj.render._normalize', side_effect=lambda y, *a: y), \
             patch('autodj.render._match_gains', return_value=[1.]*3), \
             patch('autodj.render.vocal_lift', return_value=[(0., 0.)]*3), \
             patch('autodj.dynamics.balance_regions'):
            y, old = mix(self.p)
            z, new = mix(self.candidate()[1])
        self.assertNotEqual(old[0].corr_db, 0.)
        self.assertEqual(old[0].corr_db, new[0].corr_db)
        self.assertEqual(len(y), len(z))
        self.assertEqual(old[1].ramp_start, new[1].ramp_start)
        self.assertEqual(new[0].crossfade_end, 52.)
        np.testing.assert_array_equal(y[52*sr:], z[52*sr:])
        self.assertLess(abs(z[52*sr, 0]-z[52*sr-1, 0]), 1e-5)

    def test_light_percussion_keeps_its_place_during_bass_release(self):
        n = 32000
        sb = dict(drums=np.full((24000, 2), .04), bass=np.zeros((24000, 2)))
        p = dict(anchor(), hybrid_low=True)
        self.assertEqual(blend.bass_handoff(sb, 4000, p, .75, 0.), .75)
        low = blend.bass_handoff(sb, 4000, p, .75, -5.)
        self.assertEqual(low, .875)
        sb['bass'].fill(.25)
        self.assertEqual(blend.bass_handoff(sb, 4000, p, .75, -5.), .75)
        base = blend.envelopes(n, rhythm_swap=.75)
        env = blend.envelopes(n, rhythm_swap=.75, low_swap=low)
        for k in ('a_drums', 'b_drums', 'a_vocal', 'b_vocal', 'a_inst', 'b_inst'):
            np.testing.assert_array_equal(base[k], env[k])
        self.assertEqual(env['a_bass'][3*n//4], 1.)
        self.assertLess(env['a_bass'][-1], .001)


class Dynamics(TestCase):
    def test_compressed_timeline_matches_source_with_partial_final_frame(self):
        import shutil
        if not shutil.which('ffmpeg'):
            self.skipTest('需要 FFmpeg')
        with tempfile.TemporaryDirectory() as d:
            sr = 44100
            y = np.zeros((2*sr+395, 2), dtype='float32')
            y[1000] = y[-1200] = .6
            flac, mp3 = io.write_compressed(Path(d)/'take.wav', y, sr)
            for path in (flac, mp3):
                decoded, rate = sf.read(path, dtype='float32')
                self.assertEqual(rate, sr)
                self.assertEqual(len(decoded), len(y))
                self.assertEqual(np.argmax(np.abs(decoded[:sr, 0])), 1000)
                self.assertEqual(np.argmax(np.abs(decoded[-sr:, 0])), sr-1200)

    def test_only_sustained_growth_in_both_measures(self):
        pre = (-20., -22.)
        rows = [(-22., -20.), (-21., -19.), (-16., -16.)]
        self.assertEqual(dynamics.late_trim(pre, rows), -2.)
        self.assertEqual(dynamics.late_trim(pre, rows[:2]), 0.)
        self.assertEqual(dynamics.late_trim(pre, rows[:2]+[(-16., -21.)]), 0.)
        self.assertEqual(dynamics.late_trim(pre, rows[:2]+[(-22., -16.)]), 0.)

    def test_old_bass_surges_only_after_a_real_rest(self):
        sr = 4000
        tone = np.tile(np.sin(2*np.pi*60*np.arange(sr*8)/sr)[:,None], (1,2))*.3
        def stems(x):
            return dict(bass=x, drums=x*0., other=x*0.)
        p = dict(anchor(), hybrid_low=True, b_vocal_start_sec=3.,
                 vocal_entry=dict(evidence='phrase_catalog', phrase_end_sec=11.))
        ramp = tone.copy()
        self.assertEqual(blend.downbeat_bass_trim(ramp, stems(tone), sr, p, 1.), 0.)
        ramp[-2*sr:] = 0.
        # 有休止但前四秒峰值相同，不能把正常重拍压掉。
        self.assertEqual(blend.downbeat_bass_trim(ramp, stems(tone), sr, p, 1.), 0.)
        ramp *= .5
        self.assertLess(blend.downbeat_bass_trim(ramp, stems(tone), sr, p, 1.), 0.)
        self.assertEqual(blend.downbeat_bass_trim(ramp, stems(tone), sr, dict(p, accepted_recipe_reused=True), 1.), 0.)
        self.assertEqual(blend.bass_release(stems(tone), stems(tone), sr, p, 1., .75), 0.)
        self.assertLess(blend.bass_release(stems(tone), stems(tone*.1), sr, p, 1., .75), 0.)

    def test_rounding_is_bounded_and_only_for_approved_audio(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'old.wav'
            sr = 1000
            ref = np.zeros((sr*4, 2), dtype='int16')
            sf.write(path, ref, sr)
            t = SimpleNamespace(ramp_start=1., crossfade_end=2., echo_tail_sec=0.,
                                vocal_entry=dict(mix_end_sec=2.5), accepted_recipe_reused=True)
            y = np.full_like(ref, 1/32768., dtype='float32')
            self.assertEqual(preserve_rounding(y, sr, [t], path), 3000)
            self.assertEqual(y[2400,0], 0.)
            self.assertNotEqual(y[3000,0], 0.)
            y[1600,1] = .1
            with self.assertRaises(ValueError):
                preserve_rounding(y, sr, [t], path)
