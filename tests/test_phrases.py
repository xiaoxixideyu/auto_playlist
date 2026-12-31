"""完整歌词句段才允许开启 B 人声。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj.clip import Clip, earlier_phrase_clip
from autodj.phrases import (complete_phrase, phrase_catalog_scope, preview_window,
                            protect_entry, recording)
from autodj.render import (_align_phrase_entry, _entry_drop, _finalize_entries,
                           _recover_entries, render)
from test_invariants import mk_curves, mk_grid
from tools.check_vocal_phrases import validate_entry


def plan():
    return {
        'b_start': 10., 'b_bar': 2., 'fade': 4, 'b_delay_sec': 3.,
        't_exit': 40., 'a_fade_sec': 8., 'ratio': 1., 'tech': 'bass_swap',
    }


class TestCompletePhrases(TestCase):
    def setUp(self):
        self.track = SimpleNamespace(sr=44100, pcm_sha256='recording-hash')
        self.clip = Clip(0., 60., 20)
        self.catalog = {
            'starts': [
                {'at': 10., 'end': 14., 'lead': .1, 'boundary': 'sentence',
                 'text': 'A complete first phrase.'},
                {'at': 12., 'end': 13., 'lead': .1, 'boundary': 'sentence',
                 'text': 'A shorter complete next phrase.'},
            ]
        }

    def test_entry_uses_a_whole_phrase_and_records_its_playback_limit(self):
        with patch('autodj.phrases.recording', return_value=self.catalog):
            result = protect_entry(None, self.track, self.clip, plan(),
                                   play_until=15.)
        entry = result['vocal_entry']
        self.assertEqual(entry['evidence'], 'phrase_catalog')
        self.assertEqual(entry['phrase_start_sec'], 10.)
        self.assertEqual(entry['phrase_end_sec'], 14.)
        self.assertEqual(entry['play_until_sec'], 15.)
        self.assertFalse(result['entry_uncertain'])

    def test_rejects_a_phrase_cut_by_next_ramp_and_selects_next_whole_phrase(self):
        with patch('autodj.phrases.recording', return_value=self.catalog):
            result = protect_entry(None, self.track, self.clip, plan(),
                                   play_until=13.5)
        self.assertEqual(result['vocal_entry']['phrase_start_sec'], 12.)
        self.assertEqual(result['vocal_entry']['phrase_end_sec'], 13.)

    def test_missing_end_or_text_never_falls_back_to_an_acoustic_onset(self):
        legacy = {'starts': [{'at': 10., 'lead': .1}]}
        with patch('autodj.phrases.recording', return_value=legacy):
            result = protect_entry(None, self.track, self.clip, plan(),
                                   play_until=15.)
        self.assertEqual(result['vocal_entry'], {'evidence': 'instrumental'})
        self.assertTrue(result['entry_uncertain'])
        self.assertIsNone(result['b_vocal_start_sec'])

    def test_non_sentence_or_malformed_metadata_is_rejected(self):
        for changes in ({'boundary': 'word'}, {'text': ' '}, {'end': 10.},
                        {'lead': 0.}, {'at': float('nan')}, {'end': float('inf')}):
            self.assertFalse(complete_phrase({**self.catalog['starts'][0], **changes}))

    def test_mismatched_recording_and_sample_rate_never_open(self):
        data = {'sample_rate': 44100, 'recordings': {'recording-hash': self.catalog}}
        with patch('autodj.phrases._catalog', return_value=data):
            self.assertEqual(recording(self.track), self.catalog)
            for sr, sha in ((44100, 'same-name-different-take'), (48000, 'recording-hash')):
                other = SimpleNamespace(sr=sr, pcm_sha256=sha)
                self.assertTrue(protect_entry(None, other, self.clip, plan())['entry_uncertain'])

    def test_external_catalog_is_isolated_and_restored_after_failure(self):
        default = {'sample_rate': 44100, 'recordings': {'old': self.catalog}}
        old = SimpleNamespace(sr=44100, pcm_sha256='old')
        with TemporaryDirectory() as tmp, patch('autodj.phrases._catalog', return_value=default):
            path = Path(tmp) / 'phrases.json'
            path.write_text(json.dumps({'sample_rate': 44100,
                                        'recordings': {'recording-hash': self.catalog}}))
            with self.assertRaisesRegex(RuntimeError, 'abort'), phrase_catalog_scope(path):
                self.assertFalse(recording(old))
                self.assertFalse(protect_entry(None, self.track, self.clip, plan())['entry_uncertain'])
                self.assertFalse(recording(SimpleNamespace(sr=48000, pcm_sha256='recording-hash')))
                raise RuntimeError('abort')
            self.assertEqual(recording(old), self.catalog)
            self.assertFalse(recording(self.track))

    def test_invalid_external_catalog_does_not_fall_back(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'invalid.json'
            path.write_text('{"sample_rate":44100,"recordings":[]}')
            with self.assertRaises(ValueError), phrase_catalog_scope(path):
                self.fail('invalid catalog accepted')

    def test_pickup_can_precede_clip_if_sentence_spans_downbeat(self):
        clip = Clip(10., 60., 25)
        row = self.catalog['starts'][0]
        self.catalog['starts'] = [dict(row, at=8., end=9.), dict(row, at=9.)]
        with patch('autodj.phrases.recording', return_value=self.catalog):
            p = protect_entry(None, self.track, clip, plan())
        self.assertEqual(p['vocal_entry']['phrase_start_sec'], 9.)
        self.assertAlmostEqual(p['b_vocal_pickup_sec'], 1.1)
        self.assertEqual(p['b_start'], 10.)

    def test_recheck_uses_next_ramp_and_original_recipe_even_if_repeated(self):
        a = dict(plan(), accepted_recipe_reused=True, b_vocal_pickup_sec=1.)
        b = dict(plan(), ramp_at=13.5)
        with patch('autodj.phrases.recording', return_value=self.catalog):
            def finish(ps):
                return _finalize_entries([self.track]*3, [self.clip]*3, ps)
            first = finish([a, b])
            self.assertEqual(first[0]['vocal_entry']['phrase_start_sec'], 12.)
            self.assertTrue(first[0]['vocal_entry']['recipe_adjusted'])
            self.assertEqual(first, finish(first))
            muted = finish([first[0], dict(b, ramp_at=12.99)])[0]
            self.assertTrue(muted['entry_uncertain'])
            self.assertEqual(muted['b_vocal_pickup_sec'], 0.)
            self.assertIsNone(muted['b_vocal_start_sec'])

    def test_preview_requires_text_and_complete_boundaries(self):
        row = dict(self.catalog['starts'][0], at=11., end=12.)
        with patch('autodj.phrases.recording', return_value={
            'previews': [
                [10., 12.],
                dict(row, at=10.5), dict(row, at=10.7, tail=.05), dict(row, tail=.1),
            ]
        }):
            self.assertEqual(preview_window(self.track, 10., 13.), (10.9, 12.1))
            self.assertIsNone(preview_window(self.track, 10., 12.09))
            self.assertIsNone(preview_window(self.track, 10.91, 13.))

    def test_late_phrase_can_open_after_crossfade_if_it_finishes_before_next_ramp(self):
        p = plan()
        p['a_vocal_end_sec'] = 13.
        catalog = {'starts': [{'at': 25., 'end': 29., 'lead': .1, 'boundary': 'sentence',
                               'text': 'A complete later phrase.'}]}
        with patch('autodj.phrases.recording', return_value=catalog):
            result = protect_entry(None, self.track, self.clip, p,
                                   play_until=30.)
        self.assertEqual(result['vocal_entry']['phrase_start_sec'], 25.)
        self.assertEqual(result['vocal_entry']['phrase_end_sec'], 29.)
        self.assertGreater(result['b_vocal_start_sec'], p['fade'] * p['b_bar'])

    def test_late_lyric_moves_beat_only_when_tempo_and_exit_allow(self):
        b = self.track
        b.curves, b.grid = mk_curves(40, 2.), mk_grid(np.arange(41)*2.)
        a = SimpleNamespace(curves=mk_curves(40, 2.), grid=b.grid)
        row = dict(self.catalog['starts'][0], at=23., end=27.)
        def align(end):
            return _align_phrase_entry(a, b, Clip(0., end, 40), plan(),
                                       0., 0., (0., 0.), (0., 0.))
        with patch('autodj.phrases.recording', return_value={'starts': [row]}), \
             patch('autodj.render.recording', return_value={'starts': [row]}):
            result = align(80.)
            self.assertGreater(result['b_start'], 10.)
            self.assertLess(result['b_vocal_start_sec'], 8.)
            self.assertEqual(result['vocal_entry']['source_sec'], 23.)
            self.assertEqual(align(50.)['b_start'], 10.)
            with patch.object(b.grid, 'tempo_stable', return_value=False):
                self.assertEqual(align(80.)['b_start'], 10.)


class TestMissedEntry(TestCase):
    def setUp(self):
        self.a, self.b = [SimpleNamespace(
            name=key, source_path=Path(key), sr=100, pcm_sha256=key,
            grid=mk_grid(np.arange(61)*2.), curves=mk_curves(60, 2.),
            audio=np.full((12000, 2), .1, dtype='f'), levels=None,
        ) for key in 'AB']
        self.b.curves.percentile[10:18] = .8
        self.row = dict(at=20.06, end=23., lead=.1, text='Test phrase.', boundary='sentence')
        self.clips = [Clip(0., 64., 32), Clip(40., 96., 28)]
        self.bal = [(0., 0.)]*2
        self.p = dict(plan(), b_start=40., b_delay_sec=2., ramp_at=24., bars=8, a_bar=2.,
                      vocal_entry={'evidence': 'instrumental'})
        self.enterContext(patch('autodj.phrases._catalog', return_value={
            'sample_rate': 100, 'recordings': {'B': {'starts': [self.row]}}}))

    def test_rewind_respects_clip_beat_and_recipe(self):
        def align(start=0., allow_earlier=True, **options):
            return _align_phrase_entry(self.a, self.b, Clip(start, 96., 48),
                                       dict(self.p, **options), 0., 0., *self.bal,
                                       allow_earlier=allow_earlier)
        self.assertTrue(align(allow_earlier=False)['entry_uncertain'])
        restored = align()
        self.assertIn(restored['b_start'], self.b.grid.bars)
        self.assertLess(restored['b_start'], self.p['b_start'])
        self.assertEqual(restored['vocal_entry']['source_sec'], self.row['at'])
        self.assertEqual(restored['t_exit'], self.p['t_exit'])
        self.assertTrue(align(24.)['entry_uncertain'])
        self.assertTrue(align(accepted_recipe_reused=True)['entry_uncertain'])
        self.b.curves.drums_db[:] = -45.
        self.assertTrue(align()['entry_uncertain'])

    def test_shift_keeps_lead_bar_count_and_hot_window(self):
        def earlier():
            return earlier_phrase_clip(self.b, self.clips[1], [self.row])
        # 起音在 20.06 秒，必须给 19.96 秒的字头留出位置。
        self.assertEqual(earlier(), Clip(18., 74., 28))
        with patch.object(self.b.grid, 'tempo_stable', return_value=False):
            self.assertIsNone(earlier())
        self.b.curves.percentile[:] = .1
        self.assertIsNone(earlier())

    def test_drop_measures_the_audible_stem_after_delay_and_gains(self):
        # 原混完全平坦。交接在源 46 秒结束，拿掉人声后，前 7 秒只剩 1/10 电平。
        voice = np.zeros_like(self.b.audio)
        voice[4600:5300] = .09
        def read(path, audio, sr, start, end):
            return voice[round(start*sr):round(end*sr)]
        def drop(plans):
            return _entry_drop([self.a, self.b], self.clips, plans, [1., 4.],
                               [(0., 0.), (3., -2.)], 0)
        with (patch('autodj.render.has_stems', return_value=True),
              patch('autodj.render.slice_vocals', side_effect=read)):
            self.assertAlmostEqual(drop([self.p]), 19., places=4)
            self.assertIsNone(drop([self.p, {'ramp_at': 57.9}]))
            self.assertAlmostEqual(drop([dict(self.p, b_delay_sec=0.)]), -1., places=4)

    def test_retry_ignores_healthy_beds_and_rejects_incomplete_or_failed_replans(self):
        def retry():
            return _recover_entries([self.b, self.a], [1, 0], list(reversed(self.clips)),
                                    [self.p], [0., 0.], self.bal, 90.)
        with (patch('autodj.render._entry_drop', return_value=1.) as drop,
              patch('autodj.render._match_gains', return_value=[1., 1.]) as gains,
              patch('autodj.render.plan_all', return_value=[self.p]) as replan):
            self.assertIs(retry()[0][0], self.clips[1])
            gains.assert_not_called()
            drop.return_value = 15.
            self.assertIs(retry()[0][0], self.clips[1])
            self.assertEqual(gains.call_args.args[1][1], Clip(18., 74., 28))
            replan.side_effect = ValueError('unstable')
            self.assertIs(retry()[0][0], self.clips[1])
            self.p['accepted_recipe_reused'] = True
            self.assertIs(retry()[0][0], self.clips[1])
            self.assertEqual(replan.call_count, 2)

    def test_shift_cannot_change_the_gain_of_an_unrelated_accepted_pair(self):
        fixed = dict(self.p, accepted_recipe_reused=True,
                     vocal_entry={'evidence': 'phrase_catalog'})
        tracks = [self.a, self.b, self.a, self.b]
        clips = self.clips * 2
        plans = [self.p, dict(fixed, accepted_recipe_reused=False), fixed]
        with (patch('autodj.render._entry_drop', return_value=18.),
              patch('autodj.render._match_gains', return_value=[1., 1., 1., .99]),
              patch('autodj.render.plan_all') as replan):
            result = _recover_entries(tracks, list(range(4)), clips, plans,
                                      [0.]*4, self.bal * 2, 180.)
        self.assertIs(result[0], clips)
        self.assertIs(result[1], plans)
        replan.assert_not_called()

    def test_rewind_only_after_duration_search_and_within_budget(self):
        self.clips[1] = Clip(0., 96., 48)
        restored = _align_phrase_entry(self.a, self.b, self.clips[1], self.p,
                                       0., 0., *self.bal, allow_earlier=True)
        def retry(target):
            return _recover_entries([self.a, self.b], [0, 1], self.clips,
                                    [self.p], [0., 0.], self.bal, target)
        with (patch('autodj.render._match_gains', return_value=[1., 1.]),
              patch('autodj.render.plan_all', return_value=[restored])):
            # 原方案 98 秒，找回句首多播约 22 秒。不能破坏已达到的时长目标。
            self.assertIs(retry(98.)[1][0], self.p)
            clips, plans = retry(120.)
            self.assertEqual(clips, self.clips)
            self.assertEqual(plans[0]['vocal_entry']['source_sec'], self.row['at'])


class TestRenderedPhrase(TestCase):
    """用独立的人声脉冲和全静音对照，直接检查渲染样本。"""
    sr = 4000

    def mix(self, onset, end, *, first_beat=10., delay=2., tech='vocal_handoff',
            exit_time=40., **options):
        sr = self.sr
        tracks = [SimpleNamespace(name=name, audio=np.zeros((80*sr, 2), np.float32),
                                  sr=sr, pcm_sha256=name, loudness=-20.,
                                  grid=mk_grid(np.arange(41)*2.), curves=mk_curves(40, 2.))
                  for name in 'ABC']
        for tr in tracks:
            tr.curves.frame_t = np.arange(0., 80., .02)
            tr.curves.frame_vocal = np.full(len(tr.curves.frame_t), -60.)
        b = tracks[1]
        b.audio.fill(.02)  # 前一句残留和退场时的主唱都可被检出
        b.audio[int(round(onset*sr))] = .16
        row = {'at': onset, 'end': end, 'lead': .1, 'text': 'This is a sentence.',
               'boundary': 'sentence'}
        def sliced(path, audio, rate, start, stop):
            y = audio[int(start*rate):int(stop*rate)]
            return {k: y.copy() if k == 'vocals' else np.zeros_like(y)
                    for k in ('vocals', 'bass', 'drums', 'other')}
        p = dict(plan(), b_start=first_beat, b_delay_sec=delay, tech=tech,
                 t_exit=exit_time, ramp_at=exit_time-16., bars=8, a_bar=2., bpm_from=120., bpm_to=120.,
                 b_vocal_pickup_sec=1.5, b_vocal_start_sec=.5)
        with patch('autodj.render.slice_stems', side_effect=sliced), \
             patch('autodj.render._normalize', side_effect=lambda y, *args: y), \
             patch('autodj.render._match_gains', return_value=[1.]*3), \
             patch('autodj.render.vocal_lift', return_value=[(0., 0.)]*3), \
             patch('autodj.phrases.recording', side_effect=lambda tr: {
                 'starts': [row], 'previews': [dict(row, at=20., end=22., tail=.1)]
             } if tr is b else {}):
            return render(tracks, [0, 1, 2], [Clip(0., 80., 40)]*3, list(map(Path, 'ABC')),
                          plans=[p, dict(p, tech='blend', b_start=0., b_delay_sec=0.)], **options)

    def test_default_render_never_inserts_a_later_sentence_in_the_solo(self):
        # A 静音，B 只有主唱。旧版能在第 8 秒左右放下 20–22 秒的预告。
        audio, transitions = self.mix(9., 12., exit_time=48.)
        t = transitions[0]
        self.assertEqual(t.tease_at, 0.)
        self.assertIsNone(t.tease_window)
        self.assertEqual(t.vocal_entry['mix_sec'], 49.)
        np.testing.assert_array_equal(audio[:48*self.sr], 0.)
        self.assertAlmostEqual(audio[49*self.sr, 0], .16, places=6)
        # 旧预告对应的原曲内容仍应在 B 自己的时间轴上正常播放。
        np.testing.assert_allclose(audio[60*self.sr:62*self.sr], .02, atol=1e-6)

    def test_obsolete_tease_argument_cannot_reinsert_audio(self):
        normal, marks = self.mix(9., 12., exit_time=48.)
        legacy, old_marks = self.mix(9., 12., exit_time=48., tease=True)
        np.testing.assert_array_equal(legacy, normal)
        self.assertEqual(marks, old_marks)

    def test_first_syllable_is_whole_before_beat_across_seam_and_in_tail(self):
        for onset in (9., 15.95, 16.04, 19.):
            with self.subTest(onset=onset):
                audio, transitions = self.mix(onset, onset + 2.)
                i = round((42. + onset - 10.) * self.sr)
                self.assertAlmostEqual(transitions[0].vocal_entry['mix_sec'], i / self.sr)
                self.assertAlmostEqual(transitions[0].vocal_entry['mix_end_sec'], i / self.sr + 2.)
                np.testing.assert_allclose(audio[:i - self.sr//10], 0., atol=1e-7)
                np.testing.assert_allclose(audio[i], .16, atol=1e-6)
                np.testing.assert_allclose(audio[i+1:i+2*self.sr], .02, atol=1e-6)

    def test_early_pickup_before_short_drop_is_not_lost(self):
        audio, transitions = self.mix(9.95, 12., delay=0., tech='phrase_drop')
        self.assertLess(transitions[0].b_vocal_start_sec, 0.)
        np.testing.assert_allclose(audio[round(39.95*self.sr)], .16, atol=1e-6)

    def test_no_safe_sentence_stays_muted_through_next_exit(self):
        audio, transitions = self.mix(22., 24.5)
        self.assertTrue(transitions[0].entry_uncertain)
        self.assertEqual(transitions[0].b_vocal_pickup_sec, 0.)
        np.testing.assert_allclose(audio, 0., atol=1e-7)


class TestCueControls(TestCase):
    def setUp(self):
        self.row = dict(at=10., end=14., lead=.1, text='This is a sentence.', boundary='sentence')
        self.entry = dict(evidence='phrase_catalog', source_sec=10., recording_sha256='B',
                          phrase_start_sec=10., phrase_end_sec=14., phrase_text=self.row['text'],
                          play_until_sec=30., rise_sec=.08, mix_sec=43., mix_end_sec=47.)
        self.t = dict(vocal_entry=self.entry, at=40., crossfade_end=48., b_window=[10., 15.],
                      entry_uncertain=False, b_vocal_start_sec=2.9, b_vocal_pickup_sec=.1,
                      b_delay_sec=3., ramp_start=24., tease_at=5., tease_window=[19.9, 22.1],
                      bpm_from=120., bpm_to=120.)
        self.next = dict(ramp_start=63., a_window=[30., 50.])

    def errors(self, following=None, **changes):
        rows = {'starts': [self.row], 'previews': [dict(self.row, at=20., end=22., tail=.1)]}
        with patch('autodj.phrases._catalog', return_value={'sample_rate': 44100,
                                                           'recordings': {'B': rows}}):
            return list(validate_entry({**self.t, **changes}, dict(end=60., pcm_sha256='B'),
                                       following or self.next, 130.))

    def test_late_gate_wrong_source_and_bad_timestamps_are_detected(self):
        self.assertEqual(self.errors(), [])
        for changes in (dict(recording_sha256='C'), dict(mix_sec=43.3),
                        dict(mix_end_sec=46.99), dict(rise_sec=.11)):
            self.assertTrue(self.errors(vocal_entry={**self.entry, **changes}))
        self.assertTrue(self.errors(b_vocal_start_sec=3.))
        self.assertTrue(self.errors(b_vocal_pickup_sec=.05))

    def test_even_consistent_self_report_cannot_override_real_ramp(self):
        self.assertTrue(self.errors(following=dict(self.next, ramp_start=46.)))
        self.assertTrue(self.errors(following=dict(self.next, a_window=[13., 50.])))

    def test_preview_cannot_lose_first_word_or_tail(self):
        self.assertTrue(self.errors(tease_window=[20.1, 22.1]))
        self.assertTrue(self.errors(tease_window=[19.9, 21.99]))
        self.assertTrue(self.errors(tease_at=22.))


if __name__ == '__main__':
    import unittest
    unittest.main()
