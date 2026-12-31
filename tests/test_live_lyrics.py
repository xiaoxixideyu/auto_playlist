"""句意、声学起止、实际混音三层独立回归。文本对照用普通对话。"""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj.analyze.asr_phrases import refine_asr_segments
from autodj.analyze.sentences import Span, sentence_spans, standalone
from autodj.clip import Clip
from autodj.live import renderer
from autodj.live.lyrics import phrase_pair, safe_levels
from autodj.live.renderer import render_first_deck, render_handoff_segment
from autodj.phrases import asr_phrase_scope, recording, select_exit, vocal_gain
from test_live_engine import _synth_live_track
from tools.check_asr_boundaries import matches


COMPLETE = (
    '我到了以后给你打电话', '下周我们再见', '明天不用等我了', '窗户已经关好了',
    '这件事我来处理', '她說明天就會回來', '你找到钥匙了吗', '如果下雨，我们就在家等',
    '今天下午，我去接孩子。', '你先走，我马上来', '这次我们坐地铁', '這裡可以停車嗎',
    'The bus has arrived.', 'I left my keys upstairs', 'Please close the door',
    'If you call, I will answer.', 'I can finish this today', 'We made it home!',
    'She already called me', 'Do you remember the address?', 'Let me check again',
    'When it stops raining, we can leave', 'I found the book', 'You were right.',
)
FRAGMENTS = (
    '如果明天早上，天气还是', '因为下周就要出发', '虽然已经很晚了', '我一直想把',
    '然后，才告诉我', '所以我就回来了', '才會有這樣的結果', '我们决定，先让',
    '這件事情我已經', '那天回去以后，', '只要你明天有空', '他拿起了一个',
    'Because I thought that', 'if we can', 'I went to the', 'and then we left',
    'I was looking for', 'which I had already read', 'When the guests arrived',
    'We wanted to', 'Unless I call again', 'She was waiting at the',
    'I was wondering if', 'But I never told you',
)


def segment(start, text, **kw):
    return dict(start=start, end=start + 1.4, text=text, **kw)


class SentenceTest(TestCase):
    def test_independent_clauses_and_dependents(self):
        for text in COMPLETE + FRAGMENTS:
            with self.subTest(text=text):
                self.assertEqual(standalone(text), text in COMPLETE)

    def test_noise_and_short_repetitions(self):
        for text in ('啦啦啦啦啦啦', 'Yeah, uh, oh', '来吧来吧来吧', '謝謝收看',
                     '字幕组制作', '[singing]', 'thank you for watching', '123 123'):
            self.assertFalse(standalone(text), text)

    def test_merge_only_immediate_dependencies_in_the_same_recording(self):
        for a, b in [('如果明天下雨', '我们就改天再去'), ('I need to', 'check the mailbox'),
                     ('天色已经很晚了', '所以我们回家了')]:
            self.assertEqual(list(sentence_spans([segment(1, a), segment(2.5, b)])), [Span(0, 1)])
        self.assertEqual(list(sentence_spans([segment(1, 'I need to'), segment(4, 'We got home')])), [Span(1, 1)])
        self.assertEqual(list(sentence_spans([segment(1, 'I need to'), segment(2.5, 'yeah')])), [])
        self.assertEqual(list(sentence_spans([segment(1, 'I need to'),
                                             segment(2.5, 'get my keys', avg_logprob=-1.4)])), [])
        self.assertEqual(list(sentence_spans([segment(1, 'I need to'),
                                             segment(2.5, 'get my keys', no_speech_prob=.99),
                                             segment(4, 'The train arrived')])), [Span(2, 2)])

    def test_partial_other_end_does_not_discard_a_complete_sentence(self):
        self.assertEqual(list(sentence_spans([segment(1, 'The bus arrived. I wanted to')])),
                         [Span(0, 0, True, False)])
        self.assertEqual(list(sentence_spans([segment(1, '所以才走。车已经来了。')])),
                         [Span(0, 0, False, True)])

    def test_english_fast_continuation_and_contractions(self):
        rows = [segment(1., 'I’ll look for'), segment(2.44, 'the address,'),
                segment(3.88, 'which I wrote down.')]
        self.assertEqual(list(sentence_spans(rows)), [Span(0, 2)])
        rows[1]['avg_logprob'] = -1.8
        self.assertEqual(list(sentence_spans(rows)), [])
        self.assertTrue(standalone('The forecast was clear.'))
        self.assertFalse(standalone('Because we’re still waiting'))

    def test_quiet_first_syllable_and_late_transcript_end(self):
        sr = 16000
        v = np.zeros(5 * sr, dtype=np.float32)
        rng = np.random.default_rng(7)
        v[sr:3*sr] = rng.normal(0., .16, 2*sr)
        v[sr:sr+sr//5] *= .22
        words = [dict(start=1.35, end=3.32, text='We were home by noon.')]
        marks = refine_asr_segments(words, v, sr, 5.)
        self.assertAlmostEqual(marks['starts'][0]['at'], 1., delta=.05)
        self.assertAlmostEqual(marks['exits'][0]['end'], 3., delta=.05)
        # 同一停顿里又出现了末词。不能提前在第一个安静区间关门。
        v[int(3.17*sr):int(3.34*sr)] = rng.normal(0., .15, round(.17*sr))
        updated = refine_asr_segments(words, v, sr, 5.)
        self.assertTrue(all(mark['end'] >= 3.3 for mark in updated['exits']))

    def test_candidate_cannot_count_for_two_reference_points(self):
        self.assertEqual(matches([3., 3.2], [3.1], .25), 1)
        self.assertEqual(matches([3., 3.2], [3.1], .25, shift=1.), 0)

    def test_valley_inside_the_previous_word_before_a_long_pause(self):
        segments = [dict(start=1., end=3., text='The train has arrived'),
                    dict(start=3., end=6.5, text='We are here')]
        # 2.7 秒是上句尾音内的低谷，3.38 秒才收完，下一句 4.60 秒开始。
        v = np.full(1400, -72.)
        v[200:676] = v[920:1300] = -19.
        v[540:563] = -45.
        v[562] = -47.
        with patch('autodj.analyze.asr_phrases._vocal_fine_envelope', return_value=(v, .005, -19.)):
            rows = refine_asr_segments(segments, np.empty(0), 44100, 7.)
            self.assertEqual(rows['timing']['starts'][-1]['at'], 2.815)
            self.assertEqual(rows['exits'][0]['end'], 3.38)
            self.assertEqual(rows['starts'][-1]['at'], 4.6)
            # 停顿内还有弱起时，不允许直接跳到后面的重读音节。
            v[734:810] = -34.
            other = refine_asr_segments(segments, np.empty(0), 44100, 7.)
            self.assertLess(other['starts'][-1]['at'], 3.67)

    def test_aligned_exit_only_changes_context_for_the_same_recording(self):
        t = SimpleNamespace(sr=44100, pcm_sha256='one', source_path=Path('local.wav'))
        raw = dict(timing={'starts': []}, exits=[dict(at=2., end=4.), dict(at=7., end=8.)])
        fix = dict(at=2., end=5., tail=.05, boundary='sentence', source='word_alignment')
        with (asr_phrase_scope(True), patch('autodj.analyze.asr_phrases.extract_track_asr_phrases', return_value=raw),
              patch('autodj.phrases._live_exits', return_value=dict(sample_rate=44100, recordings={'one': [fix]}))):
            self.assertIs(recording(t), raw['timing'])
            self.assertEqual(recording(t, contextual=True)['exits'], [fix, raw['exits'][1]])
            self.assertEqual(raw['exits'][0]['end'], 4.)
            t.pcm_sha256 = 'different-master'
            self.assertIs(recording(t, contextual=True), raw)

    def test_waveform_keeps_only_outer_edges_of_a_split_sentence(self):
        sr = 16000
        v = np.zeros(6 * sr, dtype=np.float32)
        rng = np.random.default_rng(51)
        for i in (sr, int(2.55 * sr)):
            v[i:i+sr] = rng.normal(0, .15, sr)
        rows = [segment(1., '如果明天下雨'), segment(2.55, '我们就改天再去')]
        marks = refine_asr_segments(rows, v, sr, 6.)
        self.assertFalse(marks['timing']['starts'])
        self.assertEqual(len(marks['starts']), 1)
        self.assertAlmostEqual(marks['starts'][0]['at'], 1., delta=.05)
        self.assertGreater(marks['starts'][0]['end'], 3.4)
        self.assertTrue(all(e['end'] >= 3.4 for e in marks['exits']))
        silence = refine_asr_segments(rows, v * 0., sr, 6.)
        self.assertEqual((silence['starts'], silence['exits']), ([], []))


def start(at):
    return dict(at=at, end=at + 2., lead=.1, text='The bus arrived', boundary='sentence')


class LiveLyricsTest(TestCase):
    def setUp(self):
        self.a = SimpleNamespace(name='A', pcm_sha256='A')
        self.b = SimpleNamespace(name='B', pcm_sha256='B')
        self.clip = Clip(10., 70., 30)
        self.plan = dict(tech='vocal_handoff', t_exit=40., ramp_at=24., ratio=1.,
                         b_start=10., b_delay_sec=2., b_bar=2., fade=4, a_vocal_end_sec=.7,
                         a_bar=2., bars=8, bpm_from=120., bpm_to=120., a_fade_sec=8.)
        self.a_rows = dict(timing={}, exits=[dict(at=39.5, end=41.65, tail=.1, boundary='sentence')])
        self.b_rows = dict(timing={}, starts=[start(10.), start(11.)])
        mock = patch('autodj.live.lyrics.recording', side_effect=lambda t, **_: (
            self.a_rows if t.name == 'A' else self.b_rows))
        mock.start()
        self.addCleanup(mock.stop)

    def choose(self, previous=None, **kw):
        return phrase_pair(self.a, self.b, self.clip, self.plan, previous, **kw)

    def test_pair_reserves_a_beat_and_prevents_splitting_the_tail(self):
        chosen = self.choose()
        self.assertAlmostEqual(chosen['a_vocal_end_sec'], 1.65)
        self.assertAlmostEqual(chosen['b_vocal_start_sec'], 2.9)
        self.assertEqual(chosen['vocal_entry']['source_sec'], 11.)
        self.assertEqual(vocal_gain(chosen, 1, 44100, 3.)[0], 1.)
        self.assertNotIn('vocal_exit', self.plan)
        for k in ('tech', 'b_start', 'b_delay_sec', 't_exit', 'ratio', 'fade', 'ramp_at'):
            self.assertEqual(chosen[k], self.plan[k])
        blocked = self.choose(dict(evidence='phrase_catalog', phrase_end_sec=40.))
        self.assertNotIn('vocal_exit', blocked)

    def test_no_risky_extension_or_silent_fallback(self):
        self.plan.update(ratio=1.03)
        self.assertNotIn('vocal_exit', self.choose(allow_stretch=False))
        self.plan.update(vocal_effect='echo', echo_tail_sec=.4)
        self.assertNotIn('vocal_exit', self.choose())
        self.b_rows['starts'] = [start(27.), start(10.1) | {'end': 80.}]
        self.assertIsNone(self.choose())

    def test_extends_marked_comma_only_within_the_same_phrase(self):
        self.plan.update(vocal_exit=dict(phrase_start_sec=39.5, phrase_end_sec=40.7,
                                         release_sec=.05, recording_sha256='A'),
                         vocal_entry=dict(source_sec=11., rise_sec=.08), b_vocal_start_sec=2.9)
        self.b_rows['starts'] = [start(11.)]
        self.assertEqual(self.choose()['vocal_exit']['phrase_end_sec'], 41.65)
        self.a_rows['exits'][0]['at'] = 40.2
        self.assertIsNone(self.choose())
        self.a_rows['exits'][0]['at'] = 39.5
        self.plan['vocal_exit']['phrase_end_sec'] = 39.9
        self.assertIsNone(self.choose())

    def test_incoming_english_clause_waits_for_the_echo_without_moving_the_beat(self):
        self.plan.update(tech='vocal_echo_out', vocal_effect='echo', echo_tail_sec=1.3,
                         vocal_entry=dict(source_sec=10., rise_sec=.08), b_vocal_start_sec=1.9)
        q = self.choose()
        self.assertEqual(q['vocal_entry']['source_sec'], 11.)
        self.assertEqual(q['b_start'], self.plan['b_start'])
        self.assertEqual(q['b_delay_sec'], self.plan['b_delay_sec'])
        self.assertIsNone(q.get('vocal_exit'))
        self.plan['echo_tail_sec'] = .3
        self.assertIsNone(self.choose())

    def test_manual_accepted_and_previously_muted_decks(self):
        self.plan.update(accepted_recipe_reused=True)
        self.assertIsNone(self.choose())
        self.plan.update(accepted_recipe_reused=False)
        with patch('autodj.live.lyrics.pair_accepted', return_value=True):
            self.assertIsNone(self.choose())
        self.assertNotIn('vocal_exit', self.choose(dict(evidence='instrumental')))
        self.b_rows.pop('timing')
        self.assertIsNone(self.choose())

    def test_echo_completes_only_the_current_sentence_with_room_for_two_taps(self):
        self.plan.update(tech='vocal_echo_out', vocal_effect='echo', echo_tail_sec=1.,
                         a_vocal_end_sec=1., ratio=1.03, vocal_entry=dict(source_sec=11., rise_sec=.08),
                         b_vocal_start_sec=2.9)
        self.b_rows['starts'] = [start(11.)]
        self.assertIsNone(select_exit(self.a, self.plan, exits=self.a_rows['exits']))
        chosen = self.choose()
        self.assertAlmostEqual(chosen['a_vocal_end_sec'], 1.65/1.03)
        self.assertEqual(chosen['vocal_entry']['source_sec'], 11.)
        self.assertIsNone(self.choose(allow_stretch=False))
        self.assertIsNone(self.choose(dict(evidence='instrumental')))
        self.a_rows['exits'][0]['end'] = 41.9  # 一拍足够，两拍不够
        self.assertIsNone(self.choose())
        self.a_rows['exits'][0].update(at=41.1, end=41.65)
        self.assertIsNone(self.choose())
        self.a_rows['exits'][0]['at'] = 39.5
        self.a_rows.pop('timing')
        self.assertIsNone(self.choose())

    def test_levels_reject_peaks_dips_and_non_finite_values(self):
        original = np.full((2000, 2), .1)
        self.assertTrue(safe_levels(original, original * 1.05, 1000))
        for bad in (0., .3, np.nan):
            altered = original.copy()
            altered[200:600] = bad
            self.assertFalse(safe_levels(original, altered, 1000))
        altered = original.copy()
        altered[500] = .99
        self.assertFalse(safe_levels(original, altered, 1000))

    def test_verified_words_can_only_fill_a_dip_inside_the_release(self):
        baseline = np.full((4000, 2), .15)
        baseline[1400:2500] = .03
        y = baseline.copy()
        y[1450:2190] = .08
        self.assertFalse(safe_levels(baseline, y, 1000))
        self.assertTrue(safe_levels(baseline, y, 1000, restored_tail=(1.45, 2.19)))
        for span, value in ((slice(1450, 2190), .16), (slice(2190, 2440), .07),
                            (slice(1450, 2190), .01), (1800, .99)):
            modified = y.copy()
            modified[span] = value
            self.assertFalse(safe_levels(baseline, modified, 1000, restored_tail=(1.45, 2.19)))
        baseline[1400:2500] = 0.
        self.assertFalse(safe_levels(baseline, y, 1000, restored_tail=(1.45, 2.19)))

    def test_echo_moves_from_cut_word_to_last_word_and_stops_before_b(self):
        sr = 8000
        a, b = [_synth_live_track(name, 120., np.zeros(1), 'test', sr=sr) for name in 'AB']
        state = render_first_deck(a, Path('A'), self.clip, 1., (0., 0.))
        self.plan.update(tech='vocal_echo_out', vocal_effect='echo', echo_tail_sec=1., a_vocal_end_sec=1.)
        self.b_rows['starts'] = [start(11.)]

        def stems(path, audio, sr, begin, end):
            backing = audio[int(begin*sr):int(end*sr)].copy()
            backing[:, 1] = 0.
            vocals = np.zeros_like(backing)
            if path == Path('A'):
                for at in (.73, 1.48):
                    k = round(at*sr)
                    vocals[k:k+320, 1] = .01 * np.sin(np.arange(320)*.5)
            return dict(vocals=vocals, other=backing, bass=backing*0, drums=backing*0)

        def render(playhead):
            return render_handoff_segment(state, b, Path('B'), self.clip, 1., (0., 0.),
                                          self.plan, playhead_sec=playhead)

        outgoing = renderer._outgoing

        def fail_extra(ramp, audio, sr, ratio, frames, **kwargs):
            self.assertEqual((len(audio), frames), (9 * sr, 9 * sr))
            if not np.any(ramp):
                raise RuntimeError('stretch failed')
            return outgoing(ramp, audio, sr, ratio, frames, **kwargs)

        with (patch('autodj.live.renderer.slice_stems', side_effect=stems),
              patch('autodj.phrases.recording', return_value=self.b_rows)):
            before, after = render(14.), render(0.)
            with patch.object(renderer, '_outgoing', side_effect=fail_extra) as stretch:
                failed = render(0.)
                self.assertEqual(stretch.call_count, 2)
        self.assertIsNone(failed.transition.vocal_exit)
        self.assertEqual(before.transition, failed.transition)
        np.testing.assert_array_equal(before.crossfade_pcm, failed.crossfade_pcm)
        self.assertAlmostEqual(after.transition.a_vocal_end_sec, 1.65)
        np.testing.assert_array_equal(before.ramp_pcm, after.ramp_pcm)
        np.testing.assert_array_equal(before.b_body_pcm, after.b_body_pcm)
        np.testing.assert_array_equal(before.crossfade_pcm[:, 0], after.crossfade_pcm[:, 0])

        def peak(chunk, at):
            k = round(at * sr)
            return np.max(np.abs(chunk.crossfade_pcm[k:k+320, 1]))

        self.assertGreater(peak(before, 1.23), .001)
        self.assertLess(peak(after, 1.23), 1e-7)
        for at in (1.48, 1.98, 2.48):
            self.assertGreater(peak(after, at), .0005)
        self.assertEqual(peak(after, 2.98), 0.)

    def test_renderer_keeps_backing_on_an_isolated_channel_and_can_revert(self):
        sr = 8000
        a, b = [_synth_live_track(name, 120., np.zeros(1), 'test', sr=sr) for name in 'AB']
        state = render_first_deck(a, Path('A'), self.clip, 1., (0., 0.))

        def stems(path, audio, sr, begin, end):
            backing = audio[int(begin*sr):int(end*sr)].copy()
            backing[:, 1] = 0.
            vocals = np.zeros_like(backing)
            vocals[:, 1] = .001
            return dict(vocals=vocals, other=backing, bass=backing*0, drums=backing*0)

        def render(**kwargs):
            return render_handoff_segment(state, b, Path('B'), self.clip, 1., (0., 0.), self.plan, **kwargs)

        with patch('autodj.live.renderer.slice_stems', side_effect=stems):
            before = render(playhead_sec=14.)
            after = render(playhead_sec=0.)
            with patch('autodj.live.renderer.safe_levels', return_value=False):
                rejected = render(playhead_sec=0.)
        self.assertIsNone(before.transition.vocal_exit)
        self.assertIsNotNone(after.transition.vocal_exit)
        np.testing.assert_array_equal(before.crossfade_pcm, rejected.crossfade_pcm)
        self.assertEqual(before.transition, rejected.transition)
        np.testing.assert_array_equal(before.ramp_pcm, after.ramp_pcm)
        np.testing.assert_array_equal(before.b_body_pcm, after.b_body_pcm)
        np.testing.assert_array_equal(before.crossfade_pcm[:, 0], after.crossfade_pcm[:, 0])
        self.assertTrue(np.any(before.crossfade_pcm[:, 1] != after.crossfade_pcm[:, 1]))
