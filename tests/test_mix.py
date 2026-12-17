"""复现实听的过渡，并用有对照的合成小节验证迁移。"""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj import blend, preferences
from autodj.clip import Clip
from autodj.handoff import rhythm_handoff
from autodj.phrases import protect_entry
from test_invariants import mk_curves
from tools.replay_mix import timeline_plans


class PhraseOnBeat(TestCase):
    def setUp(self):
        self.a, self.b = mk_curves(12, 2.), mk_curves(12, 2.)
        self.a.beat_db = np.full(12, -16.)
        self.b.beat_db = np.full(12, -17.)
        self.plan = dict(tech='bass_swap', a_bar=2., b_bar=2., fade=4,
                         t_exit=0., b_start=6., b_delay_sec=2., a_fade_sec=8.,
                         vocal_entry=dict(evidence='phrase_catalog', source_sec=8.25,
                                          phrase_end_sec=10.12))

    def position(self, **changes):
        return rhythm_handoff(self.a, self.b, {**self.plan, **changes}, .5, 0., 0.)

    def test_voice_enters_just_after_original_swap_over_a_regular_beat(self):
        self.assertEqual(self.position(), .75)
        # 同一个原曲句子，如果 B 没有延后，换边时还差一小节才开口。
        self.assertEqual(self.position(b_delay_sec=0.), .5)
        self.assertEqual(self.position(tech='blend', b_start=4., b_delay_sec=0.), .75)
        self.assertEqual(self.position(a_bar=1.), .75)
        self.a.beat_db[5] = -32.
        self.assertEqual(self.position(a_bar=1.), .5)

    def test_do_not_move_existing_leads_long_intros_or_new_downbeats(self):
        for change in [dict(source_sec=7.2), dict(source_sec=9.3), dict(phrase_end_sec=11.),
                       dict(evidence='instrumental')]:
            self.assertEqual(self.position(vocal_entry={**self.plan['vocal_entry'], **change}), .5)
        for change in [dict(entry_uncertain=True), dict(accepted_recipe_reused=True),
                       dict(instrumental_handoff=True), dict(vocal_effect='echo'), dict(swap=.5)]:
            self.assertEqual(self.position(**change), .5)
        self.b.beat_db[4] = -10.
        self.assertEqual(self.position(), .5)
        self.assertEqual(rhythm_handoff(self.a, self.b, self.plan, .5, -8., 0.), .5)


class BassReturn(TestCase):
    def setUp(self):
        self.sr = 4000
        self.plan = dict(tech='vocal_handoff', fade=4, hybrid_low=True, b_bar=1.,
                         b_delay_sec=1., ratio=.9, b_start=12., vocal_entry=dict(
                             evidence='phrase_catalog', source_sec=12.3))
        t = np.arange(self.sr*4) / self.sr
        self.tone = np.repeat(np.sin(2*np.pi*55*t)[:, None], 2, axis=1)
        self.a = {k: np.zeros_like(self.tone) for k in ('vocals','drums','bass','other')}
        self.b = {k: v.copy() for k, v in self.a.items()}
        self.a['other'][3600:] = self.tone[3600:] * .5
        self.b['drums'] = self.tone * .16

    def trim(self, gain=1., **changes):
        return blend.returning_bass_trim(self.a, self.b, self.sr, {**self.plan, **changes}, gain, .5)

    def test_low_in_any_stem_and_carry_gain_count(self):
        self.assertEqual(self.trim(), -6.)
        self.assertEqual(self.trim(.4), 0.)
        self.assertEqual(self.trim(accepted_recipe_reused=True), 0.)
        self.assertEqual(self.trim(b_delay_sec=0.), 0.)
        self.assertEqual(self.trim(swap=.5), 0.)
        self.a['bass'][:3600] = self.tone[:3600] * .4
        self.assertEqual(self.trim(), 0.)
        self.a['bass'].fill(0.)
        self.b['drums'].fill(0.)
        self.assertEqual(self.trim(), 0.)

    def test_only_outgoing_low_changes_and_only_after_the_break(self):
        n = len(self.tone)
        self.a['bass'] = self.tone * .1
        env = blend.envelopes(n, sr=self.sr, mode='vocal_handoff', b_delay=.25)
        for side in ('a', 'b'):
            args = (self.a, side, env, n, self.sr)
            x = blend.apply_hybrid(*args)
            y = blend.apply_hybrid(*args, return_trim_db=-6., return_at=1.)
            np.testing.assert_array_equal(x[:1800], y[:1800])
            np.testing.assert_array_equal(x[10000:], y[10000:])
            if side == 'b':
                np.testing.assert_array_equal(x, y)
            else:
                self.assertAlmostEqual(np.std(y[4200:6200])/np.std(x[4200:6200]), .50, places=2)
        self.a['other'].fill(0.)
        self.a['bass'].fill(0.)
        self.a['vocals'] = self.tone
        args = (self.a, 'a', env, n, self.sr)
        np.testing.assert_array_equal(blend.apply_hybrid(*args),
                                      blend.apply_hybrid(*args, return_trim_db=-6., return_at=1.))


class ListeningReference(TestCase):
    def test_original_timeline_only_and_old_verdict_is_still_revocable(self):
        sessions = json.loads(preferences.FEEDBACK.read_text())['sessions']
        session = next(s for s in sessions if s['baseline'] == 'v66_review/same_timeline')
        self.assertEqual(len(session['observations']), 10)
        for row in session['observations']:
            recipe = row['render_recipe']
            clips = [Clip(*recipe[k], 50) for k in ('a_clip','b_clip')]
            a, b = [SimpleNamespace(name=row[key], pcm_sha256=sha, sr=44100, curves=mk_curves(50))
                    for key, sha in zip(('from', 'to'), recipe['pcm_sha256'])]
            args = a.name, b.name, *clips, 0.
            get = preferences.accepted_recipe
            plan = get(*args, recordings=(a.pcm_sha256, b.pcm_sha256))
            self.assertTrue(plan['continuous_recipe'])
            self.assertIsNone(get(*args, recordings=(a.pcm_sha256, 'mismatch')))
            self.assertIsNone(get(*args[:4], plan['ramp_at']+1., recordings=tuple(recipe['pcm_sha256'])))
            with preferences.preference_scope(False):
                self.assertIsNone(get(*args, recordings=tuple(recipe['pcm_sha256'])))
            if plan['tech'] != 'phrase_drop':
                # 原速歌词先行和伴奏先行都必须正确复核，不能只还原 pickup。
                checked = protect_entry(a, b, clips[1], plan, accepted=True)
                self.assertFalse(checked['vocal_entry']['recipe_adjusted'])
                self.assertAlmostEqual(checked['b_vocal_start_sec'], plan['b_vocal_start_sec'])
        recent = dict(row, verdict='rejected', issues=['hard_vocal_entry'])
        with patch('autodj.preferences.json.loads', return_value={
                'sessions':[session, {'observations':[recent]}]}):
            self.assertIsNone(get(*args, recordings=tuple(recipe['pcm_sha256'])))

    def test_replay_rejects_source_or_window_drift_and_stale_approval(self):
        tracks = [SimpleNamespace(name=name, pcm_sha256=name) for name in ('A', 'B')]
        clips = [Clip(0., 90., 45)] * 2
        plan = dict(ramp_at=12., t_exit=28., a_fade_sec=8., b_start=3., fade=4, b_bar=2.,
                    b_delay_sec=2., tech='blend', accepted_recipe_reused=True, continuous_recipe=True)
        meta = dict(clips=[dict(pcm_sha256=t.name) for t in tracks],
                    transitions=[dict(tech='blend', a_window=[12.,36.], b_window=[3.,9.])])
        got = timeline_plans(meta, [plan], tracks, clips)[0]
        self.assertFalse(got.get('accepted_recipe_reused'))
        self.assertFalse(got.get('continuous_recipe'))
        with self.assertRaisesRegex(ValueError, '时间轴'):
            timeline_plans(meta, [dict(plan, t_exit=29.)], tracks, clips)
        tracks[0].pcm_sha256 = 'new'
        with self.assertRaisesRegex(ValueError, '指纹'):
            timeline_plans(meta, [plan], tracks, clips)


class LosslessAudio(TestCase):
    def test_flac_matches_master_including_negative_rounding_and_full_scale(self):
        from pathlib import Path
        import tempfile
        import soundfile as sf
        from autodj import io
        y = np.linspace(-1.01, 1.01, 44100, dtype='float32').reshape(-1, 2)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp)/'master.wav'
            ref = Path(tmp)/'control.wav'
            sf.write(ref, np.clip(y,-1.,1.), 44100, subtype='PCM_16')
            io.write_audio(wav, y)
            io.write_compressed(wav, y)
            for path in (wav, wav.with_suffix('.flac')):
                np.testing.assert_array_equal(sf.read(ref,dtype='int16')[0],
                                              sf.read(path,dtype='int16')[0])
