"""退场、分轨节奏和变速的正反对照。"""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from autodj import blend, dynamics, tempo
from autodj.analyze.rhythm import beat_shift, pulse_offset
from autodj.clip import Clip, first_hot_end
from autodj.handoff import rhythm_break_cost, rhythm_handoff
from autodj.render import _outgoing, predict_duration, render
from test_invariants import mk_curves, mk_grid


class ExitTiming(TestCase):
    def test_hot_window_must_fit_between_previous_handoff_and_break(self):
        c = mk_curves(30, 2.)
        c.percentile[:] = 0.
        c.percentile[4:12] = [1., .25] * 4
        self.assertEqual(first_hot_end(c, 8., 24.), 24.)
        self.assertIsNone(first_hot_end(c, 8., 23.9))
        self.assertIsNone(first_hot_end(c, 8.1, 25.))
        self.assertIsNone(first_hot_end(c, 8., 10.))

    def test_break_after_strong_beat_but_not_single_fill_or_quiet_intro(self):
        c = mk_curves(12)
        c.beat_db = np.full(12, -15.)
        c.beat_db[4] = -45.
        self.assertEqual(rhythm_break_cost(c, 12., 3., 12., 0.), 0.)
        c.beat_db[5] = -45.
        self.assertGreater(rhythm_break_cost(c, 12., 3., 12., 0.), 0.)
        self.assertEqual(rhythm_break_cost(c, 12., 3., 12., -10.), 0.)
        c.beat_db[:4] = -40.
        self.assertEqual(rhythm_break_cost(c, 12., 3., 12., 0.), 0.)


class RhythmHandoff(TestCase):
    def setUp(self):
        self.a, self.b = mk_curves(12, 2.), mk_curves(12, 2.)
        self.a.beat_db = np.full(12, -14.)
        self.b.beat_db = np.array([-26., -26., -24.] + [-13.] * 9)
        self.plan = dict(tech='blend', t_exit=0., b_start=0., a_fade_sec=8.,
                         a_bar=2., b_bar=2., fade=4)

    def test_late_kick_uses_real_gains_and_never_displaces_a_strong_kick(self):
        self.assertEqual(rhythm_handoff(self.a, self.b, self.plan, .5, 0., 0.), .75)
        self.assertEqual(rhythm_handoff(self.a, self.b, self.plan, .5, -9., 0.), .5)
        self.assertEqual(rhythm_handoff(self.a, self.b, self.plan, .5, 0., 8.), .5)
        self.b.beat_db[0] = -12.
        self.assertEqual(rhythm_handoff(self.a, self.b, self.plan, .5, 0., 0.), .5)

    def test_respects_delay_and_octave_fold_both_directions(self):
        self.b.beat_db[2] = -13.
        p = dict(self.plan, b_delay_sec=2., tech='vocal_handoff')
        self.assertEqual(rhythm_handoff(self.a, self.b, self.plan, .5, 0., 0.), .5)
        self.assertEqual(rhythm_handoff(self.a, self.b, p, .5, 0., 0.), .75)
        self.a.beat_db[2] = -45.
        self.assertEqual(rhythm_handoff(self.a, self.b, p, .5, 0., 0.), .5)
        self.assertEqual(rhythm_handoff(self.a, self.b, dict(p, a_bar=4.), .5, 0., 0.), .75)
        self.a.beat_db[2], self.a.beat_db[5] = -14., -45.
        self.assertEqual(rhythm_handoff(self.a, self.b, dict(p, a_bar=1.), .5, 0., 0.), .5)

    def test_explicit_and_accepted_positions_and_last_bar_protected(self):
        for override in (dict(accepted_recipe_reused=True), dict(swap=.5),
                         dict(tech='phrase_drop'), dict(fade=2)):
            self.assertEqual(rhythm_handoff(self.a, self.b, {**self.plan, **override},
                                            .5, 0., 0.), .5)
        self.b.beat_db.fill(-40.)
        self.assertEqual(rhythm_handoff(self.a, self.b, self.plan, .75, 0., 0.), .75)

    def test_bass_and_drums_move_independently_of_vocal_and_melody(self):
        for mode in ('blend', 'bass_swap', 'vocal_handoff'):
            for delay in (0., .25):
                opts = dict(mode=mode, melody_span=.3, b_delay=delay)
                old = blend.envelopes(8000, .5, **opts)
                new = blend.envelopes(8000, .5, rhythm_swap=.75, **opts)
                for layer in ('a_vocal', 'b_vocal', 'a_inst', 'b_inst'):
                    np.testing.assert_array_equal(old[layer], new[layer])
                for layer in ('a_bass', 'b_bass', 'a_drums', 'b_drums'):
                    self.assertGreater(np.max(np.abs(old[layer]-new[layer])), .2)
                np.testing.assert_allclose(new['a_bass']**2 + new['b_bass']**2, 1.)
                self.assertEqual(new['a_drums'][-1], 0.)
                self.assertEqual(new['b_drums'][-1], 1.)

    def test_rendered_low_gap_is_filled_and_b_timeline_does_not_move(self):
        sr = 4000
        tone = .2*np.sin(2*np.pi*55*np.arange(80*sr)/sr)
        y = np.column_stack([tone, tone]).astype('float32')
        z = y.copy()
        z[:6*sr] = 0.
        tracks = [SimpleNamespace(name=name, audio=x, sr=sr, loudness=-18.,
                                  grid=mk_grid(np.arange(41)*2.), curves=mk_curves(40, 2.))
                  for name, x in [('A', y), ('B', z)]]
        tracks[0].curves.beat_db = np.full(40, -14.)
        tracks[1].curves.beat_db = np.r_[[-26.]*3, [-13.]*37]
        plan = dict(self.plan, t_exit=36., ramp_at=20., ratio=1., bars=8,
                    bpm_from=120., bpm_to=120., tech='bass_swap', hybrid_low=True)
        def slices(path, x, rate, start, end):
            block = x[round(start*rate):round(end*rate)]
            return {s: block.copy() if s == 'other' else np.zeros_like(block)
                    for s in ('bass', 'drums', 'other', 'vocals')}
        with patch('autodj.render.slice_stems', side_effect=slices), \
             patch('autodj.render._match_gains', return_value=[1.,1.]), \
             patch('autodj.render.vocal_lift', return_value=[(0.,0.)]*2), \
             patch('autodj.render._normalize', side_effect=lambda y,*args:y):
            args = (tracks, [0,1], [Clip(0., 80., 40)]*2, [Path('A'),Path('B')])
            early, t0 = render(*args, plans=[dict(plan, swap=.5)])
            late, t1 = render(*args, plans=[plan])
        self.assertEqual((t0[0].rhythm_at,t1[0].rhythm_at), (40.,42.))
        self.assertEqual(t0[0].crossfade_end, t1[0].crossfade_end)
        self.assertGreater(np.std(late[41*sr:41*sr+sr//2]), .1)
        self.assertLess(np.std(early[41*sr:41*sr+sr//2]), .001)
        np.testing.assert_array_equal(late[44*sr:], early[44*sr:])


class IndependentLowHandoff(TestCase):
    def test_early_low_leaves_other_layers_and_existing_late_low_unchanged(self):
        options = dict(mode='vocal_handoff', b_delay=.25, rhythm_swap=.5)
        old = blend.envelopes(8000, sr=1000, **options)
        new = blend.envelopes(8000, sr=1000, low_swap=.25, low_span=.01, **options)
        for layer in ('a_vocal', 'b_vocal', 'a_inst', 'b_inst', 'a_drums', 'b_drums'):
            np.testing.assert_array_equal(old[layer], new[layer])
        self.assertEqual(new['a_bass'][2050], 0.)
        self.assertEqual(new['b_bass'][2050], 1.)
        self.assertGreater(old['a_bass'][2050], .95)
        np.testing.assert_allclose(new['a_bass']**2+new['b_bass']**2, 1.)
        late = blend.envelopes(8000, low_swap=.875, **options)
        legacy = blend.envelopes(8000, low_swap=.875, low_span=None, **options)
        for layer in late:
            np.testing.assert_array_equal(late[layer], legacy[layer])

    def test_manual_low_handoff_respects_actual_entry_and_accepted_recipes(self):
        p = dict(fade=4, b_bar=2., b_delay_sec=2., hybrid_low=True,
                 low_handoff_bars=1, low_fade_sec=.08)
        self.assertEqual(blend.requested_low_handoff(p, .5), (.25, .01))
        for change in (dict(accepted_recipe_reused=True), dict(hybrid_low=False),
                       dict(low_handoff_bars=0), dict(low_handoff_bars=1.5),
                       dict(low_handoff_bars=4), dict(b_delay_sec=3.),
                       dict(low_fade_sec=0.), dict(low_fade_sec=float('nan'))):
            with self.assertRaises(ValueError):
                blend.requested_low_handoff({**p, **change}, .5)
        self.assertEqual(blend.requested_low_handoff({'accepted_recipe_reused':True}, .875),
                         (.875, None))


class BeatAlignment(TestCase):
    sr = 8000

    def clicks(self, delay):
        y = np.zeros((8*self.sr, 2), dtype='f')
        for k in range(1,16):
            j = round((.5*k + delay[k-1])*self.sr)
            y[j:j+96] = .95*np.exp(-np.arange(96)/32.)[:,None]
        return {'drums': y, 'bass': np.zeros_like(y)}

    def test_consistent_lag_only_and_protected_recipes_bypassed(self):
        p = dict(a_bar=2., b_bar=2., fade=4, tech='bass_swap', ratio=1.01)
        late = self.clicks([.042]*15)
        on = self.clicks([0.]*15)
        self.assertAlmostEqual(beat_shift(late,on,self.sr,p),-.042,delta=.003)
        self.assertEqual(beat_shift(late,on,self.sr,dict(p,accepted_recipe_reused=True)),0.)
        self.assertEqual(beat_shift(on,late,self.sr,p),0.)  # 不能推迟未确认的尾句
        self.assertEqual(beat_shift(late,on,self.sr,p,carry_gain=.01),0.)
        self.assertEqual(beat_shift(self.clicks([.015]*15),on,self.sr,p),0.)

    def test_scattered_hits_and_sustained_bass_do_not_qualify(self):
        self.assertIsNone(pulse_offset(self.clicks([.05,-.03,0.]*5),self.sr,2.))
        x = np.sin(2*np.pi*55*np.arange(8*self.sr)/self.sr)[:,None]
        self.assertIsNone(pulse_offset({'drums':np.zeros_like(x),'bass':x},self.sr,2.))

    def test_shift_preserves_mapping_endpoints_and_monotonicity(self):
        m = tempo.ramp_map(16*self.sr, self.sr, .96)
        m = np.vstack([m,m[-1]+[8*self.sr,round(8*self.sr/.96)]])
        for offset in (-360,360):
            q = tempo.shift_handoff(m,offset)
            np.testing.assert_array_equal(q[[0,-1]],m[[0,-1]])
            np.testing.assert_array_equal(q[len(m)-2],m[-2]+[0,offset])
            self.assertTrue(np.all(np.diff(q,axis=0)>0))


class ContinuousTempo(TestCase):
    def test_one_map_for_ramp_and_tail_and_predictable_duration(self):
        sr = 8000
        ramp, tail = np.ones((sr*2,2), 'f'), np.ones((sr,2), 'f')*.5
        with patch('autodj.tempo.process', side_effect=lambda x,s,n,m: np.ones((n,2),'f')) as run:
            for rate in (.9, 1.13):
                target = round(sr / rate)
                head, end = _outgoing(ramp, tail, sr, rate, target)
                run.assert_called_once()
                x, hz, frames, mapping = run.call_args.args
                np.testing.assert_array_equal(mapping[-2:], [[len(ramp),len(head)],
                                                             [len(x),frames]])
                self.assertTrue(np.all(np.diff(mapping, axis=0)>0))
                self.assertEqual(len(end),target)
                self.assertEqual(head[0,0],ramp[0,0])
                p = dict(t_exit=4., ramp_at=2., a_bar=1., bars=2, ratio=rate,
                         b_start=1., b_bar=target/sr, fade=1, b_delay_sec=.5)
                duration = predict_duration([0,1], [Clip(0.,8.,8)]*2, [p], sr)
                self.assertAlmostEqual(duration,2.+len(head)/sr+7.5)
                run.reset_mock()

    def test_overload_retries_in_float_with_headroom_and_no_quantization(self):
        source = np.linspace(-2., 2., 256, dtype='f')[:,None].repeat(2,axis=1)
        peaks = []
        def run(cmd, **kwargs):
            self.assertEqual(sf.info(cmd[-2]).subtype,'FLOAT')
            x,sr = sf.read(cmd[-2], dtype='float32')
            peaks.append(float(np.max(abs(x))))
            sf.write(cmd[-1], np.ones_like(x) if len(peaks)==1 else x, sr, subtype='FLOAT')
        with patch('autodj.tempo.subprocess.run',side_effect=run):
            actual = tempo.process(source,8000,len(source))
        self.assertEqual(peaks,[.25,.125])
        np.testing.assert_array_equal(actual,source)

    def test_bad_map_fails_before_running_rubberband(self):
        with self.assertRaises(ValueError):
            tempo.process(np.ones((12,2)),8000,10,np.array([[0,0],[10,12]]))


class Dynamics(TestCase):
    def test_quiet_runs_require_both_rms_and_k_weighted_evidence(self):
        x = np.full(300, .01)
        lu = np.full(297, -18.)
        x[120:185] = .00001
        levels = dynamics.ClipLevels(20.,50.,lu,x,-18.)
        self.assertFalse(levels.quiet_runs(20.,50.))
        lu[120:185] = -40.
        x[135] = .01
        self.assertTrue(levels.quiet_runs(20.,50.))
        self.assertAlmostEqual(levels.levels(20.,30.)[0], -20.)

    def test_sustained_growth_only_trades_entry_and_segment_gain(self):
        p = dynamics.ClipLevels(0.,30.,np.repeat([-21.,-18.,-15.],100),
                                np.repeat([.005,.01,.02],100),-18.)
        corr,trim = dynamics.reconcile_entry(p,0.,30.,2.,-3.)
        self.assertLess(corr,2.)
        self.assertAlmostEqual(corr+trim,-1.)
        self.assertEqual(dynamics.reconcile_entry(p,0.,25.,2.,-3.),(2.,-3.))

    def test_gain_never_chases_a_lone_808_and_each_side_is_bounded(self):
        before = (-16.,-14.)
        self.assertEqual(dynamics.matched_trim(before,[(-10.,-14.)]*3),0.)
        self.assertEqual(dynamics.matched_trim(before,[(-9.,-8.)]*3),1.6)
        self.assertEqual(dynamics.matched_trim(before,[(-23.,-20.)]*3),-1.6)
