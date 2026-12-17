"""低频统一换边、起音判据和局部旋律的独立对照。"""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy import signal

from autodj.analyze.curves import compute_curves, curves_from_arrays, curves_to_arrays
from autodj.analyze.harmony import bar_chroma, local_compatibility
from autodj.analyze.rhythm import rhythm_levels
from autodj.blend import apply, apply_hybrid, carve_other, envelopes, split_low_high
from autodj.clip import Clip
from autodj.preferences import accepted_recipe, reported_issues
from autodj.render import render
from test_invariants import mk_curves, mk_grid
from tools.low_end_audit import band_db


def tone(hz, sr, n, level=.1):
    y = level*np.sin(2*np.pi*hz*np.arange(n)/sr)
    return np.column_stack((y, y)).astype(np.float32)


class TestHybridLow(TestCase):
    def test_real_render_routes_other_808_through_low_handoff_without_moving_seam(self):
        sr, seconds = 4000, 80
        source = tone(55., sr, seconds*sr)
        tracks = [SimpleNamespace(name=name, audio=y, sr=sr, loudness=-20.,
                                  grid=mk_grid(np.arange(41)*2.), curves=mk_curves(40, bar_len=2.))
                  for name, y in (('A', np.zeros_like(source)), ('B', source))]
        p = {'ramp_at':20.,'t_exit':36.,'a_bar':2.,'b_bar':2.,'b_start':0.,
             'bars':8,'fade':4,'ratio':1.,'bpm_from':120.,'bpm_to':120.,
             'tech':'bass_swap','a_fade_sec':8.}
        def slice_test(path, audio, rate, start, end):
            seg = audio[int(start*rate):int(end*rate)]
            return {k:seg.copy() if k=='other' else np.zeros_like(seg)
                    for k in ('vocals','bass','drums','other')}
        output = []
        with patch('autodj.render.slice_stems', side_effect=slice_test), \
             patch('autodj.render._match_gains', return_value=[1.,1.]), \
             patch('autodj.render.vocal_lift', return_value=[(0.,0.),(0.,0.)]), \
             patch('autodj.render._normalize', side_effect=lambda y,*args:y):
            for hybrid in (False, True):
                y, transitions = render(tracks,[0,1],[Clip(0.,80.,40)]*2,
                                        [Path('A'),Path('B')],plans=[dict(p,hybrid_low=hybrid)],tease=False)
                output.append(y)
                self.assertEqual(transitions[0].at,36.)
                self.assertEqual(transitions[0].crossfade_end,44.)
                self.assertEqual(transitions[0].b_window,(0.,8.))
        sl=slice(38*sr,39*sr)
        self.assertLess(band_db(output[1][sl],sr),band_db(output[0][sl],sr)-30.)
        self.assertTrue(np.array_equal(output[0][45*sr:46*sr],output[1][45*sr:46*sr]))

    def test_lr4_reconstructs_broadband_stereo_without_allpass_rotation(self):
        rng = np.random.default_rng(5)
        y = rng.normal(0., .08, (88200, 2)).astype(np.float32)
        low, high = split_low_high(y, 44100)
        self.assertLess(float(np.max(np.abs(low+high-y))), 1e-12)
        # 独立因果LR4对照:幅频虽平,波形仍有全通相移。
        lp = signal.butter(2, 180., fs=44100, output='sos')
        hp = signal.butter(2, 180., btype='highpass', fs=44100, output='sos')
        causal = signal.sosfilt(lp, signal.sosfilt(lp, y, axis=0), axis=0)
        causal += signal.sosfilt(hp, signal.sosfilt(hp, y, axis=0), axis=0)
        self.assertGreater(float(np.mean((causal-y)**2)), 1e-5)
        mono = y.copy(); mono[:, 1] = 0.
        lo, hi = split_low_high(mono, 44100)
        self.assertEqual(float(np.max(np.abs(lo[:, 1]))), 0.)
        self.assertEqual(float(np.max(np.abs(hi[:, 1]))), 0.)

    def test_lr4_crossover_gain_and_complementary_sides(self):
        sr, n = 44100, 132300
        for hz in (55., 180., 1000.):
            y = tone(hz, sr, n)
            low, high = split_low_high(y, sr)
            lp = signal.butter(2, 180., fs=sr, output='sos')
            _, response = signal.sosfreqz(lp, worN=[hz], fs=sr)
            expected = float(abs(response[0])**2)
            sl = slice(sr, -sr)
            ratio = np.sqrt(np.mean(low[sl]**2)/np.mean(y[sl].astype(float)**2))
            self.assertAlmostEqual(ratio, expected, places=5)
            self.assertLess(np.max(np.abs(low+high-y)), 1e-12)

    def test_same_808_cannot_leak_by_changing_stem_label(self):
        sr, n = 44100, 176400
        y = tone(55., sr, n)
        env = envelopes(n, sr=sr, mode='bass_swap')
        first = slice(int(.15*n), int(.35*n))
        source_db = band_db(y[first], sr)
        levels = {}
        for label in ('bass', 'drums', 'other'):
            stems = {k: np.zeros_like(y) for k in ('vocals', 'bass', 'drums', 'other')}
            stems[label] = y
            mixed = apply_hybrid(stems, 'b', env, n, sr)
            levels[label] = band_db(mixed[first], sr)
            self.assertLess(levels[label], source_db-38.)
        # 旧渲染对照:换成other标签,同一个808就绕过低频交接。
        old = apply(stems, 'b', env, n)
        self.assertGreater(band_db(old[first], sr)-levels['other'], 30.)

    def test_low_end_power_does_not_dip_at_handoff(self):
        sr, n = 8000, 64000
        env = envelopes(n, sr=sr, mode='bass_swap')
        sources = []
        for side, hz, label in (('a', 55., 'other'), ('b', 73., 'drums')):
            y = tone(hz, sr, n)
            stems = {k: np.zeros_like(y) for k in ('vocals', 'bass', 'drums', 'other')}
            stems[label] = y
            sources.append(apply_hybrid(stems, side, env, n, sr))
        mixed = sources[0]+sources[1]
        db = [band_db(mixed[k:k+sr], sr) for k in range(0, n-sr+1, sr//2)]
        self.assertLess(max(db)-min(db), 1.)

    def test_unity_envelopes_reconstruct_and_tail_returns_to_dry(self):
        sr, n = 8000, 16000
        rng = np.random.default_rng(8)
        stems = {k: rng.normal(0., .01, (n, 2)).astype(np.float32)
                 for k in ('vocals', 'bass', 'drums', 'other')}
        ones = {f'a_{k}': np.ones(n) for k in ('vocal', 'bass', 'drums', 'inst')}
        mixed = apply_hybrid(stems, 'a', ones, n, sr)
        self.assertLess(np.max(np.abs(mixed-sum(stems.values()))), 2e-8)
        env = envelopes(n, sr=sr, mode='bass_swap')
        end = apply_hybrid(stems, 'b', env, n, sr)
        self.assertLess(np.max(np.abs(end[-1]-sum(v[-1] for v in stems.values()))), 2e-8)


class TestRhythmAndHarmony(TestCase):
    def test_bass_kicks_add_rhythm_evidence_but_sustained_bass_does_not(self):
        sr, n = 8000, 64000
        y = tone(55., sr, n)
        bars = np.array([0., 4., 8.])
        db = np.array([-20., -20.])
        quiet = np.array([-70., -70.])
        sustained = rhythm_levels({'bass': y}, sr, bars, quiet, db)
        t = np.arange(n)/sr
        pulse = np.exp(-(t % .5)/.06)
        kick = y*pulse[:, None]
        beat = rhythm_levels({'bass': kick}, sr, bars, quiet, db)
        self.assertTrue(np.all(beat > -30.), beat)
        self.assertTrue(np.all(sustained < -35.), sustained)

    def test_chroma_distinguishes_semitone_and_tolerates_octave(self):
        sr, n = 11025, 4*11025
        bars = np.array([0., 2., 4.])
        def chord(offset):
            return sum(tone(hz*2**(offset/12), sr, n) for hz in (220., 277.1826, 329.6276))
        a = bar_chroma(chord(0), sr, bars)
        octave = bar_chroma(chord(12), sr, bars)
        semitone = bar_chroma(chord(1), sr, bars)
        same = float(np.mean(np.sum(a*octave, axis=1)))
        clash = float(np.mean(np.sum(a*semitone, axis=1)))
        self.assertGreater(same, .85)
        self.assertLess(clash, same-.25)

    def test_quiet_or_missing_harmony_does_not_trigger_carving(self):
        c = SimpleNamespace(harmonic_chroma=np.eye(12)[:2], harmonic_db=np.array([-70., -70.]),
                            rms_db=np.array([-15., -15.]), bars_in=lambda a,b: np.array([0,1]))
        self.assertIsNone(local_compatibility(c, 0., 4., c, 0., 4.))
        self.assertIsNone(local_compatibility(SimpleNamespace(), 0., 4., c, 0., 4.))

    def test_unpitched_noise_does_not_invent_a_chord_from_bin_density(self):
        rng = np.random.default_rng(9)
        noise = rng.normal(0., .1, (8*11025, 2)).astype(np.float32)
        chroma = bar_chroma(noise, 11025, np.array([0., 4., 8.]))
        self.assertEqual(float(np.max(np.abs(chroma))), 0.)

    def test_narrow_melody_swap_keeps_endpoints_and_reduces_overlap(self):
        wide = envelopes(10000, mode='bass_swap')
        narrow = envelopes(10000, mode='bass_swap', melody_span=.30)
        threshold = 10**(-20/20)
        def overlap(env):
            return np.mean((env['a_inst']>threshold)&(env['b_inst']>threshold))
        self.assertLess(overlap(narrow), overlap(wide)/2.)
        self.assertEqual(narrow['a_inst'][0], 1.)
        self.assertEqual(narrow['b_inst'][-1], 1.)

    def test_mid_carve_leaves_beat_and_endpoints_untouched(self):
        sr, n = 8000, 32000
        y = tone(1000., sr, n)
        env = envelopes(n, mode='bass_swap', melody_span=.30)
        carved = carve_other(y, sr, env)
        self.assertTrue(np.array_equal(carved[:int(.35*n)], y[:int(.35*n)]))
        self.assertTrue(np.array_equal(carved[int(.65*n):], y[int(.65*n):]))
        sl = slice(n//2-50, n//2+50)
        gain_db = 10*np.log10(np.mean(carved[sl]**2)/np.mean(y[sl]**2))
        self.assertAlmostEqual(gain_db, -2., delta=.03)
        self.assertTrue(np.array_equal(carve_other(y, sr, env, 0.), y))

    def test_new_curve_fields_round_trip_and_old_arrays_still_load(self):
        y = tone(100., 8000, 32000)
        curves = compute_curves(y, 8000, np.array([0., 2., 4.]))
        restored = curves_from_arrays(curves_to_arrays(curves))
        self.assertEqual(restored.harmonic_chroma.shape, (2, 12))
        self.assertTrue(np.array_equal(restored.beat_db, curves.beat_db))
        old = curves_to_arrays(curves)
        for key in ('beat_db', 'harmonic_chroma', 'harmonic_db'):
            old.pop(key)
        self.assertIsNone(curves_from_arrays(old).beat_db)


class TestAcceptedRecipes(TestCase):
    def test_acceptance_persists_timing_fixes_and_only_matches_same_source_clips(self):
        a = 'Ice Frozen Wrist (Explicit) - Judeo'
        b = 'Travis Scott-《goosebumps》'
        import json
        meta = json.loads((Path(__file__).resolve().parents[1]/'data/listening-feedback.json').read_text())
        row = next(r for s in meta['sessions'] if s['baseline']=='playlist_v61_feedback'
                   for r in s['observations'] if r['transition']==17)
        recipe = row['render_recipe']
        ca, cb = Clip(*recipe['a_clip'], 50), Clip(*recipe['b_clip'], 50)
        self.assertFalse(reported_issues(a, b))
        plan = accepted_recipe(a, b, ca, cb, 0.)
        self.assertAlmostEqual(plan['b_vocal_pickup_sec'], 1.76)
        self.assertIsNone(accepted_recipe(a, b, Clip(ca.start, ca.end+3., 51), cb, 0.))
        self.assertIsNone(accepted_recipe(a, b, ca, cb, plan['ramp_at']+1.))
