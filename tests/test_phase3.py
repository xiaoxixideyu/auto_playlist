"""逐帧短句、无曲名依赖与纯人声回声的对照。"""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj.blend import envelopes, vocal_echo_wet
from autodj.clip import Clip
from autodj.handoff import vocal_events
from autodj.preferences import pair_rejected, preference_scope, reported_issues
from autodj.render import refine_phrase_transition, render
from test_invariants import mk_curves, mk_grid


def curve(active):
    c=mk_curves(40)
    c.frame_t=(np.arange(2400)+.5)*.05
    c.frame_vocal=np.full(2400,-60.)
    for start,end in active:
        c.frame_vocal[(c.frame_t>=start)&(c.frame_t<end)]=-18.
    return c


def track(name, active):
    return SimpleNamespace(name=name,curves=curve(active),grid=mk_grid(np.arange(41)*3.))


class TestGeneralPhrase(TestCase):
    def test_short_tail_is_a_real_event_even_when_head_window_median_is_quiet(self):
        c=curve([(5.,6.3)])
        event=vocal_events(c,6.,10.)
        self.assertTrue(event['active'])
        self.assertEqual(event['phase'],'clearing')
        self.assertAlmostEqual(event['last_sec'],.3)
        c.frame_vocal[:]=-60.;c.frame_vocal[120]=-10.
        self.assertFalse(vocal_events(c,6.,10.)['active'])

    def test_new_names_receive_pickup_and_breath_without_feedback(self):
        a=track('previously unheard A',[(10.,12.5)])
        b=track('previously unheard B',[(10.8,14.),(15.,18.)])
        p={'t_exit':12.,'b_start':12.,'b_bar':3.,'a_fade_sec':12.,'ratio':1.,
           'fade':4,'tech':'vocal_handoff','b_delay_sec':3.,'a_vocal_end_sec':.5}
        with preference_scope(False):
            result=refine_phrase_transition(a,b,Clip(0.,100.,33),p,0.,0.,(0.,0.),(0.,0.))
        self.assertGreater(result['b_vocal_pickup_sec'],1.)
        self.assertFalse(result['entry_uncertain'])
        start=result['b_delay_sec']-result['b_vocal_pickup_sec']
        self.assertGreaterEqual(start-result['a_vocal_end_sec'],.75)
        # 改名字不会改变任何决策。
        a.name,b.name='another A','another B'
        self.assertEqual(result,refine_phrase_transition(a,b,Clip(0.,100.,33),p,0.,0.,(0.,0.),(0.,0.)))

    def test_real_instrumental_intro_carries_a_tail_on_b_beat(self):
        a=track('A',[(10.,13.6)])
        b=track('B',[(16.,20.)])
        p={'t_exit':12.,'b_start':12.,'b_bar':3.,'a_fade_sec':12.,'ratio':1.,
           'fade':4,'tech':'bass_swap'}
        result=refine_phrase_transition(a,b,Clip(0.,100.,33),p,0.,0.,(0.,0.),(0.,0.))
        self.assertEqual(result['tech'],'vocal_over_beat')
        self.assertEqual(result['b_delay_sec'],0.)
        env=envelopes(12000,sr=1000,mode=result['tech'],swap=result['swap'],
                      a_vocal_end=result['a_vocal_end_sec']/12,
                      b_vocal_start=result['b_vocal_start_sec']/12)
        self.assertGreater(env['a_vocal'][1500],.99)
        self.assertGreater(env['b_vocal'][4000],.99)
        self.assertEqual(env['b_vocal'][3000],0.)

    def test_continuous_exit_uses_echo_and_does_not_claim_natural_release(self):
        a=track('A',[(0.,120.)]);b=track('B',[(0.,120.)])
        p={'t_exit':12.,'b_start':12.,'b_bar':3.,'a_fade_sec':12.,'ratio':1.,
           'fade':4,'tech':'echo_throw'}
        result=refine_phrase_transition(a,b,Clip(0.,100.,33),p,0.,0.,(0.,0.),(0.,0.))
        self.assertEqual(result['tech'],'vocal_echo_out')
        self.assertIsNone(result['a_vocal_event']['release_sec'])
        self.assertTrue(result['entry_uncertain'])

    def test_no_preferences_really_disables_veto_and_previous_issue_records(self):
        a='Young Thug - Hot ft. Gunna & Travis Scott (Remix)'
        b='Anderson .Paak - TINTS ft. Kendrick Lamar (Official Lyric Video)'
        self.assertTrue(pair_rejected(a,b))
        with preference_scope(False):
            self.assertFalse(pair_rejected(a,b))
            self.assertFalse(reported_issues(a,b))
            with preference_scope(True):
                self.assertTrue(pair_rejected(a,b))
            self.assertFalse(pair_rejected(a,b))
        self.assertTrue(pair_rejected(a,b))


class TestVocalEcho(TestCase):
    def test_echo_is_on_beats_band_limited_and_has_no_dry_copy(self):
        sr=8000;v=np.zeros((sr*2,2),dtype=np.float32)
        v[int(1.8*sr)]=.1
        wet=vocal_echo_wet(v,sr,.5,tail_sec=1.)
        self.assertEqual(float(np.max(np.abs(wet[:int(2.3*sr)]))),0.)
        self.assertGreater(float(np.max(np.abs(wet[int(2.3*sr):int(2.31*sr)]))),.001)
        self.assertGreater(float(np.max(np.abs(wet[int(2.8*sr):int(2.81*sr)]))),.0001)
        self.assertEqual(float(np.max(np.abs(wet[-1]))),0.)
        self.assertFalse(np.any(vocal_echo_wet(np.zeros_like(v),sr,.5,tail_sec=1.)))

    def test_real_render_keeps_echo_in_b_tail_and_never_echoes_drums(self):
        sr,n=4000,80*4000
        sources=[np.zeros((n,2),dtype=np.float32) for _ in range(2)]
        tracks=[SimpleNamespace(name=name,audio=y,sr=sr,loudness=-20.,
                                grid=mk_grid(np.arange(41)*2.),curves=mk_curves(40,bar_len=2.))
                for name,y in zip(('A','B'),sources)]
        p={'ramp_at':20.,'t_exit':36.,'a_bar':2.,'b_bar':2.,'b_start':0.,
           'bars':8,'fade':4,'ratio':1.,'bpm_from':120.,'bpm_to':120.,
           'tech':'vocal_echo_out','a_fade_sec':8.,'a_vocal_end_sec':7.8,
           'b_delay_sec':4.,'vocal_effect':'echo','echo_tail_sec':1.}
        def run(stem):
            def sliced(path,audio,rate,start,end):
                seg=audio[int(start*rate):int(end*rate)]
                return {k:seg.copy() if k==stem else np.zeros_like(seg)
                        for k in ('vocals','bass','drums','other')}
            with patch('autodj.render.slice_stems',side_effect=sliced), \
                 patch('autodj.render._match_gains',return_value=[1.,1.]), \
                 patch('autodj.render.vocal_lift',return_value=[(0.,0.),(0.,0.)]), \
                 patch('autodj.render._normalize',side_effect=lambda y,*args:y):
                return render(tracks,[0,1],[Clip(0.,80.,40)]*2,[Path('A'),Path('B')],
                              plans=[p],tease=False)
        sources[0][int(43.7*sr)]=.1
        voices,tr=run('vocals')
        self.assertGreater(float(np.max(np.abs(voices[int(44.19*sr):int(44.3*sr)]))),.001)
        self.assertEqual(tr[0].crossfade_end,44.)
        self.assertEqual(tr[0].echo_tail_sec,1.)
        self.assertEqual(float(np.max(np.abs(voices[45*sr:46*sr]))),0.)
        drums,_=run('drums')
        self.assertEqual(float(np.max(np.abs(drums[44*sr:45*sr]))),0.)
