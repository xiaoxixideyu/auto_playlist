"""性能改动的等价性与对照。避免对运行机器的瞬时速度做断言。"""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pyloudnorm
import soundfile as sf

from autodj import cache, clip_cache, io, mastering, pipeline, types
from autodj.analyze import asr_phrases, stems
from autodj.clip import Clip
from autodj.handoff import double_drop_cost, entry_gain, short_peak_level
from autodj.live import prefetch
from autodj.render import _clip_lufs, _PlanMeasurements, render
from autodj.types import TrackAnalysis
from test_invariants import mk_curves, mk_grid


class TestPlanMeasurements(TestCase):
    def setUp(self):
        self.audio = np.full((9600, 2), .1, dtype='f')
        self.grid = mk_grid(np.arange(49)*2.)
        self.a, self.b = [TrackAnalysis(name, self.audio*gain, 100, self.grid, -14.,
                                        curves=mk_curves(48, 2.))
                          for name, gain in [('A', 1.), ('B', .1)]]

    def test_only_same_audio_grid_and_window_share_beat_alignment(self):
        from copy import copy
        measurements = _PlanMeasurements()
        with patch('autodj.render.local_beat_alignment', return_value=(.4, 1.)) as align:
            self.assertTrue(measurements.off_beat(self.a, 0., 8.))
            self.assertTrue(measurements.off_beat(copy(self.a), 0., 8.))
            align.assert_called_once()
            shifted = copy(self.a)
            shifted.grid = mk_grid(self.grid.bars + .25)
            align.return_value = (1., .4)
            for track, end in ((shifted, 8.), (self.b, 8.), (self.a, 8.01)):
                self.assertFalse(measurements.off_beat(track, 0., end))
            self.assertFalse(_PlanMeasurements().off_beat(self.a, 0., 8.))
            self.assertEqual(align.call_count, 5)

    def test_window_peaks_are_reused_but_gain_decisions_are_recomputed(self):
        measurements = _PlanMeasurements()
        def cost(db, **kwargs):
            return double_drop_cost(self.a, self.b, 20., 4., 2., 2., 8., 4, 0., db,
                                    (0., 0.), (0., 0.), **kwargs)
        with patch('autodj.render.short_peak_level', wraps=short_peak_level) as peak:
            quiet = cost(0., peak_level=measurements.peak_level)
            loud = cost(20., peak_level=measurements.peak_level)
            self.assertEqual(peak.call_count, 2)
        self.assertGreater(quiet, loud)
        self.assertEqual((quiet, loud), (cost(0.), cost(20.)))

    def test_phrase_phase_depends_on_curves_and_both_clip_edges(self):
        measurements = _PlanMeasurements()
        with patch('autodj.render.phrase_offset', side_effect=range(4)) as phase:
            for _ in range(2):
                self.assertEqual(measurements.offset(self.a.curves, Clip(2., 82., 40)), 0)
            self.assertEqual(measurements.offset(self.a.curves, Clip(0., 82., 41)), 1)
            self.assertEqual(measurements.offset(self.a.curves, Clip(2., 84., 41)), 2)
            self.assertEqual(measurements.offset(self.b.curves, Clip(2., 82., 40)), 3)
            self.assertEqual(phase.call_count, 4)


class TestClipMeasurements(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(cache, 'CACHE_DIR', root))
        self.enterContext(patch.object(clip_cache, '_TIMBRE_CACHE', {}))
        path = root / 'song.wav'
        path.touch()
        self.sr = 44100
        self.clip = Clip(0., 2., 1)
        audio = np.random.default_rng(11).normal(0., .12, (3*self.sr, 2)).astype('f')
        self.track = TrackAnalysis('song', audio, self.sr, mk_grid([0., 2.]), -18., source_path=path)

    def test_timbre_disk_hit_and_one_frame_or_recording_change(self):
        t = self.track
        expected = clip_cache.clip_timbre(t, self.clip)
        clip_cache._TIMBRE_CACHE.clear()
        with patch.object(clip_cache, 'extract_transition_features',
                          wraps=clip_cache.extract_transition_features) as compute:
            np.testing.assert_array_equal(clip_cache.clip_timbre(t, self.clip), expected)
            compute.assert_not_called()
            clip_cache.clip_timbre(t, Clip(1 / self.sr, 2., 1))
            other = TrackAnalysis(t.name, -t.audio, t.sr, t.grid, t.loudness, source_path=t.source_path)
            clip_cache.clip_timbre(other, self.clip)
            self.assertEqual(compute.call_count, 2)

    def test_levels_restore_every_window_and_recover_from_corruption(self):
        t, clip = self.track, self.clip
        t.audio[:t.sr] = 0.
        meter = pyloudnorm.Meter(t.sr)
        lufs = _clip_lufs(t, clip, meter)
        first, t.levels = t.levels, None
        self.assertTrue(np.isneginf(first.momentary[0]))
        with patch.object(meter, 'integrated_loudness', wraps=meter.integrated_loudness) as measure:
            self.assertEqual(_clip_lufs(t, clip, meter), lufs)
            measure.assert_not_called()
            for field in ('power', 'momentary'):
                np.testing.assert_array_equal(getattr(t.levels, field), getattr(first, field))
            file = next(cache.CACHE_DIR.glob('clip_levels-*.npz'))
            np.savez(file, power=first.power, momentary=np.array([np.nan]), lufs=lufs)
            t.levels = None
            self.assertEqual(_clip_lufs(t, clip, meter), lufs)
            np.testing.assert_array_equal(t.levels.momentary, first.momentary)
            file.write_bytes(b'truncated')
            t.levels = None
            self.assertEqual(_clip_lufs(t, clip, meter), lufs)
            _clip_lufs(t, Clip(0., 2. + 1.5/t.sr, 1), meter)
            self.assertEqual(measure.call_count, 3)
        t.levels = None
        _clip_lufs(t, clip, pyloudnorm.Meter(t.sr, block_size=.2))
        self.assertGreater(len(t.levels.momentary), len(first.momentary))

    def test_vocal_only_reads_one_flac_with_identical_gain_and_edges(self):
        t = self.track
        with patch.object(stems, 'STEM_DIR', cache.CACHE_DIR / 'stems'):
            stems._store(stems._dir(t.source_path),
                         {name: t.audio * scale for name, scale in zip(stems.STORED, (3., .4, .2))})
            args = (t.source_path, t.audio, t.sr, .12345, t.duration + 1.)
            full = stems.slice_stems(*args)
            with patch.object(sf, 'read', wraps=sf.read) as read:
                np.testing.assert_array_equal(stems.slice_vocals(*args), full['vocals'])
                self.assertEqual([c.args[0].name for c in read.call_args_list], ['vocals.flac'])

    def test_cold_analysis_overlaps_only_cpu_work_and_preserves_curves(self):
        t = self.track
        caller = get_ident()
        measuring, separating = Event(), Event()
        features = pipeline.extract_transition_features

        def separate(path, audio, sr):
            self.assertEqual(get_ident(), caller)
            self.assertIs(audio, t.audio)
            separating.set()
            self.assertTrue(measuring.wait(3))
            return None

        def spectrum(*args):
            self.assertNotEqual(get_ident(), caller)
            measuring.set()
            self.assertTrue(separating.wait(3))
            return features(*args)

        args = (t.source_path, t.audio, t.sr, t.grid, pyloudnorm.Meter(t.sr))
        with (patch.object(pipeline, 'has_stems', return_value=False),
              patch.object(pipeline, 'worker_limit', return_value=1) as workers,
              patch.object(pipeline, 'separate', return_value=None),
              patch.object(cache, 'save') as save):
            serial = pipeline._rest(*args)
            workers.return_value = 2
            with (patch.object(pipeline, 'separate', side_effect=separate),
                  patch.object(pipeline, 'extract_transition_features', side_effect=spectrum)):
                parallel = pipeline._rest(*args)
            self.assertEqual(save.call_count, 2)
        self.assertEqual(serial[0], parallel[0])
        np.testing.assert_array_equal(serial[1], parallel[1])
        for k, field in vars(serial[2]).items():
            np.testing.assert_array_equal(field, getattr(parallel[2], k))

    def test_prefetched_analysis_matches_normal_path_and_hashes_pcm_once(self):
        t = self.track
        path = t.source_path
        with (patch.object(pipeline, 'analyze_beats_file', return_value=t.grid),
              patch.object(pipeline, 'separate', return_value=None)):
            expected = pipeline.analyze_track(path, t.sr, pyloudnorm.Meter(t.sr), audio=t.audio)
        sha = expected.pcm_sha256
        with (patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(io, 'load_audio', return_value=t.audio) as load,
              patch.object(types, 'pcm_fingerprint', wraps=types.pcm_fingerprint) as fingerprint,
              closing(prefetch.AudioPrefetch(t.sr)) as reader):
            reader.prime(path)
            reader.prime(path)
            result = reader.read(path)
            actual = result.track
            self.assertIs(actual.audio, result.audio)
            self.assertIs(actual.audio, t.audio)
            load.assert_called_once()
            fingerprint.assert_called_once()
            self.assertEqual(actual.pcm_sha256, sha)
            fingerprint.assert_called_once()
        for field in ('name', 'sr', 'source_path', 'loudness', 'timbre'):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
        for first, second in ((expected.grid, actual.grid), (expected.curves, actual.curves)):
            for field, value in vars(first).items():
                np.testing.assert_array_equal(value, getattr(second, field))

    def test_preanalysis_misses_never_compute_or_write(self):
        t = self.track
        path, grid = t.source_path, t.grid
        save = cache.save
        with (patch.object(cache, 'save') as write, patch.object(pipeline, 'analyze_beats_file') as beats,
              patch.object(pipeline, 'separate') as separate, patch.object(pipeline, 'compute_curves') as compute):
            def miss():
                self.assertIsNone(pipeline.cached_track(path, t.sr, t.audio))
            miss()
            save(path, 'grid', pipeline._GRID_V, {})
            miss()
            save(path, 'grid', pipeline._GRID_V, {'beats': grid.beats, 'bars': grid.bars},
                 {'bpm': grid.bpm, 'confidence': grid.confidence, 'source': grid.source})
            miss()
            arrays = dict(pipeline.curves_to_arrays(mk_curves(1, 2.)), timbre=np.ones(2))
            save(path, 'track', pipeline._TRACK_V, arrays, {'loudness': -14.}, cache.fingerprint(grid.bars + .1))
            miss()
            salt = cache.fingerprint(grid.bars)
            save(path, 'track', pipeline._TRACK_V, {'timbre': np.ones(2)}, {'loudness': -14.}, salt)
            miss()
            cache._key(path, 'track', pipeline._TRACK_V, salt).write_bytes(b'truncated')
            miss()
            for operation in (write, beats, separate, compute):
                operation.assert_not_called()

    def test_asr_and_boundary_refinement_share_one_decode(self):
        with (patch.object(asr_phrases, '_MEM_CACHE', {}),
              patch.object(asr_phrases, '_phrase_version', return_value='test'),
              patch.object(asr_phrases, 'slice_vocals', return_value=self.track.audio) as read,
              patch.object(asr_phrases, 'transcribe_vocal_stem', return_value=[]) as transcribe,
              patch.object(asr_phrases, 'refine_asr_segments', return_value={'starts': []}) as refine):
            asr_phrases.extract_track_asr_phrases(self.track)
            read.assert_called_once()
            self.assertIs(transcribe.call_args.args[0], refine.call_args.args[1])
            asr_phrases._MEM_CACHE.clear()
            asr_phrases.extract_track_asr_phrases(self.track)
            read.assert_called_once()


class TestAudioEquivalence(TestCase):
    def test_mono_matches_channel_mean_on_strided_audio(self):
        x = np.random.default_rng(23).standard_normal((2001, 4))
        for dtype in (np.float32, np.float64, np.int16):
            a = (x * 1000).astype(dtype)[::2, ::2]
            np.testing.assert_array_equal(io.to_mono(a), a.mean(axis=1))

    def test_entry_gain_matches_source_clock_across_delayed_start_and_release(self):
        sr, bar = 1000, 1.12345
        full = entry_gain(13000, sr, -3., bar, offset=-1.)
        self.assertEqual(full[0], full[999])
        self.assertLess(full[0], full[4000])
        np.testing.assert_array_equal(full[4000:], entry_gain(9000, sr, -3., bar, offset=3.))
        np.testing.assert_array_equal(full[10000:], 1.)
        np.testing.assert_array_equal(entry_gain(13000, sr, 0., bar), 1.)

    def test_limiter_interpolation_does_not_restart_at_chunk_boundaries(self):
        raw = np.ones(37219, dtype=np.float32)
        raw[[4092, 8194, 37218]] = [.8, .6, .95]
        single = mastering._smooth_gain(raw, 44100)
        self.assertLess(single[4096], 1.)
        with patch.object(mastering, '_CHUNK_FRAMES', 4096):
            np.testing.assert_array_equal(mastering._smooth_gain(raw, 44100), single)

    def test_consecutive_ramps_keep_the_global_frame_clock(self):
        sr = 1000
        grid = mk_grid(np.arange(21) * 3.)
        tracks = [TrackAnalysis(str(i), np.full((60*sr, 2), i/10., dtype='f'), sr, grid,
                                -14., curves=mk_curves(20)) for i in (1, 2, 3)]
        plan = dict(t_exit=36., ramp_at=12., a_bar=3., b_start=0., b_bar=3., bars=8,
                    fade=4, ratio=1., bpm_from=80., bpm_to=80., tech='blend', a_fade_sec=12.)
        with (patch('autodj.render._normalize', side_effect=lambda audio, *args: audio),
              patch('autodj.render._match_gains', return_value=[1.]*3)):
            audio, trans = render(tracks, [0, 1, 2], [Clip(0., 60., 20)]*3,
                                  plans=[plan, plan], stems=False)
        self.assertEqual([(t.ramp_start, t.at, t.crossfade_end) for t in trans],
                         [(12., 36., 48.), (48., 72., 84.)])
        self.assertEqual(len(audio), 132*sr)
        np.testing.assert_array_equal(audio[48*sr:72*sr], tracks[1].audio[12*sr:36*sr])
