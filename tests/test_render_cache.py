"""重复渲染必须复用相同输入，任何样本、映射或变速器变化都要重新处理。"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj import render, render_cache, tempo
from autodj.performance import Performance


class TestRenderCache(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = root / 'render'
        self.exe = root / 'rubberband'
        self.exe.write_bytes(b'first')
        self.enterContext(patch.dict(os.environ, AUTODJ_RENDER_CACHE_DIR=str(self.store),
                                    AUTODJ_RENDER_CACHE_MB='1'))
        self.enterContext(patch.object(render_cache.shutil, 'which', return_value=str(self.exe)))
        self.enterContext(patch.object(render_cache.shutil, 'disk_usage',
                                       return_value=SimpleNamespace(free=4 * 2**30)))
        self.stats = self.enterContext(Performance().collect())
        self.calls = []

        def compute(audio, sr, frames, mapping):
            self.calls.append(frames)
            return audio[:frames].copy()

        self.enterContext(patch.object(tempo, 'process', compute))
        self.source = np.random.default_rng(88).normal(0., .15, (2000, 2)).astype('f')
        self.mapping = np.array([[0, 0], [900, 901], [2000, 1999]], dtype=np.int64)

    def stretch(self, **change):
        args = dict(audio=self.source, sr=44100, frames=1999, mapping=self.mapping)
        return render_cache.stretch(**(args | change))

    def files(self):
        return list(self.store.glob('r3-*.f32'))

    def test_exact_hit_is_independent_writable_and_keeps_voice_budget(self):
        with patch.object(render_cache, 'time') as clock:
            clock.monotonic.side_effect = [5., 7.5]
            original = self.stretch()
        original[:] = 0.
        cost = render_cache.StretchTiming()
        hit = self.stretch(timing=cost)
        self.assertEqual(hit.tobytes(), self.source[:1999].tobytes())
        hit[:] = 0.
        np.testing.assert_array_equal(self.stretch(), self.source[:1999])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(cost.uncached_sec, 2.5)
        self.assertEqual(self.stats.snapshot()['counts']['render_cache_hit'], 2)

    def test_one_bit_or_one_frame_changes_identity(self):
        self.stretch()
        x, m = self.source.copy(), self.mapping.copy()
        x.view('u4')[100, 1] ^= 1
        m[1, 1] += 1
        for options in (dict(audio=x), dict(mapping=m), dict(sr=48000),
                        dict(audio=self.source[:, 0]), dict(frames=1998)):
            self.stretch(**options)
        self.stretch()
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(self.stats.snapshot()['counts']['render_cache_hit'], 1)

    def test_executable_and_processor_change_invalidate(self):
        self.stretch()
        self.exe.write_bytes(b'new binary')
        self.stretch()
        self.assertEqual(len(self.calls), 2)

        def changed(audio, sr, frames, mapping):
            return -audio[:frames]

        with patch.object(tempo, 'process', changed):
            np.testing.assert_array_equal(self.stretch(), -self.source[:1999])
        self.assertEqual(len(self.files()), 3)

    def test_truncated_bit_flipped_and_wrong_entry_recomputed(self):
        expected = self.stretch().tobytes()
        path, = self.files()
        self.stretch(audio=-self.source)
        other, = [f for f in self.files() if f != path]
        damaged = bytearray(path.read_bytes())
        damaged[-3] ^= 1
        for data in (damaged, damaged[:-1], other.read_bytes()):
            path.write_bytes(data)
            self.assertEqual(self.stretch().tobytes(), expected)
            self.assertEqual(self.stretch().tobytes(), expected)
        self.assertEqual(self.stats.snapshot()['counts']['render_cache_invalid'], 3)
        self.assertEqual(len(self.calls), 5)

    def test_unwritable_cache_low_space_and_disabled_are_optional(self):
        with patch.object(render_cache.shutil, 'disk_usage', return_value=SimpleNamespace(free=1)):
            self.stretch()
        self.assertFalse(self.files())
        with patch.object(Path, 'replace', side_effect=PermissionError()):
            self.stretch()
        self.assertFalse(self.files())
        self.assertFalse(list(self.store.glob('.r3-*')))
        self.stretch()
        for size in ('0', '-1', 'invalid'):
            with patch.dict(os.environ, AUTODJ_RENDER_CACHE_MB=size):
                self.stretch()
        with patch.object(render_cache.shutil, 'which', return_value=None):
            self.stretch()
        self.assertEqual(len(self.calls), 7)
        with patch.object(tempo, 'process', side_effect=RuntimeError('R3 failed')):
            with self.assertRaisesRegex(RuntimeError, 'R3 failed'):
                self.stretch()

    def test_capacity_evicts_only_own_least_recently_used_entries(self):
        self.store.mkdir()
        unrelated = self.store / 'notes.f32'
        unrelated.write_bytes(b'do not remove')
        limit = 2 * (render_cache._HEADER.size + self.source[:-1].nbytes)
        with patch.object(render_cache, '_limit', return_value=limit):
            self.stretch()
            first, = self.files()
            self.stretch(audio=-self.source)
            second, = [f for f in self.files() if f != first]
            os.utime(first, (1, 1))
            os.utime(second, (2, 2))
            self.stretch()
            self.stretch(sr=48000)
            self.assertTrue(first.exists())
            self.assertFalse(second.exists())
            self.assertEqual(unrelated.read_bytes(), b'do not remove')
            self.assertLessEqual(sum(f.stat().st_size for f in self.files()), limit)
        with patch.object(render_cache, '_limit', return_value=1):
            self.stretch(sr=22050)
            self.assertEqual(len(self.files()), 2)

    def test_parallel_publication_never_reads_partial_files(self):
        def job(index):
            sign = 1 if index % 2 == 0 else -1
            data = self.stretch(audio=self.source * sign)
            return data.tobytes() == (self.source[:1999] * sign).tobytes()

        with ThreadPoolExecutor(4) as pool:
            self.assertTrue(all(pool.map(job, range(32))))
        self.assertEqual(len(self.files()), 2)
        before = len(self.calls)
        self.assertTrue(job(0) and job(1))
        self.assertEqual(len(self.calls), before)

    def test_reuse_still_restores_level_and_honors_changed_phase_or_gain(self):
        ramp, tail = self.source[:1500], self.source[1500:]
        with patch.object(render, '_restore_level', wraps=render._restore_level) as restore:
            a = render._outgoing(ramp, tail, 8000, 1.05, 460)
            b = render._outgoing(ramp, tail, 8000, 1.05, 460)
            np.testing.assert_array_equal(np.concatenate(a), np.concatenate(b))
            self.assertEqual(restore.call_count, 2)
            self.assertEqual(len(self.calls), 1)
            render._outgoing(ramp, tail, 8000, 1.05, 460, shift_sec=.001)
            render._outgoing(ramp, tail * .99, 8000, 1.05, 460)
            render._outgoing(ramp, tail, 8000, 1., 500)
            self.assertEqual(len(self.calls), 3)
