"""独立交接预计算、真实增益回退与编码格式对照。"""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj import io, parallel, render
from autodj.clip import Clip
from autodj.performance import Performance, count
from autodj.types import TrackAnalysis
from test_invariants import mk_curves, mk_grid


class TestParallel(TestCase):
    def test_memory_pressure_reduces_concurrency(self):
        with (patch.object(parallel.sys, 'platform', 'darwin'),
              patch.object(parallel.os, 'sysconf', side_effect={'SC_PHYS_PAGES': 2**20,
                                                                'SC_PAGE_SIZE': 16384}.get),
              patch.object(parallel.subprocess, 'check_output', side_effect=[b'1', b'2', b'4'])):
            self.assertEqual([parallel._memory_limit() for _ in range(3)], [3, 2, 1])
        with (patch.object(parallel.sys, 'platform', 'linux'),
              patch.object(parallel.os, 'sysconf', side_effect=[2**17, 4096])):
            self.assertEqual(parallel._memory_limit(), 1)

    def test_budget_and_context(self):
        with (patch.object(parallel.os, 'cpu_count', return_value=10),
              patch.object(parallel, '_memory_limit', return_value=2),
              patch.dict(parallel.os.environ, AUTODJ_WORKERS='3')):
            self.assertEqual(parallel.worker_limit(), 2)
            with patch.dict(parallel.os.environ, AUTODJ_WORKERS='1'):
                self.assertEqual(parallel.worker_limit(), 1)
        barrier = Barrier(2, timeout=5)

        def run(i):
            count('sides')
            barrier.wait()
            return i

        with Performance().collect() as stats:
            self.assertEqual(parallel.together(lambda: run(1), lambda: run(2), enabled=True), (1, 2))
        self.assertEqual(stats.snapshot()['counts'], {'sides': 2})

    def test_parallel_encoding_matches_flac_source_including_partial_frame(self):
        if not shutil.which('ffmpeg'):
            self.skipTest('需要 FFmpeg')
        y = np.random.default_rng(32).normal(0., .25, (88595, 2)).astype('f')
        with TemporaryDirectory() as tmp:
            versions = []
            for workers in (1, 2):
                with patch.object(io, 'worker_limit', return_value=workers):
                    files = io.write_compressed(Path(tmp)/f'{workers}.wav', y)
                self.assertEqual([f.suffix for f in files], ['.flac', '.mp3'])
                versions.append([f.read_bytes() for f in files])
            self.assertEqual(versions[0], versions[1])

    def mix(self, workers, *, trim=0., ramp_at=15., fail=False):
        sr = 4000
        tracks = [TrackAnalysis(str(i), np.full((sr*80, 2), .03*i, dtype='f'), sr,
                                mk_grid(np.arange(41)*2.), -18., curves=mk_curves(40, 2.))
                  for i in (1, 2, 3)]
        plan = dict(t_exit=36., ramp_at=20., a_bar=2., b_start=0., b_bar=2., bars=8,
                    fade=4, ratio=1., bpm_from=120., bpm_to=120., tech='blend', a_fade_sec=8.)
        plans = [plan, dict(plan, ramp_at=ramp_at, ratio=1.05, a_fade_sec=8.4)]

        def read(path, audio, sr, start, end):
            wave = audio[int(start*sr):int(end*sr)]
            return {s: wave.copy() if s == 'other' else np.zeros_like(wave)
                    for s in ('bass', 'drums', 'vocals', 'other')}

        def stretch(ramp, tail, sr, ratio, n, **kwargs):
            # 固定的样本选择，只检查进来的 ramp 与衔接，不给单元测试增加 R3 依赖。
            return ramp, tail[:n]

        def prepare(pool, fn, *args):
            if fail:
                def unavailable():
                    raise RuntimeError('failed')
                return parallel.submit(pool, unavailable)
            return parallel.submit(pool, fn, *args)

        with (Performance().collect() as monitor,
              patch.object(render, 'worker_limit', return_value=workers),
              patch.object(render, 'has_stems', return_value=True),
              patch.object(render, 'submit', side_effect=prepare),
              patch.object(render, 'slice_stems', side_effect=read),
              patch.object(render, '_outgoing', side_effect=stretch),
              patch.object(render, '_normalize', side_effect=lambda x,*args:x),
              patch.object(render, '_match_gains', return_value=[1.]*3),
              patch.object(render, 'vocal_lift', return_value=[(0.,0.)]*3),
              patch.object(render, 'restrain_rendered_entry', return_value=trim)):
            audio, cue = render.render(tracks, [0,1,2], [Clip(0.,80.,40)]*3,
                                       [Path(a) for a in 'abc'], plans=plans)
        return audio, cue, monitor.snapshot()['counts']

    def test_reuse_or_recompute_on_trim_backtrack_and_worker_failure(self):
        for args, expected in [({}, {'parallel_hit': 1}),
                               ({'trim': -2.}, {'parallel_retry': 1}),
                               ({'ramp_at': 7.96}, {}),
                               ({'fail': True}, {'parallel_error': 1})]:
            with self.subTest(**args):
                audio, cue, _ = self.mix(1, **args)
                other, records, counts = self.mix(2, **args)
                self.assertEqual(counts, {'render_workers_2': 1, **expected})
                self.assertEqual(cue, records)
                np.testing.assert_array_equal(audio, other)
