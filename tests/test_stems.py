"""对照 Demucs 自带入口和整轨编码，验证分轨的冷、热两条路径。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Event
from unittest import SkipTest, TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from autodj.analyze import stems


class TestSeparator(TestCase):
    @classmethod
    def setUpClass(cls):
        import demucs
        import torch
        from demucs.apply import BagOfModels

        if getattr(demucs, '__version__', None) != '4.1.0':
            raise SkipTest('单模型优化只用于 Demucs 4.1.0')

        # 只替换网络，真实的分段、重叠、随机平移和集成由库执行。无需下载权重。
        class Network(torch.nn.Module):
            samplerate = 44100
            segment = .05
            audio_channels = 2
            sources = ['drums', 'bass', 'other', 'vocals']

            def __init__(self):
                super().__init__()
                self.gain = torch.nn.Parameter(torch.tensor(1.3))

            def valid_length(self, length):
                return int(self.samplerate * self.segment)

            def forward(self, x):
                return torch.stack([x * self.gain, -x, x.roll(3, -1), x.flip(-1)], dim=1)

        cls.Network = Network
        cls.Bag = BagOfModels
        cls.torch = torch

    def separator(self, bag):
        with patch('demucs.api.get_model', return_value=bag):
            return stems._LockedSeparator('cpu')

    def test_single_matches_library_at_shift_limits_and_partial_last_segment(self):
        torch = self.torch
        sep = self.separator(self.Bag([self.Network()]))
        self.assertIsNotNone(sep._single)
        rng = np.random.default_rng(3)
        signal = torch.from_numpy(rng.normal(.02, .5, (2, 9031)).astype('f'))
        for offset, wav in [(0, signal), (22050, signal), (333, torch.zeros(2, 97))]:
            before = wav.clone()
            with self.subTest(offset=offset), patch('random.randint', return_value=offset) as shift:
                _, expected = sep._inner.separate_tensor(wav, 44100)
                shift.reset_mock()
                original, actual = sep.separate_tensor(wav, 44100)
                shift.assert_called_once_with(0, 22050)
                self.assertIs(original, wav)
                self.assertTrue(torch.equal(before, wav))
                self.assertEqual(actual.keys(), expected.keys())
                for name, samples in expected.items():
                    self.assertEqual(actual[name].numpy().tobytes(), samples.numpy().tobytes())

    def test_other_models_and_inputs_use_library(self):
        wav = self.torch.zeros(2, 128)
        for bag, sr in [(self.Bag([self.Network(), self.Network()]), 44100),
                        (self.Bag([self.Network()], [[1., 2., 1., 1.]]), 44100),
                        (self.Bag([self.Network()]), 48000)]:
            sep = self.separator(bag)
            with patch.object(sep._inner, 'separate_tensor') as fallback:
                self.assertIs(sep.separate_tensor(wav, sr), fallback.return_value)
                fallback.assert_called_once_with(wav, sr)

    def test_unverified_version_keeps_original_separator(self):
        with patch('demucs.__version__', 'other'):
            sep = self.separator(self.Bag([self.Network()]))
        wav = self.torch.zeros(2, 128)
        with patch.object(sep._inner, 'separate_tensor') as fallback:
            sep.separate_tensor(wav, 44100)
            fallback.assert_called_once_with(wav, 44100)

    def test_separate_preserves_raw_samples_and_reloads_quantized_stems(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        song = root / 'song.wav'
        song.touch()
        sep = self.separator(self.Bag([self.Network()]))
        audio = np.random.default_rng(23).normal(.05, .23, (9901, 2)).astype('f')
        audio.setflags(write=False)
        self.addCleanup(random.setstate, random.getstate())
        random.seed(170)
        _, reference = sep._inner.separate_tensor(self.torch.from_numpy(audio.T.copy()), 44100)
        next_state = random.getstate()
        random.seed(170)
        with (patch.object(stems, 'STEM_DIR', root), patch.object(stems, '_separator', return_value=sep) as load):
            cold = stems.separate(song, audio, 44100)
            warm = stems.separate(song, audio, 44100)
            load.assert_called_once_with()
            self.assertEqual(next_state, random.getstate())
            stored = stems.slice_stems(song, audio, 44100, 0, 1.)
        for name in stems.STORED:
            np.testing.assert_array_equal(cold[name], reference[name].numpy().T)
            np.testing.assert_array_equal(warm[name], stored[name])
        self.assertFalse(np.array_equal(cold['vocals'], warm['vocals']))
        for parts in (cold, warm):
            np.testing.assert_array_equal(parts['instrumental'], audio - parts['vocals'])
            np.testing.assert_array_equal(parts['other'], parts['instrumental'] - parts['bass'] - parts['drums'])


class TestStemCache(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(stems, '_BLOCK_FRAMES', 4096))
        self.n = 2 * 4096 + 7
        x = np.random.default_rng(20).uniform(-1., 1., (2, self.n)).astype('f').T
        x[-1, 0] = -2.75  # 峰值在短尾块，前两块也必须用它归一
        x.setflags(write=False)
        self.parts = dict(vocals=x, bass=np.zeros_like(x), drums=-x[::-1] * .1)

    def test_parallel_and_serial_match_whole_track_bytes_and_samples(self):
        peaks = {}
        for name, y in self.parts.items():
            peaks[name] = float(np.abs(y).max()) or 1.
            sf.write(self.directory / f'{name}.flac', y / peaks[name], 44100, subtype='PCM_16')
        for workers in (1, 2, 3):
            with self.subTest(workers=workers), patch.object(stems, 'worker_limit', return_value=workers):
                d = self.directory / str(workers)
                stems._store(d, self.parts)
                self.assertEqual((d / 'meta.json').read_text(), json.dumps({'peak': peaks}))
                actual = stems._load_cached(d, self.n)
                for name in stems.STORED:
                    path = self.directory / f'{name}.flac'
                    self.assertEqual(path.read_bytes(), (d / path.name).read_bytes())
                    data, _ = sf.read(path, dtype='float32')
                    np.testing.assert_array_equal(actual[name], data * peaks[name])

    def test_failed_encode_does_not_publish_or_damage_existing_cache(self):
        d = self.directory / 'existing'
        stems._store(d, self.parts)
        before = {p.name: p.read_bytes() for p in d.iterdir()}
        write = stems._write_flac

        def fail_bass(path, y):
            if path.stem == 'bass':
                raise OSError('disk full')
            return write(path, y)

        fresh = self.directory / 'new'
        with patch.object(stems, '_write_flac', side_effect=fail_bass):
            for directory in (fresh, d):
                with self.assertRaises(OSError):
                    stems._store(directory, {k: -v for k, v in self.parts.items()})
        self.assertEqual(list(fresh.iterdir()), [])
        self.assertEqual({p.name: p.read_bytes() for p in d.iterdir()}, before)

    def test_reader_waits_for_matching_metadata_during_publish(self):
        d = self.directory
        stems._store(d, self.parts)
        ready = d / 'meta.json'
        waiting = Event()
        lock = fcntl.flock

        def observe(fd, mode):
            if mode == fcntl.LOCK_SH:
                waiting.set()
            return lock(fd, mode)

        with ThreadPoolExecutor(1) as pool, patch.object(fcntl, 'flock', side_effect=observe):
            with stems._cache_lock(d, fcntl.LOCK_EX):
                pending = ready.rename(d / 'pending.json')
                reader = pool.submit(stems._load_cached, d, self.n)
                self.assertTrue(waiting.wait(3))
                self.assertFalse(reader.done())
                pending.rename(ready)
            self.assertIsNotNone(reader.result(timeout=5))

    def test_short_or_wrong_rate_cache_is_a_miss(self):
        stems._store(self.directory, self.parts)
        path = self.directory / 'vocals.flac'
        for sr, n in [(44100, self.n - 1), (48000, self.n)]:
            sf.write(path, self.parts['vocals'][:n], sr)
            self.assertIsNone(stems._load_cached(self.directory, self.n))
        path.write_bytes(b'broken')
        self.assertIsNone(stems._load_cached(self.directory, self.n))
