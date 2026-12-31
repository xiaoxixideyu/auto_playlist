"""手动切歌、后台句界、预读和自动交接共用同一播放状态。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from autodj import render
from autodj.analyze import asr_phrases
from autodj.clip import Clip
from autodj.live import controller, prefetch
from autodj.live.audio_bridge import SoftClockBridge
from autodj.live.library import LibraryManager
from autodj.live.queue import TrackStatus
from autodj.live.renderer import HandoffChunk, render_first_deck
from autodj.performance import Performance
from autodj.phrases import _ASR_AUTO, asr_phrase_scope
from autodj.types import Transition
from test_invariants import mk_curves, mk_grid


class PlaybackClockTest(TestCase):
    def test_polling_advances_without_a_seek_and_preserves_fractional_frames(self):
        with patch('autodj.live.audio_bridge.time.monotonic_ns', return_value=0) as now:
            clock = SoftClockBridge(100)
            clock.splice(0, np.zeros((200, 2)))
            clock.play()
            for tick in range(101):
                now.return_value = tick * 1_000_000
                self.assertEqual(clock.telemetry['sample'], tick // 10)
            clock.pause()
            now.return_value += 3_000_000_000
            self.assertEqual(clock.telemetry['sample'], 10)
            clock.seek(190)
            clock.play()
            now.return_value += 50_000_000
            clock.splice(199, np.zeros((51, 2)))
            self.assertEqual(clock.telemetry['sample'], 195)
            now.return_value += 600_000_000
            self.assertEqual(clock.telemetry['sample'], 250)
            self.assertFalse(clock.telemetry['playing'])


class PrefetchTest(TestCase):
    def test_cached_phrases_are_ready_without_second_disk_access(self):
        track = SimpleNamespace(source_path=Path('offline.wav'), audio=np.zeros((1, 2)),
                                sr=44100, pcm_sha256='f' * 64)
        with (patch.object(asr_phrases, '_MEM_CACHE', {}),
              patch.object(asr_phrases.cache, 'load', side_effect=[FileNotFoundError(), ({}, {'ok': 1})]) as load):
            self.assertFalse(asr_phrases.has_cached_asr_phrases(track))
            self.assertTrue(asr_phrases.has_cached_asr_phrases(track))
            self.assertEqual(asr_phrases.extract_track_asr_phrases(track), {'ok': 1})
            self.assertEqual(load.call_count, 2)

    def test_only_next_file_and_invalidate_on_change(self):
        with TemporaryDirectory() as tmp:
            a, b, c = [Path(tmp) / name for name in 'abc']
            for path in (a, b, c):
                path.write_bytes(path.name.encode())

            def read(path, sr):
                return np.full((2, 2), path.stat().st_size, dtype='f')

            perf = Performance()
            with (perf.collect(), patch.object(prefetch.io, 'load_audio', side_effect=read) as load,
                  patch.object(prefetch.pipeline, 'cached_track', return_value=SimpleNamespace(pcm_sha256='old')),
                  patch.object(prefetch, 'worker_limit', return_value=2),
                  closing(prefetch.AudioPrefetch(44100)) as reader):
                np.testing.assert_array_equal(reader.read(a, lambda: b).audio, 1.)
                reader._job.result(timeout=3)
                self.assertEqual(load.call_count, 2)
                b.write_bytes(b'new recording')
                replaced = reader.read(b, lambda: c)
                np.testing.assert_array_equal(replaced.audio, len(b'new recording'))
                self.assertIsNone(replaced.track)
                np.testing.assert_array_equal(reader.read(c).audio, 1.)
                self.assertEqual(load.call_count, 4)
            self.assertEqual(perf.snapshot()['counts'], {'prefetch_stale': 1, 'prefetch_hit': 1,
                                                         'preanalyze_cached': 1})

    def test_retry_failed_decode_and_ignore_replaced_queue_head(self):
        attempts = []

        def read(path, sr):
            attempts.append(path)
            if path == b and attempts.count(b) == 1:
                raise OSError()
            return samples[path]

        perf = Performance()
        with (TemporaryDirectory() as tmp,
              perf.collect(),
              patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(prefetch.io, 'load_audio', side_effect=read),
              closing(prefetch.AudioPrefetch(44100)) as reader):
            a, b, c = [Path(tmp) / name for name in 'abc']
            samples = {p: np.full((2, 2), i, dtype='f') for i, p in enumerate((a, b, c))}
            for path in (a, b, c):
                path.touch()
            self.assertIs(reader.read(a, lambda: b).audio, samples[a])
            self.assertIs(reader.read(b, lambda: c).audio, samples[b])
            reader._job.result(timeout=3)
            self.assertIs(reader.read(a).audio, samples[a])
            self.assertCountEqual(attempts, [a, a, b, b, c])
            self.assertEqual(perf.snapshot()['counts'], {'prefetch_error': 1, 'prefetch_stale': 1})

    def test_inserted_song_does_not_wait_for_or_duplicate_next_decode(self):
        started, finish = Event(), Event()

        def read(path, sr):
            if path == b:
                started.set()
                finish.wait(5)
            return samples[path]

        with (TemporaryDirectory() as tmp, patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(prefetch.io, 'load_audio', side_effect=read) as load,
              closing(prefetch.AudioPrefetch(44100)) as reader, ThreadPoolExecutor(1) as pool):
            a, b = [Path(tmp) / name for name in 'ab']
            b.touch()
            samples = {a: np.zeros((2, 2), dtype='f'), b: np.ones((2, 2), dtype='f')}
            reader.prime(b)
            try:
                self.assertTrue(started.wait(2))
                self.assertIs(pool.submit(reader.read, a, lambda: b).result(2).audio, samples[a])
            finally:
                finish.set()
            self.assertIs(reader.read(b).audio, samples[b])
            self.assertEqual(load.call_count, 2)

    def test_next_decode_can_finish_first_without_changing_order(self):
        started, finish, second = Event(), Event(), Event()

        def read(path, sr):
            if path == a:
                started.set()
                finish.wait(5)
            else:
                second.set()
            return samples[path]

        with (TemporaryDirectory() as tmp, patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(prefetch.io, 'load_audio', side_effect=read),
              closing(prefetch.AudioPrefetch(44100)) as reader, ThreadPoolExecutor(1) as pool):
            a, b = [Path(tmp) / name for name in 'ab']
            a.touch()
            b.touch()
            samples = {a: np.zeros((2, 2), dtype='f'), b: np.ones((2, 2), dtype='f')}
            reader.prime(a)
            try:
                self.assertTrue(started.wait(2))
                current = pool.submit(reader.read, a, lambda: b)
                self.assertTrue(second.wait(2))
                self.assertFalse(current.done())
            finally:
                finish.set()
            self.assertIs(current.result(2).audio, samples[a])
            self.assertIs(reader.read(b).audio, samples[b])

    def test_no_worker_under_memory_pressure(self):
        audio = np.zeros((2, 2), dtype='f')
        with (patch.object(prefetch, 'worker_limit', return_value=1),
              patch.object(prefetch.io, 'load_audio', return_value=audio),
              patch.object(prefetch, 'submit') as submit,
              closing(prefetch.AudioPrefetch(44100)) as reader):
            self.assertIs(reader.read(Path('a'), lambda: Path('b')).audio, audio)
            submit.assert_not_called()

    def test_memory_pressure_stops_further_prefetch_but_keeps_current_result(self):
        with (TemporaryDirectory() as tmp,
              patch.object(prefetch, 'worker_limit', side_effect=[2, 1]),
              patch.object(prefetch.io, 'load_audio', return_value=np.zeros((2, 2), dtype='f')) as load,
              closing(prefetch.AudioPrefetch(44100)) as reader):
            a, b = [Path(tmp) / name for name in 'ab']
            a.touch()
            reader.prime(a)
            self.assertIs(reader.read(a, lambda: b).audio, load.return_value)
            load.assert_called_once_with(a, 44100)
            self.assertIsNone(reader._job)

    def test_worker_start_failure_never_drops_the_current_track(self):
        a, b = np.zeros((2, 2), dtype='f'), np.ones((2, 2), dtype='f')
        with (patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(prefetch.io, 'load_audio', side_effect=[a, b]),
              patch.object(prefetch, 'submit', side_effect=RuntimeError()),
              closing(prefetch.AudioPrefetch(44100)) as reader):
            self.assertIs(reader.read(Path('a'), lambda: Path('b')).audio, a)
            self.assertIs(reader.read(Path('b')).audio, b)


class ScheduleTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        lib = LibraryManager(config_dir=self.root/'config', downloads_dir=self.root/'downloads',
                             discover_dev_dirs=False)
        cls = controller.LiveDJController
        with patch.object(cls, '_scheduler_loop'), patch.object(cls, '_analyze_loop'):
            self.ctrl = ctrl = cls(sr=100, library_manager=lib, use_rust_engine=False,
                                   start_library_indexer=False)
            ctrl._analyze_thread.join(2)
            ctrl._scheduler_thread.join(2)
        self.addCleanup(ctrl.close)
        self.a, self.b = self.item('alpha'), self.item('bravo')
        ctrl.queue.playing = self.a
        ctrl.queue.cued = self.b
        self.a.status, self.b.status = TrackStatus.PLAYING, TrackStatus.CUED
        ctrl.deck_a = render_first_deck(self.a.track, self.a.path, self.a.clip, 1., (0., 0.))
        ctrl.audio.splice(0, ctrl.deck_a.audio)
        ctrl._user_paused = True
        ctrl.audio.seek(2400)  # 剩 76 秒，刚好足够两侧转写。
        tr = Transition('alpha', 'bravo', 94., 4, 2, 90., 90., 1., ramp_start=90., crossfade_end=98.)
        silence = np.zeros((400, 2), dtype='f')
        self.chunk = HandoffChunk(90., 9000, silence, silence, silence, tr, ctrl.deck_a)
        self.plan = self.enterContext(patch.object(controller, 'plan_transition', return_value={}))
        self.render = self.enterContext(patch.object(controller, 'render_handoff_segment', return_value=self.chunk))
        self.enterContext(patch.object(ctrl.queue, 'plan_mix_now', return_value=(self.b, {})))
        self.cached = set()
        self.enterContext(patch.object(controller, 'has_cached_asr_phrases',
                                       side_effect=lambda tr: tr.name in self.cached))

    def item(self, name):
        path = self.root / (name + '.mp3')
        path.touch()
        item = self.ctrl.queue.add_pending(path)
        item.track = SimpleNamespace(name=name, audio=np.zeros((10000, 2), dtype='f'),
                                     sr=100, source_path=path)
        item.clip = Clip(0., 100., 36)
        return item

    def test_manual_mix_wins_during_slow_transcription(self):
        ctrl = self.ctrl
        started, finish = Event(), Event()

        def slow(tr):
            started.set()
            finish.wait(5)
            self.cached.add(tr.name)

        with (patch.object(controller, 'extract_track_asr_phrases', side_effect=slow) as warm,
              patch.object(ctrl.audio, 'splice', wraps=ctrl.audio.splice) as splice,
              ThreadPoolExecutor(2) as pool):
            automatic = pool.submit(ctrl._tick_schedule)
            try:
                self.assertTrue(started.wait(3))
                manual = pool.submit(ctrl.mix_now).result(timeout=2)
                self.assertEqual(manual['status'], 'scheduled')
                self.assertIs(ctrl.pending_handoff, self.chunk)
            finally:
                finish.set()
            automatic.result(timeout=3)
            self.assertEqual(splice.call_count, 1)
            self.assertEqual(len(ctrl.transitions), 1)
            self.assertEqual(warm.call_count, 1)
            self.plan.assert_not_called()

    def test_annotated_recordings_never_need_whisper(self):
        def manual(track):
            self.assertFalse(_ASR_AUTO.get())
            return {'starts': []}

        with (asr_phrase_scope(True), patch.object(controller, 'recording', side_effect=manual),
              patch.object(controller, 'extract_track_asr_phrases') as warm):
            self.assertFalse(self.ctrl._prewarm_one())
            self.ctrl._tick_schedule()
            self.assertIs(self.ctrl.pending_handoff, self.chunk)
            warm.assert_not_called()
            self.assertTrue(_ASR_AUTO.get())

    def test_background_worker_warms_playing_and_cued_despite_backlog(self):
        ctrl = self.ctrl
        ctrl._analyze_queue.append(ctrl.queue.add_pending(self.root/'zz.mp3'))
        started, finish, done = Event(), Event(), Event()
        seen = []

        def warm(track):
            seen.append(track.name)
            started.set()
            finish.wait(5)
            self.cached.add(track.name)
            if len(seen) == 2:
                done.set()

        with patch.object(controller, 'extract_track_asr_phrases', side_effect=warm):
            ctrl._asr_thread = Thread(target=ctrl._asr_prewarm_loop, daemon=True)
            ctrl._asr_thread.start()
            try:
                self.assertTrue(started.wait(3))
                ctrl._tick_schedule()
                ctrl.audio.seek(3900)
                ctrl._tick_schedule()
                self.assertIsNone(ctrl.pending_handoff)
                self.assertEqual(ctrl.performance.snapshot()['counts']['asr_deferred'], 1)
                finish.set()
                self.assertTrue(done.wait(3))
                self.assertEqual(seen, ['alpha', 'bravo'])
                self.plan.side_effect = lambda *a, **kw: {'asr': _ASR_AUTO.get()}
                ctrl._tick_schedule()
                self.assertIs(ctrl.pending_handoff, self.chunk)
                self.assertEqual(self.plan.call_args.args[6], 43.5)
                self.assertTrue(self.render.call_args.args[6]['asr'])
            finally:
                finish.set()
                ctrl.close()
                ctrl._asr_thread.join(3)
                self.assertFalse(ctrl._asr_thread.is_alive())

    def test_deadline_during_background_work_preserves_render_margin(self):
        ctrl = self.ctrl
        ctrl._asr_thread = Thread()
        ctrl._tick_schedule()
        self.plan.assert_not_called()
        ctrl.audio.seek(8100)
        self.plan.side_effect = lambda *a, **kw: {'asr': _ASR_AUTO.get()}
        ctrl._tick_schedule()
        self.assertIs(ctrl.pending_handoff, self.chunk)
        self.assertFalse(self.render.call_args.args[6]['asr'])

    def test_feedback_uses_vocals_that_survived_render_checks(self):
        self.cached.update(('alpha', 'bravo'))
        self.plan.return_value = dict(a_vocal_end_sec=1., b_vocal_start_sec=2., b_vocal_pickup_sec=1.)
        tr = self.chunk.transition
        tr.vocal_exit = dict(phrase_end_sec=42.)
        tr.vocal_entry = dict(evidence='phrase_catalog', mix_sec=97.1)
        tr.a_vocal_end_sec, tr.b_vocal_start_sec, tr.b_vocal_pickup_sec = 1.7, 3., 0.
        with (patch.object(controller, 'extract_plan_features', return_value={'has_clean_exit': 1.}) as extract,
              patch.object(self.ctrl.critic, 'score_features', return_value=(.8, None, None))):
            self.ctrl._tick_schedule()
        played = extract.call_args.args[2]
        for key in ('vocal_exit', 'vocal_entry', 'a_vocal_end_sec', 'b_vocal_start_sec', 'b_vocal_pickup_sec'):
            self.assertEqual(played[key], getattr(tr, key))
        self.assertEqual(self.plan.return_value['a_vocal_end_sec'], 1.)
        self.assertEqual(self.ctrl.transitions[-1]['plan_features'], extract.return_value)

    def test_close_while_warming_discards_result(self):
        with patch.object(controller, 'extract_track_asr_phrases', side_effect=lambda tr: self.ctrl.close()):
            self.ctrl._tick_schedule()
        self.plan.assert_not_called()
        self.assertIsNone(self.ctrl.pending_handoff)

    def test_stable_preview_skips_repeated_sorts_and_rechecks_on_lock(self):
        ctrl = self.ctrl
        ctrl.queue.cued = None
        ctrl.queue.upcoming = [self.b]
        ctrl.audio.seek(0)
        self.cached.update(['alpha', 'bravo'])
        with patch.object(ctrl.queue, 'reorder_upcoming') as reorder:
            for _ in range(100):
                ctrl._tick_schedule()
            self.assertEqual(reorder.call_count, 1)
            ctrl.queue.upcoming.append(self.item('charlie'))
            ctrl._tick_schedule()
            ctrl.queue.pinned_next_id = self.b.id
            ctrl._tick_schedule()
            self.assertEqual(reorder.call_count, 3)
            self.assertIsNone(ctrl.queue.cued)
            ctrl.audio.seek(2200)
            ctrl._tick_schedule()
            self.assertEqual(reorder.call_count, 4)
            self.assertIs(ctrl.queue.cued, self.b)

    def _irregular_tail(self, *, unstable_entry=False):
        # A 前段有足够的稳定小节，末段交替出现长短小节。
        ctrl = self.ctrl
        a_gaps = [3.] * 32 + [2.25, 3.] * 20
        b_gaps = [3., 2.25] * 16 if unstable_entry else [3.] * 32
        for item, gaps in ((self.a, a_gaps), (self.b, b_gaps)):
            bars = np.r_[0., np.cumsum(gaps)]
            item.track.grid = mk_grid(bars, bpm=80.)
            item.track.curves = mk_curves(len(gaps))
            item.track.curves.bars = bars[:-1]
            item.track.audio = np.zeros((round(bars[-1] * ctrl.sr), 2), dtype='f')
            item.clip = Clip(0., float(bars[-1]), len(gaps))
        # 上一处交接后，本曲第 18 秒落在成品第 40 秒。
        deck = ctrl.deck_a
        deck.clip = self.a.clip
        deck.body_start_sec = deck.a_floor = 18.
        deck.body_start_frame = 18 * ctrl.sr
        deck.mix_body_start_sec = 40.
        deck.audio = self.a.track.audio[deck.body_start_frame:]
        ctrl.audio.splice(40 * ctrl.sr, deck.audio)
        ctrl.queue.cued = None
        self.b.status = TrackStatus.READY
        ctrl.queue.upcoming = [self.b]
        self.plan.side_effect = render.plan_transition
        self.enterContext(patch.object(ctrl.queue, 'reorder_upcoming'))

    def test_prepares_before_last_stable_exit_even_with_asr_pending(self):
        self._irregular_tail()
        ctrl = self.ctrl
        ctrl._asr_thread = Thread()
        ctrl.audio.seek(40 * ctrl.sr)
        ctrl._tick_schedule()
        self.assertIsNone(ctrl.queue.cued)
        ctrl.audio.seek(66 * ctrl.sr)  # 本地 44 秒，距最后一个可用 ramp 起点 16 秒
        ctrl._tick_schedule()
        self.assertIs(ctrl.pending_handoff, self.chunk)
        plan = self.render.call_args.args[6]
        self.assertGreaterEqual(plan['ramp_at'], 44. + 4.5)
        self.assertTrue(self.a.track.grid.tempo_stable(plan['ramp_at'], plan['t_exit'] + plan['a_fade_sec']))
        self.assertFalse(ctrl.queue.parked)

    def test_late_arrival_keeps_next_track_when_only_outgoing_grid_is_unstable(self):
        self._irregular_tail()
        ctrl = self.ctrl
        self.cached.update(('alpha', 'bravo'))
        other = self.item('charlie')
        ctrl.queue.upcoming.append(other)
        ctrl.queue.pinned_next_id = self.b.id
        ctrl.audio.seek(ctrl.audio.telemetry['total_samples'] - 78 * ctrl.sr)
        ctrl._tick_schedule()
        self.assertIs(ctrl.queue.cued, self.b)
        self.assertEqual(ctrl.pending_handoff.transition.tech, 'tail_crossfade')
        self.assertFalse(ctrl.queue.parked)
        self.assertEqual(ctrl.queue.upcoming, [other])
        ctrl._tick_schedule()
        self.assertEqual(len(ctrl.transitions), 1)
        self.plan.assert_called_once()

    def test_unstable_entry_does_not_trigger_outgoing_fallback(self):
        self._irregular_tail(unstable_entry=True)
        self.cached.update(('alpha', 'bravo'))
        self.ctrl.audio.seek(66 * self.ctrl.sr)  # A 仍有合格出口，只有 B 的入口不稳
        self.ctrl._tick_schedule()
        self.assertEqual(self.ctrl.queue.parked, [self.b])
        self.assertIn('过渡最终窗口速度不稳定', self.b.park_reason)
        self.assertIsNone(self.ctrl.pending_handoff)

    def test_failed_prewarm_yields_to_next_and_does_not_stall_handoff(self):
        ctrl = self.ctrl
        ctrl._asr_thread = Thread()
        with patch.object(controller, 'extract_track_asr_phrases', side_effect=OSError()) as warm:
            ctrl._rendering_handoff = True
            self.assertFalse(ctrl._prewarm_one())
            ctrl._rendering_handoff = False
            self.assertTrue(ctrl._prewarm_one())
            self.assertTrue(ctrl._prewarm_one())
            self.assertFalse(ctrl._prewarm_one())
            self.assertEqual([c.args[0].name for c in warm.call_args_list], ['alpha', 'bravo'])
        ctrl._tick_schedule()
        self.assertIs(ctrl.pending_handoff, self.chunk)

    def test_manual_enqueue_keeps_fifo_and_protects_locked_deck(self):
        ctrl = self.ctrl
        paths = [self.root / (name+'.wav') for name in ('echo', 'foxtrot', 'golf', 'hotel')]
        for p in paths:
            p.touch()
        ctrl.enqueue_paths(paths[:2], auto_added=True)
        ctrl.enqueue_paths(paths[2:])
        self.assertEqual([it.path for it in ctrl._analyze_queue],
                         [p.resolve() for p in paths[2:] + paths[:2]])
        self.assertIs(ctrl.queue.cued, self.b)

    def test_decode_rechecks_handoff_and_shutdown_before_starting_next(self):
        ctrl = self.ctrl
        ctrl._analyze_queue.append(self.item('charlie'))

        def load(path, sr):
            action()
            return self.a.track.audio

        with (patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(prefetch.io, 'load_audio', side_effect=load),
              patch.object(prefetch, 'submit') as submit,
              closing(prefetch.AudioPrefetch(ctrl.sr)) as reader):
            for action in (lambda: setattr(ctrl, '_rendering_handoff', True), ctrl.close):
                ctrl._rendering_handoff = False
                self.assertIsNotNone(ctrl._prefetch_path())
                reader.read(self.a.path, ctrl._prefetch_path)
                submit.assert_not_called()

    def test_opening_audio_starts_before_genre_but_recommendations_wait_for_seed(self):
        ctrl = self.ctrl
        ctrl.queue.playing = ctrl.queue.cued = ctrl.deck_a = None
        ctrl.audio.stop()
        track = self.a.track
        track.grid = SimpleNamespace(bpm=90.)
        track.genre_embedding = track.curves = track.timbre = None
        start, finish, prepared = Event(), Event(), Event()
        playback = []

        def decode(path, sr):
            if path == self.b.path.resolve():
                playback.append(ctrl.audio.telemetry['playing'])
                prepared.set()
            return track.audio

        def classify(tracks):
            start.set()
            finish.wait(5)
            tracks[0].genre_embedding = np.array([1., 0.], dtype='f')
            tracks[0].genre_label = 'Test'

        with (patch.object(controller, 'has_stems', return_value=False),
              patch.object(controller, 'analyze_track', return_value=track) as analyze,
              patch.object(controller, '_clip_from_start', return_value=self.a.clip),
              patch.object(controller, 'live_track_gain', return_value=1.),
              patch.object(controller, 'populate_genre_features', side_effect=classify),
              patch.object(ctrl.library, 'record_analyzed_track', side_effect=lambda *a, **kw: ctrl._stop_flag.set()),
              patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(prefetch.io, 'load_audio', side_effect=decode),
              ThreadPoolExecutor(2) as pool):
            ctrl.enqueue_paths([self.a.path, self.b.path])
            worker = pool.submit(ctrl._analyze_loop)
            try:
                self.assertTrue(start.wait(2))
                self.assertTrue(ctrl.audio.telemetry['playing'])
                self.assertTrue(prepared.wait(2))
                self.assertEqual(playback, [True])
                analyze.assert_called_once()
                self.assertEqual(ctrl.state_snapshot()['analyzing_count'], 1)
                self.assertFalse(ctrl.queue.upcoming)
                result = pool.submit(ctrl._recommend_context)
                with self.assertRaises(TimeoutError):
                    result.result(.05)
                self.assertTrue(ctrl._lock.acquire(timeout=.5))
                ctrl._lock.release()
                finish.set()
                ctx = result.result(2)
                self.assertEqual(ctx.anchor.genre, 'Test')
                np.testing.assert_array_equal(ctx.session_seed_emb, [1., 0.])
            finally:
                finish.set()
                ctrl.close()
                worker.result(2)
