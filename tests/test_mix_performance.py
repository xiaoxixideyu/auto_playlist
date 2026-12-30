"""计时必须独立于验证结果，不让服务器快照或后台异常污染下一轮。"""
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from autodj.live.controller import LiveDJController
from autodj.live.server import create_app
from autodj.performance import Performance, measure
from tools.benchmark_mix import compare


class TestMonitoring(TestCase):
    def test_scopes_restore_and_collect_failures(self):
        a, b = Performance(), Performance()
        with a.collect():
            with self.assertRaises(RuntimeError), b.collect(), measure('fail'):
                raise RuntimeError('cancel')
            with measure('ok'):
                pass
        with measure('outside'):
            pass
        self.assertEqual(set(a.snapshot()['seconds']), {'ok'})
        self.assertEqual(set(b.snapshot()['seconds']), {'fail'})
        a.record('margin', -1.)
        first = a.snapshot()
        a.record('margin', 2.)
        self.assertEqual(first['seconds']['margin']['last'], -1.)
        self.assertEqual(a.snapshot()['seconds']['margin']['mean'], .5)

    def test_controller_reports_first_advancing_frame_once(self):
        ctrl = LiveDJController(use_rust_engine=False, start_library_indexer=False)
        with TestClient(create_app(ctrl)) as client:
            ctrl._first_frame_since = 100.
            with patch('autodj.live.controller.time.monotonic', return_value=102.):
                ctrl._observe_playhead({'playing': True, 'sample': 0})
                self.assertNotIn('enqueue_to_playhead', ctrl.performance.snapshot()['seconds'])
                for i in (1, 2):
                    ctrl._observe_playhead({'playing': True, 'sample': i})
            stats = client.get('/api/performance').json()
            self.assertEqual(stats['buffered_sec'], 0.)
            first = stats['seconds']['enqueue_to_playhead']
            self.assertEqual((first['count'], first['total']), (1, 2.))
            self.assertIn('peak_rss_mib', stats['resources'])

    def test_identity_includes_cue_and_missing_formats(self):
        original = {'pcm': 'a', 'cue': 'b', '.mp3': 'c'}
        self.assertFalse(compare(original, original.copy()))
        self.assertEqual(compare(original, dict(pcm='a', cue='d')), ['.mp3', 'cue'])
