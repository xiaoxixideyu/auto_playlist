"""使用临时文件、模拟在线元数据和本地软件时钟验证语种筛选。"""
from contextlib import closing, redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import numpy as np

from autodj import cli, language, style
from autodj.analyze import asr_phrases, stems
from autodj.live import controller, lx_source, prefetch, recommend
from autodj.live.autopilot import AutopilotPick
from autodj.live.library import LibraryManager
from autodj.live.server import create_app
from autodj.phrases import asr_phrase_scope


class Files(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.folder = self.root / '歌曲'
        self.folder.mkdir()
        self.enterContext(patch.object(language.cache, 'CACHE_DIR', self.root/'cache'))
        self.addCleanup(language._evidence.cache_clear)

    def audio(self, name):
        p = self.folder / (name + '.mp3')
        p.write_bytes(b'RIFF' + bytes(16384))
        return p


class LanguageTest(Files):
    def test_title_is_separate_from_artist_subtitles_and_folder(self):
        for title in ['春天', '遠方 [1234]', '20岁', '冬雪 (Live)', 'One（粵語版）', '《蓝色》']:
            self.assertTrue(language.chinese_title(title), title)
        for title in ['春天 (Instrumental)', '遠方（伴奏）', '远方（英文版）', '駅まで', '서울',
                      '[中字] Sunshine', 'Street 中英字幕', '【日推歌单】听听看《Sea》', '12345']:
            self.assertFalse(language.chinese_title(title), title)
        self.assertTrue(language.chinese_file(self.audio('Singer - 简单 [17]')))
        self.assertFalse(language.chinese_file(self.audio('歌手 - English Title [99]')))
        self.assertFalse(language.chinese_file(self.audio('[DLBunny.com][bilibili]「公鸭」Single - Artist 德雷克')))

    def test_text_needs_multiple_reliable_lines_and_a_majority(self):
        zh = [{'text': s} for s in ('天气预报已经发布', '本次会议结束', '出口在前面')]
        en = [{'text': s} for s in ('Please check the settings', 'The test is complete', 'This is sample text')]
        self.assertIsNone(language._from_text(zh[:1] * 5 + [dict(zh[1], avg_logprob=-4)]))
        self.assertTrue(language._from_text(zh + en[:1]))
        self.assertFalse(language._from_text(en + zh[:1]))
        self.assertFalse(language._from_text([{'text': s} for s in ('今日は帰宅します', '明日は出勤です', '休日の予定です')]))

    def test_language_tag_overrides_title_and_survives_quick_lookup(self):
        try:
            import av
        except ImportError:
            self.skipTest('可选的 PyAV 未安装')
        for title, code, expected in [('Sample', 'zh-Hant', True), ('Test', 'yue', True),
                                      ('汉字', 'eng', False), ('海邊', 'jpn', False)]:
            path = self.folder / (title + '.flac')
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i', 'anullsrc',
                            '-t', '0.1', '-metadata', f'language={code}', str(path)], check=True)
            self.assertEqual(language.chinese_file(path), expected)
            self.assertEqual(language.chinese_file(path, quick=True), expected)

    def test_cached_asr_catches_english_title_and_replacement_clears_verdict(self):
        p = self.audio('A - Unknown')
        tr = SimpleNamespace(source_path=p, pcm_sha256='a'*64, sr=44100)
        segments = [{'text': text} for text in ('这是测试数据', '文件已经保存', '设备接通了')]
        with (patch.object(asr_phrases.cache, 'CACHE_DIR', self.root),
              patch.object(asr_phrases, 'transcribe_vocal_stem', return_value=segments) as transcribe,
              patch.object(language, '_detect_vocals') as detect, asr_phrase_scope(True)):
            asr_phrases._cached_raw_asr(p, None, 44100, tr.pcm_sha256, 'base', None)
            self.assertTrue(language.chinese_track(tr))
            self.assertTrue(language.chinese_file(p))
            transcribe.assert_called_once()
            detect.assert_not_called()
            p.write_bytes(b'changed')
            self.assertFalse(language.chinese_file(p))
            self.assertFalse(language.chinese_track(tr, detect=False))
            detect.assert_not_called()

    def test_short_probe_keeps_silence_and_weak_evidence(self):
        p = self.audio('No tags')
        curves = SimpleNamespace(bars=np.arange(12)*3., vocal_db=np.full(12, -24.), vocal=np.zeros(12))
        tr = SimpleNamespace(source_path=p, sr=44100, curves=curves, duration=36., audio=None, pcm_sha256='b'*64)
        with (patch.object(stems, 'has_stems', return_value=True),
              patch.object(stems, 'slice_vocals', return_value=np.zeros((4410, 2), 'f')) as read,
              patch.object(asr_phrases, 'detect_language', return_value=('zh', .3)) as detect):
            self.assertFalse(language.chinese_track(tr))
            read.assert_not_called()
            curves.vocal[:] = .8
            self.assertFalse(language.chinese_track(tr))
            self.assertEqual(read.call_count, 3)
            self.assertEqual(detect.call_args.args[0].shape, (4800,))
            detect.side_effect = FileNotFoundError('no model')
            self.assertFalse(language.chinese_track(tr))
            detect.side_effect = None
            detect.return_value = ('zh', .95)
            self.assertTrue(language.chinese_track(tr))

    def test_probe_survives_restart_but_new_words_and_replaced_source_take_priority(self):
        path = self.audio('Guest - Unknown')
        track = SimpleNamespace(source_path=path, sr=44100, pcm_sha256='c'*64)
        with patch.object(language, '_detect_vocals', return_value=True) as detect:
            self.assertTrue(language.chinese_track(track))
            language._evidence.cache_clear()
            self.assertTrue(language.chinese_file(path))
            self.assertTrue(language.chinese_track(track))
            detect.assert_called_once()
            language._evidence.cache_clear()
            words = [{'text': s} for s in ('Check the samples', 'Open the folder', 'Close the window')]
            with patch.object(language, 'recording', return_value={'starts': words}):
                self.assertFalse(language.chinese_file(path))
            path.write_bytes(b'replaced')
            self.assertFalse(language.chinese_file(path))

    def test_quick_filter_respects_cached_non_chinese_vocals_despite_han_title(self):
        path = self.audio('Guest - 汉字')
        track = SimpleNamespace(source_path=path, sr=44100, pcm_sha256='e'*64)
        with patch.object(language, '_detect_vocals', return_value=False) as detect:
            self.assertFalse(language.chinese_track(track))
            language._evidence.cache_clear()
            self.assertFalse(language.chinese_file(path, quick=True))
            self.assertFalse(language.chinese_track(track))
            detect.assert_called_once()

    def test_probe_caches_both_languages_but_never_unknown_or_failed_results(self):
        path = self.audio('Guest - Test')
        track = SimpleNamespace(source_path=path, sr=44100, pcm_sha256='d'*64)
        with patch.object(language, '_detect_vocals', side_effect=[None, True, False]) as detect:
            self.assertFalse(language.chinese_track(track))
            language._evidence.cache_clear()
            with patch.object(language.cache, 'save', side_effect=OSError('read only')):
                self.assertTrue(language.chinese_track(track))
            for _ in range(2):
                language._evidence.cache_clear()
                self.assertFalse(language.chinese_track(track))
            self.assertEqual(detect.call_count, 3)
        language._evidence.cache_clear()
        next(language.cache.CACHE_DIR.glob('language-*.npz')).write_bytes(b'incomplete')
        with patch.object(language, '_detect_vocals', return_value=True):
            self.assertTrue(language.chinese_track(track))

    def test_cli_preserves_original_indices_and_reports_chinese_before_planning(self):
        paths = [self.audio(s) for s in ('A - 春天', 'B - One', 'C - Two', 'D - Three')]
        tracks = [SimpleNamespace(source_path=p, name=p.stem) for p in paths[1:]]
        def select(analyses, **options):
            self.assertEqual(analyses, tracks[1:])
            options['report']['tracks'] = [dict(index=0, neighbors=[1]), dict(index=1, tempo_neighbor=0)]
            return [0, 1]
        with (patch.object(cli, 'analyze_all', return_value=tracks) as analyze,
              patch.object(language, 'chinese_track', side_effect=[True, False, False]),
              patch.object(style, 'select_tracks', side_effect=select), redirect_stdout(StringIO())):
            code = cli.main([str(self.folder), '--exclude-chinese', '--select-only', '-o', str(self.root/'mix.wav')])
        self.assertEqual(code, 0)
        self.assertEqual(analyze.call_args.args[0], paths[1:])
        report = json.loads((self.root/'mix.selection.json').read_text())
        self.assertEqual([r['index'] for r in report['tracks']], list(range(4)))
        self.assertEqual([r['reason'] for r in report['tracks'][:2]], ['chinese', 'chinese'])
        self.assertEqual(report['tracks'][2]['neighbors'], [3])
        self.assertEqual(report['tracks'][3]['tempo_neighbor'], 2)

    def test_cli_all_filtered_no_render(self):
        self.audio('甲 - 天气')
        self.audio('乙 - 周末')
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err, patch.object(cli, 'plan_set') as plan:
            self.assertEqual(cli.main([str(self.folder), '--exclude-chinese']), 1)
        plan.assert_not_called()
        self.assertIn('排除中文歌后剩余 0 首', err.getvalue())


class LiveLanguageTest(Files):
    def setUp(self):
        super().setUp()
        self.zh = self.audio('Guest - 晴天 [11]')
        self.en = self.audio('Guest - Sun')
        self.cfg = dict(config_dir=self.root/'cfg', downloads_dir=self.root/'downloads', discover_dev_dirs=False)
        self.lib = LibraryManager(**self.cfg)
        self.lib_id = self.lib.add_library(self.folder)['id']
        cls = controller.LiveDJController
        with patch.object(cls, '_scheduler_loop'), patch.object(cls, '_analyze_loop'):
            self.ctrl = cls(use_rust_engine=False, start_library_indexer=False, library_manager=self.lib)
            self.ctrl._scheduler_thread.join(2)
            self.ctrl._analyze_thread.join(2)
        self.addCleanup(self.ctrl.close)
        self.api = TestClient(create_app(self.ctrl))
        self.addCleanup(self.api.close)

    def toggle(self, value):
        return self.api.post('/api/language_filter', json={'exclude_chinese':value})

    def test_search_keeps_unicode_literal_tokens_and_replaces_missing_duplicates(self):
        first = self.audio('Åke - SKY 100%_')
        self.audio('Åke - Sky 100Xa')
        alternate = self.audio('Åke - SKY 100%_ (Explicit)')
        self.lib.scan_library(self.lib_id)
        first.unlink()
        with patch.object(self.lib, 'query_tracks', side_effect=AssertionError('full table')):
            items = self.lib.search_tracks('100%_ åKE', limit=1)
        self.assertEqual([row['path'] for row in items], [str(alternate)])
        self.assertEqual(self.lib.search_tracks('Guest', limit=0), [])

    def test_default_persistence_validation_and_save_failure(self):
        self.assertFalse(self.api.get('/api/state').json()['exclude_chinese'])
        self.assertEqual(self.toggle('false').status_code, 422)
        self.assertEqual(self.toggle(True).json(), {'exclude_chinese':True})
        self.assertTrue(self.api.get('/api/state').json()['exclude_chinese'])
        self.lib.update_library(self.lib_id, name='新名称')
        lib2 = LibraryManager(**self.cfg)
        self.addCleanup(lib2.close)
        self.assertTrue(lib2.exclude_chinese)
        self.assertEqual(lib2.get_library(self.lib_id).name, '新名称')
        with patch.object(self.lib, '_save_config_locked', side_effect=OSError('full')):
            self.assertEqual(self.toggle(False).status_code, 500)
        self.assertTrue(self.ctrl.exclude_chinese)
        self.assertEqual(self.toggle(False).status_code, 200)
        self.assertFalse(self.ctrl.exclude_chinese)

    def test_search_smart_play_and_recommendations_filter_before_limit(self):
        online = [{'name':'下雨', 'id':'13', 'artist_text':'Guest'},
                  {'name':'Clear Skies', 'id':'14', 'artist_text':'嘉宾'}]
        self.toggle(True)
        with (patch.object(lx_source, 'search_tracks', return_value=online),
              patch.object(recommend, '_fetch_playlist_tracks', return_value=online),
              patch.object(recommend, '_resolve_artist_id', return_value=None)):
            results = self.api.get('/api/search?q=Guest').json()['items']
            self.assertEqual([x['name'] for x in results], ['Sun', 'Clear Skies'])
            self.assertEqual(len(self.api.get('/api/lx/search?q=Guest').json()['items']), 1)
            for mode in ('online', 'local', 'all'):
                items = self.ctrl.recommendations(mode=mode, limit=1)['items']
                self.assertEqual(items[0]['name'], 'Clear Skies' if mode=='online' else 'Sun')
            with patch.object(lx_source, 'download_track') as download:
                self.assertEqual(self.api.post('/api/lx/add', json={'id':'13','name':'下雨'}).status_code, 400)
                download.assert_not_called()
        enqueued = self.ctrl.play_smart_from_library(self.lib_id, count=1)['enqueued']
        self.assertEqual([x['path'] for x in enqueued], [str(self.en)])
        self.assertEqual(self.lib.library_summary(self.lib_id)['count'], 2)

    def test_manual_and_late_autofill_keep_existing_queue_and_files(self):
        ctrl = self.ctrl
        ctrl.auto_fill_mode = 'local'
        ctrl.queue.playing = ctrl.queue.add_pending(self.folder/'在播.mp3')
        ctrl.queue.cued = ctrl.queue.add_pending(self.folder/'锁定.mp3')
        ctrl.queue.upcoming.append(ctrl.queue.add_pending(self.folder/'待播.mp3'))
        before = ctrl.queue.snapshot()
        self.toggle(True)
        self.assertEqual(ctrl.queue.snapshot(), before)
        self.assertEqual(ctrl._enqueue_autofill([AutopilotPick(self.zh, self.zh.stem, 'local', '')], 'local'), 0)
        result = self.api.post('/api/enqueue_any', json={'paths':[str(self.folder)]}).json()
        self.assertEqual([x['path'] for x in result['enqueued']], [str(self.en)])
        self.toggle(False)
        with patch.object(language, 'chinese_file', side_effect=AssertionError('disabled')):
            self.assertEqual(len(ctrl.enqueue_paths([self.zh])), 1)
        self.assertTrue(self.zh.exists())

    def test_no_rescue_or_online_fallback_reintroduces_excluded_track(self):
        self.en.unlink()
        self.toggle(True)
        self.ctrl.autopilot._online_rec_fn = Mock(return_value=[{'name':'清晨', 'id':'1'}])
        self.ctrl.autopilot._download_fn = Mock()
        ctx = self.ctrl._build_autopilot_context_locked()
        for mode in ('local', 'online', 'hybrid'):
            self.assertEqual(self.ctrl.autopilot.pick_batch(ctx, mode), [])
            self.assertEqual(self.ctrl.autopilot.pick_rescue(ctx, mode, recycled_ctx=ctx), ([], ''))
        self.ctrl.autopilot._download_fn.assert_not_called()
        self.assertEqual(self.ctrl.play_smart_from_library(self.lib_id)['picked_count'], 0)

    def test_best_tagged_track_does_not_consume_the_only_open_slot(self):
        # 全库筛选只查标题和已有结论，入围时才发现这首英文名的歌曲带有中文标签。
        tagged = self.audio('Artist - Early')
        self.lib.scan_library(self.lib_id)
        for p, energy in [(tagged, .65), (self.en, .52)]:
            track = SimpleNamespace(grid=SimpleNamespace(bpm=95.), audio=None)
            self.lib.record_analyzed_track(p, track, energy=energy)
        self.toggle(True)
        ctx = self.ctrl._build_autopilot_context_locked()
        with patch.object(language, '_tags', side_effect=lambda p: True if p == tagged else None):
            picks = self.ctrl.autopilot.pick_batch(ctx, 'local', want=1)
            self.assertEqual([p.path for p in picks], [self.en])
            language._evidence.cache_clear()
            self.assertEqual(self.lib.pick_smart_batch(self.lib_id, count=1, exclude_chinese=True), [self.en])
            language._evidence.cache_clear()
            recs = self.ctrl.recommendations(mode='local', limit=1)['items']
            self.assertEqual([r['path'] for r in recs], [str(self.en)])

    def test_audio_exclusion_before_first_deck_frees_pending_slot(self):
        self.toggle(True)
        ctrl = self.ctrl
        item, = ctrl.enqueue_paths([self.en])
        reader = Mock()
        reader.read.return_value = prefetch.Decoded(np.zeros((2, 2), dtype='f'))
        with (patch.object(controller, 'analyze_track') as analyze,
              patch.object(ctrl._analyze_cond, 'wait', side_effect=lambda **kw: ctrl._stop_flag.set()),
              patch.object(language, 'chinese_track', return_value=True),
              patch.object(controller, 'render_first_deck') as render):
            ctrl._analyze_pending(reader)
        analyze.assert_called_once()
        render.assert_not_called()
        self.assertIsNone(ctrl.queue.playing)
        self.assertEqual(ctrl._autofill_depth_locked(), 0)
        self.assertNotIn(item['id'], ctrl.queue._items)
        self.assertIn('跳过中文歌', ctrl.events[-1]['msg'])

    def test_enabling_filter_after_prefetch_still_checks_recording_before_registration(self):
        ctrl = self.ctrl
        item, = ctrl.enqueue_paths([self.en])
        track = SimpleNamespace(audio=np.zeros((2, 2), dtype='f'), pcm_sha256='a' * 64)

        with (patch.object(prefetch, 'worker_limit', return_value=2),
              patch.object(prefetch.io, 'load_audio', return_value=track.audio) as load,
              patch.object(prefetch.pipeline, 'cached_track', return_value=track),
              patch.object(controller, 'analyze_track') as analyze,
              patch.object(ctrl._analyze_cond, 'wait', side_effect=lambda **kw: ctrl._stop_flag.set()),
              patch.object(language, 'chinese_track', return_value=True) as detect,
              patch.object(ctrl.queue, 'register_analyzed') as register,
              closing(prefetch.AudioPrefetch(ctrl.sr)) as reader):
            reader.prime(self.en)
            reader._job.result(timeout=3)
            self.toggle(True)
            ctrl._analyze_pending(reader)
        load.assert_called_once()
        analyze.assert_not_called()
        detect.assert_called_once_with(track)
        register.assert_not_called()
        self.assertNotIn(item['id'], ctrl.queue._items)
