"""强力 AI 自动续歌引擎（本地 + 在线试音安检 + 双锚点防漂移 + 限流垫场 + 缓存治理）测试。"""

import os
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from autodj.live import recommend
from autodj.live.autopilot import (
    AutopilotContext,
    AutopilotEngine,
    AutopilotPick,
    _select_chain_best,
    audition_track,
    compute_centroid_embedding,
    prune_download_cache,
)
from autodj.live.library import IndexedTrack, LibraryManager
from autodj.live.server import LiveDJController, create_app


def _write_fake_audio(path: Path, size: int = 20_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + b"\x00" * max(0, size - 4))


class TestAutofillReserve(unittest.TestCase):
    """用临时曲库逐次驱动真实调度器，不访问在线音源或播放设备。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
        self.ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
        self.addCleanup(self.ctrl.close)
        self.ctrl._stop_flag.set()
        self.ctrl.auto_fill_mode = "local"
        self.ctrl.queue.playing = self.item("Current", 90)
        self.ctrl.deck_a = SimpleNamespace(track=self.ctrl.queue.playing.track)
        self.ctrl.autopilot._online_rec_fn = lambda *_a, **_kw: []

    def item(self, name, bpm, emb=None, *, indexed=False):
        path = self.ctrl.library.downloads_dir / f"Artist - {name}.mp3"
        track = SimpleNamespace(grid=SimpleNamespace(bpm=bpm), genre_label="HipHop",
                                genre_embedding=emb, audio=None, sr=44100)
        if indexed:
            _write_fake_audio(path)
            self.ctrl.library.record_analyzed_track(path, track, energy=0.75)
        item = self.ctrl.queue.add_pending(path)
        item.track = track
        return item

    def fill(self):
        with patch.object(threading.Thread, "start", autospec=True) as start:
            self.ctrl._maybe_autofill()
        start.assert_called_once()
        start.call_args.args[0].run()
        self.assertFalse(self.ctrl._autofill_in_flight)
        self.assertFalse(any("自动续歌异常" in e["msg"] for e in self.ctrl.events), self.ctrl.events)
        return self.ctrl._analyze_queue

    def test_long_session_reuses_only_tracks_outside_last_100_through_analysis(self):
        ctrl = self.ctrl
        emb = np.array([1., 0.], dtype=np.float32)
        old = [self.item(f"Old {i}", 91 + i, emb, indexed=True) for i in range(4)]
        recent = self.item("Boundary", 90, emb, indexed=True)
        alternate = self.item("Alternate recording", 90, emb, indexed=True)
        ctrl.queue.history = old + [recent] + [self.item(f"History {i}", 110) for i in range(99)]
        ctrl.queue.cued = self.item("Already cued", 90)
        ctrl.auto_fill_mode = "hybrid"
        with ctrl._lock:
            self.assertIn(old[0].title, ctrl._build_recommend_context_locked().exclude_titles)
        with patch.object(ctrl.autopilot, "_pick_online_batch", return_value=[]) as online:
            pending = self.fill()
        online.assert_not_called()
        self.assertCountEqual([it.title for it in pending], [it.title for it in old])
        self.assertTrue(all(it.history_cooldown == 100 for it in pending))
        # 在完整分析阶段复查录音。若又按整场历史去重，刚选出的四首会全部丢失。
        tracks = {it.path: it.track for it in old}
        with (patch("autodj.live.queue.populate_genre_features"),
              patch.object(ctrl.queue, "_refresh_pool_energies"), patch.object(ctrl.queue, "reorder_upcoming")):
            while pending:
                it = pending.pop(0)
                self.assertIsNotNone(ctrl.queue.register_analyzed(
                    it, tracks[it.path], clip=SimpleNamespace(energy=0.75), gain=1., balance=(0., 0.),
                ))
        ctrl.queue.advance_to_cued()
        ctrl.queue.cue_next()
        self.assertEqual(len(ctrl.queue.upcoming), 3)
        # 储备恢复后按混排节奏继续尝试在线候选，刚跨过 100 首边界的录音可以补位。
        ctrl._last_autofill_ts = 0
        with patch.object(ctrl.autopilot, "_pick_online_batch", return_value=[]) as online:
            refill = self.fill()
        self.assertEqual(len(refill), 1)
        self.assertIn(refill[0].title, (recent.title, alternate.title))
        online.assert_called_once()

    def test_one_remaining_fills_partial_strict_batch_without_relaxing_tempo(self):
        ctrl = self.ctrl
        seed = np.array([1., 0., 0.], dtype=np.float32)
        cur = np.array([0.661, 0.750, 0.], dtype=np.float32)
        peer = np.array([0.570, 0.600, 0.561], dtype=np.float32)
        ctrl._session_seed_embs = [seed]
        ctrl.queue.upcoming = [self.item("Remaining", 90, cur)]
        ctrl._last_autofill_empty_ts = time.time() - 1
        strict = self.item("Strict", 91, seed, indexed=True)
        a = self.item("Peer A", 92, peer, indexed=True)
        b = self.item("Peer B", 93, peer, indexed=True)
        self.item("Wrong tempo", 120, peer, indexed=True)
        pending = self.fill()
        self.assertEqual(pending[0].title, strict.title)
        self.assertCountEqual([it.title for it in pending], [strict.title, a.title, b.title])
        self.assertEqual(len(ctrl.queue.upcoming), 1)

    def test_fallback_never_fills_spare_slots_with_incompatible_tracks(self):
        ctrl = self.ctrl
        ctrl.queue.cued = self.item("Already cued", 90)
        for i in range(4):
            self.item(f"Distant {i}", 120 + i, indexed=True)
        self.assertEqual(self.fill(), [])
        ctrl.queue.advance_to_cued()
        ctrl._last_autofill_ts = 0
        self.assertEqual(len(self.fill()), 1)

    def test_shorter_history_is_only_available_when_no_next_track_remains(self):
        ctrl = self.ctrl
        old = [self.item(f"Repeat {i}", 91 + i, indexed=True) for i in range(4)]
        recent = self.item("Still cooling", 90, indexed=True)
        ctrl.queue.history = [self.item(f"History {i}", 90) for i in range(76)] + old
        ctrl.queue.history += [self.item(f"Recent {i}", 90) for i in range(19)] + [recent]
        ctrl.queue.cued = self.item("In handoff", 90)
        self.assertEqual(self.fill(), [])
        ctrl._last_autofill_ts = 0

        # 在线试音返回时交接刚结束，已锁定的曲目已经变成在播曲目。
        ctrl.auto_fill_mode = "hybrid"

        def finish_handoff(*args, **kwargs):
            ctrl.queue.advance_to_cued()
            return []

        with patch.object(ctrl.autopilot, "_pick_online_batch", side_effect=finish_handoff):
            pending = self.fill()
        self.assertCountEqual([it.title for it in pending], [it.title for it in old])
        self.assertTrue(all(it.history_cooldown == 20 for it in pending))

    def test_manual_requests_during_selection_keep_their_slots(self):
        ctrl = self.ctrl
        manual = [self.item(f"Request {i}", 90).path for i in range(3)]
        for path in manual:
            _write_fake_audio(path)
        picks = [AutopilotPick(it.path, it.title, "local", "")
                 for it in (self.item(f"Reserve {i}", 91 + i, indexed=True) for i in range(4))]

        def choose(*args, **kwargs):
            ctrl.enqueue_paths(manual)
            return picks

        with patch.object(ctrl.autopilot, "pick_batch", side_effect=choose):
            pending = self.fill()
        self.assertEqual([it.path for it in pending], [*manual, picks[0].path])
        self.assertEqual([it.auto_added for it in pending], [False, False, False, True])

    def test_hybrid_uses_online_when_no_local_match_and_discards_stale_results(self):
        ctrl = self.ctrl
        path = self.item("Newcomer", 90).path
        _write_fake_audio(path)
        found = AutopilotPick(path, path.stem, "online", "", bpm=90)
        ctrl.auto_fill_mode = "hybrid"

        def switch_off(*args, **kwargs):
            ctrl.auto_fill_mode = "off"
            return [found]

        with patch.object(ctrl.autopilot, "_pick_online_batch", side_effect=switch_off) as online:
            self.assertEqual(self.fill(), [])
        online.assert_called_once()
        ctrl.auto_fill_mode = "hybrid"
        ctrl.notify_queue_context_changed()
        with patch.object(ctrl.autopilot, "_pick_online_batch", return_value=[found]):
            self.assertEqual([it.path for it in self.fill()], [path])


class TestAutopilotEngine(unittest.TestCase):
    def test_body_remix_matches_reordered_credits_and_truncated_guest_list(self):
        original = "Russ Millions, Tion Wayne - Body [1832221007]"
        for other in (
            "Tion Wayne, Russ Millions, ArrDee - Body (Remix) [feat. ArrDee, E1 (3x3), ZT (3x3), Bugzy  [1838935382]",
            "Tion Wayne, Russ Millions - Body (Remix) [feat. ArrDee, E1 (3x3)]",
            "Tion Wayne - Body (Drill Remix)",
            "Tion Wayne - Body ft. ArrDee",
        ):
            with self.subTest(other=other):
                self.assertTrue(recommend.is_same_song(original, other))
                self.assertTrue(recommend.is_same_song(other, original))
        for other in ("Unrelated - Body", "Unrelated - Body (Remix)", "Tion Wayne - Body Language",
                      "Russ Millions - Body (Part 2)", "Russ Millions - Somebody"):
            with self.subTest(other=other):
                self.assertFalse(recommend.is_same_song(original, other))

    def test_title_fragment_or_hyphenated_artist_is_not_enough_to_mark_a_duplicate(self):
        for a, b in (
            ("Lil Tjay, 6LACK - Calling My Phone", "Metro Boomin, Swae Lee, Nav - Calling"),
            ("Kay Flock, B-Lovee - Opp Spotter (Bonus)", "Kay Flock, B-Lovee - Speed Racin' (Bonus)"),
            ("Fred again.., Skepta - Victory Lap", "Fred again.., Skepta - Victory Lap Five"),
            ("Artist - Another Night", "Artist - Another Night (Part 2)"),
            ("Kendrick Lamar - Not Like Us", "HUMBLE. - Kendrick Lamar"),
        ):
            with self.subTest(a=a, b=b):
                self.assertFalse(recommend.is_same_song(a, b))
        self.assertTrue(recommend.is_same_song("Kendrick Lamar - HUMBLE.", "HUMBLE. - Kendrick Lamar"))
        self.assertTrue(recommend.is_same_song(
            "Kay Flock, C Blu - Power (What Yall Wanna Do)", "Kay Flock, C Blu - What Yall Wanna Do",
        ))

    def test_autofill_excludes_non_anchor_audio_before_and_after_handoff(self):
        """曲尾负责匹配速度，去重需同时看到当前曲、完整队列和已播放的录音。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            self.addCleanup(ctrl.close)

            def track(bpm, vector):
                return SimpleNamespace(grid=SimpleNamespace(bpm=bpm), genre_embedding=np.array(vector, dtype=np.float32),
                                       genre_label="Drill", audio=None, sr=44100)

            playing = ctrl.queue.add_pending(root / "Tion Wayne, Russ Millions - Body (Remix).mp3")
            playing.track = track(70.59, [1, 0])
            ctrl.queue.playing = playing
            tail = ctrl.queue.add_pending(root / "Central Cee - Doja.mp3")
            tail.track = track(70.18, [0.9, 0.45])
            ctrl.queue.upcoming = [tail]
            # 故意掩盖原版的标题，令本例只能通过声学特征识别。
            near_copy = track(70.59, [0.9733, 0.2295])
            for stem, tr in [("Unknown - Another File", near_copy), ("New Artist - Different", track(70.59, [0.83, 0.56]))]:
                path = mgr.downloads_dir / (stem + ".mp3")
                _write_fake_audio(path)
                mgr.record_analyzed_track(path, tr, energy=0.65)

            for stage in ("playing", "history"):
                with self.subTest(stage=stage):
                    with ctrl._lock:
                        ctx = ctrl._build_autopilot_context_locked()
                    self.assertEqual(ctx.anchor.title, tail.title)
                    picks = ctrl.autopilot.pick_batch(ctx, "local", want=2)
                    self.assertEqual([p.title for p in picks], ["New Artist - Different"])
                    recs = ctrl.recommendations(mode="local")["items"]
                    self.assertEqual([it["title"] for it in recs], ["New Artist - Different"])
                    if stage == "playing":
                        ctrl.queue.cue_next()
                        ctrl.queue.advance_to_cued()
            # 选歌时没有轻量特征，真正完成分析时也不得把同曲放回待播池。
            late = ctrl.queue.add_pending(root / "Unknown - Late.mp3", auto_added=True)
            with patch("autodj.live.queue.populate_genre_features"):
                self.assertIsNone(ctrl.queue.register_analyzed(late, near_copy))
            self.assertEqual(ctrl.queue.upcoming, [])
            self.assertIs(ctrl.queue.playing, tail)
            self.assertNotIn(late.id, ctrl.queue._items)

    def test_batch_skips_same_song_and_same_audio_across_sources(self):
        emb = np.array([1., 0.])
        base = IndexedTrack(path="/a", library_id="lib", title="A, B - Body", artist="A", song="Body",
                            norm_key="a:body", song_key="body", duration_sec=170, bpm=70.6,
                            genre_label="Drill", energy=0.8, clap_emb=emb, tier=1)
        tracks = [base, replace(base, title="B, A - Body (Remix)", clap_emb=None),
                  replace(base, title="C - Unmarked Copy", bpm=141.2),
                  replace(base, title="D - Next", bpm=72.0)]
        pool = [(i, t, AutopilotPick(Path(str(i)), t.title, "local", "", bpm=t.bpm, clap_emb=t.clap_emb))
                for i, t in enumerate(tracks)]
        self.assertEqual([p.title for p in _select_chain_best(pool, 4)], [base.title, "D - Next"])
        ctx = AutopilotContext(anchor=recommend.RecommendAnchor(title="Different - Anchor", bpm=71.3))
        self.assertTrue(audition_track(tracks[2], ctx)[0])
        follow = ctx.after_picks([pool[0][2]])
        self.assertFalse(audition_track(tracks[2], follow, strict_online=True)[0])
        self.assertTrue(audition_track(tracks[3], follow, strict_online=True)[0])
        self.assertTrue(audition_track(base, follow, already_queued=True)[0])
        self.assertTrue(audition_track(replace(tracks[2], clap_emb=None), follow)[0])

    def test_chain_keeps_first_tie_and_skips_candidates_that_cannot_win(self):
        pool = []
        for score, artist, song in [(-.08, 'Al', 'Start'), (-.05, 'Al', 'Return'),
                                    (.03, 'Bo', 'First'), (.03, 'Cy', 'Tied'), (.5, 'Di', 'Last')]:
            title = f'{artist} - {song}'
            track = IndexedTrack(path=title, library_id='lib', title=title, artist=artist, song=song,
                                 norm_key=title, song_key=song, duration_sec=160, bpm=90.,
                                 genre_label=None, energy=.6, clap_emb=None, tier=1)
            pool.append((score, track, AutopilotPick(Path(title), title, 'local', '')))
        with patch.object(recommend, 'is_same_song', wraps=recommend.is_same_song) as compare:
            picks = _select_chain_best(pool, 2)
        self.assertEqual([pick.title for pick in picks], ['Al - Start', 'Bo - First'])
        self.assertEqual([call.args[0] for call in compare.call_args_list], ['Al - Return', 'Bo - First'])

    def test_online_audition_skips_genre_and_bpm_mismatches_and_picks_clean_match(self):
        """在线续歌必须先下载并做 Tier 1 声学安检：跳过曲风/BPM 不搭的候选，选中合格曲目。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            try:
                e_trap = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                e_trap2 = np.array([0.97, 0.24, 0.0, 0.0], dtype=np.float32)
                e_rnb = np.array([0.15, 0.99, 0.0, 0.0], dtype=np.float32)

                fake_online = [
                    {"id": "1", "name": "Slow Ballad", "artist_text": "Singer A", "reason": "同曲风精选"},
                    {"id": "2", "name": "Wrong Tempo", "artist_text": "Rapper B", "reason": "合作艺人"},
                    {"id": "3", "name": "Perfect Banger", "artist_text": "Rapper C", "reason": "合作艺人"},
                ]
                profiles = {
                    "Slow Ballad": (146.0, "R&B-Slow", e_rnb, 0.35),   # 同速但曲风不搭
                    "Wrong Tempo": (130.0, "HardTrap", e_trap2, 0.85),  # 同曲风但需变速 -12.2%（超过 ±9.5% 红线）
                    "Perfect Banger": (145.0, "HardTrap", e_trap2, 0.84),  # 双重通过
                }

                def fake_download(sid: str, name: str, artist: str) -> Path:
                    p = mgr.downloads_dir / f"{artist} - {name} [{sid}].mp3"
                    _write_fake_audio(p)
                    return p

                def fake_index(path_str: str) -> bool:
                    p = Path(path_str)
                    for key, (bpm, genre, emb, energy) in profiles.items():
                        if key in p.name:
                            mgr.record_analyzed_track(
                                p,
                                SimpleNamespace(
                                    grid=SimpleNamespace(bpm=bpm),
                                    genre_label=genre,
                                    genre_embedding=emb,
                                    audio=None, sr=44100,
                                ),
                                energy=energy,
                            )
                            return True
                    return False

                logs: list[str] = []
                engine = AutopilotEngine(
                    mgr,
                    on_log=lambda m, _lvl: logs.append(m),
                    download_fn=fake_download,
                    online_rec_fn=lambda *_a, **_kw: fake_online,
                    index_fn=fake_index,
                )
                ctx = AutopilotContext(
                    anchor=recommend.RecommendAnchor(
                        title="Travis Scott - FEIN",
                        bpm=148.0,
                        genre="HardTrap",
                        vibe_mode="peak",
                        genre_embedding=e_trap,
                    ),
                    session_centroid_emb=e_trap,
                )

                pick = engine.pick_next(ctx, "online")
                self.assertIsNotNone(pick)
                assert pick is not None
                self.assertEqual(pick.source, "online")
                self.assertIn("Perfect Banger", pick.title)
                # 前两首虽然被当前安检跳过，但都应已沉淀进本地曲库索引备以后使用
                all_dl = mgr.query_tracks(only_recommend_enabled=False, min_tier=1)
                self.assertEqual(len(all_dl), 3)
            finally:
                mgr.close()

    def test_dual_anchor_prevents_genre_drift(self):
        """即使与当前单曲距离勉强在 0.42 内，若相对本场均值向量漂移超限，安检必须拦截。"""
        # 本场主中心在 +X；当前曲稍微偏到 38°；候选曲再偏到 72°（相对当前仅 34° -> dist=0.17，但相对中心 72° -> dist=0.69 > 0.46）
        e_center = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        e_cur = np.array([np.cos(np.deg2rad(38)), np.sin(np.deg2rad(38)), 0.0], dtype=np.float32)
        e_drift = np.array([np.cos(np.deg2rad(72)), np.sin(np.deg2rad(72)), 0.0], dtype=np.float32)

        tr = IndexedTrack(
            path="/tmp/drift.mp3", library_id="lib1", title="Drift Artist - Far Away",
            artist="Drift Artist", song="Far Away", norm_key="driftartist:faraway",
            song_key="faraway", duration_sec=180.0, bpm=140.0, genre_label="R&B-Slow",
            energy=0.6, clap_emb=e_drift, tier=1,
        )
        ctx = AutopilotContext(
            anchor=recommend.RecommendAnchor(title="Cur - Song", bpm=140.0, genre="MelodicTrap", genre_embedding=e_cur),
            session_centroid_emb=compute_centroid_embedding([e_center, e_center]),
        )
        ok, _, detail = audition_track(tr, ctx)
        self.assertFalse(ok)
        self.assertIn("偏离本场主曲风", detail)

    def test_hybrid_interleaves_local_and_online_and_online_falls_back_on_errors(self):
        """智能混排按 2 本地 + 1 在线穿插；在线音源连续出错时退避并无缝用本地垫场不断音。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / "local_music"
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            try:
                e_trap = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                for i in range(4):
                    p = music / f"LocalArt{i} - Track {i}.mp3"
                    _write_fake_audio(p)
                mgr.add_library(music, name="本地库")
                for i in range(4):
                    p = music / f"LocalArt{i} - Track {i}.mp3"
                    mgr.record_analyzed_track(
                        p,
                        SimpleNamespace(
                            grid=SimpleNamespace(bpm=140.0 + i * 0.5),
                            genre_label="HardTrap",
                            genre_embedding=e_trap,
                            audio=None, sr=44100,
                        ),
                        energy=0.8,
                    )

                def ok_dl(sid: str, name: str, artist: str) -> Path:
                    p = mgr.downloads_dir / f"{artist} - {name} [{sid}].mp3"
                    _write_fake_audio(p)
                    return p

                def ok_idx(path_str: str) -> bool:
                    mgr.record_analyzed_track(
                        Path(path_str),
                        SimpleNamespace(
                            grid=SimpleNamespace(bpm=141.0),
                            genre_label="HardTrap",
                            genre_embedding=e_trap,
                            audio=None, sr=44100,
                        ),
                        energy=0.8,
                    )
                    return True

                eng = AutopilotEngine(
                    mgr,
                    download_fn=ok_dl,
                    online_rec_fn=lambda *_a, **_kw: [
                        {"id": "555", "name": "Fresh Drop", "artist_text": "New Artist", "reason": "合作艺人"}
                    ],
                    index_fn=ok_idx,
                )
                ctx = AutopilotContext(
                    anchor=recommend.RecommendAnchor(title="Seed - Song", bpm=140.0, genre="HardTrap", genre_embedding=e_trap),
                    session_centroid_emb=e_trap,
                )
                # 第 1、2 次走本地，第 3 次自动穿插在线新歌
                p1 = eng.pick_next(ctx, "hybrid")
                assert p1 is not None
                self.assertEqual(p1.source, "local")
                ctx.exclude_paths.add(str(p1.path.resolve()))
                ctx.exclude_titles.add(p1.title)

                p2 = eng.pick_next(ctx, "hybrid")
                assert p2 is not None
                self.assertEqual(p2.source, "local")
                ctx.exclude_paths.add(str(p2.path.resolve()))
                ctx.exclude_titles.add(p2.title)

                p3 = eng.pick_next(ctx, "hybrid")
                assert p3 is not None
                self.assertEqual(p3.source, "online")
                self.assertIn("Fresh Drop", p3.title)

                # 在线模式遇到连续下载失败 → 自动触发退避并用本地曲库垫场不断音
                def fail_dl(*_a):
                    raise RuntimeError("429 Too Many Requests")

                eng_fail = AutopilotEngine(
                    mgr,
                    download_fn=fail_dl,
                    online_rec_fn=lambda *_a, **_kw: [
                        {"id": "601", "name": "Fail 1", "artist_text": "X", "reason": "精选"},
                        {"id": "602", "name": "Fail 2", "artist_text": "Y", "reason": "精选"},
                    ],
                    index_fn=ok_idx,
                )
                fb = eng_fail.pick_next(ctx, "online")
                self.assertIsNotNone(fb)
                assert fb is not None
                self.assertEqual(fb.source, "local_fallback")
            finally:
                mgr.close()

    def test_prune_download_cache_respects_protected_and_oldest_first(self):
        """下载缓存超限时按最久未用优先清理，绝不删除正在播放/队列中的受保护文件。"""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_old = d / "old.mp3"
            p_mid = d / "mid.mp3"
            p_new = d / "new.mp3"
            for idx, p in enumerate((p_old, p_mid, p_new)):
                _write_fake_audio(p, size=100_000)
                ts = time.time() - (300 - idx * 100)
                os.utime(p, (ts, ts))

            removed = prune_download_cache(d, protected_paths={str(p_old)}, max_bytes=240_000)
            self.assertEqual(removed, 1)
            self.assertTrue(p_old.exists())   # 受保护的绝不被删
            self.assertFalse(p_mid.exists())  # 次旧的被清掉
            self.assertTrue(p_new.exists())

    def test_auto_fill_rest_api_modes(self):
        """验证 /api/auto_fill 支持 4 种模式、兼容布尔 enabled 字段并拦截非法模式。"""
        with tempfile.TemporaryDirectory() as td:
            mgr = LibraryManager(config_dir=Path(td) / "cfg", downloads_dir=Path(td) / "dl", discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            try:
                client = TestClient(create_app(ctrl))
                for mode in ("local", "hybrid", "online", "off"):
                    r = client.post("/api/auto_fill", json={"mode": mode})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["auto_fill_mode"], mode)
                    self.assertEqual(r.json()["auto_fill"], mode != "off")
                # 兼容旧布尔写法
                r_bool = client.post("/api/auto_fill", json={"enabled": True})
                self.assertEqual(r_bool.status_code, 200)
                self.assertEqual(r_bool.json()["auto_fill_mode"], "hybrid")
                # 非法模式返回 400
                self.assertEqual(client.post("/api/auto_fill", json={"mode": "bogus"}).status_code, 400)
            finally:
                ctrl.close()

    def test_parallel_batch_audition_runs_concurrently_and_picks_global_best(self):
        """在线续歌必须真正并发下载整批候选并全局择优（而非撞到第一首勉强及格的就收手）。"""
        import threading

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            try:
                e_anchor = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                e_barely = np.array([0.66, 0.75, 0.0, 0.0], dtype=np.float32)  # dist=0.34 (勉强过线)
                e_ideal = np.array([0.99, 0.14, 0.0, 0.0], dtype=np.float32)   # dist=0.01 (天作之合)
                e_great = np.array([0.97, 0.24, 0.0, 0.0], dtype=np.float32)   # dist=0.03 (极佳)

                fake_online = [
                    {"id": "11", "name": "Barely Passing", "artist_text": "ArtA", "reason": "歌单"},
                    {"id": "12", "name": "VIP Failed", "artist_text": "ArtB", "reason": "歌单"},
                    {"id": "13", "name": "Ideal Match", "artist_text": "ArtC", "reason": "合作艺人"},
                    {"id": "14", "name": "Great RunnerUp", "artist_text": "ArtD", "reason": "合作艺人"},
                ]
                profiles = {
                    "Barely Passing": (159.5, 0.60, "HardTrap", e_barely, 0.50),  # +7.8% 变速、弱置信度
                    "Ideal Match": (147.2, 0.96, "HardTrap", e_ideal, 0.85),      # -0.5% 变速、极佳匹配
                    "Great RunnerUp": (149.8, 0.92, "HardTrap", e_great, 0.82),   # +1.2% 变速、次优匹配
                }

                active_lock = threading.Lock()
                in_flight = 0
                max_concurrent = 0

                def parallel_dl(sid: str, name: str, artist: str) -> Path:
                    nonlocal in_flight, max_concurrent
                    with active_lock:
                        in_flight += 1
                        max_concurrent = max(max_concurrent, in_flight)
                    try:
                        time.sleep(0.06)
                        if sid == "12":
                            raise RuntimeError("VIP restricted")
                        p = mgr.downloads_dir / f"{artist} - {name} [{sid}].mp3"
                        _write_fake_audio(p)
                        return p
                    finally:
                        with active_lock:
                            in_flight -= 1

                def fake_index(path_str: str) -> bool:
                    p = Path(path_str)
                    for key, (bpm, conf, genre, emb, energy) in profiles.items():
                        if key in p.name:
                            mgr.record_analyzed_track(
                                p,
                                SimpleNamespace(
                                    grid=SimpleNamespace(bpm=bpm, confidence=conf),
                                    genre_label=genre,
                                    genre_embedding=emb,
                                    audio=None, sr=44100,
                                ),
                                energy=energy,
                            )
                            return True
                    return False

                eng = AutopilotEngine(
                    mgr,
                    download_fn=parallel_dl,
                    online_rec_fn=lambda *_a, **_kw: fake_online,
                    index_fn=fake_index,
                    batch_size=4,
                )
                ctx = AutopilotContext(
                    anchor=recommend.RecommendAnchor(
                        title="Travis Scott - FEIN",
                        bpm=148.0,
                        genre="HardTrap",
                        vibe_mode="peak",
                        genre_embedding=e_anchor,
                    ),
                    session_centroid_emb=e_anchor,
                )

                picks = eng.pick_batch(ctx, "online", want=2)
                # 1. 验证确实并发下载了（至少 2 个下载线程同时在飞）
                self.assertGreaterEqual(max_concurrent, 2)
                # 2. 验证全局择优：跳过排第一但勉强过线的 Barely Passing，挑中 Ideal Match + Great RunnerUp
                self.assertEqual(len(picks), 2)
                self.assertIn("Ideal Match", picks[0].title)
                self.assertIn("Great RunnerUp", picks[1].title)
                # 3. 单首 VIP 失败不应触发全线退避，且落选的 Barely Passing 仍保留在本地索引库
                self.assertLessEqual(eng._online_backoff_until, time.time())
                self.assertEqual(len(mgr.query_tracks(only_recommend_enabled=False, min_tier=1)), 3)
            finally:
                mgr.close()

    def test_same_song_detection_blocks_bilibili_inverted_title_and_acoustic_duplicate(self):
        """必须拦截同一首歌的倒装 B 站搬运标题（如 `「公鸭」God's Plan - Drake` vs `Drake - God's Plan [531777461]`）以及同 BPM 同 CLAP 声学重复。"""
        self.assertTrue(
            recommend.is_same_song(
                "Drake - God's Plan [531777461]",
                "「公鸭」God's Plan - Drake 德雷克 百万级装备试听【Hi-Res】",
            )
        )
        self.assertTrue(
            recommend.is_same_song(
                "Migos, Lil Uzi Vert - Bad and Boujee [427595614]",
                "【欧美嘻哈新歌速递】Migos - Bad and Boujee ft. Lil Uzi Vert（官方MV）",
            )
        )
        self.assertFalse(
            recommend.is_same_song(
                "Drake - God's Plan [531777461]",
                "Drake - Knife Talk",
            )
        )
        # 声学同曲防重：即使标题完全不同，同 BPM + CLAP 距离 < 0.035 也必须被安检拦下
        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        tr_dup = IndexedTrack(
            path="/tmp/dup.mp3", library_id="lib1", title="Unrelated Name - Copy",
            artist="Unrelated Name", song="Copy", norm_key="unrelated:copy",
            song_key="copy", duration_sec=199.0, bpm=77.4, genre_label="MelodicTrap",
            energy=0.6, clap_emb=emb, tier=2,
        )
        ctx = AutopilotContext(
            anchor=recommend.RecommendAnchor(
                title="Drake - God's Plan [531777461]", bpm=77.4, genre="MelodicTrap", genre_embedding=emb
            ),
            session_centroid_emb=emb,
        )
        ok, _, reason = audition_track(tr_dup, ctx)
        self.assertFalse(ok)
        self.assertIn("同一首", reason)

    def test_session_seed_anchor_blocks_gradual_drift_and_collab_prefers_frequent_peers(self):
        """开场种子锚点必须拦住逐步漂移（即使相邻单步距离 < 0.25）；合作艺人优先频次最高的同圈搭档。"""
        e_seed = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        e_mid = np.array([np.cos(np.deg2rad(28)), np.sin(np.deg2rad(28)), 0.0], dtype=np.float32)
        # 距当前仅 27° (dist=0.11)，但距开场种子 55° (dist=0.43 > 0.34)
        e_pop = np.array([np.cos(np.deg2rad(55)), np.sin(np.deg2rad(55)), 0.0], dtype=np.float32)
        tr_pop = IndexedTrack(
            path="/tmp/pop.mp3", library_id="dl", title="Boyband - Alive",
            artist="Boyband", song="Alive", norm_key="boyband:alive", song_key="alive",
            duration_sec=200.0, bpm=87.0, genre_label="R&B-Slow", energy=0.6,
            clap_emb=e_pop, tier=2,
        )
        ctx = AutopilotContext(
            anchor=recommend.RecommendAnchor(title="Mid - Song", bpm=86.0, genre="MelodicTrap", genre_embedding=e_mid),
            session_centroid_emb=e_mid,
            session_seed_emb=e_seed,
        )
        ok, _, detail = audition_track(tr_pop, ctx, strict_online=True)
        self.assertFalse(ok)
        self.assertIn("开场风格", detail)

        # 合作艺人频次排序：PopCameo 仅在第 0 首出现 1 次，TruePeer 在 3 首里出现 → 必须优先 TruePeer
        fake_hot = [
            {"id": "1", "name": "Radio Hit", "artists": ["Anchor", "PopCameo"], "artist_ids": [(1, "Anchor"), (99, "PopCameo")], "artist_text": "Anchor, PopCameo", "duration_sec": 180.0},
            {"id": "2", "name": "Trap 1", "artists": ["Anchor", "TruePeer"], "artist_ids": [(1, "Anchor"), (2, "TruePeer")], "artist_text": "Anchor, TruePeer", "duration_sec": 180.0},
            {"id": "3", "name": "Trap 2", "artists": ["Anchor", "TruePeer"], "artist_ids": [(1, "Anchor"), (2, "TruePeer")], "artist_text": "Anchor, TruePeer", "duration_sec": 180.0},
            {"id": "4", "name": "Trap 3", "artists": ["Anchor", "TruePeer"], "artist_ids": [(1, "Anchor"), (2, "TruePeer")], "artist_text": "Anchor, TruePeer", "duration_sec": 180.0},
            {"id": "5", "name": "Trap 4", "artists": ["Anchor", "Peer2"], "artist_ids": [(1, "Anchor"), (3, "Peer2")], "artist_text": "Anchor, Peer2", "duration_sec": 180.0},
            {"id": "6", "name": "Trap 5", "artists": ["Anchor", "Peer2"], "artist_ids": [(1, "Anchor"), (3, "Peer2")], "artist_text": "Anchor, Peer2", "duration_sec": 180.0},
        ]
        fetched_collabs = []

        def fake_fetch(aid):
            if aid == 1:
                return fake_hot
            fetched_collabs.append(aid)
            return [{"id": f"c{aid}", "name": f"Song {aid}", "artists": [f"A{aid}"], "artist_ids": [(aid, f"A{aid}")], "artist_text": f"A{aid}", "duration_sec": 180.0}]

        from unittest.mock import patch
        with (
            patch.object(recommend, "_resolve_artist_id", return_value=(1, "Anchor")),
            patch.object(recommend, "_fetch_artist_hot_songs", side_effect=fake_fetch),
            patch.object(recommend, "_fetch_playlist_tracks", return_value=[]),
        ):
            recommend.recommend_online(recommend.RecommendAnchor(title="Anchor - Seed"), limit=6)
        self.assertEqual(set(fetched_collabs), {2, 3})
        self.assertNotIn(99, fetched_collabs)

    def test_local_batch_scans_full_library_without_truncating_seed_valid_track(self):
        """本地续歌必须全量过三锚点安检，不能先按单锚点 limit=16 截断而裁掉唯一满足种子门禁的曲目。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / "music"
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            try:
                e_seed = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                # 当前锚点卡在 0.34 种子边界内（angle=48° -> dist=0.331）
                e_cur = np.array([np.cos(np.deg2rad(48)), np.sin(np.deg2rad(48)), 0.0], dtype=np.float32)
                # 20 首离当前极近（56° -> g_cur=0.01），但离种子超限（g_seed=0.44 > 0.34）
                e_far_seed = np.array([np.cos(np.deg2rad(56)), np.sin(np.deg2rad(56)), 0.0], dtype=np.float32)
                # 1 首离当前稍远（20° -> g_cur=0.12），但离种子很近（g_seed=0.06 <= 0.34）
                e_valid = np.array([np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20)), 0.0], dtype=np.float32)

                for i in range(20):
                    p = music / f"TrapArt{i} - CloseButDrift {i}.mp3"
                    _write_fake_audio(p)
                p_valid = music / "Uzi - Money Longer.mp3"
                _write_fake_audio(p_valid)
                mgr.add_library(music, name="测试库")

                for i in range(20):
                    p = music / f"TrapArt{i} - CloseButDrift {i}.mp3"
                    mgr.record_analyzed_track(
                        p,
                        SimpleNamespace(
                            grid=SimpleNamespace(bpm=128.0 + i * 0.05),
                            genre_label="MelodicTrap",
                            genre_embedding=e_far_seed,
                            audio=None, sr=44100,
                        ),
                        energy=0.80,
                    )
                mgr.record_analyzed_track(
                    p_valid,
                    SimpleNamespace(
                        grid=SimpleNamespace(bpm=134.0),
                        genre_label="MelodicTrap",
                        genre_embedding=e_valid,
                        audio=None, sr=44100,
                    ),
                    energy=0.75,
                )

                eng = AutopilotEngine(mgr)
                ctx = AutopilotContext(
                    anchor=recommend.RecommendAnchor(
                        title="Don Toliver - No Idea", bpm=128.0, genre="MelodicTrap",
                        vibe_mode="peak", genre_embedding=e_cur,
                    ),
                    session_centroid_emb=e_cur,
                    session_seed_emb=e_seed,
                )
                picks = eng.pick_batch(ctx, "local", want=2)
                self.assertEqual([p.title for p in picks], ["Uzi - Money Longer"])
            finally:
                mgr.close()

    def test_pick_rescue_ladders_relax_seed_recycle_history_and_relax_gates(self):
        """队列见底且严格安检返回空时，必须按 relax_seed → recycle_history → relax_all 分级保底不断音。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / "music"
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            self.addCleanup(ctrl.close)

            e_seed = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            e_cur = np.array([0.661, 0.750, 0.0], dtype=np.float32)
            # 距当前曲 g_cur≈0.17（正常同曲风非同曲），距开场种子 g_seed=0.43 > 0.34
            e_peer = np.array([0.570, 0.600, 0.561], dtype=np.float32)
            e_old = np.array([0.820, 0.450, 0.354], dtype=np.float32)
            e_recent = np.array([0.820, 0.450, -0.354], dtype=np.float32)
            e_wild = np.array([0.0, 0.0, 1.0], dtype=np.float32)

            p_peer = music / "Travis Scott - YOSEMITE.mp3"
            p_old = music / "Nav - Recap.mp3"
            p_recent = music / "Recent - Track.mp3"
            p_wild = music / "Wild - OutOfBpm.mp3"
            for p in (p_peer, p_old, p_recent, p_wild):
                _write_fake_audio(p)
            mgr.add_library(music, name="保底库")

            def _rec(path: Path, bpm: float, emb: np.ndarray, genre: str = "MelodicTrap"):
                tr = SimpleNamespace(
                    grid=SimpleNamespace(bpm=bpm), genre_label=genre,
                    genre_embedding=emb, audio=None, sr=44100,
                )
                mgr.record_analyzed_track(path, tr, energy=0.8)
                return tr

            _rec(p_peer, 127.7, e_peer)
            tr_old = _rec(p_old, 128.0, e_old)
            tr_recent = _rec(p_recent, 128.0, e_recent)
            _rec(p_wild, 96.0, e_wild, genre="R&B-Slow")

            # 1) 第 1 级：严格模式因 g_seed > 0.34 返回空，pick_rescue 放宽种子门禁选中同风格 YOSEMITE
            ctx_seed = AutopilotContext(
                anchor=recommend.RecommendAnchor(
                    title="Don Toliver - No Idea", bpm=128.0, genre="MelodicTrap", genre_embedding=e_cur,
                ),
                session_centroid_emb=e_cur,
                session_seed_emb=e_seed,
                exclude_titles={"Nav - Recap", "Recent - Track"},
                exclude_paths={str(p_old.resolve()), str(p_recent.resolve())},
            )
            self.assertEqual(ctrl.autopilot.pick_batch(ctx_seed, "local", want=1), [])
            picks1, tier1 = ctrl.autopilot.pick_rescue(ctx_seed, "local")
            self.assertEqual(tier1, "relax_seed")
            self.assertEqual([p.title for p in picks1], ["Travis Scott - YOSEMITE"])

            # 2) 第 2 级：未播曲全耗尽 → 复用冷却窗外的早期历史曲目 Nav - Recap，且 enqueue + register_analyzed 放行
            old_item = ctrl.queue.add_pending(p_old.resolve())
            old_item.track = tr_old
            recent_item = ctrl.queue.add_pending(p_recent.resolve())
            recent_item.track = tr_recent
            playing_item = ctrl.queue.add_pending(root / "Don Toliver - No Idea.mp3")
            playing_item.track = SimpleNamespace(
                grid=SimpleNamespace(bpm=128.0), genre_label="MelodicTrap",
                genre_embedding=e_cur, audio=None, sr=44100,
            )
            ctrl.queue.playing = playing_item
            ctrl.queue.history = [old_item, recent_item]

            ctx_dry = replace(
                ctx_seed,
                exclude_titles={"Travis Scott - YOSEMITE", "Nav - Recap", "Recent - Track", "Wild - OutOfBpm"},
                exclude_paths={str(p.resolve()) for p in (p_peer, p_old, p_recent, p_wild)},
            )
            with ctrl._lock:
                recycled_ctx = ctrl._build_autopilot_context_locked(history_cooldown=1)
            recycled_ctx = replace(
                recycled_ctx,
                exclude_titles=recycled_ctx.exclude_titles | {"Travis Scott - YOSEMITE", "Wild - OutOfBpm"},
                exclude_paths=recycled_ctx.exclude_paths | {str(p_peer.resolve()), str(p_wild.resolve())},
            )
            picks2, tier2 = ctrl.autopilot.pick_rescue(ctx_dry, "local", recycled_ctx=recycled_ctx)
            self.assertEqual(tier2, "recycle_history")
            self.assertEqual([p.title for p in picks2], ["Nav - Recap"])

            # 验证回收的早期历史曲目不会被 enqueue_paths / register_analyzed 误杀，而冷却窗内的近期曲目仍被拦截
            self.assertEqual(ctrl.enqueue_paths([p_recent], auto_added=True, history_cooldown=1), [])
            created = ctrl.enqueue_paths([p_old], auto_added=True, history_cooldown=1)
            self.assertEqual(len(created), 1)
            q_item = ctrl._analyze_queue.pop(0)
            with (
                patch("autodj.live.queue.populate_genre_features"),
                patch("autodj.live.queue.choose_clip", return_value=SimpleNamespace(start=0.0, end=60.0, energy=0.8)),
                patch("autodj.live.queue.live_track_gain", return_value=1.0),
                patch("autodj.live.queue.live_vocal_balance", return_value=(0.0, 0.0)),
                patch.object(ctrl.queue, "_refresh_pool_energies"),
                patch.object(ctrl.queue, "reorder_upcoming"),
            ):
                self.assertIsNotNone(ctrl.queue.register_analyzed(q_item, tr_old))

            # 3) 第 3 级：仅剩大跨度 BPM/曲风曲目时仍能极限保底续播，不静音停机
            ctx_wild_only = AutopilotContext(
                anchor=recommend.RecommendAnchor(
                    title="Don Toliver - No Idea", bpm=128.0, genre="MelodicTrap", genre_embedding=e_cur,
                ),
                session_centroid_emb=e_cur,
                session_seed_emb=e_seed,
                exclude_titles={"Travis Scott - YOSEMITE", "Nav - Recap", "Recent - Track"},
                exclude_paths={str(p_peer.resolve()), str(p_old.resolve()), str(p_recent.resolve())},
            )
            picks3, tier3 = ctrl.autopilot.pick_rescue(ctx_wild_only, "local")
            self.assertEqual(tier3, "relax_all")
            self.assertEqual([p.title for p in picks3], ["Wild - OutOfBpm"])

    def test_online_seed_skip_does_not_block_relax_seed_rescue_and_resets_on_new_anchor(self):
        """仅因种子门禁被跳过的在线曲目在 relax_seed 保底时可被重评；切换锚点后清空旧锚点试音跳过记录。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            try:
                e_seed = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                e_cur = np.array([0.661, 0.750, 0.0], dtype=np.float32)
                e_peer = np.array([0.570, 0.600, 0.561], dtype=np.float32)
                e_other = np.array([0.800, 0.400, 0.447], dtype=np.float32)

                dl_calls: list[str] = []

                def fake_dl(sid: str, name: str, artist: str) -> Path:
                    dl_calls.append(sid)
                    p = mgr.downloads_dir / f"{artist} - {name} [{sid}].mp3"
                    _write_fake_audio(p)
                    return p

                def fake_idx(path_str: str) -> bool:
                    p = Path(path_str)
                    bpm = 128.0 if "YOSEMITE" in p.name else 80.0
                    mgr.record_analyzed_track(
                        p,
                        SimpleNamespace(
                            grid=SimpleNamespace(bpm=bpm),
                            genre_label="MelodicTrap",
                            genre_embedding=e_peer,
                            audio=None, sr=44100,
                        ),
                        energy=0.8,
                    )
                    return True

                cands = [
                    {"id": "701", "name": "YOSEMITE", "artist_text": "Travis Scott", "reason": "合作艺人"},
                    {"id": "702", "name": "SlowCut", "artist_text": "Other", "reason": "歌单"},
                ]
                eng = AutopilotEngine(
                    mgr,
                    download_fn=fake_dl,
                    online_rec_fn=lambda *_a, **_kw: cands,
                    index_fn=fake_idx,
                )
                ctx = AutopilotContext(
                    anchor=recommend.RecommendAnchor(
                        title="Don Toliver - No Idea", bpm=128.0, genre="MelodicTrap", genre_embedding=e_cur,
                    ),
                    session_centroid_emb=e_cur,
                    session_seed_emb=e_seed,
                )
                # 首次严格在线试音：701 因开场种子拒掉进 _seed_skip_ids，702 因速度拒掉进 _audition_skip_ids
                self.assertEqual(eng.pick_batch(ctx, "online", want=1), [])
                self.assertIn("701", eng._seed_skip_ids)
                self.assertIn("702", eng._audition_skip_ids)
                # 同一锚点再次严格调用不再重复下载
                self.assertEqual(eng.pick_batch(ctx, "online", want=1), [])
                self.assertEqual(len(dl_calls), 2)

                # relax_seed 保底时 701 不被 _seed_skip_ids 锁死，能够顺利救场
                rescue_picks, tier = eng.pick_rescue(ctx, "online")
                self.assertEqual(tier, "relax_seed")
                self.assertEqual(len(rescue_picks), 1)
                self.assertIn("YOSEMITE", rescue_picks[0].title)

                # 切换到新锚点（80 BPM）时自动清空旧锚点跳过记录，702 可以重新通过安检
                ctx_new = AutopilotContext(
                    anchor=recommend.RecommendAnchor(
                        title="New - Ballad", bpm=80.0, genre="MelodicTrap", genre_embedding=e_other,
                    ),
                    session_centroid_emb=e_other,
                )
                picks_new = eng.pick_batch(ctx_new, "online", want=1)
                self.assertEqual(len(picks_new), 1)
                self.assertIn("SlowCut", picks_new[0].title)
            finally:
                mgr.close()

    def test_controller_autofill_rescues_seed_dead_end_and_warns_when_exhausted(self):
        """队列见底且严格模式撞上开场种子死胡同时，控制器自动触发防断音保底入队；彻底无歌时写入节流告警。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / "music"
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            self.addCleanup(ctrl.close)

            e_seed = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            e_cur = np.array([0.661, 0.750, 0.0], dtype=np.float32)
            e_peer = np.array([0.570, 0.600, 0.561], dtype=np.float32)

            p_peer = music / "Travis Scott - YOSEMITE.mp3"
            _write_fake_audio(p_peer)
            mgr.add_library(music, name="救场库")
            mgr.record_analyzed_track(
                p_peer,
                SimpleNamespace(
                    grid=SimpleNamespace(bpm=127.7), genre_label="MelodicTrap",
                    genre_embedding=e_peer, audio=None, sr=44100,
                ),
                energy=0.82,
            )

            playing = ctrl.queue.add_pending(root / "Don Toliver - No Idea.mp3")
            playing.track = SimpleNamespace(
                grid=SimpleNamespace(bpm=128.0), genre_label="MelodicTrap",
                genre_embedding=e_cur, audio=None, sr=44100,
            )
            ctrl.queue.playing = playing
            ctrl.deck_a = SimpleNamespace(track=playing.track)
            ctrl._session_seed_embs = [e_seed]
            ctrl.auto_fill_mode = "local"
            ctrl._last_autofill_ts = 0.0

            ctrl._maybe_autofill()
            deadline = time.time() + 3.0
            while ctrl._autofill_in_flight and time.time() < deadline:
                time.sleep(0.02)

            self.assertEqual([it.title for it in ctrl._analyze_queue], ["Travis Scott - YOSEMITE"])
            self.assertTrue(any("放宽开场风格限制" in e["msg"] for e in ctrl.events), ctrl.events)

            # 清空所有曲目后再次触发 → 必须写入告警日志，不再静默失败
            ctrl._analyze_queue.clear()
            p_peer.unlink()
            ctrl._last_autofill_ts = 0.0
            ctrl._maybe_autofill()
            deadline = time.time() + 3.0
            while ctrl._autofill_in_flight and time.time() < deadline:
                time.sleep(0.02)

            warn_msgs = [e["msg"] for e in ctrl.events if e["level"] == "warn"]
            self.assertTrue(any("暂未找到可接曲目" in m for m in warn_msgs), ctrl.events)

    def test_upgrade_budget_stops_polling_and_prevents_weak_slot_starvation(self):
        """无更优解的短板曲达到预算后应停止无效轮询，并让位给队列中其余可改进短板曲。"""
        import math
        from autodj.clip import Clip
        from autodj.live.autopilot import AutopilotPick
        from autodj.live.queue import QueueItem, TrackStatus

        def _emb(deg: float) -> np.ndarray:
            rad = math.radians(deg)
            v = np.zeros(16, dtype=np.float32)
            v[0], v[1] = math.cos(rad), math.sin(rad)
            return v

        def _mk(name: str, bpm: float, deg: float, timbre: float, energy: float = 0.65):
            tr = SimpleNamespace(
                name=name,
                grid=SimpleNamespace(bpm=bpm, confidence=0.9),
                loudness=-12.0,
                timbre=np.full(13, timbre, dtype=np.float32),
                clip_timbre=np.full(13, timbre, dtype=np.float32),
                clip_stem_ratio=np.array([0.3, 0.3, 0.4], dtype=np.float32),
                clip_style=np.zeros(9, dtype=np.float32),
                genre_embedding=_emb(deg),
                genre_label="HipHop",
                vocal_tonal=0.5,
                audio=None,
                curves=None,
                sr=44100,
            )
            return tr, Clip(start=0.0, end=90.0, bars=32, energy=energy)

        def _sync_autofill(ctrl: LiveDJController, sim_now: float) -> bool:
            ran = []

            class _SyncThread:
                def __init__(self, target, daemon=True, name=""):
                    self._target = target

                def start(self):
                    ran.append(True)
                    self._target()

            with patch("autodj.live.controller.time.time", return_value=sim_now), \
                 patch("autodj.live.controller.threading.Thread", _SyncThread):
                ctrl._maybe_autofill()
            return bool(ran)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            self.addCleanup(ctrl.close)
            ctrl.auto_fill_mode = "local"
            ctrl.deck_a = SimpleNamespace(track=None)
            ctrl.queue._refresh_pool_energies = lambda: None

            anchor_tr, anchor_cl = _mk("Anchor", 90.0, 0.0, 0.0)
            w0_tr, w0_cl = _mk("W0_Unimprovable", 91.0, 25.0, 2.8)
            w1_tr, w1_cl = _mk("W1_Improvable", 95.0, 48.0, 0.5)
            g2_tr, g2_cl = _mk("G2_Good", 91.4, 28.0, 2.8)
            g3_tr, g3_cl = _mk("G3_Good", 91.6, 30.0, 2.8)
            rep_tr, rep_cl = _mk("Rep1_Great", 91.2, 27.0, 2.8)

            def _item(fname: str, tr, cl, auto_added: bool = True) -> QueueItem:
                p = root / fname
                _write_fake_audio(p)
                it = QueueItem(
                    id=fname.split(".")[0], path=p, title=p.stem,
                    status=TrackStatus.READY, auto_added=auto_added,
                )
                it.track, it.clip = tr, cl
                return it

            ctrl.queue.playing = _item("Anchor.wav", anchor_tr, anchor_cl, auto_added=False)
            ctrl.queue.upcoming = [
                _item("W0_Unimprovable.wav", w0_tr, w0_cl),
                _item("W1_Improvable.wav", w1_tr, w1_cl),
                _item("G2_Good.wav", g2_tr, g2_cl),
                _item("G3_Good.wav", g3_tr, g3_cl),
            ]
            for it in ctrl.queue.upcoming:
                ctrl.queue._items[it.id] = it

            rep_path = root / "Rep1_Great.wav"
            _write_fake_audio(rep_path)

            def _fast_enqueue(paths, *, auto_added=False, replaces_id=None, history_cooldown=None):
                new_it = _item("Rep1_Great.wav", rep_tr, rep_cl, auto_added=auto_added)
                pos = next(i for i, u in enumerate(ctrl.queue.upcoming) if u.id == replaces_id)
                old_it = ctrl.queue.upcoming.pop(pos)
                ctrl.queue._items.pop(old_it.id, None)
                ctrl.queue._items[new_it.id] = new_it
                ctrl.queue.upcoming.insert(pos, new_it)
                return [{"id": new_it.id, "path": str(rep_path.resolve())}]

            ctrl.enqueue_paths = _fast_enqueue

            polled_anchors: list[str] = []

            def _pick(ctx, mode, want=1):
                polled_anchors.append(ctx.anchor.title)
                if ctx.anchor.title == "Anchor":
                    # W0 无法被更优替代
                    return [AutopilotPick(path=rep_path, title="Rep1_Great", source="local", reason="same", score=0.25)]
                # W1 可以被 Rep1_Great 显著优化
                return [AutopilotPick(path=rep_path, title="Rep1_Great", source="local", reason="great", score=0.04)]

            ctrl.autopilot.pick_batch = _pick

            # 模拟 5 分钟调度，每 1 秒 tick 一次
            for t in range(100, 400):
                _sync_autofill(ctrl, float(t))

            # local 模式下 W0 只尝试 1 次即让位给 W1，之后 W1 被替换且整条队列不再空转
            self.assertEqual(polled_anchors, ["Anchor", "W0_Unimprovable"])
            self.assertEqual(
                [it.title for it in ctrl.queue.upcoming],
                ["W0_Unimprovable", "Rep1_Great", "G2_Good", "G3_Good"],
            )

            # 切换到 hybrid（在线模式）后允许最多 2 次尝试（因在线搜索具探索性），但同样不会无限轮询
            polled_anchors.clear()
            ctrl.auto_fill_mode = "hybrid"
            ctrl.notify_queue_context_changed()
            for t in range(500, 800):
                _sync_autofill(ctrl, float(t))
            self.assertEqual(polled_anchors, ["Anchor", "Anchor"])

    def test_upgrade_event_driven_wakes_immediately_and_unlocks_budget_on_context_change(self):
        """切情绪/置顶/点 👎 后应立即唤醒短板重评（不等待 25s 冷却），且新上下文自动解锁旧预算。"""
        import math
        from autodj.clip import Clip
        from autodj.live.autopilot import AutopilotPick
        from autodj.live.queue import QueueItem, TrackStatus

        def _emb(deg: float) -> np.ndarray:
            rad = math.radians(deg)
            v = np.zeros(16, dtype=np.float32)
            v[0], v[1] = math.cos(rad), math.sin(rad)
            return v

        def _mk(name: str, bpm: float, deg: float, timbre: float, energy: float):
            tr = SimpleNamespace(
                name=name,
                grid=SimpleNamespace(bpm=bpm, confidence=0.9),
                loudness=-12.0,
                timbre=np.full(13, timbre, dtype=np.float32),
                clip_timbre=np.full(13, timbre, dtype=np.float32),
                clip_stem_ratio=np.array([0.3, 0.3, 0.4], dtype=np.float32),
                clip_style=np.zeros(9, dtype=np.float32),
                genre_embedding=_emb(deg),
                genre_label="HipHop",
                vocal_tonal=0.5,
                audio=None,
                curves=None,
                sr=44100,
            )
            return tr, Clip(start=0.0, end=90.0, bars=32, energy=energy)

        def _sync_autofill(ctrl: LiveDJController, sim_now: float) -> bool:
            ran = []

            class _SyncThread:
                def __init__(self, target, daemon=True, name=""):
                    self._target = target

                def start(self):
                    ran.append(True)
                    self._target()

            with patch("autodj.live.controller.time.time", return_value=sim_now), \
                 patch("autodj.live.controller.threading.Thread", _SyncThread):
                ctrl._maybe_autofill()
            return bool(ran)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            self.addCleanup(ctrl.close)
            ctrl.auto_fill_mode = "local"
            ctrl.deck_a = SimpleNamespace(track=None)
            ctrl.queue._refresh_pool_energies = lambda: None

            anchor_tr, anchor_cl = _mk("Anchor", 90.0, 0.0, 0.0, 0.5)
            u0_tr, u0_cl = _mk("U0_Chill", 91.5, 25.0, 2.5, 0.1)
            u1_tr, u1_cl = _mk("U1_Ok", 90.5, 28.0, 0.2, 0.65)
            u2_tr, u2_cl = _mk("U2_Ok", 91.0, 30.0, 0.2, 0.65)
            u3_tr, u3_cl = _mk("U3_Ok", 91.5, 32.0, 0.2, 0.65)
            cand_path = root / "Cand_Peak.wav"
            _write_fake_audio(cand_path)

            def _item(fname: str, tr, cl, auto_added: bool = True) -> QueueItem:
                p = root / fname
                _write_fake_audio(p)
                it = QueueItem(
                    id=fname.split(".")[0], path=p, title=p.stem,
                    status=TrackStatus.READY, auto_added=auto_added,
                )
                it.track, it.clip = tr, cl
                return it

            ctrl.queue.playing = _item("Anchor.wav", anchor_tr, anchor_cl, auto_added=False)
            ctrl.queue.upcoming = [
                _item("U0_Chill.wav", u0_tr, u0_cl),
                _item("U1_Ok.wav", u1_tr, u1_cl),
                _item("U2_Ok.wav", u2_tr, u2_cl),
                _item("U3_Ok.wav", u3_tr, u3_cl),
            ]
            for it in ctrl.queue.upcoming:
                ctrl.queue._items[it.id] = it

            # 先在 auto 模式下耗尽 U0_Chill 的换血预算
            ctrl.autopilot.pick_batch = lambda ctx, mode, want=1: [
                AutopilotPick(path=cand_path, title="Cand_NotBetter", source="local", reason="same", score=0.50)
            ]
            self.assertTrue(_sync_autofill(ctrl, 100.0))
            ctrl._last_autofill_empty_ts = 100.0

            # 2 秒后用户切换到 peak 模式：即使刚过 2 秒且曾有 empty 退避，也必须立刻唤醒并解锁预算
            enqueued = []
            ctrl.enqueue_paths = lambda paths, **kw: (enqueued.append((paths, kw)), [{"id": "new", "path": str(paths[0])}])[1]
            ctrl.autopilot.pick_batch = lambda ctx, mode, want=1: [
                AutopilotPick(path=cand_path, title="Cand_Peak", source="local", reason="peak", score=0.04)
            ]
            ctrl.set_vibe_mode("peak")
            self.assertTrue(_sync_autofill(ctrl, 102.0))
            self.assertEqual(len(enqueued), 1)

            # 置顶另一首歌改变弱项前驱后应立即唤醒（不必等 25s 冷却）
            ctrl._last_autofill_ts = 200.0
            ctrl._last_upgrade_ts = 200.0
            # 把当前倒数第二首（U0_Chill 的前驱）置顶到队首，改变 U0_Chill 的前驱锚点
            u0_idx = next(i for i, u in enumerate(ctrl.queue.upcoming) if u.title == "U0_Chill")
            prev_before_pin = ctrl.queue.upcoming[u0_idx - 1]
            self.assertTrue(ctrl.pin_next_item(prev_before_pin.id))
            self.assertTrue(_sync_autofill(ctrl, 202.0))

            # 点 👎 避开后立即重置冷却并递增上下文代数，同时自动重排待播队列
            ctrl._last_autofill_ts = 300.0
            ctrl._last_upgrade_ts = 300.0
            old_epoch = ctrl._upgrade_context_epoch
            fake_fb = root / "feedback.json"
            with patch("autodj.live.controller.FEEDBACK", fake_fb):
                ctrl.record_feedback("Anchor", "U1_Ok", liked=False)
            self.assertEqual(ctrl._upgrade_context_epoch, old_epoch + 1)
            self.assertEqual(ctrl._last_upgrade_ts, 0.0)
            self.assertEqual(ctrl._last_autofill_ts, 0.0)


if __name__ == "__main__":
    unittest.main()
