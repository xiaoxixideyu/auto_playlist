"""智能 DJ 台后端服务 (FastAPI) 与二进制音频桥接协议测试。"""

import json
import struct
import subprocess
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from autodj.live.audio_bridge import RustAudioBridge, default_engine_binary
from autodj.live.server import LiveDJController, create_app


class TestLiveServer(unittest.TestCase):
    def test_rest_api_endpoints_and_presets(self):
        ctrl = LiveDJController(use_rust_engine=False)
        try:
            app = create_app(ctrl)
            client = TestClient(app)

            r = client.get("/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("<title>Elision</title>", r.text)

            st = client.get("/api/state").json()
            self.assertIn("telemetry", st)
            self.assertIn("upcoming", st)
            self.assertIn("parked", st)

            presets = client.get("/api/presets").json()
            self.assertIsInstance(presets, list)

            self.assertTrue(client.post("/api/play").json()["ok"])
            self.assertTrue(client.post("/api/pause").json()["ok"])
            self.assertTrue(client.post("/api/volume", json={"gain": 0.85}).json()["ok"])
            for mode in ("peak", "chill", "warmup", "auto"):
                vr = client.post("/api/vibe", json={"mode": mode})
                self.assertEqual(vr.status_code, 200)
                self.assertEqual(vr.json()["vibe_mode"], mode)
            self.assertEqual(client.post("/api/vibe", json={"mode": "invalid"}).status_code, 400)
        finally:
            ctrl.close()

    def test_rust_audio_engine_binary_ipc_splice_and_telemetry(self):
        """验证编译好的 Rust autodj-engine 二进制能正确接收 splice/volume/seek 并回传 30Hz 遥测。"""
        binary = default_engine_binary()
        if not binary.exists():
            self.skipTest("Rust autodj-engine binary not built")
        # 用 --headless 启动以免单测惊动扬声器，完整走真实二进制 IPC 协议
        bridge = RustAudioBridge(binary=binary, sr=44100)
        bridge._proc = subprocess.Popen(
            [str(binary), "--sr", "44100", "--headless"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
        )
        import threading
        bridge._reader = threading.Thread(target=bridge._read_loop, daemon=True)
        bridge._reader.start()
        try:
            pcm1 = np.zeros((44100, 2), dtype=np.float32)
            pcm2 = np.zeros((30000, 2), dtype=np.float32)
            self.assertTrue(bridge.splice(0, pcm1))
            self.assertTrue(bridge.splice(22050, pcm2))
            self.assertTrue(bridge.set_volume(0.8))
            self.assertTrue(bridge.seek(1000))
            deadline = time.time() + 2.0
            while time.time() < deadline:
                if bridge.telemetry.get("total_samples") == 52050 and bridge.telemetry.get("sample") == 1000:
                    break
                time.sleep(0.05)
            self.assertEqual(bridge.telemetry.get("backend"), "rust-cpal")
            self.assertEqual(bridge.telemetry.get("total_samples"), 52050)
            self.assertEqual(bridge.telemetry.get("sample"), 1000)
        finally:
            bridge.close()

    def test_server_exits_cleanly_on_stdin_eof(self):
        """桌面外壳关闭或异常退出导致 stdin EOF 时，后端与子音频引擎必须立即退出，不留孤儿进程。"""
        import socket
        import sys

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        proc = subprocess.Popen(
            [sys.executable, "-m", "autodj.live.server", "--host", "127.0.0.1", "--port", str(port), "--exit-on-stdin-eof"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.time() + 20.0
            ready = False
            while time.time() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        ready = True
                        break
                except OSError:
                    time.sleep(0.1)
            self.assertTrue(ready, "live server failed to start")
            assert proc.stdin is not None
            proc.stdin.close()
            rc = proc.wait(timeout=3.0)
            self.assertEqual(rc, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)

    def test_late_and_ended_deck_a_never_bounces_and_resumes_playback(self):
        """Deck A 临近尾声或已播完时，队列曲目不得在 Deck B / 待播队列间反复弹跳，必须平滑交接或自动续播。"""
        from test_live_engine import _synth_live_track
        from autodj.live.renderer import render_first_deck

        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_a = _synth_live_track("Track A", 80.0, emb, "MelodicTrap", dur=120.0)
        t_b = _synth_live_track("Track B", 62.0, emb, "MelodicTrap", dur=120.0)
        t_c = _synth_live_track("Track C", 77.5, emb, "MelodicTrap", dur=120.0)

        ctrl = LiveDJController(use_rust_engine=False)
        # 停掉后台轮询线程，由测试精确单步驱动 _tick_schedule
        ctrl._stop_flag.set()
        try:
            with patch("autodj.live.queue.populate_genre_features", return_value=[]):
                ia = ctrl.queue.add_pending(Path("a.mp3"))
                ctrl.queue.register_analyzed(ia, t_a, is_first=True)
                self.assertGreater(ia.clip.energy, 0.0)
                ctrl.deck_a = render_first_deck(ia.track, ia.path, ia.clip, ia.gain, ia.balance)
                ctrl.audio.splice(0, ctrl.deck_a.audio)
                ctrl.audio.play()

                # 场景 1：Deck A 已经播完停在尾端（playing=False），此时新曲 B / C 才就绪
                deck_a_samples = len(ctrl.deck_a.audio)
                ctrl.audio.seek(deck_a_samples)
                ctrl.audio.pause()
                ctrl._user_paused = False  # 模拟引擎到尾自动停机而非用户点击暂停

                ib = ctrl.queue.add_pending(Path("b.mp3"))
                ctrl.queue.register_analyzed(ib, t_b)
                ic = ctrl.queue.add_pending(Path("c.mp3"))
                ctrl.queue.register_analyzed(ic, t_c)
                self.assertGreater(ib.clip.energy, 0.0)
                self.assertGreater(ic.clip.energy, 0.0)
                # C (77.5 BPM) 距离 A (80 BPM) 远近于 B (62 BPM)，应排在队首
                self.assertEqual(ctrl.queue.upcoming[0].id, ic.id)

                ctrl._tick_schedule()
                # 必须一次就无缝续播到 C，自动恢复 playing=True，绝不留在原曲或弹跳
                self.assertEqual(ctrl.queue.playing.id, ic.id)
                self.assertTrue(ctrl.audio.telemetry["playing"])
                self.assertGreater(ctrl.audio.telemetry["total_samples"], deck_a_samples)

                # 场景 2：Deck A（现在是 C）还剩 5 秒，B 入场做完整 ramp 放不下，必须单次降级为 tail_crossfade
                c_end_sample = int(round((ctrl.deck_a.mix_body_start_sec + len(ctrl.deck_a.audio) / ctrl.sr) * ctrl.sr))
                ctrl.audio.seek(c_end_sample - int(5.0 * ctrl.sr))
                ctrl._tick_schedule()
                self.assertIsNotNone(ctrl.pending_handoff)
                self.assertEqual(ctrl.queue.cued.id, ib.id)
                self.assertEqual(len(ctrl.queue.upcoming), 0)
                self.assertEqual(ctrl.pending_handoff.transition.tech, "tail_crossfade")
                # 验证 Mix 前 Deck B 静止，进入 Mix 后 Deck B 进度条与本地时间实时推进
                snap_before = ctrl.state_snapshot()
                self.assertFalse(snap_before["deck_b"]["mixing"])
                self.assertEqual(snap_before["deck_b"]["progress"], 0.0)
                tr = ctrl.pending_handoff.transition
                mid_sec = 0.5 * (tr.at + tr.crossfade_end)
                ctrl.audio.seek(int(round(mid_sec * ctrl.sr)))
                snap_mid = ctrl.state_snapshot()
                self.assertTrue(snap_mid["deck_b"]["mixing"])
                self.assertGreater(snap_mid["deck_b"]["progress"], 0.0)
                self.assertIsNotNone(snap_mid["deck_b"]["local_sec"])
        finally:
            ctrl.close()

    def test_recommendations_endpoint_blends_local_and_online_and_deduplicates(self):
        """推荐接口按当前曲目过滤已播/在播曲目，混排本地秒接与在线推荐并支持换一批。"""
        from autodj.live import recommend

        fake_hot = [
            {
                "id": "101", "name": "Already Playing", "artists": ["Travis Scott"],
                "artist_ids": [(737012, "Travis Scott")], "artist_text": "Travis Scott", "duration_sec": 180.0,
            },
            {
                "id": "102", "name": "YOSEMITE", "artists": ["Travis Scott", "Don Toliver"],
                "artist_ids": [(737012, "Travis Scott"), (12345, "Don Toliver")],
                "artist_text": "Travis Scott, Don Toliver", "duration_sec": 150.0,
            },
        ]
        fake_collab = [
            {
                "id": "201", "name": "No Idea", "artists": ["Don Toliver"],
                "artist_ids": [(12345, "Don Toliver")], "artist_text": "Don Toliver", "duration_sec": 154.0,
            },
        ]
        fake_pl = [
            {
                "id": "301", "name": "Proud of Me", "artists": ["Toosii"],
                "artist_text": "Toosii", "duration_sec": 190.0,
            },
        ]

        ctrl = LiveDJController(use_rust_engine=False)
        ctrl._stop_flag.set()
        try:
            app = create_app(ctrl)
            client = TestClient(app)
            with (
                patch.object(recommend, "_resolve_artist_id", return_value=(737012, "Travis Scott")),
                patch.object(recommend, "_fetch_artist_hot_songs", side_effect=lambda aid: fake_hot if aid == 737012 else fake_collab),
                patch.object(recommend, "_fetch_playlist_tracks", return_value=fake_pl),
            ):
                # 1. 在线推荐模式
                res = client.get("/api/recommendations?mode=online&limit=6")
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertIn("anchor", data)
                self.assertIn("items", data)
                self.assertGreaterEqual(len(data["items"]), 1)
                self.assertTrue(all(it["kind"] == "online" for it in data["items"]))

                # 2. 传真实 anchor 验证去重与合作艺人挖掘
                items = recommend.recommend_online(
                    recommend.RecommendAnchor(title="Travis Scott - Already Playing", bpm=76.4, genre="MelodicTrap"),
                    exclude_titles={"Travis Scott - Already Playing"},
                    limit=6,
                )
                names = [it["name"] for it in items]
                self.assertNotIn("Already Playing", names)
                self.assertIn("No Idea", names)
                self.assertIn("YOSEMITE", names)
                self.assertIn("Proud of Me", names)
        finally:
            ctrl.close()

    def test_feedback_endpoint_updates_transition_state_and_clears_preference_cache(self):
        """点 👍/👎 必须支持含单引号歌名，原子写盘，回填过渡记录状态并立即刷新偏好缓存。"""
        import tempfile
        from autodj import preferences
        from autodj.live import controller as live_ctrl

        with tempfile.TemporaryDirectory() as td:
            fb_file = Path(td) / "listening-feedback.json"
            ctrl = LiveDJController(use_rust_engine=False, start_library_indexer=False)
            ctrl._stop_flag.set()
            ctrl.transitions.append({
                "from": "Drake - God's Plan",
                "to": "Metro Boomin - Creepin'",
                "at": 102.5,
                "tech": "bass_swap",
                "speed_pct": 1.2,
            })
            try:
                app = create_app(ctrl)
                client = TestClient(app)
                self.assertEqual(client.get("/static/style.css").status_code, 200)
                self.assertEqual(client.get("/static/app.js").status_code, 200)
                with (
                    patch.object(live_ctrl, "FEEDBACK", fb_file),
                    patch.object(preferences, "FEEDBACK", fb_file),
                ):
                    preferences.rejected_pairs.cache_clear()
                    preferences.accepted_pairs.cache_clear()
                    self.assertFalse(preferences.pair_rejected("Drake - God's Plan", "Metro Boomin - Creepin'"))

                    res = client.post("/api/feedback", json={
                        "from_track": "Drake - God's Plan",
                        "to_track": "Metro Boomin - Creepin'",
                        "liked": False,
                    })
                    self.assertEqual(res.status_code, 200)
                    self.assertTrue(preferences.pair_rejected("Drake - God's Plan", "Metro Boomin - Creepin'"))
                    self.assertFalse(fb_file.with_suffix(".json.tmp").exists())
                    snap = client.get("/api/state").json()
                    self.assertEqual(snap["transitions"][-1]["feedback"], "down")

                    res_up = client.post("/api/feedback", json={
                        "from_track": "Drake - God's Plan",
                        "to_track": "Metro Boomin - Creepin'",
                        "liked": True,
                    })
                    self.assertEqual(res_up.status_code, 200)
                    self.assertFalse(preferences.pair_rejected("Drake - God's Plan", "Metro Boomin - Creepin'"))
                    self.assertTrue(preferences.pair_accepted("Drake - God's Plan", "Metro Boomin - Creepin'"))
                    snap2 = client.get("/api/state").json()
                    self.assertEqual(snap2["transitions"][-1]["feedback"], "up")
            finally:
                preferences.rejected_pairs.cache_clear()
                preferences.accepted_pairs.cache_clear()
                ctrl.close()

    def test_cued_track_never_strands_and_tight_deadline_skips_uncached_asr(self):
        """cued 已锁定但 pending_handoff 为空且 upcoming 为空时必须继续渲染；余量不足时跳过慢 ASR 防止静音断播。"""
        from test_live_engine import _synth_live_track
        from autodj.live import controller as live_ctrl
        from autodj.live.renderer import render_first_deck
        from autodj.phrases import _ASR_AUTO

        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_a = _synth_live_track("Track A", 80.0, emb, "MelodicTrap", dur=120.0)
        t_b = _synth_live_track("Track B", 81.0, emb, "MelodicTrap", dur=120.0)

        ctrl = LiveDJController(use_rust_engine=False, start_library_indexer=False)
        ctrl._stop_flag.set()
        seen_asr_flags: list[bool] = []
        orig_plan = live_ctrl.plan_transition

        def spy_plan(*args, **kwargs):
            seen_asr_flags.append(_ASR_AUTO.get())
            return orig_plan(*args, **kwargs)

        def fake_slice_stems(_path, audio, sr, t0, t1):
            i0 = max(0, int(t0 * sr))
            i1 = min(len(audio), int(t1 * sr))
            seg = audio[i0:i1]
            z = np.zeros_like(seg)
            return {"vocals": z, "bass": z, "drums": seg * 0.5, "other": seg * 0.5, "instrumental": seg}

        try:
            with (
                patch("autodj.live.queue.populate_genre_features", return_value=[]),
                patch("autodj.live.renderer.slice_stems", side_effect=fake_slice_stems),
                patch.object(live_ctrl, "has_cached_asr_phrases", return_value=False),
                patch.object(live_ctrl, "plan_transition", side_effect=spy_plan),
            ):
                ia = ctrl.queue.add_pending(Path("a.mp3"))
                ctrl.queue.register_analyzed(ia, t_a, is_first=True)
                ctrl.deck_a = render_first_deck(ia.track, ia.path, ia.clip, ia.gain, ia.balance)
                ctrl.audio.splice(0, ctrl.deck_a.audio)
                ctrl.audio.play()

                # 把 B 直接放进 cued（模拟上次调度被中断），此时 upcoming 为空
                ib = ctrl.queue.add_pending(Path("b.mp3"))
                ctrl.queue.register_analyzed(ib, t_b)
                ctrl.queue.cue_next()
                self.assertIsNotNone(ctrl.queue.cued)
                self.assertEqual(len(ctrl.queue.upcoming), 0)

                # Deck A 只剩 35 秒且两首都无 ASR 缓存：必须跳过慢 ASR 并成功锁定交接
                deck_a_end = len(ctrl.deck_a.audio)
                ctrl.audio.seek(deck_a_end - int(35.0 * ctrl.sr))
                ctrl._tick_schedule()
                self.assertIsNotNone(ctrl.pending_handoff)
                self.assertEqual(seen_asr_flags, [False])
        finally:
            ctrl.close()

    def test_mix_now_fallback_replaces_pending_transition_and_advance_frees_pcm_and_dedup_enqueue(self):
        """验证：Mix Now 规划失败自动降级且不重复写交接记录；晋升时释放旧曲 PCM/波形防内存泄漏；重复入队自动去重。"""
        import tempfile
        from test_live_engine import _synth_live_track
        from autodj.live.renderer import render_first_deck

        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_a = _synth_live_track("Track A", 80.0, emb, "MelodicTrap", dur=120.0)
        t_b = _synth_live_track("Track B", 81.0, emb, "MelodicTrap", dur=120.0)

        ctrl = LiveDJController(use_rust_engine=False, start_library_indexer=False)
        ctrl._stop_flag.set()
        try:
            # 1. 重复 enqueue_paths 自动去重
            with tempfile.TemporaryDirectory() as td:
                f1 = Path(td) / "dup_song.mp3"
                f1.write_bytes(b"RIFF" + b"\x00" * 1024)
                first = ctrl.enqueue_paths([f1, f1])
                second = ctrl.enqueue_paths([f1])
                self.assertEqual(len(first), 1)
                self.assertEqual(len(second), 0)
                ctrl._analyze_queue.clear()

            # 2. Mix Now 在 plan_mix_now 抛异常时自动降级，且覆盖原 pending 不重复追加 transitions
            with patch("autodj.live.queue.populate_genre_features", return_value=[]):
                ia = ctrl.queue.add_pending(Path("a.mp3"))
                ctrl.queue.register_analyzed(ia, t_a, is_first=True)
                ctrl._waveforms[ia.id] = [{"a": 0.5, "v": 0.5}]
                ctrl.deck_a = render_first_deck(ia.track, ia.path, ia.clip, ia.gain, ia.balance)
                ctrl.audio.splice(0, ctrl.deck_a.audio)
                ctrl.audio.play()

                ib = ctrl.queue.add_pending(Path("b.mp3"))
                ctrl.queue.register_analyzed(ib, t_b)
                ctrl.queue.cue_next()

                # 预置一个尚未播到的原定交接记录（at=95.0s）
                ctrl.transitions.append({
                    "from": "Track A", "to": "Track B", "at": 95.0, "tech": "vocal_handoff", "speed_pct": 1.2,
                })
                ctrl.pending_handoff = type("Stub", (), {"replace_from_mix_sec": 85.0, "transition": type("T", (), {"at": 95.0})()})()
                ctrl.audio.seek(int(20.0 * ctrl.sr))

                with patch.object(ctrl.queue, "plan_mix_now", side_effect=ValueError("simulated unstable window")):
                    res = ctrl.mix_now()
                self.assertEqual(res["status"], "scheduled")
                # 必须覆盖原记录，总条数仍为 1，绝不产生重复幽灵记录
                self.assertEqual(len(ctrl.transitions), 1)
                self.assertEqual(ctrl.transitions[0]["tech"], "tail_crossfade")

                # 3. 播放头越过 crossfade_end 晋升 Deck B：旧曲 Track A 的 PCM 与波形缓存必须立刻释放
                xf_end = ctrl.pending_handoff.transition.crossfade_end
                ctrl.audio.seek(int((xf_end + 0.5) * ctrl.sr))
                ctrl._tick_schedule()
                self.assertEqual(ctrl.queue.playing.id, ib.id)
                self.assertIsNone(ia.track.audio)
                self.assertNotIn(ia.id, ctrl._waveforms)
                # 但轻量特征必须保留供历史去重和曲风舵手使用
                self.assertIsNotNone(ia.track.genre_embedding)
        finally:
            ctrl.close()

    def test_song_request_status_through_download_analysis_and_replay(self):
        """下载、分析与待播状态连续。失败或播放结束后可以重新点歌。"""
        import tempfile
        import threading
        from autodj.live import lx_source
        from autodj.live.library import LibraryManager
        from autodj.live.queue import TrackStatus

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            self.addCleanup(ctrl.close)
            path = mgr.downloads_dir / "Central Cee - Doja [1965392316].mp3"
            request = ("1965392316", "Doja", "Central Cee")
            # 单步驱动真实下载任务，确保两次点击都发生在第一次下载结束前。
            for success in (False, True):
                with patch.object(threading.Thread, "start", autospec=True) as start:
                    ctrl.enqueue_lx_async(*request)
                    ctrl.enqueue_lx_async(*request)
                    self.assertEqual(start.call_count, 1)
                    worker = start.call_args.args[0]
                self.assertEqual(ctrl.state_snapshot()["downloading_ids"], [request[0]])
                if success:
                    path.write_bytes(b"RIFF" + bytes(16384))
                with patch.object(lx_source, "download_track", return_value=path,
                                  side_effect=None if success else RuntimeError("download failed")):
                    worker.run()
                state = ctrl.state_snapshot()
                self.assertEqual(state["downloading_ids"], [])
                self.assertEqual(state["analyzing_count"], int(success))

            expected = [{"path": str(path.resolve()), "lx_id": request[0]}]
            self.assertEqual(state["analyzing"], expected)
            item = ctrl._analyzing_item = ctrl._analyze_queue.pop()
            self.assertEqual(ctrl.state_snapshot()["analyzing"], expected)
            item.status = TrackStatus.READY
            ctrl.queue.upcoming.append(item)
            snap = ctrl.state_snapshot()
            self.assertEqual(snap["analyzing"], [])
            self.assertEqual(snap["upcoming"][0]["lx_id"], request[0])
            ctrl._analyzing_item = None
            ctrl.queue.cue_next()
            ctrl.queue.advance_to_cued()
            ctrl.queue.advance_to_cued()
            self.assertFalse(ctrl.enqueue_paths([path], auto_added=True))
            self.assertEqual(len(ctrl.enqueue_paths([path])), 1)

    def test_unified_search_and_queue_pin_top_and_clear(self):
        """统一搜索优先命中本地并去重在线重复项；置顶下一首跨重排锁定队首；清空待播不影响在播。"""
        import tempfile
        from test_live_engine import _synth_live_track
        from autodj.live import lx_source
        from autodj.live.library import LibraryManager

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / "lib"
            music.mkdir()
            (music / "Travis Scott - BUTTERFLY EFFECT.mp3").write_bytes(b"RIFF" + b"\x00" * 16_384)
            mgr = LibraryManager(config_dir=root / "cfg", downloads_dir=root / "dl", discover_dev_dirs=False)
            mgr.add_library(music, name="本地测试")
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            try:
                client = TestClient(create_app(ctrl))
                fake_online = [
                    {"id": "1", "name": "BUTTERFLY EFFECT", "artist_text": "Travis Scott", "duration_sec": 190.0},
                    {"id": "2", "name": "SICKO MODE", "artist_text": "Travis Scott", "duration_sec": 312.0},
                ]
                with patch.object(lx_source, "search_tracks", return_value=fake_online):
                    items = client.get("/api/search?q=Travis").json()["items"]
                self.assertEqual(len(items), 2)
                # 本地优先且把在线重复的 BUTTERFLY EFFECT 去重
                self.assertEqual(items[0]["kind"], "local")
                self.assertIn("BUTTERFLY EFFECT", items[0]["name"])
                self.assertEqual(items[1]["kind"], "online")
                self.assertEqual(items[1]["name"], "SICKO MODE")

                # 队列置顶与清空
                emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                with patch("autodj.live.queue.populate_genre_features", return_value=[]):
                    ia = ctrl.queue.add_pending(Path("a.mp3"))
                    ctrl.queue.register_analyzed(ia, _synth_live_track("A", 80.0, emb, "MelodicTrap"), is_first=True)
                    ib = ctrl.queue.add_pending(Path("b.mp3"))
                    ctrl.queue.register_analyzed(ib, _synth_live_track("B", 80.5, emb, "MelodicTrap"))
                    ic = ctrl.queue.add_pending(Path("c.mp3"))
                    ctrl.queue.register_analyzed(ic, _synth_live_track("C", 86.0, emb, "MelodicTrap"))
                    # 默认 B (80.5) 离 A (80.0) 更近排在首位
                    self.assertEqual(ctrl.queue.upcoming[0].id, ib.id)
                    # 手动置顶 C：即使后续重排仍锁定在队首
                    self.assertEqual(client.post(f"/api/queue/{ic.id}/top").status_code, 200)
                    ctrl.queue.reorder_upcoming()
                    self.assertEqual(ctrl.queue.upcoming[0].id, ic.id)
                    snap = client.get("/api/state").json()
                    self.assertTrue(snap["upcoming"][0]["pinned"])
                    # 清空待播不影响 playing
                    clr = client.post("/api/queue/clear").json()
                    self.assertEqual(clr["cleared"], 2)
                    self.assertEqual(len(ctrl.queue.upcoming), 0)
                    self.assertEqual(ctrl.queue.playing.id, ia.id)
            finally:
                ctrl.close()

    def test_delayed_deck_b_lock_allows_better_track_takeover_and_weakest_audit_protects_manual_tracks(self):
        """Deck A 早期保持 Deck B 动态开放（更搭新曲自动接管下一首）；临近切点才锁定；短板巡检绝不误删手动/置顶曲。"""
        from test_live_engine import _synth_live_track
        from autodj.live.renderer import render_first_deck

        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_a = _synth_live_track("Track A", 80.0, emb, "MelodicTrap", dur=120.0)
        t_weak = _synth_live_track("Weak Next", 87.5, emb, "MelodicTrap", dur=120.0)  # +9.4% 变速，偏弱
        t_best = _synth_live_track("Best Next", 80.4, emb, "MelodicTrap", dur=120.0)  # +0.5% 变速，天作之合

        ctrl = LiveDJController(use_rust_engine=False, start_library_indexer=False)
        ctrl._stop_flag.set()

        def fake_slice_stems(_path, audio, sr, t0, t1):
            i0 = max(0, int(t0 * sr))
            i1 = min(len(audio), int(t1 * sr))
            seg = audio[i0:i1]
            z = np.zeros_like(seg)
            return {"vocals": z, "bass": z, "drums": seg * 0.5, "other": seg * 0.5, "instrumental": seg}

        try:
            with (
                patch("autodj.live.queue.populate_genre_features", return_value=[]),
                patch("autodj.live.renderer.slice_stems", side_effect=fake_slice_stems),
            ):
                ia = ctrl.queue.add_pending(Path("a.mp3"))
                ctrl.queue.register_analyzed(ia, t_a, is_first=True)
                ctrl.deck_a = render_first_deck(ia.track, ia.path, ia.clip, ia.gain, ia.balance)
                ctrl.audio.splice(0, ctrl.deck_a.audio)
                ctrl.audio.play()

                # 1. Deck A 刚播到 10s（还剩 ~100s）：先来了偏弱的 Weak Next（auto_added=True）
                ctrl.audio.seek(int(10.0 * ctrl.sr))
                iw = ctrl.queue.add_pending(Path("weak.mp3"), auto_added=True)
                ctrl.queue.register_analyzed(iw, t_weak)
                ctrl._tick_schedule()
                # 延迟锁定：此时不应锁死 Deck B，而是以 preview=True 动态预览
                self.assertIsNone(ctrl.queue.cued)
                self.assertIsNone(ctrl.pending_handoff)
                snap1 = ctrl.state_snapshot()
                self.assertTrue(snap1["deck_b"]["preview"])
                self.assertEqual(snap1["deck_b"]["id"], iw.id)

                # 短板巡检：Weak Next（自动加入、+9.4% 大变速）应被识别为可替换短板
                weak_found = ctrl.queue.weakest_replaceable_upcoming(min_cost=6.0)
                self.assertIsNotNone(weak_found)
                self.assertEqual(weak_found[0].id, iw.id)

                # 若用户手动置顶 Weak Next，则短板巡检必须严格保护，返回 None
                ctrl.queue.move_to_front(iw.id)
                self.assertIsNone(ctrl.queue.weakest_replaceable_upcoming(min_cost=6.0))
                ctrl.queue.pinned_next_id = None

                # 若改成手动点播曲（auto_added=False），同样受严格保护
                iw.auto_added = False
                self.assertIsNone(ctrl.queue.weakest_replaceable_upcoming(min_cost=6.0))
                iw.auto_added = True

                # 2. 20s 时更搭的 Best Next 到达 → 自动接管成为 Deck B 动态第 1 候选！
                ctrl.audio.seek(int(20.0 * ctrl.sr))
                ib = ctrl.queue.add_pending(Path("best.mp3"), auto_added=True)
                ctrl.queue.register_analyzed(ib, t_best)
                ctrl._tick_schedule()
                self.assertIsNone(ctrl.queue.cued)
                snap2 = ctrl.state_snapshot()
                self.assertTrue(snap2["deck_b"]["preview"])
                self.assertEqual(snap2["deck_b"]["id"], ib.id)

                # 3. 进入锁定窗口（剩 40s）：正式锁定并预渲染 Best Next（而不是早先的 Weak Next）！
                deck_a_end = len(ctrl.deck_a.audio)
                ctrl.audio.seek(deck_a_end - int(40.0 * ctrl.sr))
                ctrl._tick_schedule()
                self.assertIsNotNone(ctrl.queue.cued)
                self.assertEqual(ctrl.queue.cued.id, ib.id)
                self.assertIsNotNone(ctrl.pending_handoff)
                snap3 = ctrl.state_snapshot()
                self.assertFalse(snap3["deck_b"]["preview"])
        finally:
            ctrl.close()

    def test_asr_prewarm_before_safe_floor_prevents_tail_crossfade_fallback(self):
        """未缓存 ASR 耗时推进播放头 20 秒时，必须先预热再取最新 safe_floor，避免错过 ramp_at 退化成 tail_crossfade。"""
        from test_live_engine import _synth_live_track
        from autodj.live import controller as live_ctrl
        from autodj.live.renderer import render_first_deck

        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_a = _synth_live_track("Track A", 80.0, emb, "MelodicTrap", dur=120.0)
        t_b = _synth_live_track("Track B", 81.0, emb, "MelodicTrap", dur=120.0)

        ctrl = LiveDJController(use_rust_engine=False, start_library_indexer=False)
        ctrl._stop_flag.set()

        def fake_slice_stems(_path, audio, sr, t0, t1):
            i0 = max(0, int(t0 * sr))
            i1 = min(len(audio), int(t1 * sr))
            seg = audio[i0:i1]
            z = np.zeros_like(seg)
            return {"vocals": z, "bass": z, "drums": seg * 0.5, "other": seg * 0.5, "instrumental": seg}

        warmed = set()

        def fake_has_asr(tr):
            return id(tr) in warmed

        def fake_warm_asr(tr):
            warmed.add(id(tr))
            # 模拟 Whisper 跑了 10 秒，把播放头往前推 10 秒
            cur = ctrl.audio.telemetry["sample"]
            ctrl.audio.seek(cur + int(10.0 * ctrl.sr))
            return {}

        try:
            with (
                patch("autodj.live.queue.populate_genre_features", return_value=[]),
                patch("autodj.live.renderer.slice_stems", side_effect=fake_slice_stems),
                patch.object(live_ctrl, "has_cached_asr_phrases", side_effect=fake_has_asr),
                patch.object(live_ctrl, "extract_track_asr_phrases", side_effect=fake_warm_asr),
            ):
                ia = ctrl.queue.add_pending(Path("a.mp3"))
                ctrl.queue.register_analyzed(ia, t_a, is_first=True)
                ctrl.deck_a = render_first_deck(ia.track, ia.path, ia.clip, ia.gain, ia.balance)
                ctrl.audio.splice(0, ctrl.deck_a.audio)
                ctrl.audio.play()

                ib = ctrl.queue.add_pending(Path("b.mp3"))
                ctrl.queue.register_analyzed(ib, t_b)

                # 在剩余 76 秒（进入 78s 锁定窗口）触发调度，两首均未缓存 ASR（模拟总耗时 20 秒）
                deck_a_end = len(ctrl.deck_a.audio)
                ctrl.audio.seek(deck_a_end - int(76.0 * ctrl.sr))
                ctrl._tick_schedule()
                self.assertIsNotNone(ctrl.pending_handoff)
                self.assertNotEqual(ctrl.pending_handoff.transition.tech, "tail_crossfade")
                self.assertGreater(
                    ctrl.pending_handoff.replace_from_mix_sec,
                    ctrl.audio.telemetry["sample"] / ctrl.sr,
                )
        finally:
            ctrl.close()


if __name__ == "__main__":
    unittest.main()
