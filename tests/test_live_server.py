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
            self.assertIn("Auto-DJ 智能 DJ 台", r.text)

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


if __name__ == "__main__":
    unittest.main()
