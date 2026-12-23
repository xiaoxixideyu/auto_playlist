"""个人本地曲库管理、SQLite 轻量索引、CLAP 联合推荐、智能精选开播与自动续歌测试。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from autodj.live import recommend
from autodj.live.library import BUILTIN_DOWNLOADS_ID, LibraryManager
from autodj.live.server import LiveDJController, create_app


def _write_fake_audio(path: Path, size: int = 16_384) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + b"\x00" * max(0, size - 4))


class TestLibraryAndRecommendation(unittest.TestCase):
    def test_cross_device_empty_start_and_crud_and_offline_tolerance(self):
        """全新设备无开发目录时仅含内置下载库；支持挂载/递归扫描/改配置/离线容错/移除。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "config"
            dl = root / "downloads"
            music = root / "my_music"
            _write_fake_audio(music / "Travis Scott - Butterfly Effect.mp3")
            _write_fake_audio(music / "nested" / "Don Toliver - No Idea.flac")
            _write_fake_audio(music / ".hidden.mp3")  # 隐藏文件应被忽略
            _write_fake_audio(music / "tiny.mp3", size=500)  # 过小残缺文件应被忽略

            mgr = LibraryManager(config_dir=cfg, downloads_dir=dl, discover_dev_dirs=False)
            try:
                libs = mgr.list_libraries()
                self.assertEqual(len(libs), 1)
                self.assertEqual(libs[0]["id"], BUILTIN_DOWNLOADS_ID)
                self.assertTrue(libs[0]["builtin"])

                added = mgr.add_library(music, name="我的 Trap 库", recursive=True)
                self.assertEqual(added["name"], "我的 Trap 库")
                self.assertEqual(added["count"], 2)
                self.assertTrue(added["online"])

                # 切换为非递归应只剩顶层 1 首
                upd = mgr.update_library(added["id"], recursive=False, use_for_recommend=False)
                self.assertEqual(upd["count"], 1)
                self.assertFalse(upd["use_for_recommend"])

                # 模拟移动硬盘拔出（目录消失）：必须保留配置且标记 online=False，不崩溃
                import shutil
                shutil.rmtree(music)
                summary = mgr.library_summary(added["id"])
                self.assertFalse(summary["online"])
                self.assertEqual(summary["count"], 1)  # 索引仍保留

                # 内置库禁止删除
                with self.assertRaises(ValueError):
                    mgr.remove_library(BUILTIN_DOWNLOADS_ID)

                # 用户库可正常移除
                self.assertTrue(mgr.remove_library(added["id"]))
                self.assertEqual(len(mgr.list_libraries()), 1)
            finally:
                mgr.close()

    def test_local_recommendation_filters_clap_genre_island_and_upgrades_online_hits(self):
        """本地推荐必须过滤 CLAP 曲风孤岛（对齐 LiveQueue 门禁），并在混排时把在线命中升级为本地直连。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "config"
            dl = root / "downloads"
            music = root / "lib"

            p_trap = music / "Future - Mask Off.mp3"
            p_rnb = music / "The Weeknd - Creepin.mp3"
            p_collab = music / "Don Toliver - No Idea.mp3"
            for p in (p_trap, p_rnb, p_collab):
                _write_fake_audio(p)

            mgr = LibraryManager(config_dir=cfg, downloads_dir=dl, discover_dev_dirs=False)
            try:
                lib = mgr.add_library(music, name="测试曲库")
                self.assertEqual(lib["count"], 3)

                e_trap = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                e_trap2 = np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32)
                e_rnb = np.array([0.20, 0.98, 0.0, 0.0], dtype=np.float32)  # 1 - cos = 0.80 > 0.42

                # 模拟写入完整分析记录（Tier 2）与轻量索引（Tier 1）
                t_trap = SimpleNamespace(
                    grid=SimpleNamespace(bpm=150.0),
                    genre_label="HardTrap",
                    genre_embedding=e_trap2,
                    audio=None, sr=44100,
                )
                t_rnb = SimpleNamespace(
                    grid=SimpleNamespace(bpm=149.0),  # 故意同 BPM，检验 CLAP 曲风门禁是否生效
                    genre_label="R&B-Slow",
                    genre_embedding=e_rnb,
                    audio=None, sr=44100,
                )
                mgr.record_analyzed_track(p_trap, t_trap, energy=0.88)
                mgr.record_analyzed_track(p_rnb, t_rnb, energy=0.35)

                anchor = recommend.RecommendAnchor(
                    title="Travis Scott - FEIN",
                    bpm=148.0,
                    genre="HardTrap",
                    vibe_mode="peak",
                    genre_embedding=e_trap,
                )
                local_recs = recommend.recommend_local(anchor, library_manager=mgr, limit=6)
                titles = [it["title"] for it in local_recs]
                self.assertIn("Future - Mask Off", titles)
                # Creepin 虽然 BPM=149 极近，但 CLAP 曲风距离 0.80 > 0.42，绝不能被推给 HardTrap
                self.assertNotIn("The Weeknd - Creepin", titles)
                trap_item = next(it for it in local_recs if it["title"] == "Future - Mask Off")
                self.assertEqual(trap_item["ready_level"], "instant")
                self.assertNotIn("HardTrap", trap_item["reason"])
                self.assertIn("BPM", trap_item["reason"])

                # 验证在线推荐反向命中本地文件：Don Toliver - No Idea 本地已有，应升级为 kind='local'
                fake_hot = [{
                    "id": "901", "name": "No Idea", "artists": ["Don Toliver"],
                    "artist_ids": [(1, "Don Toliver")], "artist_text": "Don Toliver", "duration_sec": 154.0,
                }]
                lookup = mgr.build_local_lookup()
                with (
                    patch.object(recommend, "_resolve_artist_id", return_value=(1, "Don Toliver")),
                    patch.object(recommend, "_fetch_artist_hot_songs", return_value=fake_hot),
                    patch.object(recommend, "_fetch_playlist_tracks", return_value=[]),
                ):
                    mixed = recommend.recommend_online(
                        recommend.RecommendAnchor(title="Don Toliver - After Party", bpm=148.0, genre="MelodicTrap"),
                        local_lookup=lookup,
                        limit=4,
                    )
                    self.assertEqual(len(mixed), 1)
                    self.assertEqual(mixed[0]["kind"], "local")
                    self.assertEqual(Path(mixed[0]["path"]).resolve(), p_collab.resolve())
                    self.assertIn("本地已有", mixed[0]["reason"])
            finally:
                mgr.close()

    def test_smart_batch_picker_and_library_rest_endpoints(self):
        """大目录智能精选按曲风簇和目标数量抽歌，且 REST API 完整可用。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "config"
            dl = root / "downloads"
            music = root / "big_folder"

            e_melodic = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            e_rnb = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            for i in range(8):
                _write_fake_audio(music / f"Artist{i} - Melodic Song {i}.mp3")
            for i in range(3):
                _write_fake_audio(music / f"Singer{i} - Slow RnB {i}.mp3")

            mgr = LibraryManager(config_dir=cfg, downloads_dir=dl, discover_dev_dirs=False)
            ctrl = LiveDJController(use_rust_engine=False, library_manager=mgr, start_library_indexer=False)
            ctrl._stop_flag.set()
            try:
                app = create_app(ctrl)
                client = TestClient(app)

                # 添加曲库
                res = client.post("/api/libraries", json={"path": str(music), "name": "大合集"})
                self.assertEqual(res.status_code, 200)
                lib_id = res.json()["id"]
                self.assertEqual(res.json()["count"], 11)

                # 给 8 首 MelodicTrap + 3 首 R&B-Slow 写入索引特征
                for i in range(8):
                    p = music / f"Artist{i} - Melodic Song {i}.mp3"
                    mgr.record_analyzed_track(
                        p,
                        SimpleNamespace(
                            grid=SimpleNamespace(bpm=136.0 + i * 0.5),
                            genre_label="MelodicTrap",
                            genre_embedding=e_melodic,
                            audio=None, sr=44100,
                        ),
                        energy=0.72,
                    )
                for i in range(3):
                    p = music / f"Singer{i} - Slow RnB {i}.mp3"
                    mgr.record_analyzed_track(
                        p,
                        SimpleNamespace(
                            grid=SimpleNamespace(bpm=92.0),
                            genre_label="R&B-Slow",
                            genre_embedding=e_rnb,
                            audio=None, sr=44100,
                        ),
                        energy=0.32,
                    )

                # 列表接口应返回 top_genres 分布
                lst = client.get("/api/libraries").json()
                target = next(x for x in lst["libraries"] if x["id"] == lib_id)
                self.assertEqual(target["indexed_count"], 11)
                self.assertEqual(target["top_genres"][0]["genre"], "MelodicTrap")
                self.assertEqual(target["top_genres"][0]["count"], 8)

                # 智能挑 5 首：主曲风簇 MelodicTrap 占优，应优先选出 5 首 MelodicTrap
                picked = mgr.pick_smart_batch(lib_id, count=5, vibe_mode="auto")
                self.assertEqual(len(picked), 5)
                self.assertTrue(all("Melodic Song" in p.name for p in picked))

                # 指定 R&B-Slow 曲风开播：应只选出 3 首 R&B
                picked_rnb = mgr.pick_smart_batch(lib_id, count=5, genre="R&B-Slow")
                self.assertEqual(len(picked_rnb), 3)
                self.assertTrue(all("Slow RnB" in p.name for p in picked_rnb))

                # Auto-fill 与 Indexer 暂停开关接口
                af = client.post("/api/auto_fill", json={"enabled": True}).json()
                self.assertTrue(af["auto_fill"])
                ix = client.post("/api/libraries/indexer", json={"paused": True}).json()
                self.assertTrue(ix["paused"])

                # inspect_drop 接口能准确识别目录与歌数
                insp = client.post("/api/inspect_drop", json={"paths": [str(music)]}).json()
                self.assertEqual(len(insp["dirs"]), 1)
                self.assertEqual(insp["dirs"][0]["count"], 11)
            finally:
                ctrl.close()


if __name__ == "__main__":
    unittest.main()
