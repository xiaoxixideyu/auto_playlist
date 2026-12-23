"""强力 AI 自动续歌引擎（本地 + 在线试音安检 + 双锚点防漂移 + 限流垫场 + 缓存治理）测试。"""

import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from autodj.live import recommend
from autodj.live.autopilot import (
    AutopilotContext,
    AutopilotEngine,
    audition_track,
    compute_centroid_embedding,
    prune_download_cache,
)
from autodj.live.library import IndexedTrack, LibraryManager
from autodj.live.server import LiveDJController, create_app


def _write_fake_audio(path: Path, size: int = 20_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + b"\x00" * max(0, size - 4))


class TestAutopilotEngine(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
