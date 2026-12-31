"""个人本地曲库管理、SQLite 轻量索引库与后台低优先级声学索引器。

设计目标：
  1. 跨设备可移植：曲库目录保存在用户本机配置目录（`libraries.json`，不进 Git），
     彻底取代开发期硬编码的 4 个仓库目录；移动硬盘/NAS 离线时保留配置与索引，不报错不丢数据；
  2. 内置「在线点歌缓存」虚拟曲库（`.cache/lx_downloads`），在线点歌自动沉淀为本地库；
  3. 两级分析管线：
     - Tier 0（毫秒级）：递归扫盘提取文件名/歌手/歌名/mtime，顺手复用已有 `.cache/grid`；
     - Tier 1（低优先级后台）：仅在播放分析队列空闲时运行，只算 `beat_this` BPM + 无 Demucs
       的轻量 CLAP 512d 曲风向量 + 声学能量，写入 SQLite 供推荐引擎 <2ms 联合打分；
     - Tier 2（入队即刻回写）：真正进入播放台跑完完整 Demucs/ASR 的曲目自动升级为「秒接」；
  4. 大目录防爆：提供 `pick_smart_batch()`，按当前 Deck / 情绪模式 / 主曲风簇智能精选一批
     曲目开播，避免 300 首歌的目录一键全塞进分析队列。
"""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import islice
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np

from autodj import cache, io, language
from autodj.analyze.genre import GENRE_ISOLATION_THRESHOLD, compute_lightweight_clap
from autodj.live.lx_source import DOWNLOAD_DIR
from autodj.live.recommend import _song_name_only_key, normalize_song_key, parse_artist_title
from autodj.pipeline import _GRID_V, _TRACK_V, _grid
from autodj.preferences import clean_name
from autodj.sequence import tempo_distance

ROOT = Path(__file__).resolve().parents[2]
BUILTIN_DOWNLOADS_ID = "builtin_lx_downloads"
_MIN_AUDIO_BYTES = 10_000

_LEGACY_DEV_DIRS: tuple[tuple[str, str, Path], ...] = (
    ("melodic_trap", "经典 Melodic Trap", ROOT / "out/melodic_trap/tracks"),
    ("hiphop_fresh", "热门 Hip-Hop", ROOT / "out/hiphop_fresh/tracks"),
    ("hiphop_holdout", "独立 Trap / Rap", ROOT / "out/hiphop_holdout/tracks"),
    ("music_sum_wav", "主曲库", ROOT / "music_sum_wav"),
)

_VIBE_TARGET_ENERGY = {
    "peak": 0.85,
    "chill": 0.38,
    "warmup": 0.55,
    "auto": 0.65,
}

_VIBE_PREFERRED_GENRES: dict[str, set[str]] = {
    "peak": {"HardTrap", "Drill", "ClubHouse", "BounceRap", "MelodicTrap"},
    "chill": {"R&B-Slow", "ChillTrop", "MelodicTrap"},
    "warmup": {"MelodicTrap", "BounceRap", "Funk/Disco", "ChillTrop"},
    "auto": set(),
}


def default_config_dir() -> Path:
    """返回用户级配置与索引目录（跨设备独立，不污染 Git 仓库）。"""
    env = os.environ.get("AUTODJ_CONFIG_DIR", "").strip()
    if env:
        p = Path(env).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    if sys.platform == "darwin":
        cand = Path.home() / "Library" / "Application Support" / "Auto-DJ"
    else:
        cand = Path.home() / ".config" / "autodj"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    except OSError:
        fallback = ROOT / ".cache" / "autodj_config"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def pick_folder_dialog(prompt: str = "选择本地音乐文件夹") -> str | None:
    """调起系统原生文件夹选择对话框，返回绝对路径；用户取消返回 None。"""
    if sys.platform == "darwin":
        script = f'POSIX path of (choose folder with prompt "{prompt.replace(chr(34), "")}")'
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            if "-128" in err or "User canceled" in err:
                return None
            raise RuntimeError(err or "无法打开 macOS 文件夹选择窗口")
        out = proc.stdout.strip().rstrip("/")
        return out or None
    raise RuntimeError("当前系统不支持自动弹出选目录窗口，请直接输入或粘贴本地文件夹路径")


def _estimate_acoustic_energy(audio: np.ndarray, sr: int) -> float:
    """从波形快速估算 0~1 的跨曲可比声学能量（无需分轨，供轻量索引与情绪匹配）。"""
    mono = audio.mean(axis=1).astype(np.float32) if audio.ndim == 2 else audio.astype(np.float32)
    step = max(1, int(0.5 * sr))
    n_blocks = len(mono) // step
    if n_blocks <= 0:
        return 0.5
    blocks = mono[: n_blocks * step].reshape(n_blocks, step)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    active = db[db > -45.0]
    if len(active) == 0:
        return 0.2
    p75 = float(np.percentile(active, 75))
    # 典型流行/说唱活跃段 75 分位落在 -22 dBFS（舒缓）到 -7 dBFS（高能炸场）
    return round(float(np.clip((p75 + 23.0) / 16.0, 0.12, 0.98)), 3)


def _iter_audio_files(folder: Path, *, recursive: bool) -> list[Path]:
    """安全遍历目录内音频文件（忽略隐藏文件与过小残缺文件）。"""
    if not folder.is_dir():
        return []
    out: list[Path] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            base = Path(dirpath)
            for fn in sorted(filenames):
                if fn.startswith("."):
                    continue
                p = base / fn
                if p.suffix.lower() in io.AUDIO_SUFFIXES:
                    out.append(p)
    else:
        for p in sorted(folder.iterdir()):
            if p.name.startswith(".") or not p.is_file():
                continue
            if p.suffix.lower() in io.AUDIO_SUFFIXES:
                out.append(p)
    return out


@dataclass
class LibraryEntry:
    id: str
    name: str
    path: str
    recursive: bool = True
    use_for_recommend: bool = True
    builtin: bool = False
    added_at: float = 0.0

    def to_config_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IndexedTrack:
    path: str
    library_id: str
    title: str
    artist: str
    song: str
    norm_key: str
    song_key: str
    duration_sec: float | None
    bpm: float | None
    genre_label: str | None
    energy: float | None
    clap_emb: np.ndarray | None
    tier: int
    vocal_tonal: float | None = None
    bpm_conf: float | None = None
    error: str | None = None


class LibraryManager:
    """统一管理用户本地音乐目录配置、SQLite 轻量索引库及后台低优先级索引器。"""

    def __init__(
        self,
        *,
        config_dir: Path | None = None,
        downloads_dir: Path | None = None,
        discover_dev_dirs: bool = True,
        on_log: Callable[[str, str], None] | None = None,
    ) -> None:
        self.config_dir = (config_dir or default_config_dir()).expanduser()
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.config_dir / "libraries.json"
        self.db_path = self.config_dir / "library_index.sqlite"
        self.downloads_dir = (downloads_dir or DOWNLOAD_DIR).expanduser()
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        self._on_log = on_log

        self._lock = threading.RLock()
        self._index_cond = threading.Condition(self._lock)
        self._stop_flag = threading.Event()
        self._indexer_paused = False
        self._current_indexing_title: str | None = None
        self._indexer_thread: threading.Thread | None = None
        self._status_cache_ts = 0.0
        self._status_cache_counts = (0, 0, 0)

        self._libraries: list[LibraryEntry] = []
        self.exclude_chinese = False
        self._init_db()
        self._load_or_init_config(discover_dev_dirs=discover_dev_dirs)

    def _log(self, msg: str, level: str = "info") -> None:
        if self._on_log is not None:
            self._on_log(msg, level)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS library_tracks (
                    path TEXT PRIMARY KEY,
                    library_id TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    song TEXT NOT NULL,
                    norm_key TEXT NOT NULL,
                    song_key TEXT NOT NULL,
                    duration_sec REAL,
                    bpm REAL,
                    bpm_conf REAL,
                    genre_label TEXT,
                    energy REAL,
                    vocal_tonal REAL,
                    clap_emb BLOB,
                    tier INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    updated_at REAL NOT NULL
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(library_tracks)").fetchall()}
            if "vocal_tonal" not in cols:
                conn.execute("ALTER TABLE library_tracks ADD COLUMN vocal_tonal REAL;")
            if "bpm_conf" not in cols:
                conn.execute("ALTER TABLE library_tracks ADD COLUMN bpm_conf REAL;")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_lt_lib ON library_tracks(library_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_lt_tier ON library_tracks(tier);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_lt_norm ON library_tracks(norm_key);")
            conn.commit()

    def _builtin_downloads_entry(self, *, use_for_recommend: bool = True) -> LibraryEntry:
        return LibraryEntry(
            id=BUILTIN_DOWNLOADS_ID,
            name="在线点歌缓存",
            path=str(self.downloads_dir.resolve()),
            recursive=False,
            use_for_recommend=use_for_recommend,
            builtin=True,
            added_at=0.0,
        )

    def _load_or_init_config(self, *, discover_dev_dirs: bool) -> None:
        with self._lock:
            if self.config_path.exists():
                try:
                    raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                    entries = [
                        LibraryEntry(
                            id=str(item["id"]),
                            name=str(item.get("name") or Path(item["path"]).name or "本地曲库"),
                            path=str(item["path"]),
                            recursive=bool(item.get("recursive", True)),
                            use_for_recommend=bool(item.get("use_for_recommend", True)),
                            builtin=bool(item.get("builtin", False)),
                            added_at=float(item.get("added_at", 0.0)),
                        )
                        for item in (raw.get("libraries") or [])
                        if item.get("id") and item.get("path")
                    ]
                    self.exclude_chinese = raw.get("exclude_chinese") is True
                except Exception:
                    entries = []
            else:
                entries = []
                if discover_dev_dirs:
                    now = time.time()
                    for cid, label, path in _LEGACY_DEV_DIRS:
                        if path.is_dir():
                            entries.append(
                                LibraryEntry(
                                    id=f"dev_{cid}",
                                    name=label,
                                    path=str(path.resolve()),
                                    recursive=False,
                                    use_for_recommend=True,
                                    builtin=False,
                                    added_at=now,
                                )
                            )

            # 确保内置「在线点歌缓存」始终存在且路径同步到当前仓库缓存目录
            dl_entry = next((e for e in entries if e.id == BUILTIN_DOWNLOADS_ID), None)
            if dl_entry is None:
                entries.append(self._builtin_downloads_entry())
            else:
                dl_entry.path = str(self.downloads_dir.resolve())
                dl_entry.builtin = True

            self._libraries = entries
            self._save_config_locked()

    def _save_config_locked(self, *, exclude_chinese: bool | None = None) -> None:
        payload = {
            "version": 1,
            "exclude_chinese": self.exclude_chinese if exclude_chinese is None else exclude_chinese,
            "libraries": [e.to_config_dict() for e in self._libraries],
        }
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.config_path)

    def set_exclude_chinese(self, enabled: bool) -> None:
        with self._lock:
            self._save_config_locked(exclude_chinese=enabled)
            self.exclude_chinese = enabled

    # ── 曲库 CRUD ────────────────────────────────────────────────────────────

    def get_library(self, lib_id: str) -> LibraryEntry | None:
        with self._lock:
            return next((e for e in self._libraries if e.id == lib_id), None)

    def add_library(
        self,
        folder: str | Path,
        *,
        name: str | None = None,
        recursive: bool = True,
        use_for_recommend: bool = True,
    ) -> dict[str, Any]:
        p = Path(folder).expanduser()
        if not p.is_dir():
            raise FileNotFoundError(f"目录不存在: {p}")
        resolved = str(p.resolve())
        with self._lock:
            existing = next((e for e in self._libraries if str(Path(e.path).expanduser()) == resolved), None)
            if existing is not None:
                if name and name.strip():
                    existing.name = name.strip()
                existing.recursive = bool(recursive)
                existing.use_for_recommend = bool(use_for_recommend)
                self._save_config_locked()
                lib = existing
            else:
                lib = LibraryEntry(
                    id=f"lib_{uuid.uuid4().hex[:8]}",
                    name=(name or "").strip() or p.resolve().name or "本地曲库",
                    path=resolved,
                    recursive=bool(recursive),
                    use_for_recommend=bool(use_for_recommend),
                    builtin=False,
                    added_at=time.time(),
                )
                # 插在内置下载库之前，保证用户自己挂载的曲库排在前面
                insert_idx = next(
                    (i for i, e in enumerate(self._libraries) if e.builtin),
                    len(self._libraries),
                )
                self._libraries.insert(insert_idx, lib)
                self._save_config_locked()

        self.scan_library(lib.id)
        self.notify_indexer()
        return self.library_summary(lib.id)

    def update_library(
        self,
        lib_id: str,
        *,
        name: str | None = None,
        recursive: bool | None = None,
        use_for_recommend: bool | None = None,
    ) -> dict[str, Any]:
        rescan = False
        with self._lock:
            lib = self.get_library(lib_id)
            if lib is None:
                raise KeyError(f"曲库不存在: {lib_id}")
            if name is not None and name.strip():
                lib.name = name.strip()
            if recursive is not None and not lib.builtin:
                if bool(recursive) != lib.recursive:
                    lib.recursive = bool(recursive)
                    rescan = True
            if use_for_recommend is not None:
                lib.use_for_recommend = bool(use_for_recommend)
            self._save_config_locked()
        if rescan:
            self.scan_library(lib_id)
        self.notify_indexer()
        return self.library_summary(lib_id)

    def remove_library(self, lib_id: str) -> bool:
        with self._lock:
            lib = self.get_library(lib_id)
            if lib is None:
                return False
            if lib.builtin:
                raise ValueError("内置曲库不支持移除，可关闭「参与推荐」开关")
            self._libraries = [e for e in self._libraries if e.id != lib_id]
            self._save_config_locked()
            with self._connect() as conn:
                conn.execute("DELETE FROM library_tracks WHERE library_id = ?", (lib_id,))
                conn.commit()
            self._status_cache_ts = 0.0
            return True

    # ── Tier 0 元数据扫盘 & 状态汇总 ──────────────────────────────────────────

    def scan_library(self, lib_id: str) -> dict[str, int]:
        """Tier 0 增量扫描：只更新新增/修改/删除的音频元数据，保留已有声学索引。"""
        with self._lock:
            lib = self.get_library(lib_id)
            if lib is None:
                raise KeyError(f"曲库不存在: {lib_id}")
            folder = Path(lib.path).expanduser()
            recursive = lib.recursive

        if not folder.is_dir():
            return {"online": 0, "total": 0, "added": 0, "removed": 0}

        files = _iter_audio_files(folder, recursive=recursive)
        disk_meta: dict[str, tuple[Path, int, int]] = {}
        for p in files:
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size < _MIN_AUDIO_BYTES:
                continue
            disk_meta[str(p.resolve())] = (p, int(st.st_mtime_ns), int(st.st_size))

        added = 0
        removed = 0
        now = time.time()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT path, mtime_ns, size, tier FROM library_tracks WHERE library_id = ?",
                (lib_id,),
            ).fetchall()
            existing = {r["path"]: (int(r["mtime_ns"]), int(r["size"]), int(r["tier"])) for r in rows}

            stale = [rp for rp in existing if rp not in disk_meta]
            if stale:
                conn.executemany("DELETE FROM library_tracks WHERE path = ?", [(rp,) for rp in stale])
                removed = len(stale)

            to_upsert: list[tuple] = []
            for rp, (p, mtime_ns, size) in disk_meta.items():
                prev = existing.get(rp)
                if prev is not None and prev[0] == mtime_ns and prev[1] == size:
                    continue
                title = clean_name(p.stem)
                artist, song = parse_artist_title(title)
                nkey = normalize_song_key(title)
                skey = _song_name_only_key(title)

                # 若标准 `.cache/` 已有现成 grid 缓存，立刻读出 BPM 供秒级展示
                bpm: float | None = None
                try:
                    hit = cache.load(p, "grid", _GRID_V)
                    if hit is not None:
                        _, scalars = hit
                        bval = float(scalars.get("bpm") or 0.0)
                        if bval > 0.0:
                            bpm = bval
                except Exception:
                    bpm = None

                to_upsert.append((
                    rp, lib_id, mtime_ns, size, title, artist, song or title,
                    nkey, skey, None, bpm, None, None, None, 0, None, now,
                ))
                added += 1

            if to_upsert:
                conn.executemany(
                    """
                    INSERT INTO library_tracks (
                        path, library_id, mtime_ns, size, title, artist, song,
                        norm_key, song_key, duration_sec, bpm, genre_label, energy,
                        clap_emb, tier, error, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        library_id=excluded.library_id,
                        mtime_ns=excluded.mtime_ns,
                        size=excluded.size,
                        title=excluded.title,
                        artist=excluded.artist,
                        song=excluded.song,
                        norm_key=excluded.norm_key,
                        song_key=excluded.song_key,
                        bpm=COALESCE(excluded.bpm, library_tracks.bpm),
                        tier=0,
                        error=NULL,
                        updated_at=excluded.updated_at
                    """,
                    to_upsert,
                )
            conn.commit()

        if added > 0:
            self.notify_indexer()
        return {"online": 1, "total": len(disk_meta), "added": added, "removed": removed}

    def scan_all(self) -> None:
        with self._lock:
            ids = [e.id for e in self._libraries]
        for lib_id in ids:
            try:
                self.scan_library(lib_id)
            except Exception:
                continue

    def library_summary(self, lib_id: str) -> dict[str, Any]:
        with self._lock:
            lib = self.get_library(lib_id)
            if lib is None:
                raise KeyError(f"曲库不存在: {lib_id}")
            online = Path(lib.path).expanduser().is_dir()
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT tier, genre_label, error FROM library_tracks WHERE library_id = ?",
                    (lib.id,),
                ).fetchall()
            total = len(rows)
            indexed = sum(1 for r in rows if int(r["tier"]) >= 1)
            instant = sum(1 for r in rows if int(r["tier"]) >= 2)
            failed = sum(1 for r in rows if int(r["tier"]) < 0)
            genre_counts = Counter(r["genre_label"] for r in rows if r["genre_label"])
            top_genres = [{"genre": g, "count": c} for g, c in genre_counts.most_common(5)]
            return {
                "id": lib.id,
                "name": lib.name,
                "path": lib.path,
                "recursive": lib.recursive,
                "use_for_recommend": lib.use_for_recommend,
                "builtin": lib.builtin,
                "online": online,
                "count": total,
                "indexed_count": indexed,
                "instant_count": instant,
                "failed_count": failed,
                "top_genres": top_genres,
            }

    def list_libraries(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = [e.id for e in self._libraries]
        return [self.library_summary(lib_id) for lib_id in ids]

    def indexer_status(self, *, force: bool = False) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if force or (now - self._status_cache_ts) >= 1.5:
                enabled_online_ids = [
                    e.id for e in self._libraries
                    if e.use_for_recommend and Path(e.path).expanduser().is_dir()
                ]
                total = indexed = pending = 0
                if enabled_online_ids:
                    placeholders = ",".join("?" for _ in enabled_online_ids)
                    with self._connect() as conn:
                        rows = conn.execute(
                            f"SELECT tier FROM library_tracks WHERE library_id IN ({placeholders})",
                            enabled_online_ids,
                        ).fetchall()
                    total = len(rows)
                    indexed = sum(1 for r in rows if int(r["tier"]) >= 1)
                    pending = sum(1 for r in rows if int(r["tier"]) == 0)
                self._status_cache_counts = (total, indexed, pending)
                self._status_cache_ts = now
            else:
                total, indexed, pending = self._status_cache_counts
            return {
                "paused": self._indexer_paused,
                "running": bool(self._current_indexing_title),
                "current_title": self._current_indexing_title,
                "total": total,
                "indexed": indexed,
                "pending": pending,
            }

    def set_indexer_paused(self, paused: bool) -> dict[str, Any]:
        with self._index_cond:
            self._indexer_paused = bool(paused)
            self._status_cache_ts = 0.0
            self._index_cond.notify_all()
        return self.indexer_status(force=True)

    # ── Tier 1 后台低优先级索引 & Tier 2 播放回写 ─────────────────────────────

    def record_analyzed_track(
        self,
        path: Path,
        track: Any,
        *,
        energy: float | None = None,
    ) -> None:
        """播放队列完成全量分析（Demucs + CLAP + 节拍）后，立即回写 SQLite 升级为 Tier 2 秒接。"""
        rp = str(path.resolve())
        try:
            st = path.stat()
        except OSError:
            return
        bpm = float(track.grid.bpm) if getattr(track, "grid", None) else None
        bpm_conf = float(getattr(track.grid, "confidence", 0.0)) if getattr(track, "grid", None) and getattr(track.grid, "confidence", None) is not None else None
        genre = getattr(track, "genre_label", None)
        vocal_tonal = getattr(track, "vocal_tonal", None)
        vocal_tonal_f = float(vocal_tonal) if vocal_tonal is not None else None
        emb = getattr(track, "genre_embedding", None)
        emb_bytes = np.asarray(emb, dtype=np.float32).tobytes() if emb is not None else None
        dur = float(len(track.audio) / track.sr) if getattr(track, "audio", None) is not None and getattr(track, "sr", 0) else None
        if energy is None and getattr(track, "audio", None) is not None and getattr(track, "sr", 0):
            energy = _estimate_acoustic_energy(track.audio, track.sr)

        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT library_id FROM library_tracks WHERE path = ?", (rp,)).fetchone()
            if row is not None:
                conn.execute(
                    """
                    UPDATE library_tracks
                    SET mtime_ns=?, size=?, duration_sec=COALESCE(?, duration_sec),
                        bpm=COALESCE(?, bpm), bpm_conf=COALESCE(?, bpm_conf),
                        genre_label=COALESCE(?, genre_label),
                        energy=COALESCE(?, energy), vocal_tonal=COALESCE(?, vocal_tonal),
                        clap_emb=COALESCE(?, clap_emb),
                        tier=2, error=NULL, updated_at=?
                    WHERE path=?
                    """,
                    (int(st.st_mtime_ns), int(st.st_size), dur, bpm, bpm_conf, genre, energy, vocal_tonal_f, emb_bytes, now, rp),
                )
                conn.commit()
                return

            # 若文件落在某个已挂载曲库（例如刚下载到 lx_downloads）中，则顺便补建条目
            matched_lib_id: str | None = None
            for lib in self._libraries:
                try:
                    base = Path(lib.path).expanduser().resolve()
                    Path(rp).relative_to(base)
                    matched_lib_id = lib.id
                    break
                except ValueError:
                    continue
            if matched_lib_id is None:
                return

            title = clean_name(path.stem)
            artist, song = parse_artist_title(title)
            conn.execute(
                """
                INSERT OR REPLACE INTO library_tracks (
                    path, library_id, mtime_ns, size, title, artist, song,
                    norm_key, song_key, duration_sec, bpm, bpm_conf, genre_label, energy,
                    vocal_tonal, clap_emb, tier, error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 2, NULL, ?)
                """,
                (
                    rp, matched_lib_id, int(st.st_mtime_ns), int(st.st_size),
                    title, artist, song or title,
                    normalize_song_key(title), _song_name_only_key(title),
                    dur, bpm, bpm_conf, genre, energy, vocal_tonal_f, emb_bytes, now,
                ),
            )
            conn.commit()

    def index_single_track(self, path_str: str) -> bool:
        """对单首曲目执行 Tier 1 轻量索引（BPM + 无 Demucs 的 CLAP + 粗能量）。"""
        p = Path(path_str)
        if not p.is_file():
            with self._lock, self._connect() as conn:
                conn.execute("DELETE FROM library_tracks WHERE path = ?", (path_str,))
                conn.commit()
            return False

        try:
            st = p.stat()
            audio = io.load_audio(p, io.SAMPLE_RATE)
            dur = float(len(audio) / io.SAMPLE_RATE)
            if dur < 20.0:
                raise ValueError(f"时长过短 ({dur:.1f}s)")

            energy = _estimate_acoustic_energy(audio, io.SAMPLE_RATE)
            grid = _grid(p)
            bpm = float(grid.bpm)
            if bpm <= 0.0:
                raise ValueError("无法识别有效 BPM")

            clap = compute_lightweight_clap(audio, io.SAMPLE_RATE)
            genre_label = clap["genre"] if clap else None
            emb_bytes = clap["embedding"].astype(np.float32).tobytes() if clap else None

            # 判断是否已经具备完整 Demucs+曲线缓存，若有直接升级为 tier=2（⚡秒接）
            # 并顺手从已缓存的 8 秒人声分轨快速提取 vocal_tonal（~15ms，不触发重新分离），
            # 让本地推荐与自动续歌立即获得「唱腔连贯度」信号。
            tier = 1
            vocal_tonal: float | None = None
            try:
                salt = cache.fingerprint(grid.bars)
                if cache.load(p, "track", _TRACK_V, salt) is not None:
                    tier = 2
                    import librosa
                    from scipy import signal as sp_signal
                    from autodj.analyze.stems import slice_vocals
                    t0 = max(0.0, dur * 0.45 - 4.0)
                    voc = slice_vocals(p, audio, io.SAMPLE_RATE, t0, min(dur, t0 + 8.0)).mean(axis=1)
                    if float(np.sqrt(np.mean(voc * voc))) > 1e-5:
                        v11 = sp_signal.resample_poly(voc, 1, 4).astype(np.float32)
                        h_part, p_part = librosa.effects.hpss(v11)
                        vocal_tonal = round(
                            float(np.mean(h_part ** 2) / max(float(np.mean(h_part ** 2 + p_part ** 2)), 1e-12)),
                            4,
                        )
            except Exception:
                pass

            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    UPDATE library_tracks
                    SET mtime_ns=?, size=?, duration_sec=?, bpm=?, bpm_conf=?, genre_label=?,
                        energy=?, vocal_tonal=COALESCE(?, vocal_tonal),
                        clap_emb=?, tier=?, error=NULL, updated_at=?
                    WHERE path=?
                    """,
                    (
                        int(st.st_mtime_ns), int(st.st_size), round(dur, 2), round(bpm, 3),
                        round(float(getattr(grid, "confidence", 0.0)), 3),
                        genre_label, energy, vocal_tonal, emb_bytes, tier, time.time(), path_str,
                    ),
                )
                conn.commit()
            return True
        except Exception as exc:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "UPDATE library_tracks SET tier=-1, error=?, updated_at=? WHERE path=?",
                    (str(exc)[:200], time.time(), path_str),
                )
                conn.commit()
            return False

    def _pick_next_unindexed(self) -> tuple[str, str] | None:
        with self._lock:
            enabled_online_ids = [
                e.id for e in self._libraries
                if e.use_for_recommend and Path(e.path).expanduser().is_dir()
            ]
            if not enabled_online_ids:
                return None
            placeholders = ",".join("?" for _ in enabled_online_ids)
            with self._connect() as conn:
                row = conn.execute(
                    f"""
                    SELECT path, title FROM library_tracks
                    WHERE library_id IN ({placeholders}) AND tier = 0
                    ORDER BY updated_at DESC, path ASC
                    LIMIT 1
                    """,
                    enabled_online_ids,
                ).fetchone()
            return (str(row["path"]), str(row["title"])) if row is not None else None

    def start_background_indexer(self, *, is_busy: Callable[[], bool]) -> None:
        """启动后台低优先级索引线程：仅在播放分析队列空闲时慢慢补齐 BPM 与 CLAP 向量。"""
        if self._indexer_thread is not None and self._indexer_thread.is_alive():
            return

        def _loop() -> None:
            # 立刻做一次毫秒级 Tier 0 扫盘让前端首次打开即可见准确曲目数，稍候再开始低优先级声学索引
            self.scan_all()
            self._stop_flag.wait(1.5)
            while not self._stop_flag.is_set():
                if self._indexer_paused or is_busy():
                    self._stop_flag.wait(0.8)
                    continue
                nxt = self._pick_next_unindexed()
                if nxt is None:
                    with self._index_cond:
                        self._current_indexing_title = None
                        self._index_cond.wait(timeout=5.0)
                    continue
                path_str, title = nxt
                with self._lock:
                    self._current_indexing_title = title
                try:
                    self.index_single_track(path_str)
                finally:
                    with self._lock:
                        self._current_indexing_title = None
                # 稍微让步，防止风扇狂转或抢占声卡线程
                self._stop_flag.wait(0.15)

        self._indexer_thread = threading.Thread(
            target=_loop, daemon=True, name="dj-library-indexer"
        )
        self._indexer_thread.start()

    def notify_indexer(self) -> None:
        with self._index_cond:
            self._status_cache_ts = 0.0
            self._index_cond.notify_all()

    def close(self) -> None:
        self._stop_flag.set()
        with self._index_cond:
            self._index_cond.notify_all()

    # ── 供推荐引擎与智能开播使用的毫秒级查询接口 ─────────────────────────────────

    def _online_ids(self, library_id: str | None, only_recommend_enabled: bool) -> list[str]:
        with self._lock:
            return [e.id for e in self._libraries
                    if (library_id is None or e.id == library_id)
                    and (not only_recommend_enabled or e.use_for_recommend)
                    and Path(e.path).expanduser().is_dir()]

    def query_tracks(
        self,
        *,
        library_id: str | None = None,
        only_recommend_enabled: bool = True,
        min_tier: int = 0,
    ) -> list[IndexedTrack]:
        """从 SQLite 一次性取出指定范围的曲库记录（2000 首以内 <5ms）。"""
        with self._lock:
            lib_ids = self._online_ids(library_id, only_recommend_enabled)
            if not lib_ids:
                return []
            placeholders = ",".join("?" for _ in lib_ids)
            with self._connect() as conn:
                rows = conn.execute(
                    f"""
                    SELECT path, library_id, title, artist, song, norm_key, song_key,
                           duration_sec, bpm, bpm_conf, genre_label, energy, vocal_tonal, clap_emb, tier, error
                    FROM library_tracks
                    WHERE library_id IN ({placeholders}) AND tier >= ?
                    """,
                    (*lib_ids, int(min_tier)),
                ).fetchall()

        out: list[IndexedTrack] = []
        for r in rows:
            blob = r["clap_emb"]
            emb = np.frombuffer(blob, dtype=np.float32).copy() if blob else None
            out.append(
                IndexedTrack(
                    path=str(r["path"]),
                    library_id=str(r["library_id"]),
                    title=str(r["title"]),
                    artist=str(r["artist"]),
                    song=str(r["song"]),
                    norm_key=str(r["norm_key"]),
                    song_key=str(r["song_key"]),
                    duration_sec=float(r["duration_sec"]) if r["duration_sec"] is not None else None,
                    bpm=float(r["bpm"]) if r["bpm"] is not None else None,
                    genre_label=str(r["genre_label"]) if r["genre_label"] else None,
                    energy=float(r["energy"]) if r["energy"] is not None else None,
                    clap_emb=emb,
                    tier=int(r["tier"]),
                    vocal_tonal=float(r["vocal_tonal"]) if r["vocal_tonal"] is not None else None,
                    bpm_conf=float(r["bpm_conf"]) if r["bpm_conf"] is not None else None,
                    error=str(r["error"]) if r["error"] else None,
                )
            )
        return out

    def build_local_lookup(self) -> dict[str, IndexedTrack]:
        """构建 `norm_key -> IndexedTrack` 映射，供在线推荐反向识别「本地已有曲目」。"""
        tracks = self.query_tracks(only_recommend_enabled=True, min_tier=0)
        lookup: dict[str, IndexedTrack] = {}
        for tr in tracks:
            if not tr.norm_key:
                continue
            prev = lookup.get(tr.norm_key)
            # 优先保留索引等级更高的版本（如 tier=2 秒接版本）
            if prev is None or tr.tier > prev.tier:
                lookup[tr.norm_key] = tr
        return lookup

    def search_tracks(self, query: str, *, limit: int = 8, exclude_chinese: bool = False) -> list[dict[str, Any]]:
        """毫秒级搜索本地已挂载曲库（支持多关键词与歌名/歌手模糊匹配，优先返回秒接曲目）。"""
        q = (query or "").strip().lower()
        if not q or limit <= 0:
            return []
        tokens = q.split()
        ids = self._online_ids(None, False)
        if not ids:
            return []

        def matches(title, artist, song):
            # 保留 Python 对非 ASCII 字母的大小写处理，% 和 _ 都是普通字符。
            hay = f"{title} {artist} {song}".lower()
            return all(tok in hay for tok in tokens)

        # 搜索无需读取每首歌的 512 维向量。先按文字筛选，释放 SQLite 后才访问音频文件。
        placeholders = ",".join("?" for _ in ids)
        with closing(self._connect()) as conn:
            conn.create_function("matches_title", 3, matches)
            rows = conn.execute(
                f"""SELECT path, title, artist, song, norm_key, bpm, duration_sec, tier
                    FROM library_tracks WHERE library_id IN ({placeholders}) AND tier >= 0
                    AND matches_title(title, artist, song)""", ids,
            ).fetchall()

        def usable(row):
            path = Path(row["path"])
            return path.is_file() and not (exclude_chinese and language.chinese_file(path))

        # 同名音源仍按查库顺序保留首个可用版本。其余文件只在即将返回时查盘。
        unique = {}
        for row in rows:
            key = row["norm_key"] or row["path"]
            if key not in unique or not usable(unique[key]):
                unique[key] = row

        def rank(row):
            title = row["title"].lower()
            return (q not in row["song"].lower() and q not in title, -row["tier"], title)

        hits = []
        for row in sorted(unique.values(), key=rank):
            if not usable(row):
                continue
            tier, bpm = row["tier"], row["bpm"]
            bpm_bit = f" · {bpm:.1f} BPM" if bpm else ""
            hits.append({
                "kind": "local",
                "path": row["path"],
                "title": row["title"],
                "name": row["song"] or row["title"],
                "artist_text": row["artist"] or "本地曲库",
                "bpm": round(bpm, 1) if bpm else None,
                "duration_sec": row["duration_sec"],
                "ready_level": "instant" if tier >= 2 else ("indexed" if tier >= 1 else "unindexed"),
                "reason": f"{'本地秒接' if tier >= 2 else '本地曲库'}{bpm_bit}",
                "norm_key": row["norm_key"],
            })
            if len(hits) == limit:
                break
        return hits

    def list_library_paths(self, lib_id: str) -> list[Path]:
        """返回某曲库下当前磁盘上存在的所有音频路径。"""
        lib = self.get_library(lib_id)
        if lib is None:
            raise KeyError(f"曲库不存在: {lib_id}")
        folder = Path(lib.path).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"目录当前离线或不存在: {folder}")
        return _iter_audio_files(folder, recursive=lib.recursive)

    def pick_smart_batch(
        self,
        lib_id: str,
        *,
        count: int = 10,
        vibe_mode: str = "auto",
        genre: str | None = None,
        anchor_bpm: float | None = None,
        anchor_emb: np.ndarray | None = None,
        exclude_paths: set[str] | None = None,
        exclude_chinese: bool = False,
    ) -> list[Path]:
        """从曲库中智能精选一批最和谐的歌曲开播（大目录防爆，减少待定区拦截）。"""
        count = max(1, min(int(count), 40))
        ex = {str(Path(p).resolve()) for p in (exclude_paths or set())}

        def sample_paths(paths: list[Path], seed: int) -> list[Path]:
            rng = random.Random(seed)
            if not exclude_chinese:
                return paths if len(paths) <= count else rng.sample(paths, count)
            # 先打乱，只查入围文件的标签。碰到中文歌就按原随机顺序继续补位。
            if len(paths) > count:
                rng.shuffle(paths)
            return list(islice((p for p in paths if not language.chinese_file(p)), count))

        tracks = [
            t for t in self.query_tracks(library_id=lib_id, only_recommend_enabled=False, min_tier=0)
            if t.path not in ex and Path(t.path).is_file()
            and not (exclude_chinese and language.chinese_file(Path(t.path), quick=True))
        ]
        if not tracks:
            # 兜底直接扫盘
            raw = [p for p in self.list_library_paths(lib_id) if str(p.resolve()) not in ex]
            return sample_paths(raw, int(time.time() // 60))

        if genre:
            g_tracks = [t for t in tracks if t.genre_label == genre]
            if g_tracks:
                tracks = g_tracks

        indexed = [t for t in tracks if t.tier >= 1 and t.bpm and t.bpm > 0]
        target_e = _VIBE_TARGET_ENERGY.get(vibe_mode, 0.65)

        # 情况 1：已有足够已索引曲目 → 按当前播放锚点或主曲风簇挑出最搭的一批
        if len(indexed) >= min(3, count):
            seed_bpm = anchor_bpm
            seed_emb = anchor_emb
            if seed_bpm is None:
                # 空台开场：先根据 vibe_mode 选出该目录里最匹配且人数最多的主曲风簇
                pref = _VIBE_PREFERRED_GENRES.get(vibe_mode, set())
                counts = Counter(t.genre_label for t in indexed if t.genre_label)
                chosen_genre = genre
                if not chosen_genre and counts:
                    ranked_genres = sorted(
                        counts.items(),
                        key=lambda kv: (1 if kv[0] in pref else 0, kv[1]),
                        reverse=True,
                    )
                    chosen_genre = ranked_genres[0][0]
                pool = [t for t in indexed if not chosen_genre or t.genre_label == chosen_genre] or indexed
                # 挑能量最接近目标情绪、且位于簇中心 BPM 的种子曲
                med_bpm = float(np.median([t.bpm for t in pool if t.bpm]))
                seed = min(
                    pool,
                    key=lambda t: abs((t.energy or 0.5) - target_e) + 0.5 * float(tempo_distance(med_bpm, t.bpm or med_bpm)),
                )
                seed_bpm = seed.bpm
                seed_emb = seed.clap_emb

            scored: list[tuple[float, IndexedTrack]] = []
            for t in indexed:
                td = float(tempo_distance(seed_bpm, t.bpm)) if (seed_bpm and t.bpm) else 0.0
                g_dist = 0.0
                if seed_emb is not None and t.clap_emb is not None and len(seed_emb) == len(t.clap_emb):
                    na = float(np.linalg.norm(seed_emb))
                    nb = float(np.linalg.norm(t.clap_emb))
                    if na > 1e-9 and nb > 1e-9:
                        g_dist = float(np.clip(1.0 - float(np.dot(seed_emb, t.clap_emb)) / (na * nb), 0.0, 2.0))
                # 曲风差异超过孤岛门槛的强降权
                g_pen = g_dist * (3.0 if g_dist > GENRE_ISOLATION_THRESHOLD else 0.8)
                e_pen = abs((t.energy if t.energy is not None else 0.5) - target_e) * 0.35
                # 轻微奖励已有全量缓存的歌，开播更快
                tier_bonus = -0.04 if t.tier >= 2 else 0.0
                scored.append((td + g_pen + e_pen + tier_bonus, t))

            scored.sort(key=lambda x: x[0])
            picked: list[Path] = []
            art_counts: dict[str, int] = {}
            for _, t in scored:
                ak = (t.artist or "").lower()
                if ak and art_counts.get(ak, 0) >= 2 and len(scored) > count:
                    continue
                if exclude_chinese and language.chinese_file(Path(t.path)):
                    continue
                if ak:
                    art_counts[ak] = art_counts.get(ak, 0) + 1
                picked.append(Path(t.path))
                if len(picked) >= count:
                    break
            return picked

        # 情况 2：全新目录尚未建完索引 → 均匀随机抽取（避免每次都是字母 A 开头）
        return sample_paths([Path(t.path) for t in tracks], int(time.time() // 30))
