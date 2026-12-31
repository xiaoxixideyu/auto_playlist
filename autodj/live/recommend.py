"""智能 DJ 台歌曲推荐引擎（本地 BPM 秒接匹配 + 网易云合作艺人/同曲风歌单在线挖掘）。

设计原则：
  1. 本地推荐读取 `.cache/grid-*.npz` 真实节拍网格（~30ms 扫完全部本地曲库，零音频解码），
     按倍速折叠后的真实变速幅度与偏好记录排序，点击即可秒入队；
  2. 在线推荐全部走已验证可用的网易云公开接口（歌手热门 `api/v1/artist/<id>`、
     合作艺人关联、`type=1000` 曲风歌单检索 + `api/v6/playlist/detail`），带 15 分钟
     内存缓存，点击「换一批」毫秒级切换；
  3. 自动过滤当前播放/已锁定/待播/已播曲目、用户点过 👎 的配对，以及 slowed/reverb/cover/live
     与 <95s 短片段，同一歌手最多展示 2 首保证曲风连贯且不单调。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse
import urllib.request

import numpy as np

from autodj import cache, io, language
from autodj.analyze.genre import GENRE_ISOLATION_THRESHOLD
from autodj.live.lx_source import DOWNLOAD_DIR, HEADERS, _BAD_WORDS
from autodj.pipeline import _GRID_V
from autodj.preferences import clean_name, pair_accepted, pair_rejected
from autodj.sequence import COMFORT_LOG2, stretch_ratio, tempo_distance

_TIGHT_BPM_LOG2 = float(np.log2(1.035))   # ±3.5% 黄金无缝区（实测 82% 认可率）
_MAX_REC_BPM_LOG2 = float(np.log2(1.095))  # 严控 ±9.5% 内，避开 >10% 拉伸听感劣化区

ROOT = Path(__file__).resolve().parents[2]
# 兼容旧调用的默认目录列表；实际在线 DJ 台优先从 LibraryManager 动态读取用户挂载的曲库。
LOCAL_LIB_DIRS = (
    ROOT / "out/melodic_trap/tracks",
    ROOT / "out/hiphop_fresh/tracks",
    ROOT / "out/hiphop_holdout/tracks",
    ROOT / "music_sum_wav",
    DOWNLOAD_DIR,
)

_VIBE_TARGET_ENERGY = {
    "peak": 0.85,
    "chill": 0.38,
    "warmup": 0.55,
    "auto": 0.65,
}

_NETEASE_HEADERS = {**HEADERS, "Referer": "https://music.163.com/"}
_TTL_SEC = 900.0
_ARTIST_ID_CACHE: dict[str, tuple[float, tuple[int, str] | None]] = {}
_ARTIST_SONGS_CACHE: dict[int, tuple[float, list[dict]]] = {}
_PLAYLIST_QUERY_CACHE: dict[str, tuple[float, list[dict]]] = {}

_GENRE_PLAYLIST_QUERIES: dict[str, tuple[str, ...]] = {
    "MelodicTrap": ("Melodic Rap", "Melodic Trap"),
    "HardTrap": ("Atlanta Trap", "Trap说唱"),
    "BounceRap": ("West Coast Hip-Hop", "Hip-Hop 欧美"),
    "R&B-Slow": ("欧美R&B", "R&B 旋律"),
    "Drill": ("NY Drill", "UK Drill"),
    "ClubHouse": ("Deep House", "Club House"),
    "Funk/Disco": ("Funk Disco", "Groove Soul"),
    "ChillTrop": ("Tropical House", "Chill 欧美"),
}

_VIBE_FALLBACK_QUERIES: dict[str, tuple[str, ...]] = {
    "auto": ("Melodic Rap", "Atlanta Trap"),
    "peak": ("Atlanta Trap", "Trap说唱"),
    "chill": ("欧美R&B", "Melodic Rap"),
    "warmup": ("Hip-Hop 欧美", "Melodic Rap"),
}


@dataclass(frozen=True)
class RecommendAnchor:
    title: str = ""
    bpm: float | None = None
    genre: str | None = None
    vibe_mode: str = "auto"
    genre_embedding: np.ndarray | None = None
    vocal_tonal: float | None = None
    exclude_chinese: bool = False


def _cosine_distance(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None or len(a) != len(b):
        return None
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-9 or nb < 1e-9:
        return None
    return float(np.clip(1.0 - float(np.dot(va, vb)) / (na * nb), 0.0, 2.0))


AudioProfile = tuple[float | None, np.ndarray | None]


def matches_audio(bpm: float | None, emb: np.ndarray | None, profiles: tuple[AudioProfile, ...]) -> bool:
    """复用同曲的速度和 CLAP 双重判断。缺少任一项时只靠标题去重。"""
    if not bpm or emb is None:
        return False
    for other_bpm, other_emb in profiles:
        if not other_bpm or other_emb is None or tempo_distance(bpm, other_bpm) >= 0.005:
            continue
        distance = _cosine_distance(emb, other_emb)
        if distance is not None and distance < 0.035:
            return True
    return False


def _split_credits(raw_title: str) -> tuple[str, str]:
    s = clean_name(raw_title or "")
    s = re.sub(r"\s*\[\d+\]\s*$", "", s).strip()
    if " - " in s:
        artist_part, song_part = s.split(" - ", 1)
    elif "-" in s and not s.startswith("-"):
        artist_part, song_part = s.split("-", 1)
    else:
        return "", s
    return artist_part, song_part.strip()


_ARTIST_SEPARATOR = re.compile(r"[,，&/×]|(?:\s+(?:feat\.?|ft\.?|with|x)\s+)", re.I)


def parse_artist_title(raw_title: str) -> tuple[str, str]:
    """取第一位主艺人用于检索。"""
    artists, song = _split_credits(raw_title)
    return _ARTIST_SEPARATOR.split(artists, maxsplit=1)[0].strip(), song


def _song_version(title: str) -> tuple[str, frozenset[str]]:
    """只用于同曲比较，不改变曲库用来查找具体音源的键。"""
    artists, song = _split_credits(title)
    artists = re.sub(r"^(?:[【「\[][^】」\]]+[】」\]]\s*)+", "", artists)
    # 下载文件名有长度上限，客串名单可能含嵌套括号，也可能缺失右括号。
    song = re.split(r"(?:[\[(（【]\s*|\s+)(?:feat(?:uring)?|ft)\b", song, maxsplit=1, flags=re.I)[0].strip()
    song = re.sub(
        r"(?:[\[(（【][^\])）】]*\b(?:remix|rmx)\s*[\])）】]?|(?:\s+|[-–—]\s*)(?:remix|rmx))$",
        "", song, flags=re.I,
    )
    credits = frozenset(re.sub(r"[\W_]+", "", a.casefold()) for a in _ARTIST_SEPARATOR.split(artists)) - {""}
    return re.sub(r"[\W_]+", "", song.casefold()), credits


def normalize_song_key(title: str, artist: str = "") -> str:
    """生成跨本地文件与网易云条目的稳定去重键（忽略 feat/括号/标点/ID 后缀）。"""
    parsed_artist, parsed_song = parse_artist_title(title)
    song = parsed_song if parsed_artist else re.sub(r"\s*\[\d+\]\s*$", "", clean_name(title or ""))
    song = re.sub(r"\s*[\(\[（【](?:feat\.?|ft\.?|with|prod\.?|official|remix|explicit).*?[\)\]）】]", "", song, flags=re.I)
    song = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", song.lower())
    art = (artist or parsed_artist or "").strip()
    art = re.split(r"[,&/]", art, maxsplit=1)[0]
    art = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", art.lower())
    return f"{art}:{song}" if art and song else (song or art)


def _song_name_only_key(title: str) -> str:
    _, song = parse_artist_title(title)
    song = re.sub(r"\s*[\(\[（【](?:feat\.?|ft\.?|with|prod\.?|official|explicit).*?[\)\]）】]", "", song, flags=re.I)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", song.lower())


def _compact_full_key(title: str) -> str:
    s = re.sub(r"\s*\[\d+\]\s*$", "", clean_name(title or ""))
    return re.sub(r"[^a-z0-9一-鿿]+", "", s.lower())


@dataclass(frozen=True)
class _SongKeys:
    normalized: str
    base: str
    artists: frozenset[str]
    name: str
    aliases: frozenset[str]
    full: str
    primary: str
    annotated: bool


@lru_cache(maxsize=16384)
def _song_keys(title: str) -> _SongKeys:
    # 容纳万首曲库的一轮顺序扫描，避免下一轮又把每个歌名解析一遍。
    base, artists = _song_version(title)
    primary, song = parse_artist_title(title)
    # 例如 Power (What Yall Wanna Do) 的另一音源只保留了括号里的歌名。
    subtitle = re.fullmatch(r"(.+?)\s*[(（]([^()（）]+)[)）]", song)
    aliases = frozenset()
    if subtitle and not re.match(r"(?:pt\.?|part|vol\.?)\s*\d|\d+$", subtitle[2].strip(), re.I):
        aliases = frozenset(_compact_full_key(s) for s in subtitle.groups())
    return _SongKeys(
        normalize_song_key(title), base, artists, _song_name_only_key(title), aliases, _compact_full_key(title),
        re.sub(r"[^a-z0-9一-鿿]+", "", primary.lower()),
        bool(re.search(r"[【「《]|字幕|试听", title)),
    )


def is_same_song(title_a: str, title_b: str) -> bool:
    """判断两条标题是否指向同一首歌（防倒装 B 站标题如 `「公鸭」God's Plan - Drake` 与 `Drake - God's Plan` 漏去重）。"""
    if not title_a or not title_b:
        return False
    a, b = _song_keys(title_a), _song_keys(title_b)
    if a.normalized and a.normalized == b.normalized:
        return True
    # 署名完整时要求至少一位共同艺人，防止把同名的不同作品一起过滤掉。
    if (a.base and a.base == b.base) or (a.name and a.name == b.name):
        return not a.artists or not b.artists or not a.artists.isdisjoint(b.artists)
    if a.full and a.full == b.full:
        return True
    # 倒装或附带字幕说明的搬运标题仍需同时命中歌名和艺人。
    # 不能只凭歌名子串或把艺人名中的连字符当成两个独立证据。
    for src, dst in ((a, b), (b, a)):
        if not src.primary or not src.name:
            continue
        if src.name == dst.primary and dst.name.startswith(src.primary) and (
            dst.name == src.primary or len(src.primary) >= 4
        ):
            return True
        if len(src.name) >= 5 and src.name in dst.aliases and not src.artists.isdisjoint(dst.artists):
            return True
        if dst.annotated and len(src.name) >= 5 and src.name in dst.full and src.primary in dst.full:
            return True
    return False


_BAD_WORD_RE = re.compile(
    r"(?:slowed|reverb|sped\s*up|nightcore|instrumental|karaoke|dj版|伴奏|翻唱|"
    r"\b(?:cover|live|8d|clean|edited)\b)",
    re.I,
)


def _has_bad_word(text: str) -> bool:
    return bool(_BAD_WORD_RE.search(text or ""))


def _is_bad_track(name: str, artists: list[str], dur_ms: int) -> bool:
    if not name.strip() or _has_bad_word(name) or any(_has_bad_word(a) for a in artists):
        return True
    if 0 < dur_ms < 95_000:
        return True
    return False


def _ne_get_json(url: str, timeout: float = 6.0) -> dict:
    req = urllib.request.Request(url, headers=_NETEASE_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _resolve_artist_id(artist_name: str) -> tuple[int, str] | None:
    key = artist_name.strip().lower()
    if not key:
        return None
    now = time.monotonic()
    hit = _ARTIST_ID_CACHE.get(key)
    if hit and now - hit[0] < _TTL_SEC:
        return hit[1]
    try:
        url = (
            "https://music.163.com/api/search/get/web?type=100&offset=0&limit=5&s="
            + urllib.parse.quote(artist_name.strip())
        )
        data = _ne_get_json(url)
        artists = (data.get("result") or {}).get("artists") or []
        chosen = None
        for a in artists:
            aname = str(a.get("name") or "").strip()
            if aname.lower() == key:
                chosen = (int(a["id"]), aname)
                break
        if chosen is None and artists:
            chosen = (int(artists[0]["id"]), str(artists[0].get("name") or artist_name).strip())
        _ARTIST_ID_CACHE[key] = (now, chosen)
        return chosen
    except Exception:
        return None


def _fetch_artist_hot_songs(artist_id: int) -> list[dict]:
    now = time.monotonic()
    hit = _ARTIST_SONGS_CACHE.get(artist_id)
    if hit and now - hit[0] < _TTL_SEC:
        return hit[1]
    try:
        data = _ne_get_json(f"https://music.163.com/api/v1/artist/{artist_id}")
        raw_songs = data.get("hotSongs") or []
        out: list[dict] = []
        for s in raw_songs:
            name = str(s.get("name") or "").strip()
            ar_list = s.get("ar") or s.get("artists") or []
            artists = [str(a.get("name") or "").strip() for a in ar_list if a.get("name")]
            artist_ids = [(int(a["id"]), str(a.get("name") or "").strip())
                          for a in ar_list if a.get("id") and a.get("name")]
            dur_ms = int(s.get("dt") or s.get("duration") or 0)
            if _is_bad_track(name, artists, dur_ms):
                continue
            out.append({
                "id": str(s["id"]),
                "name": name,
                "artists": artists,
                "artist_ids": artist_ids,
                "artist_text": ", ".join(artists[:3]),
                "duration_sec": round(dur_ms / 1000.0, 1) if dur_ms else None,
            })
        _ARTIST_SONGS_CACHE[artist_id] = (now, out)
        return out
    except Exception:
        return []


def _fetch_playlist_tracks(query: str, max_playlists: int = 2) -> list[dict]:
    key = query.strip().lower()
    if not key:
        return []
    now = time.monotonic()
    hit = _PLAYLIST_QUERY_CACHE.get(key)
    if hit and now - hit[0] < _TTL_SEC:
        return hit[1]
    out: list[dict] = []
    seen_ids: set[str] = set()
    try:
        url = (
            "https://music.163.com/api/search/get/web?type=1000&offset=0&limit=5&s="
            + urllib.parse.quote(query.strip())
        )
        data = _ne_get_json(url)
        pls = (data.get("result") or {}).get("playlists") or []
        for pl in pls[:max_playlists]:
            pid = pl.get("id")
            if not pid:
                continue
            try:
                pd = _ne_get_json(f"https://music.163.com/api/v6/playlist/detail?id={pid}")
            except Exception:
                continue
            tracks = (pd.get("playlist") or {}).get("tracks") or []
            for s in tracks:
                sid = str(s.get("id") or "")
                if not sid or sid in seen_ids:
                    continue
                name = str(s.get("name") or "").strip()
                ar_list = s.get("ar") or s.get("artists") or []
                artists = [str(a.get("name") or "").strip() for a in ar_list if a.get("name")]
                dur_ms = int(s.get("dt") or s.get("duration") or 0)
                if _is_bad_track(name, artists, dur_ms):
                    continue
                seen_ids.add(sid)
                out.append({
                    "id": sid,
                    "name": name,
                    "artists": artists,
                    "artist_text": ", ".join(artists[:3]),
                    "duration_sec": round(dur_ms / 1000.0, 1) if dur_ms else None,
                })
        _PLAYLIST_QUERY_CACHE[key] = (now, out)
    except Exception:
        pass
    return out


def recommend_local(
    anchor: RecommendAnchor,
    *,
    exclude_titles: set[str] | None = None,
    exclude_paths: set[str] | None = None,
    exclude_audio: tuple[AudioProfile, ...] = (),
    limit: int = 8,
    refresh: int = 0,
    lib_dirs: tuple[Path, ...] = LOCAL_LIB_DIRS,
    library_manager: Any | None = None,
    library_id: str | None = None,
) -> list[dict]:
    """扫描本地曲库（优先 SQLite 轻量索引），联合 BPM + CLAP 曲风距离 + 情绪能量推荐可接曲目。"""
    ex_titles_raw = set(exclude_titles or set())
    if anchor.title:
        ex_titles_raw.add(anchor.title)
    ex_keys = {normalize_song_key(t) for t in ex_titles_raw}
    ex_paths = {str(Path(p).resolve()) for p in (exclude_paths or set())}
    profiles = ((anchor.bpm, anchor.genre_embedding),) + exclude_audio

    anchor_artist, _ = parse_artist_title(anchor.title)
    anchor_artist_low = anchor_artist.lower()
    vibe_target_e = _VIBE_TARGET_ENERGY.get(anchor.vibe_mode, 0.65)

    candidates: list[tuple[float, dict]] = []
    unindexed_fallbacks: list[tuple[float, dict]] = []
    seen_keys: set[str] = set()

    if library_manager is not None:
        raw_tracks = library_manager.query_tracks(
            library_id=library_id,
            only_recommend_enabled=(library_id is None),
            min_tier=0,
        )
        for tr in raw_tracks:
            rp = tr.path
            if rp in ex_paths or not Path(rp).is_file():
                continue
            if anchor.exclude_chinese and language.chinese_file(Path(rp), quick=True):
                continue
            title = tr.title
            k = tr.norm_key or normalize_song_key(title)
            if not k or k in seen_keys or k in ex_keys:
                continue
            if any(is_same_song(title, ex_t) for ex_t in ex_titles_raw):
                continue
            if anchor.title and pair_rejected(anchor.title, title):
                continue

            noisy_name = any(ch in title for ch in ("【", "「", "】", "」", "百万级"))
            art = tr.artist
            song = tr.song or title

            # 尚未测速（Tier 0 且无预读 BPM）的曲目收集到弱兜底池，冷启动时不至于全空
            if not tr.bpm or tr.bpm <= 0.0:
                same_artist = bool(anchor_artist_low and art and art.lower() == anchor_artist_low)
                if same_artist or not anchor.title:
                    seen_keys.add(k)
                    fb_score = (0.0 if same_artist else 0.5) + (0.2 if noisy_name else 0.0)
                    unindexed_fallbacks.append((fb_score, {
                        "kind": "local",
                        "path": rp,
                        "title": title,
                        "name": title if noisy_name else song,
                        "artist_text": "本地曲库" if noisy_name else (art or "本地曲库"),
                        "bpm": None,
                        "genre": tr.genre_label,
                        "speed_pct": None,
                        "duration_sec": tr.duration_sec,
                        "ready_level": "unindexed",
                        "reason": "本地同歌手 · 待测速" if same_artist else "本地曲库 · 后台建索引中",
                    }))
                continue

            bpm = float(tr.bpm)
            if matches_audio(bpm, tr.clap_emb, profiles):
                continue
            g_dist = _cosine_distance(anchor.genre_embedding, tr.clap_emb)
            # 与 LiveQueue 曲风守门对齐：CLAP 曲风距离超阈值的绝不推荐，避免点进去被扔待定区
            if g_dist is not None and g_dist > GENRE_ISOLATION_THRESHOLD:
                continue

            if anchor.bpm and anchor.bpm > 0:
                td = float(tempo_distance(anchor.bpm, bpm))
                if td > _MAX_REC_BPM_LOG2:
                    continue
                ratio = float(stretch_ratio(anchor.bpm, bpm))
                speed_pct = round((ratio - 1.0) * 100.0, 1)
                # 分段速度惩罚：±3.5% 黄金区最平缓，3.5~6% 加倍，超 6% 陡增
                if td <= _TIGHT_BPM_LOG2:
                    td_term = td
                elif td <= COMFORT_LOG2:
                    td_term = _TIGHT_BPM_LOG2 + (td - _TIGHT_BPM_LOG2) * 2.0
                else:
                    td_term = _TIGHT_BPM_LOG2 + (COMFORT_LOG2 - _TIGHT_BPM_LOG2) * 2.0 + (td - COMFORT_LOG2) * 3.5
                # 避开半速→倍速向上跳八度（如 70→140 BPM 会使 B 侧 4 小节交接被压到仅 6~7 秒）
                upward_oct_pen = 0.08 if (anchor.bpm < 96.0 and bpm > 115.0) else 0.0
                g_term = (g_dist * 0.55) if g_dist is not None else 0.08
                vt_term = 0.0
                if anchor.vocal_tonal is not None and tr.vocal_tonal is not None:
                    vtd = abs(float(anchor.vocal_tonal) - float(tr.vocal_tonal))
                    vt_term = vtd * 0.35 + max(0.0, vtd - 0.30) * 0.85
                e_term = abs((tr.energy if tr.energy is not None else 0.5) - vibe_target_e) * 0.22
                same_art_pen = 0.015 if (anchor_artist_low and art.lower() == anchor_artist_low) else 0.0
                noisy_pen = 0.03 if noisy_name else 0.0
                instant_bonus = -0.025 if tr.tier >= 2 else 0.0
                conf_pen = max(0.0, 0.72 - float(tr.bpm_conf)) * 0.40 if tr.bpm_conf is not None else 0.0
                liked_bonus = -0.08 if (anchor.title and pair_accepted(anchor.title, title)) else 0.0
                score = td_term + upward_oct_pen + g_term + vt_term + e_term + same_art_pen + noisy_pen + instant_bonus + conf_pen + liked_bonus
                prefix = "本地秒接" if tr.tier >= 2 else "本地匹配"
                reason = f"{prefix} · {bpm:.1f} BPM（{speed_pct:+.1f}%）"
            else:
                speed_pct = None
                e_term = abs((tr.energy if tr.energy is not None else 0.5) - vibe_target_e) * 0.45
                bpm_term = abs(bpm - 95.0) / 140.0
                instant_bonus = -0.03 if tr.tier >= 2 else 0.0
                score = e_term + bpm_term + (0.03 if noisy_name else 0.0) + instant_bonus
                prefix = "本地秒开" if tr.tier >= 2 else "本地曲库"
                reason = f"{prefix} · {bpm:.1f} BPM"

            seen_keys.add(k)
            candidates.append((score, {
                "kind": "local",
                "path": rp,
                "title": title,
                "name": title if noisy_name else song,
                "artist_text": "本地曲库" if noisy_name else (art or "本地曲库"),
                "bpm": round(bpm, 1),
                "genre": tr.genre_label,
                "speed_pct": speed_pct,
                "duration_sec": tr.duration_sec,
                "ready_level": "instant" if tr.tier >= 2 else "indexed",
                "reason": reason,
            }))
    else:
        for d in lib_dirs:
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
                    continue
                rp = str(p.resolve())
                if rp in ex_paths:
                    continue
                if anchor.exclude_chinese and language.chinese_file(Path(rp), quick=True):
                    continue
                title = clean_name(p.stem)
                k = normalize_song_key(title)
                if not k or k in seen_keys or k in ex_keys:
                    continue
                if any(is_same_song(title, ex_t) for ex_t in ex_titles_raw):
                    continue
                if anchor.title and pair_rejected(anchor.title, title):
                    continue
                hit = cache.load(p, "grid", _GRID_V)
                if hit is None:
                    continue
                _, scalars = hit
                bpm = float(scalars.get("bpm") or 0.0)
                if bpm <= 0.0:
                    continue

                seen_keys.add(k)
                art, song = parse_artist_title(title)
                noisy_name = any(ch in title for ch in ("【", "「", "】", "」", "百万级"))
                if anchor.bpm and anchor.bpm > 0:
                    td = float(tempo_distance(anchor.bpm, bpm))
                    if td > float(np.log2(1.15)):
                        continue
                    ratio = float(stretch_ratio(anchor.bpm, bpm))
                    speed_pct = round((ratio - 1.0) * 100.0, 1)
                    same_art_pen = 0.015 if (anchor_artist_low and art.lower() == anchor_artist_low) else 0.0
                    noisy_pen = 0.03 if noisy_name else 0.0
                    score = td + same_art_pen + noisy_pen
                    reason = f"本地秒接 · {bpm:.1f} BPM（变速 {speed_pct:+.1f}%）"
                else:
                    speed_pct = None
                    score = abs(bpm - 95.0) / 100.0 + (0.03 if noisy_name else 0.0)
                    reason = f"本地曲库 · {bpm:.1f} BPM（免下载秒开）"

                candidates.append((score, {
                    "kind": "local",
                    "path": rp,
                    "title": title,
                    "name": title if noisy_name else (song or title),
                    "artist_text": "本地曲库" if noisy_name else (art or "本地曲库"),
                    "bpm": round(bpm, 1),
                    "speed_pct": speed_pct,
                    "ready_level": "instant",
                    "reason": reason,
                }))

    candidates.sort(key=lambda x: x[0])
    ordered = [item for _, item in candidates]
    if len(ordered) < limit and unindexed_fallbacks:
        unindexed_fallbacks.sort(key=lambda x: x[0])
        ordered.extend(item for _, item in unindexed_fallbacks)

    if refresh > 0 and len(ordered) > limit:
        shift = (refresh * max(3, limit // 2)) % len(ordered)
        ordered = ordered[shift:] + ordered[:shift]

    out: list[dict] = []
    art_counts: dict[str, int] = {}
    for item in ordered:
        if anchor.exclude_chinese and language.chinese_file(Path(item['path'])):
            continue
        ak = item["artist_text"].lower()
        if ak != "本地曲库" and art_counts.get(ak, 0) >= 2:
            continue
        art_counts[ak] = art_counts.get(ak, 0) + 1
        out.append(item)
        if len(out) >= limit:
            break
    return out


def recommend_online(
    anchor: RecommendAnchor,
    *,
    exclude_titles: set[str] | None = None,
    limit: int = 8,
    refresh: int = 0,
    local_lookup: dict[str, Any] | None = None,
    exclude_paths: set[str] | None = None,
    exclude_audio: tuple[AudioProfile, ...] = (),
) -> list[dict]:
    """基于当前歌曲艺人、合作艺人网络与 CLAP 曲风歌单，在线推荐可一键点歌的新歌。

    传入 `local_lookup` 时，若在线候选在本地曲库里已有实体文件，自动升级为本地直连条目，免重复下载。
    """
    ex_titles_raw = set(exclude_titles or set())
    if anchor.title:
        ex_titles_raw.add(anchor.title)
    ex_keys = {normalize_song_key(t) for t in ex_titles_raw}
    ex_paths = {str(Path(p).resolve()) for p in (exclude_paths or set())}

    anchor_artist, _ = parse_artist_title(anchor.title)
    pool: list[dict] = []
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()

    def _add(song: dict, reason: str, priority: int) -> None:
        sid = str(song.get("id") or "")
        name = str(song.get("name") or "")
        atext = str(song.get("artist_text") or "")
        if not sid or sid in seen_ids:
            return
        if anchor.exclude_chinese and language.chinese_title(name):
            return
        full_title = f"{atext} - {name}" if atext else name
        k = normalize_song_key(name, atext)
        if k in seen_keys or k in ex_keys:
            return
        if any(is_same_song(full_title, ex_t) for ex_t in ex_titles_raw):
            return
        if anchor.title and pair_rejected(anchor.title, full_title):
            return
        seen_ids.add(sid)
        seen_keys.add(k)

        # 若本地曲库已有同一首歌，直接转为本地直连入队，免下载
        hit_local = (local_lookup or {}).get(k)
        if hit_local is not None and hit_local.path not in ex_paths and Path(hit_local.path).is_file():
            if anchor.exclude_chinese and language.chinese_file(Path(hit_local.path)):
                return
            if matches_audio(hit_local.bpm, hit_local.clap_emb, exclude_audio):
                return
            pool.append({
                "kind": "local",
                "path": hit_local.path,
                "name": name,
                "title": hit_local.title,
                "artist_text": atext or hit_local.artist or "本地曲库",
                "bpm": round(hit_local.bpm, 1) if hit_local.bpm else None,
                "genre": hit_local.genre_label,
                "duration_sec": hit_local.duration_sec or song.get("duration_sec"),
                "ready_level": "instant" if hit_local.tier >= 2 else ("indexed" if hit_local.tier >= 1 else "unindexed"),
                "reason": f"本地已有 · {reason}",
                "_prio": priority,
            })
            return

        pool.append({
            "kind": "online",
            "id": sid,
            "name": name,
            "title": full_title,
            "artist_text": atext,
            "duration_sec": song.get("duration_sec"),
            "reason": reason,
            "_prio": priority,
        })

    # 1. 并行拉取：同歌手/合作艺人网络 + 同曲风歌单，冷启动耗时从 ~5.5s 压到 ~1.5s
    if anchor.genre and anchor.genre in _GENRE_PLAYLIST_QUERIES:
        queries = _GENRE_PLAYLIST_QUERIES[anchor.genre]
        genre_tag = anchor.genre
    else:
        queries = _VIBE_FALLBACK_QUERIES.get(anchor.vibe_mode, _VIBE_FALLBACK_QUERIES["auto"])
        genre_tag = {"peak": "炸场 Peak", "chill": "氛围 Chill", "warmup": "热身 Warmup"}.get(
            anchor.vibe_mode, "智能波浪"
        )

    def _load_artist_branch() -> tuple[str, list[dict], list[tuple[str, list[dict]]]]:
        if not anchor_artist:
            return "", [], []
        resolved = _resolve_artist_id(anchor_artist)
        if resolved is None:
            return "", [], []
        aid, aname = resolved
        hot = _fetch_artist_hot_songs(aid)
        # 按合作频次排序（同圈常驻合作艺人优先于单次跨界流行客串，防止 Trap 漂移成 Pop）
        collab_counts: dict[int, int] = {}
        collab_first: dict[int, tuple[int, str]] = {}
        for idx, s in enumerate(hot):
            for cid, cname in s.get("artist_ids", []):
                if cid == aid or _has_bad_word(cname):
                    continue
                collab_counts[cid] = collab_counts.get(cid, 0) + 1
                if cid not in collab_first:
                    collab_first[cid] = (idx, cname)
        collab_order = [
            (cid, collab_first[cid][1])
            for cid in sorted(
                collab_counts.keys(),
                key=lambda c: (-collab_counts[c], collab_first[c][0]),
            )
        ]
        collabs: list[tuple[str, list[dict]]] = []
        if collab_order:
            with ThreadPoolExecutor(max_workers=2) as sub:
                futs = [(cname, sub.submit(_fetch_artist_hot_songs, cid)) for cid, cname in collab_order[:2]]
                for cname, fut in futs:
                    try:
                        collabs.append((cname, fut.result()))
                    except Exception:
                        pass
        return aname, hot, collabs

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_artist = ex.submit(_load_artist_branch)
        f_pl = ex.submit(_fetch_playlist_tracks, queries[0], 2)
        try:
            aname, hot, collabs = f_artist.result()
        except Exception:
            aname, hot, collabs = "", [], []
        try:
            pl_tracks = f_pl.result()
        except Exception:
            pl_tracks = []

    for cname, csongs in collabs:
        for cs in csongs[:8]:
            _add(cs, f"合作艺人 · {cname}", priority=1)
    if aname:
        for s in hot[:12]:
            _add(s, f"同歌手热门 · {aname}", priority=2)
    for ps in pl_tracks:
        _add(ps, "同风格精选", priority=3)

    # 若主查询结果偏少，补第二组歌单查询
    if len(pool) < limit and len(queries) > 1:
        for ps in _fetch_playlist_tracks(queries[1], max_playlists=2):
            _add(ps, "同风格精选", priority=3)

    # 按来源分组轮转交错，避免全挤在同一个来源或歌手
    groups: dict[int, list[dict]] = {1: [], 2: [], 3: []}
    for it in pool:
        groups[it["_prio"]].append(it)
    interleaved: list[dict] = []
    max_len = max((len(v) for v in groups.values()), default=0)
    for idx in range(max_len):
        for p in (1, 3, 2):
            if idx < len(groups[p]):
                interleaved.append(groups[p][idx])

    if refresh > 0 and len(interleaved) > limit:
        shift = (refresh * max(4, limit // 2)) % len(interleaved)
        interleaved = interleaved[shift:] + interleaved[:shift]

    out: list[dict] = []
    art_counts: dict[str, int] = {}
    for it in interleaved:
        primary_art = re.split(r"[,&/]", it["artist_text"], maxsplit=1)[0].strip().lower()
        if primary_art and art_counts.get(primary_art, 0) >= 2:
            continue
        if primary_art:
            art_counts[primary_art] = art_counts.get(primary_art, 0) + 1
        clean_it = {k: v for k, v in it.items() if not k.startswith("_")}
        out.append(clean_it)
        if len(out) >= limit:
            break
    return out


def recommend_tracks(
    anchor: RecommendAnchor,
    *,
    mode: str = "all",
    exclude_titles: set[str] | None = None,
    exclude_paths: set[str] | None = None,
    exclude_audio: tuple[AudioProfile, ...] = (),
    limit: int = 8,
    refresh: int = 0,
    library_manager: Any | None = None,
    library_id: str | None = None,
) -> list[dict]:
    """统一推荐入口：支持 `all`（本地匹配 + 在线挖掘混排）、`online`、`local`。"""
    mode = mode if mode in ("all", "online", "local") else "all"
    limit = max(1, min(int(limit), 20))
    if mode == "local":
        return recommend_local(
            anchor, exclude_titles=exclude_titles, exclude_paths=exclude_paths, exclude_audio=exclude_audio,
            limit=limit, refresh=refresh,
            library_manager=library_manager, library_id=library_id,
        )
    if mode == "online":
        return recommend_online(
            anchor, exclude_titles=exclude_titles, limit=limit, refresh=refresh,
        )

    local_quota = min(3, max(2, limit // 3))
    local_items = recommend_local(
        anchor, exclude_titles=exclude_titles, exclude_paths=exclude_paths, exclude_audio=exclude_audio,
        limit=local_quota, refresh=refresh,
        library_manager=library_manager, library_id=library_id,
    )
    local_titles = {it["title"] for it in local_items}
    local_paths = {it["path"] for it in local_items if it.get("path")}
    local_lookup = library_manager.build_local_lookup() if library_manager is not None else None
    online_items = recommend_online(
        anchor,
        exclude_titles=(exclude_titles or set()) | local_titles,
        exclude_paths=(exclude_paths or set()) | local_paths,
        exclude_audio=exclude_audio,
        limit=max(1, limit - len(local_items)),
        refresh=refresh,
        local_lookup=local_lookup,
    )
    # 交错呈现：首推 1 首本地秒接 + 在线合作/同风格佳作交替，既能秒接又能挖新歌
    merged: list[dict] = []
    li = oi = 0
    while len(merged) < limit and (li < len(local_items) or oi < len(online_items)):
        if li < len(local_items):
            merged.append(local_items[li])
            li += 1
        for _ in range(2):
            if oi < len(online_items) and len(merged) < limit:
                merged.append(online_items[oi])
                oi += 1
    return merged[:limit]
