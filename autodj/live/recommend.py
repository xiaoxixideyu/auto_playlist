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
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

import numpy as np

from autodj import cache, io
from autodj.live.lx_source import DOWNLOAD_DIR, HEADERS, _BAD_WORDS
from autodj.pipeline import _GRID_V
from autodj.preferences import clean_name, pair_rejected
from autodj.sequence import stretch_ratio, tempo_distance

ROOT = Path(__file__).resolve().parents[2]
LOCAL_LIB_DIRS = (
    ROOT / "out/melodic_trap/tracks",
    ROOT / "out/hiphop_fresh/tracks",
    ROOT / "out/hiphop_holdout/tracks",
    ROOT / "music_sum_wav",
    DOWNLOAD_DIR,
)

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


def parse_artist_title(raw_title: str) -> tuple[str, str]:
    """从 `Artist1, Artist2 - Song [12345]` 解析主艺人名与纯净歌名。"""
    s = clean_name(raw_title or "")
    s = re.sub(r"\s*\[\d+\]\s*$", "", s).strip()
    if " - " in s:
        artist_part, song_part = s.split(" - ", 1)
    elif "-" in s and not s.startswith("-"):
        artist_part, song_part = s.split("-", 1)
    else:
        return "", s
    # 取第一位主艺人用于网易云精准检索
    primary = re.split(r"[,&/×]|(?:\s+(?:feat\.?|ft\.?|with|x)\s+)", artist_part, maxsplit=1, flags=re.I)[0].strip()
    return primary, song_part.strip()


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
    limit: int = 8,
    refresh: int = 0,
    lib_dirs: tuple[Path, ...] = LOCAL_LIB_DIRS,
) -> list[dict]:
    """扫描本机曲库缓存，按真实倍速折叠 BPM 兼容度推荐可秒接曲目。"""
    ex_keys = {normalize_song_key(t) for t in (exclude_titles or set())}
    ex_songs = {_song_name_only_key(t) for t in (exclude_titles or set())} - {""}
    ex_paths = {str(Path(p).resolve()) for p in (exclude_paths or set())}

    anchor_artist, _ = parse_artist_title(anchor.title)
    anchor_artist_low = anchor_artist.lower()

    candidates: list[tuple[float, dict]] = []
    seen_keys: set[str] = set()

    for d in lib_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
                continue
            rp = str(p.resolve())
            if rp in ex_paths:
                continue
            title = clean_name(p.stem)
            k = normalize_song_key(title)
            sk = _song_name_only_key(title)
            if not k or k in seen_keys or k in ex_keys or (sk and sk in ex_songs):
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
                # 超过 ±15% 速度跨度的不主动推荐给当前曲目
                if td > float(np.log2(1.15)):
                    continue
                ratio = float(stretch_ratio(anchor.bpm, bpm))
                speed_pct = round((ratio - 1.0) * 100.0, 1)
                # 稍微偏好不同歌手以增加现场丰富度，同时优先干净录音室命名文件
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
                "reason": reason,
            }))

    candidates.sort(key=lambda x: x[0])
    ordered = [item for _, item in candidates]
    if refresh > 0 and len(ordered) > limit:
        shift = (refresh * max(3, limit // 2)) % len(ordered)
        ordered = ordered[shift:] + ordered[:shift]

    out: list[dict] = []
    art_counts: dict[str, int] = {}
    for item in ordered:
        ak = item["artist_text"].lower()
        if art_counts.get(ak, 0) >= 2:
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
) -> list[dict]:
    """基于当前歌曲艺人、合作艺人网络与 CLAP 曲风歌单，在线推荐可一键点歌的新歌。"""
    ex_keys = {normalize_song_key(t) for t in (exclude_titles or set())}
    ex_songs = {_song_name_only_key(t) for t in (exclude_titles or set())} - {""}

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
        full_title = f"{atext} - {name}" if atext else name
        k = normalize_song_key(name, atext)
        sk = _song_name_only_key(name)
        if k in seen_keys or k in ex_keys or (sk and sk in ex_songs):
            return
        if anchor.title and pair_rejected(anchor.title, full_title):
            return
        seen_ids.add(sid)
        seen_keys.add(k)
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
        collab_order: list[tuple[int, str]] = []
        seen_collabs: set[int] = {aid}
        for s in hot:
            for cid, cname in s.get("artist_ids", []):
                if cid not in seen_collabs and not _has_bad_word(cname):
                    seen_collabs.add(cid)
                    collab_order.append((cid, cname))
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
        _add(ps, f"同曲风精选 · {genre_tag}", priority=3)

    # 若主查询结果偏少，补第二组歌单查询
    if len(pool) < limit and len(queries) > 1:
        for ps in _fetch_playlist_tracks(queries[1], max_playlists=2):
            _add(ps, f"同曲风精选 · {genre_tag}", priority=3)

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
    limit: int = 8,
    refresh: int = 0,
) -> list[dict]:
    """统一推荐入口：支持 `all`（本地秒接 + 在线挖掘混排）、`online`、`local`。"""
    mode = mode if mode in ("all", "online", "local") else "all"
    limit = max(1, min(int(limit), 20))
    if mode == "local":
        return recommend_local(
            anchor, exclude_titles=exclude_titles, exclude_paths=exclude_paths,
            limit=limit, refresh=refresh,
        )
    if mode == "online":
        return recommend_online(
            anchor, exclude_titles=exclude_titles, limit=limit, refresh=refresh,
        )

    local_quota = min(3, max(2, limit // 3))
    local_items = recommend_local(
        anchor, exclude_titles=exclude_titles, exclude_paths=exclude_paths,
        limit=local_quota, refresh=refresh,
    )
    local_titles = {it["title"] for it in local_items} | {it["name"] for it in local_items}
    online_items = recommend_online(
        anchor,
        exclude_titles=(exclude_titles or set()) | local_titles,
        limit=max(1, limit - len(local_items)),
        refresh=refresh,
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
