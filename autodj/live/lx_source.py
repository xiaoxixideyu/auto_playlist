"""洛雪音源 (pdone/lx-music-source：星海音乐源 + GDStudio 网易云线路) 实时搜歌与 320k 下载入队。

供智能 DJ 台在线点歌使用：
  - 搜索走网易云公开搜索接口，零消耗音源限流配额，自动过滤 slowed/reverb/cover/live；
  - 下载优先走星海音乐源（公开明文 320k/128k 网易云线路），失败时自动回退 GDStudio 线路
    + 429 自动退避 + ffprobe 完整立体声音轨校验；
  - 已下载曲目按网易云 ID 缓存至 `.cache/lx_downloads/`，重复点歌秒级命中。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD_DIR = ROOT / ".cache/lx_downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

XINGHAI_BASE = os.environ.get("AUTODJ_XINGHAI_API_BASE", "https://yy.kxwa.top/lx/api/")
GD_BASE = os.environ.get("AUTODJ_LX_API_BASE", "https://music-api.gdstudio.xyz/api.php")
GD_EXTRA = "use_xbridge3=true&loader_name=forest&need_sec_link=1&sec_link_scene=im&theme=light"
HEADERS = {"User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36"}
_BAD_WORDS = (
    "slowed", "reverb", "sped up", "nightcore", "cover", "instrumental",
    "karaoke", "live", "8d", "dj版", "clean", "edited", "伴奏", "翻唱",
)


def _safe_filename(text: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", text).strip()
    return re.sub(r"\s+", " ", cleaned)[:90] or "track"


def search_tracks(query: str, limit: int = 10) -> list[dict]:
    """实时搜索热门录音室版本曲目，返回轻量元数据列表。"""
    q = query.strip()
    if not q:
        return []
    url = (
        "https://music.163.com/api/search/get/web?type=1&offset=0"
        f"&limit={min(max(limit * 2, 10), 25)}&s={urllib.parse.quote(q)}"
    )
    req = urllib.request.Request(url, headers={**HEADERS, "Referer": "https://music.163.com/"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    songs = (data.get("result") or {}).get("songs") or []
    out: list[dict] = []
    for s in songs:
        name = str(s.get("name", "")).strip()
        if not name or any(bw in name.lower() for bw in _BAD_WORDS):
            continue
        artists = [str(a.get("name", "")).strip() for a in s.get("artists", []) if a.get("name")]
        dur_ms = int(s.get("duration") or 0)
        if 0 < dur_ms < 95_000:
            continue
        out.append({
            "id": str(s["id"]),
            "name": name,
            "artists": artists,
            "artist_text": ", ".join(artists[:3]),
            "album": str((s.get("album") or {}).get("name", "")),
            "duration_sec": round(dur_ms / 1000.0, 1) if dur_ms else None,
        })
        if len(out) >= limit:
            break
    return out


def _http_json(url: str, timeout: int = 15, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt + 1 < retries:
                time.sleep(4 * (attempt + 1))
                continue
            if exc.code in (502, 503, 504, 521, 522, 524):
                raise RuntimeError(
                    f"上游音源服务不可用（HTTP {exc.code}，源站宕机或暂时无法访问），"
                    "可稍后重试、直接拖入本地音频，或通过环境变量 AUTODJ_LX_API_BASE 指定自建兼容音源地址"
                ) from exc
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"上游音源拒绝访问（HTTP {exc.code}，接口需要鉴权或已关闭公开访问）"
                ) from exc
            raise
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接上游音源服务（{exc.reason}）") from exc
    raise RuntimeError("音源请求失败")


def _iter_audio_urls(track_id: str, errors: list[str]):
    """按优先级惰性解析明文音频直链：星海音乐源（320k/128k）→ GDStudio（320k/192k）。"""
    tid = urllib.parse.quote(str(track_id))

    def _xinghai():
        for q in ("320k", "128k"):
            u_url = f"{XINGHAI_BASE}?source=netease&songmid={tid}&quality={q}"
            try:
                info = _http_json(u_url)
            except Exception as exc:
                errors.append(f"星海({q}): {exc}")
                return
            audio_url = str(info.get("url") or "")
            if (
                int(info.get("code") or 0) == 200
                and audio_url.startswith("http")
                and not info.get("encrypted")
                and not info.get("ekey")
            ):
                yield f"xinghai-{q}", audio_url

    def _gdstudio():
        for br in (320, 192):
            u_url = f"{GD_BASE}?{GD_EXTRA}&types=url&source=netease&id={tid}&br={br}"
            try:
                info = _http_json(u_url)
            except Exception as exc:
                errors.append(f"GDStudio({br}k): {exc}")
                return
            audio_url = str(info.get("url") or "")
            if audio_url.startswith("http"):
                yield f"gd-{br}k", audio_url

    providers = (_gdstudio, _xinghai) if os.environ.get("AUTODJ_LX_API_BASE") else (_xinghai, _gdstudio)
    for provider in providers:
        yield from provider()


def download_track(track_id: str, title: str, artist: str = "") -> Path:
    """下载指定网易云 ID 的完整立体声 MP3 至缓存目录并做 ffprobe 校验。"""
    label = _safe_filename(f"{artist} - {title}" if artist else title)
    dst = DOWNLOAD_DIR / f"{label} [{track_id}].mp3"
    if dst.exists() and dst.stat().st_size > 1_500_000:
        return dst

    tmp = dst.with_name(f"{dst.stem}.{threading.get_ident()}.part")
    errors: list[str] = []
    for src_name, audio_url in _iter_audio_urls(track_id, errors):
        try:
            req = urllib.request.Request(audio_url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=45) as resp:
                tmp.write_bytes(resp.read())
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            errors.append(f"{src_name} 下载失败: {exc}")
            continue
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=channels,sample_rate", "-of", "json", str(tmp)],
            capture_output=True, text=True,
        )
        if pr.returncode != 0:
            tmp.unlink(missing_ok=True)
            continue
        meta = json.loads(pr.stdout)
        dur = float((meta.get("format") or {}).get("duration") or 0.0)
        ch = int(((meta.get("streams") or [{}])[0]).get("channels") or 0)
        if dur >= 95.0 and ch >= 2:
            tmp.replace(dst)
            return dst
        tmp.unlink(missing_ok=True)
    if errors:
        raise RuntimeError(f"未能获取完整音源（{label}）：" + "；".join(errors))
    raise RuntimeError(f"未能获取完整音源（可能是 VIP/版权受限或仅试听片段）：{label}")
