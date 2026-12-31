"""实时智能 DJ 台本地 Web/WebSocket 服务与 CLI 入口（FastAPI）。

运行方式：
  .venv/bin/python -m autodj.live.server --port 8765

状态管理、异步分析与交接调度逻辑已拆至 `autodj/live/controller.py`；
本模块只保留 HTTP/WebSocket 路由、请求体定义与进程生命周期守护。
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import sys
import threading

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictBool
import uvicorn

from autodj import io
from autodj.performance import resources
from autodj.live.autopilot import AUTOPILOT_MODES
from autodj.live.controller import LiveDJController
from autodj.live.library import pick_folder_dialog

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = ROOT / ".cache/live_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class PathsBody(BaseModel):
    paths: list[str]


class FolderBody(BaseModel):
    folder: str


class VolumeBody(BaseModel):
    gain: float


class FeedbackBody(BaseModel):
    from_track: str
    to_track: str
    liked: bool


class VibeBody(BaseModel):
    mode: str


class LxAddBody(BaseModel):
    id: str
    name: str
    artist: str = ""


class AddLibraryBody(BaseModel):
    path: str
    name: str | None = None
    recursive: bool = True
    use_for_recommend: bool = True


class UpdateLibraryBody(BaseModel):
    name: str | None = None
    recursive: bool | None = None
    use_for_recommend: bool | None = None


class SmartPlayBody(BaseModel):
    count: int = 10
    genre: str | None = None


class IndexerBody(BaseModel):
    paused: bool


class AutoFillBody(BaseModel):
    enabled: bool | None = None
    mode: str | None = None


class LanguageFilterBody(BaseModel):
    exclude_chinese: StrictBool


def create_app(controller: LiveDJController | None = None) -> FastAPI:
    ctrl = controller or LiveDJController()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        ctrl.close()

    app = FastAPI(title="Elision Live Console", lifespan=lifespan)
    app.state.controller = ctrl

    @app.middleware("http")
    async def no_cache_static(request: Request, call_next):
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            resp.headers["Pragma"] = "no-cache"
        return resp

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _asset_version(name: str) -> str:
        p = STATIC_DIR / name
        if not p.is_file():
            return "0"
        return hashlib.sha1(p.read_bytes()).hexdigest()[:10]

    @app.get("/", response_class=HTMLResponse)
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            return HTMLResponse("<h1>Elision Live Console</h1>")
        html = idx.read_text(encoding="utf-8")
        # 注入静态资源内容指纹，彻底杜绝 WKWebView / 浏览器缓存旧版 CSS/JS 导致页面错乱
        html = html.replace("/static/style.css", f"/static/style.css?v={_asset_version('style.css')}")
        html = html.replace("/static/app.js", f"/static/app.js?v={_asset_version('app.js')}")
        return HTMLResponse(html)

    @app.get("/favicon.png")
    def favicon():
        icon = ROOT / "desktop" / "assets" / "AppIcon.png"
        if not icon.is_file():
            raise HTTPException(status_code=404, detail="icon not found")
        return FileResponse(icon, media_type="image/png")

    @app.get("/api/state")
    def get_state():
        return ctrl.state_snapshot()

    @app.get("/api/performance")
    def get_performance(gpu: bool = False):
        tel = ctrl.audio.telemetry
        buffered = max(0, tel.get('total_samples', 0) - tel.get('sample', 0))
        return {**ctrl.performance.snapshot(), 'buffered_sec': buffered / ctrl.sr,
                'backend': tel.get('backend'), 'resources': resources(gpu=gpu)}

    @app.get("/api/critic")
    def get_critic_status():
        return ctrl.critic.status()

    @app.post("/api/critic/retrain")
    def retrain_critic():
        st = ctrl.critic.fit_from_feedback_file(save=True)
        ctrl._log(f"🧠 AI 衔接裁判已更新（{st['trained_samples']} 条反馈，CV AUC={st.get('cv_auc') or '—'}）")
        return st

    @app.get("/api/presets")
    def get_presets():
        """兼容旧客户端：返回当前在线的本地曲库目录摘要。"""
        return [
            {
                "id": lib["id"],
                "label": lib["name"],
                "folder": lib["path"],
                "count": lib["count"],
            }
            for lib in ctrl.library.list_libraries()
            if lib["online"] and lib["count"] > 0
        ]

    # ── 个人曲库与后台索引 ────────────────────────────────────────────────────

    @app.get("/api/libraries")
    def list_libraries():
        return {
            "libraries": ctrl.library.list_libraries(),
            "indexer": ctrl.library.indexer_status(force=True),
        }

    @app.post("/api/libraries/pick_folder")
    def pick_folder():
        try:
            chosen = pick_folder_dialog("选择本地音乐文件夹")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"path": chosen, "canceled": chosen is None}

    @app.post("/api/libraries")
    def add_library(body: AddLibraryBody):
        try:
            summary = ctrl.library.add_library(
                body.path,
                name=body.name,
                recursive=body.recursive,
                use_for_recommend=body.use_for_recommend,
            )
            ctrl._log(f"已挂载本地曲库「{summary['name']}」（共 {summary['count']} 首，后台空闲时自动建立索引）")
            return summary
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.patch("/api/libraries/{lib_id}")
    def update_library(lib_id: str, body: UpdateLibraryBody):
        try:
            return ctrl.library.update_library(
                lib_id,
                name=body.name,
                recursive=body.recursive,
                use_for_recommend=body.use_for_recommend,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.delete("/api/libraries/{lib_id}")
    def delete_library(lib_id: str):
        try:
            ok = ctrl.library.remove_library(lib_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not ok:
            raise HTTPException(status_code=404, detail="曲库不存在")
        ctrl._log("已移除一个本地曲库目录")
        return {"ok": True}

    @app.post("/api/libraries/{lib_id}/rescan")
    def rescan_library(lib_id: str):
        try:
            res = ctrl.library.scan_library(lib_id)
            return {"scan": res, "library": ctrl.library.library_summary(lib_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/libraries/{lib_id}/play_smart")
    def play_smart(lib_id: str, body: SmartPlayBody):
        try:
            return ctrl.play_smart_from_library(lib_id, count=body.count, genre=body.genre)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/libraries/{lib_id}/play_all")
    def play_all_from_library(lib_id: str):
        try:
            paths = ctrl.library.list_library_paths(lib_id)
            return {"enqueued": ctrl.enqueue_paths(paths)}
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/libraries/indexer")
    def toggle_indexer(body: IndexerBody):
        status = ctrl.library.set_indexer_paused(body.paused)
        ctrl._log("后台曲库索引已暂停" if body.paused else "后台曲库索引已恢复（仅在播放队列空闲时运行）")
        return status

    # ── 自动续歌与歌曲入队 ────────────────────────────────────────────────────

    @app.post("/api/language_filter")
    def language_filter(body: LanguageFilterBody):
        try:
            ctrl.set_exclude_chinese(body.exclude_chinese)
        except OSError as exc:
            raise HTTPException(status_code=500, detail="无法保存语种设置") from exc
        return {"exclude_chinese": ctrl.exclude_chinese}

    @app.post("/api/auto_fill")
    def toggle_auto_fill(body: AutoFillBody):
        if body.mode is not None:
            mode = body.mode.strip().lower()
            if mode not in AUTOPILOT_MODES:
                raise HTTPException(status_code=400, detail=f"不支持的续歌模式: {body.mode}")
        elif body.enabled is not None:
            mode = "hybrid" if body.enabled else "off"
        else:
            mode = "off" if ctrl.auto_fill else "hybrid"
        ctrl.auto_fill_mode = mode
        if mode != "off":
            ctrl.notify_queue_context_changed()
        else:
            ctrl._last_autofill_ts = 0.0
        labels = {
            "off": "已关闭自动续歌",
            "local": "📂 已开启自动续歌（仅本地）：优先从本地曲库挑最搭曲目",
            "hybrid": "✨ 已开启自动续歌（智能混排）：本地稳盘 + 穿插在线同风格新歌并做声学安检",
            "online": "🌐 已开启自动续歌（纯在线电台）：持续在线挖同风格新歌，音源受限时自动本地垫场",
        }
        ctrl._log(labels[mode])
        return {"ok": True, "auto_fill": ctrl.auto_fill, "auto_fill_mode": ctrl.auto_fill_mode}

    @app.post("/api/inspect_drop")
    def inspect_drop(body: PathsBody):
        """检查原生拖入的磁盘路径，识别是否包含较大音乐目录以便引导挂载为曲库。"""
        dirs = []
        file_count = 0
        for raw in body.paths:
            p = Path(raw)
            if p.is_dir():
                cnt = sum(
                    1 for f in p.rglob("*")
                    if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in io.AUDIO_SUFFIXES
                )
                dirs.append({"path": str(p.resolve()), "name": p.resolve().name, "count": cnt})
            elif p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES:
                file_count += 1
        return {"dirs": dirs, "file_count": file_count}

    @app.post("/api/upload")
    async def upload_tracks(files: list[UploadFile] = File(...)):
        saved: list[Path] = []
        for f in files:
            name = Path(f.filename or "track.mp3").name
            dst = UPLOAD_DIR / name
            dst.write_bytes(await f.read())
            saved.append(dst)
        return {"enqueued": await asyncio.to_thread(ctrl.enqueue_paths, saved)}

    @app.post("/api/enqueue_paths")
    def enqueue_paths(body: PathsBody):
        return {"enqueued": ctrl.enqueue_paths([Path(p) for p in body.paths])}

    @app.post("/api/enqueue_folder")
    def enqueue_folder(body: FolderBody):
        folder = Path(body.folder)
        if not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"目录不存在: {folder}")
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES)
        return {"enqueued": ctrl.enqueue_paths(paths)}

    @app.post("/api/enqueue_any")
    def enqueue_any(body: PathsBody):
        """支持原生桌面端把任意文件或整个文件夹直接从 Finder 拖进窗口（零拷贝直读）。"""
        collected: list[Path] = []
        for raw in body.paths:
            p = Path(raw)
            if p.is_dir():
                collected.extend(
                    sorted(
                        f for f in p.rglob("*")
                        if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in io.AUDIO_SUFFIXES
                    )
                )
            elif p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES:
                collected.append(p)
        return {"enqueued": ctrl.enqueue_paths(collected)}

    # ── 播放控制、队列管理、反馈与在线推荐 ────────────────────────────────────

    @app.post("/api/play")
    def play():
        ctrl._user_paused = False
        return {"ok": ctrl.audio.play()}

    @app.post("/api/pause")
    def pause():
        ctrl._user_paused = True
        return {"ok": ctrl.audio.pause()}

    @app.post("/api/volume")
    def set_volume(body: VolumeBody):
        return {"ok": ctrl.audio.set_volume(body.gain)}

    @app.post("/api/mix_now")
    def mix_now():
        try:
            return ctrl.mix_now()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/parked/{item_id}/force")
    def force_enqueue(item_id: str):
        if not ctrl.force_enqueue_parked(item_id):
            raise HTTPException(status_code=404, detail="待定曲目不存在")
        ctrl._log("已手动将待定区曲目加入队列并重新排歌")
        return {"ok": True}

    @app.delete("/api/queue/{item_id}")
    def remove_item(item_id: str):
        if not ctrl.remove_queue_item(item_id):
            raise HTTPException(status_code=404, detail="曲目不在可移除队列中")
        return {"ok": True}

    @app.post("/api/queue/{item_id}/top")
    def pin_next_item(item_id: str):
        if not ctrl.pin_next_item(item_id):
            raise HTTPException(status_code=404, detail="曲目不在待播队列中")
        ctrl._log("已置顶下一首待播曲目")
        return {"ok": True}

    @app.post("/api/queue/clear")
    def clear_queue():
        with ctrl._lock:
            cleared = ctrl.queue.clear_upcoming()
        if cleared:
            ctrl._log(f"已清空待播队列（共移除 {cleared} 首）")
        return {"ok": True, "cleared": cleared}

    @app.post("/api/feedback")
    def feedback(body: FeedbackBody):
        ctrl.record_feedback(body.from_track, body.to_track, body.liked)
        return {"ok": True}

    @app.post("/api/vibe")
    def set_vibe(body: VibeBody):
        try:
            mode = ctrl.set_vibe_mode(body.mode)
            labels = {"auto": "智能波浪", "peak": "炸场 Peak", "chill": "氛围 Chill", "warmup": "热身 Warmup"}
            ctrl._log(f"情绪模式已切换为：{labels.get(mode, mode)}，待播队列已自动重排")
            return {"ok": True, "vibe_mode": mode}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/recommendations")
    def get_recommendations(
        mode: str = "all",
        limit: int = 8,
        refresh: int = 0,
        library_id: str | None = None,
    ):
        try:
            return ctrl.recommendations(
                mode=mode,
                limit=limit,
                refresh=refresh,
                library_id=library_id or None,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"推荐生成失败: {exc}")

    @app.get("/api/search")
    def unified_search(q: str, limit: int = 10):
        try:
            return {"items": ctrl.search_unified(q, limit=max(1, min(int(limit), 20)))}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"搜索失败: {exc}")

    @app.get("/api/lx/search")
    def lx_search(q: str):
        try:
            return {"items": ctrl.search_online(q, limit=8)}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"搜索失败: {exc}")

    @app.post("/api/lx/add")
    def lx_add(body: LxAddBody):
        try:
            ctrl.enqueue_lx_async(body.id, body.name, body.artist)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                snap = await asyncio.to_thread(ctrl.state_snapshot)
                await ws.send_json(snap)
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            return

    return app


def _start_stdin_eof_watchdog(ctrl: LiveDJController) -> None:
    """父进程（桌面应用外壳）退出或崩溃导致 stdin 管道关闭时，立刻停音并退出，避免孤儿进程继续放歌。"""

    def _watch() -> None:
        try:
            while True:
                chunk = sys.stdin.buffer.read(1)
                if not chunk:
                    break
        except Exception:
            pass
        try:
            ctrl.close()
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=_watch, daemon=True, name="dj-parent-watchdog").start()


def main(argv: list[str] | None = None) -> int:
    import webbrowser

    ap = argparse.ArgumentParser(description="Elision 实时智能 DJ 台服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="启动后自动在默认浏览器打开 DJ 台界面")
    ap.add_argument(
        "--exit-on-stdin-eof",
        action="store_true",
        help="当父进程关闭 stdin 管道时自动清理音频引擎并退出（供桌面外壳使用）",
    )
    args = ap.parse_args(argv)
    if args.open:
        url = f"http://{args.host}:{args.port}"
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    ctrl = LiveDJController()
    if args.exit_on_stdin_eof:
        _start_stdin_eof_watchdog(ctrl)
    app = create_app(ctrl)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
