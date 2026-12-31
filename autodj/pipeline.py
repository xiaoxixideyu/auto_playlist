"""把一首歌的全部分析串起来,并缓存。

单独成模块是为了不在 `autodj.analyze` 里引用 `autodj.types` —— types 需要
`BeatGrid`,反过来引会成环。这一层同时是 CLI 与各个 tools 的共同入口:
分析只有一处实现,验收脚本和渲染看到的一定是同一份数据。
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np
import pyloudnorm

from autodj.performance import measure
from autodj.parallel import together, worker_limit
from autodj import cache, io
from autodj.analyze import BeatGrid, analyze_beats_file, extract_transition_features
from autodj.analyze.curves import (
    BarCurves,
    compute_curves,
    curves_from_arrays,
    curves_to_arrays,
)
from autodj.analyze.stems import has_stems, separate
from autodj.analyze.harmony import bar_chroma
from autodj.analyze.rhythm import rhythm_levels
from autodj.types import TrackAnalysis

GRID_VERSION = 1
TRACK_VERSION = 3      # 曲线、响度、音色共用;改了任何一个的算法就 +1


def _algo_version(base: int, *funcs) -> int | str:
    """把版本号和算法函数的源码 hash 拼起来,改了算法就自动失效缓存。

    AGENTS 反复提醒「改了算法要 +TRACK_VERSION」,手工 bump 容易忘 —— 改了
    `compute_curves` 忘了 +1 就用旧缓存,调试时被旧结果带偏(项目里踩过)。
    这里把关键算法函数的源码 hash 进版本号,源码一改 hash 就变,旧缓存自动失效。

    `inspect.getsource` 在 REPL / 编译过的环境里可能失败,这时退回纯版本号
    —— 宁可不自动失效,也不要把渲染堵死。
    """
    try:
        import hashlib
        h = hashlib.sha1()
        for f in funcs:
            h.update(inspect.getsource(f).encode())
        return f"{base}:{h.hexdigest()[:8]}"
    except Exception:
        return base


# 把算法函数钉在这里:grid 端只看 beat 分析,track 端要看曲线 + 音色 + 分离。
# 改了这些函数的实现,_grid / _rest 的缓存自动失效,不必手动 +1。
_GRID_V = _algo_version(GRID_VERSION, analyze_beats_file)
_TRACK_V = _algo_version(TRACK_VERSION, compute_curves, extract_transition_features,
                         separate, rhythm_levels, bar_chroma)


def _cached_grid(path: Path) -> BeatGrid | None:
    hit = cache.load(path, "grid", _GRID_V)
    if hit is None:
        return None
    arrays, scalars = hit
    try:
        return BeatGrid(beats=arrays["beats"], bars=arrays["bars"], **scalars)
    except (KeyError, TypeError):  # 能打开但缺字段的缓存也按未命中处理。
        return None


def _grid(path: Path) -> BeatGrid:
    grid = _cached_grid(path)
    if grid is not None:
        return grid

    with measure('beat_this'):
        grid = analyze_beats_file(path)
    cache.save(path, "grid", _GRID_V,
               {"beats": grid.beats, "bars": grid.bars},
               {"bpm": grid.bpm, "confidence": grid.confidence, "source": grid.source})
    return grid


def _cached_rest(path: Path, salt: str) -> tuple[float, np.ndarray, BarCurves] | None:
    hit = cache.load(path, "track", _TRACK_V, salt)
    if hit is None:
        return None
    arrays, scalars = hit
    try:
        return scalars["loudness"], arrays["timbre"], curves_from_arrays(arrays)
    except (KeyError, TypeError):
        return None


def _rest(path: Path, audio: np.ndarray, sr: int, grid: BeatGrid,
          meter: pyloudnorm.Meter) -> tuple[float, np.ndarray, BarCurves]:
    """响度、整曲音色、逐小节曲线。曲线依赖网格,所以拿网格指纹做 salt。"""
    salt = cache.fingerprint(grid.bars)
    hit = _cached_rest(path, salt)
    if hit is not None:
        return hit

    # 两边只读同一份 PCM。模型仍由原线程串行调用，逐小节曲线等分轨就绪再算。
    def measure_mix():
        with measure('mix_features'):
            loudness = float(meter.integrated_loudness(audio))
            timbre = extract_transition_features(audio, sr, 0.0, len(audio) / sr)
        return loudness, timbre

    if not has_stems(path) and worker_limit() > 1:
        parts, (loudness, timbre) = together(lambda: separate(path, audio, sr), measure_mix, enabled=True)
    else:
        loudness, timbre = measure_mix()
        parts = separate(path, audio, sr)
    curves = compute_curves(audio, sr, grid.bars, parts)

    cache.save(path, "track", _TRACK_V,
               {**curves_to_arrays(curves), "timbre": timbre},
               {"loudness": loudness}, salt)
    return loudness, timbre, curves


def _track(path, audio, sr, grid, features) -> TrackAnalysis:
    loudness, timbre, curves = features
    return TrackAnalysis(
        name=path.stem, audio=audio, sr=sr, grid=grid,
        loudness=loudness, timbre=timbre, curves=curves, source_path=path,
    )


def cached_track(path: Path, sr: int, audio: np.ndarray) -> TrackAnalysis | None:
    """预分析只读当前版本的缓存，缺任何一项都留给正式分析，不启动模型。"""
    grid = _cached_grid(path)
    if grid is None:
        return None
    features = _cached_rest(path, cache.fingerprint(grid.bars))
    return _track(path, audio, sr, grid, features) if features is not None else None


@measure('analyze_track')
def analyze_track(path: Path, sr: int, meter: pyloudnorm.Meter, *,
                  audio: np.ndarray | None = None) -> TrackAnalysis:
    if audio is None:
        audio = io.load_audio(path, sr)
    grid = _grid(path)
    return _track(path, audio, sr, grid, _rest(path, audio, sr, grid, meter))


@measure('analyze_all')
def analyze_all(paths: list[Path], sr: int, verbose: bool = True) -> list[TrackAnalysis]:
    meter = pyloudnorm.Meter(sr)
    out = []
    for n, path in enumerate(paths, 1):
        if verbose:
            print(f"[{n}/{len(paths)}] {path.stem[24:70]}", end="", flush=True)
        t0 = time.time()
        a = analyze_track(path, sr, meter)
        out.append(a)
        if verbose:
            c = a.curves
            print(f"  {a.grid.bpm:6.1f} BPM {len(a.grid.bars):3}小节 "
                  f"conf={a.grid.confidence:.2f} {a.loudness:6.1f} LUFS "
                  f"vocal {c.vocal.min():.2f}~{c.vocal.max():.2f} "
                  f"({time.time() - t0:.1f}s)")
    return out
