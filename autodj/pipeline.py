"""把一首歌的全部分析串起来,并缓存。

单独成模块是为了不在 `autodj.analyze` 里引用 `autodj.types` —— types 需要
`BeatGrid`,反过来引会成环。这一层同时是 CLI 与各个 tools 的共同入口:
分析只有一处实现,验收脚本和渲染看到的一定是同一份数据。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyloudnorm

from autodj import cache, io
from autodj.analyze import BeatGrid, analyze_beats_file, extract_transition_features
from autodj.analyze.curves import (
    BarCurves,
    compute_curves,
    curves_from_arrays,
    curves_to_arrays,
)
from autodj.analyze.stems import separate
from autodj.types import TrackAnalysis

GRID_VERSION = 1
TRACK_VERSION = 3      # 曲线、响度、音色共用;改了任何一个的算法就 +1


def _grid(path: Path) -> BeatGrid:
    hit = cache.load(path, "grid", GRID_VERSION)
    if hit is not None:
        arrays, scalars = hit
        return BeatGrid(beats=arrays["beats"], bars=arrays["bars"], **scalars)

    grid = analyze_beats_file(path)
    cache.save(path, "grid", GRID_VERSION,
               {"beats": grid.beats, "bars": grid.bars},
               {"bpm": grid.bpm, "confidence": grid.confidence, "source": grid.source})
    return grid


def _rest(path: Path, audio: np.ndarray, sr: int, grid: BeatGrid,
          meter: pyloudnorm.Meter) -> tuple[float, np.ndarray, BarCurves]:
    """响度、整曲音色、逐小节曲线。曲线依赖网格,所以拿网格指纹做 salt。"""
    salt = cache.fingerprint(grid.bars)
    hit = cache.load(path, "track", TRACK_VERSION, salt)
    if hit is not None:
        arrays, scalars = hit
        timbre = arrays.pop("timbre")
        return scalars["loudness"], timbre, curves_from_arrays(arrays)

    loudness = float(meter.integrated_loudness(audio))
    # 整曲音色。取全曲而不是「intro / outro 区域」:早期版本用能量阈值猜段落
    # 边界,实测把每首歌的 outro 都判在结束前 2~4 秒(那是淡出的尾巴),
    # intro 一半判在 0 秒 —— 拿那种窗口算出的距离是噪声。
    timbre = extract_transition_features(audio, sr, 0.0, len(audio) / sr)
    curves = compute_curves(audio, sr, grid.bars, separate(path, audio, sr))

    cache.save(path, "track", TRACK_VERSION,
               {**curves_to_arrays(curves), "timbre": timbre},
               {"loudness": loudness}, salt)
    return loudness, timbre, curves


def analyze_track(path: Path, sr: int, meter: pyloudnorm.Meter) -> TrackAnalysis:
    audio = io.load_audio(path, sr)
    grid = _grid(path)
    loudness, timbre, curves = _rest(path, audio, sr, grid, meter)
    return TrackAnalysis(
        name=path.stem, audio=audio, sr=sr, grid=grid,
        loudness=loudness, timbre=timbre, curves=curves,
    )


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
