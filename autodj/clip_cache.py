"""按录音和实际采样区间复用原始片段测量。曲序、增益和所有批内比较仍逐次计算。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import librosa
import numpy as np
import pyloudnorm
import scipy

from autodj import cache
from autodj.analyze import extract_transition_features
from autodj.dynamics import ClipLevels
from autodj.pipeline import _algo_version

if TYPE_CHECKING:
    from autodj.clip import Clip
    from autodj.types import TrackAnalysis


@lru_cache(maxsize=1)
def _timbre_version():
    return f"{_algo_version(1, extract_transition_features)}:{librosa.__version__}"


@lru_cache(maxsize=1)
def _levels_version():
    return _algo_version(1, ClipLevels.measured, pyloudnorm.Meter, pyloudnorm.IIRfilter)


def _window_key(track: TrackAnalysis, first: int, stop: int) -> tuple:
    # 两个时间四舍五入到同一百分秒，仍可能相差数百帧。
    return (track.pcm_sha256, track.sr, first, stop, np.__version__, scipy.__version__)


def _read(path: Path | None, tag: str, version: int | str, key: tuple) -> dict:
    if path is None:
        return {}
    try:
        hit = cache.load(path, tag, version, repr(key))
    except OSError:
        return {}
    return hit[0] if hit is not None else {}


def _write(path: Path | None, tag: str, version: int | str, key: tuple, **arrays) -> None:
    if path is not None:
        try:
            cache.save(path, tag, version, arrays, salt=repr(key))
        except OSError:
            pass  # 缓存不可写时继续使用刚算出的结果。


_TIMBRE_CACHE: dict[tuple, np.ndarray] = {}


def clip_timbre(track: TrackAnalysis, clip: Clip) -> np.ndarray:
    end = min(clip.end, len(track.audio) / track.sr)
    key = _window_key(track, int(clip.start * track.sr), int(end * track.sr))
    if key in _TIMBRE_CACHE:
        return _TIMBRE_CACHE[key]
    path = getattr(track, 'source_path', None)
    version = _timbre_version()
    hit = _read(path, 'clip_timbre', version, key)
    vec = hit.get('timbre')
    if vec is None or vec.shape != (13,) or vec.dtype != np.float64 or not np.isfinite(vec).all():
        vec = extract_transition_features(track.audio, track.sr, clip.start, end)
        if not np.isfinite(vec).all():
            return vec
        _write(path, 'clip_timbre', version, key, timbre=vec)
    if len(_TIMBRE_CACHE) >= 2048:
        _TIMBRE_CACHE.clear()
    _TIMBRE_CACHE[key] = vec
    return vec


def _valid_levels(hit: dict, blocks: int) -> bool:
    if hit.keys() != {'momentary', 'power', 'lufs'}:
        return False
    if any(arr.dtype != np.float64 for arr in hit.values()):
        return False
    power, momentary, lufs = hit['power'], hit['momentary'], hit['lufs']
    # 静音段的瞬时响度可以是负无穷。功率和整段 LUFS 必须有限。
    return (lufs.shape == () and np.isfinite(lufs)
            and power.shape == (blocks,) and np.isfinite(power).all() and (power >= 0).all()
            and momentary.ndim == 1 and momentary.size > 0 and (momentary < np.inf).all())


def clip_levels(track: TrackAnalysis, clip: Clip, first: int, stop: int,
                meter: pyloudnorm.Meter) -> tuple[float, ClipLevels | None]:
    """LUFS、400ms 响度和 100ms 功率必须一起恢复，后两项用于选点。"""
    sr = track.sr
    seg = track.audio[first:stop]
    path = getattr(track, 'source_path', None)
    if path is not None and type(meter) is pyloudnorm.Meter and getattr(track, 'pcm_sha256', None):
        key = (*_window_key(track, first, stop), meter.rate, meter.filter_class,
               meter.block_size, meter.overlap)
        version = _levels_version()
        hit = _read(path, 'clip_levels', version, key)
        if _valid_levels(hit, len(seg) // (sr // 10)):
            lufs = float(hit['lufs'])
            return lufs, ClipLevels(clip.start, clip.end, hit['momentary'], hit['power'], lufs)
    else:
        path = None
    lufs = float(meter.integrated_loudness(seg))
    levels = ClipLevels.measured(seg, sr, clip.start, clip.end, meter, lufs)
    if path is not None and levels is not None:
        _write(path, 'clip_levels', version, key, momentary=levels.momentary,
               power=levels.power, lufs=levels.lufs)
    return lufs, levels
