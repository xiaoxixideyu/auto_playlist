"""只缓存连续变速器的浮点输出。增益恢复、入口补偿、时间轴与母带仍按当次输入计算。"""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
from functools import lru_cache
import hashlib
import inspect
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time

import numpy as np
import soundfile as sf

from autodj import cache, tempo
from autodj.performance import count, measure


# 每个文件为计算秒数、校验和、C 顺序 float32。形状由调用方给出，不从文件分配未知长度的数组。
_HEADER = struct.Struct('<d32s')
_NAME = re.compile(r'r3-[0-9a-f]{64}\.f32')
_RESERVE = 2 * 2**30


def _limit() -> int:
    try:
        return max(0, int(os.environ.get('AUTODJ_RENDER_CACHE_MB', '512'))) * 2**20
    except ValueError:
        return 0


@lru_cache(maxsize=4)
def _version(process, exe, stamp):
    # 检测程序被替换或升级。实际命令行参数、余量、重试、浮点读写均在 process 里。
    with exe.open('rb') as stream:
        binary = hashlib.file_digest(stream, 'sha256').digest()
    return (1, hashlib.sha256(inspect.getsource(process).encode()).digest(), binary,
            np.__version__, sf.__version__, sf.__libsndfile_version__, os.uname().machine, os.uname().release)


def _key(audio, sr, frames, mapping):
    program = shutil.which('rubberband')
    if not program:
        return None
    exe = Path(program).resolve()
    st = exe.stat()
    version = _version(tempo.process, exe, (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    # 不走分析层的四位小数指纹。波形已含人声门控、滤波、实际继承增益和回声。
    params = (version, sr, frames, audio.dtype.str, audio.shape, mapping.dtype.str, mapping.shape)
    digest = hashlib.sha256(repr(params).encode())
    digest.update(np.ascontiguousarray(mapping))
    digest.update(np.ascontiguousarray(audio))
    return digest.digest()


def _checksum(key, seconds, samples):
    digest = hashlib.sha256(key + struct.pack('<d', seconds))
    digest.update(samples)
    return digest.digest()


def _load(path, key, shape):
    size = math.prod(shape) * 4
    with path.open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != _HEADER.size + size:
            return None
        seconds, checksum = _HEADER.unpack(stream.read(_HEADER.size))
        samples = np.empty(shape, dtype=np.float32)
        if stream.readinto(samples) != size or checksum != _checksum(key, seconds, samples):
            return None
        if not math.isfinite(seconds) or seconds < 0. or not np.isfinite(samples).all():
            return None
        # 只读缓存也可复用。更新打开文件的时间，不会碰到被其他进程替换后的新文件。
        try:
            os.utime(stream.fileno())
        except OSError:
            pass
    return samples, seconds


def _make_room(target, budget):
    entries = []
    for path in target.parent.iterdir():
        if path != target and _NAME.fullmatch(path.name) and not path.is_symlink():
            st = path.stat()
            entries.append((st.st_mtime_ns, path, st.st_size))
            budget -= st.st_size
    if budget < 0:
        for _, path, size in sorted(entries):
            path.unlink()
            budget += size
            count('render_cache_evicted')
            if budget >= 0:
                break


def _store(path, key, samples, seconds, limit):
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    size = _HEADER.size + samples.nbytes
    header = _HEADER.pack(seconds, _checksum(key, seconds, samples))
    # 渲染与命中读取不拿写锁。发布、容量检查和淘汰在本机跨进程互斥。
    with (directory / '.write.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if shutil.disk_usage(directory).free < _RESERVE + size:
            count('render_cache_low_space')
            return
        stream = tempfile.NamedTemporaryFile(dir=directory, prefix='.r3-', delete=False)
        tmp = Path(stream.name)
        try:
            with stream:
                stream.write(header)
                stream.write(samples)
            _make_room(path, limit - size)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    count('render_cache_stored')


@dataclass
class StretchTiming:
    # 主体命中缓存时，实时引擎仍需预留一次未缓存的人声变速时间。
    uncached_sec: float = 0.


def _lookup(path, key, shape):
    try:
        result = _load(path, key, shape)
        if result is None:
            count('render_cache_invalid')
        return result
    except FileNotFoundError:
        return None
    except (OSError, struct.error):
        count('render_cache_error')
        return None


def stretch(audio: np.ndarray, sr: int, frames: int, mapping: np.ndarray,
            timing: StretchTiming | None = None) -> np.ndarray:
    """以一次完整 R3 调用为单位。任何缓存故障都不拦截实际变速器的异常。"""
    limit = _limit()
    shape = (frames, *audio.shape[1:])
    if frames < 1 or _HEADER.size + math.prod(shape) * 4 > limit:
        return tempo.process(audio, sr, frames, mapping)
    with measure('render_cache_lookup'):
        try:
            key = _key(audio, sr, frames, mapping)
        except (OSError, TypeError, ValueError, RuntimeError):
            key = None  # 无源码或无法确认可执行文件版本时走原路径。
        if key is not None:
            root = os.environ.get('AUTODJ_RENDER_CACHE_DIR')
            path = (Path(root) if root else cache.CACHE_DIR / 'render') / f'r3-{key.hex()}.f32'
            hit = _lookup(path, key, shape)
            if hit is not None:
                count('render_cache_hit')
                if timing is not None:
                    timing.uncached_sec = hit[1]
                return hit[0]
    if key is None:
        return tempo.process(audio, sr, frames, mapping)
    count('render_cache_miss')
    start = time.monotonic()
    samples = tempo.process(audio, sr, frames, mapping)
    seconds = time.monotonic() - start
    if samples.shape == shape and samples.dtype == np.float32 and np.isfinite(samples).all():
        with measure('render_cache_write'):
            try:
                _store(path, key, np.ascontiguousarray(samples), seconds, limit)
            except OSError:
                count('render_cache_error')
    return samples
