"""只预分析队首一首。模型调用、语种复核和队列注册始终留在原分析线程。"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autodj import io, pipeline
from autodj.parallel import submit, worker_limit
from autodj.performance import count, measure
from autodj.types import TrackAnalysis


def _stamp(path: Path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@dataclass(frozen=True)
class Decoded:
    audio: np.ndarray
    track: TrackAnalysis | None = None


def _read(path, sr):
    stamp = _stamp(path)
    audio = io.load_audio(path, sr)
    with measure('preanalyze'):
        track = pipeline.cached_track(path, sr, audio)
        if track is not None:
            # 在这份 TrackAnalysis 上预热录音指纹，文件变化时和 PCM 一起作废。
            _ = track.pcm_sha256
    return stamp, Decoded(audio, track)


class AudioPrefetch:
    def __init__(self, sr):
        self.sr = sr
        # 前一个任务被分析线程取走时才允许提交下一首，最多当前曲和下一首同时解码。
        self._pool = ThreadPoolExecutor(2, thread_name_prefix='dj-decode')
        self._job = None
        self._path = None

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._job = None

    def prime(self, path: Path | None):
        if path is None or self._job is not None or worker_limit() < 2:
            return
        try:
            self._job = submit(self._pool, _read, path, self.sr)
            self._path = path
        except RuntimeError:
            count('prefetch_error')

    def read(self, path: Path, following: Callable[[], Path | None] | None = None) -> Decoded:
        """只由分析线程调用。到提交预读时再查询队首，解码期间可能插歌或开始交接。"""
        job = self._job
        if job is None:
            audio = io.load_audio(path, self.sr)
            if following is not None:
                self.prime(following())
            return Decoded(audio)

        next_path = following() if following is not None else None
        if path != self._path:
            # 手动插入一首时，原预读若仍排在下一位就保留。否则丢弃，不等待或追加任务。
            if next_path != self._path:
                job.cancel()
                self._job = None
                count('prefetch_stale')
            return Decoded(io.load_audio(path, self.sr))

        self._job = None
        self.prime(next_path)
        try:
            with measure('prefetch_wait'):
                stamp, decoded = job.result()
            if stamp == _stamp(path):
                count('prefetch_hit')
                if decoded.track is not None:
                    count('preanalyze_cached')
                return decoded
            count('prefetch_stale')
        except Exception:
            # 预读失败由正常解码重试，曲目错误仍由分析线程上报。
            count('prefetch_error')
        return Decoded(io.load_audio(path, self.sr))
