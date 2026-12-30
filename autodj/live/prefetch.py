"""只提前解码一首。网格、分轨、曲风和队列注册始终留在原分析线程。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from autodj import io
from autodj.parallel import submit, worker_limit
from autodj.performance import count, measure


def _stamp(path: Path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _read(path, sr):
    return _stamp(path), io.load_audio(path, sr)


class AudioPrefetch:
    def __init__(self, sr):
        self.sr = sr
        self._pool = ThreadPoolExecutor(1, thread_name_prefix='dj-decode')
        self._job = None
        self._path = None

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._job = None

    def _take(self, path):
        job, self._job = self._job, None
        if job is None:
            return None
        if path != self._path:
            job.cancel()
        else:
            try:
                with measure('prefetch_wait'):
                    stamp, audio = job.result()
                if stamp == _stamp(path):
                    count('prefetch_hit')
                    return audio
            except Exception:
                # 预读失败由正常解码重试，曲目错误仍由分析线程上报。
                count('prefetch_error')
                return None
        count('prefetch_stale')
        return None

    def read(self, path: Path, following: Path | None):
        audio = self._take(path)
        if audio is None:
            audio = io.load_audio(path, self.sr)
        if following is not None and worker_limit() > 1:
            self._path = following
            try:
                self._job = submit(self._pool, _read, following, self.sr)
            except RuntimeError:
                # 工作线程无法启动时，已成功解码的当前曲目仍然有效。
                count('prefetch_error')
        return audio
