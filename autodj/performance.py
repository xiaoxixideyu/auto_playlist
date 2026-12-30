"""Scoped timings for the mixer. No file I/O or polling on the audio thread."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import re
import resource
import subprocess
import sys
import threading
import time


_active = ContextVar('mix_performance', default=None)


class Performance:
    """One bounded set of counters per live controller or benchmark process."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stages = {}
        self._counts = {}

    @contextmanager
    def collect(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    def count(self, name):
        with self._lock:
            self._counts[name] = self._counts.get(name, 0) + 1

    def record(self, name, seconds):
        with self._lock:
            row = self._stages.setdefault(name, dict(count=0, total=0., min=seconds, max=seconds))
            row['count'] += 1
            row['total'] += seconds
            row['last'] = seconds
            row['min'] = min(row['min'], seconds)
            row['max'] = max(row['max'], seconds)

    def snapshot(self):
        with self._lock:
            return {'seconds': {key: dict(row, mean=row['total']/row['count'])
                                for key, row in self._stages.items()},
                    'counts': dict(self._counts)}


@contextmanager
def measure(name):
    monitor = _active.get()
    if monitor is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        monitor.record(name, time.perf_counter() - started)


def resources(*, gpu=False):
    """Cumulative process CPU, completed children CPU, peak RSS and optional system GPU sample."""
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    data = dict(cpu_sec=own.ru_utime + own.ru_stime,
                children_cpu_sec=children.ru_utime + children.ru_stime,
                peak_rss_mib=own.ru_maxrss / (2**20 if sys.platform == 'darwin' else 1024))
    if gpu and sys.platform == 'darwin':
        try:
            sample = subprocess.run(['/usr/sbin/ioreg', '-r', '-c', 'IOAccelerator', '-d', '1', '-l'],
                                    capture_output=True, timeout=1, check=True)
            found = re.search(rb'"Device Utilization %"\s*=\s*([0-9]+)', sample.stdout)
            if found:
                data['system_gpu_percent'] = int(found[1])
        except (OSError, subprocess.SubprocessError):
            pass
    return data


def count(name):
    monitor = _active.get()
    if monitor is not None:
        monitor.count(name)
