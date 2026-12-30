"""限制同时驻留的渲染任务数，跨线程保留本次渲染的计时和配置。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
import subprocess
import sys


def _memory_limit() -> int:
    try:
        if sys.platform == 'darwin':
            # macOS 把空闲页用于文件缓存，直接按可用页数会误判。压力警告时最多双路，严重时串行。
            level = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'],
                                            stderr=subprocess.DEVNULL, timeout=1)
            if int(level) != 1:
                return 2 if int(level) == 2 else 1
            return 3 if os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') >= 12 * 2**30 else 2
        available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        return max(1, (available - 512 * 2**20) // (512 * 2**20))
    except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
        return 2


def worker_limit() -> int:
    try:
        limit = int(os.getenv('AUTODJ_WORKERS', '3'))
    except ValueError:
        limit = 1
    limit = min(limit, 3, (os.cpu_count() or 1) // 2)
    return min(limit, _memory_limit()) if limit > 1 else 1


def submit(pool: ThreadPoolExecutor, fn, /, *args, **kwargs):
    return pool.submit(copy_context().run, fn, *args, **kwargs)


def together(left, right, *, enabled):
    """仅在两侧都有完整的独立输入时并发，等待两侧结束后才交给合成。"""
    if not enabled:
        return left(), right()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='dj-side') as pool:
        job = submit(pool, right)
        return left(), job.result()
