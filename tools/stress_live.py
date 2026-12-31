"""在本地录音上重复调度，跳过空等时间。Rust 收到全部 PCM，但不打开声卡。"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import cache
from autodj.analyze import stems
from autodj.live.audio_bridge import RustAudioBridge, SoftClockBridge
from autodj.live.controller import LiveDJController, _phrases_ready, handoff_lock_at
from autodj.live.library import LibraryManager
from autodj.performance import resources


def wait_for(condition, timeout, message):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError(message)
        time.sleep(.005)


class MonitoredClock(SoftClockBridge):
    """模拟时钟计入分析、渲染和传输耗时。每次发送都等 Rust 确认播放头和长度。"""
    def __init__(self, engine):
        super().__init__(engine.sr)
        self.engine = engine
        self.writes = 0

    def splice(self, at_sample, pcm):
        state = self.telemetry
        if not len(pcm) or not np.isfinite(pcm).all():
            raise ValueError('音频为空或包含非有限值')
        if self.writes and not state['sample'] <= at_sample <= state['total_samples']:
            raise ValueError(f'替换点越过播放头或已有音频末尾 {at_sample} {state}')
        if not (self.engine.seek(state['sample']) and self.engine.splice(at_sample, pcm)
                and self.engine.play()):
            raise RuntimeError('Rust IPC 发送失败')
        expected = at_sample + len(pcm)

        def received():
            tel = self.engine.telemetry
            return tel['playing'] and tel['sample'] == state['sample'] and tel['total_samples'] == expected

        wait_for(received, 5., 'Rust 没有确认替换结果')
        if self.writes and self.telemetry['sample'] >= at_sample:
            raise RuntimeError('PCM 送达时已错过交接点')
        self.writes += 1
        return super().splice(at_sample, pcm)


def run(ctrl, paths, hours):
    audio, q = ctrl.audio, ctrl.queue
    sr, start = ctrl.sr, time.monotonic()

    def add(index):
        path, sha = paths[index % len(paths)]
        if not stems.has_stems(path):
            raise ValueError(f'缺少分轨缓存，请先运行 benchmark_mix.py --live 准备录音 {path.name}')
        if not ctrl.enqueue_paths([path]):
            raise ValueError(f'第 {index + 1} 首未入队')
        with ctrl._analyze_cond:
            if not ctrl._analyze_cond.wait_for(lambda: not ctrl._is_analysis_busy(), timeout=300.):
                raise TimeoutError('入队超时')
        item = q.upcoming[0] if q.upcoming else q.playing
        if item is None or item.track.pcm_sha256 != sha:
            raise ValueError(f'第 {index + 1} 首分析失败或录音已变化 {ctrl.events[-1]}')
        if not _phrases_ready(item.track):
            raise ValueError(f'缺少句界标注或转写缓存，请先运行 benchmark_mix.py --live 准备录音 {path.name}')

    def advance(frame):
        tel = audio.telemetry
        if not tel['playing'] or frame >= tel['total_samples']:
            raise RuntimeError(f'可用音频不足 {tel}')
        if frame > tel['sample']:
            audio.seek(frame)
        with ctrl.performance.collect():
            ctrl._tick_schedule()

    add(0)
    n = 0
    while audio.telemetry['sample'] < hours * 3600 * sr:
        n += 1
        add(n)
        # 仅快进到需要调度的窗口，交接计算和传输期间保持正常时钟。
        advance(round((handoff_lock_at(ctrl.deck_a) + .25) * sr))
        if ctrl.pending_handoff is None:
            raise RuntimeError(f'第 {n} 处未能准备交接 {ctrl.events[-1]}')
        advance(math.ceil(ctrl.pending_handoff.transition.crossfade_end * sr) + 1)
        if (len(q.history) != n or len(ctrl.transitions) != n or audio.writes != n + 1
                or ctrl.pending_handoff is not None or len(q._items) != 1 or len(ctrl._waveforms) != 1
                or any(it.track.audio is not None for it in q.history)):
            raise RuntimeError(f'第 {n} 处队列或音频释放异常')
        if n % 20 == 0 or n == 1:
            print(f"{n} 处交接，播放 {audio.telemetry['sample']/sr:.1f} 秒，"
                  f"Python 峰值 {resources()['peak_rss_mib']:.0f} MiB", flush=True)
    return dict(playback_sec=audio.telemetry['sample']/sr, elapsed_sec=time.monotonic()-start,
                writes=audio.writes, resources=resources(), **ctrl.performance.snapshot())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='与 benchmark_mix.py --live 一致的本地录音目录')
    parser.add_argument('--hours', type=float, default=8.)
    parser.add_argument('--limit', type=int, default=11)
    parser.add_argument('-o', '--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or not 0 < args.hours < math.inf or args.limit < 2:
        parser.error('请指定新报告路径、正时长和至少两首录音')
    root = args.root.resolve()
    rows = json.loads((root/'library.json').read_bytes())['series'][:args.limit]
    paths = [((root/'local'/Path(row['path']).name).resolve(strict=True), row['sha']) for row in rows]
    if len(paths) < 2:
        parser.error('至少需要两首本地录音')
    with (tempfile.TemporaryDirectory() as tmp, closing(RustAudioBridge()) as engine,
          patch.object(cache, 'CACHE_DIR', root/'cache'), patch.object(stems, 'STEM_DIR', root/'stems'),
          patch.dict(os.environ, AUTODJ_RENDER_CACHE_DIR=str(Path(tmp)/'render')),
          patch.object(LiveDJController, '_scheduler_loop', return_value=None)):
        if not engine.start(headless=True):
            raise RuntimeError('请先构建 Rust 音频引擎')
        lib = LibraryManager(config_dir=Path(tmp)/'config', downloads_dir=Path(tmp)/'downloads',
                             discover_dev_dirs=False)
        with closing(LiveDJController(library_manager=lib, use_rust_engine=False,
                                     start_library_indexer=False)) as ctrl:
            ctrl.audio = MonitoredClock(engine)
            report = run(ctrl, paths, args.hours)
    args.report.parent.mkdir(exist_ok=True, parents=True)
    with args.report.open('x') as output:
        json.dump(report, output, indent=2)
    print(report['counts'], flush=True)


if __name__ == '__main__':
    main()
