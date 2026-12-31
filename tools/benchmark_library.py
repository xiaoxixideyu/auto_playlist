"""以临时静音文件和合成索引测本地查找与续歌。不会启动索引器或访问在线音源。"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.live.autopilot import AutopilotContext, AutopilotEngine
from autodj.live.library import LibraryManager
from autodj.live.recommend import RecommendAnchor, recommend_local


def populate(root, lib, size):
    folder = root/'items'
    folder.mkdir()
    blank = root/'silence.wav'
    with wave.open(str(blank), 'wb') as stream:
        stream.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
        stream.writeframes(bytes(12000))
    for i in range(size):
        title = '单曲' if i % 9 == 0 else 'Test'
        os.link(blank, folder/f'Artist{i%217:03} - {title} {i:05d}.wav')
    if lib.add_library(folder)['count'] != size:
        raise RuntimeError('临时曲库条目数不符')
    rng = np.random.default_rng(34)
    with closing(lib._connect()) as db, db:
        paths = db.execute('SELECT path FROM library_tracks ORDER BY path').fetchall()
        db.executemany('UPDATE library_tracks SET bpm=?, clap_emb=?, tier=?, energy=? WHERE path=?',
                       ((72. + i%27, rng.normal(size=512).astype('f').tobytes(), 1+i%2,
                         .55 + i%30/100, row['path']) for i, row in enumerate(paths)))


def benchmark(lib):
    anchor = RecommendAnchor(title='New - Outside', bpm=82., exclude_chinese=True)
    engine = AutopilotEngine(lib)
    ctx = AutopilotContext(anchor=anchor)
    cases = {
        'search': lambda: lib.search_tracks('Artist042 Test', limit=8, exclude_chinese=True),
        'broad': lambda: lib.search_tracks('test', limit=8, exclude_chinese=True),
        'unicode': lambda: lib.search_tracks('单曲 000', limit=8),
        'recommend': lambda: recommend_local(anchor, library_manager=lib, limit=8),
        'autopilot': lambda: engine.pick_batch(ctx, 'local', want=4),
    }
    report = {}
    for name, run in cases.items():
        times, titles = [], None
        for _ in range(4):
            random.seed(123)
            start = perf_counter()
            results = run()
            times.append(round((perf_counter()-start) * 1000, 2))
            current = [item['title'] if isinstance(item, dict) else item.title for item in results]
            if titles is not None and titles != current:
                raise AssertionError(f'{name} 重复运行结果有变化')
            titles = current
        report[name] = dict(first_ms=times[0], warm_ms=times[1:], median_ms=median(times[1:]), titles=titles)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=10000)
    args = parser.parse_args()
    if args.size < 1:
        parser.error('请指定正的曲库大小')
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with closing(LibraryManager(config_dir=root/'config', downloads_dir=root/'downloads',
                                    discover_dev_dirs=False)) as lib:
            populate(root, lib, args.size)
            print(json.dumps(benchmark(lib), ensure_ascii=False, indent=2))
