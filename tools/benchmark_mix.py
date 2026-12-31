"""按相同输入测量分轨、离线混音或实时交接，校验浮点 PCM、导出文件和规划。"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pyloudnorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import cache, cli, io, pipeline
from autodj.analyze import stems
from autodj.clip import _clip_from_start, _populate_clip_features, choose_clip
from autodj.energy import acoustic_energy_vector
from autodj.live.controller import LiveDJController, _waveform_peaks, handoff_lock_at
from autodj.live.library import LibraryManager
from autodj.live.levels import live_track_gain, live_vocal_balance
from autodj.live.renderer import render_first_deck, render_handoff_segment
from autodj.performance import Performance, measure, resources
from autodj.phrases import asr_phrase_scope, recording
from autodj.render import plan_transition


def digest(data):
    encoded = json.dumps(data, sort_keys=True, default=lambda x: x.item()).encode()
    return hashlib.sha256(encoded).hexdigest()


def offline(source, minutes, directory):
    identity = {}
    original = cli.render

    def capture(*args, **kwargs):
        audio, transitions = original(*args, **kwargs)
        identity.update(frames=len(audio), pcm=hashlib.sha256(np.ascontiguousarray(audio)).hexdigest())
        return audio, transitions

    wav = directory / 'mix.wav'
    started = time.perf_counter()
    with patch.object(cli, 'render', capture):
        if cli.main([str(source), '--minutes', str(minutes), '-o', str(wav)]):
            raise RuntimeError('离线渲染失败')
    elapsed = time.perf_counter() - started
    cue = json.loads(wav.with_suffix('.cue.json').read_bytes())
    cue.pop('output')
    identity['cue'] = digest(cue)
    for suffix in ('.wav', '.flac', '.mp3', '.selection.json', '.phrases.json'):
        path = wav.with_suffix(suffix)
        if suffix in ('.mp3', '.phrases.json') and not path.exists():
            continue
        with path.open('rb') as stream:
            identity[suffix] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return identity, elapsed


def live(root, limit):
    """只用本地清单和录音，逐次传递真实渲染状态。无声卡、无选曲或实时截止时间。"""
    rows = json.loads((root / 'library.json').read_bytes())['series'][:limit]
    if len(rows) < 2:
        raise ValueError('至少需要两首本地歌曲')
    sr = io.SAMPLE_RATE
    meter = pyloudnorm.Meter(sr)
    pcm = hashlib.sha256()
    frames = 0
    tracks, transitions = [], []
    started = time.perf_counter()
    with (patch.object(cache, 'CACHE_DIR', root/'cache'), patch.object(stems, 'STEM_DIR', root/'stems'),
          asr_phrase_scope(True)):
        for i, row in enumerate(rows):
            path = (root/'local'/Path(row['path']).name).resolve(strict=True)
            track = pipeline.analyze_track(path, sr, meter)
            if track.pcm_sha256 != row['sha']:
                raise ValueError(f'第 {i+1} 首录音指纹与清单不符')
            with measure('prepare_clip'):
                clip = choose_clip(track, 110.) if i else _clip_from_start(track, 110.)
                _populate_clip_features([track], [clip])
                energy = acoustic_energy_vector(track, clip)
                peaks = _waveform_peaks(track, clip)
                gain = live_track_gain(track, clip)
                balance = live_vocal_balance(track, clip)
                catalog = recording(track)
            tracks.append([asdict(clip), track.pcm_sha256, gain, balance, peaks,
                           energy.tolist() if energy is not None else None,
                           track.clip_timbre.tolist() if track.clip_timbre is not None else None,
                           len(catalog.get('starts', []))])
            if not i:
                deck = render_first_deck(track, path, clip, gain, balance)
                continue
            body_elapsed = max(0., handoff_lock_at(deck) - deck.mix_body_start_sec)
            floor = max(deck.a_floor, deck.body_start_sec + body_elapsed + 4.5)
            plan = plan_transition(deck.track, track, deck.clip, clip, deck.gain_db, 20*np.log10(gain),
                                   floor, deck.balance, balance, recent=[t['tech'] for t in transitions[-2:]])
            chunk = render_handoff_segment(deck, track, path, clip, gain, balance, plan)
            transitions.append(asdict(chunk.transition))
            for part in (deck.audio[:chunk.replace_from_deck_frame], chunk.ramp_pcm, chunk.crossfade_pcm):
                pcm.update(np.ascontiguousarray(part))
                frames += len(part)
            deck = chunk.next_state
        pcm.update(np.ascontiguousarray(deck.audio))
    elapsed = time.perf_counter() - started
    return dict(frames=frames + len(deck.audio), pcm=pcm.hexdigest(), tracks=digest(tracks),
                transitions=digest(transitions)), elapsed


def stem_run(source, directory):
    """单独计空缓存分轨和热读。两轮精度不同，各自与基线核对。"""
    def fingerprint(samples):
        h = hashlib.sha256()
        for start in range(0, len(samples), 65536):
            h.update(np.ascontiguousarray(samples[start:start + 65536]))
        return h.hexdigest()

    def fingerprints(parts):
        if set(parts) != {*stems.STORED, 'other', 'instrumental'}:
            raise ValueError('分轨不完整')
        if any(y.shape != audio.shape or y.dtype != np.float32 for y in parts.values()):
            raise ValueError('分轨长度、声道或精度异常')
        return {k: fingerprint(y) for k, y in parts.items()}

    path = source.resolve(strict=True)
    audio = io.load_audio(path, io.SAMPLE_RATE)
    identity = dict(frames=len(audio), pcm=fingerprint(audio))
    random.seed(438)
    np.random.seed(438)
    with (patch.object(stems, 'STEM_DIR', directory/'stems'),
          patch.object(stems, '_store', measure('stem_write')(stems._store))):
        started = time.perf_counter()
        parts = stems.separate(path, audio, io.SAMPLE_RATE)
        elapsed = time.perf_counter() - started
        identity['cold'] = fingerprints(parts)
        del parts
        files = {}
        for name in ['meta.json', *(f'{k}.flac' for k in stems.STORED)]:
            with (stems._dir(path) / name).open('rb') as stream:
                files[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        identity['cache'] = files
        with (patch.object(stems, '_separator', side_effect=AssertionError('热读未命中')),
              measure('stem_read')):
            parts = stems.separate(path, audio, io.SAMPLE_RATE)
        identity['warm'] = fingerprints(parts)
    if fingerprint(audio) != identity['pcm']:
        raise ValueError('分轨改动了原曲')
    return identity, elapsed


def first_run(source, directory):
    """空分析缓存、真实模型、无声卡。单独计首次 play 和全部后台特征完成。"""
    path = source.resolve(strict=True)
    library = LibraryManager(config_dir=directory/'config', downloads_dir=directory/'downloads',
                             discover_dev_dirs=False)
    with (patch.object(cache, 'CACHE_DIR', directory/'cache'),
          patch.object(stems, 'STEM_DIR', directory/'stems'),
          patch.object(LiveDJController, '_scheduler_loop', return_value=None),
          closing(LiveDJController(library_manager=library, use_rust_engine=False,
                                   start_library_indexer=False)) as ctrl):
        # Demucs 的随机平移只在独立基准进程固定，生产推理保持原样。
        random.seed(438)
        np.random.seed(438)
        play = ctrl.audio.play
        started = time.monotonic()

        def observe_play():
            ok = play()
            ctrl.performance.record('first_play', time.monotonic() - started)
            return ok

        with patch.object(ctrl.audio, 'play', observe_play):
            if not ctrl.enqueue_paths([path]):
                raise ValueError('未加入有效的本地音频')
            with ctrl._analyze_cond:
                while ctrl._analyze_queue or ctrl._analyzing_active:
                    if time.monotonic() - started > 600:
                        raise TimeoutError('首曲分析超时')
                    ctrl._analyze_cond.wait(.01)
        elapsed = time.monotonic() - started
        deck = ctrl.deck_a
        if deck is None or ctrl.performance.snapshot()['seconds'].get('first_play', {}).get('count') != 1:
            raise RuntimeError(f'未正常开播 {ctrl.events[-1:]}')
        track = deck.track

        def fingerprint(x):
            return hashlib.sha256(np.ascontiguousarray(x)).hexdigest() if x is not None else None

        identity = dict(frames=len(deck.audio), pcm=fingerprint(deck.audio), source=track.pcm_sha256,
                        clip=digest(asdict(deck.clip)), gain=deck.gain, balance=list(deck.balance),
                        grid=track.grid.source, beats=fingerprint(track.grid.beats), bars=fingerprint(track.grid.bars),
                        curves={k: fingerprint(v) for k, v in vars(track.curves).items() if isinstance(v, np.ndarray)},
                        loudness=track.loudness, timbre=fingerprint(track.timbre), clip_timbre=fingerprint(track.clip_timbre),
                        genre=track.genre_label, embedding=fingerprint(track.genre_embedding),
                        vocal_tonal=track.vocal_tonal, waveform=digest(ctrl._waveforms[ctrl.queue.playing.id]))
        return identity, elapsed, ctrl.performance


def queue_run(root, limit, directory, *, cold=False):
    """用独立曲库和软件时钟实测入队。暂停自动调度，在同一位置执行一次手动交接。"""
    rows = json.loads((root / 'library.json').read_bytes())['series'][:limit]
    paths = [(root/'local'/Path(row['path']).name).resolve(strict=True) for row in rows]
    if len(paths) < 2:
        raise ValueError('至少需要两首本地歌曲')
    library = LibraryManager(config_dir=directory/'config', downloads_dir=directory/'downloads',
                             discover_dev_dirs=False)
    storage = directory if cold else root
    with (patch.object(cache, 'CACHE_DIR', storage/'cache'), patch.object(stems, 'STEM_DIR', storage/'stems'),
          patch.object(LiveDJController, '_scheduler_loop', return_value=None),
          closing(LiveDJController(library_manager=library, use_rust_engine=False,
                                   start_library_indexer=False)) as ctrl):
        if cold:
            random.seed(438)
            np.random.seed(438)
        start = time.monotonic()
        if len(ctrl.enqueue_paths(paths)) != len(paths):
            raise ValueError('清单包含重复或不可用的录音')
        first = next_ready = None
        while True:
            with ctrl._lock:
                if first is None and ctrl.deck_a is not None:
                    first = time.monotonic() - start
                if next_ready is None and ctrl.queue.upcoming:
                    next_ready = time.monotonic() - start
                if not ctrl._analyze_queue and not ctrl._analyzing_active:
                    break
            if time.monotonic() - start > 600:
                raise TimeoutError('队列分析未能在 10 分钟内完成')
            time.sleep(.001)
        elapsed = time.monotonic() - start
        q = ctrl.queue
        if first is None or next_ready is None or not q.upcoming:
            raise RuntimeError('没有可进行交接的候选曲目')
        ctrl.performance.record('first_deck_ready', first)
        ctrl.performance.record('next_track_ready', next_ready)
        order = [[it.track.pcm_sha256, it.clip.start, it.clip.end, it.gain, it.balance, it.status.value]
                 for it in [q.playing, *q.upcoming, *q.parked]]
        if sorted(item[0] for item in order) != sorted(row['sha'] for row in rows):
            raise ValueError('入队录音指纹与清单不符，或有曲目分析失败')
        ctrl._user_paused = True
        ctrl.audio.pause()
        ctrl.audio.seek(15 * ctrl.sr)
        ctrl.mix_now()
        piece = ctrl.pending_handoff
        if piece is None:
            raise RuntimeError('没有生成预期的手动交接')
        pcm, frames = hashlib.sha256(), 0
        for part in (ctrl.deck_a.audio[:piece.replace_from_deck_frame], piece.ramp_pcm,
                     piece.crossfade_pcm, piece.b_body_pcm):
            pcm.update(np.ascontiguousarray(part))
            frames += len(part)
        identity = dict(frames=frames, pcm=pcm.hexdigest(), order=digest(order),
                        transitions=digest(ctrl.transitions))
        return identity, elapsed, ctrl.performance


def compare(expected, actual):
    return sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--offline', type=Path, help='本地音频目录')
    source.add_argument('--stems', type=Path, help='单曲空缓存分轨，核对五轨、缓存文件与热读结果')
    source.add_argument('--first', type=Path, help='清空临时缓存后测单个本地文件首次开播，原缓存不受影响')
    source.add_argument('--live', type=Path, help='包含 library.json、local、cache 和 stems 的目录')
    source.add_argument('--queue', type=Path, help='同 --live 的本地目录，测批量入队和 15 秒处手动切歌')
    parser.add_argument('--cold', action='store_true', help='配合 --queue 使用空的临时分析和分轨目录')
    parser.add_argument('--limit', type=int, default=11, help='实时对照的前 N 首')
    parser.add_argument('--minutes', type=float, default=20, help='离线目标时长')
    parser.add_argument('--compare', type=Path, help='基线 JSON，任一结果有变化返回非零')
    parser.add_argument('-o', '--report', type=Path, required=True, help='新 JSON 报告路径')
    args = parser.parse_args()
    if args.cold and not args.queue:
        parser.error('--cold 仅用于 --queue')
    if args.report.exists():
        parser.error('报告已存在，请换一个新路径')
    baseline = json.loads(args.compare.read_bytes())['identity'] if args.compare else None
    monitor = Performance()
    start = resources()
    with monitor.collect(), tempfile.TemporaryDirectory() as tmp:
        if args.offline:
            identity, elapsed = offline(args.offline, args.minutes, Path(tmp))
        elif args.stems:
            identity, elapsed = stem_run(args.stems, Path(tmp))
            timings = monitor.snapshot()['seconds']
            print(f"分轨推理 {timings['demucs']['last']:.2f} 秒，写入 {timings['stem_write']['last']:.2f} 秒，"
                  f"热读 {timings['stem_read']['last']:.2f} 秒，以下为空缓存分轨总耗时及原曲指纹")
        elif args.first:
            identity, elapsed, monitor = first_run(args.first, Path(tmp))
            print(f"首次开播 {monitor.snapshot()['seconds']['first_play']['last']:.2f} 秒，以下为全部特征就绪耗时")
        elif args.queue:
            identity, elapsed, monitor = queue_run(args.queue.resolve(), args.limit, Path(tmp), cold=args.cold)
            timings = monitor.snapshot()['seconds']
            print(f"首曲就绪 {timings['first_deck_ready']['last']:.3f} 秒，"
                  f"首个待播候选就绪 {timings['next_track_ready']['last']:.3f} 秒，以下为整批耗时和切歌音频")
        else:
            identity, elapsed = live(args.live.resolve(), args.limit)
    usage = resources()
    for name in ('cpu_sec', 'children_cpu_sec'):
        usage[name] -= start[name]
    changes = compare(baseline, identity) if baseline is not None else None
    report = dict(elapsed_sec=elapsed, resources=usage, **monitor.snapshot(),
                  identity=identity, changed=changes)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')
    print(f'{elapsed:.2f} 秒，{identity["frames"]} 帧，PCM {identity["pcm"]}')
    if changes:
        print('与基线有差异', changes, file=sys.stderr)
        return 1
    if baseline is not None:
        print('与基线一致')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
