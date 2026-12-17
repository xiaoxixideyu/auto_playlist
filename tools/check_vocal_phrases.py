"""用实际接缝、原曲窗口和录音指纹核对人声句界。语义仍需试听确认。"""
from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import io
from autodj.phrases import (complete_exit, complete_phrase, phrase_catalog_scope,
                            preview_window, recording, vocal_gain)
from autodj.preferences import clean_name
from autodj.sequence import stretch_ratio
from autodj.types import pcm_fingerprint

SR = io.SAMPLE_RATE
TOL = 2 / SR  # 从两个实际样本位置相减时允许取整误差


def close(a, b):
    return type(a) in (int, float) and isfinite(a) and abs(a - b) <= TOL


def validate_entry(t, clip, following, duration):
    """从实际播放窗口反推首句位置，不依赖计划里声明的可用长度。"""
    entry = t['vocal_entry']
    if entry['evidence'] == 'instrumental':
        if (not t['entry_uncertain'] or t['b_vocal_start_sec'] is not None
                or t['b_vocal_pickup_sec'] or t['tease_at'] or t.get('tease_window')):
            yield '仅伴奏时仍有主唱或预告入口'
        return
    sha = clip['pcm_sha256']
    if (entry['evidence'] != 'phrase_catalog' or t['entry_uncertain']
            or entry['recording_sha256'] != sha):
        yield '句首依据与 B 录音指纹不符'
        return
    track = SimpleNamespace(sr=SR, pcm_sha256=sha)
    phrase = next((row for row in recording(track).get('starts', [])
                   if complete_phrase(row) and row['at'] == entry['phrase_start_sec']
                   and row['end'] == entry['phrase_end_sec'] and row['text'] == entry['phrase_text']), None)
    if not phrase or entry['source_sec'] != phrase['at']:
        yield '与目录中的完整句段不符'
        return
    source_limit = min(clip['end'], following['a_window'][0]) if following else clip['end']
    mix_limit = following['ramp_start'] if following else duration
    b0, b1 = t['b_window']
    origin = t['crossfade_end'] - b1
    start, end = phrase['at'], phrase['end']
    if not close(origin, t['at'] + t['b_delay_sec'] - b0):
        yield 'B 的入口与实际交接接缝不在同一时间轴'
    if (not close(entry['play_until_sec'], source_limit) or end > source_limit
            or origin + end > mix_limit + TOL or not close(origin + source_limit, mix_limit)):
        yield '首句被下一次变速或片段结尾截断，或可用时长不符'
    if not close(entry['mix_sec'], origin + start) or not close(entry['mix_end_sec'], origin + end):
        yield '成品中首句的起止时间不符'
    opening = t['b_vocal_start_sec']
    pickup = t['b_vocal_pickup_sec']
    delay = t['b_delay_sec']
    if not close(opening, origin + start - phrase['lead'] - t['at']):
        yield '主唱开门时刻未对齐句首前的留白'
        return
    if (not 0 <= pickup <= min(b0, delay) or not close(pickup, max(0., delay-max(0., opening)))
            or (opening < 0 and (delay or t['tech'] != 'phrase_drop'
                                 or t['at'] + opening < t['ramp_start']))):
        yield '抢拍人声源片段缺失或超出可播放窗口'
    if (not 0 < entry['rise_sec'] <= phrase['lead']
            or vocal_gain(t, 1, SR, origin + start - t['at'])[0] < .999999):
        yield '首字起音时人声淡入尚未完成'
    window = t.get('tease_window')
    if not t['tease_at']:
        if window is not None:
            yield '无预告却记录了来源窗口'
        return
    if not window or len(window) != 2:
        yield '缺少预告来源窗口'
        return
    expected = preview_window(track, max(b1, start), source_limit)
    if not expected or not all(close(x, y) for x, y in zip(window, expected)):
        yield '预告未包含完整句段及两侧淡化余量'
    rate = stretch_ratio(t['bpm_to'], t['bpm_from'])
    if t['tease_at'] < 0 or t['tease_at'] + (window[1]-window[0])/rate > t['ramp_start'] + TOL:
        yield '预告超出成品可用窗口'


def validate_exit(t, clip, previous):
    """从 A 的实际源片段核对尾句，空白和仅伴奏不算已标注的收尾。"""
    gate = t.get('vocal_exit')
    if not gate:
        return
    sha = clip['pcm_sha256']
    track = SimpleNamespace(sr=SR, pcm_sha256=sha)
    if (not sha or sha != gate['recording_sha256'] or not any(
            complete_exit(v) and v['at'] == gate['phrase_start_sec']
            and v['end'] == gate['phrase_end_sec'] and v['tail'] == gate['release_sec']
            for v in recording(track).get('exits', []))):
        yield '尾句与 A 录音或目录不符'
        return
    if previous and previous['vocal_entry']['evidence'] == 'instrumental':
        yield '仅伴奏片段重新引入退出人声'
    start, stop = t['a_window']
    at = stop - t['a_fade_sec']
    rate = 1. + t['speed_pct']/100.
    end, tail = gate['phrase_end_sec'], gate['release_sec']
    if (gate['phrase_start_sec'] < max(start, clip['start']) or end+tail > min(clip['end'], stop)
            or not close(at + t['a_vocal_end_sec']*rate, end)):
        yield '退出侧包络与实际源句段不符'
    if (t['vocal_entry']['evidence'] != 'phrase_catalog' or
            t['a_vocal_end_sec'] + tail/rate + t['b_bar']/4 > t['b_vocal_start_sec'] + TOL):
        yield '尾句淡出后到下一句开门不足一拍'


def check(cue_path: Path, source: Path | None = None) -> int:
    cue = json.loads(cue_path.read_text(encoding='utf-8'))
    files = {clean_name(p.stem): p for p in source.iterdir()
             if p.suffix.lower() in io.AUDIO_SUFFIXES} if source else {}
    transitions, clips = cue['transitions'], cue['clips']
    if len(clips) != len(transitions) + 1 or len(clips) != len(cue['order']):
        print('FAIL 歌曲、片段和过渡数量不匹配')
        return 1
    errors, muted, previews = [], [], 0
    if source and clips and pcm_fingerprint(io.load_audio(files[clips[0]['track']], SR)) != clips[0]['pcm_sha256']:
        errors.append((1, '首曲录音指纹与实际片段不符'))
    for i, t in enumerate(transitions, 1):
        clip = clips[i]
        try:
            if (t['to'] != clip['track'] or t['to'] != cue['order'][i]
                    or t['from'] != cue['order'][i-1]):
                errors.append((i, '曲序或对应片段不符'))
            if source and pcm_fingerprint(io.load_audio(files[t['to']], SR)) != clip['pcm_sha256']:
                errors.append((i, '源录音指纹与实际片段不符'))
            following = transitions[i] if i < len(transitions) else None
            errors.extend((i, msg) for msg in validate_entry(t, clip, following, cue['duration']))
            errors.extend((i, msg) for msg in validate_exit(
                t, clips[i-1], transitions[i-2] if i > 1 else None))
            if t['vocal_entry']['evidence'] == 'instrumental':
                muted.append(i)
            previews += bool(t['tease_at'])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            errors.append((i, f'缺少有效的时间或来源信息 {exc}'))
    print(f'{len(transitions)} 处过渡，{len(muted)} 处仅伴奏，{previews} 处人声预告')
    print('使用退出侧句段标注的交接', [i for i, t in enumerate(transitions, 1) if t.get('vocal_exit')])
    if muted:
        print('仅伴奏编号', muted)
    for index, message in errors:
        print(f'FAIL #{index} {message}')
    if not errors:
        print('句段标注与播放窗口一致，歌词语义仍须试听确认。')
    return int(bool(errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cue', type=Path, nargs='?',
                        default=Path('out/playlist_v65_complete_phrases.cue.json'))
    parser.add_argument('--source', type=Path, help='额外解码原曲，逐首复核 PCM 指纹')
    parser.add_argument('--phrase-catalog', type=Path, help='本次渲染使用的独立句界 JSON')
    args = parser.parse_args()
    with phrase_catalog_scope(args.phrase_catalog):
        raise SystemExit(check(args.cue, args.source))
