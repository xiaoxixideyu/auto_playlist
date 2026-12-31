"""把节拍入口和人声句首分开。目录用原曲秒数，渲染包络以交叉淡化起点为零。"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path

import numpy as np

from autodj.blend import _smoothstep
from autodj.preferences import cadence_drop_reported

CATALOG = Path(__file__).resolve().parents[1] / 'data/vocal-phrases.json'
_EXTERNAL = ContextVar('autodj_phrase_catalog', default=None)
_ASR_AUTO = ContextVar('autodj_asr_phrases', default=False)
PREVIEW_PAD = .10  # 仅用于历史 cue 的核验


@lru_cache(maxsize=1)
def _catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def _live_exits() -> dict:
    return json.loads(CATALOG.with_name('live-vocal-exits.json').read_text(encoding='utf-8'))


@contextmanager
def asr_phrase_scope(enabled: bool):
    """仅对人工目录中尚未建档的新录音启用本地 ASR 语义句界提取。

    已有人工标注的录音永不覆盖、永不混入自动条目，防止破坏精校句界。
    """
    token = _ASR_AUTO.set(bool(enabled))
    try:
        yield
    finally:
        _ASR_AUTO.reset(token)


@contextmanager
def phrase_catalog_scope(path: Path | None):
    """为一次规划、渲染或复查单独指定句界。外部表缺失的录音不查旧表。"""
    if path is None:
        yield
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or type(data.get('sample_rate')) is not int
            or data['sample_rate'] <= 0 or not isinstance(data.get('recordings'), dict)
            or not all(isinstance(row, dict) for row in data['recordings'].values())):
        raise ValueError(f'无效的人声句界文件 {path}')
    token = _EXTERNAL.set(data)
    try:
        yield
    finally:
        _EXTERNAL.reset(token)


def recording(track, *, contextual=False) -> dict:
    data = _EXTERNAL.get()
    external = data is not None
    if data is None:
        data = _catalog()
    if getattr(track, 'sr', None) != data['sample_rate']:
        return {}
    sha = getattr(track, 'pcm_sha256', None)
    row = data['recordings'].get(sha)
    if row is not None:
        # 人工精校目录享有绝对优先权，永不混入自动条目。
        return row
    if not external and _ASR_AUTO.get() and getattr(track, 'source_path', None) is not None:
        from autodj.analyze.asr_phrases import extract_track_asr_phrases
        result = extract_track_asr_phrases(track)
        # 原有时序仍决定伴奏选点。人工目录、外部目录永远原样返回。
        if not contextual:
            return result.get('timing', result)
        # 局部词级复核只替换相交的自动尾句。不能改写共享缓存或整首的伴奏时序。
        data = _live_exits()
        fixes = data['recordings'].get(sha) if track.sr == data['sample_rate'] else None
        if not fixes or 'timing' not in result:
            return result
        exits = [v for v in result['exits'] if not any(
            v['at'] < row['end'] and row['at'] < v['end'] for row in fixes)]
        return dict(result, exits=sorted(exits + fixes, key=lambda v: v['end']))
    return {}


def export_phrase_catalog(tracks) -> dict:
    """导出当前批次实际使用的完整句界目录（人工原样保留 + 新录音 ASR 补齐），供独立复核。"""
    records = {}
    for t in tracks:
        row = recording(t)
        if row and (row.get('starts') or row.get('exits')):
            records[t.pcm_sha256] = {'track': t.name, **row}
    return {'sample_rate': 44100, 'recordings': records}


def complete_phrase(row) -> bool:
    """要求明确的句界标注。词级时间戳、停顿、孤立感叹声都不自动升格为句子。"""
    if not isinstance(row, dict) or row.get('boundary') != 'sentence':
        return False
    if not all(type(row.get(k)) in (int, float) and isfinite(row[k])
               for k in ('at', 'lead', 'end')):
        return False
    return (isinstance(row.get('text'), str) and bool(row['text'].strip())
            and .01 <= row['lead'] <= .25 and row['lead'] <= row['at'] < row['end'])


def complete_exit(row) -> bool:
    """只认录音中标出的完整尾句。tail 是最后一个字之后可以收声的秒数。"""
    return (isinstance(row, dict) and row.get('boundary') == 'sentence'
            and all(type(row.get(k)) in (float, int) and isfinite(row[k])
                    for k in ('at', 'end', 'tail'))
            and 0 <= row['at'] < row['end'] and .04 <= row['tail'] <= .25)


def select_exit(track, plan, previous=None, *, follow_drums=False, exits=None, allow_echo=False):
    """以已选好的 B 起句为界，给 A 保留最后一句与至少一拍间隔。

    记录源坐标。即使在小节线前已经收句，也只提前撤主唱，原鼓继续走。
    原曲上同一首歌的上一处进场确定后才可调用，不允许重新打开仅伴奏的歌。
    """
    echo = allow_echo and plan.get('tech') == 'vocal_echo_out' and plan.get('vocal_effect') == 'echo'
    dry = not plan.get('vocal_effect') and plan.get('tech') in ('blend', 'bass_swap', 'vocal_handoff')
    if (plan.get('accepted_recipe_reused') or not (dry or echo)
            or (plan.get('vocal_entry') or {}).get('evidence') != 'phrase_catalog'
            or plan.get('b_vocal_start_sec') is None
            or (previous and previous.get('evidence') != 'phrase_catalog')):
        return None
    if exits is None:
        exits = recording(track).get('exits', [])
    if not exits:
        return None
    bar, rate, x = plan['b_bar'], plan['ratio'], plan['t_exit']
    # 额外留出局部节拍微调的余量。避免在过渡结束后把 A 重新带出。
    # 通常跟旋律退。仅在快唱接慢唱的留白方案里，允许多唱到换鼓前一小节。
    bars = plan['rhythm_bars'] if follow_drums else plan.get('body_bars', plan['fade'])
    gap = max(bar/2, plan.get('echo_tail_sec', 0.)) if echo else bar/4
    latest = min(plan['b_vocal_start_sec'] - gap - .06, (bars - 1) * bar)
    first = max(x - bar * rate, plan['ramp_at'] + .1)
    earliest_word = max(plan['ramp_at'], (previous or {}).get('phrase_end_sec', 0.))
    rows = (v for v in exits if complete_exit(v)
            and v['at'] >= earliest_word and first <= v['end']
            and v['end'] + v['tail'] <= x + latest * rate)
    row = max(rows, key=lambda v: v['end'], default=None)
    if row is None:
        return None
    gate = dict(recording_sha256=track.pcm_sha256, phrase_start_sec=row['at'],
                phrase_end_sec=row['end'], release_sec=row['tail'])
    if echo and 'source' in row:
        gate['source'] = row['source']
    return gate


def exit_gain(gate, source_start, n, sr):
    """在变速前按源坐标关门。渐变速与交接两段共用一条曲线。"""
    t = source_start + (np.arange(n) + .5) / sr
    return 1. - _smoothstep((t - gate['phrase_end_sec']) / gate['release_sec'])


def protect_entry(a, b, clip, plan: dict, *, accepted: bool = False,
                  play_until: float | None = None, onset_after: float = 0.,
                  starts=None) -> dict:
    """只调整主唱。下一处 ramp 确定以后，用原曲坐标重新检查整句能否放完。"""
    p = dict(plan)
    entry, bar = p['b_start'], p['b_bar']
    delay = p.get('b_delay_sec', 0.)
    # 仅把旧鼓多留两小节时，句首仍按原有的旋律窗口筛选。
    duration = p.get('body_bars', p['fade']) * bar
    origin = entry - delay
    if accepted:
        # 后续复核必须和原配方比较，不能用第一次保护后的 pickup 当基准。
        p.setdefault('recipe_pickup_sec', p.get('b_vocal_pickup_sec', 0.))
        # 伴奏先行、短落抢拍不能从 pickup 推算首字。新配方直接保存开门时刻。
        if p.get('continuous_recipe') and p.get('b_vocal_start_sec') is not None:
            p.setdefault('recipe_start_sec', p['b_vocal_start_sec'])
    earliest = 0.
    if p.get('a_vocal_end_sec') is not None:
        earliest = p['a_vocal_end_sec'] + .10 + bar / 4
    elif p['tech'] == 'phrase_drop' and delay == 0.:
        # 无整段延后的短落，只允许在 A 确实有留白时跨到 ramp 末尾。
        before = a.curves.frames_in(p['t_exit']-(bar/4+.25)*p['ratio'], p['t_exit'])
        if len(before) >= 8 and np.max(before) < -42.:
            earliest = -.20
    elif p['tech'] == 'blend':
        earliest = duration * .35
    lo = max(0., origin + earliest)
    hi = origin + duration + 8 * bar
    playable_end = min(clip.end, getattr(b, 'duration', clip.end),
                       play_until if play_until is not None else clip.end)
    # clip.start 约束伴奏。跨过入口小节线的歌词可以从同一录音提前补回，
    # 但不能放入一段在片段开始前已经结束的歌词，也不能只保留后半句。
    if starts is None:
        starts = recording(b).get('starts', [])
    candidates = (v for v in starts
                  if complete_phrase(v) and lo <= v['at']-v['lead'] <= v['at'] <= hi
                  and v['at'] >= onset_after
                  and (v['at'] >= clip.start or v['end'] > entry)
                  and v['end'] <= playable_end)
    phrase = min(candidates, key=lambda v: v['at'], default=None)
    if phrase is None:
        return dict(p, vocal_entry={'evidence': 'instrumental'}, entry_uncertain=True,
                    b_vocal_start_sec=None, b_vocal_pickup_sec=0.)
    onset, lead = phrase['at'], phrase['lead']
    start = onset - lead - origin
    pickup = max(0., min(delay, entry, delay-start))
    gate = {'evidence': 'phrase_catalog', 'source_sec': onset,
            'phrase_start_sec': onset, 'phrase_end_sec': phrase['end'],
            'phrase_text': phrase['text'], 'recording_sha256': b.pcm_sha256,
            'play_until_sec': playable_end, 'rise_sec': min(.08, lead * .8)}
    if accepted:
        old = p.get('recipe_start_sec', delay - p['recipe_pickup_sec'])
        gate['recipe_adjusted'] = abs(start-old) > 1e-6
        if not gate['recipe_adjusted']:
            pickup, start = p['recipe_pickup_sec'], old
    return dict(p, vocal_entry=gate, entry_uncertain=False,
                b_vocal_start_sec=start, b_vocal_pickup_sec=pickup)


def space_vocals(a, b, clip, plan):
    """快唱接慢唱时，在已延留的旧鼓上收句，换鼓后两拍内让新歌整句开口。

    只接受两端都能改进的组合。单独把 B 推后会空出太久，单独延长 A 会撞词。
    所有候选都使用原曲里的连续人声，不平移任何一轨。
    """
    old = plan.get('vocal_exit')
    if (not old or plan.get('accepted_recipe_reused') or plan.get('vocal_effect')
            or plan.get('echo_tail_sec') or plan.get('instrumental_handoff')
            or 'body_bars' not in plan or 'rhythm_bars' not in plan
            or not plan['body_bars'] < plan['rhythm_bars'] < plan['fade']
            or old['phrase_end_sec'] < plan['t_exit'] or not cadence_drop_reported(a, b, plan)):
        return plan
    bar = plan['b_bar']
    origin = plan['b_start'] - plan.get('b_delay_sec', 0.)
    pivot = origin + plan['rhythm_bars'] * bar
    entry = plan['vocal_entry']
    if entry['source_sec'] >= pivot:
        return plan
    q = protect_entry(a, b, clip, plan, play_until=entry['play_until_sec'], onset_after=pivot)
    if q['entry_uncertain'] or q['vocal_entry']['source_sec'] > pivot + bar/2:
        return plan
    tail = select_exit(a, q, follow_drums=True)
    if not tail or tail['phrase_start_sec'] < old['phrase_end_sec'] + old['release_sec']:
        return plan
    release = (tail['phrase_end_sec'] + tail['release_sec'] - q['t_exit']) / q['ratio']
    if not bar <= q['b_vocal_start_sec'] - release <= 2*bar:
        return plan
    return dict(q, vocal_exit=tail, vocal_extension_from=old)


def vocal_gain(plan: dict, n: int, sr: int, offset: float = 0.) -> np.ndarray:
    """跨 ramp / crossfade / 原速段的同一条包络。offset 相对交叉淡化起点。"""
    gate = plan['vocal_entry']
    if gate['evidence'] == 'instrumental':
        return np.zeros(n)
    pos = (np.arange(n)+.5)/sr + offset
    return _smoothstep((pos-plan['b_vocal_start_sec']) / gate['rise_sec'])


def preview_window(track, begin: float, end: float) -> tuple[float, float] | None:
    """仅供检查历史 cue。渲染器不读取预告标注。"""
    for phrase in recording(track).get('previews', []):
        if not complete_phrase(phrase) or phrase['lead'] < PREVIEW_PAD:
            continue
        tail = phrase.get('tail')
        if type(tail) not in (int, float) or not isfinite(tail) or tail < PREVIEW_PAD:
            continue
        start, stop = phrase['at'] - PREVIEW_PAD, phrase['end'] + PREVIEW_PAD
        if begin <= start and stop <= end:
            return start, stop
    return None
