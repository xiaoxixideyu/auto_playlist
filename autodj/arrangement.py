"""在相邻几首之间分配节奏延留。首句和每首的原速时间轴保持固定。"""
from __future__ import annotations

import numpy as np

from autodj.handoff import vocal_events
from autodj.phrases import protect_entry


def _room_for_six(a, b, ca, cb, p, limit):
    bar, start = p['b_bar'], p['b_start']
    end = start + 6*bar - p.get('b_delay_sec', 0.)
    x, unit = p['t_exit'], bar*p['ratio']
    stop = x + 6*unit
    return (stop <= ca.end + 1e-6 and end + 4*bar <= min(limit, cb.end) + 1e-6
            and a.grid.tempo_stable(p['ramp_at'], stop) and b.grid.tempo_stable(start, end)
            and abs(a.grid.bar_period_over(x, stop) - p['a_bar']) <= .011
            and abs(b.grid.bar_period_over(start, end) - bar) <= .011)


def _late_beat(a, b, ca, cb, p, limit, ga, gb, lag):
    """新歌先唱，强鼓在第六小节才恢复。只延留节奏，旧旋律仍在四小节内结束。"""
    bar, unit = p['b_bar'], p['b_bar'] * p['ratio']
    count = round(6*unit/p['a_bar'])
    if (not p.get('vocal_exit') or count not in (3, 6) or 6*bar > 16.
            or abs(count*p['a_bar'] - 6*unit) > .065
            or p.get('melody_span', 1.) != 1. or p.get('melody_carve_db')
            or not _room_for_six(a, b, ca, cb, p, limit)):
        return None
    ia, ib = a.curves.take(p['t_exit'], count), b.curves.take(p['b_start'], 7-lag)
    if len(ia) != count or len(ib) != 7-lag:
        return None
    old = a.curves.rhythm()[ia] + ga
    new = np.maximum(b.curves.rhythm()[ib], b.curves.bass_db[ib]) + gb
    # 必须有持续强鼓。孤立的低音或整段只有轻鼓，保留原曲的留白。
    drums = b.curves.drums_db[ib[-2:]] + gb
    if (not np.isfinite(np.r_[old, new, drums]).all() or min(old) < -20.
            or max(new[:-2]) > min(-21., min(old)-7.) or min(drums) < -20.
            or min(new[-2:]) < max(new[:-2]) + 8.):
        return None
    q = dict(p, body_bars=p['fade'], fade=6, rhythm_bars=5, hybrid_low=True,
             a_fade_sec=6*unit)
    q = protect_entry(a, b, cb, q, play_until=limit)
    if q['vocal_entry'] != p['vocal_entry']:
        return None
    return 3., q


def _candidate(a, b, ca, cb, p, following, ga, gb):
    """四小节里首句来得偏晚时，比较下一条小节线和第二条小节线。"""
    voice = p.get('vocal_entry') or {}
    if (p.get('accepted_recipe_reused') or 'swap' in p or 'rhythm_bars' in p
            or p.get('tech') not in ('blend', 'vocal_handoff', 'bass_swap')
            or p.get('vocal_effect') or p.get('instrumental_handoff') or p.get('echo_tail_sec')
            or p['fade'] != 4 or voice.get('evidence') != 'phrase_catalog'
            or p.get('entry_uncertain') or abs(p['ratio'] - 1.) > .04):
        return None
    bar, delay = p['b_bar'], p.get('b_delay_sec', 0.)
    origin = p['b_start'] - delay
    first = (voice['source_sec'] - origin) / bar
    end = (voice['phrase_end_sec'] - origin) / bar
    lag = round(delay / bar)
    if lag not in (0, 1) or abs(lag*bar - delay) > 1e-6:
        return None
    limit = following['ramp_at'] if following else cb.end
    if 0. <= first < 3. and end <= 4.:
        option = _late_beat(a, b, ca, cb, p, limit, ga, gb + p.get('entry_trim_db', 0.), lag)
        if option:
            return option
    if (abs(p['a_bar'] - bar*p['ratio']) > .02 or 6*bar > 16.
            or first < .75 or first > 3.5 or end > 4.5 or abs(end-2.) <= .16):
        return None
    if first >= 2.5:
        fade, pivot = 6, 4
    elif first < 2. and 1.25 <= end < 3.15:
        fade, pivot = 4, 3
    else:
        return None
    length = fade * bar * p['ratio']
    x, y = p['t_exit'], p['b_start']
    if fade > p['fade']:
        # 多播两小节 B 后，原速段也少两小节。B 的原曲起点、下一处 ramp 不移动。
        # 下一处是认可配方时，连上游的分段增益历史也要保留。
        if ((following and following.get('accepted_recipe_reused'))
                or not _room_for_six(a, b, ca, cb, p, limit)
                or abs(a.grid.bar_period_over(x, x+length) - bar*p['ratio']) > .011):
            return None
    ia, ib = a.curves.take(x, pivot), b.curves.take(y, pivot-lag+1)
    if len(ia) != pivot or len(ib) != pivot-lag+1:
        return None
    old = a.curves.rhythm()[ia] + ga
    new = b.curves.rhythm()[ib] + gb + p.get('entry_trim_db', 0.)
    if (not np.isfinite(old).all() or not np.isfinite(new).all() or min(old) < -20.
            or new[-1] < -23. or max(new[:-1]) > np.median(old) + 3.
            or np.any(np.diff(new[:-1]) > 5.)):
        return None
    # 交接拉长时保持原有旋律交叠的时长。主唱晚于原拍位时不提前放出前一句。
    q = dict(p, fade=fade, a_fade_sec=length, rhythm_bars=pivot, hybrid_low=True)
    if fade > p['fade']:
        q['tech'] = 'vocal_handoff'
        q['melody_span'] = p.get('melody_span', 1.) * p['fade']/fade
        q = protect_entry(a, b, cb, q, play_until=limit)
        if q['vocal_entry'] != voice:
            return None
    # 优先让位给新鼓明确落下的位置，其次是第一句唱到一半就会换鼓的位置。
    downbeat = new[-1] - max(new[:-1]) >= 5.
    return (2. if downbeat else 1.) + min(1., max(0., end - 2.)), q


def _choose(options):
    """动态规划。两处连续交接只延留一处，避免三首歌连续使用同一处理。"""
    best = [0.] * (len(options)+1)
    take = set()
    for i, option in enumerate(options, 1):
        best[i] = best[i-1]
        if option is not None:
            score = option[0] + best[max(0, i-2)]
            if score > best[i]:
                best[i] = score
                take.add(i)
    selected, i = set(), len(options)
    while i > 0:
        if i in take:
            selected.add(i-1)
            i -= 2
        else:
            i -= 1
    return selected


def arrange_passages(ordered, clips, plans, gdb, balances):
    """在已有合法的进出窗口上选取互相兼容的延留，不改变曲序或总帧数。"""
    levels = [g + balance[1] for g, balance in zip(gdb, balances)]
    options = [_candidate(ordered[i], ordered[i+1], clips[i], clips[i+1], p,
                          plans[i+1] if i+1 < len(plans) else None,
                          levels[i], levels[i+1]) for i, p in enumerate(plans)]
    # 重放已编排的窗口时也保留相邻约束。
    for i, p in enumerate(plans):
        if 'rhythm_bars' in p:
            for j in (i-1, i+1):
                if 0 <= j < len(options):
                    options[j] = None
    result = list(plans)
    for i in _choose(options):
        q = options[i][1]
        if q['fade'] != plans[i]['fade']:
            # 诊断记录真实的两段原曲窗口。B 前置的空白不在其源窗口内。
            x, y = q['t_exit'], q['b_start']
            q['a_vocal_event'] = vocal_events(ordered[i].curves, x, x+q['a_fade_sec'],
                                               gdb[i]+balances[i][0])
            end = y + q['fade']*q['b_bar'] - q.get('b_delay_sec', 0.)
            q['b_vocal_event'] = vocal_events(ordered[i+1].curves, y, end,
                                               gdb[i+1]+balances[i+1][0])
        result[i] = q
    return result
