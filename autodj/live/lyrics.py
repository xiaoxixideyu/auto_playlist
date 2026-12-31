"""伴奏已锁定后的实时主唱选句。候选只能改变交接窗内的独立主唱。"""
from __future__ import annotations

from math import isclose

import numpy as np

from autodj import tempo
from autodj.live.levels import LIVE_CEILING_DBTP
from autodj.mastering import true_peak_dbtp
from autodj.phrases import protect_entry, recording, select_exit
from autodj.preferences import pair_accepted


def phrase_pair(a, b, clip, p, previous, *, allow_stretch=True):
    """先保留已有的好入口，再在相邻一小节内寻找能唱完 A、唱全 B 的组合。"""
    if (p.get('accepted_recipe_reused') or p.get('instrumental_handoff')
            or p.get('vocal_extension_from') or pair_accepted(a.name, b.name)
            or p.get('tech') not in ('vocal_handoff', 'blend', 'bass_swap', 'vocal_echo_out')
            or p.get('body_bars', p['fade']) != p['fade']):
        return None
    entry = p.get('vocal_entry')
    start = p.get('b_vocal_start_sec')
    bar, delay = p['b_bar'], p.get('b_delay_sec', 0.)
    duration = bar * p['fade']
    if entry and (start is None or start < 0. or start + entry['rise_sec'] >= duration):
        return None
    catalog = recording(b, contextual=True)
    if 'timing' not in catalog:  # 人工目录、外部目录或本次没有开启 ASR
        return None
    origin = p['b_start'] - delay
    at = p['t_exit']
    old = p.get('vocal_exit')
    end = (old['phrase_end_sec'] - at) / p['ratio'] if old else p.get('a_vocal_end_sec')
    # 变速后只能增加人声。只补回横跨原关门点的同一句，不引入下一句。
    # 没有明确关门点的慢混只有原速下能精确替换旧包络。
    exits = []
    original_speed = abs(p['ratio'] - 1.) < tempo.BYPASS
    # 连唱时规划器没有找到停顿，会固定唱半小节再甩回声。只替换这种
    # 兜底出口，不能挪动有意安排的效果，也不能把下一整句带进来。
    echo = (p['tech'] == 'vocal_echo_out' and p.get('vocal_effect') == 'echo'
            and not old and end is not None and isclose(end, bar/2)
            and isclose(p.get('echo_tail_sec', 0.), bar/2) and p['fade'] >= 4)
    if ((not old or end >= 0.)
            and (echo or (not p.get('vocal_effect') and not p.get('echo_tail_sec')))
            and (original_speed or (end is not None and allow_stretch))):
        a_rows = recording(a, contextual=True)
        if 'timing' in a_rows:
            # 旧 ASR 会在从句前的逗号就收声。只续同一起音的合句，不能
            # 趁下一首还没开口多唱一句。人工目录没有 timing，保持原样。
            exits = [r for r in a_rows['exits'] if r['end'] >= at
                     and (not old or (r['at'] == old['phrase_start_sec']
                                      and r['end'] > old['phrase_end_sec'] + old['release_sec']))
                     and (end is None or r['at'] < at + end * p['ratio']
                          and at + (end + .08) * p['ratio'] <= r['end'] <= at + (end + bar) * p['ratio'])]
    expected = start if entry else (duration * .5 if p['tech'] == 'blend' else delay)
    choices = []
    for row in catalog['starts']:
        opening = row['at'] - row['lead'] - origin
        same = bool(entry and row['at'] == entry['source_sec'])
        if (opening < 0. or row['at'] - origin >= duration - .1
                or abs(opening - expected) > bar or (not same and row['lead'] < .04)):
            continue
        q = protect_entry(a, b, clip, p, starts=[row])
        if q['entry_uncertain'] or q['b_vocal_pickup_sec'] > max(bar / 2, p.get('b_vocal_pickup_sec', 0.)):
            continue
        tail = select_exit(a, q, previous, exits=exits, allow_echo=echo)
        if tail:
            q['vocal_exit'] = tail
            q['a_vocal_end_sec'] = (tail['phrase_end_sec'] - at) / p['ratio']
        else:
            # 没有可替换的尾句时，必须给原有 A 包络及效果尾音留足空间。
            release = old['release_sec'] / p['ratio'] if old else .08
            if end is None or opening < end + max(release + bar/4 + .06, p.get('echo_tail_sec', 0.)):
                continue
        # 已有完整入口不为更早开口而丢掉。只有能多保住 A 句尾才允许换句。
        choices.append(((not bool(tail), not same, abs(opening-expected)), q))
    if not choices:
        return None
    _, choice = min(choices, key=lambda item: item[0])
    if (choice.get('vocal_exit') == old and start is not None
            and abs(choice['b_vocal_start_sec'] - start) < 1e-6):
        return None
    return choice


def safe_levels(original, changed, sr, *, restored_tail=None):
    """比较两种真实整混。限制 400 ms 窗内的增减和新增峰值，不能靠再压伴奏来补救。"""
    if not np.all(np.isfinite(changed)) or not np.all(np.isfinite(original)):
        return False
    modified = np.flatnonzero(np.any(changed != original, axis=1))
    if not len(modified):
        return False
    # 不能让总线限幅器因补词而重新压低伴奏。两版改动处都须留有真峰余量。
    window = slice(max(0, modified[0] - 256), modified[-1] + 257)
    if any(true_peak_dbtp(audio[window]) >= LIVE_CEILING_DBTP for audio in (original, changed)):
        return False
    width = round(.4 * sr)
    indices = np.arange(0, len(original) - width + 1, max(1, round(.1 * sr)))

    def levels(audio):
        energy = np.r_[0., np.cumsum(np.sum(audio * audio, axis=1), dtype=float)]
        power = (energy[indices + width] - energy[indices]) / (width * 2)
        return 10. * np.log10(np.maximum(power, 1e-10))
    before, after = levels(original), levels(changed)
    if not len(indices) or np.any(before - after > 1.5):
        return False
    louder = after - before > 1.5
    if not np.any(louder):
        return True
    if restored_tail is None:
        return False
    # 已逐词复核的尾句可能原本只剩很轻的伴奏。只准填谷，补回后仍须
    # 低于原收声前一段的中位电平，不能在静音里凭空起声。
    start, stop = (round(t * sr) for t in restored_tail)
    prior = before[(indices >= start - 3 * width) & (indices + width <= start)]
    if (not 0 < start < stop <= len(original) or len(prior) < 3
            or np.any(before[louder] <= -50.) or np.any(after[louder] > np.median(prior) - 1.5)):
        return False
    # 400 ms 窗可能横跨句尾。把补词区还原后复测，窗外的变化仍须逐窗过关。
    outside = changed.copy()
    outside[start:stop] = original[start:stop]
    return bool(np.all(np.abs(levels(outside) - before) <= 1.5))
