"""核对两次 Live 渲染的真实交接与句界。输入同一曲序的浮点 WAV、cue 和各自的录音标注。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj.phrases import phrase_catalog_scope
from tools.check_vocal_phrases import SR, validate_entry, validate_exit
from tools.verify_mix import measure_levels

VOICE_FIELDS = {'vocal_entry', 'vocal_exit', 'b_vocal_start_sec', 'a_vocal_end_sec',
                'b_vocal_pickup_sec', 'entry_uncertain'}


def read_cue(wav):
    cue = json.loads(wav.with_suffix('.cue.json').read_text(encoding='utf-8'))
    transitions = cue['transitions']
    errors = []
    with phrase_catalog_scope(wav.with_suffix('.phrases.json')):
        for i, t in enumerate(transitions):
            # Live 缺证据时仍按原混播放。单列未标注数，不能冒充离线的仅伴奏。
            if not t.get('vocal_entry'):
                if t.get('vocal_exit'):
                    errors.append((i+1, '退出句没有可核对的下一句'))
                continue
            following = transitions[i+1] if i+1 < len(transitions) else None
            previous = transitions[i-1] if i and transitions[i-1].get('vocal_entry') else None
            errors.extend((i+1, e) for e in validate_entry(t, cue['clips'][i+1], following, cue['duration']))
            errors.extend((i+1, e) for e in validate_exit(t, cue['clips'][i], previous))
    if errors:
        raise ValueError(f'{wav} 句界错误 {errors}')
    return cue


def _same_until(a, b, end):
    if a.tell() > end or end > a.frames:
        raise ValueError('交接时间不单调')
    while a.tell() < end:
        count = min(SR * 10, end - a.tell())
        if not np.array_equal(a.read(count, dtype='float32'), b.read(count, dtype='float32')):
            raise ValueError(f'交接窗外波形不同，检查 {a.tell()/SR:.2f} 秒前的音频')


def _window_levels(audio, sr):
    power = np.r_[0., np.cumsum(np.mean(audio.astype(float)**2, axis=1))]
    win, hop = round(.4*sr), round(.1*sr)
    return 10*np.log10(np.maximum((power[win::hop] - power[:-win:hop]) / win, 1e-12))


def compare(before, after, excerpts=None):
    cues = [read_cue(w) for w in (before, after)]
    for key in ('order', 'clips', 'duration'):
        if cues[0][key] != cues[1][key]:
            raise ValueError(f'{key} 不一致，无法比较')
    with sf.SoundFile(before) as a, sf.SoundFile(after) as b:
        if not (a.frames == b.frames == round(cues[0]['duration']*SR)
                and a.samplerate == b.samplerate == SR and a.channels == b.channels == 2):
            raise ValueError('录音规格或帧数不一致')
        rows = []
        for i, (old, new) in enumerate(zip(*(c['transitions'] for c in cues), strict=True), 1):
            different = [k for k in old.keys() | new.keys() if k not in VOICE_FIELDS and old.get(k) != new.get(k)]
            if different:
                raise ValueError(f'#{i} 音乐参数变化 {different}')
            left, right = round(old['at']*SR), round(old['crossfade_end']*SR)
            if right > a.frames or right - left < round(.4 * SR):
                raise ValueError(f'#{i} 交接窗超出成品或不足 400 ms')
            _same_until(a, b, left)
            x, y = (f.read(right-left, dtype='float32') for f in (a, b))
            frames = np.flatnonzero(np.any(x != y, axis=1))
            row = dict(index=i, at=old['at'], changed_frames=len(frames),
                       max_400ms_db=float(np.max(np.abs(_window_levels(x, SR)-_window_levels(y, SR)))))
            for side, t, path in [('before', old, before), ('after', new, after)]:
                start = max(0, int((t['ramp_start'] - 11) * SR))
                pcm, sr = sf.read(path, start=start, stop=right+11*SR, dtype='float32')
                local = dict(t, **{k: t[k]-start/sr for k in ('ramp_start','at','crossfade_end')})
                levels = measure_levels(pcm, sr, local)
                row[side] = dict(entry=bool(t['vocal_entry']), exit=bool(t['vocal_exit']),
                                 opening=t['b_vocal_start_sec'], closing=t['a_vocal_end_sec'],
                                 jump=levels['jump'], rise=levels['entry_rise_db'])
                if len(frames) and excerpts:
                    excerpts.mkdir(parents=True, exist_ok=True)
                    sf.write(excerpts / f'{after.stem}-{i:02d}-{side}.wav',
                             pcm[max(0, left-start-6*sr):right-start+5*sr], sr, subtype='PCM_24')
            rows.append(row)
        _same_until(a, b, a.frames)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--excerpts', type=Path, help='按同一音量截取变化处，前留 6 秒、后留 5 秒')
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after, args.excerpts), indent=2))
