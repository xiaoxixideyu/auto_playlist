"""逐处对照成品。区分交接时的短时突增、落定后的十秒跳变和后续音量漂移。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyloudnorm
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autodj.handoff import short_peak_audio
from tools.verify_mix import _median_db, boundary_click, crossfade_end, jump_p90, measure_levels


def audit(wav: Path) -> list[dict]:
    meta = json.loads(wav.with_suffix('.cue.json').read_text())
    rows = []
    transitions = meta['transitions']
    with sf.SoundFile(wav) as f:
        sr = f.samplerate
        meter = pyloudnorm.Meter(sr)
        if abs(len(f) - sr * meta['duration']) > 1:
            raise ValueError('音频和 cue 长度不符')
        for i, t in enumerate(transitions):
            # 后续观测可以进入下一次渐变速，此时仍只有 B。不可跨到下一首歌。
            end = crossfade_end(t)
            limit = transitions[i+1]['at'] if i+1 < len(transitions) else meta['duration']
            offset = max(0, int(t.get('ramp_start', t['at'])) - 11)
            f.seek(offset * sr)
            y = f.read(round((min(end + 31., limit)-offset) * sr), dtype='float32')
            loc = {**t, 'crossfade_end': end-offset, 'at': t['at']-offset}
            if t.get('ramp_start') is not None:
                loc['ramp_start'] = t['ramp_start'] - offset
            levels = measure_levels(y, sr, loc)
            at, stop = loc['at'], loc['crossfade_end']
            def part(a, b):
                return y[max(0, round(a * sr)):round(b * sr)]
            def loudness(start):
                return meter.integrated_loudness(part(start, start+10.).astype(np.float64))
            ref = loudness(at-10.)
            levels_rms, levels_lu = [], []
            for j in range(3):
                start = stop + 10*j
                if start + 10. > len(y)/sr + 1./sr:
                    break
                levels_rms.append(_median_db(y, sr, start, start+10.) - levels['pre_xf'])
                levels_lu.append(loudness(start) - ref)
            seams = {key: boundary_click(y, sr, loc[key])
                     for key in ('ramp_start', 'at', 'crossfade_end') if loc.get(key) is not None}
            pre = short_peak_audio(part(at-4., at), sr)
            rows.append(dict(index=i+1, at=t['at'], pair=f"{t['from']} → {t['to']}",
                             tech=t['tech'], jump=levels['jump'], entry=levels['entry_rise_db'],
                             peak_rise=short_peak_audio(part(at, stop), sr)-pre,
                             pre_db=levels['pre_xf'], pre_lufs=ref, delta_db=levels_rms,
                             delta_lu=levels_lu, seams=seams,
                             peak=float(abs(part(at, stop)).max()),
                             first_word=t.get('vocal_entry', {}).get('source_sec')
                             if t.get('vocal_entry') else None))
    return rows


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    jumps = [r['jump'] for r in rows]
    late = [r for r in rows if len(r['delta_lu']) == 3]
    result = dict(count=len(rows), jump_mean_db=np.mean(jumps), jump_p90_db=jump_p90(jumps),
                  jump_max_db=max(jumps), entry_max_db=max(r['entry'] for r in rows),
                  entry_over_3=sum(bool(r['entry'] > 3.) for r in rows),
                  seam_alerts=sum(int(bad) for r in rows for bad, step in r['seams'].values()),
                  full_30s=len(late))
    if late:
        for key in ['delta_db', 'delta_lu']:
            m = np.array([r[key] for r in late])
            result[key] = dict(mean_abs=np.abs(m).mean(axis=0).tolist(),
                               worst_abs=np.abs(m).max(axis=0).tolist(),
                               worst_drift=float(np.max(np.abs(m[:, 2]-m[:, 0]))))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wav', type=Path)
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()
    rows = audit(args.wav)
    print('编号  入口  窗峰值  退出dB  退出LUFS   ΔdB 0/10/20s        ΔLU 0/10/20s')
    for r in rows:
        vals = [r[k] for k in ['entry', 'peak_rise', 'pre_db', 'pre_lufs']]
        print(f"{r['index']:2}", *(f'{v:6.2f}' for v in vals+ r['delta_db']+ r['delta_lu']))
    half = len(rows) // 2
    groups = {'all': summary(rows), 'first': summary(rows[:half]), 'second': summary(rows[half:])}
    print(json.dumps(groups, ensure_ascii=False, default=float))
    if args.json:
        args.json.write_text(json.dumps(dict(rows=rows, groups=groups), ensure_ascii=False,
                                        indent=2, default=float, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
