"""用各版整场截取的等长 WAV 生成可离线切换的试听页。"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def excerpt(row, side):
    part = row[side]
    path = Path(part['path'])
    cue = part['transition']
    audio, sr = sf.read(path, dtype='float32', always_2d=True)
    if len(audio) != round((part['end'] - part['start']) * sr):
        raise ValueError(f'摘录长度与记录不符 {path}')
    peaks = [round(float(np.abs(block).max()), 3) for block in np.array_split(audio, 184)]
    entry = cue.get('vocal_entry') or {}
    voice = entry.get('mix_sec')
    return dict(version=part['version'], start=part['start'], duration=len(audio)/sr,
                label=part.get('label', cue['to']), peaks=peaks,
                at=cue['at']-part['start'], rhythm=cue['rhythm_at']-part['start'],
                instrumental=entry.get('evidence') == 'instrumental',
                voice=voice-part['start'] if voice is not None and part['start'] <= voice < part['end'] else None,
                audio=base64.b64encode(path.read_bytes()).decode('ascii'))


def comparison(manifest, index):
    rows = json.loads(Path(manifest).read_text(encoding='utf-8'))
    row = next((r for r in rows if r['index'] == int(index)), None)
    if not row:
        raise ValueError(f'找不到第 {index} 处交接 {manifest}')
    a, b = (excerpt(row, key) for key in ('before', 'after'))
    if abs(a['at']-b['at']) > 1/44100 or a['duration'] != b['duration']:
        raise ValueError(f'第 {index} 处两段摘录需要等长且按交接点对齐')
    return dict(title=row.get('pair', row['after']['transition']['from']),
                note=row.get('note', ''), parts=[a, b])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', nargs=2, action='append', metavar=('MANIFEST', 'INDEX'), required=True)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    pairs = [comparison(*entry) for entry in args.pair]
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    # JSON is embedded in a script element. Escape markup in source filenames.
    data = json.dumps(pairs, ensure_ascii=False).replace('<', chr(92) + 'u003c')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(template.replace('<!--COMPARISONS-->', data), encoding='utf-8')


if __name__ == '__main__':
    main()
