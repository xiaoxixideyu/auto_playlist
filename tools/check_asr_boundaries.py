"""按录音指纹对照已有句界，测旧时序和上下文选句的候选覆盖率。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import io
from autodj.analyze.asr_phrases import extract_track_asr_phrases
from autodj.types import pcm_fingerprint


def evaluate(source: Path, reference: Path):
    catalog = json.loads(reference.read_text(encoding='utf-8'))
    if catalog['sample_rate'] != io.SAMPLE_RATE:
        raise ValueError('参考目录采样率不一致')
    pending = dict(catalog['recordings'])
    rows = []
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.suffix.lower() not in io.AUDIO_SUFFIXES:
            continue
        audio = io.load_audio(path, io.SAMPLE_RATE)
        fingerprint = pcm_fingerprint(audio)
        record = pending.pop(fingerprint, None)
        if not record:
            continue
        # 明确绕过人工目录，旧版和新版共用同一份转写、同一条人声包络。
        track = SimpleNamespace(source_path=path, audio=audio, sr=io.SAMPLE_RATE,
                                pcm_sha256=fingerprint)
        result = extract_track_asr_phrases(track)
        row = {'sha256': fingerprint}
        for group, field in [('starts', 'at'), ('exits', 'end')]:
            row[group] = {name: sorted(v[field] for v in marks.get(group, []))
                          for name, marks in [('reference', record), ('before', result['timing']),
                                              ('after', result)]}
        rows.append(row)
        print(f'{len(rows)}/{len(catalog["recordings"])}  {path.stem[:32]}', file=sys.stderr)
    if pending:
        raise ValueError(f'缺 {len(pending)} 首参考录音或解码指纹不一致')
    return rows


def matches(reference, times, tolerance, shift=0.):
    """按时间从左到右一一配对，每个候选只计一次。"""
    count = j = 0
    for t in reference:
        while j < len(times) and times[j] < t + shift - tolerance:
            j += 1
        if j < len(times) and times[j] <= t + shift + tolerance:
            count += 1
            j += 1
    return count


def summarize(rows):
    result = {}
    for group in ('starts', 'exits'):
        items = [r[group] for r in rows]
        summary = {'reference': sum(len(r['reference']) for r in items)}
        for method in ('before', 'after'):
            summary[method] = {'candidates': sum(len(r[method]) for r in items)}
            for eps in (.1, .15, .25, .35, .5):
                summary[method][str(eps)] = {
                    label: sum(matches(r['reference'], r[method], eps, shift) for r in items)
                    for label, shift in [('hits', 0.), ('minus_1s', -1.), ('plus_1s', 1.)]}
        result[group] = summary
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    records = evaluate(args.source, args.reference)
    print(json.dumps({'summary': summarize(records), 'recordings': records}, indent=2))
