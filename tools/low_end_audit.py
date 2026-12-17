"""按真实 cue 窗口核对低频分轨归属,不把分轨比例当听感质量分。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autodj import blend
from autodj.analyze.stems import slice_stems
from autodj.cli import _clean
from autodj.clip import Clip
from autodj.pipeline import analyze_all
from autodj.render import _match_gains, vocal_lift


def band_db(audio: np.ndarray, sr: int, ceiling: float = 180.) -> float:
    """Hann 窗内 <ceiling Hz 的功率,双声道分别量后平均,不用 mid 消除侧声。"""
    if len(audio) < 4:
        return -120.
    window = np.hanning(len(audio))
    fft = rfft(audio.astype(float) * window[:, None], axis=0)
    power = np.abs(fft)**2
    power[1:-1 if len(audio) % 2 == 0 else None] *= 2.
    keep = rfftfreq(len(audio), 1./sr) < ceiling
    rms2 = float(np.mean(np.sum(power[keep], axis=0)) / (len(audio)*np.sum(window**2)))
    return float(10*np.log10(max(rms2, 1e-12)))


def controls() -> dict:
    """同一波形换分轨标签的对照,以及 LR4 幅频平坦不等于原波形重构的对照。"""
    sr, n = 44100, 4*44100
    t = np.arange(n)/sr
    mono = .12*np.sin(2*np.pi*55*t) + .02*np.sin(2*np.pi*3500*t)
    audio = np.column_stack((mono, mono)).astype(np.float32)
    env = blend.envelopes(n, sr=sr, mode='bass_swap', swap=.5)
    by_label, hybrid = {}, {}
    first = slice(int(.15*n), int(.35*n))  # 低频交接前,A仍负责低频
    for label in ('bass', 'drums', 'other'):
        stems = {k: np.zeros_like(audio) for k in ('vocals', 'bass', 'drums', 'other')}
        stems[label] = audio.copy()
        stems['drums'] = blend.drums_open(stems['drums'], sr, handoff=.5)
        mixed = blend.apply(stems, 'b', env, n)
        by_label[label] = band_db(mixed[first], sr)
        unfiltered = {k: np.zeros_like(audio) for k in ('vocals', 'bass', 'drums', 'other')}
        unfiltered[label] = audio.copy()
        hybrid[label] = band_db(blend.apply_hybrid(unfiltered, 'b', env, n, sr)[first], sr)
    lp = signal.butter(2, 180., fs=sr, output='sos')
    hp = signal.butter(2, 180., btype='highpass', fs=sr, output='sos')
    frequencies = np.geomspace(20., 20000., 1024)
    _, lo = signal.sosfreqz(lp, worN=frequencies, fs=sr)
    _, hi = signal.sosfreqz(hp, worN=frequencies, fs=sr)
    summed = lo**2 + hi**2  # LR4:同类型二阶 Butterworth 串联两次
    reconstructed = signal.sosfilt(lp, signal.sosfilt(lp, audio, axis=0), axis=0)
    reconstructed += signal.sosfilt(hp, signal.sosfilt(hp, audio, axis=0), axis=0)
    err = reconstructed[sr:].astype(float)-audio[sr:]
    residual = 10*np.log10(np.mean(err**2)/np.mean(audio[sr:].astype(float)**2))
    return {'identical_source_low_db': band_db(audio[first], sr),
            'legacy_pre_handoff_low_db_by_label': by_label,
            'hybrid_pre_handoff_low_db_by_label': hybrid,
            'lr4_sum_max_magnitude_error_db': float(np.max(np.abs(20*np.log10(np.abs(summed))))),
            'lr4_sum_vs_dry_residual_dbr': float(residual)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cue', type=Path)
    ap.add_argument('--source', type=Path, default=Path('music_sum_wav'))
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    cue = json.loads(args.cue.read_text())
    by_name = {_clean(p.stem): p for p in args.source.glob('*.wav')}
    paths = [by_name[n] for n in cue['order']]
    analyses = analyze_all(paths, 44100, verbose=False)
    clips = [Clip(**{k: c[k] for k in ('start', 'end', 'bars', 'energy')}) for c in cue['clips']]
    gains = _match_gains(analyses, clips)
    balance = vocal_lift(analyses, clips)
    rows = []
    for i, transition in enumerate(cue['transitions']):
        windows = [('A', i, transition['a_window'][1]-transition['a_fade_sec'], transition['a_window'][1]),
                   ('B', i+1, *transition['b_window'])]
        for side, k, start, end in windows:
            track = analyses[k]
            stems = slice_stems(paths[k], track.audio, track.sr, start, end)
            factor = gains[k]*10**(balance[k][1]/20.)
            nonvocal = stems['bass'] + stems['drums'] + stems['other']
            stem_db = {name: band_db(stems[name]*factor, track.sr)
                       for name in ('bass', 'drums', 'other')}
            total = band_db(nonvocal*factor, track.sr)
            outside = band_db((stems['drums']+stems['other'])*factor, track.sr)
            idx = track.curves.bars_in(start, end)
            raw_drums = float(np.median(track.curves.drums_db[idx])) if len(idx) else -120.
            rows.append({'transition': i+1, 'side': side, 'track': _clean(track.name),
                         'window': [start, end], 'gain_db': float(20*np.log10(factor)),
                         'nonvocal_low_db': total, 'stem_low_db': stem_db,
                         'outside_bass_low_relative_db': outside-total,
                         'raw_drums_median_db': raw_drums})
    meta = {'cue': str(args.cue), 'band_hz': [0, 180], 'windows': rows, 'controls': controls(),
            'level_scope': 'Source stems with real clip gains and instrumental balance; '
                           'excludes render segment correction and final global normalization. '
                           'Allocation evidence, not a listening quality score.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')
    print(f'Checked {len(rows)} actual source windows; wrote {args.output}')
    print(json.dumps(meta['controls'], ensure_ascii=False, indent=2))
    print('Windows with bass stem >=12dB below nonvocal low end:')
    for row in rows:
        if row['stem_low_db']['bass'] < row['nonvocal_low_db']-12:
            print(f"#{row['transition']:02} {row['side']} {row['track'][:40]} "
                  f"low={row['nonvocal_low_db']:.1f} bass={row['stem_low_db']['bass']:.1f} "
                  f"drums={row['stem_low_db']['drums']:.1f} other={row['stem_low_db']['other']:.1f}")


if __name__ == '__main__':
    main()
