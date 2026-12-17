"""在排序前比较候选片段的鼓型和伴奏。只筛出本批中持续孤立的录音。"""
from __future__ import annotations

import numpy as np
from scipy import fft, signal

from autodj import cache
from autodj.analyze.genre import (GENRE_ISOLATION_THRESHOLD, genre_distance,
                                  populate_genre_features)
from autodj.analyze.stems import STEM_VERSION, slice_stems
from autodj.preferences import clean_name, preferences_enabled, set_preferences
from autodj.sequence import MAX_NEIGHBOR_LOG2, filter_incompatible, tempo_distance

MIN_BATCH = 12
FEATURES = ('kick_on_beat', 'kick_off_beat', 'high_hits_per_beat', 'high_on_beat_share',
            'high_sustain', 'other_db', 'bass_db', 'presence_db', 'brightness_db')
# 防止同质歌单里微小的差异被除以接近零的 MAD 放大。
MIN_SCALE = np.array([.16, .20, .45, .15, .025, 4., 3., 3., 3.])


def _features(stems, sr, edges, gain):
    """8 小节。鼓轨量强起音，整个伴奏量频带占比。所有电平先乘逐曲增益。"""
    drums, bass, other = (stems[k] * gain for k in ('drums', 'bass', 'other'))
    bed = drums + bass + other
    power = np.array([np.mean(x*x) for x in (bed, drums, other, bass)])
    if not np.isfinite(power).all() or power[0] < 1.e-7 or power[1] < power[0]*.001:
        return None
    hop, size = round(sr*.01), round(sr*.046)
    win = np.hanning(size).astype('f')
    freq = fft.rfftfreq(size, 1./sr)

    def spectrum(x):
        frames = np.lib.stride_tricks.sliding_window_view(x.mean(axis=1), size)[::hop]
        return np.abs(fft.rfft(frames * win, axis=1))

    spec = spectrum(drums)
    times = edges[0] + (np.arange(len(spec))*hop + size/2)/sr
    beats = np.interp(times, edges, 4*np.arange(len(edges)))
    count = 4 * (len(edges)-1)

    def hits(lo, hi):
        band = spec[:, (freq >= lo) & (freq < hi)]
        flux = np.linalg.norm(np.maximum(band[3:]-band[:-3], 0.), axis=1)
        peaks, _ = signal.find_peaks(flux, distance=9, height=.55*np.quantile(flux, .97))
        strengths = flux[peaks]
        phase = beats[peaks+2]
        on = np.abs(phase-np.rint(phase)) < .108
        return on, strengths, np.linalg.norm(band, axis=1)

    kicks, _, _ = hits(25., 150.)
    highs, strength, env = hits(3200., 9500.)
    if len(highs) < 4 or len(kicks) < 3:
        return None
    texture = spectrum(bed)
    bands = [np.mean(np.sum(texture[:, (freq >= lo) & (freq < hi)]**2, axis=1))
             for lo, hi in ((25, 150), (150, 600), (600, 3200), (3200, 9500))]
    if sum(bands) <= 1.e-9:
        return None
    return np.r_[kicks.sum()/count, (~kicks).sum()/count, len(highs)/count,
                 strength[highs].sum()/max(strength.sum(), 1.e-9),
                 np.quantile(env, .2)/max(np.quantile(env, .9), 1.e-9),
                 10*np.log10(np.maximum(power[2:]/power[0], 1.e-6)),
                 10*np.log10(np.maximum(np.array(bands[2:])/sum(bands), 1.e-6))]


def sample_windows(track, clip, gain):
    """在候选片段前、中、后取样。只缓存录音的原始特征，换一批歌重新比较。"""
    from autodj.pipeline import _algo_version

    path = getattr(track, 'source_path', None)
    if path is None or track.sr != 44100:
        return []
    bars = track.grid.bars
    bars = bars[(bars >= clip.start-1.e-5) & (bars <= clip.end+1.e-5)]
    if len(bars) < 25:
        return []
    version = _algo_version(STEM_VERSION, _features, sample_windows)
    salt = cache.fingerprint(bars, [gain])
    cached = cache.load(path, 'style', version, salt)
    if cached is not None:
        return cached[0]['features']
    values = []
    for start in np.linspace(0, len(bars)-9, 5).round().astype(int):
        edges = bars[start:start+9]
        if not track.grid.tempo_stable(edges[0], edges[-1]):
            continue
        stems = slice_stems(path, track.audio, track.sr, edges[0], edges[-1])
        v = _features(stems, track.sr, edges, gain)
        if v is not None and np.isfinite(v).all():
            values.append(v)
    cache.save(path, 'style', version, {'features': np.asarray(values)}, salt=salt)
    return values


def _rms(x):
    return np.sqrt(np.mean(x**2, axis=-1))


def compare_windows(samples):
    """批次中位数和三个近邻都远，且多个窗口同向异常，才考虑移出。"""
    valid = [i for i, windows in enumerate(samples) if len(windows) >= 4]
    if len(valid) < MIN_BATCH:
        return {}
    x = np.array([np.median(samples[i], axis=0) for i in valid])
    center = np.median(x, axis=0)
    scale = np.maximum(1.4826*np.median(abs(x-center), axis=0), MIN_SCALE)
    z = np.clip((x-center)/scale, -4., 4.)
    # 逐首只留三个近邻，避免为整座曲库分配 N × N × 9 个浮点数。
    near = np.empty((len(z), 3), dtype=int)
    distance = np.empty_like(near, dtype=float)
    for k, point in enumerate(z):
        row = _rms(z - point)
        row[k] = np.inf
        nearest = np.argpartition(row, 2)[:3]
        near[k] = nearest[np.argsort(row[nearest])]
        distance[k] = row[near[k]]
    isolation = distance.mean(axis=1)
    median = np.median(isolation)
    threshold = max(1.25, median + 1.75 * 1.4826 * np.median(abs(isolation-median)))
    result = {}
    for k, i in enumerate(valid):
        rhythm, tone = _rms(z[k, :5]), _rms(z[k, 5:])
        local = np.clip((np.asarray(samples[i])-center)/scale, -4., 4.)
        # 要和该曲的异常方向一致。只在一个桥段发生的变化不代表整首。
        agreement = np.mean(local*z[k], axis=1) / max(_rms(z[k]), 1.e-6)
        votes = int(np.count_nonzero(agreement >= 1.35))
        isolated = isolation[k] >= threshold and distance[k, 0] > 1.1
        outlier = isolated and rhythm >= 1.5 and tone >= 1. and _rms(z[k]) >= 1.7 and votes >= 3
        result[i] = dict(audio_outlier=bool(outlier), review=bool(isolation[k] >= threshold*.85),
                         windows=len(local), votes=votes, rhythm=float(rhythm), tone=float(tone),
                         isolation=float(isolation[k]), threshold=float(threshold),
                         neighbors=[valid[j] for j in near[k]],
                         features=dict(zip(FEATURES, x[k].tolist())))
    return result


def select_tracks(analyses, *, clips=None, gains=None, style_filter=True, report=None):
    """所有决策保留输入下标。音频判定独立于点名排除和认可保护，便于复查。"""
    from autodj.clip import choose_clip
    from autodj.render import _match_gains

    excluded, protected = set_preferences(analyses)
    stats, samples = {}, []
    if style_filter and len(analyses) >= MIN_BATCH:
        if clips is None:
            # 只做一次代表性选段，不跟随目标时长的迭代反复删歌。
            clips = [choose_clip(a, 150.) for a in analyses]
        if gains is None:
            gains = _match_gains(analyses, clips)
        samples = [sample_windows(a, c, g)
                   for a, c, g in zip(analyses, clips, gains, strict=True)]
        stats = compare_windows(samples)
    automatic = {i for i, row in stats.items() if row['audio_outlier']}
    # 差异遍布多首时交给复核，避免替用户选定一个流派。
    ambiguous = len(automatic)*5 > len(stats)
    removed = excluded | (set() if ambiguous else automatic - protected)
    candidates = [i for i in range(len(analyses)) if i not in removed]
    if len(candidates) < 2:
        raise ValueError('筛选后不足两首，无法安排衔接')
    # 先做风格筛选，再检查真实剩余的速度邻居。
    kept, dropped = filter_incompatible([analyses[i] for i in candidates])
    speed = {candidates[i]: (r, candidates[j]) for i, r, j in dropped}
    after_speed = [candidates[i] for i in kept]

    # 速度-曲风联合相容性检查：一首歌即使 BPM 有邻居，若在其全部可接拍速度邻居
    # (±10% 内) 中找不到任何曲风相容的同伴（如 R&B-Slow Creepin' 仅邻 HardTrap
    # Ric Flair Drip 与 BounceRap Not Like Us），强行拼进 Mix 仍会听起来曲风撕裂。
    genre_infos = populate_genre_features(analyses) if style_filter else [None] * len(analyses)
    genre_stats: dict[int, dict] = {}
    genre_outliers: set[int] = set()
    if style_filter and len(after_speed) >= MIN_BATCH:
        for i in after_speed:
            if genre_infos[i] is None:
                continue
            tn = [j for j in after_speed if j != i and genre_infos[j] is not None
                  and tempo_distance(analyses[i].grid.bpm, analyses[j].grid.bpm) <= MAX_NEIGHBOR_LOG2]
            if not tn:
                continue
            pairs = [(genre_distance(analyses[i], analyses[j]), j) for j in tn]
            pairs = [(d, j) for d, j in pairs if d is not None]
            if not pairs:
                continue
            best_d, best_j = min(pairs, key=lambda x: x[0])
            genre_stats[i] = {
                "genre": genre_infos[i]["genre"],
                "vocal_tonal": genre_infos[i].get("vocal_tonal"),
                "best_tempo_genre_dist": round(float(best_d), 3),
                "best_tempo_genre_neighbor": clean_name(analyses[best_j].name),
                "tempo_neighbors": len(tn),
            }
            if best_d >= GENRE_ISOLATION_THRESHOLD:
                genre_outliers.add(i)

    # 同样遵守 20% 护栏与 protected 认可保护：差异遍布多首时只提示不自动踢歌。
    total_auto = (len(removed - excluded) + len(genre_outliers - protected))
    genre_ambiguous = (total_auto * 5 > len(analyses))
    genre_removed = set() if genre_ambiguous else (genre_outliers - protected)
    if genre_removed and len(after_speed) - len(genre_removed) >= 2:
        final_kept = [i for i in after_speed if i not in genre_removed]
    else:
        genre_removed = set()
        final_kept = after_speed

    rows = []
    for i, a in enumerate(analyses):
        row = dict(index=i, track=clean_name(a.name), protected=i in protected,
                   pcm_sha256=getattr(a, 'pcm_sha256', None),
                   **stats.get(i, {}), **genre_stats.get(i, {}))
        if genre_infos[i] is not None and 'genre' not in row:
            row['genre'] = genre_infos[i]['genre']
        if samples:
            row['sample_clip'] = [float(clips[i].start), float(clips[i].end)]
            row['windows'] = len(samples[i])
        if i in excluded:
            reason = 'set_feedback'
        elif i in removed:
            reason = 'style'
        elif i in speed:
            reason = 'tempo'
            row['tempo_change'], row['tempo_neighbor'] = speed[i]
        elif i in genre_removed:
            reason = 'genre'
        elif row.get('review') or i in genre_outliers:
            reason = 'protected' if i in protected else 'review'
        else:
            reason = 'keep'
        row.update(reason=reason, kept=i in final_kept)
        if not row['kept']:
            if reason == 'genre':
                g_lbl = row.get('genre', '?')
                gd = row.get('best_tempo_genre_dist', 0.0)
                print(f"  · 本场跳过 {row['track']}（曲风与同速曲目不搭：{g_lbl}，最近同速曲风距离 {gd:.2f}）", flush=True)
            else:
                label = {'style': '律动与伴奏离群', 'set_feedback': '本场试听反馈', 'tempo': '速度不合'}
                print(f"  · 本场跳过 {row['track']}（{label[reason]}）", flush=True)
        rows.append(row)
    if report is not None:
        report.update(style_filter=style_filter, preferences_enabled=preferences_enabled(),
                      measured=len(stats), ambiguous=ambiguous or genre_ambiguous, tracks=rows)
    return final_kept
