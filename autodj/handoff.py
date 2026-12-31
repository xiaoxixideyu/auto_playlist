"""过渡中的节奏交接和短句时序。"""

import numpy as np

from autodj.io import to_mono


def rhythm_break_cost(curves, at, bar, fade_sec, gain_db):
    """前面有稳定拍点，A 却在交接窗内进入持续空拍。短停顿和本来就轻的段落放行。

    不仅检查连续 ≥2 小节空拍，也按物理时长检查慢速双倍拍（如 60 BPM，1 小节即 3.9 秒）
    的整小节撤鼓：在 2:1 八度折叠交接里，1 个 3.9s 的 A 撤鼓小节正好把 B 延迟入场后的
    低频/鼓爬坡段拖进 -50 dB 黑洞（如 20 Min → The Box）。
    """
    count = round(fade_sec / bar)
    idx = curves.take(at, count)
    if len(idx) < 2 or idx[0] < 3:
        return 0.
    rhythm = curves.rhythm()
    before = float(np.median(rhythm[idx[0]-3:idx[0]])) + gain_db
    if before < -21.:
        return 0.
    weak = rhythm[idx] + gain_db < min(-30., before - 12.)
    gaps = np.flatnonzero(weak[:-1] & weak[1:])
    if len(gaps) and gaps[0] <= count / 2:
        # 只计算交接中心前后缺少支撑的部分。越早停鼓，越需要换一个出口。
        return 3. + 2. * (1. - 2. * float(gaps[0]) / count)
    # 2:1 八度折叠（如 A 60 BPM 单小节 3.9s 对 B 120 BPM，整个交接窗在 A 侧仅占 2 小节）：
    # 单个完整撤鼓小节就已经吃掉整整 50% 交接时长（≥3.2s），会把延迟入场的 B 拖进深黑洞。
    # 正常 4 小节交接里的单小节过门（25% 占比）仍放行。
    if count <= 2 and bar >= 3.2 and np.any(weak):
        first_weak = int(np.flatnonzero(weak)[0])
        return 3. + 1.5 * (1. - float(first_weak) / max(count, 1))
    return 0.


def rhythm_handoff(a, b, plan, swap, ga_db, gb_db):
    """A 多托一小节的两种情况，B 的重鼓还没来，或 B 的首句刚好能落在 A 上。

    只移动节奏，主唱、旋律与总时长不动。最后至少留一小节给 B。
    """
    fade = plan['fade']
    if (plan['tech'] not in ('blend', 'bass_swap', 'vocal_handoff') or fade < 4
            or plan.get('accepted_recipe_reused') or 'swap' in plan):
        return swap
    if 'rhythm_bars' in plan:
        pivot = plan['rhythm_bars']
        if type(pivot) is not int or not swap*fade <= pivot <= fade-1:
            raise ValueError('延留必须落在有效小节线上，并留出新歌的最后一小节')
        return pivot / fade
    pivot = round(swap * fade)
    delay = plan.get('b_delay_sec', 0.) / plan['b_bar']
    if (pivot + 2 > fade or abs(delay - round(delay)) > 1e-6 or delay >= pivot
            or abs(pivot - swap * fade) > 1e-6):
        return swap
    # A 的原曲小节可能是 B 的两倍或一半。检查延长后仍会播放的所有小节，
    # 整数个小节的换算先消除网格抖动，再对末尾的半个小节向上取整。
    a_count = round(plan.get('a_fade_sec', fade * plan['a_bar']) / plan['a_bar'])
    need = (a_count * (pivot + 1) + fade - 1) // fade
    played = pivot + 1 - round(delay)
    ia, ib = a.take(plan['t_exit'], need), b.take(plan['b_start'], played + 1)
    if not need or len(ia) < need or len(ib) < played + 1:
        return swap
    support = float(np.min(a.rhythm()[ia])) + ga_db
    incoming = b.rhythm()[ib] + gb_db
    if support < -20. or not np.isfinite(support) or not np.all(np.isfinite(incoming)):
        return swap
    # 轻伴奏先行，等到 B 真正起鼓再交。原有弱鼓路径不依赖歌词标注。
    if (max(incoming[:-1]) <= min(-21., support - 7.)
            and (incoming[-1] <= -21. or incoming[-1] >= incoming[-2] + 5.)):
        return (pivot + 1) / fade

    # 只在两侧一直有拍、B 没有明显新重拍时让第一句唱在 A 的律动上。
    # 句首落在原换边后的前两拍，且句尾恰好在下一条小节线附近。
    # 留白更长的伴奏先行、已经唱在 A 上的字头都保留原编排。
    phrase = plan.get('vocal_entry') or {}
    if (phrase.get('evidence') == 'phrase_catalog' and not plan.get('entry_uncertain')
            and not plan.get('instrumental_handoff') and not plan.get('vocal_effect')
            and np.min(incoming) >= -24. and np.ptp(incoming) < 5.
            and np.max(incoming) <= support + 3.):
        bar = plan['b_bar']
        origin = plan['b_start'] - plan.get('b_delay_sec', 0.)
        anchor = origin + pivot * bar
        if (anchor <= phrase['source_sec'] <= anchor + .5 * bar
                and abs(phrase['phrase_end_sec'] - (anchor + bar)) <= .25 * bar):
            return (pivot + 1) / fade
    return swap


def vocal_events(curves, start: float, end: float, lift_db: float = 0.,
                  floor_db: float = -35.) -> dict:
    """逐帧记录起音/当前短句收尾,单帧尖峰不算起句。不是歌词语义识别。"""
    empty = {'active': False, 'phase': 'unknown', 'onset_sec': None,
             'release_sec': None, 'last_sec': None}
    if len(curves.frame_t) < 8:
        return empty
    idx = np.flatnonzero((curves.frame_t >= start) & (curves.frame_t < end))
    if len(idx) < 4:
        return empty
    hop = float(np.median(np.diff(curves.frame_t[idx])))
    if hop <= 0.:
        return empty
    threshold = max(-45., float(np.percentile(curves.frame_vocal, 95))-12., floor_db-lift_db)
    active = curves.frame_vocal[idx] > threshold
    edges = np.r_[0, 1+np.flatnonzero(np.diff(active)), len(idx)]
    runs = [(j,k) for j,k in zip(edges[:-1],edges[1:])
            if active[j] and (k-j)*hop >= .1-1e-6]
    if not runs:
        return {**empty, 'phase': 'absent'}
    first, last = runs[0][0], runs[-1][1]-1
    onset = max(0., float(curves.frame_t[idx[first]]-hop/2.-start))
    final = max(0., float(curves.frame_t[idx[last]]+hop/2.-start))
    release = vocal_release(curves, start, max(0., end-start-.35))
    phase = ('delayed' if onset >= .4 else
             'clearing' if final < end-start-.35 else 'sustained')
    return {'active': True, 'phase': phase, 'onset_sec': onset,
            'release_sec': release, 'last_sec': final}


def vocal_release(curves, start: float, max_wait: float) -> float | None:
    """返回 start 后当前短句的第一个持续空隙(本地秒数),无证据则 None。

    使用该曲自己的活跃人声电平作参考。窗口中位数会漏掉末尾半秒的词,
    所以从出口前 0.4 秒逐帧扫描,空隙须持续至少 0.35 秒。
    """
    if len(curves.frame_t) < 8:
        return None
    threshold = max(-45.0, float(np.percentile(curves.frame_vocal, 95)) - 12.0)
    idx = np.flatnonzero((curves.frame_t >= start - 0.4)
                         & (curves.frame_t <= start + max_wait + 0.35))
    if len(idx) < 8:
        return None
    hop = float(np.median(np.diff(curves.frame_t[idx])))
    gap = max(2, int(np.ceil(0.35 / max(hop, 1e-3))))
    active = curves.frame_vocal[idx] > threshold
    for j in range(len(idx) - gap + 1):
        # 一帧残留不能拆掉整段空隙,一帧尖峰也不能被当成新一句。
        if not active[j] and np.count_nonzero(active[j:j+gap]) <= 1:
            end = max(0.0, float(curves.frame_t[idx[j]] - start))
            if end <= max_wait:
                return end
    return None


def vocal_present_near_exit(curves, start: float) -> bool:
    if len(curves.frame_t) < 8:
        return False
    threshold = max(-45.0, float(np.percentile(curves.frame_vocal, 95)) - 12.0)
    edge = curves.frames_in(start - 0.4, start + 0.2)
    return len(edge) >= 3 and np.count_nonzero(edge > threshold) >= 3


def vocal_pickup(curves, start: float, max_pickup: float) -> tuple[float, float] | None:
    """保留 downbeat 前已经开始的短句,返回(提前秒数,前置空隙长度)。

    小节头不是词句头。只有能回溯到持续空隙时才补起音;不能把任意活跃人声
    的中间当开头。提前 100ms 从空隙内起播,淡入不碰到首字。
    """
    if len(curves.frame_t) < 8 or max_pickup <= 0.0:
        return None
    threshold = max(-45.0, float(np.percentile(curves.frame_vocal, 95)) - 12.0)
    edge = curves.frames_in(start - .15, start)
    if len(edge) and not np.any(edge > threshold):
        return 0.0, 0.0  # 源入口本来就在空隙里
    hop = float(np.median(np.diff(curves.frame_t)))
    idx = np.flatnonzero((curves.frame_t >= start - max_pickup - .5)
                         & (curves.frame_t < start))
    if len(idx) < 8:
        return None
    quiet = curves.frame_vocal[idx] <= threshold
    edges = np.r_[0, 1 + np.flatnonzero(np.diff(quiet)), len(idx)]
    for j, k in reversed(list(zip(edges[:-1], edges[1:]))):
        if not quiet[j] or k == len(idx) or (k - j) * hop < .35 - 1e-6:
            continue
        onset = float(curves.frame_t[idx[k]] - hop / 2)
        pickup = start - (onset - .1)
        if 0.0 < pickup <= max_pickup:
            return pickup, float((k - j) * hop)
    return None


def phrase_entry(b, start: float, clip_start: float, bar: float,
                 fade: int, max_pickup: float, clip_end: float | None = None) -> tuple[float, float]:
    """先保留当前入口的完整起音;放不下时,在前四小节找带停顿的入口。

    只接受同速、稳定的小节头,选前置空隙最充分的一个。它是对已反馈硬入口的
    局部修订,不是用空隙长度给全场听感打分。
    """
    current = vocal_pickup(b.curves, start, max_pickup)
    if current is not None:
        return start, current[0]
    candidates = []
    for t in b.grid.bars:
        latest = start if clip_end is None else min(start+4*bar,clip_end-(16+fade)*bar)
        if t < max(clip_start, start - 4 * bar) - 1e-6 or t >= latest or abs(t-start)<1e-6:
            continue
        period = b.grid.bar_period_over(float(t), float(t) + fade * bar)
        if abs(period - bar) > 1e-6 or not b.grid.tempo_stable(float(t), float(t) + fade * bar):
            continue
        pickup = vocal_pickup(b.curves, float(t), max_pickup)
        if pickup is not None:
            candidates.append((pickup[1], -abs(float(t)-start), float(t), pickup[0]))
    if not candidates:
        return start, 0.0
    _, _, entry, pickup = max(candidates)
    return entry, pickup


def plan_vocal_space(a, b, t_exit: float, b_start: float,
                     b_bar: float, ratio: float, fade: int,
                     ga_db: float, gb_db: float,
                     bal_a: tuple[float, float], bal_b: tuple[float, float],
                     mix_bump_a: float = 0.0, mix_bump_b: float = 0.0,
                     force_space: bool = False) -> dict:
    """保留 A 的当前短句,再延后 B 的整段入口,不吞掉 B 开头的词。"""
    duration = fade * b_bar
    hold = vocal_release(a.curves, t_exit, min(a.grid.bar_period * 1.5,
                                               duration * ratio * 0.45))
    delay = 0.0
    a_end = None
    if hold is not None and (force_space or vocal_present_near_exit(a.curves, t_exit)):
        # A 尾句结束后至少一拍只留鼓/伴奏。B 的整段从下一条小节线进入,
        # vocals 与 beat 一起后移,不能仅延后人声而把一句开头静音掉。
        a_end = hold / ratio
        breath = b_bar / 4.0
        delay = np.ceil((a_end + 0.10 + breath) / b_bar) * b_bar
        # 至少剩两小节给 B 建立节奏与低频交接,不能把低频换边中心推到窗口末端。
        if delay > duration - 2.0 * b_bar + 1e-6:
            delay, a_end = 0.0, None

    # 只压入口比旧主唱突然突出的部分,不改变该首整段的目标电平。
    av = a.curves.frames_in(t_exit - 4.0, t_exit) + ga_db + bal_a[0]
    bv = b.curves.frames_in(b_start, b_start + 2.0) + gb_db + bal_b[0]
    trim = 0.0
    if len(av) >= 4 and len(bv) >= 4:
        a_level, b_level = float(np.percentile(av, 80)), float(np.percentile(bv, 80))
        if a_level > -35.0 and b_level > -35.0:
            trim = -float(np.clip(b_level - a_level - 1.5, 0.0, 4.0))
    # 主唱相近也可能是整套伴奏在入口突然更响。用实际素材的 400ms 电平
    # 看开头两秒的持续冲击,不会被单个触顶样本支配。
    am = short_peak_level(a, t_exit - 4.0, t_exit) + ga_db + mix_bump_a
    bm = short_peak_level(b, b_start, b_start + 2.0) + gb_db + mix_bump_b
    if np.isfinite(am) and np.isfinite(bm) and am > -50.0:
        trim = min(trim, -float(np.clip(bm - am - 1.5, 0.0, 4.0)))
    return {"a_vocal_end_sec": a_end, "b_delay_sec": float(delay),
            "entry_trim_db": trim}


def short_peak_level(track, start: float, end: float) -> float:
    """400ms 窗的最高 RMS,用于入口冲击对照,不是整曲响度或瞬时 sample peak。"""
    audio = getattr(track, "audio", None)
    sr = getattr(track, "sr", None)
    if audio is None or sr is None:
        return float("nan")
    seg = audio[max(0, int(start * sr)):int(end * sr)]
    return short_peak_audio(seg, sr)


def short_peak_audio(seg: np.ndarray, sr: int) -> float:
    """和 short_peak_level 同一口径,直接测真实渲染的片段。"""
    win, hop = max(1, int(.4 * sr)), max(1, int(.1 * sr))
    if len(seg) < win:
        return float("nan")
    power = [float(np.mean(seg[i:i+win].astype(np.float64)**2))
             for i in range(0, len(seg)-win+1, hop)]
    return 10.0 * np.log10(max(max(power), 1e-12))


def restrain_rendered_entry(a_mix: np.ndarray, b_mix: np.ndarray,
                            before: np.ndarray, sr: int, delay: float,
                            bar: float, available_db: float) -> float:
    """在真实分轨合成后控制 B 开口的持续冲击,保留 A 的波形。

    母带/分轨相消与上一次的分段增益会改变实际电平,不能只用源曲预测。
    只给 B 加平滑衰减,相对真实 A 尾段 400ms 峰值留 1.5dB 余量。
    """
    ref = short_peak_audio(before[-int(4*sr):], sr)
    start, end = int(round(delay*sr)), min(len(b_mix), int(round((delay+2.)*sr)))
    if not np.isfinite(ref) or ref < -50.0 or end-start < .4*sr:
        return 0.0
    aa, bb = a_mix[start:end], b_mix[start:end]
    target = ref + 1.5
    if short_peak_audio(aa, sr) > target:
        # A 自己的鼓/旋律就在抬升,减 B 不能解决,不能为一个无解目标把 B 压满上限。
        return 0.0
    if short_peak_audio(aa+bb, sr) <= target:
        return 0.0
    lo, hi = -max(available_db, 0.0), 0.0
    for iteration in range(8):
        mid = (lo+hi)/2
        gain = entry_gain(len(bb), sr, mid, bar)
        if short_peak_audio(aa + bb*gain[:, None], sr) > target:
            hi = mid
        else:
            lo = mid
    return float(lo)


_BED_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _backing_db_curve(track) -> tuple[np.ndarray, np.ndarray] | None:
    """用 50ms 整混功率减去人声功率，快速估算非人声伴奏的 250ms 平滑电平曲线（dBFS）。"""
    audio = getattr(track, "audio", None)
    sr = getattr(track, "sr", None)
    curves = getattr(track, "curves", None)
    if audio is None or sr is None or sr <= 0 or curves is None or len(curves.frame_vocal) < 16:
        return None
    sha = getattr(track, "pcm_sha256", None)
    key = (sha, sr, len(curves.frame_vocal)) if sha else None
    if key is not None and key in _BED_CACHE:
        return _BED_CACHE[key]
    step = max(1, int(0.05 * sr))
    mono = to_mono(audio)
    nf = min(len(mono) // step, len(curves.frame_vocal))
    if nf < 16:
        return None
    mix_p = np.mean(mono[:nf * step].reshape(nf, step).astype(np.float64) ** 2, axis=1)
    voc_p = 10.0 ** (curves.frame_vocal[:nf].astype(np.float64) / 10.0)
    bed_p = np.maximum(mix_p - voc_p, 1e-12)
    bed_250 = np.convolve(bed_p, np.ones(5) / 5.0, mode="same")
    bed_db = (10.0 * np.log10(np.maximum(bed_250, 1e-12))).astype(np.float32)
    ft = curves.frame_t[:nf]
    if key is not None:
        if len(_BED_CACHE) > 256:
            _BED_CACHE.clear()
        _BED_CACHE[key] = (ft, bed_db)
    return ft, bed_db


def backing_dropout_cost(track, t_exit: float, a_fade_sec: float) -> float:
    """检测 A 退出窗内的亚小节级非人声伴奏黑洞（如 1.5s 纯清唱 Beat-Drop）。

    小节均值会把前半满鼓、后半全静音(-55dB)的 Hip-Hop Beat-Drop 平均成“有鼓”，
    导致关掉 A 人声后成品在交接核心出现 -58dB 死寂断层（如 20 Min → The Box）。
    只在退出前 8 秒伴奏活跃(>-26dB)且交接窗内出现 ≥0.85s 骤降(>10dB)或整体塌陷(>8dB)时惩罚。
    """
    res = _backing_db_curve(track)
    if res is None:
        return 0.0
    ft, bed_db = res
    i0, i1 = np.searchsorted(ft, [t_exit - 8.0, t_exit])
    j0, j1 = np.searchsorted(ft, [t_exit, t_exit + a_fade_sec])
    if i1 - i0 < 16 or j1 - j0 < 16:
        return 0.0
    pre_med = float(np.median(bed_db[i0:i1]))
    if not np.isfinite(pre_med) or pre_med <= -26.0:
        return 0.0
    win = bed_db[j0:j1]
    weak = win < (pre_med - 10.0)
    max_run, cur = 0, 0
    for w in weak:
        cur = cur + 1 if w else 0
        if cur > max_run:
            max_run = cur
    hole_sec = max_run * 0.05
    cost = 0.0
    if hole_sec >= 0.85:
        cost += 3.5 + 3.0 * (hole_sec - 0.85)
    win_med = float(np.median(win))
    if np.isfinite(win_med) and (pre_med - win_med) > 8.0:
        cost += 0.6 * (pre_med - win_med - 8.0)
    return float(cost)


def double_drop_cost(a, b, t_exit: float, b_start: float,
                     a_bar: float, b_bar: float, a_fade_sec: float, fade: int,
                     ga_db: float, gb_db: float,
                     bal_a: tuple[float, float], bal_b: tuple[float, float], *,
                     peak_level=short_peak_level) -> float:
    """联合检查交接窗内是否出现「双侧同时撤鼓/空洞 + 入口电平塌陷」。

    单独检查 A 侧停鼓或前后 10 秒电平差，仍可能把「A 撤鼓段」接到「B 对白/停顿段」
    （如 Holdout #8：前后 10 秒只差 0.24 dB，窗口内却有 9.38 秒人声空洞和 −10 dB 入口暴跌）。
    只在 A 退出前有稳定鼓点（≥ -22 dB）时约束，保留 1 小节以内的自然呼吸与抒情无鼓曲。
    """
    if fade < 2:
        return 0.0
    a_count = max(1, round(a_fade_sec / max(a_bar, 1e-3)))
    ia = a.curves.take(t_exit, a_count)
    ib = b.curves.take(b_start, fade)
    if len(ia) < 2 or len(ib) < 2 or ia[0] < 2:
        return 0.0
    r_a_all = a.curves.rhythm()
    a_before = float(np.median(r_a_all[max(0, ia[0] - 3):ia[0]])) + ga_db + bal_a[1]
    if not np.isfinite(a_before) or a_before < -22.0:
        return 0.0
    ra = r_a_all[ia] + ga_db + bal_a[1]
    rb = b.curves.rhythm()[ib] + gb_db + bal_b[1]
    # 把 A 的小节映射到 B 的 fade 小节网格上取联合有效鼓支撑（处理 2:1 八度折叠）
    if len(ra) != len(rb):
        pos = np.linspace(0, len(ra) - 1, len(rb)).round().astype(int)
        ra_aligned = ra[pos]
    else:
        ra_aligned = ra
    joint = np.maximum(ra_aligned, rb)
    weak = joint < min(-28.0, a_before - 11.0)
    # 统计最长连续双侧空鼓小节数
    max_run, cur = 0, 0
    for w in weak:
        cur = cur + 1 if w else 0
        if cur > max_run:
            max_run = cur
    cost = 0.0
    if max_run >= 2:
        cost += 3.5 + 1.5 * (max_run - 2)
    # 若同时 B 入口前两秒相对 A 退出前四秒暴跌 > 6 dB（对白/静音停顿），追加惩罚
    am = peak_level(a, t_exit - 4.0, t_exit) + ga_db
    bm = peak_level(b, b_start, b_start + min(2.5, b_bar)) + gb_db
    if np.isfinite(am) and np.isfinite(bm) and am > -45.0 and bm < am - 6.0:
        dip = am - bm - 6.0
        cost += (0.8 if max_run >= 1 else 0.35) * dip
    return float(cost)


def vocal_cadence_rate(curves, start: float, end: float) -> tuple[float, float]:
    """量化人声语速/音节冲击密度（纯物理时间 50ms 帧），返回 (cadence_score, duty)。

    不依赖歌词语义或 BPM 标称。用于识别「高速密集说唱 → 慢速抒情/慢唱」的急刹落差。
    """
    if curves is None or len(curves.frame_t) < 12:
        return 0.0, 0.0
    fv = curves.frames_in(start, end)
    if len(fv) < 12:
        return 0.0, 0.0
    thr = max(-45.0, float(np.percentile(curves.frame_vocal, 95)) - 12.0)
    active = fv > thr
    duty = float(np.mean(active))
    n_act = int(np.count_nonzero(active))
    if n_act < 6:
        return 0.0, duty
    from scipy import signal as _sig
    peaks, _ = _sig.find_peaks(fv, distance=2, prominence=2.5, height=thr)
    hop = float(np.median(np.diff(curves.frame_t))) if len(curves.frame_t) > 1 else 0.05
    active_sec = max(n_act * max(hop, 1e-3), 0.5)
    peak_rate = len(peaks) / active_sec
    mod = float(np.mean(np.abs(np.diff(fv))[active[:-1] | active[1:]]))
    return float(peak_rate * duty + 0.5 * mod * duty), duty


def cadence_drop_detected(a, b, plan: dict) -> bool:
    """通用检测「快说唱接慢唱」显著落差，不依赖曲名或人工反馈记录。

    在 32 处真实过渡上标定：#21 Bodak Yellow → Devastated 实测
    a_cad=6.39, b_cad=2.49, diff=+3.90, ratio=2.56；其余全部正常过渡
    最大 diff=2.15, ratio=1.59，存在近两倍的清晰间隔。
    """
    if getattr(a, "curves", None) is None or getattr(b, "curves", None) is None:
        return False
    t_exit = plan.get("t_exit")
    entry = plan.get("vocal_entry") or {}
    if t_exit is None or entry.get("evidence") != "phrase_catalog":
        return False
    a_cad, a_duty = vocal_cadence_rate(a.curves, t_exit - 8.0, t_exit)
    bs = entry.get("phrase_start_sec", plan.get("b_start", 0.0))
    be = min(entry.get("phrase_end_sec", bs + 6.0), bs + 8.0)
    b_cad, b_duty = vocal_cadence_rate(b.curves, bs, max(be, bs + 4.0))
    return (a_duty >= 0.45 and b_duty >= 0.30
            and a_cad >= 5.0 and b_cad > 0.0
            and (a_cad - b_cad) >= 2.5 and (a_cad / max(b_cad, 0.25)) >= 1.8)


def entry_gain(n: int, sr: int, trim_db: float, bar: float,
               offset: float = 0.0) -> np.ndarray:
    """B 源时间轴上的入口增益,跨 crossfade/b_tail 连续,8 小节后归回 0dB。"""
    gain = np.ones(n, dtype=np.float32)
    if trim_db == 0.0:
        return gain
    duration = max(8.0 * bar, 1e-3)
    # 归回 0 dB 后恒为 1。边界多算一帧，沿用原来按源时间截断的浮点运算。
    stop = min(n, max(0, int(np.ceil((duration - offset) * sr)) + 1))
    u = np.clip((offset + np.arange(stop) / sr) / duration, 0.0, 1.0)
    smooth = u * u * (3.0 - 2.0 * u)
    gain[:stop] = 10.0 ** ((trim_db * (1.0 - smooth)) / 20.0)
    return gain
