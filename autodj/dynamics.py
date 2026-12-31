"""交接处的时间尺度。复用片段 LUFS 测量的 400ms 序列，不重复跑滤波器。"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClipLevels:
    start: float
    end: float
    momentary: np.ndarray  # K 加权，400ms 窗口、100ms 步进
    power: np.ndarray      # 双声道每 100ms 未加权功率
    lufs: float

    @classmethod
    def measured(cls, audio, sr, start, end, meter, lufs):
        step = sr // 10
        n = len(audio) // step
        if n < 10 or not np.isfinite(lufs) or not hasattr(meter, 'blockwise_loudness'):
            return None
        # 分块，不能在长歌单的全部音频上生成一份 float64 副本。
        blocks = audio[:n*step].reshape(n, -1)
        power = np.einsum('ij,ij->i', blocks, blocks, dtype=np.float64) / blocks.shape[1]
        return cls(start, end, np.array(meter.blockwise_loudness), power, lufs)

    def frames(self, start, end):
        i = max(0, round((start-self.start)*10))
        j = max(i, round((end-self.start)*10))
        return self.power[i:j], self.momentary[i:max(i, j-3)]

    def levels(self, start, end):
        """逐秒 RMS 中位数、400ms 响度中位数。极静段不能被响度门抹掉。"""
        power, weighted = self.frames(start, end)
        n = len(power)//10
        if not n or not len(weighted):
            return None
        one_sec = power[:n*10].reshape(n, 10).mean(axis=1)
        rms = np.median(10.*np.log10(np.maximum(one_sec, 1e-12)))
        return float(rms), float(max(-120., np.median(weighted)))

    def peak(self, start, end):
        power, _ = self.frames(start, end)
        if len(power) < 4:
            return None
        return float(10.*np.log10(max(np.convolve(power, [.25]*4, 'valid').max(), 1e-12)))

    def quiet_runs(self, start, end):
        """返回同时缺少响度与整混能量的长空段。纯低音和轻声演唱均有保护。"""
        power, weighted = self.frames(start, end)
        if len(power) < 50 or not len(weighted):
            return []
        rms = 10.*np.log10(np.maximum(np.convolve(power, [.25]*4, 'valid'), 1e-12))
        n = min(len(weighted), len(rms))
        quiet = ((rms[:n] < np.median(rms)-10.) & (weighted[:n] < self.lufs-9.))
        # 一个打击声不能把两段长空拍切成两段短停顿。
        weak = np.convolve(quiet.astype(float), np.ones(10)/10., 'same') >= .7
        edges = np.r_[0, 1+np.flatnonzero(np.diff(weak)), len(weak)]
        return [(start+i/10., start+j/10.+.3) for i,j in zip(edges[:-1], edges[1:])
                if weak[i] and j-i >= 40]


def exit_risk(profile, at, fade_sec, ramp_at, floor, bar, breaks):
    """只对明显的上冲、长空场或极短主体付代价。正常律动进入死区。"""
    if profile is None:
        return 0.
    ref = profile.peak(at-4., at)
    attack = profile.peak(at, at+min(fade_sec*.5, 8.))
    cost = 0.
    if ref is not None and ref > -50. and attack is not None:
        cost += 1.7 * max(0., attack-ref-2.)
    # 变速前给主体留出原速展开的空间。短素材不设置新的硬性下限。
    cost += .5 * max(0., min(8., 16./bar) - (ramp_at-floor)/bar)
    before = profile.levels(at - 10., at)
    if before:
        # 离开前已掉进本曲的弱段时，继续压 B 会让稍后的回升更明显。
        cost += 2. * max(0., profile.lufs-before[1]-2.35)
    for start, end in breaks:
        cost += 1.8 * max(0., min(at+.45*fade_sec, end) - start - .5)
    return cost


def sustained_risk(after, before, delta_gain):
    """只约束持续突变。低频改变常令 RMS 与 K 加权响度方向不同。"""
    if before is None or not after:
        return 0.
    differences = np.asarray(after) - np.asarray(before) + delta_gain
    rms, lu = np.abs(differences).T
    return float(.7*max(0., rms[0]-2.5) + .65*max(0., lu[0]-2.)
                 + .45*max(0., np.median(lu)-2.))


def reconcile_entry(profile, start, end, correction, trim):
    """入口在压、后段在抬时，保留首拍总增益，避免把恢复后的强段推得更响。"""
    if profile is None or correction <= 0. or trim >= 0. or end < start+30.:
        return correction, trim
    early = profile.levels(start, start+10.)
    late = profile.levels(start+20., start+30.)
    if not early or not late:
        return correction, trim
    growth = min(late[0]-early[0], late[1]-early[1])
    change = min(-trim, 2., max(0., growth-1.), max(0., late[1]+correction-profile.lufs))
    return correction-change, trim+change


def matched_trim(before, after):
    """给前后两边分摊平滑增益。只消除有证据的持续差异，不追逐低频强弱。"""
    if not after or not np.isfinite([before, *after]).all():
        return 0.
    delta = np.array(after)-np.asarray(before)
    rms, loudness = delta[0]
    sustained = np.median(delta[:, 1])
    # 808 可能让 RMS 与 K 加权方向相反。鼓本身变重，不能据此压低整段主唱。
    wanted = .60*loudness + .25*sustained + .15*rms
    if abs(wanted) <= .65 or wanted * loudness <= 0.:
        return 0.
    amount = np.sign(wanted)*min(abs(wanted)-.35, abs(loudness)+.35, 3.2)
    if abs(rms-amount) > max(2.8, abs(rms)+.25):
        return 0.
    return float(amount / 2.)


def late_trim(before, after):
    """仅当落定后两个口径均持续上行，且主段比 A 明显更响，轻收主段。"""
    if len(after) < 3 or not np.isfinite([before, *after]).all():
        return 0.
    first, mid, last = np.asarray(after[:3]) - np.asarray(before)
    if (first[1] < 0. or mid[1] < first[1] or last[1] < mid[1]
            or min(last) < 2.5 or min(last-first) < 3.):
        return 0.
    return -float(np.clip(min(last[1]-3., last[0]-1.), 0., 2.))


def median_rms_db(audio, sr):
    """按整秒分别计算双声道功率，再取电平中位数。"""
    n = len(audio) // sr
    if not n:
        return float('nan')
    avg = np.mean(audio[:n*sr].reshape(n, -1)**2, axis=1, dtype=np.float64)
    return float(np.median(10.*np.log10(np.maximum(avg, 1e-12))))


def balance_regions(audio, sr, transitions, protected):
    """在变速与分轨完成后，按成品时轴微调相邻长段。每侧最多 1.6 dB。

    两次调整之间留有原声区。已认可过渡完全旁路，后继的退场渐变速不得
    卷入前一次 B 的补偿。任何增益都对左右声道施加同一标量，无瞬时限幅。
    """
    import pyloudnorm
    from autodj.blend import _smoothstep

    meter = pyloudnorm.Meter(sr)

    def measure(start):
        block = audio[start:start + 10*sr]
        rms = median_rms_db(block, sr)
        lu = meter.integrated_loudness(block)
        return float(rms), float(lu)

    def span(lo, hi, a, b):
        if hi <= lo:
            return
        if a == b:
            audio[lo:hi] *= 10.**(a/20.)
            return
        u = _smoothstep(np.linspace(0., 1., hi-lo, dtype=np.float32))
        audio[lo:hi] *= (10.**((a+(b-a)*u)/20.))[:, None]

    for k, t in enumerate(transitions):
        if protected[k] or not t.vocal_entry or t.vocal_entry['evidence'] != 'phrase_catalog':
            continue
        start, at, stop = [round(x*sr) for x in (t.ramp_start, t.at, t.crossfade_end)]
        limit = (round(transitions[k+1].ramp_start*sr) if k+1 < len(transitions)
                 else len(audio) - round(8*t.b_bar*sr))
        if at-start < 12*sr or limit-stop < 14*sr:
            continue
        before = measure(at-10*sr)
        after = [measure(j) for j in range(stop, min(stop+30*sr, limit)-10*sr+1, 10*sr)]
        trim = matched_trim(before, after)
        if not trim:
            # 首十秒已经合适但主段渐响时，独立处理 B，避免反向拉低开头。
            late = late_trim(before, after)
            if late and limit-stop >= 40*sr:
                span(stop+10*sr, stop+20*sr, 0., late)
                span(stop+20*sr, stop+30*sr, late, late)
                span(stop+30*sr, min(limit, stop+50*sr), late, 0.)
                t.late_trim_db = late
            continue
        # 慢入、慢退，有限时长的电平桥。已有 32 小节的分段配平仍保持原样。
        left = at-10*sr
        right = min(stop+24*sr, limit-4*sr)
        span(start, left, 0., trim)
        span(left, at, trim, trim)
        span(at, stop, trim, -trim)
        span(stop, right, -trim, -trim)
        span(right, min(limit, right+10*sr), -trim, 0.)
        t.level_bridge_db = trim
