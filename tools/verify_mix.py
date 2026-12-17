"""验证渲染结果的正确性。

试听是最终判据,但有些性质可以先用程序确认 —— 时间轴单调、无削波、
过渡处不断层、电平不跳。这些不通过就不必浪费耳朵。

**这里不判节拍是否咬合。** 试过了,做不到:onset 相位集中度、频谱突出度、
基频/二倍频比、格点匹配滤波,各配宽带与底鼓两种前端,在 7 对真实素材上
与「故意挪半拍/挪 1/4 拍」的对照组完全分不开(区间重叠,间隙 <0.3×)。
成品里一次过渡只有 8 小节的双轨叠加,两首密集的 hiphop 叠在一起,信息
本身就不够。合成 click track 上倒是 1.00 vs 0.04 干净利落 —— 那恰恰说明
是真实素材的问题,不是指标写错了。

所以对齐这件事改成分段验证,每一环单独可测:
  tools/grid_audio_check.py  网格压在鼓点上吗(对照:挪半拍)
  tools/synth_check.py       网格正确时渲染摆得准吗(对照:挪半拍)
  本脚本的锚点检查            渲染实际用的锚点落在小节线上吗
三环都过,成品的对齐就有依据;单看成品反而看不出来。
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LEVEL_JUMP_DB = 6.0       # 过渡前后短时电平允许的跳变


def _rms_db(audio: np.ndarray, sr: int, t0: float, t1: float) -> float:
    i0, i1 = max(0, int(t0 * sr)), min(len(audio), int(t1 * sr))
    if i1 - i0 < sr // 10:
        return float("nan")
    rms = float(np.sqrt((audio[i0:i1].astype(np.float64) ** 2).mean()))
    return 20.0 * np.log10(rms) if rms > 1e-9 else -120.0


def _median_db(audio: np.ndarray, sr: int, t0: float, t1: float) -> float:
    """逐秒 RMS 的中位数。

    不用整段 RMS:一个窗口里 4 秒响、6 秒近乎静音时,整段 RMS 被响的那部分
    支配,报出的电平比听感高十几分贝。实测 In My Feelings 退出点前 10 秒的
    整段 RMS 是 -18.4dB,而后 6 秒实际只有 -29dB —— 渲染据此以为两侧只差
    0.4dB,成品跳了 +4.6dB。中位数不会被少数响的秒数带走。
    """
    chunks = []
    for k in range(int(t1 - t0)):
        v = _rms_db(audio, sr, t0 + k, t0 + k + 1)
        if np.isfinite(v):
            chunks.append(v)
    return float(np.median(chunks)) if chunks else float("nan")


def crossfade_end(t: dict) -> float:
    """优先读渲染实际接缝;旧 cue 用 B 窗口长度兼容,不重算 ramp。"""
    if t.get("crossfade_end") is not None:
        return float(t["crossfade_end"])
    if "b_window" in t:
        span = t["b_window"][1] - t["b_window"][0]
    else:
        span = t["fade"] * t.get("b_bar", t.get("a_bar", 0.0))
    return float(t["at"] + span + t.get("b_delay_sec", 0.0))


def measure_levels(audio: np.ndarray, sr: int, t: dict) -> dict[str, float]:
    """分别观察 ramp 前、crossfade 前和接缝后,区分曲内下落与曲间落差。"""
    at, end = float(t["at"]), crossfade_end(t)
    pre_xf = _median_db(audio, sr, at - 10.0, at)
    ramp = t.get("ramp_start")
    pre_ramp = (_median_db(audio, sr, ramp - 10.0, ramp)
                if ramp is not None else float("nan"))
    after = _median_db(audio, sr, end, end + 10.0)
    # 入口两秒的冲击单独报告,不能被 crossfade 后十秒的中位数藏掉。
    from autodj.handoff import short_peak_audio
    entry = at + t.get("b_delay_sec", 0.0) - t.get("b_vocal_pickup_sec", 0.0)
    pre_peak = short_peak_audio(audio[max(0, int((at-4.)*sr)):int(at*sr)], sr)
    entry_peak = short_peak_audio(audio[int(entry*sr):int((entry+2.)*sr)], sr)
    return {"pre_ramp": pre_ramp, "pre_xf": pre_xf, "after": after,
            "after_start": end, "jump": abs(after - pre_xf),
            "entry_rise_db": entry_peak-pre_peak}


def boundary_click(audio: np.ndarray, sr: int, at: float) -> tuple[bool, float]:
    """接缝的单样本台阶须同时超过 −26dBFS 和附近正常波形斜率的四倍。

    对照必须含连续波形与注入硬台阶。只检测接缝异常,不把鼓的自然电平起落
    当故障,也不声称此启发式能证明所有接缝都不可闻。
    """
    i = int(round(at * sr))
    if i < 1 or i >= len(audio):
        return False, 0.0
    win = max(8, int(0.02 * sr))
    left = np.diff(audio[max(0, i - win):i - 2], axis=0)
    right = np.diff(audio[i + 2:min(len(audio), i + win)], axis=0)
    slopes = np.concatenate([np.abs(left).ravel(), np.abs(right).ravel()])
    ref = float(np.quantile(slopes, 0.995)) if len(slopes) else 0.0
    step = float(np.max(np.abs(audio[i] - audio[i - 1])))
    return step > max(0.05, ref * 4.0), step


def check(wav: Path, cue: Path, args=None) -> int:
    if args is None:
        # 兼容旧式调用:不带 --score
        args = type("A", (), {"score": False})()
    meta = json.loads(cue.read_text(encoding="utf-8"))
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    dur = len(audio) / sr
    trans = meta["transitions"]
    fails = 0

    print(f"文件 {wav.name}  {int(dur) // 60}m{int(dur) % 60:02d}s  {sr}Hz")
    print(f"歌曲 {len(meta['order'])} 首,过渡 {len(trans)} 处\n")

    times = [t["at"] for t in trans]
    if any(b <= a for a, b in zip(times, times[1:])):
        print("✗ 过渡时间非单调递增"); fails += 1
    elif times and times[-1] > dur:
        print("✗ 过渡时间超出总时长"); fails += 1
    else:
        print("✓ 过渡时间单调递增且在时长内")

    peak = float(np.abs(audio).max())
    if peak > 0.999:
        print(f"✗ 削波 peak={peak:.4f}"); fails += 1
    else:
        print(f"✓ 无削波 peak={peak:.4f}")

    win = int(0.05 * sr)
    silent = [round(t["at"], 1) for t in trans
              if float(np.abs(audio[max(0, int(t["at"] * sr) - win):
                                    int(t["at"] * sr) + win]).max()) < 1e-4]
    if silent:
        print(f"✗ 过渡处有静音断层: {silent}"); fails += 1
    else:
        print("✓ 过渡处无静音断层")

    bad = [t for t in trans if t.get("anchor_error_pct", 0.0) >= 1.0]
    if bad:
        print(f"✗ {len(bad)} 处过渡锚点没落在小节线上"); fails += 1
    else:
        print("✓ 所有过渡锚点都落在小节线上")

    # 不变式:八度折叠后 A 侧变速后 = B 侧 crossfade 长度。
    # a_fade_sec / ratio == fade × b_bar(允许 50ms)。
    # 不等说明两侧取的长度不一致,min() 截断会硬切 A 包络或剪掉 B 中间几秒
    # (v50 诊断 F2)。cue 里存了 a_fade_sec / speed_pct / fade / b_bar。
    mismatch = []
    for t in trans:
        a_fs = t.get("a_fade_sec")
        if a_fs is None:
            continue
        ratio = 1.0 + t.get("speed_pct", 0.0) / 100.0
        if ratio <= 0:
            continue
        b_len = t.get("b_bar", t.get("a_bar", 0.0)) * t["fade"]
        if "b_window" in t:
            played_b = t["b_window"][1] - t["b_window"][0] + t.get("b_delay_sec", 0.0)
            if abs(played_b - b_len) > 0.05:
                mismatch.append((t["from"][:14], t["to"][:14],
                                 f"B 源窗口+延后 {played_b:.2f}s vs {b_len:.2f}s"))
        a_post = a_fs / ratio
        if abs(a_post - b_len) > 0.05:
            mismatch.append((t["from"][:14], t["to"][:14],
                             f"{a_post:.2f}s vs {b_len:.2f}s"))
    if mismatch:
        print(f"✗ {len(mismatch)} 处过渡 crossfade 两侧长度不一致: {mismatch}"); fails += 1
    else:
        print("✓ crossfade 两侧长度一致(八度折叠正确)")

    clicks = []
    checked = 0
    for index, t in enumerate(trans, 1):
        for stage, at in [('ramp_start', t.get('ramp_start')), ('at', t['at']),
                          ('crossfade_end', crossfade_end(t))]:
            if at is None:
                continue
            checked += 1
            bad_seam, step = boundary_click(audio, sr, at)
            if bad_seam:
                clicks.append((index, stage, round(step, 4)))
    if clicks:
        print(f"✗ {checked} 处接缝中有异常台阶(序号、位置、幅度) {clicks}")
        fails += len(clicks)
    else:
        print(f"✓ {checked} 处接缝无异常单样本台阶")

    print(f"\n过渡前后短时电平(跳变 >{LEVEL_JUMP_DB:.0f}dB 会听成忽大忽小):")
    print("  pre_ramp / pre_xf → after (dB);旧 cue 缺 ramp_start 时 pre_ramp 为 nan")
    jumps: list[float] = []
    for t in trans:
        at = t["at"]
        levels = measure_levels(audio, sr, t)
        before, after = levels["pre_xf"], levels["after"]
        jump = levels["jump"]
        if np.isfinite(jump):
            jumps.append(float(jump))
        ok = not np.isfinite(jump) or jump <= LEVEL_JUMP_DB
        fails += 0 if ok else 1
        print(f"  {'✓' if ok else '✗'} {int(at) // 60}:{int(at) % 60:02d}  "
              f"{t['from'][:18]:<18} → {t['to'][:18]:<18} "
              f"{levels['pre_ramp']:6.1f} / {before:6.1f} → {after:6.1f} dB  ({jump:+5.1f})"
              f"  入口400ms峰值变化 {levels['entry_rise_db']:+.1f}dB")

    print(f"\n{'全部通过' if fails == 0 else f'{fails} 项未通过'}")
    print("节拍咬合请跑 tools/grid_audio_check.py 与 tools/synth_check.py")
    if args.score:
        print_score(trans, jumps)
    return 1 if fails else 0


def _entropy(items: list[str]) -> float:
    """Shannon 熵(以 2 为底),单位是 bit。空列表返回 0。"""
    import math
    if not items:
        return 0.0
    counts = Counter(items)
    n = len(items)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def jump_p90(jumps: list[float]) -> float:
    """沿用既有的离散排序位置，长窗审计与成品评分共用。"""
    return sorted(jumps)[min(len(jumps) - 1, int(len(jumps) * .9))]


def print_score(trans: list[dict], jumps: list[float]) -> None:
    """量化分数段:把 pass/fail 升级成可对比趋势。

    一次 verify 是 pass/fail,看不出"改了常量后好一点还是差一点"。这一段把
    已经算过的电平跳变 + cue 里已记的字段再算几个汇总指标,方便扫参数时画
    趋势线。指标都不需要重读音频 —— 跳变已在外面算过,手法分布直接从 cue 拿。
    """
    import math
    print("\n--- 量化分数 ---")
    # 电平跳变:越集中越小越好。听感阈值是 6dB,目标 max≤3dB(AGENTS v50)。
    if jumps:
        j_max = max(jumps)
        j_mean = sum(jumps) / len(jumps)
        # p90 抗离群:35 处里有一处异常不会把均值拉爆,而 max 会
        j_p90 = jump_p90(jumps)
        print(f"电平跳变 dB  max={j_max:.2f}  mean={j_mean:.2f}  "
              f"p90={j_p90:.2f}  超过6dB={sum(1 for j in jumps if j > LEVEL_JUMP_DB)}")
    else:
        print("电平跳变 dB  无数据")

    # 锚点误差:越接近 0 越好。>1% verify 已判失败,这里给中位 + 最大。
    aerr = [float(t.get("anchor_error_pct", 0.0)) for t in trans]
    if aerr:
        a_sorted = sorted(aerr)
        a_med = a_sorted[len(a_sorted) // 2]
        print(f"锚点误差 %    max={max(aerr):.2f}  median={a_med:.2f}  "
              f"超过1%={sum(1 for a in aerr if a >= 1.0)}")

    # 手法多样性:熵越高越多样(35 处全同 = 0 bit,7 种均匀 = 2.81 bit)。
    techs = [t["tech"] for t in trans]
    h = _entropy(techs)
    print(f"手法多样性    entropy={h:.2f} bit  分布={dict(Counter(techs))}")
    # 占比最高的那种手法
    top = Counter(techs).most_common(1)
    if top:
        t_name, t_cnt = top[0]
        print(f"              最多 {t_name} {t_cnt}/{len(techs)} "
              f"({t_cnt/len(techs)*100:.0f}%)")

    # 旧版仍显示间隔，便于与取消预告后的成品比较。
    teas = [float(t["tease_at"]) for t in trans if t.get("tease_at", 0)]
    print(f"人声预告      {len(teas)} 处")
    if len(teas) > 1:
        gaps = [teas[i+1] - teas[i] for i in range(len(teas)-1)]
        g_mean = sum(gaps) / len(gaps)
        g_std = (sum((g - g_mean)**2 for g in gaps) / len(gaps)) ** 0.5
        print(f"预告间隔 s    min={min(gaps):.0f}  max={max(gaps):.0f}  "
              f"mean={g_mean:.0f}  std={g_std:.0f}")

    # 变速分布:超过 10% 听感会差。AGENTS 已警告这是取舍不是 bug,这里只报数。
    ratios = [abs(1.0 + t.get("speed_pct", 0)/100.0 - 1.0) for t in trans]
    if ratios:
        print(f"变速幅度 %    max={max(ratios)*100:.1f}  "
              f"超10%={sum(1 for r in ratios if r > 0.10)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="验证渲染结果")
    ap.add_argument("wav", type=Path, nargs="?", default=Path("out/playlist_v0.wav"))
    ap.add_argument("--score", action="store_true",
                    help="追加量化分数段(电平跳变 max/mean/p90、手法熵、预告次数、变速)")
    args = ap.parse_args()
    raise SystemExit(check(args.wav, args.wav.with_suffix(".cue.json"), args))
