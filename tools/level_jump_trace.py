#!/usr/bin/env python3
"""诊断 verify_mix 报的电平跳变,区分四类病因。

verify_mix 报"+7.7dB"只说了"过渡前后短时电平差这么多",没说为什么。AGENTS
里记了电平跳变的四类病因,这一工具逐类排查:

  1. **A 死尾巴**:A 退到自己的安静段,而选锚点用的窗口量错(拖长了把前 12 秒
     的正常电平混进中位)。查法:量 A 退出点**之前** vs **窗口**两段,差多就
     是死尾巴。
  2. **B 进入段偏轻**:B 的进入段比 B 自己中位电平低,而补偿 SEG_GAIN_TRIM_DB
     只 ±2dB,补不动。查法:量 B 进入段 vs B 中位电平。
  3. **rubberband 吃电平**:A 的 ramp 段在成品里比素材本身低。查法:量 A 的
     ramp 段在素材本地轴 vs 同段经 _ramp 变速后,差多就是 rubberband 没拉回。
     (这个用 _restore_level 在 _ramp 里已修,正常应接近 0)
  4. **配平没生效**:vocal_lift 推了某首但没在补偿里体现。

不复制被测逻辑:直接调 plan_transition 拿真实窗口,用 _level_of / lift_mix_bump
量电平(渲染选锚点用的同一口径), corr_db 从 plan 取(渲染实际用的补偿)。

用法:
    .venv/bin/python tools/level_jump_trace.py out/playlist_v51.cue.json 8
    .venv/bin/python tools/level_jump_trace.py out/playlist_v51.cue.json 8,21
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.clip import Clip
from autodj.pipeline import analyze_track
from autodj.render import (
    LEVEL_WINDOW_SEC,
    SEG_GAIN_TRIM_DB,
    _level_of,
    _match_gains,
    _measure,
    _measure_after,
    lift_mix_bump,
    plan_transition,
    plan_all,
    vocal_lift,
)


def _clean(name: str) -> str:
    return name.replace("[DLBunny.com][bilibili]", "").strip()


def _find_track(source: Path, cue_name: str):
    """从 cue 的 clean 名反查素材(同 audition_transition / calibrate 的逻辑)。"""
    needle = cue_name.strip().lower()
    if not source.is_dir():
        return None
    for p in sorted(source.iterdir()):
        if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
            continue
        stem = _clean(p.stem).strip().lower()
        if needle in stem or stem in needle:
            return p
    for p in sorted(source.iterdir()):
        if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
            continue
        if _clean(p.stem).strip()[:14].lower() == cue_name.strip()[:14].lower():
            return p
    return None


def _resolve_source(cue_path: Path) -> Path:
    for cand in ("music_sum_wav", "music_wav"):
        d = cue_path.parent.parent / cand
        if d.is_dir():
            return d
    return Path("music_wav")


def _median_db(audio, sr, t0, t1):
    """逐秒 RMS 中位(同 verify_mix 的口径)。"""
    chunks = []
    for k in range(int(t1 - t0)):
        i0, i1 = max(0, int((t0 + k) * sr)), min(len(audio), int((t0 + k + 1) * sr))
        if i1 - i0 < sr // 10:
            continue
        r = float(np.sqrt((audio[i0:i1].astype(np.float64) ** 2).mean()))
        if r > 1e-9:
            chunks.append(20.0 * np.log10(r))
    return float(np.median(chunks)) if chunks else float("nan")


def diagnose(cue_path: Path, which: list[int]) -> int:
    meta = json.loads(cue_path.read_text(encoding="utf-8"))
    trans = meta["transitions"]
    order = meta["order"]
    clips_meta = {c["track"]: c for c in meta["clips"]}

    source = _resolve_source(cue_path)
    if not source.is_dir():
        print(f"素材目录不存在: {source}", file=sys.stderr)
        return 1
    print(f"素材目录: {source}\n")

    # 加载所有用到的歌(只 load 这一处过,不是逐个 plan_transition 重分析)
    needed = set()
    for t in trans:
        needed.add(t["from"])
        needed.add(t["to"])
    paths, analyses_by_name = {}, {}
    print(f"加载 {len(needed)} 首素材...", flush=True)
    meter = pyloudnorm.Meter(io.SAMPLE_RATE)
    for name in needed:
        p = _find_track(source, name)
        if p is None:
            print(f"  找不到: {name}", file=sys.stderr)
            continue
        a = analyze_track(p, io.SAMPLE_RATE, meter)
        paths[name] = p
        analyses_by_name[name] = a

    # 渲染同款增益链(同 render / plan_all)
    ordered_names = [n for n in order if n in analyses_by_name]
    ordered_ans = [analyses_by_name[n] for n in ordered_names]
    ordered_clips = []
    for n in ordered_names:
        cm = clips_meta[n]
        ordered_clips.append(Clip(cm["start"], cm["end"], cm["bars"]))
    gains = _match_gains(ordered_ans, ordered_clips)
    gdb = {n: 20.0 * np.log10(g) for n, g in zip(ordered_names, gains)}
    bal_list = vocal_lift(ordered_ans, ordered_clips)
    bal = {n: b for n, b in zip(ordered_names, bal_list)}
    print("增益链:")
    for n in ordered_names:
        gv, gi = bal[n]
        print(f"  {n[:35]:<35} 整混 {gdb[n]:+5.2f}dB  人声 {gv:+4.1f} 伴奏 {gi:+4.1f}")
    print()

    # 复跑 plan_all 拿到渲染真实窗口(同 plan_set 的入口)
    plans = plan_all([analyses_by_name[n] for n in ordered_names],
                     list(range(len(ordered_names))),
                     ordered_clips,
                     [gdb[n] for n in ordered_names],
                     [bal[n] for n in ordered_names])

    for num in which:
        if num < 1 or num > len(trans):
            print(f"跳过 #{num}: 超出 1~{len(trans)}", file=sys.stderr)
            continue
        t = trans[num - 1]
        p = plans[num - 1]
        a_name, b_name = t["from"], t["to"]
        a, b = analyses_by_name[a_name], analyses_by_name[b_name]
        ga_db, gb_db = gdb[a_name], gdb[b_name]
        bal_a, bal_b = bal[a_name], bal[b_name]
        print(f"{'='*80}")
        print(f"#{num}  {at_str(t['at'])}  {a_name[:30]} → {b_name[:30]}")
        print(f"     渲染选 {t['tech']}  变速 {(p['ratio']-1)*100:+.1f}%  "
              f"corr {p.get('a_db', 0):.1f}→{p.get('b_db', 0):.1f}dB "
              f"(补偿 {t['corr_db']:+.2f}dB)")
        print(f"     A tail={t['a_tail_phase']}  B onset={t['b_onset_phase']}")
        print(f"{'='*80}")

        t_exit = p["t_exit"]
        b_start = p["b_start"]
        a_fade_sec = p.get("a_fade_sec", t["a_fade_sec"])
        b_bar = p["b_bar"]
        fade = p["fade"]

        # ---- 病因 1: A 死尾巴 ----
        # 量 A 退出点**之前** 10 秒 vs 退出窗口(a_fade_sec 那段)
        a_pre0, a_pre1 = t_exit - 10.0 - a_fade_sec, t_exit - a_fade_sec
        a_win0, a_win1 = t_exit - a_fade_sec, t_exit
        bump_a = lift_mix_bump(a.curves, a_win0, a_win1, bal_a)
        a_win_lvl = _level_of(a.curves, a_win0, a_win1, bal_a[0], bump_a)[2]
        # 退出点之前 10 秒(窗口之前)
        a_pre_idx = a.curves.bars_in(a_pre0, a_pre1)
        a_pre_db = (float(np.median(a.curves.rms_db[a_pre_idx])) + bump_a
                    if len(a_pre_idx) else float("nan"))
        # 配平后的 A 中位电平
        a_med_db = float(np.median(a.curves.rms_db)) + lift_mix_bump(
            a.curves, float(a.curves.bars[0]), float(a.curves.bars[-1]), bal_a)
        print(f"\n[病因1] A 死尾巴:")
        print(f"  A 退出窗口 {a_win0:.1f}~{a_win1:.1f}s: {a_win_lvl:+.1f}dB (配平后)")
        print(f"  A 窗口前 10s {a_pre0:.1f}~{a_pre1:.1f}s: {a_pre_db:+.1f}dB")
        print(f"  A 整曲中位: {a_med_db:+.1f}dB")
        if a_pre_db - a_win_lvl > 4.0:
            print(f"  ⚠ A 死尾巴:窗口比之前低 {a_pre_db - a_win_lvl:.1f}dB,"
                  f"耳朵听到的是 {a_pre_db:+.1f}dB 不是 {a_win_lvl:+.1f}dB")
        else:
            print(f"  ✓ 窗口和之前差 {a_pre_db - a_win_lvl:+.1f}dB,无死尾巴")

        # ---- 病因 2: B 进入段偏轻 ----
        # 量 B crossfade 之后(after 窗,verify 的同一口径)vs B 中位
        b_after0, b_after1 = _measure_after(b.curves, b_start, fade, b_bar)
        bump_b = lift_mix_bump(b.curves, b_after0, b_after1, bal_b)
        b_after_lvl = _level_of(b.curves, b_after0, b_after1, bal_b[0], bump_b)[2]
        b_med_db = float(np.median(b.curves.rms_db)) + lift_mix_bump(
            b.curves, float(b.curves.bars[0]), float(b.curves.bars[-1]), bal_b)
        print(f"\n[病因2] B 进入段偏轻:")
        print(f"  B crossfade 之后 {b_after0:.1f}~{b_after1:.1f}s: {b_after_lvl:+.1f}dB (配平后)")
        print(f"  B 整曲中位: {b_med_db:+.1f}dB")
        diff = b_med_db - b_after_lvl
        if diff > 1.0:
            enough = "够" if diff <= SEG_GAIN_TRIM_DB else f"不够(需 +{diff:.1f})"
            print(f"  ⚠ B 进入段比中位低 {diff:.1f}dB,补偿上限 ±{SEG_GAIN_TRIM_DB}dB {enough}")
        else:
            print(f"  ✓ B 进入段和中位差 {diff:+.1f}dB,补偿够")

        # ---- 病因 3: rubberband 吃电平 ----
        # 比对 A 的 ramp 段在素材本地轴 vs 渲染时该段的电平
        # 简化:不真跑 _ramp,只看 a_window 内素材 RMS vs 同段变速后应有的电平
        # (rubberband 损失已在 _restore_level 里修,这里只看是否还有残留)
        # 用整混中位的偏差近似
        print(f"\n[病因3] rubberband 吃电平:")
        print(f"  (ramp 段电平修复在 _restore_level 里,这一项需跑 render 才能逐段比对)")
        print(f"  若需要,在成品里量 {t['at']:.1f}s 附近 vs A 素材 {t_exit-3:.1f}s 附近")

        # ---- 综合诊断 ----
        # 真实电平差 = (A 增益后窗口电平) vs (B 增益后 + 补偿后 after 电平)
        a_real = a_win_lvl + ga_db
        b_real = b_after_lvl + gb_db + t["corr_db"]
        print(f"\n[综合] 真实电平:")
        print(f"  A 窗口(增益后):  {a_win_lvl:+.1f} + {ga_db:+.1f} = {a_real:+.1f}dB")
        print(f"  B after(增益+补偿): {b_after_lvl:+.1f} + {gb_db:+.1f} "
              f"+ {t['corr_db']:+.1f} = {b_real:+.1f}dB")
        print(f"  渲染侧算的跳变: {b_real - a_real:+.1f}dB")
        # verify_mix 量的是逐秒 RMS 中位,这里是逐小节中位,口径不同但方向应一���
        print(f"  verify_mix 报:    +{t.get('jump', '?')}"
              if "jump" in t else "")

        # 病因分类
        print(f"\n[结论]")
        if a_pre_db - a_win_lvl > 4.0 and diff < 1.0:
            print(f"  → A 死尾巴。窗口量到了 {a_win_lvl:+.1f}dB 但耳朵听到 {a_pre_db:+.1f}dB。")
            print(f"    该换退出点(找鼓在响的位置),或在 A 侧也加补偿。")
        elif diff > SEG_GAIN_TRIM_DB:
            print(f"  → B 进入段偏轻 {diff:.1f}dB,补偿 ±{SEG_GAIN_TRIM_DB}dB 不够。")
            print(f"    该换进入点(找常规电平),或放宽 SEG_GAIN_TRIM_DB。")
        elif abs(b_real - a_real) > 6.0 and a_pre_db - a_win_lvl < 4.0:
            print(f"  → 两侧都在常规电平,但整首歌的电平差(ga={ga_db:+.1f} gb={gb_db:+.1f})大。")
            print(f"    该看 _match_gains 是否对齐;逐首增益够但曲内起伏超过 MIX_SPREAD_DB。")
        else:
            print(f"  → 量到的电平差 {b_real - a_real:+.1f}dB 在阈值内,"
                  f"verify_mix 的口径和这里不同(逐秒 RMS 中位 vs 逐小节中位)")
        print()
    return 0


def at_str(at: float) -> str:
    return f"{int(at) // 60}:{int(at) % 60:02d}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="诊断 verify_mix 报的电平跳变")
    ap.add_argument("cue", type=Path, help="成品 cue 文件")
    ap.add_argument("which", type=str, help="过渡序号(1-based,逗号分隔,如 8,21)")
    args = ap.parse_args(argv)
    try:
        nums = [int(x) for x in args.which.split(",") if x.strip()]
    except ValueError:
        print(f"序号格式错: {args.which}", file=sys.stderr)
        return 1
    return diagnose(args.cue, nums)


if __name__ == "__main__":
    raise SystemExit(main())
