"""检查每处过渡的窗口是否落在 tempo 稳定区里。

这是「12 分那处很急」的直接病因检查:过渡窗口跨过 tempo 突变点时,A 的尾巴
只能整体施加一个变速比例,突变之后那半段必然对不上 B。听感是「一段很急的
变速,突然就接上了」。

判据不看音频,只看网格 —— 网格已由 tools/grid_audio_check.py 单独验证过
压在鼓点上,所以在它上面做的推断是可信的。
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.pipeline import _grid


"""判据直接用 BeatGrid.tempo_stable / gap_stats —— 和渲染选锚点时用的是同一个
函数。检查脚本自己写一套判据的话,两边会打架:之前渲染按「最长连续偏离段」判、
这里按「偏离个数」判,同一个窗口一个说稳一个说不稳,谁对都说不清。

也不做「tempo 变化点检测」。试过两版都不对:先按「连续偏离全局中位数」,只能
找到离开主速度的地方、找不到回来的地方(某首 218s 加速、242s 回原速,只报了
218s);再按「相邻局部速度比较」,±2 中位数在边界处被抹平,照样漏。而这里真正
要回答的问题根本不需要变化点 —— 渲染选的这个窗口里间隔齐不齐,直接问网格就行。
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="按 cue 的实际窗口检查全部过渡的 tempo 稳定性")
    ap.add_argument("cue", type=Path, nargs="?", default=Path("out/playlist_v18.cue.json"))
    ap.add_argument("--source", type=Path, default=Path("music_wav"))
    args = ap.parse_args()
    if not args.source.is_dir():
        ap.error(f"素材目录不存在: {args.source}")
    files = sorted(p for p in args.source.iterdir()
                   if p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES)
    grids = {}
    for p in files:
        grids[p] = _grid(p)

    print("各曲整体的小节间隔一致性(偏离数 >0 说明曲内换过速度):")
    for p, g in grids.items():
        name = p.stem.replace("[DLBunny.com][bilibili]", "")[:34]
        dur = float(g.bars[-1]) if len(g.bars) else 0.0
        n, bad, run = g.gap_stats(0.0, dur)
        print(f"  {name:<34} {dur:6.1f}s  {n:3} 个间隔,偏离 {bad:3} 个,"
              f"最长连续 {run:2}")

    # 用 cue 里的实际顺序复查每处过渡
    cue = args.cue
    if not cue.exists():
        print(f"\n找不到 {cue}")
        return 1

    import json
    meta = json.loads(cue.read_text(encoding="utf-8"))

    def find(name: str):
        for p, g in grids.items():
            if p.stem.replace("[DLBunny.com][bilibili]", "").strip() == name.strip():
                return p, g
        return None, None

    print(f"\n渲染选定的过渡窗口内,小节间隔是否一致:")
    fails = 0
    checked = 0
    for t in meta["transitions"]:
        a_name, b_name = t["from"], t["to"]
        pa, ga = find(a_name)
        pb, gb = find(b_name)
        if ga is None or gb is None:
            print(f"  ✗ 找不到素材: {a_name} → {b_name}")
            fails += 1
            continue
        checked += 1
        if "a_window" not in t:
            print(f"  cue 里没有 a_window,请用当前版本重新渲染")
            return 1

        # 窗口直接读 cue —— 那是渲染**实际**用的。自己重算需要复现成品时间轴
        # 的累积状态(A 的 origin、之前每次 crossfade 的位移),复现不了就会
        # 算出渲染从未用过的窗口:实测重算版给同一处过渡报 72.9 BPM,而渲染
        # 用的是 71.4。
        wa0, wa1 = t["a_window"]
        wb0, wb1 = t["b_window"]
        bars = t["bars"]
        bpm_from, bpm_to = t["bpm_from"], t["bpm_to"]

        na, bad_a, run_a = ga.gap_stats(wa0, wa1)
        nb, bad_b, run_b = gb.gap_stats(wb0, wb1)

        # 判据用渲染自己的那个,不另写一套
        ok = ga.tempo_stable(wa0, wa1) and gb.tempo_stable(wb0, wb1)
        fails += 0 if ok else 1
        print(f"  {'✓' if ok else '✗'} {a_name[:18]:<18} → {b_name[:18]:<18} "
              f"{bpm_from:6.1f}→{bpm_to:6.1f} {bars:3}小节  "
              f"A {wa0:6.1f}~{wa1:6.1f}s 偏离{bad_a}/{na}(连{run_a})  "
              f"B 偏离{bad_b}/{nb}(连{run_b})")

    print(f"\n检查覆盖 {checked}/{len(meta['transitions'])} 处")
    print(f"{'全部通过' if fails == 0 else f'{fails} 处未通过'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
