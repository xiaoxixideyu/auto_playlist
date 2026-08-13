"""音量审计:把整场的电平摊开,定位「能听出切歌」的来源。

用户对 v18 的四条反馈全是音量:
  11:11  前后两首音量差有点大,而且**持续时间长**,能听出「切歌」
  15:15  后面那首(In My Feelings)的**人声**太小
  17:24  前一首(In My Feelings)声音太小,显得后一首声音大
  18:37  最后一首(ONLY ONE)对比其他歌音量又挺大

#2 和 #3 都指着 In My Feelings 偏轻,#1 强调「持续时间长」,#4 指着单首偏响 ——
这四条不像四个独立 bug,更像 gain staging 本身错了位。这里查三件事:

  1. 逐首增益按**整曲**响度算,但成品只放一个片段。片段如果不代表整曲,
     对齐整曲就等于没对齐 —— 直接量「片段的响度」和「整曲的响度」差多少。
  2. 耳朵跟着人声走,而 RMS / LUFS 跟着鼓和 808 走。一首整混够响但人声压得
     低的歌,对齐了整混就会显得人声小 —— 量每个片段的人声电平。
  3. 分段增益补偿在 8 小节内退回原样。如果两首的差是结构性的(整段都差),
     退回去就等于把差异又放回来,听感正是「差别持续时间长」。

    python tools/level_audit.py out/playlist_v18.cue.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import blend, io
from autodj.pipeline import analyze_all
from autodj.render import _match_gains

PREFIX = "[DLBunny.com][bilibili]"


def main() -> int:
    cue = Path(sys.argv[1] if len(sys.argv) > 1 else "out/playlist_v18.cue.json")
    meta = json.loads(cue.read_text(encoding="utf-8"))
    paths = sorted(Path("music_wav").glob("*.wav"))
    tracks = {p.stem.replace(PREFIX, "").strip(): x
              for p, x in zip(paths, analyze_all(paths, io.SAMPLE_RATE, verbose=False))}

    order = meta["order"]
    clips = {c["track"]: c for c in meta["clips"]}
    ordered = [tracks[n] for n in order]
    gdb = [20 * np.log10(g) for g in _match_gains(ordered)]
    meter = pyloudnorm.Meter(io.SAMPLE_RATE)

    print("① 片段响度 vs 整曲响度(逐首增益是按整曲算的)")
    print(f"  {'#':>2} {'曲名':<26} {'整曲':>7} {'片段':>7} {'差':>6} "
          f"{'增益':>6} {'成品中片段':>10}")
    rows = []
    for i, name in enumerate(order):
        a, c = tracks[name], clips[name]
        seg = a.audio[int(c["start"] * a.sr):int(c["end"] * a.sr)]
        cl = float(meter.integrated_loudness(seg))
        final = cl + gdb[i]
        rows.append((name, a.loudness, cl, gdb[i], final))
        print(f"  {i + 1:>2} {name[:26]:<26} {a.loudness:7.1f} {cl:7.1f} "
              f"{cl - a.loudness:+6.1f} {gdb[i]:+6.1f} {final:10.1f}")

    finals = np.array([r[4] for r in rows])
    print(f"\n  成品中各片段响度的跨度 {finals.min():.1f} ~ {finals.max():.1f} LUFS "
          f"(极差 {finals.max() - finals.min():.1f} dB)")
    print("  按整曲对齐后,片段之间**仍然**差这么多 —— 这就是「某首偏响 / 偏轻」的来源\n")

    print("② 人声电平(耳朵跟着人声走,LUFS 跟着鼓走)")
    print(f"  {'#':>2} {'曲名':<26} {'人声':>7} {'整混':>7} {'人声-整混':>9} "
          f"{'成品人声':>9}")
    vrows = []
    for i, name in enumerate(order):
        a, c = tracks[name], clips[name]
        idx = a.curves.bars_in(c["start"], c["end"])
        v = float(np.median(a.curves.vocal_db[idx]))
        m = float(np.median(a.curves.rms_db[idx]))
        vrows.append((name, v + gdb[i], v - m))
        print(f"  {i + 1:>2} {name[:26]:<26} {v:7.1f} {m:7.1f} {v - m:+9.1f} "
              f"{v + gdb[i]:9.1f}")

    vf = np.array([r[1] for r in vrows])
    lo = min(vrows, key=lambda r: r[1])
    print(f"\n  成品中人声电平跨度 {vf.min():.1f} ~ {vf.max():.1f} dB "
          f"(极差 {vf.max() - vf.min():.1f} dB)")
    print(f"  最轻的是 {lo[0][:34]} ({lo[1]:.1f} dB)")

    print("\n③ crossfade 里 B 的人声包络(应当在窗口内升到 1.0)")
    env = blend.envelopes(1000, 0.5, io.SAMPLE_RATE)
    for u in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = min(int(u * 1000), 999)
        bv, bi = env["b_vocal"][k], env["b_inst"][k]
        print(f"  u={u:.1f}  b_vocal {bv:.3f} ({20 * np.log10(max(bv, 1e-6)):+6.1f} dB)"
              f"   b_inst {bi:.3f}   人声相对伴奏 "
              f"{20 * np.log10(max(bv / bi, 1e-6)):+.1f} dB")
    half = env["b_vocal"][500:]
    print(f"\n  后半段 b_vocal 最大值 {half.max():.3f} —— "
          f"{'✓ 升到满' if half.max() > 0.99 else '✗ 没升到满,B 的人声被压着'}")

    print("\n④ 分段增益补偿的持续时间")
    for t in meta["transitions"]:
        if abs(t.get("corr_db", 0)) < 0.5:
            continue
        bar = (t["b_window"][1] - t["b_window"][0]) / t["fade"]
        at = t["at"]
        print(f"  {int(at) // 60}:{int(at) % 60:02d} 补偿 {t['corr_db']:+.1f} dB,"
              f"在 8 小节({8 * bar:.0f}s)内退回 0 —— "
              f"若两首是整段差这么多,退回去就是把差异放回来")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
