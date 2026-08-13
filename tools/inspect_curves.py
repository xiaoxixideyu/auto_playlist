"""Sprint 1 验收:逐小节曲线能不能分出用户已经给过答案的好 / 坏过渡。

这个项目上每次「看起来合理」的指标都错过 —— intro/outro 检测、谐波打击比
判曲风、整曲频谱距离(信号还是反的)。所以曲线做出来先别拿去改渲染,
先在**已知答案**的数据上验证,而且要带对照组。

五组已知答案(全部取自 v17 的 cue,窗口是渲染实际用过的):
  坏 #4  Mrs Officer → Save Yours    -2.1%   「不自然,人声鼓点都在打架」
  坏 #5  Save Yours  → Beat Switch  -13.1%   「依旧人声打架」
  好 #8  MILLION     → Wanna Kick It  0.0%   「衔接得很不错」
  好 #9  Wanna Kick  → Ice Frozen    -2.2%   「虽然人声重叠了但没打架的感觉」
  中 #1  ONLY ONE    → Luh Kel       -2.4%   「一般般,人声接得还行」

(#9 的窗口和用户当时听的 v16 那一处逐字相同,所以这组答案是对得上的。)

#9 是最要紧的一组:用户明确说「重叠了但不打架」。所以指标要区分的不是
「有没有重叠」,而是「是不是在互相抢」—— 这是 min(a, b) 而非 a+b 的理由,
sum_both 作为对照留在输出里,它**应该**分不开。

三件事必须算对,少一件结论就不成立:
  1. 乘上渲染实际施加的逐首增益。母带谁响谁轻在成品里不存在。
  2. 乘上 crossfade 的淡化曲线。窗口两端各有一方几乎听不见,只有中段
     才可能打架 —— 不加权就等于假设整个窗口都在对撞。
  3. 用帧级而不是小节级。70BPM 的一个小节有 3.4 秒,足够 A 唱一句 B 答
     一句,两边小节均值都不低,而那正是用户说自然的情形。

    python tools/inspect_curves.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.pipeline import analyze_all
from autodj.render import _match_gains

PREFIX = "[DLBunny.com][bilibili]"
CUE = Path("out/playlist_v17.cue.json")
CASES = [
    (4, "bad", "不自然,人声鼓点都在打架"),
    (5, "bad", "依旧人声打架"),
    (8, "good", "衔接得很不错"),
    (9, "good", "人声重叠了但没打架"),
    (1, "mid", "一般般,人声接得还行"),
]
BLOCKS = " ▁▂▃▄▅▆▇█"


def spark(v, lo=0.0, hi=1.0) -> str:
    v = (np.asarray(v, dtype=float) - lo) / (hi - lo)
    idx = np.clip((v * (len(BLOCKS) - 1)).round().astype(int), 0, len(BLOCKS) - 1)
    return "".join(BLOCKS[i] for i in idx)


def fade_weighted(t: dict, a, b, ga_db: float, gb_db: float):
    """两侧人声在成品里的**实际**电平序列(dBFS),已含逐首增益与淡化曲线。

    a_window = [退出点 - a_bar*bars, 退出点 + a_bar*fade],crossfade 是后段。
    A 那段会被变速到 B 的速度,但两边都按「在 crossfade 里走到几成」取相位,
    所以时间轴对得上。
    """
    bars, fade = t["bars"], t.get("fade", t["bars"])
    wa0, wa1 = t["a_window"]
    a_bar = (wa1 - wa0) / (bars + fade)
    ta0, ta1 = wa0 + a_bar * bars, wa1
    tb0, tb1 = t["b_window"]

    n = 200                                    # 在窗口上均匀取样,两边同相位
    u = (np.arange(n) + 0.5) / n
    va = np.interp(ta0 + u * (ta1 - ta0), a.curves.frame_t, a.curves.frame_vocal)
    vb = np.interp(tb0 + u * (tb1 - tb0), b.curves.frame_t, b.curves.frame_vocal)

    # equal-power:A 走 cos,B 走 sin
    fo = 20.0 * np.log10(np.maximum(np.cos(u * np.pi / 2), 1e-6))
    fi = 20.0 * np.log10(np.maximum(np.sin(u * np.pi / 2), 1e-6))
    return va + ga_db + fo, vb + gb_db + fi


def main() -> int:
    meta = json.loads(CUE.read_text(encoding="utf-8"))
    paths = sorted(Path("music_wav").glob("*.wav"))
    print("分析素材(首次运行含音源分离,较慢;之后走缓存)...")
    tracks = {p.stem.replace(PREFIX, "").strip(): x
              for p, x in zip(paths, analyze_all(paths, io.SAMPLE_RATE))}
    gains = dict(zip(meta["order"],
                     [20 * np.log10(g) for g in
                      _match_gains([tracks[n] for n in meta["order"]])]))
    print()

    # ---- 检验 1:Beat Switch 的 tempo 突变点前后,能量曲线要有可见变化 ----
    bs = next(v for k, v in tracks.items() if k.startswith("Beat Switch"))
    c = bs.curves
    before = c.energy[c.bars_in(198, 218)].mean()
    after = c.energy[c.bars_in(218, 238)].mean()
    print("检验 1  Beat Switch 218s tempo 突变点前后的能量")
    print(f"  198~218s {before:.3f}  →  218~238s {after:.3f}   差 {abs(after - before):.3f}")
    print(f"  能量 {spark(c.energy)}")
    print(f"  人声 {spark(c.vocal)}")
    ok1 = abs(after - before) > 0.05
    print(f"  {'✓' if ok1 else '✗'} 突变点前后能量{'有' if ok1 else '没有'}可见变化\n")

    # ---- 检验 2/3:好坏过渡的人声冲突 ----
    print("检验 2/3  五处已知答案(电平已含逐首增益与淡化曲线)")
    rows = []
    for num, expect, comment in CASES:
        t = meta["transitions"][num - 1]
        a, b = tracks[t["from"]], tracks[t["to"]]
        va, vb = fade_weighted(t, a, b, gains[t["from"]], gains[t["to"]])
        lin_a, lin_b = 10 ** (va / 20), 10 ** (vb / 20)
        rows.append({
            "num": num, "expect": expect, "comment": comment, "va": va, "vb": vb,
            # 主指标:两边人声电平的逐帧较小值。都响才大,一边弱就小。
            "min_db": float(20 * np.log10(np.minimum(lin_a, lin_b).mean())),
            # 对照:和。用户说过「重叠了但不打架」,所以这个应该分不开。
            "sum_db": float(20 * np.log10((lin_a + lin_b).mean())),
        })

    print(f"  {'#':>2} {'期望':<5} {'A 人声':<14} {'B 人声':<14} "
          f"{'min':>7} {'sum(对照)':>10}   用户评价")
    for r in rows:
        print(f"  {r['num']:>2} {r['expect']:<5} "
              f"{spark(r['va'][::14], -55, -15):<14} {spark(r['vb'][::14], -55, -15):<14} "
              f"{r['min_db']:7.1f} {r['sum_db']:10.1f}   {r['comment']}")

    good = [r for r in rows if r["expect"] == "good"]
    bad = [r for r in rows if r["expect"] == "bad"]
    mid = [r for r in rows if r["expect"] == "mid"]
    ok23 = False
    for key, label in (("min_db", "min 电平"), ("sum_db", "sum 电平(对照)")):
        gmax = max(r[key] for r in good)
        bmin = min(r[key] for r in bad)
        gap = bmin - gmax
        note = ""
        if gap > 0 and mid:
            m = mid[0][key]
            note = f"  中评 {m:.1f} {'落在两者之间 ✓' if gmax < m < bmin else '不在区间内'}"
        print(f"\n  {label}: 好的最大 {gmax:.1f} | 坏的最小 {bmin:.1f} | "
              f"间隙 {gap:+.1f} dB  {'✓ 分得开' if gap > 0 else '✗ 分不开'}{note}")
        if key == "min_db":
            ok23 = gap > 0

    print("\n各曲人声活跃度全貌(检查动态范围够不够):")
    for name, a in tracks.items():
        v = a.curves.vocal
        print(f"  {v.min():.2f}~{v.max():.2f} {spark(v):<46} {name[:28]}")

    print(f"\nSprint 1 验收:{'通过' if ok1 and ok23 else '未通过'}")
    return 0 if (ok1 and ok23) else 1


if __name__ == "__main__":
    raise SystemExit(main())
