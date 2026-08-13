"""把一处过渡的锚点候选表摊开,看清渲染为什么选了这一对。

verify_mix 报出 v17 十处过渡的电平**全部**是正跳变(+2.5 ~ +4.6dB),
而 `_choose_anchors` 的第一项代价正是「两侧能量差」。同向、无例外的偏差
不会是巧合,只能是代价函数里另有一项在系统性地压住它 —— 那两个「靠后的
退出点 / 靠前的进入点」偏好项各按秒计 0.05,一首四分钟的歌里能攒出十几分,
足以盖过几 dB 的能量差。

判据不自己重算,直接调 render 的 `_pick_exit` / `_pick_entry` / `_window_rms_db`
—— 检查器复制被测逻辑的坑这个项目踩过:`check_anchors.py` 曾经自己算了一遍
锚点、漏掉能量匹配那步,于是报出渲染从未用过的窗口。

    python tools/anchor_trace.py 3
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.pipeline import analyze_all
from autodj.render import (
    LEVEL_WINDOW,
    _match_gains,
    _pick_entry,
    _pick_exit,
    _window_rms_db,
)

PREFIX = "[DLBunny.com][bilibili]"
CUE = Path("out/playlist_v17.cue.json")


def main() -> int:
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    meta = json.loads(CUE.read_text(encoding="utf-8"))
    t = meta["transitions"][num - 1]

    paths = sorted(Path("music_wav").glob("*.wav"))
    tracks = {p.stem.replace(PREFIX, "").strip(): x
              for p, x in zip(paths, analyze_all(paths, io.SAMPLE_RATE, verbose=False))}
    gains = dict(zip(meta["order"], _match_gains([tracks[n] for n in meta["order"]])))

    a, b = tracks[t["from"]], tracks[t["to"]]
    ga, gb = gains[t["from"]], gains[t["to"]]
    sr = a.sr
    bars, fade = t["bars"], t.get("fade", t["bars"])

    # 成品时间轴上 A 的原点为 0(只看这一对,不含之前累积的位移),
    # 候选集与实际渲染相同 —— `_pick_exit` 只按 A 自己的网格和结束时刻取候选。
    out = a.audio.astype(np.float32) * ga
    b_audio = b.audio.astype(np.float32) * gb
    end = len(out) / sr

    want = end - a.grid.bar_period * (bars + 2)
    exits, snapped = _pick_exit(a.grid, 0.0, end, bars, fade,
                               a.grid.local_bar_period(want))
    entries = _pick_entry(b.grid, fade)

    print(f"#{num}  {t['from'][:30]} → {t['to'][:30]}")
    print(f"A 时长 {end:.1f}s  增益 {20 * np.log10(ga):+.1f}dB   "
          f"B 增益 {20 * np.log10(gb):+.1f}dB   ramp {bars} 小节  fade {fade} 小节")
    print(f"渲染实际选中: 退出 {t['a_window'][0] + (t['a_window'][1] - t['a_window'][0]) / (bars + fade) * bars:.2f}s  "
          f"进入 {t['b_window'][0]:.2f}s\n")

    rows = []
    for fade_at, p in exits:
        a_db = _window_rms_db(out, sr, fade_at - LEVEL_WINDOW, fade_at)
        for b_start in entries:
            pb = b.grid.local_bar_period(b_start)
            t_b = b_start + pb * fade
            b_db = _window_rms_db(b_audio, sr, t_b, t_b + LEVEL_WINDOW)
            level = abs(a_db - b_db)
            pen_exit = (exits[0][0] - fade_at) * 0.05
            pen_entry = (b_start - entries[0]) * 0.05
            rows.append((level + pen_exit + pen_entry, fade_at, b_start,
                         a_db, b_db, a_db - b_db, level, pen_exit, pen_entry))

    rows.sort()
    print(f"{'代价':>7} {'退出s':>8} {'进入s':>7} {'A dB':>7} {'B dB':>7} "
          f"{'差':>6} {'能量项':>7} {'退出罚':>7} {'进入罚':>7}")
    for r in rows[:14]:
        print(f"{r[0]:7.2f} {r[1]:8.2f} {r[2]:7.2f} {r[3]:7.1f} {r[4]:7.1f} "
              f"{r[5]:+6.1f} {r[6]:7.2f} {r[7]:7.2f} {r[8]:7.2f}")

    best = rows[0]
    by_level = min(rows, key=lambda r: r[6])
    print(f"\n选中的这一对:能量差 {best[5]:+.1f}dB,位置罚 "
          f"{best[7] + best[8]:.2f}(占总代价 "
          f"{(best[7] + best[8]) / max(best[0], 1e-9) * 100:.0f}%)")
    print(f"能量最匹配的一对:退出 {by_level[1]:.2f}s 进入 {by_level[2]:.2f}s,"
          f"差 {by_level[5]:+.1f}dB —— 被位置罚挤掉了 "
          f"{by_level[7] + by_level[8] - best[7] - best[8]:+.2f}")
    print(f"\nA 侧候选退出点的电平跨度 "
          f"{min(r[3] for r in rows):.1f} ~ {max(r[3] for r in rows):.1f} dB")
    print(f"B 侧候选进入点的电平跨度 "
          f"{min(r[4] for r in rows):.1f} ~ {max(r[4] for r in rows):.1f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
