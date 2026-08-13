"""在用户已给答案的五处过渡上,比较多个候选冲突指标。

已经排除掉的(都在这五组上分不开,详见 git 历史里这个文件的上一版):
  HPSS 谐波 200-3500Hz 占比 —— 单曲内部几乎是直线,量的是混音亮度
  人声轨的重叠程度        —— 用真人声轨也不行:用户说好的 #9 重叠**最多**
  调性冲突、频谱抢位、整混鼓点相位、中频掩蔽

排除人声重叠这一条是关键negative:它说明「两个人声同时响」根本不是用户
听到的那个毛病。真正冒出来的线索来自另一处测量 —— v17 十处过渡的电平
**全部**是正跳变,而 #3 的退出点前 6 秒素材只有 -29dB(In My Feelings 的
尾巴已经在淡出),选锚点时用 10 秒 RMS 取均值把它藏起来了(前 4 秒响,
一平均成 -18dB)。用户对 #1 的原话也指着同一件事:「B 鼓点重,A 结尾舒缓」。

所以这一版测的是**能量错配**:A 退到了自己的死尾巴上,而 B 从正常段进来。

    python tools/metric_search.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.analyze.stems import separate
from autodj.pipeline import analyze_all
from autodj.render import _match_gains

PREFIX = "[DLBunny.com][bilibili]"
CUE = Path("out/playlist_v17.cue.json")
CASES = [(4, "bad"), (5, "bad"), (8, "good"), (9, "good"), (1, "mid")]
NU = 200


def windows(t: dict):
    """(A 侧 crossfade 起, 止, B 侧 crossfade 起, 止, A 小节长, B 小节长)。"""
    bars, fade = t["bars"], t.get("fade", t["bars"])
    wa0, wa1 = t["a_window"]
    a_bar = (wa1 - wa0) / (bars + fade)
    wb0, wb1 = t["b_window"]
    return wa0 + a_bar * bars, wa1, wb0, wb1, a_bar, (wb1 - wb0) / fade


def _u_of(c, arr: np.ndarray, t0: float, t1: float, u: np.ndarray) -> np.ndarray:
    """把逐小节曲线取到 crossfade 的归一化相位 u 上,两侧于是可以逐点比。"""
    return np.interp(t0 + u * (t1 - t0), c.bars, arr)


def bar_pattern(y: np.ndarray, sr: int, bar: float, nbins: int = 32) -> np.ndarray:
    env = librosa.onset.onset_strength(y=y, sr=sr)
    times = librosa.times_like(env, sr=sr)
    idx = np.clip(((times % bar) / bar * nbins).astype(int), 0, nbins - 1)
    tot, cnt = np.zeros(nbins), np.zeros(nbins)
    np.add.at(tot, idx, env)
    np.add.at(cnt, idx, 1)
    p = tot / np.maximum(cnt, 1)
    return (p - p.mean()) / (p.std() + 1e-9)


def metrics(a, b, t, ga: float, gb: float, sa: dict, sb: dict) -> dict[str, float]:
    ta0, ta1, tb0, tb1, a_bar, b_bar = windows(t)
    ca, cb = a.curves, b.curves
    u = (np.arange(NU) + 0.5) / NU
    fo = 20.0 * np.log10(np.maximum(np.cos(u * np.pi / 2), 1e-6))
    fi = 20.0 * np.log10(np.maximum(np.sin(u * np.pi / 2), 1e-6))

    # 整混、人声、鼓在成品里的实际电平(含逐首增益与淡化曲线)
    a_mix = _u_of(ca, ca.rms_db, ta0, ta1, u) + ga
    b_mix = _u_of(cb, cb.rms_db, tb0, tb1, u) + gb
    a_drm = _u_of(ca, ca.drums_db, ta0, ta1, u) + ga
    b_drm = _u_of(cb, cb.drums_db, tb0, tb1, u) + gb

    def lin_min(x, y):
        return float(20 * np.log10(np.minimum(10 ** (x / 20), 10 ** (y / 20)).mean()))

    # A / B 各自「退到 / 进到自己的什么段落」:相对本曲中位电平
    a_med, b_med = float(np.median(ca.rms_db)), float(np.median(cb.rms_db))
    a_dip = float(np.median(_u_of(ca, ca.rms_db, ta0, ta1, u))) - a_med
    b_dip = float(np.median(_u_of(cb, cb.rms_db, tb0, tb1, u))) - b_med

    a_pct = float(np.median(_u_of(ca, ca.percentile, ta0, ta1, u)))
    b_pct = float(np.median(_u_of(cb, cb.percentile, tb0, tb1, u)))

    # A 在 crossfade 里是不是正在死掉:窗口后段比前段低多少
    half = NU // 2
    a_slope = float(np.median(a_mix[half:]) - np.median(a_mix[:half]))

    ya = np.ascontiguousarray(sa["drums"][int(ta0 * a.sr):int(ta1 * a.sr)]
                              .mean(axis=1), dtype=np.float32)
    yb = np.ascontiguousarray(sb["drums"][int(tb0 * b.sr):int(tb1 * b.sr)]
                              .mean(axis=1), dtype=np.float32)

    return {
        # 能量错配家族
        "dip_gap": b_dip - a_dip,          # B 从正常段进,A 退到死尾巴 → 大
        "a_dip": a_dip,
        "b_dip": b_dip,
        "pct_gap": b_pct - a_pct,
        "a_pct": a_pct,
        "level_gap": float(np.median(b_mix - a_mix)),
        "a_slope": a_slope,                # A 在窗口内还在往下掉多少 dB
        # 鼓
        "drum_min": lin_min(a_drm + fo, b_drm + fi),
        "drum_pattern": 1.0 - float((bar_pattern(ya, a.sr, a_bar)
                                     * bar_pattern(yb, b.sr, b_bar)).mean()),
        # 对照:人声重叠(已知分不开,留着确认harness没问题)
        "vocal_min": lin_min(_u_of(ca, ca.vocal_db, ta0, ta1, u) + ga + fo,
                             _u_of(cb, cb.vocal_db, tb0, tb1, u) + gb + fi),
    }


def main() -> int:
    meta = json.loads(CUE.read_text(encoding="utf-8"))
    paths = sorted(Path("music_wav").glob("*.wav"))
    tracks = {p.stem.replace(PREFIX, "").strip(): x
              for p, x in zip(paths, analyze_all(paths, io.SAMPLE_RATE, verbose=False))}
    by_name = {p.stem.replace(PREFIX, "").strip(): p for p in paths}
    ordered = [tracks[n] for n in meta["order"]]
    gdb = dict(zip(meta["order"], [20 * np.log10(g) for g in _match_gains(ordered)]))

    stems = {}
    for n in {t[k] for t in meta["transitions"] for k in ("from", "to")}:
        stems[n] = separate(by_name[n], tracks[n].audio, io.SAMPLE_RATE)

    rows = []
    for num, expect in CASES:
        t = meta["transitions"][num - 1]
        rows.append((num, expect, metrics(tracks[t["from"]], tracks[t["to"]], t,
                                          gdb[t["from"]], gdb[t["to"]],
                                          stems[t["from"]], stems[t["to"]])))

    print(f"{'指标':<14}" + "".join(f"{f'#{n}({e[:3]})':>12}" for n, e, _ in rows)
          + f"{'间隙':>9}  判定")
    ranked = []
    for k in rows[0][2]:
        good = [r[k] for _, e, r in rows if e == "good"]
        bad = [r[k] for _, e, r in rows if e == "bad"]
        gap = max(min(bad) - max(good), min(good) - max(bad))
        ranked.append((gap, k))
        print(f"{k:<14}" + "".join(f"{r[k]:12.2f}" for _, _, r in rows)
              + f"{gap:+9.2f}  {'✓ 分得开' if gap > 0 else '✗'}")

    ranked.sort(reverse=True)
    print(f"\n最好的候选:{ranked[0][1]}  间隙 {ranked[0][0]:+.2f}")
    if ranked[0][0] <= 0:
        print("没有一个候选能在已知答案上分开好 / 坏。")
    else:
        k = ranked[0][1]
        mid = [r[k] for _, e, r in rows if e == "mid"]
        good = [r[k] for _, e, r in rows if e == "good"]
        bad = [r[k] for _, e, r in rows if e == "bad"]
        if mid:
            lo, hi = sorted([max(good), min(bad)])
            print(f"中评 {mid[0]:.2f} {'落在好 / 坏之间 ✓' if lo <= mid[0] <= hi else '不在区间内'}"
                  f"(好 ≤{max(good):.2f},坏 ≥{min(bad):.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
