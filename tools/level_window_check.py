"""对齐两处电平测量:选锚点时看到的,和成品里实际听到的。

`_choose_anchors` 说 v17 #3 两侧只差 0.4dB,`verify_mix` 说同一处跳了 +4.6dB。
两个都直接量音频、都没重算逻辑,那么分歧只能出在**量的位置**上。这里把两边
的窗口摆到同一条时间轴上,看谁挪了位。

分不清这个就没法修:如果选锚点量错了地方,那要改的是 `_choose_anchors` 的
窗口定义;如果 verify_mix 量错了地方,那 v17 的电平其实是对的,用户听到的
音量差另有原因。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.pipeline import analyze_all
from autodj.render import _match_gains

PREFIX = "[DLBunny.com][bilibili]"
WAV = Path("out/playlist_v17.wav")


def rms_db(x: np.ndarray) -> float:
    if not len(x):
        return float("nan")
    r = float(np.sqrt((np.asarray(x, dtype=np.float64) ** 2).mean()))
    return 20.0 * np.log10(r) if r > 1e-9 else -120.0


def main() -> int:
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    meta = json.loads(WAV.with_suffix(".cue.json").read_text(encoding="utf-8"))
    t = meta["transitions"][num - 1]
    bars, fade = t["bars"], t.get("fade", t["bars"])

    paths = sorted(Path("music_wav").glob("*.wav"))
    tracks = {p.stem.replace(PREFIX, "").strip(): x
              for p, x in zip(paths, analyze_all(paths, io.SAMPLE_RATE, verbose=False))}
    gains = dict(zip(meta["order"], _match_gains([tracks[n] for n in meta["order"]])))
    a, b = tracks[t["from"]], tracks[t["to"]]
    sr = a.sr

    mix, _ = sf.read(WAV, dtype="float64", always_2d=True)
    # 成品整体归一的那个标量:第一首在第一处过渡前没有变速也没有叠加,
    # 拿它和源素材做最小二乘即可反解(tools/source_vs_mix.py 已验证残差
    # 只剩 16-bit 量化噪声,所以这个标量是准的)。
    first = tracks[meta["order"][0]]
    n = int(30 * sr)
    src = first.audio[int(60 * sr):int(60 * sr) + n].mean(axis=1) * gains[meta["order"][0]]
    got = mix[int(60 * sr):int(60 * sr) + n].mean(axis=1)
    norm = float(got @ src / (src @ src))
    print(f"成品整体归一标量 {20 * np.log10(norm):+.2f} dB\n")

    wa0, wa1 = t["a_window"]
    a_bar = (wa1 - wa0) / (bars + fade)
    t_exit = wa0 + a_bar * bars
    ratio = 1.0 + t["speed_pct"] / 100.0
    at = t["at"]

    print(f"#{num}  {t['from'][:26]} → {t['to'][:26]}")
    print(f"A 退出点(本地) {t_exit:.2f}s   ramp 起点 {wa0:.2f}s   成品过渡点 {at:.2f}s")
    print(f"变速 {ratio:.4f}   A 小节 {a_bar:.3f}s\n")

    ga, gb = gains[t["from"]], gains[t["to"]]
    amono = a.audio.mean(axis=1) * ga * norm
    bmono = b.audio.mean(axis=1) * gb * norm
    mmono = mix.mean(axis=1)

    def seg(x, t0, t1):
        return x[max(0, int(t0 * sr)):int(t1 * sr)]

    print("A 侧:")
    print(f"  选锚点用的窗口 [退出点-10, 退出点] = [{t_exit - 10:.1f}, {t_exit:.1f}] 本地"
          f"        {rms_db(seg(amono, t_exit - 10, t_exit)):7.1f} dB")
    # ramp 把 [ramp起点, 退出点] 压成原来的 1/ratio,所以成品里过渡点前 10 秒
    # 对应本地的 10*ratio 秒
    print(f"  成品过渡点前 10 秒 [{at - 10:.1f}, {at:.1f}] 成品"
          f"              {rms_db(seg(mmono, at - 10, at)):7.1f} dB")
    print(f"  同一段折回本地 [{t_exit - 10 * ratio:.1f}, {t_exit:.1f}]"
          f"          {rms_db(seg(amono, t_exit - 10 * ratio, t_exit)):7.1f} dB")

    fade_dur = t["b_window"][1] - t["b_window"][0]
    span_vm = bars * 4 * 60.0 / t["bpm_to"]        # verify_mix 用的跨度
    print("\nB 侧:")
    print(f"  选锚点用的窗口 [进入点+fade, +10] = "
          f"[{t['b_window'][1]:.1f}, {t['b_window'][1] + 10:.1f}] 本地   "
          f"{rms_db(seg(bmono, t['b_window'][1], t['b_window'][1] + 10)):7.1f} dB")
    print(f"  crossfade 实际长度 {fade_dur:.1f}s,verify_mix 用的跨度 {span_vm:.1f}s")
    print(f"  成品 [过渡点+{span_vm:.0f}, +10] = "
          f"[{at + span_vm:.1f}, {at + span_vm + 10:.1f}] 成品   "
          f"{rms_db(seg(mmono, at + span_vm, at + span_vm + 10)):7.1f} dB")
    print(f"  成品 [过渡点+{fade_dur:.0f}, +10](按真实 crossfade 长度)  "
          f"{rms_db(seg(mmono, at + fade_dur, at + fade_dur + 10)):7.1f} dB")

    print("\nA 退出前后逐 2 秒(本地时间轴,含增益与归一):")
    for k in range(-10, 2, 2):
        print(f"  {t_exit + k:7.1f}s  {rms_db(seg(amono, t_exit + k, t_exit + k + 2)):7.1f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
