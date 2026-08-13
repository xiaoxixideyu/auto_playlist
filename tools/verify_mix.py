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
from pathlib import Path

import numpy as np
import soundfile as sf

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


def check(wav: Path, cue: Path) -> int:
    meta = json.loads(cue.read_text(encoding="utf-8"))
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    dur = len(audio) / sr
    trans = meta["transitions"]
    fails = 0

    print(f"文件 {wav.name}  {int(dur) // 60}m{int(dur) % 60:02d}s  {sr}Hz")
    print(f"歌曲 {len(meta['order'])} 首,过渡 {len(trans)} 处\n")

    times = [t["at"] for t in trans]
    if times != sorted(times):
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

    print(f"\n过渡前后短时电平(跳变 >{LEVEL_JUMP_DB:.0f}dB 会听成忽大忽小):")
    for t in trans:
        at = t["at"]
        # 跨度用**真实的 crossfade 长度**(b_window 的长度)。早先这里写的是
        # bars,那是 ramp 的长度 —— 两者在 v18 的一处过渡上差到 39 秒,量到的
        # 「之后」其实还在 crossfade 中间。
        span = t["b_window"][1] - t["b_window"][0]
        before = _median_db(audio, sr, at - 10.0, at)
        after = _median_db(audio, sr, at + span, at + span + 10.0)
        jump = abs(after - before)
        ok = not np.isfinite(jump) or jump <= LEVEL_JUMP_DB
        fails += 0 if ok else 1
        print(f"  {'✓' if ok else '✗'} {int(at) // 60}:{int(at) % 60:02d}  "
              f"{t['from'][:18]:<18} → {t['to'][:18]:<18} "
              f"{before:6.1f} → {after:6.1f} dB  ({jump:+5.1f})")

    print(f"\n{'全部通过' if fails == 0 else f'{fails} 项未通过'}")
    print("节拍咬合请跑 tools/grid_audio_check.py 与 tools/synth_check.py")
    return 1 if fails else 0


if __name__ == "__main__":
    w = Path(sys.argv[1] if len(sys.argv) > 1 else "out/playlist_v0.wav")
    raise SystemExit(check(w, w.with_suffix(".cue.json")))
