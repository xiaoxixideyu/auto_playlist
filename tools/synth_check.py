"""用合成 click track 单独验证 render 的对齐逻辑,并标定验证阈值。

真实素材上的错位可能来自三处:节拍检测、渲染摆位、验证脚本本身。
这里把前后两处都换成已知真值 —— 网格是我们自己造的,click 就在网格线上 ——
于是任何错位都只能是渲染摆位的问题。

最后一组是**故意错开半拍**的对照:验证指标必须能把它和正确对齐区分开,
否则这个指标本身就没有意义。tools/verify_mix.py 的阈值由这里标定。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa

from autodj.analyze import BeatGrid
from autodj.render import render
from autodj.types import TrackAnalysis

SR = 44100


def beat_coherence(audio: np.ndarray, sr: int, t0: float, t1: float,
                   beat: float) -> float:
    """[t0, t1) 内 onset 相对**拍**周期的相位集中度,0-1。

    按拍取模而不是按小节:小节里 4 个拍的 onset 在单位圆上相隔 90°,合矢量
    几乎相消,角度基本是噪声。按拍取模则所有鼓点同相,合矢量长度直接就是
    「这段里有几条节拍网格」—— 一条则接近 1,两条错开的则相消到接近 0。

    这个指标只在 click track 这类稀疏信号上可靠。真实素材上它分不开正误,
    所以没有放进 verify_mix.py,理由见那里的模块注释。
    """
    i0, i1 = max(0, int(t0 * sr)), min(len(audio), int(t1 * sr))
    if i1 - i0 < sr or beat <= 0:
        return 0.0
    mono = audio[i0:i1].mean(axis=1)
    env = librosa.onset.onset_strength(y=mono, sr=sr)
    if not len(env) or env.sum() <= 0:
        return 0.0
    times = librosa.times_like(env, sr=sr)
    return float(abs(np.sum(env * np.exp(2j * np.pi * times / beat)) / env.sum()))



def click_track(bpm: float, seconds: float,
                grid_shift: float = 0.0) -> tuple[np.ndarray, BeatGrid]:
    """每拍一个 click,小节头的更响。返回音频与网格。

    `grid_shift` 只挪网格、不挪音频,用来伪造一份错误的节拍标注 ——
    渲染层会照着这份标注摆位,于是产生一次真实的错位。
    """
    beat = 60.0 / bpm
    n = int(seconds * SR)
    audio = np.zeros((n, 2), dtype=np.float32)

    beats = np.arange(0.0, seconds, beat)
    for k, t in enumerate(beats):
        i = int(t * SR)
        if i + 400 >= n:
            break
        strong = k % 4 == 0
        f, amp, dur = (1000.0, 0.9, 0.02) if strong else (2000.0, 0.35, 0.01)
        m = int(dur * SR)
        env = np.exp(-np.linspace(0, 6, m))
        click = (np.sin(2 * np.pi * f * np.arange(m) / SR) * env * amp).astype(np.float32)
        audio[i:i + m] += click[:, None]

    grid = BeatGrid(bpm=bpm, beats=beats + grid_shift, bars=beats[::4] + grid_shift,
                    confidence=1.0, source="synth")
    return audio, grid


def _two(audio_a, grid_a, audio_b, grid_b):
    """把两条合成信号包成 render 现在要的形状。

    片段取整首,并且不给 paths —— 合成信号没有分轨可分,render 会走
    equal-power crossfade 那条退化路径。走的仍是渲染真正的代码路径,
    所以这里量到的摆位就是真实摆位(检查器复制被测逻辑的坑要避开)。
    """
    from autodj.analyze.curves import compute_curves
    from autodj.clip import Clip

    out, clips = [], []
    for name, audio, grid in (("A", audio_a, grid_a), ("B", audio_b, grid_b)):
        out.append(TrackAnalysis(name, audio, SR, grid, -14.0,
                                 curves=compute_curves(audio, SR, grid.bars)))
        clips.append(Clip(float(grid.bars[0]), float(grid.bars[-1]), len(grid.bars) - 1))
    return out, [0, 1], clips


def run(bpm_a: float, bpm_b: float, shift_b: float = 0.0) -> tuple[float, float, float, float]:
    audio_a, grid_a = click_track(bpm_a, 90.0)
    audio_b, grid_b = click_track(bpm_b, 90.0, grid_shift=shift_b)
    out, trans = render(*_two(audio_a, grid_a, audio_b, grid_b), target_lufs=-14.0)
    t = trans[0]
    a_final = t.bpm_from * t.ratio
    beat = 60.0 / max(a_final, t.bpm_to)
    span = t.bars * 4 * 60.0 / t.bpm_to

    mix = beat_coherence(out, SR, t.at + span * 0.25, t.at + span * 0.75, beat)
    solo = beat_coherence(out, SR, t.at + span, t.at + span * 1.5, beat)
    return mix, solo, (mix / solo if solo > 1e-6 else 0.0), t.anchor_error


def main() -> int:
    cases = [
        ("同速", 100.0, 100.0, 0.0, True),
        ("小幅变速", 100.0, 96.0, 0.0, True),
        ("大幅变速", 120.0, 90.0, 0.0, True),
        ("八度关系", 140.0, 70.0, 0.0, True),
        ("对照:错开半拍", 100.0, 100.0, 0.5 * 60 / 100, False),
        ("对照:错开一拍", 100.0, 100.0, 60 / 100, True),
    ]
    fails = 0
    print(f"{'用例':<16} {'BPM':>13} {'混音':>6} {'独奏':>6} {'比值':>6} "
          f"{'锚点误差':>8}  判定")
    for label, a, b, shift, should_align in cases:
        mix, solo, ratio, anchor = run(a, b, shift)
        aligned = ratio >= 0.70
        ok = aligned == should_align
        fails += 0 if ok else 1
        print(f"{label:<16} {a:5.0f}→{b:5.0f} {mix:6.2f} {solo:6.2f} {ratio:6.2f} "
              f"{anchor:7.1f}%  {'✓' if ok else '✗'} "
              f"{'对齐' if aligned else '错位'}"
              f"{'' if ok else '  ← 与预期不符'}")

    print("\n错开一拍仍算对齐是对的:那是小节内的相位问题(乐句错位),"
          "\n节拍本身依然咬合 —— 这个指标只判节拍,不判乐句。")
    print(f"\n{'全部通过' if fails == 0 else f'{fails} 项未通过'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
