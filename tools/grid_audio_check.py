"""直接问音频:小节线到底落在鼓点上没有。

拿网格比网格是没用的 —— 参考网格本身就可能是错的。这里在 onset 包络上
采样:把网格整体平移一个拍长,看能量在哪个偏移最大。网格正确时,偏移 0
处的能量应当明显高于平均。

最后一列是**故意挪半拍**的对照。没有它,这个脚本只是在打印数字:一个
分不开正误的指标,给出的「通过」是假的安心。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.analyze import analyze_beats_file

# 偏移 0 处的能量至少要比全相位平均高这么多倍。
# 标定:与音乐无关的网格得 1.0(旧的等距重建实测 0.83~1.43 就在这一档),
# 当前 8 首全部 ≥2.06。取 1.5 落在两档中间。
ALIGN_MIN = 1.5


def lattice_score(env: np.ndarray, times: np.ndarray, grid: np.ndarray,
                  beat: float, shift: float = 0.0) -> float:
    """网格落点处的平均 onset 能量 / 各相位下的平均值。

    自带基准,所以不同曲子之间可以直接比 —— 疏密、响度都被约掉了。
    """
    probes = np.linspace(0, beat, 24, endpoint=False)
    vals = []
    for p in probes:
        idx = np.searchsorted(times, grid + shift + p)
        idx = idx[(idx > 0) & (idx < len(env))]
        vals.append(float(env[idx].mean()) if len(idx) else 0.0)
    vals = np.array(vals)
    return float(vals[0] / vals.mean()) if vals.mean() > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('music_wav'))
    args = parser.parse_args()
    files = sorted(p for p in args.source.iterdir() if p.is_file()
                   and not p.name.startswith('.') and p.suffix.lower() in io.AUDIO_SUFFIXES)
    if not files:
        parser.error(f'{args.source} 中没有支持的音频文件')
    print(f"{'track':<30} {'拍网格对齐度':>12} {'对照:挪半拍':>12}   判定")

    fails = 0
    for p in files:
        grid = analyze_beats_file(p)
        y, sr = librosa.load(str(p), sr=22050, mono=True)
        env = librosa.onset.onset_strength(y=y, sr=sr)
        times = librosa.times_like(env, sr=sr)

        beat = grid.beat_period
        # 用小节线外推出的整条拍网格 —— 小节线是渲染层真正用到的那条
        lattice = np.concatenate([grid.bars + k * beat for k in range(4)])
        lattice.sort()

        good = lattice_score(env, times, lattice, beat)
        bad = lattice_score(env, times, lattice, beat, shift=beat / 2)
        ok = good >= ALIGN_MIN and good > bad
        fails += 0 if ok else 1
        print(f"{p.stem.replace('[DLBunny.com][bilibili]', '')[:30]:<30} "
              f"{good:12.2f} {bad:12.2f}   {'✓' if ok else '✗'}")

    print(f"\n对齐度 = 网格落点能量 / 全相位平均。1.0 表示网格与音乐无关。")
    print(f"{'全部通过' if fails == 0 else f'{fails} 首网格可疑'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
