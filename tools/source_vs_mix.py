"""把成品和源素材逐样本对比,定位杂音的来源。

成品里有些区段是「只乘了一个常数」的:一首歌进场的 crossfade 结束之后、
它自己的 ramp 开始之前,既没有变速也没有叠加,只经过逐首增益和最终归一化
两个标量。那段的残差应该只剩 16-bit 量化噪声(-107 dBFS 附近)。

  残差远高于量化噪声  → 渲染在这里动了不该动的东西
  残差贴着量化噪声    → 渲染是透明的,听到的毛躁只能来自源素材

第二种情况下再看源素材本身的高频指标:如果那个位置的指标在全曲分布里
并不异常,那就是整首歌都这样(本批素材是 50~67 kbps AAC),不是某处特例。

    python tools/source_vs_mix.py out/playlist_v17.wav --at 88
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

PREFIX = "[DLBunny.com][bilibili]"
WAV_DIR = Path("music_wav")


def clean_regions(meta: dict) -> list[dict]:
    """成品里「只差一个标量」的区段。

    B 以原速进场,进场时成品时刻 `at` 对应 B 的本地时刻 `b_window[0]`,
    所以 origin = at - b_window[0]。这个对应关系在 B 的 ramp 之前一直成立,
    因为 ramp 只动这首歌的尾巴。
    """
    order, trans = meta["order"], meta["transitions"]
    origins = [0.0]
    for t in trans:
        origins.append(t["at"] - t["b_window"][0])

    out = []
    for k, name in enumerate(order):
        # 起点:自己进场的 crossfade 结束处(第一首从 0 开始,没有叠加)
        if k == 0:
            t0 = 0.0
        else:
            t = trans[k - 1]
            t0 = t["at"] + (t["b_window"][1] - t["b_window"][0])
        # 终点:自己的 ramp 开始处(最后一首没有 ramp,到结尾)
        if k < len(trans):
            t1 = origins[k] + trans[k]["a_window"][0]
        else:
            t1 = meta["duration"]
        out.append({"name": name, "origin": origins[k], "t0": t0, "t1": t1})
    return out


def _find_wav(name: str) -> Path:
    for p in sorted(WAV_DIR.glob("*.wav")):
        if p.stem.replace(PREFIX, "").strip() == name.strip():
            return p
    raise SystemExit(f"找不到源文件: {name}")


def _hf_profile(mono: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """逐帧高频指标。毛躁在频域上表现为高频占比和谱平坦度偏高。"""
    import librosa

    S = np.abs(librosa.stft(mono.astype(np.float32), n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    total = S.sum(axis=0) + 1e-12
    return {
        "hf8k": S[freqs >= 8000].sum(axis=0) / total,
        "flat": librosa.feature.spectral_flatness(S=S)[0],
        "roll99": librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.99)[0],
        "t": librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=512),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", type=Path)
    ap.add_argument("--at", type=float, required=True, help="成品时间轴上的秒数")
    ap.add_argument("--span", type=float, default=8.0, help="对比窗口长度(秒)")
    args = ap.parse_args()

    meta = json.loads(args.wav.with_suffix(".cue.json").read_text(encoding="utf-8"))
    regions = clean_regions(meta)

    hit = next((r for r in regions if r["t0"] <= args.at < r["t1"]), None)
    if hit is None:
        print(f"{args.at:.1f}s 落在过渡窗口内(变速或叠加),无法做逐样本对比。")
        print("可比区段:")
        for r in regions:
            print(f"  {r['t0']:7.1f} ~ {r['t1']:7.1f}s  {r['name'][:40]}")
        return 1

    src_path = _find_wav(hit["name"])
    local = args.at - hit["origin"]
    print(f"{args.at:.1f}s 处播放的是 {hit['name'][:44]}")
    print(f"该曲本地时刻 {local:.2f}s,所在可比区段 {hit['t0']:.1f}~{hit['t1']:.1f}s\n")

    half = args.span / 2
    mix, sr = sf.read(args.wav, dtype="float64", always_2d=True,
                      start=int((args.at - half) * sr_of(args.wav)),
                      frames=int(args.span * sr_of(args.wav)))
    src, sr2 = sf.read(src_path, dtype="float64", always_2d=True,
                       start=int((local - half) * sr_of(src_path)),
                       frames=int(args.span * sr_of(src_path)))
    assert sr == sr2, (sr, sr2)
    n = min(len(mix), len(src))
    mix, src = mix[:n].mean(axis=1), src[:n].mean(axis=1)

    # 整数样本对位。理应为 0,但如果渲染在某处多写/少写了样本,这里会暴露。
    best = None
    for shift in range(-64, 65):
        a = mix[64:-64]
        b = src[64 + shift:len(src) - 64 + shift]
        m = min(len(a), len(b))
        a, b = a[:m], b[:m]
        g = float(a @ b / (b @ b)) if b @ b > 0 else 0.0
        res = float(np.sqrt(((a - g * b) ** 2).mean()))
        if best is None or res < best[0]:
            best = (res, shift, g, a, b)

    res, shift, g, a, b = best
    sig = float(np.sqrt((a ** 2).mean()))
    print(f"最佳对位偏移 {shift} 样本,标量增益 {g:.6f} ({20 * np.log10(g):+.2f} dB)")
    print(f"信号 RMS {20 * np.log10(sig):.1f} dBFS,残差 RMS {20 * np.log10(res):.1f} dBFS")
    print(f"残差相对信号 {20 * np.log10(res / sig):.1f} dB")
    print(f"(16-bit 量化噪声约 -107 dBFS,即相对信号约 {20 * np.log10(4.4e-6 / sig):.0f} dB)\n")

    # 逐 0.2s 的残差,看是不是集中在某一点
    step = int(0.2 * sr)
    print("逐 0.2s 残差(相对该片段信号,dB):")
    line = []
    for i in range(0, len(a) - step, step):
        sa, sb = a[i:i + step], b[i:i + step]
        s = float(np.sqrt((sa ** 2).mean()))
        r = float(np.sqrt(((sa - g * sb) ** 2).mean()))
        line.append(f"{20 * np.log10(r / s) if s > 0 else 0:.0f}")
    print("  " + " ".join(line) + "\n")

    # 源素材自身的高频指标:这个位置在全曲分布里排第几
    whole, _ = sf.read(src_path, dtype="float32", always_2d=True)
    prof = _hf_profile(whole.mean(axis=1), sr)
    sel = (prof["t"] >= local - half) & (prof["t"] <= local + half)
    print(f"源素材高频指标(窗口值 vs 全曲分位):")
    for k, label in (("hf8k", ">8kHz 能量占比"), ("flat", "谱平坦度"),
                     ("roll99", "99% rolloff (Hz)")):
        v = float(np.mean(prof[k][sel]))
        pct = float((prof[k] < v).mean() * 100)
        med = float(np.median(prof[k]))
        print(f"  {label:<18} 窗口 {v:9.4f}  全曲中位 {med:9.4f}  分位 {pct:5.1f}%")
    return 0


def sr_of(path: Path) -> int:
    return sf.info(path).samplerate


if __name__ == "__main__":
    raise SystemExit(main())
