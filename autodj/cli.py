"""命令行入口。

    python -m autodj.cli music_wav -o out/playlist.wav --minutes 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from autodj import io
from autodj.clip import target_energy
from autodj.pipeline import analyze_all
from autodj.render import plan_set, predict_duration, render
from autodj.sequence import COMFORT_LOG2, stretch_ratio, tempo_distance

BLOCKS = " ▁▂▃▄▅▆▇█"


def _clean(name: str) -> str:
    """去掉下载工具加的前缀,让输出好读。"""
    return name.replace("[DLBunny.com][bilibili]", "").strip()


def _bar(v: float, n: int = 12) -> str:
    k = int(max(0.0, min(1.0, v)) * (len(BLOCKS) - 1))
    return BLOCKS[k] * 1 + f" {v:.2f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="自动 DJ")
    ap.add_argument("source", type=Path, help="音频目录")
    ap.add_argument("-o", "--output", type=Path, default=Path("out/playlist.wav"))
    ap.add_argument("--minutes", type=float, default=20.0, help="目标时长(分钟)")
    ap.add_argument("--lufs", type=float, default=-14.0, help="目标响度")
    ap.add_argument("--no-tease", action="store_true", help="关掉预告")
    args = ap.parse_args(argv)

    if not args.source.is_dir():
        print(f"目录不存在: {args.source}", file=sys.stderr)
        return 1

    paths = sorted(p for p in args.source.iterdir()
                   if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in io.AUDIO_SUFFIXES)
    if len(paths) < 2:
        print(f"至少需要 2 首歌,找到 {len(paths)} 首", file=sys.stderr)
        return 1

    print(f"分析 {len(paths)} 首(首次含音源分离,之后走缓存)...")
    analyses = analyze_all(paths, io.SAMPLE_RATE)

    print("\n选段 + 排序 ...")
    clips, order, plans, kept = plan_set(analyses, args.minutes * 60.0)
    ans = [analyses[i] for i in kept]
    keep_paths = [paths[i] for i in kept]
    print(f"预测时长 {predict_duration(order, clips, plans) / 60:.1f} 分钟")

    print("\n播放顺序(片段 / 能量 / 目标):")
    for pos, idx in enumerate(order):
        a, c = ans[idx], clips[idx]
        tgt = target_energy((pos + 0.5) / len(order))
        print(f"  {pos + 1:2}. {_clean(a.name)[:40]:<40} {a.grid.bpm:6.1f} BPM  "
              f"{c.start:6.1f}~{c.end:6.1f}s ({c.duration:5.1f}s {c.bars:3}小节)  "
              f"能量 {_bar(c.energy)} 目标 {tgt:.2f}")

    print("\n过渡:")
    for i, j in zip(order, order[1:]):
        a, b = ans[i], ans[j]
        d = tempo_distance(a.grid.bpm, b.grid.bpm)
        r = stretch_ratio(a.grid.bpm, b.grid.bpm)
        print(f"  {_clean(a.name)[:24]:<24} → {_clean(b.name)[:24]:<24} "
              f"{a.grid.bpm:5.1f}→{b.grid.bpm:5.1f}  变速 {(r - 1) * 100:+5.1f}%"
              f"{'  ⚠ 超出舒适区' if d > COMFORT_LOG2 else ''}")

    print("\n渲染 ...")
    t0 = time.time()
    audio, transitions = render(ans, order, clips, keep_paths,
                                target_lufs=args.lufs,
                                tease=not args.no_tease, plans=plans)
    print(f"完成 ({time.time() - t0:.1f}s)")

    io.write_audio(args.output, audio, io.SAMPLE_RATE)
    dur = len(audio) / io.SAMPLE_RATE

    cue = args.output.with_suffix(".cue.json")
    cue.write_text(json.dumps({
        "output": str(args.output),
        "duration": dur,
        "order": [_clean(ans[i].name) for i in order],
        "clips": [{"track": _clean(ans[i].name),
                   "start": round(clips[i].start, 2), "end": round(clips[i].end, 2),
                   "bars": clips[i].bars, "energy": round(clips[i].energy, 3)}
                  for i in order],
        "transitions": [
            {"from": _clean(t.from_track), "to": _clean(t.to_track),
             "at": round(t.at, 2), "bars": t.bars, "fade": t.fade, "tech": t.tech,
             "bpm_from": round(t.bpm_from, 1), "bpm_to": round(t.bpm_to, 1),
             "speed_pct": round((t.ratio - 1) * 100, 1),
             "corr_db": round(t.corr_db, 2), "tease_at": round(t.tease_at, 2),
             "anchor_error_pct": round(t.anchor_error, 2),
             "a_window": [round(t.a_window[0], 2), round(t.a_window[1], 2)],
             "b_window": [round(t.b_window[0], 2), round(t.b_window[1], 2)],
             "a_bar": round(t.a_bar, 3), "b_bar": round(t.b_bar, 3)}
            for t in transitions],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n输出 {args.output}  ({int(dur) // 60}m{int(dur) % 60:02d}s)")
    print(f"     {cue}")
    print("\n过渡点(用于试听定位):")
    for t in transitions:
        ramp_s = t.bars * 4 * 60.0 / t.bpm_from if t.bpm_from > 0 else 0.0
        fade_s = t.fade * 4 * 60.0 / t.bpm_to if t.bpm_to > 0 else 0.0
        tz = (f" 预告 {int(t.tease_at) // 60}:{int(t.tease_at) % 60:02d}"
              if t.tease_at else "")
        print(f"  {int(t.at) // 60}:{int(t.at) % 60:02d}  "
              f"{_clean(t.from_track)[:20]:<20} → {_clean(t.to_track)[:20]:<20} "
              f"{t.tech:<11} ramp {t.bars:2}小节({ramp_s:4.0f}s) "
              f"fade {t.fade}小节({fade_s:4.0f}s) 补偿 {t.corr_db:+.1f}dB{tz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
