"""为任意新歌目录批量生成带真实歌词与波形校验的句界目录 JSON。

用法：
  .venv/bin/python tools/build_phrase_catalog.py out/hiphop_holdout/tracks -o out/holdout_asr_phrases.json

生成的目录格式与 `data/vocal-phrases.json` 完全一致，可直接配合 `--phrase-catalog`
用于 `autodj.cli`、`tools/replay_mix.py` 和 `tools/check_vocal_phrases.py`，
且绝不改动已有的人工标注文件。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autodj import io
from autodj.analyze.asr_phrases import extract_track_asr_phrases
from autodj.pipeline import analyze_track
from autodj.preferences import clean_name
import pyloudnorm


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="基于本地 ASR + 分轨波形精修生成人声句界目录")
    ap.add_argument("source", type=Path, help="音频目录")
    ap.add_argument("-o", "--output", type=Path, required=True, help="输出句界 JSON 路径")
    ap.add_argument("--model", default="base", help="faster-whisper 模型尺寸 (tiny/base/small)")
    ap.add_argument("--language", default=None, help="可选语言提示，例如 en / zh；省略则自动检测")
    args = ap.parse_args(argv)

    paths = sorted(p for p in args.source.iterdir()
                   if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in io.AUDIO_SUFFIXES)
    if not paths:
        print(f"目录中没有音频文件: {args.source}", file=sys.stderr)
        return 1

    meter = pyloudnorm.Meter(io.SAMPLE_RATE)
    recordings = {}
    for i, path in enumerate(paths, 1):
        t0 = time.time()
        track = analyze_track(path, io.SAMPLE_RATE, meter)
        res = extract_track_asr_phrases(track, model_size=args.model, language=args.language)
        recordings[track.pcm_sha256] = {
            "track": clean_name(track.name),
            "starts": res.get("starts", []),
            "exits": res.get("exits", []),
        }
        print(f"[{i:2d}/{len(paths)}] {clean_name(track.name)[:42]:<42} "
              f"starts={len(res.get('starts', [])):2d} exits={len(res.get('exits', [])):2d} "
              f"({time.time() - t0:.1f}s)", flush=True)

    payload = {
        "source": f"faster-whisper({args.model}) + Demucs 人声分轨 5ms 波形精修",
        "sample_rate": io.SAMPLE_RATE,
        "recordings": recordings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n已写入 {args.output} ({len(recordings)} 首录音)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
