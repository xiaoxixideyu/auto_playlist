"""命令行入口。

    python -m autodj.cli music_wav -o out/playlist.wav --minutes 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from autodj import io, language
from autodj.clip import target_energy
from autodj.phrases import asr_phrase_scope, export_phrase_catalog, phrase_catalog_scope
from autodj.pipeline import analyze_all
from autodj.preferences import preference_scope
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
    ap.add_argument("--minutes", type=float, default=None,
                    help="目标时长(分钟)。不指定时按首数推:"
                         "每首约 80 秒下限,即 n × 80 / 60 分钟")
    ap.add_argument("--lufs", type=float, default=-14.0, help="目标响度")
    ap.add_argument("--no-tease", action="store_true", help=argparse.SUPPRESS)  # 兼容旧命令，所有渲染都已取消预告
    ap.add_argument("--no-preferences", action="store_true", help="关闭历史配方、配对否决和本场点名排除")
    ap.add_argument("--phrase-catalog", type=Path, help="独立的人声句界 JSON，仅匹配本次录音")
    ap.add_argument("--no-auto-phrases", action="store_true",
                    help="关闭未建档新录音的本地 ASR 语义句界自动提取")
    ap.add_argument("--no-style-filter", action="store_true", help="关闭自动风格筛选，仍尊重试听反馈")
    ap.add_argument("--exclude-chinese", action="store_true", help="排除主要用中文演唱的歌曲，语种不确定时保留")
    ap.add_argument("--select-only", action="store_true", help="只输出筛歌清单，不排序和渲染")
    ap.add_argument('--continuous-accepted', action='store_true',
                    help='保留认可配方的选段与手法，也为这几处试用连续浮点变速')
    args = ap.parse_args(argv)
    use_asr = args.phrase_catalog is None and not args.no_auto_phrases
    with (phrase_catalog_scope(args.phrase_catalog),
          asr_phrase_scope(use_asr),
          preference_scope(not args.no_preferences)):
        return _run(args)


def _run(args) -> int:
    if not args.source.is_dir():
        print(f"目录不存在: {args.source}", file=sys.stderr)
        return 1

    paths = sorted(p for p in args.source.iterdir()
                   if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in io.AUDIO_SUFFIXES)
    if len(paths) < 2:
        print(f"至少需要 2 首歌,找到 {len(paths)} 首", file=sys.stderr)
        return 1

    source_paths = paths
    if args.exclude_chinese:
        paths = [p for p in paths if not language.chinese_file(p)]
        if len(paths) < 2:
            print(f"排除中文歌后剩余 {len(paths)} 首，混音至少需要 2 首歌", file=sys.stderr)
            return 1
    print(f"分析 {len(paths)} 首(首次含音源分离,之后走缓存)...")
    analyses = analyze_all(paths, io.SAMPLE_RATE)
    if args.exclude_chinese:
        analyses = [a for a in analyses if not language.chinese_track(a, detect=not args.no_auto_phrases)]
        paths = [a.source_path for a in analyses]
        print(f"按语种跳过 {len(source_paths) - len(paths)} 首中文歌")
        if len(paths) < 2:
            print(f"排除中文歌后剩余 {len(paths)} 首，混音至少需要 2 首歌", file=sys.stderr)
            return 1

    print("\n筛选曲目 ...")
    report = {}
    selection = args.output.with_suffix('.selection.json')
    options = dict(style_filter=not args.no_style_filter, report=report)
    if args.select_only:
        from autodj.style import select_tracks
        kept = select_tracks(analyses, **options)
    else:
        seconds = None if args.minutes is None else args.minutes * 60.
        clips, order, plans, kept = plan_set(analyses, seconds, **options)
    if args.exclude_chinese:
        # 规划针对筛后曲库，清单中的原始下标和近邻仍指向输入目录。
        positions = {p: i for i, p in enumerate(source_paths)}
        original = [positions[p] for p in paths]
        rows = [dict(index=i, track=_clean(p.stem), kept=False, reason='chinese')
                for i, p in enumerate(source_paths)]
        for row in report['tracks']:
            row['index'] = original[row['index']]
            if 'neighbors' in row:
                row['neighbors'] = [original[i] for i in row['neighbors']]
            if 'tempo_neighbor' in row:
                row['tempo_neighbor'] = original[row['tempo_neighbor']]
            rows[row['index']] = row
        report.update(exclude_chinese=True, tracks=rows)
    selection.parent.mkdir(parents=True, exist_ok=True)
    selection.write_text(json.dumps(report, ensure_ascii=False, indent=2)+chr(10), encoding='utf-8')
    print(f"保留 {len(kept)}/{len(source_paths)} 首，筛选清单 {selection}")
    if args.select_only:
        return 0
    ans = [analyses[i] for i in kept]
    keep_paths = [paths[i] for i in kept]
    print(f"预测时长 {predict_duration(order, clips, plans) / 60:.1f} 分钟")
    for k, plan in enumerate(plans, 1):
        if plan.get('vocal_entry', {}).get('evidence') == 'instrumental':
            print(f"⚠ #{k} {_clean(ans[order[k]].name)} 没有可完整播放的句首标注，本段仅保留伴奏。")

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
                                plans=plans,
                                preserve_accepted=not args.continuous_accepted)
    print(f"完成 ({time.time() - t0:.1f}s)")

    io.write_audio(args.output, audio, io.SAMPLE_RATE)
    dur = len(audio) / io.SAMPLE_RATE
    compressed = io.write_compressed(args.output, audio, io.SAMPLE_RATE)

    if args.phrase_catalog is None and not args.no_auto_phrases:
        cat = export_phrase_catalog([ans[i] for i in order])
        # 仅当本批使用了至少一条 ASR 自动句界时导出配套目录供核验
        has_asr = any(
            r.get("source") == "asr_whisper"
            for rec in cat["recordings"].values()
            for r in (*rec.get("starts", []), *rec.get("exits", []))
        )
        if has_asr:
            args.output.with_suffix(".phrases.json").write_text(
                json.dumps(cat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    cue = args.output.with_suffix(".cue.json")
    cue.write_text(json.dumps({
        "output": str(args.output),
        "duration": dur,
        "preferences_enabled": not args.no_preferences,
        "order": [_clean(ans[i].name) for i in order],
        "clips": [{"track": _clean(ans[i].name),
                   "pcm_sha256": ans[i].pcm_sha256,
                   "start": clips[i].start, "end": clips[i].end,
                   "bars": clips[i].bars, "energy": round(clips[i].energy, 3)}
                  for i in order],
        "transitions": [
            {"from": _clean(t.from_track), "to": _clean(t.to_track),
             "at": t.at, "bars": t.bars, "fade": t.fade, "tech": t.tech,
             "bpm_from": t.bpm_from, "bpm_to": t.bpm_to,
             "speed_pct": (t.ratio - 1) * 100,
             "a_fade_sec": t.a_fade_sec,
             "corr_db": round(t.corr_db, 2), "tease_at": t.tease_at,
             "anchor_error_pct": round(t.anchor_error, 2),
             "a_window": t.a_window, "b_window": t.b_window,
             "a_bar": t.a_bar, "b_bar": t.b_bar,
             "a_tail_phase": t.a_tail_phase,
             "b_onset_phase": t.b_onset_phase,
             "ramp_start": t.ramp_start,
             "crossfade_end": t.crossfade_end,
             "rhythm_at": t.rhythm_at,
             "a_beat_shift_sec": t.a_beat_shift_sec,
             "a_bass_return_db": t.a_bass_return_db,
             "b_delay_sec": t.b_delay_sec, "a_vocal_end_sec": t.a_vocal_end_sec,
             "entry_trim_db": t.entry_trim_db,
             "b_vocal_pickup_sec": t.b_vocal_pickup_sec,
             "instrumental_handoff": t.instrumental_handoff,
             "hybrid_low": t.hybrid_low, "harm_compat": t.harm_compat,
             "melody_span": t.melody_span, "melody_carve_db": t.melody_carve_db,
             "b_vocal_start_sec": t.b_vocal_start_sec, "echo_tail_sec": t.echo_tail_sec,
             "a_vocal_event": t.a_vocal_event, "b_vocal_event": t.b_vocal_event,
             "entry_uncertain": t.entry_uncertain, "vocal_entry": t.vocal_entry,
             "vocal_exit": t.vocal_exit,
             "tease_window": t.tease_window, "level_bridge_db": t.level_bridge_db,
             "accepted_recipe_reused": t.accepted_recipe_reused, "frozen_audio": t.frozen_audio}
            for t in transitions],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n输出 {args.output}  ({int(dur) // 60}m{int(dur) % 60:02d}s)")
    if compressed:
        print("压缩版(试听用):")
        for f in compressed:
            print(f"  {f}  ({f.stat().st_size / 1e6:.0f} MB)")
    print(f"     {cue}")
    print("\n过渡点(用于试听定位):")
    for t in transitions:
        ramp_s = t.bars * 4 * 60.0 / t.bpm_from if t.bpm_from > 0 else 0.0
        fade_s = t.fade * 4 * 60.0 / t.bpm_to if t.bpm_to > 0 else 0.0
        print(f"  {int(t.at) // 60}:{int(t.at) % 60:02d}  "
              f"{_clean(t.from_track)[:20]:<20} → {_clean(t.to_track)[:20]:<20} "
              f"{t.tech:<11} ramp {t.bars:2}小节({ramp_s:4.0f}s) "
              f"fade {t.fade}小节({fade_s:4.0f}s) 补偿 {t.corr_db:+.1f}dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
