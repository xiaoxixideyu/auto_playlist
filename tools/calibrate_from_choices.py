#!/usr/bin/env python3
"""把 `audition_transition.py` 记下的 choices.json 当作 ground truth,校验手法规则。

这个项目里唯一可用的 ground truth 是用户的耳朵(十九个候选指标在五处已知
答案上全部分不开,见 `tools/metric_search.py`)。`audition_transition.py`
让用户在 A→B 的若干手法候选里挑偏好,写到 out/audition/choices.json。但那个
文件之前没人读 —— 试听完就忘,手法规则改一次就和它对不上也不知道。

这个工具把每条 choice 当作 (A, B, preferred_tech) 的标注:
  1. 在素材目录里找这对 A 和 B 的文件(用名字模糊匹配,choices 里的名字被
     截断到 14 字符,见 audition_transition.py:116)
  2. 用 `_make_pair` 的同款方式包成 (analyses, order, clips, paths),
     跑 `plan_transition` —— 它内部会真的调 `_pick_technique`,所以这里
     复算的就是渲染真实选的手法
  3. 对比渲染选的 vs 用户选的,报告 mismatch

用法:
    python tools/calibrate_from_choices.py
    python tools/calibrate_from_choices.py --source music_wav

设计约束:
- 不复制 `_pick_technique` 的逻辑。`plan_transition` 是渲染真正用的入口,
  这里直接调它。AGENTS「检查器不要复制被测逻辑」的同款约束。
- `audition_transition.py` 在生成候选时**故意绕过** plan_all 的序列约束
  (recent 列表),那是设计如此:试听时这一对不受上一对影响。校验这里也
  不传 recent —— 我们要验证的是「单对的素材判据」,不是序列多样性那一层。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.analyze import analyze_beats_file
from autodj.clip import Clip
from autodj.pipeline import analyze_track
from autodj.render import plan_transition

import pyloudnorm


def _clean(name: str) -> str:
    """和 audition_transition.py 的 _clean 保持一致,choices key 用的是它。"""
    return name.replace("[DLBunny.com][bilibili]", "").strip()


def _find_track(path: Path, needle: str) -> Path | None:
    """在 source 目录里按名字子串找素材。choices 的 key 用 _clean 后的名字
    截断到 14 字符(audition_transition.py:116),所以这里只要求子串匹配。"""
    needle = _clean(needle).lower()
    for p in sorted(path.iterdir()):
        if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
            continue
        if needle in _clean(p.stem).lower():
            return p
    return None


def _make_pair(path_a: Path, path_b: Path, sr: int):
    """和 audition_transition.py:_make_pair 同款 —— 校验和生成用同一入口。"""
    meter = pyloudnorm.Meter(sr)
    a = analyze_track(path_a, sr, meter)
    b = analyze_track(path_b, sr, meter)
    def _clip(t):
        g = t.grid
        n = len(g.bars)
        return Clip(float(g.bars[0]), float(g.bars[-1]), max(n - 1, 1))
    return [a, b], [0, 1], [_clip(a), _clip(b)], [path_a, path_b]


def check_one(choices_path: Path, source: Path, sr: int) -> tuple[int, int, list]:
    """返回 (匹配数, mismatch数, 详情)。"""
    if not choices_path.exists():
        print(f"没有 {choices_path},先跑 audition_transition.py --choose 记偏好",
              file=sys.stderr)
        return 0, 0, []

    choices = json.loads(choices_path.read_text(encoding="utf-8"))
    if not choices:
        print(f"{choices_path} 是空的", file=sys.stderr)
        return 0, 0, []

    details = []
    matched = 0
    mismatches = 0
    for key, preferred in choices.items():
        if " → " not in key:
            print(f"  跳过格式异常的 key: {key!r}", file=sys.stderr)
            continue
        a_name, b_name = [s.strip() for s in key.split(" → ", 1)]
        pa = _find_track(source, a_name)
        pb = _find_track(source, b_name)
        if pa is None or pb is None:
            print(f"  找不到素材: {a_name!r} 或 {b_name!r}", file=sys.stderr)
            continue
        try:
            analyses, order, clips, paths = _make_pair(pa, pb, sr)
            plan = plan_transition(analyses[0], analyses[1], clips[0], clips[1],
                                   0.0, 0.0)
        except Exception as e:
            print(f"  规划失败 {a_name!r}→{b_name!r}: {e}", file=sys.stderr)
            continue
        picked = plan["tech"]
        ok = (picked == preferred)
        matched += 1
        if not ok:
            mismatches += 1
        details.append({
            "a": a_name, "b": b_name,
            "preferred": preferred, "picked": picked, "ok": ok,
            "ratio": plan["ratio"], "fade": plan["fade"],
            "b_role": plan.get("b_onset_phase", "unknown"),
        })
    return matched, mismatches, details


def _pending(cue_path: Path, choices_path: Path) -> int:
    """列出 cue 里所有过渡,标出哪些已标、哪些待标。给用户一个进度视图。"""
    if not cue_path.exists():
        print(f"找不到 cue: {cue_path}", file=sys.stderr)
        return 1
    meta = json.loads(cue_path.read_text(encoding="utf-8"))
    trans = meta["transitions"]
    choices = json.loads(choices_path.read_text()) if choices_path.exists() else {}

    done = 0
    pending = []
    for i, t in enumerate(trans, 1):
        key = f"{t['from'][:14]} → {t['to'][:14]}"
        # key 可能不严格匹配(14 字符截断),用子串兜底
        marked = key in choices
        if not marked:
            for ck in choices:
                if t["from"][:14] in ck or t["to"][:14] in ck:
                    marked = True
                    key = ck
                    break
        if marked:
            done += 1
            print(f"  [{i:2}/{len(trans)}] ✓ {t['from'][:30]} → {t['to'][:30]}  "
                  f"渲染={t['tech']:<12} 标={choices[key]}")
        else:
            pending.append((i, t))
            print(f"  [{i:2}/{len(trans)}] · {t['from'][:30]} → {t['to'][:30]}  "
                  f"渲染={t['tech']:<12} 待标")

    print(f"\n已标 {done}/{len(trans)},待标 {len(pending)}")
    if pending:
        # 给一个能直接复制粘贴的批量命令
        nums = ",".join(str(i) for i, _ in pending[:5])
        print(f"\n批量生成候选(前 5 处):")
        print(f"  .venv/bin/python tools/audition_transition.py "
              f"--from-cue {cue_path} --only {nums} --skip-done")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="用 choices.json 校验手法规则")
    # 默认按存在的目录选:choices 里的歌往往来自更大的集合(music_sum_wav),
    # music_wav 只是 11 首的子集试听集。先大集合,找不到再退到小集合。
    default_src = (Path("music_sum_wav") if Path("music_sum_wav").is_dir()
                   else Path("music_wav"))
    ap.add_argument("--source", type=Path, default=default_src,
                    help=f"素材目录(默认 {default_src})")
    ap.add_argument("--choices", type=Path, default=Path("out/audition/choices.json"),
                    help="偏好文件(默认 out/audition/choices.json)")
    ap.add_argument("--strict", action="store_true",
                    help="有 mismatch 就返回非零")
    ap.add_argument("--pending", type=Path, default=None,
                    help="报告模式:读一个 cue 文件,列出还没标注的过渡")
    args = ap.parse_args(argv)

    # ---------- 报告模式:列出还没标的 ----------
    if args.pending is not None:
        return _pending(args.pending, args.choices)

    if not args.source.is_dir():
        print(f"目录不存在: {args.source}", file=sys.stderr)
        return 1

    sr = io.SAMPLE_RATE
    matched, mismatches, details = check_one(args.choices, args.source, sr)
    if matched == 0:
        print("没有匹配的标注,什么也没校验")
        return 0

    print(f"校验 {matched} 处标注,匹配 {matched - mismatches},不匹配 {mismatches}\n")
    print(f"{'A':<22} {'B':<22} {'用户选':<14} {'渲染选':<14} {'变速':>7} {'fade':>5}  结果")
    print("-" * 90)
    for d in details:
        flag = "OK " if d["ok"] else "MISS"
        print(f"{d['a'][:22]:<22} {d['b'][:22]:<22} "
              f"{d['preferred']:<14} {d['picked']:<14} "
              f"{(d['ratio'] - 1) * 100:+6.1f}% {d['fade']:>5}  {flag}")

    print()
    if mismatches == 0:
        print(f"全部 {matched} 处与用户偏好一致")
    else:
        print(f"{mismatches} 处与用户偏好不一致 —— 改了手法规则后跑这个,"
              f"看哪些 case 翻车")
    return 1 if args.strict and mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
