#!/usr/bin/env python3
"""给一对素材生成 2-4 个过渡手法的**真实渲染候选**,供人试听选择。

用法:
    # 单对试听(原行为)
    .venv/bin/python tools/audition_transition.py "music_wav/A.wav" "music_wav/B.wav"
    .venv/bin/python tools/audition_transition.py "music_wav/A.wav" "music_wav/B.wav" --choose bass_swap

    # 批量:从成品 cue 一次性生成全部过渡的候选,大幅降低标注门槛
    .venv/bin/python tools/audition_transition.py --from-cue out/playlist_v51.cue.json
    .venv/bin/python tools/audition_transition.py --from-cue out/playlist_v51.cue.json --only 5,9

    # 从两版成品直接截取同一曲对的前后对照(保留各自真实窗口与增益)
    .venv/bin/python tools/audition_transition.py --from-cue out/playlist_v59.cue.json \
        --compare-cue out/playlist_v58.cue.json --only 8,10,21,22,25

背景:过渡手法不该由一条规则一锤定音。这个项目里唯一可用的 ground truth 是
用户的耳朵(十九个候选指标在五处已知答案上全部分不开)。与其继续发明一个
无法验证的万能评分,不如把自动化用来缩小候选集,把最终选择放回人耳。

做法:对同一对 A→B 强制各自手法(bass_swap / phrase_drop / tight / blend),
每一条都走**渲染真正用的那条管线**(plan_transition + render 的分轨合成),
各自渲染出同一窗口的一小段,另存成竞品片段。参数、窗口、bpm 变更全列出,
试听完在 `--choose` 里记录偏好。

设计约束:
- 独立于 plan_set/plan_all 的序列约束 —— 试听候选时不应用「连续手法」逻辑,
  否则轮到 bass_swap 的第二首会被判定成别的。
- 和渲染共用 plan_transition:候选评分与最终成品读到的窗口完全一致,
  检查器以 transition 记录为准,不让工具自己重算一遍。
- 输出刻在 out/audition/ 下,竞品片段 15~25 秒(bars 前后的原速段 + 过渡窗)。

`--from-cue` 模式:从成品 cue 读 34 处过渡,对每处生成候选。为压低标注负担,
默认只渲染**渲染真实选的手法 + 1 个最可能的对手**(见 `_contrast_tech`),
而不是 6 手法全渲 —— 34×2=68 个片段 vs 34×6=204 个。`--all` 可以强制全渲。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.pipeline import analyze_track
from autodj.clip import Clip
from autodj.render import plan_transition, render

CANDIDATES: list[tuple[str, int]] = [
    ("bass_swap", 4),      # 分层鼓桥:B 鼓从 percussion 渐入,主 kick 延后
    ("vocal_handoff", 4),  # A 收句后 B 接句;鼓/低频仍走 bass_swap
    ("phrase_drop", 2),    # 乐句头砸进:B 满功率进场,A 快速让位
    ("tight", 4),          # 紧切:A 让位后 B 直接接词
    ("blend", 4),          # 慢换:均匀 crossfade
    ("echo_throw", 4),     # A 的最后一句用回声散掉,不要求 A 收句(F4 的 8 首)
    ("vocal_echo_out", 4), # 只甩出人声尾词,鼓与低频不回声
]

# 每个候选取窗口两端的原速段多少秒,让过渡有上下文可听。
CONTEXT_SEC = 6.0


def _clean(name: str) -> str:
    return name.replace("[DLBunny.com][bilibili]", "").strip()


def _make_pair(path_a: Path, path_b: Path, sr: int):
    """把两首包成 render 需要的 (analyses, order, clips, paths)。"""
    a = analyze_track(path_a, sr, __import__("pyloudnorm").Meter(sr))
    b = analyze_track(path_b, sr, __import__("pyloudnorm").Meter(sr))
    # 片段就取稳定区间 —— 过渡规划只需要讨论窗口,不需要整段审美。
    def _clip(t):
        g = t.grid
        n = len(g.bars)
        return Clip(float(g.bars[0]), float(g.bars[-1]), n - 1)
    ca, cb = _clip(a), _clip(b)
    return [a, b], [0, 1], [ca, cb], [path_a, path_b]


def _render_one(plan: dict, tech: str, fade: int, analyses, order, clips,
                paths, sr: int, out_path: Path) -> dict:
    """渲染单个手法候选到 out_path,返回 transition 记录。"""
    p = dict(plan)
    p["tech"], p["fade"] = tech, fade
    # 强制另一手法的试听不能携带自动主唱接力的延后时序。
    if tech != plan["tech"]:
        p.pop("b_delay_sec", None)
        p.pop("a_vocal_end_sec", None)
        p.pop("b_vocal_pickup_sec", None)
        p.pop("instrumental_handoff", None)
        p.pop('b_vocal_start_sec',None)
        p.pop('vocal_effect',None)
        p.pop('echo_tail_sec',None)
        p.pop('swap',None)
    if tech=='vocal_echo_out':
        p.update(vocal_effect='echo',echo_tail_sec=p['b_bar']/2.,
                 a_vocal_end_sec=p.get('a_vocal_end_sec') or p['b_bar']/2.,
                 b_delay_sec=2.*p['b_bar'])
    # fade 变了,A 侧 crossfade 源片段长度也要跟着变,否则两侧长度不一致
    # (a_fade_sec = fade × b_bar × ratio,render 里的不变式会拦下它)。
    p["a_fade_sec"] = fade * p["b_bar"] * p["ratio"]
    if 'hybrid_low' in p:
        from autodj.render import phase2_plan
        p = phase2_plan(analyses[order[0]], analyses[order[1]], p)
    audio, transitions = render(analyses, order, clips, paths, plans=[p])
    tr = transitions[0]
    # 切片用**成品时间轴**:过渡发生在 at 附近。A 的原速段一直放到过渡,
    # B 的 crossfade 接在后头 —— 成品里这段是连续的,不能拿各自的本地轴拼。
    at = tr.at
    w0 = max(0.0, at - CONTEXT_SEC)
    w1 = min(len(audio) / sr, at + tr.fade * tr.b_bar + CONTEXT_SEC)
    i0, i1 = int(w0 * sr), int(w1 * sr)
    seg = audio[i0:i1] if i1 > i0 else audio[0:0]
    sf.write(out_path, seg, sr)
    return {"tech": tech, "fade": fade, "corr": tr.corr_db, "at": tr.at,
            "len": len(seg) / sr}


# 手法之间的"对手关系":渲染选了 X 时,Y 是最值得拿来做对比的候选。
# 不是任意挑 —— 选最可能"听起来更好"的那种,这样用户标"换"才有信息量。
#   blend 的对手是 bass_swap(分层 vs 平淡)
#   bass_swap 的对手是 phrase_drop(分层 vs 砸进)或 tight(分层 vs 紧切)
#   phrase_drop 的对手是 vocal_handoff(硬砸 vs 主唱交接)
#   vocal_handoff 的对手是 echo_throw(收句 vs 散句)
#   tight 的对手是 blend(紧切 vs 平淡)
#   echo_throw 的对手是 blend(散句 vs 平淡)
_CONTRAST: dict[str, str] = {
    "blend": "bass_swap",
    "bass_swap": "tight",       # 默认对手;bass_swap 已连击时规则会换,这里不模拟
    "phrase_drop": "vocal_handoff",
    "vocal_handoff": "echo_throw",
    "tight": "blend",
    "echo_throw": "blend",
    "vocal_echo_out": "vocal_handoff",
    "vocal_over_beat": "bass_swap",
}


def _contrast_tech(real_tech: str) -> str:
    """渲染选 real_tech 时,挑一个对手让用户比较。"""
    return _CONTRAST.get(real_tech, "blend")


def _fade_for(tech: str) -> int:
    """手法对应的默认 fade 小节数。"""
    for t, f in CANDIDATES:
        if t == tech:
            return f
    return 4


def _out_name(a_name: str, b_name: str, tech: str) -> str:
    return f"{_clean(a_name)[:14]}_{_clean(b_name)[:14]}_{tech}.wav"


def _choice_key(a_name: str, b_name: str) -> str:
    """和已有 choices.json 的 key 格式一致(14 字符截断 + ' → ')。"""
    return f"{_clean(a_name)[:14]} → {_clean(b_name)[:14]}"


def _find_track(source: Path, cue_name: str) -> Path | None:
    """从 cue 里的 clean 名字反查素材文件。

    cue 用的是 _clean 后的名字(不含 [DLBunny...] 前缀),文件名带前缀。
    用子串匹配:cue 名字是文件 stem 的 _clean 后缀的子串即可。
    """
    needle = cue_name.strip().lower()
    if not source.is_dir():
        return None
    for p in sorted(source.iterdir()):
        if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
            continue
        # 文件 stem 去前缀后小写,看 cue 名是不是它的子串
        stem_clean = _clean(p.stem).strip().lower()
        if needle in stem_clean or stem_clean in needle:
            return p
    # 子串匹配失败的退路:cue 名的前 14 字符
    for p in sorted(source.iterdir()):
        if not p.is_file() or p.suffix.lower() not in io.AUDIO_SUFFIXES:
            continue
        if _clean(p.stem).strip()[:14].lower() == cue_name.strip()[:14].lower():
            return p
    return None


def _resolve_source(cue_path: Path) -> Path:
    """从 cue 文件路径猜素材目录。out/playlist_vN.cue.json 通常对应
    music_sum_wav(大集合)或 music_wav(小集合)。优先大集合。"""
    for cand in ("music_sum_wav", "music_wav"):
        d = cue_path.parent.parent / cand
        if d.is_dir():
            return d
    # 兜底:当前目录下找 wav 最多的目录
    best, best_n = None, 0
    for d in cue_path.parent.parent.iterdir():
        if not d.is_dir() or d.name.startswith("."):
            continue
        n = sum(1 for p in d.iterdir() if p.suffix.lower() in io.AUDIO_SUFFIXES)
        if n > best_n:
            best, best_n = d, n
    return best or Path("music_wav")


def generate_pair(a_path: Path, b_path: Path, sr: int, out_dir: Path,
                  techs: list[tuple[str, int]] | None = None) -> dict:
    """为一对 A→B 生成候选片段,返回 {plan, candidates: [...]}。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    analyses, order, clips, paths = _make_pair(a_path, b_path, sr)
    plan = plan_transition(analyses[0], analyses[1], clips[0], clips[1], 0.0, 0.0)
    a_name, b_name = analyses[0].name, analyses[1].name
    techs = techs or CANDIDATES
    cands = []
    for tech, fade in techs:
        out_path = out_dir / _out_name(a_name, b_name, tech)
        info = _render_one(plan, tech, fade, analyses, order, clips, paths, sr,
                          out_path)
        cands.append(info)
    return {"plan": plan, "candidates": cands,
            "a_name": a_name, "b_name": b_name}


def export_comparisons(before_cue: Path, after_cue: Path, out_dir: Path,
                       only: set[int] | None = None,
                       include_new_pairs: bool = False) -> int:
    """直接剪成品,不重新选段或归一。manifest 保留每条摘录的真实时间轴。"""
    before = json.loads(before_cue.read_text(encoding="utf-8"))
    after = json.loads(after_cue.read_text(encoding="utf-8"))
    old = {(t["from"], t["to"]): t for t in before["transitions"]}
    selected = [(i, t) for i, t in enumerate(after["transitions"], 1)
                if not only or i in only]
    if only and only - {i for i, _ in selected}:
        raise ValueError("--only 包含超出 cue 范围的序号")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, t in selected:
        pair = (t["from"], t["to"])
        if pair not in old and not include_new_pairs:
            raise ValueError(f"旧 cue 找不到同一曲对: {pair}")
        row = {"index": i, "from": pair[0], "to": pair[1], "new_pair": pair not in old}
        versions = [("after", after, after_cue, t)]
        if pair in old:
            versions.insert(0, ("before", before, before_cue, old[pair]))
        for label, meta, cue_path, tr in versions:
            wav = io.mix_audio_path(cue_path, meta.get("output"))
            with sf.SoundFile(wav) as source:
                sr = source.samplerate
                start = max(0.0, tr["at"] - CONTEXT_SEC)
                end_xf = tr.get("crossfade_end")
                if end_xf is None:
                    end_xf = (tr["at"] + tr["b_window"][1] - tr["b_window"][0]
                              + tr.get("b_delay_sec", 0.0))
                end = min(len(source) / sr, end_xf + CONTEXT_SEC)
                source.seek(round(start * sr))
                audio = source.read(round((end - start) * sr),
                                    dtype="float32", always_2d=True)
                path = out_dir / f"{i:02d}_{label}.wav"
                sf.write(path, audio, sr, subtype="PCM_16")
                version = re.search(r'(?:^|_)v(\d+)', cue_path.stem)
                row[label] = {"path": str(path), "start": start, "end": end,
                              "transition": tr,
                              "version": int(version[1]) if version else cue_path.stem.removesuffix('.cue')}
        manifest.append(row)
        previous = f"{old[pair]['tech']}/{old[pair]['fade']}" if pair in old else "新曲对"
        print(f"[{i:2}] {pair[0][:26]} → {pair[1][:26]}  "
              f"{previous} → {t['tech']}/{t['fade']}")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"输出 {len(manifest)} 组前后对照: {out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="为 A→B 渲染候选过渡手法片段")
    ap.add_argument("a", type=Path, nargs="?",
                    help="A 音频文件(单对模式)")
    ap.add_argument("b", type=Path, nargs="?",
                    help="B 音频文件(单对模式)")
    ap.add_argument("--choose", type=str, default="",
                    help="把选中的手法记进 out/audition/choices.json")
    ap.add_argument("--from-cue", type=Path, default=None,
                    help="批量模式:从成品 cue 读所有过渡,逐对生成候选")
    ap.add_argument("--source", type=Path, default=None,
                    help="批量模式下手动指定素材目录(默认从 cue 路径猜)")
    ap.add_argument("--only", type=str, default="",
                    help="批量模式下只渲指定序号(1-based,逗号分隔,如 5,9,12)")
    ap.add_argument("--all", action="store_true",
                    help="批量模式下渲全部 6 手法(默认只渲渲染选手法 + 1 个对手)")
    ap.add_argument("--skip-done", action="store_true",
                    help="批量模式跳过 choices.json 里已标注的对")
    ap.add_argument("--compare-cue", type=Path,
                    help="旧版 cue;与 --from-cue 新版成品生成同曲对前后摘录")
    ap.add_argument("--output-dir", type=Path, default=Path("out/audition"),
                    help="试听输出目录")
    ap.add_argument("--include-new-pairs", action="store_true",
                    help="前后对照允许换曲后的新搭配,仅导出新版并明确标记")
    args = ap.parse_args(argv)

    outs = args.output_dir
    outs.mkdir(parents=True, exist_ok=True)
    sr = io.SAMPLE_RATE

    if args.compare_cue is not None:
        if args.from_cue is None:
            ap.error("--compare-cue 需要 --from-cue 指定新版 cue")
        try:
            only = {int(x) for x in args.only.split(",") if x.strip()}
            return export_comparisons(args.compare_cue, args.from_cue, outs, only,
                                      args.include_new_pairs)
        except (ValueError, OSError, KeyError) as e:
            ap.error(str(e))

    # ---------- 单对模式(原行为) ----------
    if args.from_cue is None:
        if args.a is None or args.b is None:
            ap.error("单对模式需要 a 和 b 两个文件,或用 --from-cue 批量模式")
        return _single_pair(args.a, args.b, args.choose, outs, sr)

    # ---------- 批量模式 ----------
    return _from_cue(args.from_cue, args.source, args.only, args.all,
                     args.skip_done, outs, sr)


def _single_pair(a_path: Path, b_path: Path, choose: str, outs: Path,
                 sr: int) -> int:
    """原单对模式:渲 6 手法,可选 --choose 记录偏好。"""
    a_name = _clean(a_path.stem)
    b_name = _clean(b_path.stem)
    print(f"A = {a_name}\nB = {b_name}")

    analyses, order, clips, paths = _make_pair(a_path, b_path, sr)
    plan = plan_transition(analyses[0], analyses[1], clips[0], clips[1], 0.0, 0.0)
    t_exit, a_bar = plan["t_exit"], plan["a_bar"]
    b_start, b_bar = plan["b_start"], plan["b_bar"]
    ramp_at = plan.get("ramp_at", t_exit - a_bar * plan["bars"])
    print(f"A 轴 ramp@{ramp_at:.1f}s\t退出@{t_exit:.1f}s\t"
          f"B 轴进入@{b_start:.1f}s\t变速{(plan['ratio'] - 1) * 100:+.1f}%\n")

    result = generate_pair(a_path, b_path, sr, outs)
    for info in result["candidates"]:
        print(f"  {info['tech']:<12s} fade={info['fade']}  "
              f"corr={info['corr']:+.1f}dB  @{info['at'] / 60:.1f}m  "
              f"{info['len']:4.1f}s", flush=True)

    if not choose:
        print("\n试听完用 --choose $手法 记录偏好。候选在 out/audition/ 下")
        return 0
    if choose not in [t for t, _ in CANDIDATES]:
        print(f"  --choose 必须是 {[t for t, _ in CANDIDATES]} 之一,"
              f"收到 {choose}", file=sys.stderr)
        return 1
    choosename = outs / "choices.json"
    choices = json.loads(choosename.read_text()) if choosename.exists() else {}
    key = _choice_key(a_path.stem, b_path.stem)
    choices[key] = choose
    choosename.write_text(json.dumps(choices, ensure_ascii=False, indent=2))
    print(f"\n已记录:{key} → {choose} ({choosename})")
    return 0


def _from_cue(cue_path: Path, source: Path | None, only: str, all_techs: bool,
              skip_done: bool, outs: Path, sr: int) -> int:
    """批量模式:从成品 cue 读所有过渡,逐对生成候选。"""
    if not cue_path.exists():
        print(f"找不到 cue: {cue_path}", file=sys.stderr)
        return 1
    meta = json.loads(cue_path.read_text(encoding="utf-8"))
    trans = meta["transitions"]
    order = meta["order"]
    print(f"从 {cue_path.name} 读到 {len(trans)} 处过渡\n")

    source = source or _resolve_source(cue_path)
    if not source.is_dir():
        print(f"素材目录不存在: {source}", file=sys.stderr)
        return 1
    print(f"素材目录: {source}")

    only_set = set()
    if only:
        try:
            only_set = {int(x) for x in only.split(",") if x.strip()}
        except ValueError:
            print(f"--only 格式错: {only}(应是 1-based 序号,逗号分隔)", file=sys.stderr)
            return 1

    choosename = outs / "choices.json"
    choices = json.loads(choosename.read_text()) if choosename.exists() else {}

    todo, skipped_done, skipped_only, missing = 0, 0, 0, 0
    for i, t in enumerate(trans, 1):
        if only_set and i not in only_set:
            skipped_only += 1
            continue
        a_name, b_name = t["from"], t["to"]
        key = _choice_key(a_name, b_name)
        if skip_done and key in choices:
            skipped_done += 1
            continue
        pa = _find_track(source, a_name)
        pb = _find_track(source, b_name)
        if pa is None or pb is None:
            missing += 1
            print(f"  [{i:2}/{len(trans)}] 跳过(找不到素材): "
                  f"{a_name[:28]} → {b_name[:28]}")
            continue
        todo += 1
        real_tech = t["tech"]
        if all_techs:
            techs = CANDIDATES
            opp_label = "全部"
        else:
            opp = _contrast_tech(real_tech)
            techs = [(real_tech, _fade_for(real_tech)),
                     (opp, _fade_for(opp))]
            opp_label = techs[1][0] if len(techs) > 1 else "-"
        print(f"\n[{i:2}/{len(trans)}] {a_name[:30]} → {b_name[:30]}  "
              f"渲染选={real_tech}  对手={opp_label}")
        try:
            result = generate_pair(pa, pb, sr, outs, techs)
        except Exception as e:
            print(f"  失败: {e}", file=sys.stderr)
            continue
        for info in result["candidates"]:
            mark = " (渲染选)" if info["tech"] == real_tech else ""
            print(f"  {info['tech']:<12s} fade={info['fade']}  "
                  f"corr={info['corr']:+.1f}dB  {info['len']:4.1f}s{mark}",
                  flush=True)

    print(f"\n--- 汇总 ---")
    print(f"生成 {todo} 对,跳过已标 {skipped_done},跳过 --only 外 {skipped_only},"
          f"缺素材 {missing}")
    print(f"候选在 {outs}/")
    print(f"已标注: {len(choices)} 处,在 {choosename}")
    if todo:
        print(f"\n试听完逐对用 --choose 记录,或运行:")
        print(f"  .venv/bin/python tools/audition_transition.py <a> <b> --choose <手法>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
