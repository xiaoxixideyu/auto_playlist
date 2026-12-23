#!/usr/bin/env python3
"""路线 B 端到端训练脚本：专业人类 DJ 对抗判别器 + 离线强化学习（RL）自主优化。

运行流程：
  1. 扫描 `data/pro_dj_mixes/` 中的真实专业人类 DJ Mix（支持无标注自动 CLAP 突变检测，
     也支持附带同名 `.txt` 时间表或 `.cue.json`），切出 20 秒真实换歌正样本并提取 24 维抗作弊特征；
     （若尚未放入专业 DJ Mix，可加 `--bootstrap` 先用你已认可的 👍 真实过渡音频跑通完整流程）
  2. 从本地曲库渲染 Auto-DJ 过渡（+ 你的 👎 负样本 + 4 类受控物理硬负样本）作为负样本池；
  3. 训练 PyTorch 残差 MLP 对抗判别器 `TransitionDiscriminator`，并强制运行四重反作弊校验
     （5 折 CV AUC / FLAC↔128k AAC 编码器不变性 / 人工劣化单调下降校验）；
  4. 在真实曲对上运行多动作完整重解渲染（`ACTION_SPACE`），用对抗判别器给出实时无缝奖励，
     通过优势加权策略梯度训练 `TransitionRLPolicy`；
  5. 仅当验证集奖励严格跑赢 baseline 且全部反作弊门禁通过时，才标记 `gate_passed=True`。

用法示例：
  .venv/bin/python tools/rl_train.py --pro-dir data/pro_dj_mixes --pairs 24
  .venv/bin/python tools/rl_train.py --bootstrap --pairs 12   # 无专业 DJ 文件时的自举验证模式
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyloudnorm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import io
from autodj.analyze.genre import populate_genre_features
from autodj.clip import choose_clip
from autodj.live.levels import live_track_gain, live_vocal_balance
from autodj.live.library import LibraryManager
from autodj.pipeline import analyze_track
from autodj.preferences import FEEDBACK, clean_name, preference_scope
from autodj.rl.discriminator import TransitionDiscriminator, synthesize_hard_negative_clips
from autodj.rl.env import ACTION_SPACE, extract_pair_state, render_transition_window_20s
from autodj.rl.features import AUDIO_FEATURE_NAMES, CLIP_SEC, extract_transition_audio_features
from autodj.rl.policy import TransitionRLPolicy
from autodj.rl.pro_extractor import extract_pro_mix_samples


def _build_local_index() -> dict[str, Path]:
    by_title: dict[str, Path] = {}
    mgr = LibraryManager(discover_dev_dirs=True)
    try:
        for t in mgr.query_tracks(only_recommend_enabled=False, min_tier=0):
            p = Path(t.path)
            if p.is_file():
                by_title[t.title] = p
                by_title[p.stem] = p
                by_title[clean_name(p.stem)] = p
    finally:
        mgr.close()
    for d in (
        ROOT / "music_sum_wav",
        ROOT / "out/melodic_trap/tracks",
        ROOT / "out/hiphop_fresh/tracks",
        ROOT / "out/hiphop_holdout/tracks",
        ROOT / ".cache/lx_downloads",
    ):
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES:
                    by_title.setdefault(clean_name(p.stem), p)
                    by_title.setdefault(p.stem, p)
    return by_title


def _find_path(name: str, by_title: dict[str, Path]) -> Path | None:
    cn = clean_name(name)
    if cn in by_title:
        return by_title[cn]
    if name in by_title:
        return by_title[name]
    low = cn.lower()
    return next((p for k, p in by_title.items() if low in k.lower() or k.lower() in low), None)


def _load_feedback_pairs(by_title: dict[str, Path]) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    pos_pairs: list[tuple[Path, Path]] = []
    neg_pairs: list[tuple[Path, Path]] = []
    if not FEEDBACK.is_file():
        return pos_pairs, neg_pairs
    meta = json.loads(FEEDBACK.read_text(encoding="utf-8"))
    by_pair: dict[tuple[str, str], tuple[int, Path, Path]] = {}
    for s in meta.get("sessions", []):
        if s.get("baseline") != "live_dj_console":
            continue
        for o in s.get("observations", []):
            lbl = 1 if o.get("verdict") == "accepted" else (0 if "pair_mismatch" in o.get("issues", ()) else None)
            if lbl is None:
                continue
            pa, pb = _find_path(str(o.get("from", "")), by_title), _find_path(str(o.get("to", "")), by_title)
            if pa and pb:
                by_pair[(clean_name(str(o["from"])), clean_name(str(o["to"])))] = (lbl, pa, pb)
    for lbl, pa, pb in by_pair.values():
        (pos_pairs if lbl == 1 else neg_pairs).append((pa, pb))
    return pos_pairs, neg_pairs


def main() -> int:
    ap = argparse.ArgumentParser(description="路线 B：专业 DJ 对抗判别器 + 离线 RL 衔接优化")
    ap.add_argument("--pro-dir", type=Path, default=ROOT / "data/pro_dj_mixes", help="存放专业人类 DJ Mix 长音频的目录")
    ap.add_argument("--bootstrap", action="store_true", help="目录暂无专业 Mix 时，用已有 👍 认可过渡 + 受控硬负样本自举验证整条管线")
    ap.add_argument("--pairs", type=int, default=16, help="用于离线 RL 策略自博弈的真实曲对数")
    ap.add_argument("--export-ab", type=Path, default=None, help="导出前 5 组 RL 策略 vs 原基线的 20 秒 A/B 试听对比 WAV")
    ap.add_argument("--fast", action="store_true", help="快速模式：跳过 20s 片段内 CLAP 测地线特征以加快调试")
    args = ap.parse_args()

    use_clap = not args.fast
    sr = io.SAMPLE_RATE
    meter = pyloudnorm.Meter(sr)
    by_title = _build_local_index()
    tcache: dict[str, tuple] = {}

    def load_t(p: Path):
        rp = str(p.resolve())
        if rp not in tcache:
            tr = analyze_track(p, sr, meter)
            populate_genre_features([tr])
            clip = choose_clip(tr, target_sec=110.0)
            tcache[rp] = (tr, clip, live_track_gain(tr, clip), live_vocal_balance(tr, clip))
        return tcache[rp]

    # ── 阶段 1：收集正样本（优先真实专业 DJ Mix） ────────────────────────────
    args.pro_dir.mkdir(parents=True, exist_ok=True)
    pro_files = sorted(
        p for p in args.pro_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in io.AUDIO_SUFFIXES
    )
    pos_feats: list[dict[str, float]] = []
    pos_weights: list[float] = []
    neg_feats: list[dict[str, float]] = []
    neg_weights: list[float] = []
    clean_clips_for_ctrl: list[np.ndarray] = []

    if pro_files:
        print(f"[1/4] 发现 {len(pro_files)} 场专业人类 DJ Mix，开始自动检测换歌窗并提取 24 维特征…", flush=True)
        for mf in pro_files:
            t0 = time.time()
            rows = extract_pro_mix_samples(mf, sr=sr, use_clap=use_clap, use_demucs=True)
            det = rows[0]["detector"] if rows else "none"
            print(f"  · {mf.name}: 提取 {len(rows)} 处专业换歌样本 [{det}] ({time.time() - t0:.1f}s)", flush=True)
            for r in rows:
                pos_feats.append(r["features"])
                pos_weights.append(1.0)
            # 从前几场专业 Mix 取 20s 实录样本用于四重反作弊校验
            if rows and len(clean_clips_for_ctrl) < 3:
                try:
                    raw_m = io.load_audio(mf, sr)
                    c0 = int(round(float(rows[len(rows) // 2]["at_sec"]) * sr))
                    hn = int(round(0.5 * CLIP_SEC * sr))
                    if c0 - hn >= 0 and c0 + hn <= len(raw_m):
                        clean_clips_for_ctrl.append(raw_m[c0 - hn: c0 + hn])
                except Exception:
                    pass
    elif not args.bootstrap:
        print(f"目录 {args.pro_dir} 里还没有专业人类 DJ Mix 音频文件。")
        print("请将 5~20 场专业 Hip-Hop / Trap DJ Mix (.mp3/.flac/.wav/.m4a) 放入该目录后再运行，")
        print("或附加 `--bootstrap` 参数先用已有 👍 真实过渡音频自举验证整条对抗 RL 管线。")
        return 1
    else:
        print("[1/4] Bootstrap 模式：使用已有 👍 真实认可过渡作为初始正样本，验证完整对抗 RL 闭环…", flush=True)

    # ── 阶段 2：渲染 Auto-DJ 对照负样本与物理硬负样本 ────────────────────────
    pos_pairs, neg_pairs = _load_feedback_pairs(by_title)
    print(f"[2/4] 加载本地历史反馈曲对：👍 {len(pos_pairs)} 对，👎 {len(neg_pairs)} 对", flush=True)

    autodj_base_feats: list[dict[str, float]] = []
    with preference_scope(False):
        for pa, pb in pos_pairs[: max(16, args.pairs)]:
            try:
                ta, ca, ga, ba = load_t(pa)
                tb, cb, gb, bb = load_t(pb)
                clip20, _ = render_transition_window_20s(ACTION_SPACE[0], ta, pa, ca, ga, ba, tb, pb, cb, gb, bb)
                f = extract_transition_audio_features(clip20, sr, use_clap=use_clap, use_demucs=True)
                autodj_base_feats.append(f)
                if pro_files:
                    # 真正路线 B 对抗目标：Pro Human DJ = 1.0，Auto-DJ 当前版本 = 0.0（其中 👍 权重轻一点避免过严）
                    neg_feats.append(f)
                    neg_weights.append(0.85)
                else:
                    pos_feats.append(f)
                    pos_weights.append(1.0)
                if len(clean_clips_for_ctrl) < 3:
                    clean_clips_for_ctrl.append(clip20)
                for _, bad_clip in synthesize_hard_negative_clips(clip20, sr)[:2]:
                    neg_feats.append(
                        extract_transition_audio_features(bad_clip, sr, use_clap=use_clap, use_demucs=True)
                    )
                    neg_weights.append(0.65)
            except Exception:
                continue

        for pa, pb in neg_pairs[: max(16, args.pairs)]:
            try:
                ta, ca, ga, ba = load_t(pa)
                tb, cb, gb, bb = load_t(pb)
                clip20, _ = render_transition_window_20s(ACTION_SPACE[0], ta, pa, ca, ga, ba, tb, pb, cb, gb, bb)
                f = extract_transition_audio_features(clip20, sr, use_clap=use_clap, use_demucs=True)
                autodj_base_feats.append(f)
                neg_feats.append(f)
                neg_weights.append(1.25)
            except Exception:
                continue

    print(f"  判别器训练集就绪：正样本 {len(pos_feats)} 条，负样本 {len(neg_feats)} 条", flush=True)

    # 打印专业人类 DJ vs Auto-DJ 真实声学差距最大的前 10 维物理特征
    if pro_files and autodj_base_feats:
        print("\n=== 专业人类 Hip-Hop DJ vs Auto-DJ 声学特征真实对比（按标准化差距排序） ===", flush=True)
        gaps = []
        for k in AUDIO_FEATURE_NAMES:
            pv = np.array([f[k] for f in pos_feats], dtype=float)
            av = np.array([f[k] for f in autodj_base_feats], dtype=float)
            sd = max(float(np.std(np.concatenate([pv, av]))), 1e-6)
            z = (float(np.median(av)) - float(np.median(pv))) / sd
            gaps.append((abs(z), z, k, float(np.median(pv)), float(np.median(av))))
        gaps.sort(reverse=True)
        for _, z, k, pmed, amed in gaps[:10]:
            print(f"  {k:24s}: Pro_DJ med={pmed:+7.3f} | AutoDJ med={amed:+7.3f} | gap={z:+.2f}σ", flush=True)

    # ── 阶段 3：训练 PyTorch 对抗判别器 + 四重反作弊校验 ─────────────────────
    print("[3/4] 训练残差 MLP 对抗判别器并运行四重反作弊校验…")
    disc = TransitionDiscriminator()
    disc_meta = disc.fit(pos_feats, neg_feats, pos_weights=pos_weights, neg_weights=neg_weights, save=False)
    anti_cheat = disc.validate_anti_cheat(clean_clips_for_ctrl, sr=sr, use_clap=use_clap, use_demucs=True)
    disc.save()
    print(f"  判别器 5 折 CV AUC = {disc_meta['cv_auc']:.4f}")
    print(f"  反作弊校验报告     = {anti_cheat}")

    if not anti_cheat["passed"]:
        print("⚠ 判别器未通过反作弊门禁（建议补充更多专业 DJ Mix 正样本后再部署策略）。")

    # ── 阶段 4：离线 RL 自博弈策略优化（优先使用判别器未见过的留出曲对，杜绝奖励饱和） ──
    used_pos = set(pos_pairs[: max(12, args.pairs)]) if not pro_files else set()
    heldout_pairs = [p for p in (pos_pairs + neg_pairs) if p not in used_pos]
    rl_pairs = (heldout_pairs if len(heldout_pairs) >= 4 else (neg_pairs + pos_pairs))[: args.pairs]
    print(f"[4/4] 在 {len(rl_pairs)} 对真实歌曲 × {len(ACTION_SPACE)} 个合法动作上运行离线 RL 自博弈…")
    states_list: list[np.ndarray] = []
    rewards_list: list[np.ndarray] = []
    pair_records: list[tuple[Path, Path, np.ndarray, np.ndarray]] = []

    with preference_scope(False):
        for idx, (pa, pb) in enumerate(rl_pairs, 1):
            try:
                ta, ca, ga, ba = load_t(pa)
                tb, cb, gb, bb = load_t(pb)
            except Exception:
                continue
            s_vec = extract_pair_state(ta, tb, ca, cb)
            r_row = np.full(len(ACTION_SPACE), np.nan, dtype=np.float32)
            for act in ACTION_SPACE:
                try:
                    clip20, _ = render_transition_window_20s(act, ta, pa, ca, ga, ba, tb, pb, cb, gb, bb)
                    f = extract_transition_audio_features(clip20, sr, use_clap=use_clap, use_demucs=True)
                    r_row[act.id] = disc.reward_from_features(f)
                except Exception:
                    continue
            if np.isfinite(r_row[0]) and int(np.sum(np.isfinite(r_row))) >= 2:
                states_list.append(s_vec)
                rewards_list.append(r_row)
                pair_records.append((pa, pb, s_vec, r_row))
                best_id = int(np.nanargmax(r_row))
                print(
                    f"  [{idx:2d}/{len(rl_pairs)}] {ta.name[:18]:18s} -> {tb.name[:18]:18s} | "
                    f"baseline={r_row[0]:+.3f} | best={ACTION_SPACE[best_id].name}({r_row[best_id]:+.3f})",
                    flush=True,
                )

    if len(states_list) < 4:
        print("有效曲对数不足，未更新策略网络。")
        return 1

    policy = TransitionRLPolicy()
    pol_meta = policy.fit_contextual_bandit(
        np.vstack(states_list),
        np.vstack(rewards_list),
        save=False,
    )
    policy.meta["pro_mix_files"] = [f.name for f in pro_files]
    policy.meta["pro_mix_trained"] = bool(pro_files) and bool(anti_cheat["passed"])
    policy.meta["anti_cheat_passed"] = bool(anti_cheat["passed"])
    policy.validated_gate_passed = bool(
        pol_meta.get("gate_passed") and policy.meta["pro_mix_trained"]
    )
    policy.meta["live_deploy_ready"] = policy.validated_gate_passed
    policy.save()
    print("\n=== 路线 B 离线 RL 训练结果 ===")
    print(json.dumps({"discriminator": disc_meta, "anti_cheat": anti_cheat, "policy": policy.meta}, ensure_ascii=False, indent=2))

    # 可选导出 5 组 A/B 试听对照（RL 选出的非 baseline 动作 vs 原纯算法基线）
    if args.export_ab is not None and pair_records:
        import soundfile as sf
        ab_dir = args.export_ab
        ab_dir.mkdir(parents=True, exist_ok=True)
        chosen_rows = []
        for pa, pb, s_vec, r_row in pair_records:
            act, _ = policy.select_action(s_vec, greedy=True)
            gain = float(r_row[act.id] - r_row[0]) if np.isfinite(r_row[act.id]) else 0.0
            if act.id != 0 and gain > 0.05:
                chosen_rows.append((gain, pa, pb, act, float(r_row[0]), float(r_row[act.id])))
        chosen_rows.sort(key=lambda x: x[0], reverse=True)
        md_lines = [
            "# 路线 B 第 2 轮 · RL 策略 vs 原基线 A/B 试听对比",
            "",
            "| 编号 | 曲对 | RL 选中动作 | 原基线奖励 | RL 策略奖励 | 增益 | 试听文件 |",
            "|---|---|---|---:|---:|---:|---|",
        ]
        with preference_scope(False):
            for k, (gain, pa, pb, act, r0, r1) in enumerate(chosen_rows[:5], 1):
                ta, ca, ga, ba = load_t(pa)
                tb, cb, gb, bb = load_t(pb)
                c0, _ = render_transition_window_20s(ACTION_SPACE[0], ta, pa, ca, ga, ba, tb, pb, cb, gb, bb)
                c1, _ = render_transition_window_20s(act, ta, pa, ca, ga, ba, tb, pb, cb, gb, bb)
                f0 = ab_dir / f"{k:02d}_A_baseline.wav"
                f1 = ab_dir / f"{k:02d}_B_rl_{act.name}.wav"
                sf.write(f0, np.clip(c0, -0.98, 0.98), sr, subtype="PCM_16")
                sf.write(f1, np.clip(c1, -0.98, 0.98), sr, subtype="PCM_16")
                md_lines.append(
                    f"| {k:02d} | {clean_name(ta.name)} → {clean_name(tb.name)} | `{act.name}` | {r0:+.3f} | {r1:+.3f} | **+{gain:.3f}** | `{f0.name}` vs `{f1.name}` |"
                )
        (ab_dir / "试听.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"\n已导出 {min(5, len(chosen_rows))} 组 A/B 试听对照至: {ab_dir}/试听.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
