#!/usr/bin/env python3
"""从真实试听反馈（data/listening-feedback.json）与单曲内原生乐句样本训练/校准衔接 AI 裁判模型。

用法：
  .venv/bin/python tools/train_critic.py                  # 训练并保存至本机用户配置目录
  .venv/bin/python tools/train_critic.py --backfill-json  # 同时把特征回填进历史反馈条目，加速后续在线增量重训
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyloudnorm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import io
from autodj.analyze.genre import populate_genre_features
from autodj.clip import choose_clip
from autodj.live.critic import FEATURE_NAMES, TransitionCritic, extract_plan_features
from autodj.live.levels import live_track_gain, live_vocal_balance
from autodj.live.library import LibraryManager
from autodj.phrases import asr_phrase_scope, protect_entry, recording, select_exit
from autodj.pipeline import analyze_track
from autodj.preferences import FEEDBACK, clean_name, preference_scope
from autodj.render import plan_transition


def _build_path_index() -> dict[str, Path]:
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
    for k, p in by_title.items():
        if low in k.lower() or k.lower() in low:
            return p
    return None


def _sample_intratrack_seamless_positives(tracks_cache: dict, max_samples: int = 16) -> list[dict[str, float]]:
    """从真实单曲内部采集原生乐句交接特征（歌手身份无关的无缝正样本对照）。"""
    out: list[dict[str, float]] = []
    for tr, clip, gain, bal in tracks_cache.values():
        if len(out) >= max_samples:
            break
        rec = recording(tr)
        starts = rec.get("starts", [])
        if len(starts) < 4 or tr.curves is None:
            continue
        bar = max(float(tr.grid.bar_period), 0.5)
        for s0, s1 in zip(starts[:-1], starts[1:]):
            gap = float(s1["at"]) - float(s0["end"])
            if 0.12 <= gap <= bar * 1.1 and clip.start + 5.0 < float(s0["end"]) < clip.end - 5.0:
                idx0 = tr.curves.take(float(s0["at"]), 2)
                idx1 = tr.curves.take(float(s1["at"]), 2)
                lvl_delta = 1.0
                if len(idx0) and len(idx1):
                    lvl_delta = float(np.clip(
                        abs(float(np.median(tr.curves.rms_db[idx1])) - float(np.median(tr.curves.rms_db[idx0]))),
                        0.0, 6.0,
                    ))
                out.append({
                    "abs_speed_pct": 0.0,
                    "clap_dist": 0.06,
                    "vocal_tonal_diff": 0.04,
                    "min_grid_conf": float(getattr(tr.grid, "confidence", 0.85)),
                    "has_clean_exit": 1.0,
                    "has_clean_entry": 1.0,
                    "mid_sentence_cut": 0.0,
                    "pickup_ratio": 0.04,
                    "vocal_gap_bars": round(gap / bar, 4),
                    "vocal_gap_excess": 0.0,
                    "vocal_clash": 0.0,
                    "is_hybrid_low": 1.0,
                    "is_echo_out": 0.0,
                    "level_delta_db": round(lvl_delta, 3),
                })
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="训练 Auto-DJ 衔接 AI 裁判模型 (RLHF + 结构无缝对照)")
    ap.add_argument("--feedback", type=Path, default=FEEDBACK)
    ap.add_argument("--backfill-json", action="store_true", help="将历史观测的特征回填到 listening-feedback.json")
    ap.add_argument("--no-intratrack-aug", action="store_true", help="仅用人工 👍/👎 训练，不加单曲原生对照")
    args = ap.parse_args()

    meta = json.loads(args.feedback.read_text(encoding="utf-8"))
    by_title = _build_path_index()
    meter = pyloudnorm.Meter(io.SAMPLE_RATE)
    tracks_cache: dict[str, tuple] = {}

    def load_t(p: Path):
        rp = str(p.resolve())
        if rp not in tracks_cache:
            tr = analyze_track(p, io.SAMPLE_RATE, meter)
            populate_genre_features([tr])
            clip = choose_clip(tr, target_sec=110.0)
            tracks_cache[rp] = (tr, clip, live_track_gain(tr, clip), live_vocal_balance(tr, clip))
        return tracks_cache[rp]

    samples_by_pair: dict[tuple[str, str], tuple[dict[str, float], int]] = {}
    backfilled = 0

    with preference_scope(False), asr_phrase_scope(True):
        for sess in meta.get("sessions", []):
            if sess.get("baseline") != "live_dj_console":
                continue
            for obs in sess.get("observations", []):
                if obs.get("verdict") == "accepted":
                    lbl = 1
                elif "pair_mismatch" in obs.get("issues", ()):
                    lbl = 0
                else:
                    continue
                fr, to = str(obs.get("from", "")), str(obs.get("to", ""))
                key = (clean_name(fr), clean_name(to))
                feat = obs.get("plan_features")
                if not isinstance(feat, dict) or not feat:
                    pa, pb = _find_path(fr, by_title), _find_path(to, by_title)
                    if not pa or not pb:
                        continue
                    ta, ca, ga, ba = load_t(pa)
                    tb, cb, gb, bb = load_t(pb)
                    ga_db = float(20.0 * np.log10(max(ga, 1e-12)))
                    gb_db = float(20.0 * np.log10(max(gb, 1e-12)))
                    try:
                        # 用历史试听时对应的原生规划重建当时特征，避免把新规则泄漏进历史标签
                        p = plan_transition(ta, tb, ca, cb, ga_db, gb_db, ca.start, ba, bb)
                        p = protect_entry(ta, tb, cb, dict(p), play_until=cb.end)
                        ex = select_exit(ta, p)
                        if ex:
                            p["vocal_exit"] = ex
                        feat = extract_plan_features(ta, tb, p, ga_db, gb_db, ba, bb)
                    except Exception:
                        continue
                    if args.backfill_json:
                        obs["plan_features"] = feat
                        backfilled += 1
                samples_by_pair[key] = (feat, lbl)

        if args.backfill_json and backfilled > 0:
            tmp = args.feedback.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(args.feedback)
            print(f"已回填 {backfilled} 条历史反馈的 plan_features 至 {args.feedback}")

        real_samples = list(samples_by_pair.values())
        weights = [1.0] * len(real_samples)

        if not args.no_intratrack_aug and tracks_cache:
            intra = _sample_intratrack_seamless_positives(tracks_cache, max_samples=12)
            for f in intra:
                real_samples.append((f, 1))
                weights.append(0.20)  # 温和结构正则，不压过用户真实审美标签

    critic = TransitionCritic()
    st = critic.fit_from_samples(real_samples, sample_weights=weights, save=True)
    print(f"训练完成：{st}")
    if critic._coef is not None:
        print("\n各特征学到的权重（正=更受 👍 偏爱，负=更易触发 👎）：")
        ranked = sorted(zip(FEATURE_NAMES, critic._coef), key=lambda kv: abs(kv[1]), reverse=True)
        for name, w in ranked:
            print(f"  {name:18s}: {w:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
