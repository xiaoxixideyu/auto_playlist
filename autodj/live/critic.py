"""自适应衔接 AI 裁判与多候选 Best-of-K RLHF/Bandit 选型引擎。

核心思路（把「对抗无缝判别 + 强化学习自主优化」落到可在本机实时运行的工程架构）：
  1. 候选生成器 (`generate_candidates`)：对同一对 A → B 快速生成 K = 4~6 种不同切法
     （不同手法、留白时长、进场乐句、退场句界、旋律重叠宽度），全部经过 `_refine_live_handoff`
     安全护栏，纯内存特征计算 < 30ms（无需提前渲染音频）；
  2. 歌手身份无关的 14 维结构特征 (`extract_transition_features`)：只刻画衔接质量本身
     （句尾完整性、半句截断、清唱抢拍比、人声空档/碰撞、混合低频换边、电平落差、速度拉伸、
     CLAP 语义距离、唱腔连贯、网格置信度），从根源封死「靠换没换歌手作弊」的判别器漏洞；
  3. 双源混合裁判模型 (`TransitionCritic`)：
     - **结构无缝先验**（单曲内部原生乐句切换的理想分布：零半句截断、完整句尾/句首、
       0.25~1.2 拍自然呼吸空档、低电平跳变、零人声撞车）；
     - **个人偏好奖励模型（RLHF）**：基于 `data/listening-feedback.json` 中你不断积累的
       👍 / 👎 记录（含实时保存的 `plan_features`）训练 L2 正则化逻辑回归奖励网络，
       每次点 👍/👎 后毫秒级增量重训，随样本数 $N$ 按 $N/(N+25)$ 平滑接管决策权重；
  4. 保守 Bandit 探索：在得分紧咬最优的 Top 候选内以极小概率（8%）探索次优切法，
     在不破坏听感的前提下持续采集新反馈、形成「生成多候选 → AI 裁判择优 → 听众 👍/👎 → 裁判自进化」闭环。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import threading
import time
from typing import Any

import numpy as np

from autodj import io
from autodj.analyze.genre import genre_distance
from autodj.clip import Clip
from autodj.live.library import default_config_dir
from autodj.live.renderer import DeckRenderState, _refine_live_handoff
from autodj.phrases import recording
from autodj.preferences import FEEDBACK, clean_name
from autodj.render import _level_of, _measure_after, lift_mix_bump, plan_transition
from autodj.sequence import stretch_ratio
from autodj.types import TrackAnalysis

FEATURE_NAMES: tuple[str, ...] = (
    "abs_speed_pct",     # 0: |ratio - 1| * 100
    "clap_dist",         # 1: CLAP 512d 余弦距离
    "vocal_tonal_diff",  # 2: |vocal_tonal_a - vocal_tonal_b|
    "min_grid_conf",     # 3: min(conf_a, conf_b)
    "has_clean_exit",    # 4: 1.0 表示 A 精确收在完整句尾
    "has_clean_entry",   # 5: 1.0 表示 B 精确开在完整句首
    "mid_sentence_cut",  # 6: 1.0 表示 A 在句中拦腰截断
    "pickup_ratio",      # 7: b_vocal_pickup / b_bar（清唱浮在 A 伴奏上的比例）
    "vocal_gap_bars",    # 8: (b_vocal_start - a_vocal_end) / b_bar，钳位 [-1, 4]
    "vocal_gap_excess",  # 9: max(0, vocal_gap_bars - 1.5)（过长无人声空档）
    "vocal_clash",       # 10: 1.0 表示双主唱正面重叠或裸 blend 撞词
    "is_hybrid_low",     # 11: 1.0 表示启用 <180Hz 零相移混合低频换边
    "is_echo_out",       # 12: 1.0 表示人声回声退出
    "level_delta_db",    # 13: |A 出口电平 - B 入口电平| (dB)
)

# 小样本期（<120 条人类反馈）只激活 7 维经 5 折交叉验证方向一致的高信噪比核心特征，
# 防止噪声特征过拟合；超过 120 条反馈后自动解锁全部 14 维细粒度特征。
CORE_FEATURE_NAMES: tuple[str, ...] = (
    "abs_speed_pct",
    "clap_dist",
    "vocal_tonal_diff",
    "has_clean_exit",
    "is_hybrid_low",
    "vocal_clash",
    "level_delta_db",
)
_CORE_INDICES = [FEATURE_NAMES.index(n) for n in CORE_FEATURE_NAMES]


def extract_plan_features(
    a: TrackAnalysis,
    b: TrackAnalysis,
    plan: dict,
    ga_db: float,
    gb_db: float,
    bal_a: tuple[float, float],
    bal_b: tuple[float, float],
) -> dict[str, float]:
    """从单个候选过渡方案中提取 14 维歌手身份无关的结构无缝特征（<0.3ms，零音频渲染）。"""
    ratio = float(plan.get("ratio") or stretch_ratio(a.grid.bpm, b.grid.bpm))
    abs_speed = abs((ratio - 1.0) * 100.0)

    gd = genre_distance(a, b)
    clap_dist = float(gd) if gd is not None else 0.22

    vta = getattr(a, "vocal_tonal", None)
    vtb = getattr(b, "vocal_tonal", None)
    vt_diff = abs(float(vta) - float(vtb)) if (vta is not None and vtb is not None) else 0.15

    min_conf = float(min(
        getattr(a.grid, "confidence", 0.85),
        getattr(b.grid, "confidence", 0.85),
    ))

    exit_gate = plan.get("vocal_exit")
    entry_gate = plan.get("vocal_entry")
    has_clean_exit = 1.0 if exit_gate else 0.0
    has_clean_entry = 1.0 if (entry_gate and entry_gate.get("evidence") == "phrase_catalog") else 0.0

    t_exit = float(plan["t_exit"])
    b_bar = max(float(plan.get("b_bar") or b.grid.bar_period or 2.0), 0.5)
    a_ve = plan.get("a_vocal_end_sec")
    b_vs = plan.get("b_vocal_start_sec")
    b_delay = float(plan.get("b_delay_sec") or 0.0)
    pickup = float(plan.get("b_vocal_pickup_sec") or 0.0)

    # 检测 A 是否被拦腰切在半句话中
    mid_cut = 0.0
    if not exit_gate and a_ve is not None:
        a_close_src = t_exit + float(a_ve) * ratio
        for s in recording(a).get("starts", []):
            at_s, en_s = s.get("at"), s.get("end")
            if isinstance(at_s, (int, float)) and isinstance(en_s, (int, float)):
                if at_s + 0.15 < a_close_src < en_s - 0.25:
                    mid_cut = 1.0
                    break

    pickup_ratio = float(np.clip(pickup / b_bar, 0.0, 2.0))

    # 人声交接空档（以小节计）：0.25 ~ 1.25 小节为最自然呼吸感
    if exit_gate:
        a_end_mix = (float(exit_gate["phrase_end_sec"]) - t_exit) / max(ratio, 1e-6)
    elif a_ve is not None:
        a_end_mix = float(a_ve)
    else:
        a_end_mix = None

    if a_end_mix is not None and b_vs is not None:
        gap_bars = float(np.clip((float(b_vs) - a_end_mix) / b_bar, -1.0, 4.0))
    else:
        gap_bars = 0.75
    gap_excess = max(0.0, gap_bars - 1.5)

    # 人声撞车判断
    tech = str(plan.get("tech") or "blend")
    aev = plan.get("a_vocal_event") or {}
    bev = plan.get("b_vocal_event") or {}
    vocal_clash = 0.0
    if a_end_mix is not None and b_vs is not None and float(b_vs) < a_end_mix - 0.05:
        vocal_clash = 1.0
    elif tech == "blend" and b_delay <= 0.05 and aev.get("active") and bev.get("active") and (bev.get("onset_sec") or 9.0) < 0.4:
        vocal_clash = 1.0

    is_hybrid_low = 1.0 if plan.get("hybrid_low") else 0.0
    is_echo_out = 1.0 if (tech == "vocal_echo_out" or plan.get("vocal_effect") == "echo") else 0.0

    # 预测过渡前后电平落差（dB）
    level_delta = 1.5
    try:
        a_bar = max(float(plan.get("a_bar") or a.grid.bar_period or 2.0), 0.5)
        bump_a = lift_mix_bump(a.curves, max(0.0, t_exit - 4.0 * a_bar), t_exit, bal_a)
        a_db = _level_of(a.curves, max(0.0, t_exit - 4.0 * a_bar), t_exit, ga_db, bump_a)[2]
        b0, b1 = _measure_after(b.curves, float(plan["b_start"]) - b_delay, plan.get("body_bars", plan["fade"]), b_bar)
        bump_b = lift_mix_bump(b.curves, b0, b1, bal_b)
        b_db = _level_of(b.curves, b0, b1, gb_db, bump_b)[2]
        if math.isfinite(a_db) and math.isfinite(b_db):
            level_delta = float(np.clip(abs(b_db - a_db), 0.0, 12.0))
    except Exception:
        level_delta = 1.5

    return {
        "abs_speed_pct": round(abs_speed, 3),
        "clap_dist": round(clap_dist, 4),
        "vocal_tonal_diff": round(vt_diff, 4),
        "min_grid_conf": round(min_conf, 4),
        "has_clean_exit": has_clean_exit,
        "has_clean_entry": has_clean_entry,
        "mid_sentence_cut": mid_cut,
        "pickup_ratio": round(pickup_ratio, 4),
        "vocal_gap_bars": round(gap_bars, 4),
        "vocal_gap_excess": round(gap_excess, 4),
        "vocal_clash": vocal_clash,
        "is_hybrid_low": is_hybrid_low,
        "is_echo_out": is_echo_out,
        "level_delta_db": round(level_delta, 3),
    }


def features_to_vector(feat: dict[str, float]) -> np.ndarray:
    return np.array([float(feat.get(k, 0.0)) for k in FEATURE_NAMES], dtype=np.float64)


def structural_seamlessness_score(feat: dict[str, float]) -> float:
    """歌手身份无关的结构无缝先验分（0..1），源自真实单曲内乐句自然切换的声学分布。"""
    logit = 0.75
    logit -= 0.14 * max(0.0, feat.get("abs_speed_pct", 0.0) - 4.0)
    logit -= 1.80 * max(0.0, feat.get("clap_dist", 0.2) - 0.18)
    logit -= 2.20 * max(0.0, feat.get("vocal_tonal_diff", 0.15) - 0.15)
    logit += 0.90 * (feat.get("min_grid_conf", 0.85) - 0.75)
    logit += 0.75 * feat.get("has_clean_exit", 0.0)
    logit += 0.35 * feat.get("has_clean_entry", 0.0)
    logit -= 1.40 * feat.get("mid_sentence_cut", 0.0)
    logit -= 1.60 * max(0.0, feat.get("pickup_ratio", 0.0) - 0.20)
    logit -= 0.45 * feat.get("vocal_gap_excess", 0.0)
    logit -= 1.80 * feat.get("vocal_clash", 0.0)
    logit += 0.35 * feat.get("is_hybrid_low", 0.0)
    logit -= 0.18 * max(0.0, feat.get("level_delta_db", 1.5) - 2.5)
    return float(1.0 / (1.0 + math.exp(-float(np.clip(logit, -8.0, 8.0)))))


@dataclass
class ScoredCandidate:
    label: str
    plan: dict
    features: dict[str, float]
    score: float
    prior_score: float
    learned_score: float | None


def _is_valid_live_plan(p: dict, a: TrackAnalysis, b: TrackAnalysis, b_clip: Clip, safe_floor: float) -> bool:
    try:
        t_exit = float(p["t_exit"])
        ramp_at = float(p.get("ramp_at", t_exit - p["a_bar"] * p["bars"]))
        b_start = float(p["b_start"])
        b_bar = float(p["b_bar"])
        fade = int(p["fade"])
        b_delay = float(p.get("b_delay_sec", 0.0))
        pickup = float(p.get("b_vocal_pickup_sec", 0.0))
        b_source_end = b_start + fade * b_bar - b_delay
    except Exception:
        return False
    if not (0.0 <= pickup <= min(b_delay, b_start) + 1e-6):
        return False
    if ramp_at < safe_floor - 0.5 or t_exit <= ramp_at + 0.5:
        return False
    if b_start < b_clip.start - 0.5 or b_source_end > b_clip.end - max(2.0 * b_bar, 4.0):
        return False
    if b_delay < 0.0 or b_delay >= fade * b_bar - 0.5:
        return False
    return True


def generate_candidates(
    a: TrackAnalysis,
    b: TrackAnalysis,
    a_clip: Clip,
    b_clip: Clip,
    ga_db: float,
    gb_db: float,
    safe_floor: float,
    bal_a: tuple[float, float],
    bal_b: tuple[float, float],
    a_state: DeckRenderState,
    *,
    recent: list[str] | None = None,
    base_plan: dict | None = None,
) -> list[tuple[str, dict]]:
    """对同一对 A → B 快速生成 4~6 种合法、互异的候选衔接方案（均过安全精修）。"""
    raw0 = dict(base_plan) if base_plan is not None else plan_transition(
        a, b, a_clip, b_clip, ga_db, gb_db, safe_floor, bal_a, bal_b, recent=recent,
    )
    variants: list[tuple[str, dict]] = [("baseline", dict(raw0))]

    b_bar = float(raw0["b_bar"])
    a_bar = float(raw0["a_bar"])
    fade = int(raw0["fade"])
    tech = str(raw0["tech"])
    b_delay = float(raw0.get("b_delay_sec", 0.0))
    b_start = float(raw0["b_start"])

    if not raw0.get("accepted_recipe_reused") and fade >= 4:
        # 变体 1：紧致 1 小节人声交接（若基线是 2 小节 echo_out 或长延后，试更干脆的 1 小节接力）
        if tech == "vocal_echo_out" or b_delay >= 1.5 * b_bar:
            v1 = dict(raw0, tech="vocal_handoff", b_delay_sec=b_bar, b_vocal_pickup_sec=0.0, hybrid_low=True)
            v1.pop("vocal_effect", None)
            v1["echo_tail_sec"] = 0.0
            variants.append(("tight_handoff", v1))

        # 变体 2：完整句尾人声回声退出（给 A 尾句一个优雅的 1/2 小节延时尾音，适合高能或连唱出口）
        if tech != "vocal_echo_out":
            v2 = dict(
                raw0,
                tech="vocal_echo_out",
                vocal_effect="echo",
                echo_tail_sec=b_bar * 0.5,
                b_delay_sec=max(b_delay, b_bar * 1.5),
                b_vocal_pickup_sec=0.0,
                hybrid_low=True,
            )
            variants.append(("sentence_echo", v2))

        # 变体 3：干净旋律避让（收窄 other 层交叉宽度，适合两首旋律/合成器较满的歌）
        v3 = dict(raw0, melody_span=0.45, hybrid_low=True)
        if tech == "blend":
            v3["tech"] = "vocal_handoff"
            v3["b_delay_sec"] = max(b_delay, b_bar)
        variants.append(("clean_melody", v3))

        # 变体 4：向后推进 4 小节寻找下一处 B 乐句入口（常能对齐更干净的副歌/主歌重拍）
        alt_b_bars = b.grid.bars[(b.grid.bars > b_start + 3.5 * b_bar) & (b.grid.bars < b_clip.end - 10.0 * b_bar)]
        if len(alt_b_bars):
            alt_entry = float(alt_b_bars[0])
            if b.grid.tempo_stable(alt_entry, alt_entry + fade * b_bar):
                v4 = dict(raw0, b_start=alt_entry, b_vocal_pickup_sec=0.0)
                variants.append(("next_b_phrase", v4))

        # 变体 5：提前 2 小节退出 A（若 A 提前两小节恰好有干净句尾与更稳电平）
        alt_a_bars = a.grid.bars[
            (a.grid.bars >= safe_floor + raw0["bars"] * a_bar + 0.5)
            & (a.grid.bars <= float(raw0["t_exit"]) - 1.5 * a_bar)
        ]
        if len(alt_a_bars):
            alt_exit = float(alt_a_bars[-1])
            alt_ramp = alt_exit - raw0["bars"] * a_bar
            if alt_ramp >= safe_floor and a.grid.tempo_stable(alt_ramp, alt_exit + raw0["a_fade_sec"]):
                v5 = dict(raw0, t_exit=alt_exit, ramp_at=alt_ramp)
                variants.append(("earlier_a_exit", v5))

    refined: list[tuple[str, dict]] = []
    seen_sig: set[tuple] = set()
    for label, cand in variants:
        try:
            rp = _refine_live_handoff(a, b, b_clip, cand, a_state)
        except Exception:
            continue
        if not _is_valid_live_plan(rp, a, b, b_clip, safe_floor):
            continue
        ex = rp.get("vocal_exit") or {}
        en = rp.get("vocal_entry") or {}
        sig = (
            rp.get("tech"),
            round(float(rp.get("t_exit", 0.0)), 1),
            round(float(rp.get("b_start", 0.0)), 1),
            round(float(rp.get("b_delay_sec", 0.0)), 1),
            round(float(rp.get("melody_span", 1.0)), 2),
            round(float(ex.get("phrase_end_sec", -1.0)), 1),
            round(float(en.get("source_sec", -1.0)), 1),
        )
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        refined.append((label, rp))

    if not refined:
        refined.append(("baseline", _refine_live_handoff(a, b, b_clip, raw0, a_state)))
    return refined


class TransitionCritic:
    """结合「结构无缝先验 + 个人 👍/👎 RLHF 奖励模型」的自适应衔接裁判。"""

    def __init__(self, *, model_path: Path | None = None, explore_eps: float = 0.08) -> None:
        self.model_path = (model_path or (default_config_dir() / "transition_critic.json")).expanduser()
        self.explore_eps = float(np.clip(explore_eps, 0.0, 0.25))
        self._lock = threading.RLock()
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._coef: np.ndarray | None = None
        self._intercept: float = 0.0
        self.trained_samples: int = 0
        self.pos_samples: int = 0
        self.neg_samples: int = 0
        self.cv_auc: float | None = None
        self.updated_at: float = 0.0
        self._load()

    def _load(self) -> None:
        if not self.model_path.is_file():
            return
        try:
            data = json.loads(self.model_path.read_text(encoding="utf-8"))
            if tuple(data.get("feature_names") or ()) != FEATURE_NAMES:
                return
            self._mean = np.asarray(data["mean"], dtype=np.float64)
            self._scale = np.asarray(data["scale"], dtype=np.float64)
            self._coef = np.asarray(data["coef"], dtype=np.float64)
            self._intercept = float(data["intercept"])
            self.trained_samples = int(data.get("trained_samples", 0))
            self.pos_samples = int(data.get("pos_samples", 0))
            self.neg_samples = int(data.get("neg_samples", 0))
            self.cv_auc = float(data["cv_auc"]) if data.get("cv_auc") is not None else None
            self.updated_at = float(data.get("updated_at", 0.0))
        except Exception:
            self._coef = None

    def _save_locked(self) -> None:
        if self._coef is None or self._mean is None or self._scale is None:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "feature_names": list(FEATURE_NAMES),
            "mean": [round(float(v), 6) for v in self._mean],
            "scale": [round(float(v), 6) for v in self._scale],
            "coef": [round(float(v), 6) for v in self._coef],
            "intercept": round(float(self._intercept), 6),
            "trained_samples": self.trained_samples,
            "pos_samples": self.pos_samples,
            "neg_samples": self.neg_samples,
            "cv_auc": round(float(self.cv_auc), 4) if self.cv_auc is not None else None,
            "updated_at": self.updated_at,
        }
        tmp = self.model_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.model_path)

    @property
    def active(self) -> bool:
        return self._coef is not None and self.trained_samples >= 8

    def status(self) -> dict[str, Any]:
        with self._lock:
            blend_w = round(self.trained_samples / (self.trained_samples + 25.0), 2) if self.active else 0.0
            return {
                "active": self.active,
                "trained_samples": self.trained_samples,
                "pos_samples": self.pos_samples,
                "neg_samples": self.neg_samples,
                "learned_weight": blend_w,
                "cv_auc": round(self.cv_auc, 3) if self.cv_auc is not None else None,
            }

    def predict_learned(self, feat: dict[str, float]) -> float | None:
        with self._lock:
            if not self.active or self._coef is None or self._mean is None or self._scale is None:
                return None
            x = (features_to_vector(feat) - self._mean) / np.maximum(self._scale, 1e-6)
            z = float(np.dot(x, self._coef) + self._intercept)
            return float(1.0 / (1.0 + math.exp(-float(np.clip(z, -10.0, 10.0)))))

    def score_features(self, feat: dict[str, float]) -> tuple[float, float, float | None]:
        """返回 `(综合得分, 结构无缝先验分, 个人偏好奖励模型分)`，全部落在 [0, 1]。"""
        prior = structural_seamlessness_score(feat)
        learned = self.predict_learned(feat)
        if learned is None:
            return prior, prior, None
        w = self.trained_samples / (self.trained_samples + 25.0)
        return float((1.0 - w) * prior + w * learned), prior, learned

    def fit_from_samples(
        self,
        samples: list[tuple[dict[str, float], int]],
        *,
        sample_weights: list[float] | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """用 L2 正则化逻辑回归训练个人偏好奖励模型，并计算 5 折交叉验证 AUC 防止过拟合。"""
        if len(samples) < 8:
            return self.status()
        X = np.vstack([features_to_vector(f) for f, _ in samples])
        y = np.array([int(lbl) for _, lbl in samples], dtype=int)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        if n_pos < 3 or n_neg < 3:
            return self.status()

        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        w_arr = np.asarray(sample_weights, dtype=np.float64) if sample_weights is not None else np.ones(len(y))

        real_mask = w_arr >= 0.99
        X_eval, y_eval = X[real_mask], y[real_mask]
        n_real = int(np.sum(real_mask))
        # 自适应容量：小样本期使用 7 维高信噪比特征 + 强正则 C=0.05，大样本期自动解锁全部 14 维
        active_cols = list(range(len(FEATURE_NAMES))) if n_real >= 120 else list(_CORE_INDICES)
        reg_c = 0.15 if n_real >= 120 else 0.05

        cv_auc: float | None = None
        min_cls = min(int(np.sum(y_eval == 1)), int(np.sum(y_eval == 0)))
        if min_cls >= 3:
            n_splits = min(5, min_cls)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof = np.zeros(len(y_eval), dtype=np.float64)
            for tr_i, va_i in skf.split(X_eval, y_eval):
                sc = StandardScaler().fit(X_eval[tr_i][:, active_cols])
                clf = LogisticRegression(C=reg_c, max_iter=500, class_weight="balanced")
                clf.fit(sc.transform(X_eval[tr_i][:, active_cols]), y_eval[tr_i])
                oof[va_i] = clf.predict_proba(sc.transform(X_eval[va_i][:, active_cols]))[:, 1]
            prior_eval = np.array([structural_seamlessness_score(f) for (f, _), m in zip(samples, real_mask) if m])
            w_blend = n_real / (n_real + 25.0)
            cv_auc = float(roc_auc_score(y_eval, (1.0 - w_blend) * prior_eval + w_blend * oof))

        scaler_full = StandardScaler().fit(X)
        sc_sub = StandardScaler().fit(X[:, active_cols])
        clf = LogisticRegression(C=reg_c, max_iter=500, class_weight="balanced")
        clf.fit(sc_sub.transform(X[:, active_cols]), y, sample_weight=w_arr)

        full_coef = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        for k, col in enumerate(active_cols):
            full_coef[col] = float(clf.coef_[0][k])

        with self._lock:
            self._mean = scaler_full.mean_.copy()
            self._scale = np.where(scaler_full.scale_ < 1e-6, 1.0, scaler_full.scale_).copy()
            self._coef = full_coef
            self._intercept = float(clf.intercept_[0])
            self.trained_samples = n_real
            self.pos_samples = int(np.sum(y_eval == 1))
            self.neg_samples = int(np.sum(y_eval == 0))
            self.cv_auc = cv_auc
            self.updated_at = time.time()
            if save:
                self._save_locked()
        return self.status()

    def fit_from_feedback_file(
        self,
        feedback_path: Path = FEEDBACK,
        *,
        extra_samples: list[tuple[dict[str, float], int]] | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """从 `listening-feedback.json` 中读取所有带 `plan_features` 的反馈样本做快速增量重训（<15ms）。"""
        samples: list[tuple[dict[str, float], int]] = []
        if feedback_path.is_file():
            try:
                meta = json.loads(feedback_path.read_text(encoding="utf-8"))
                latest_by_pair: dict[tuple[str, str], tuple[dict[str, float], int]] = {}
                for sess in meta.get("sessions", []):
                    for obs in sess.get("observations", []):
                        pf = obs.get("plan_features")
                        if not isinstance(pf, dict) or not pf:
                            continue
                        if obs.get("verdict") == "accepted":
                            lbl = 1
                        elif "pair_mismatch" in obs.get("issues", ()):
                            lbl = 0
                        else:
                            continue
                        key = (clean_name(str(obs.get("from", ""))), clean_name(str(obs.get("to", ""))))
                        latest_by_pair[key] = (pf, lbl)
                samples.extend(latest_by_pair.values())
            except Exception:
                pass
        if extra_samples:
            samples.extend(extra_samples)
        if len(samples) < 8:
            return self.status()
        return self.fit_from_samples(samples, save=save)

    def select_best(
        self,
        a: TrackAnalysis,
        b: TrackAnalysis,
        a_clip: Clip,
        b_clip: Clip,
        ga_db: float,
        gb_db: float,
        safe_floor: float,
        bal_a: tuple[float, float],
        bal_b: tuple[float, float],
        a_state: DeckRenderState,
        *,
        recent: list[str] | None = None,
        base_plan: dict | None = None,
        allow_explore: bool = True,
    ) -> tuple[ScoredCandidate, list[ScoredCandidate]]:
        """生成多候选切法并用 AI 裁判择优，返回 `(入选方案, 全部候选得分表)`。"""
        cands = generate_candidates(
            a, b, a_clip, b_clip, ga_db, gb_db, safe_floor, bal_a, bal_b, a_state,
            recent=recent, base_plan=base_plan,
        )
        scored: list[ScoredCandidate] = []
        for label, rp in cands:
            feat = extract_plan_features(a, b, rp, ga_db, gb_db, bal_a, bal_b)
            total, prior, learned = self.score_features(feat)
            scored.append(ScoredCandidate(
                label=label, plan=rp, features=feat,
                score=total, prior_score=prior, learned_score=learned,
            ))
        scored.sort(key=lambda c: c.score, reverse=True)

        chosen = scored[0]
        # 保守 Bandit 探索：仅在次优候选得分非常接近最优（差 ≤ 0.05）时，以极小概率探索采集新反馈
        if allow_explore and len(scored) >= 2 and self.explore_eps > 0.0:
            near_best = [c for c in scored[1:] if (scored[0].score - c.score) <= 0.05]
            if near_best and random.random() < self.explore_eps:
                chosen = random.choice(near_best)
        return chosen, scored
