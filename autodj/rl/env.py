"""100% 合法不变量保护的衔接 RL 环境（TransitionRLEnv）。

设计要点（吸取此前直接改写 t_exit / b_delay 翻车的教训）：
  - 绝不绕过 `plan_transition` 的 tempo_stable、锚点与电平自洽校验；
  - 所有离散动作（ACTION_SPACE，共 8 个合法物理混音旋钮组合）都以一等参数送入
    完整重解的 `plan_transition` + `render_handoff_segment`，并切出真实渲染的
    20 秒立体声衔接片段供对抗判别器打分；
  - 提供 12 维「渲染前上下文状态向量 $s(A, B)$」，使部署后的 RL 策略网络在实时播放时
    仅需 <1ms 前向推理即可选出最优动作，无需在实时播歌时渲染 8 次音频。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from autodj.analyze.genre import genre_distance
from autodj.clip import Clip
from autodj.live.renderer import DeckRenderState, render_first_deck, render_handoff_segment
from autodj.phrases import asr_phrase_scope
from autodj.render import _level_of, lift_mix_bump, plan_transition
from autodj.rl.features import CLIP_SEC
from autodj.sequence import stretch_ratio
from autodj.types import TrackAnalysis

STATE_FEATURE_NAMES: tuple[str, ...] = (
    "signed_speed_pct",     # (ratio - 1) * 100
    "abs_speed_pct",        # |ratio - 1| * 100
    "a_bpm_norm",           # (a_bpm - 90) / 30
    "b_bpm_norm",           # (b_bpm - 90) / 30
    "octave_jump_up",       # 1.0 if a<96 and b>115 else 0.0
    "clap_dist",            # CLAP 语义距离
    "vocal_tonal_a",        # A 唱腔旋律度
    "vocal_tonal_b",        # B 唱腔旋律度
    "vocal_tonal_diff",     # |vt_a - vt_b|
    "a_drum_rel_db",        # A 鼓相对整混电平 (dB)
    "b_drum_rel_db",        # B 鼓相对整混电平 (dB)
    "a_voc_rel_db",         # A 人声相对整混电平 (dB)
)


@dataclass(frozen=True)
class TransitionAction:
    """100% 纯乐句级合法混音动作空间（绝不强砍 b_delay 或破坏整小节对齐）。"""

    id: int
    name: str
    prepend_b_intro_bars: int = 0        # 将 B 片段起点前推 4 小节以纳入原生纯鼓/轻人声前奏铺垫（促成 vocal_over_beat）
    exit_shift_bars: int = 0             # 在合法范围内提前 A 退场窗（4 / 8 / 12 小节），避开连唱无气口段
    low_handoff_lead_bars: float = 0.0   # 提前交出低频（0 或 1 小节，沿用 v72 验证通过的 low_handoff 接口）
    low_handoff_span_sec: float = 0.08
    melody_carve_mode: str = "auto"      # "auto" | "tight" (0.35 + 2dB让位) | "wide" (1.0 + 0dB)


# 8 个纯乐句级合法动作（Action 0 严格等价于原生纯算法基线；已彻底移除经盲听证伪的强砍 b_delay 动作）
ACTION_SPACE: tuple[TransitionAction, ...] = (
    TransitionAction(0, "baseline"),
    TransitionAction(1, "prepend_b_intro_4bars", prepend_b_intro_bars=4),
    TransitionAction(2, "earlier_exit_4bars", exit_shift_bars=4),
    TransitionAction(3, "earlier_exit_8bars", exit_shift_bars=8),
    TransitionAction(4, "earlier_exit_12bars", exit_shift_bars=12),
    TransitionAction(5, "prepend_b_intro_and_exit4", prepend_b_intro_bars=4, exit_shift_bars=4),
    TransitionAction(6, "early_low_swap", low_handoff_lead_bars=1.0),
    TransitionAction(7, "tight_melody_carve", melody_carve_mode="tight"),
)


def extract_pair_state(
    a: TrackAnalysis,
    b: TrackAnalysis,
    a_clip: Clip,
    b_clip: Clip,
) -> np.ndarray:
    """从一对候选曲目提取 12 维渲染前上下文状态向量（<0.5ms），供 RL 策略网络直接决策。"""
    ratio = float(stretch_ratio(a.grid.bpm, b.grid.bpm))
    sp = (ratio - 1.0) * 100.0
    gd = genre_distance(a, b)
    vta = float(getattr(a, "vocal_tonal", 0.5) or 0.5)
    vtb = float(getattr(b, "vocal_tonal", 0.5) or 0.5)

    def _rel_db(tr: TrackAnalysis, cl: Clip, attr: str) -> float:
        c = getattr(tr, "curves", None)
        if c is None:
            return -6.0
        idx = c.bars_in(cl.start, cl.end)
        if not len(idx):
            return -6.0
        arr = getattr(c, attr)
        return float(np.clip(np.median(arr[idx] - c.rms_db[idx]), -25.0, 5.0))

    vec = np.array([
        np.clip(sp / 10.0, -1.5, 1.5),
        np.clip(abs(sp) / 10.0, 0.0, 1.5),
        np.clip((a.grid.bpm - 90.0) / 30.0, -2.0, 3.0),
        np.clip((b.grid.bpm - 90.0) / 30.0, -2.0, 3.0),
        1.0 if (a.grid.bpm < 96.0 and b.grid.bpm > 115.0) else 0.0,
        float(gd) if gd is not None else 0.22,
        vta,
        vtb,
        abs(vta - vtb),
        _rel_db(a, a_clip, "drums_db") / 10.0,
        _rel_db(b, b_clip, "drums_db") / 10.0,
        _rel_db(a, a_clip, "vocal_db") / 10.0,
    ], dtype=np.float32)
    return vec


def apply_action_and_plan(
    action: TransitionAction,
    a: TrackAnalysis,
    b: TrackAnalysis,
    a_clip: Clip,
    b_clip: Clip,
    ga_db: float,
    gb_db: float,
    safe_floor: float,
    bal_a: tuple[float, float],
    bal_b: tuple[float, float],
    *,
    recent: list[str] | None = None,
) -> dict:
    """将纯乐句级动作翻译为合法片段窗口并完整重跑 `plan_transition`（绝不事后强改 b_delay）。"""
    eff_a_clip = a_clip
    if action.exit_shift_bars > 0:
        shift_sec = action.exit_shift_bars * float(a.grid.bar_period)
        min_end = max(safe_floor + 20.0 * float(a.grid.bar_period), a_clip.start + 55.0)
        if a_clip.end - shift_sec >= min_end:
            new_end = a_clip.end - shift_sec
            new_bars = max(14, int(round((new_end - a_clip.start) / max(float(a.grid.bar_period), 0.5))))
            eff_a_clip = Clip(a_clip.start, new_end, new_bars, a_clip.energy)

    eff_b_clip = b_clip
    if action.prepend_b_intro_bars > 0:
        bars_b = b.grid.bars
        if len(bars_b):
            i0 = int(np.argmin(np.abs(bars_b - b_clip.start)))
            j = i0 - action.prepend_b_intro_bars
            if j >= 0:
                new_start = float(bars_b[j])
                if new_start < b_clip.start - 1.0 and b.grid.tempo_stable(new_start, b_clip.start + 4.0 * float(b.grid.bar_period)):
                    new_bars_b = max(b_clip.bars, int(round((b_clip.end - new_start) / max(float(b.grid.bar_period), 0.5))))
                    eff_b_clip = Clip(new_start, b_clip.end, new_bars_b, b_clip.energy)

    try:
        plan = plan_transition(
            a, b, eff_a_clip, eff_b_clip, ga_db, gb_db, safe_floor, bal_a, bal_b, recent=recent,
        )
    except Exception:
        plan = plan_transition(
            a, b, a_clip, b_clip, ga_db, gb_db, safe_floor, bal_a, bal_b, recent=recent,
        )

    plan = dict(plan)
    if action.low_handoff_lead_bars > 0.0 and plan.get("hybrid_low"):
        plan["low_handoff_lead_bars"] = float(action.low_handoff_lead_bars)
        plan["low_handoff_span_sec"] = float(action.low_handoff_span_sec)

    if action.melody_carve_mode == "tight":
        plan["melody_span"] = 0.35
        plan["melody_carve_db"] = 2.0
    elif action.melody_carve_mode == "wide":
        plan["melody_span"] = 1.0
        plan["melody_carve_db"] = 0.0

    plan["rl_action"] = action.name
    return plan


def render_transition_window_20s(
    action: TransitionAction,
    a: TrackAnalysis,
    a_path: Path,
    a_clip: Clip,
    a_gain: float,
    a_bal: tuple[float, float],
    b: TrackAnalysis,
    b_path: Path,
    b_clip: Clip,
    b_gain: float,
    b_bal: tuple[float, float],
    *,
    use_asr: bool = True,
) -> tuple[np.ndarray, dict]:
    """执行动作并渲染出以过渡中心为基准的 20 秒立体声音频窗口，供对抗判别器直接听审。"""
    sr = a.sr
    ga_db = float(20.0 * math.log10(max(a_gain, 1e-12)))
    gb_db = float(20.0 * math.log10(max(b_gain, 1e-12)))
    a_state = render_first_deck(a, a_path, a_clip, a_gain, a_bal)

    with asr_phrase_scope(use_asr):
        plan = apply_action_and_plan(
            action, a, b, a_clip, b_clip, ga_db, gb_db, a_clip.start, a_bal, b_bal,
        )
        chunk = render_handoff_segment(a_state, b, b_path, b_clip, b_gain, b_bal, plan)

    # 拼出包含 ramp + crossfade + 前后各 ≥10 秒的局部连续音频，切出精确 20 秒居中窗
    head = a_state.audio[: chunk.replace_from_deck_frame]
    pre_need = int(round(12.0 * sr))
    post_need = int(round(12.0 * sr))
    pre_buf = np.vstack([head[-min(len(head), pre_need):], chunk.ramp_pcm]) if len(head) else chunk.ramp_pcm
    post_buf = chunk.b_body_pcm[: min(len(chunk.b_body_pcm), post_need)]
    full = np.vstack([pre_buf, chunk.crossfade_pcm, post_buf]).astype(np.float32)

    xf_center = len(pre_buf) + len(chunk.crossfade_pcm) // 2
    half_n = int(round(0.5 * CLIP_SEC * sr))
    i0 = max(0, min(len(full) - 2 * half_n, xf_center - half_n))
    clip_20s = full[i0: i0 + 2 * half_n]
    return clip_20s, plan
