"""增量逐段渲染器（Segment-by-Segment Streaming Renderer）。

将 `autodj/render.py` 原本一次性拼接整场 WAV 的渲染管线拆分为可逐首增量执行的
Deck A → Deck B 交接渲染器，**100% 复用既有验证通过的 DSP 模块**（`_lift_span`、
`blend.envelopes`、`blend.apply_hybrid`、`_outgoing`、`restrain_rendered_entry`、
`_decay`、`rhythm_handoff`、`beat_shift`），绝不另写一套走偏的 DSP。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import subprocess
import time

import numpy as np

from autodj.parallel import together, worker_limit
from autodj.render_cache import StretchTiming
from autodj.performance import measure
from autodj import blend, dynamics, tempo
from autodj.analyze.rhythm import beat_shift
from autodj.analyze.stems import has_stems, slice_stems
from autodj.clip import Clip
from autodj.handoff import entry_gain, restrain_rendered_entry, rhythm_handoff
from autodj.live.lyrics import phrase_pair, safe_levels
from autodj.phrases import exit_gain, protect_entry, select_exit, vocal_gain
from autodj.render import (
    SEG_GAIN_BARS,
    SEG_GAIN_TRIM_DB,
    TRANSITION_BARS_MIN,
    _decay,
    _level_of,
    _lift_span,
    _measure_after,
    _outgoing,
    _pick_exit,
    lift_mix_bump,
)
from autodj.types import TrackAnalysis, Transition


@dataclass
class DeckRenderState:
    """当前正在 Deck A 播放（或即将退场）的曲目精确渲染状态。"""

    track: TrackAnalysis
    path: Path
    clip: Clip
    gain: float
    gain_db: float
    balance: tuple[float, float]
    audio: np.ndarray              # 当前 Deck 从 body_start_sec 起已施加增益/配平的音频
    body_start_sec: float          # `audio[0]` 对应的原曲本地时刻（首曲为 clip.start，后续为 b_source_end）
    body_start_frame: int          # 原曲帧号 int(body_start_sec * sr)
    mix_body_start_sec: float      # `audio[0]` 落在全局混音流中的起始秒数
    a_floor: float                 # 允许下一次 ramp_at 落点的最早原曲本地时刻
    tail_gain: np.ndarray | None   # 与 `audio` 等长的历史平滑增益曲线（entry_gain × decay）
    mute_outgoing: bool = False    # 若本曲仅伴奏，退场时不得恢复人声
    vocal_entry: dict | None = None

    @cached_property
    def last_stable_ramp_mix_sec(self) -> float | None:
        """变速曲目按常规 8+4 小节估计最晚起点。实际曲对仍由 plan_transition 校验。"""
        grid = getattr(self.track, 'grid', None)
        if grid is None or grid.tempo_stable(self.a_floor, self.clip.end):
            return None
        exits = _pick_exit(grid, self.clip, TRANSITION_BARS_MIN, 4, grid.bar_period,
                           self.a_floor, stable_only=True)
        if not exits:
            return None
        # 候选按时间倒序。ramp_at 在原曲时轴，调度用的是成品播放头。
        _, _, ramp_at = exits[0]
        return self.mix_body_start_sec + ramp_at - self.body_start_sec


@dataclass
class HandoffChunk:
    """一次 A → B 交接渲染产出的精确音频切片与新 Deck 状态。"""

    replace_from_mix_sec: float    # 从全局混音时间轴的此秒数开始替换 Deck A 尾巴（即 ramp_start）
    replace_from_deck_frame: int   # 对应 Deck A `audio` 中的起始帧（i_ramp）
    ramp_pcm: np.ndarray           # 渐变速段音频（浮点，未过总线限幅）
    crossfade_pcm: np.ndarray      # 双轨分轨交接段音频
    b_body_pcm: np.ndarray         # B 交接结束后的原速主体音频（已带 entry_gain × decay × echo_carry）
    transition: Transition         # 完整元数据（兼容 verify_mix / check_anchors / check_vocal_phrases）
    next_state: DeckRenderState    # B 成为新 Deck A 后的状态，供下一次 B → C 使用


@measure('render_first_deck')
def render_first_deck(track: TrackAnalysis, path: Path, clip: Clip,
                      gain: float, balance: tuple[float, float]) -> DeckRenderState:
    """渲染第一首歌（Deck A 开场），2 秒内即可推入实时声卡开始播放。"""
    sr = track.sr
    audio = (_lift_span(track.audio, path, sr, clip.start, clip.end, balance) * gain).astype(np.float32)
    return DeckRenderState(
        track=track,
        path=path,
        clip=clip,
        gain=gain,
        gain_db=float(20.0 * np.log10(max(gain, 1e-12))),
        balance=balance,
        audio=audio,
        body_start_sec=float(clip.start),
        body_start_frame=int(clip.start * sr),
        mix_body_start_sec=0.0,
        a_floor=float(clip.start),
        tail_gain=None,
        mute_outgoing=False,
        vocal_entry=None,
    )


def _refine_live_handoff(
    a: TrackAnalysis,
    b: TrackAnalysis,
    b_clip: Clip,
    plan: dict,
    a_state: DeckRenderState,
) -> dict:
    """实时 DJ 句首/尾句绑定（与离线 render.py 严格同口径，仅防止 ASR 漏检将整首歌消音成纯伴奏）。"""
    p = protect_entry(a, b, b_clip, dict(plan),
                      accepted=plan.get("accepted_recipe_reused", False),
                      play_until=b_clip.end)
    # 实时场景下 ASR 漏检（如强旋律/电音人声 GO）或因余量紧张跳过转写时会返回 evidence='instrumental'；
    # 绝不能据此把整首 110 秒的人声轨减掉变成卡拉 OK，改为交回 blend.envelopes 正常做分轨过渡。
    if (p.get("vocal_entry") or {}).get("evidence") == "instrumental":
        p["vocal_entry"] = None
        p["b_vocal_start_sec"] = None
        p["b_vocal_pickup_sec"] = 0.0
    p.pop("vocal_exit", None)
    gate_exit = select_exit(a, p, a_state.vocal_entry)
    if gate_exit:
        p["vocal_exit"] = gate_exit
    return p


@measure('render_handoff_segment')
def render_handoff_segment(
    a_state: DeckRenderState,
    b_track: TrackAnalysis,
    b_path: Path,
    b_clip: Clip,
    b_gain: float,
    b_balance: tuple[float, float],
    plan: dict,
    *,
    preserve_accepted: bool = False,
    pre_refined: bool = False,
    playhead_sec: float | None = None,
) -> HandoffChunk:
    """增量渲染单次 A → B 交接（ramp + crossfade + B 主体），逐项保持与 render.py 同一口径。"""
    began = time.monotonic()
    a, b = a_state.track, b_track
    sr = a.sr
    b_gain_db = float(20.0 * np.log10(max(b_gain, 1e-12)))

    p = dict(plan) if pre_refined else _refine_live_handoff(a, b, b_clip, plan, a_state)

    t_exit, a_bar = p["t_exit"], p["a_bar"]
    b_start, b_bar = p["b_start"], p["b_bar"]
    ratio, bars, fade = p["ratio"], p["bars"], p["fade"]
    b_delay = p.get("b_delay_sec", 0.0)
    a_vocal_end = p.get("a_vocal_end_sec")
    exit_gate = p.get("vocal_exit")
    b_vocal_pickup = p.get("b_vocal_pickup_sec", 0.0)
    instrumental_handoff = p.get("instrumental_handoff", False)
    hybrid_low = p.get("hybrid_low", False)
    melody_span = p.get("melody_span", 1.0)
    melody_carve_db = p.get("melody_carve_db", 0.0)
    b_vocal_start = p.get("b_vocal_start_sec")
    gate = p.get("vocal_entry")
    echo_tail_sec = p.get("echo_tail_sec", b_bar / 2.0 if p["tech"] == "echo_throw" else 0.0)
    echo_carry = np.zeros((0, 2), dtype=np.float32)
    if not 0.0 <= b_vocal_pickup <= min(b_delay, b_start):
        raise ValueError("B 人声起音必须放在已有入口留白里,且源时间不得为负")

    entry_trim = p.get("entry_trim_db", 0.0)
    b_source_end = b_start + fade * b_bar - b_delay
    body = p.get("body_bars", fade)
    body_stop = b_start + body * b_bar - b_delay
    ramp_at = p.get("ramp_at", t_exit - a_bar * bars)
    a_fade_sec = p.get("a_fade_sec", fade * a_bar)

    # B 侧分段曲内补偿（与 render.py 同一口径）
    b_after0, b_after1 = _measure_after(b.curves, b_start - b_delay, body, b_bar)
    bump_b = lift_mix_bump(b.curves, b_after0, b_after1, b_balance)
    b_mix_db = _level_of(b.curves, b_after0, b_after1, 0.0, bump_b)[2]
    b_med = float(np.median(b.curves.rms_db)) + lift_mix_bump(
        b.curves, float(b.curves.bars[0]), float(b.curves.bars[-1]), b_balance
    )
    corr_db = float(np.clip(b_med - b_mix_db, -SEG_GAIN_TRIM_DB, SEG_GAIN_TRIM_DB))
    if not p.get("accepted_recipe_reused"):
        corr_db, entry_trim = dynamics.reconcile_entry(
            getattr(b, "levels", None), body_stop, b_clip.end, corr_db, entry_trim
        )

    n_fade = int(round(fade * b_bar * sr))

    # ---- 从 Deck A 本地 body audio 中切出 ramp 段 ----
    i_ramp = min(len(a_state.audio), max(0, int(round((ramp_at - a_state.body_start_sec) * sr))))
    i_fade = min(len(a_state.audio), max(i_ramp, int(round((t_exit - a_state.body_start_sec) * sr))))
    ramp = a_state.audio[i_ramp:i_fade]

    if exit_gate:
        end = exit_gate["phrase_end_sec"]
        a_vocal_end = (end - t_exit) / ratio
        if end < t_exit:
            src = a_state.body_start_frame + i_ramp
            offset = max(0, int(end * sr) - src)
            if offset < len(ramp):
                dry = slice_stems(a_state.path, a.audio, sr, (src + offset + 0.5) / sr,
                                  (src + len(ramp) + 0.5) / sr)["vocals"]
                gv = 1.0 if max(map(abs, a_state.balance)) < 0.05 else 10.0 ** (a_state.balance[0] / 20.0)
                weight = 1.0 - exit_gain(exit_gate, (src + offset) / sr, len(dry), sr)
                if a_state.tail_gain is not None:
                    tg_slice = a_state.tail_gain[i_ramp + offset:i_ramp + len(ramp)]
                    if len(tg_slice) == len(weight):
                        weight *= tg_slice
                ramp = ramp.copy()
                ramp[offset:offset + len(dry)] -= dry * (weight * a_state.gain * gv)[:, None]

    frozen = (preserve_accepted and p.get("accepted_recipe_reused", False)
              and not p.get("continuous_recipe"))
    carry_gain = 1.0
    if a_state.tail_gain is not None and len(a_state.tail_gain) and not frozen:
        carry_gain = float(a_state.tail_gain[min(max(0, i_fade), len(a_state.tail_gain) - 1)])

    a_len = a_fade_sec
    gb_lin = b_gain * 10.0 ** (corr_db / 20.0)
    tech = p["tech"]
    swap = p.get("swap", 0.25 if tech == "phrase_drop" else (fade // 2) / fade)
    if b_delay > 0.0:
        swap = max(swap, (b_delay + b_bar) / (fade * b_bar))
    mode = tech if tech in ("phrase_drop", "bass_swap", "vocal_handoff",
                            "drum_bridge", "drop_cut", "tight",
                            "echo_throw", "vocal_over_beat", "vocal_echo_out") else "blend"

    def _g(side: tuple[float, float], name: str) -> float:
        return 10.0 ** ((side[0] if name == "vocals" else side[1]) / 20.0)

    swap = blend.swap_position(mode, swap)
    rhythm_swap = rhythm_handoff(
        a.curves, b.curves, p, swap,
        a_state.gain_db + a_state.balance[1] + 20.0 * np.log10(max(carry_gain, 1e-12)),
        b_gain_db + b_balance[1] + corr_db + entry_trim,
    )

    parallel = has_stems(a_state.path) and has_stems(b_path) and worker_limit() > 1
    sa, sb = together(
        lambda: slice_stems(a_state.path, a.audio, sr, t_exit, t_exit + a_len),
        lambda: slice_stems(b_path, b.audio, sr, b_start, b_source_end),
        enabled=parallel,
    )
    sa = {kk: vv * a_state.gain * _g(a_state.balance, kk) for kk, vv in sa.items()}
    if a_state.mute_outgoing:
        sa["vocals"].fill(0.0)
    opening = entry_gain(len(sb['vocals']), sr, entry_trim, b_bar)[:, None]
    sb = {kk: vv * gb_lin * _g(b_balance, kk) * opening for kk, vv in sb.items()}
    if body < fade:
        rhythm_swap = blend.late_beat_center(sb, sr, p, rhythm_swap)

    shift_sec = 0.0
    if abs(ratio - 1.0) >= tempo.BYPASS and len(ramp) >= sr:
        shift_sec = beat_shift(sa, sb, sr, p, carry_gain)
    return_trim = blend.returning_bass_trim(sa, sb, sr, p, carry_gain, rhythm_swap)
    return_at = b_delay * ratio
    if not return_trim:
        return_trim = blend.downbeat_bass_trim(ramp, sa, sr, p, carry_gain)
        return_at = 0.0
    bass_release = 0.0
    if not return_trim:
        bass_release = blend.bass_release(sa, sb, sr, p, carry_gain, rhythm_swap)
    low_swap = blend.bass_handoff(sb, sr, p, rhythm_swap, bass_release)
    low_swap, low_span = blend.requested_low_handoff(p, low_swap)

    n_delay = int(round(b_delay * sr))
    if n_delay:
        sb = {kk: np.pad(vv, ((n_delay, 0), (0, 0))) for kk, vv in sb.items()}

    initial_trim = entry_trim

    def add_pickup(vocals, seconds):
        pickup = slice_stems(b_path, b.audio, sr, b_start - seconds, b_start)["vocals"]
        n_pickup = min(len(pickup), n_delay)
        if not n_pickup:
            return
        offset = -n_pickup / sr
        vocals[n_delay - n_pickup:n_delay] = (
            pickup[-n_pickup:] * gb_lin * _g(b_balance, "vocals")
            * entry_gain(n_pickup, sr, initial_trim, b_bar, offset=offset)[:, None]
        )

    if b_vocal_pickup > 0.0:
        add_pickup(sb["vocals"], b_vocal_pickup)
    if tech in ("bass_swap", "vocal_handoff", "vocal_over_beat", "vocal_echo_out") and not hybrid_low:
        sb["drums"] = blend.drums_open(sb["drums"], sr, handoff=rhythm_swap)

    hold_a_inst = bool(p.get("hold_a_inst_until_b", False))
    n_a = min(len(next(iter(sa.values()))), int(round(a_len * sr)))
    env_a = blend.envelopes(
        n_a, swap, sr, mode=mode,
        rhythm_swap=rhythm_swap, body_end=body / fade, low_swap=low_swap, low_span=low_span,
        a_vocal_end=(a_vocal_end / (fade * b_bar) if a_vocal_end is not None else None),
        b_delay=b_delay / (fade * b_bar),
        b_vocal_pickup=b_vocal_pickup / (fade * b_bar),
        instrumental_handoff=instrumental_handoff,
        melody_span=melody_span,
        b_vocal_start=(b_vocal_start / (fade * b_bar) if b_vocal_start is not None else None),
        hold_a_inst_until_b=hold_a_inst,
    )
    extension = p.get("vocal_extension_from")
    if exit_gate:
        env_a["a_vocal"] = exit_gain(extension or exit_gate, int(t_exit * sr) / sr, n_a, sr)
    if melody_carve_db > 0.0 and not hybrid_low:
        sa["other"] = blend.carve_other(sa["other"][:n_a], sr, env_a, melody_carve_db)
    a_mix = (
        blend.apply_hybrid(sa, "a", env_a, n_a, sr, rhythm_swap, melody_carve_db,
                           return_trim_db=return_trim, return_at=return_at, release_db=bass_release)
        if hybrid_low else blend.apply(sa, "a", env_a, n_a)
    )
    wet = None
    if p.get("vocal_effect") == "echo" or tech == "echo_throw":
        vocal = sa["vocals"][:n_a] * env_a["a_vocal"][:n_a, None]
        wet = blend.vocal_echo_wet(vocal, sr, b_bar / 4.0 * ratio, tail_sec=echo_tail_sec * ratio)
        a_mix = np.pad(a_mix, ((0, len(wet) - len(a_mix)), (0, 0))) + wet
    if tech == "filter_swap":
        a_mix = blend.sweep_filter(a_mix, sr, "highpass", 60.0, 1200.0)

    def outgoing():
        timing = StretchTiming()
        stretch_start = time.monotonic()
        seg, stretched = _outgoing(ramp, a_mix * carry_gain, sr, ratio,
                                   n_fade + round(echo_tail_sec * sr), frozen=frozen, shift_sec=shift_sec,
                                   timing=timing)
        # 读缓存的耗时不能当作下一条独立人声也能即时变速的依据。
        return seg, stretched, max(time.monotonic() - stretch_start, timing.uncached_sec)

    def incoming(n):
        env_b = blend.envelopes(
            n, swap, sr, mode=mode,
            rhythm_swap=rhythm_swap, body_end=body / fade, low_swap=low_swap, low_span=low_span,
            a_vocal_end=(a_vocal_end / (fade * b_bar) if a_vocal_end is not None else None),
            b_delay=b_delay / (fade * b_bar),
            b_vocal_pickup=b_vocal_pickup / (fade * b_bar),
            instrumental_handoff=instrumental_handoff,
            melody_span=melody_span,
            b_vocal_start=(b_vocal_start / (fade * b_bar) if b_vocal_start is not None else None),
            hold_a_inst_until_b=hold_a_inst,
        )
        if gate:
            env_b["b_vocal"] = vocal_gain(p, n, sr)
        b_mix = (
            blend.apply_hybrid(sb, "b", env_b, n, sr, rhythm_swap)
            if hybrid_low else blend.apply(sb, "b", env_b, n)
        )[:n]
        return env_b, b_mix

    def prepare_incoming():
        # 只有 B 侧的原始主体、分轨包络与 A 的变速相互独立。入口补偿仍需真实合成波形。
        env, mixed = incoming(min(n_fade, len(sb['vocals'])))
        tail = _lift_span(b.audio, b_path, sr, b_source_end, b_clip.end, b_balance)
        return env, mixed, tail

    (seg, a_mix, stretch_cost), (env_b, b_mix, b_tail) = together(
        outgoing, prepare_incoming, enabled=parallel and abs(ratio - 1.) >= tempo.BYPASS,
    )
    if extension:
        diff = exit_gain(exit_gate, int(t_exit * sr) / sr, n_a, sr) - env_a["a_vocal"]
        extra = sa["vocals"][:n_a] * (diff * carry_gain)[:, None]
        _, voice = _outgoing(np.zeros_like(ramp), extra.astype(np.float32), sr,
                             ratio, n_fade, shift_sec=shift_sec)
        a_mix += voice
    if echo_tail_sec > 0.0:
        echo_carry = a_mix[n_fade:n_fade + int(round(echo_tail_sec * sr))].copy()

    n = min(len(a_mix), n_fade, len(next(iter(sb.values()))))
    if n != len(b_mix):
        # 旧配方和未变速窗口可能少一帧。必须按实际窗口重算整条曲线。
        env_b, b_mix = incoming(n)
    extra_trim = restrain_rendered_entry(a_mix[:n], b_mix, seg, sr,
                                         b_delay - b_vocal_pickup, b_bar, 4.0 + entry_trim)
    if extra_trim < -0.01:
        b_mix *= entry_gain(n, sr, extra_trim, b_bar, offset=-b_delay)[:, None]
        entry_trim += extra_trim
    if gate and b_vocal_start is not None and b_vocal_start < 0.0:
        lead = slice_stems(b_path, b.audio, sr, b_start + b_vocal_start, b_start)["vocals"]
        if len(lead) and len(lead) <= len(seg) and not b_delay:
            g_lead = vocal_gain(p, len(lead), sr, -len(lead) / sr)
            seg = seg.copy()
            seg[-len(lead):] += lead * g_lead[:, None] * (
                gb_lin * _g(b_balance, "vocals") * 10.0 ** (entry_trim / 20.0)
            )
    region = (a_mix[:n] + b_mix).astype(np.float32)

    # 伴奏、变速和整曲增益到这里才全部确定。只替换人声差值，不能重跑换鼓或入口压低。
    replace_from_mix_sec = a_state.mix_body_start_sec + i_ramp / sr
    remaining = (float('inf') if playhead_sec is None else
                 replace_from_mix_sec - playhead_sec - (time.monotonic() - began))
    alternative = None
    if not pre_refined and not a_state.mute_outgoing and remaining > 1.:
        alternative = phrase_pair(a, b, b_clip, p, a_state.vocal_entry,
                                  allow_stretch=remaining > 2. + 1.5 * stretch_cost)
    if alternative:
        new_b = sb["vocals"].copy()
        pickup = alternative["b_vocal_pickup_sec"]
        if pickup > b_vocal_pickup:
            add_pickup(new_b, pickup)
        delta = (new_b[:n] * vocal_gain(alternative, n, sr)[:, None]
                 - sb["vocals"][:n] * env_b["b_vocal"][:n, None])
        if extra_trim < -0.01:
            delta *= entry_gain(n, sr, extra_trim, b_bar, offset=-b_delay)[:, None]
        restored_tail = None
        if alternative.get("vocal_exit") != exit_gate:
            tail = alternative["vocal_exit"]
            new_a = exit_gain(tail, int(t_exit * sr) / sr, n_a, sr)
            dry = sa["vocals"][:n_a]
            extra = dry * ((new_a - env_a["a_vocal"]) * carry_gain)[:, None]
            if wet is not None:
                # 回声也要换成完整的末词。只甩能在 B 开口前放完的拍数，
                # 保留原变速器的尾长，不能把原来截断的字再叠到补回的主唱上。
                release = alternative["a_vocal_end_sec"] + tail["release_sec"] / ratio
                space = alternative["b_vocal_start_sec"] - release
                new_wet = blend.vocal_echo_wet(
                    dry * new_a[:, None], sr, b_bar / 4. * ratio, tail_sec=echo_tail_sec * ratio,
                    taps=3 if space >= .75 * b_bar + .06 else 2,
                )
                diff = (new_wet - wet) * carry_gain
                diff[:n_a] += extra
                extra = diff
                if tail.get("source") == "word_alignment":
                    restored_tail = a_vocal_end, release
            # 与已有的尾句延长共用时间映射。原速时 _outgoing 直接返回原样本。
            try:
                _, voice = _outgoing(np.zeros_like(ramp), extra.astype(np.float32), sr,
                                     ratio, n_fade + round(echo_tail_sec * sr), shift_sec=shift_sec)
                delta += voice[:n]
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
                # A 的额外变速失败时仍可单独纠正 B 的误起音。只有不续唱时
                # 也选中同一入口，才可复用已经算好的 B 差值，仍须过电平检查。
                fallback = None
                if wet is not None and abs(ratio - 1.) >= tempo.BYPASS:
                    fallback = phrase_pair(a, b, b_clip, p, a_state.vocal_entry, allow_stretch=False)
                restored_tail = None
                if fallback and fallback["vocal_entry"] == alternative["vocal_entry"]:
                    alternative = fallback
                else:
                    alternative = None
        changed = (region + delta).astype(np.float32)
        if alternative and safe_levels(region, changed, sr, restored_tail=restored_tail):
            region = changed
            p = alternative
            gate, exit_gate = p["vocal_entry"], p.get("vocal_exit")
            b_vocal_start, b_vocal_pickup = p["b_vocal_start_sec"], pickup
            if exit_gate:
                a_vocal_end = (exit_gate["phrase_end_sec"] - t_exit) / ratio

    # ---- B 侧主体 b_tail ----
    mute_next = bool(gate and gate["evidence"] == "instrumental")
    if gate:
        count = len(b_tail) if mute_next else min(
            len(b_tail), max(0, int(np.ceil((b_vocal_start + gate["rise_sec"] - n / sr) * sr)))
        )
        if count:
            dry = slice_stems(b_path, b.audio, sr, b_source_end,
                              b_source_end + (count + 1) / sr)["vocals"][:count]
            gv = 1.0 if max(map(abs, b_balance)) < 0.05 else 10.0 ** (b_balance[0] / 20.0)
            b_tail = b_tail.copy()
            b_tail[:count] -= dry * (gv * (1.0 - vocal_gain(p, count, sr, n / sr)))[:, None]
    b_tail = (b_tail * b_gain).astype(np.float32)
    tail_gain = entry_gain(len(b_tail), sr, entry_trim, b_bar, offset=b_source_end - b_start)
    b_tail *= tail_gain[:, None]

    overlap = int(b_source_end * sr) - int(body_stop * sr)
    decay = _decay(len(b_tail) + overlap, sr, corr_db, b_bar, SEG_GAIN_BARS)
    if overlap:
        region[-overlap:] = (
            a_mix[n - overlap:n] + b_mix[-overlap:] * (decay[:overlap] / 10.0 ** (corr_db / 20.0))
        )
        decay = decay[overlap:]
    b_tail *= decay
    tail_gain = tail_gain * decay[:, 0]
    carry_len = min(len(b_tail), len(echo_carry))
    if carry_len:
        b_tail[:carry_len] += echo_carry[:carry_len]

    # ---- 全局混音时间轴坐标 ----
    a_at = replace_from_mix_sec + len(seg) / sr
    crossfade_end = a_at + n / sr
    if gate and not mute_next:
        gate = dict(gate, mix_sec=a_at + b_delay + gate["source_sec"] - b_start,
                    mix_end_sec=a_at + b_delay + gate["phrase_end_sec"] - b_start)

    ga = a.grid
    ne = float(ga.bars[np.argmin(np.abs(ga.bars - ramp_at))])
    ae1 = 100.0 * abs(ramp_at - ne) / max(a_bar, 1e-9)
    nt = float(ga.bars[np.argmin(np.abs(ga.bars - t_exit))])
    ae2 = 100.0 * abs(t_exit - nt) / max(a_bar, 1e-9)
    anchor_error = float(max(ae1, ae2))

    tr = Transition(
        from_track=a.name, to_track=b.name, at=a_at, bars=bars, fade=fade,
        accepted_recipe_reused=bool(p.get("accepted_recipe_reused")),
        frozen_audio=bool(frozen),
        bpm_from=p["bpm_from"], bpm_to=p["bpm_to"], ratio=ratio,
        anchor_error=anchor_error, tech=p["tech"], corr_db=corr_db,
        vocal_entry=gate, vocal_exit=exit_gate,
        a_window=(ramp_at, t_exit + a_len),
        b_window=(b_start, b_source_end),
        a_bar=a_bar, b_bar=b_bar, a_fade_sec=a_len,
        a_tail_phase=p.get("a_tail_phase", "unknown"),
        b_onset_phase=p.get("b_onset_phase", "unknown"),
        ramp_start=replace_from_mix_sec,
        crossfade_end=crossfade_end,
        body_bars=body,
        rhythm_at=a_at + int(rhythm_swap * n) / sr,
        low_at=a_at + int(low_swap * n) / sr,
        a_beat_shift_sec=shift_sec,
        a_bass_return_db=return_trim, a_bass_release_db=bass_release,
        b_delay_sec=b_delay, a_vocal_end_sec=a_vocal_end,
        entry_trim_db=entry_trim, b_vocal_pickup_sec=b_vocal_pickup,
        instrumental_handoff=instrumental_handoff, hybrid_low=hybrid_low,
        harm_compat=p.get("harm_compat"), melody_span=melody_span,
        melody_carve_db=melody_carve_db, b_vocal_start_sec=b_vocal_start,
        echo_tail_sec=echo_tail_sec, a_vocal_event=p.get("a_vocal_event"),
        b_vocal_event=p.get("b_vocal_event"), entry_uncertain=p.get("entry_uncertain", False),
    )

    next_state = DeckRenderState(
        track=b, path=b_path, clip=b_clip,
        gain=b_gain, gain_db=b_gain_db, balance=b_balance,
        audio=b_tail,
        body_start_sec=b_source_end,
        body_start_frame=int(b_source_end * sr),
        mix_body_start_sec=crossfade_end,
        a_floor=b_source_end + echo_tail_sec,
        tail_gain=tail_gain,
        mute_outgoing=mute_next,
        vocal_entry=gate,
    )
    return HandoffChunk(
        replace_from_mix_sec=replace_from_mix_sec,
        replace_from_deck_frame=i_ramp,
        ramp_pcm=seg.astype(np.float32),
        crossfade_pcm=region,
        b_body_pcm=b_tail,
        transition=tr,
        next_state=next_state,
    )


@measure('render_short_handoff')
def render_short_handoff(
    a_state: DeckRenderState,
    b_track: TrackAnalysis,
    b_path: Path,
    b_clip: Clip,
    b_gain: float,
    b_balance: tuple[float, float],
    playhead_sec: float,
) -> HandoffChunk:
    """当 Deck A 剩余时长不足以放下完整 ramp+crossfade（或已播完）时的平滑尾段交接 / 无缝续播。

    - 若 Deck A 还有 >= 1.5s 余量：在尾段做 1~4 秒等功率平滑 crossfade；
    - 若 Deck A 剩余 < 1.5s 或已播完：在当前位置 / 尾端施加 40ms 防爆音淡入直接无缝续播 B。
    产出的 `next_state` 与正常渲染口径完全一致，下一首 B → C 自动恢复完整分轨交接。
    """
    a, b = a_state.track, b_track
    sr = a.sr
    b_gain_db = float(20.0 * np.log10(max(b_gain, 1e-12)))
    deck_a_end_mix = a_state.mix_body_start_sec + len(a_state.audio) / sr
    remaining = deck_a_end_mix - playhead_sec

    # 若 B 片段起点附近（4 秒内）有真实小节头，对齐到正拍入场
    b_entry = float(b_clip.start)
    b_bars = getattr(b.grid, "bars", None)
    if b_bars is not None and len(b_bars):
        cands = b_bars[(b_bars >= b_clip.start) & (b_bars <= min(b_clip.end - 4.0, b_clip.start + 4.0))]
        if len(cands):
            b_entry = float(cands[0])

    b_full = (_lift_span(b.audio, b_path, sr, b_entry, b_clip.end, b_balance) * b_gain).astype(np.float32)

    if remaining >= 1.5 and len(a_state.audio) > 0 and len(b_full) > 0:
        fade_sec = min(4.0, max(1.0, remaining - 0.5))
        fade_start_mix = max(a_state.mix_body_start_sec, deck_a_end_mix - fade_sec)
        i_start = max(0, min(len(a_state.audio), int(round((fade_start_mix - a_state.mix_body_start_sec) * sr))))
        a_seg = a_state.audio[i_start:]
        n_fade = min(len(a_seg), len(b_full))

        crossfade_pcm: np.ndarray | None = None
        # 当真实分轨存在时，应急短过渡同样做分轨人声让位 + <180Hz 零相移低频换边，避免双 808 与双主唱直接对撞
        if sr == 44100 and a_state.path.is_file() and b_path.is_file() and n_fade >= int(0.8 * sr):
            try:
                def _g(side: tuple[float, float], name: str) -> float:
                    return 10.0 ** ((side[0] if name == "vocals" else side[1]) / 20.0)

                a_src_t0 = a_state.body_start_sec + i_start / sr
                a_src_t1 = a_src_t0 + n_fade / sr
                carry = 1.0
                if a_state.tail_gain is not None and len(a_state.tail_gain):
                    carry = float(a_state.tail_gain[min(i_start, len(a_state.tail_gain) - 1)])
                sa = slice_stems(a_state.path, a.audio, sr, a_src_t0, a_src_t1)
                sb = slice_stems(b_path, b.audio, sr, b_entry, b_entry + n_fade / sr)
                n_s = min(n_fade, len(next(iter(sa.values()))), len(next(iter(sb.values()))))
                if n_s >= int(0.8 * sr):
                    sa = {kk: vv[:n_s] * a_state.gain * carry * _g(a_state.balance, kk) for kk, vv in sa.items()}
                    sb = {kk: vv[:n_s] * b_gain * _g(b_balance, kk) for kk, vv in sb.items()}
                    env = blend.envelopes(n_s, 0.5, sr, mode="vocal_handoff", rhythm_swap=0.5, low_swap=0.5)
                    a_part = blend.apply_hybrid(sa, "a", env, n_s, sr, 0.5)
                    b_part = blend.apply_hybrid(sb, "b", env, n_s, sr, 0.5)
                    crossfade_pcm = (a_part[:n_s] + b_part[:n_s]).astype(np.float32)
                    n_fade = n_s
            except Exception:
                crossfade_pcm = None

        if crossfade_pcm is None:
            t = np.linspace(0.0, np.pi / 2.0, n_fade, dtype=np.float32)[:, None]
            crossfade_pcm = (a_seg[:n_fade] * np.cos(t) + b_full[:n_fade] * np.sin(t)).astype(np.float32)
        b_body_pcm = b_full[n_fade:]
        replace_from_mix_sec = a_state.mix_body_start_sec + i_start / sr
        a_at = replace_from_mix_sec
        crossfade_end = a_at + n_fade / sr
        b_source_end = b_entry + n_fade / sr
        tech = "tail_crossfade"
        fade_bars = max(1, int(round((n_fade / sr) / max(b.grid.bar_period, 0.5))))
    else:
        n_in = min(len(b_full), int(round(0.04 * sr)))
        if n_in > 0:
            ramp_in = np.sin(np.linspace(0.0, np.pi / 2.0, n_in, dtype=np.float32))[:, None]
            b_full = b_full.copy()
            b_full[:n_in] *= ramp_in
        crossfade_pcm = np.zeros((0, 2), dtype=np.float32)
        b_body_pcm = b_full
        replace_from_mix_sec = deck_a_end_mix if remaining > 0.05 else max(0.0, playhead_sec)
        a_at = replace_from_mix_sec
        crossfade_end = replace_from_mix_sec
        b_source_end = b_entry
        i_start = len(a_state.audio)
        tech = "seamless_continue"
        fade_bars = 0

    tr = Transition(
        from_track=a.name,
        to_track=b.name,
        at=a_at,
        bars=0,
        fade=fade_bars,
        bpm_from=float(a.grid.bpm),
        bpm_to=float(b.grid.bpm),
        ratio=1.0,
        anchor_error=0.0,
        tech=tech,
        corr_db=0.0,
        a_window=(a_state.clip.end, a_state.clip.end),
        b_window=(b_entry, b_source_end),
        a_bar=float(a.grid.bar_period),
        b_bar=float(b.grid.bar_period),
        a_fade_sec=float(len(crossfade_pcm) / sr),
        ramp_start=replace_from_mix_sec,
        crossfade_end=crossfade_end,
    )
    next_state = DeckRenderState(
        track=b,
        path=b_path,
        clip=b_clip,
        gain=b_gain,
        gain_db=b_gain_db,
        balance=b_balance,
        audio=b_body_pcm,
        body_start_sec=b_source_end,
        body_start_frame=int(round(b_source_end * sr)),
        mix_body_start_sec=crossfade_end,
        a_floor=b_source_end,
        tail_gain=None,
        mute_outgoing=False,
        vocal_entry=None,
    )
    return HandoffChunk(
        replace_from_mix_sec=replace_from_mix_sec,
        replace_from_deck_frame=i_start,
        ramp_pcm=np.zeros((0, 2), dtype=np.float32),
        crossfade_pcm=crossfade_pcm,
        b_body_pcm=b_body_pcm,
        transition=tr,
        next_state=next_state,
    )
