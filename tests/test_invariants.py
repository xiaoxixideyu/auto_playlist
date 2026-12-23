"""不变式的回归测试(纯 stdlib unittest,pytest 不需要装)。

AGENTS.md 里记了一堆「做下来才知道、重新发现的代价很高」的不变式和反例。
把它们固化成测试:改坏任何一个,这里先炸,不用等听感翻车。

    .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj.analyze.beats import BeatGrid
from autodj.analyze.curves import BarCurves
from autodj.blend import drums_open, envelopes
from autodj.clip import (MIN_BARS, MIN_SEC, FIRST_MIN_BARS, _clip_from_start,
                         choose_clip, order_clips, plan_clips, target_energy,
                         _energies)
from autodj.render import (
    LEVEL_WINDOW_SEC,
    MIN_ENTRY_TAIL_BARS,
    PHRASE_BARS,
    PHRASE_DROP_MAX_SEC,
    TRANSITION_BARS_MAX,
    TRANSITION_BARS_MIN,
    _first_rap_entry,
    _measure,
    _pick_technique,
    _ramp_bars,
    _vocal_timing,
    phrase_offset,
    plan_transition,
    render,
)
from autodj.types import TrackAnalysis
from tools.verify_mix import boundary_click, measure_levels, print_score
from autodj.sequence import (
    MAX_NEIGHBOR_LOG2,
    filter_incompatible,
    stretch_ratio,
    tempo_distance,
)

SQRT2 = 2.0 ** 0.5


def mk_grid(bars: np.ndarray, bpm: float | None = None) -> BeatGrid:
    bars = np.asarray(bars, dtype=float)
    if bpm is None:
        gaps = np.diff(bars)
        bpm = 4 * 60.0 / float(np.median(gaps)) if len(gaps) else 60.0
    return BeatGrid(beats=bars, bars=bars, bpm=bpm, confidence=1.0,
                    source="test")


def mk_curves(n: int, bar_len: float = 3.0, voc_db: np.ndarray | None = None,
              rms_db: np.ndarray | None = None) -> BarCurves:
    bars = np.arange(n + 1, dtype=float) * bar_len
    if voc_db is None:
        voc_db = np.full(n, -40.0)
    if rms_db is None:
        rms_db = np.full(n, -14.0)
    return BarCurves(
        bars=bars[:-1], vocal=np.ones(n) * 0.5, energy=np.ones(n) * 0.5,
        percentile=np.linspace(0, 1, n), rms_db=rms_db, vocal_db=voc_db,
        bass_db=np.full(n, -20), drums_db=np.full(n, -20),
        frame_t=np.zeros(1), frame_vocal=np.zeros(1),
    )


class _Clip:
    def __init__(self, start: float, end: float):
        self.start, self.end = start, end


class TestStretchRatio(unittest.TestCase):
    """stretch_ratio 的八度折叠必须落在 [1/√2, √2]。"""

    def test_octave_fold_is_identity(self):
        # 2:1 关系折叠后是 1.0 —— 不需要变速,downbeat 对齐就行
        self.assertAlmostEqual(stretch_ratio(140, 70), 1.0)
        self.assertAlmostEqual(stretch_ratio(70, 140), 1.0)
        self.assertAlmostEqual(stretch_ratio(100, 100), 1.0)

    def test_always_in_fold_range(self):
        for a in (63.5, 71.6, 80.0, 98.4, 140.0, 150.0):
            for b in (63.5, 71.6, 80.0, 98.4, 140.0, 150.0):
                s = stretch_ratio(a, b)
                lo = 1.0 / SQRT2 - 1e-9
                hi = SQRT2 + 1e-9
                self.assertTrue(lo <= s <= hi,
                                f"{a}→{b} 折叠出 {s},应在 [{lo:.4f}, {hi:.4f}]")

    def test_prefers_smaller_fold(self):
        # 90→128 不是 2:1,必须折叠到 [1/√2, √2],不能选错方向多拉
        s = stretch_ratio(90, 128)
        self.assertLess(float(np.log2(s)), 0.51)   # 在八度带内,不是 1.5


class TestTempo(unittest.TestCase):
    def test_tempo_distance_octave(self):
        self.assertEqual(tempo_distance(70, 140), 0.0)
        self.assertEqual(tempo_distance(63.5, 63.5), 0.0)

    def test_filter_incompatible_drops_outlier(self):
        """离群 BPM 的歌应该被 filter_incompatible 剔掉。"""
        fakes = []
        for bpm in (70.0, 72.0, 69.0, 71.0, 100.0):
            fakes.append(type("A", (), {"grid": mk_grid(np.arange(10) * 4.0, bpm),
                                        "name": f"{bpm}"})())
        keep, dropped = filter_incompatible(fakes)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(fakes[dropped[0][0]].grid.bpm, 100.0)


class TestTempoStable(unittest.TestCase):
    """tempo_stable 的三条判据,AGENTS 里记着反例,别改回去了。"""

    def test_stable_all_equal(self):
        g = mk_grid(np.arange(30, dtype=float) * 4.0)
        self.assertTrue(g.tempo_stable(0.0, 100.0))

    def test_single_bad_gap_is_grid_residue(self):
        # 网格修复会留一个孤立的坏间隔,按单点判会把整首判死
        # (最后一格给个 5.0 的间隔,只坏一个)
        bars = np.append(np.arange(29, dtype=float) * 4.0, 29 * 4.0 + 1.0)
        g = mk_grid(bars)
        self.assertTrue(g.tempo_stable(0.0, 118.0))
        # 再坏一个就判不稳(两个以上是真变速)
        bars2 = np.append(bars, bars[-1] + 5.0)
        g2 = mk_grid(bars2)
        self.assertFalse(g2.tempo_stable(0.0, 120.0))

    def test_two_bad_gaps_unstable(self):
        # 两个以上就该怀疑真的换了速度
        bars = np.arange(30, dtype=float) * 4.0
        bars[10] += 1.0
        bars[20] += 1.0
        g = mk_grid(bars)
        self.assertFalse(g.tempo_stable(0.0, 115.0))

    def test_long_run_unstable(self):
        # 连续偏离段超过 max_run=2 也不行
        bars = np.arange(30, dtype=float) * 4.0
        bars[12:15] += 1.0
        g = mk_grid(bars)
        self.assertFalse(g.tempo_stable(0.0, 115.0))


class TestRampAndTechnique(unittest.TestCase):
    def test_ramp_bars_bounds(self):
        self.assertEqual(_ramp_bars(1.0), TRANSITION_BARS_MIN)
        self.assertEqual(_ramp_bars(1.06), TRANSITION_BARS_MIN)    # 舒适区内
        self.assertEqual(_ramp_bars(1.25), TRANSITION_BARS_MAX)    # 大跳变拉满
        self.assertLessEqual(_ramp_bars(1.0), TRANSITION_BARS_MAX)
        self.assertGreaterEqual(_ramp_bars(1.0), TRANSITION_BARS_MIN)

    def test_technique_big_change_is_blend(self):
        # _pick_technique 返回 (fade 小节数, 手法名)
        fade, tech = _pick_technique(0.8, 0.8, ratio=1.15)
        self.assertEqual((fade, tech), (4, "blend"))

    def test_technique_phrase_drop_conditions(self):
        # B 是人声起音 + 两边满鼓 + 电平匹配 + 在乐句头 → phrase_drop
        fade, tech = _pick_technique(0.9, 0.9, ratio=1.0,
                                     a_drums_db=-15, b_drums_db=-15,
                                     a_mix_db=-14, b_mix_db=-13,
                                     b_role="vocal")
        self.assertEqual((fade, tech), (2, "phrase_drop"))

    def test_technique_instrumental_intro_is_bass_swap(self):
        # B 是纯鼓 intro(无人声起音)→ 分层鼓桥,不是 drum_bridge
        fade, tech = _pick_technique(0.9, 0.9, ratio=1.0,
                                     a_drums_db=-40, b_drums_db=-15,
                                     a_mix_db=-14, b_mix_db=-13,
                                     b_role="instrumental")
        self.assertEqual((fade, tech), (4, "bass_swap"))

    def test_technique_vocal_but_b_beat_missing_is_bass_swap(self):
        # B 有人声但 B 的鼓没起来、A 的鼓还在响 → 不能 phrase_drop,
        # 分层鼓桥(B 的鼓从 percussion 起)而不是硬砸
        fade, tech = _pick_technique(0.9, 0.9, ratio=1.0,
                                     a_drums_db=-15, b_drums_db=-40,
                                     a_mix_db=-14, b_mix_db=-13,
                                     b_role="vocal")
        self.assertEqual((fade, tech), (4, "bass_swap"))

    def test_technique_sparse_is_blend(self):
        fade, tech = _pick_technique(0.9, 0.9, ratio=1.0,
                                     a_drums_db=-15, b_drums_db=-15,
                                     a_mix_db=-14, b_mix_db=-13,
                                     b_role="sparse")
        self.assertEqual((fade, tech), (4, "blend"))

    def test_phrase_drop_requires_b_on_phrase(self):
        # phrase_drop 只有 2 小节 fade、B 从起点满功率 —— B 不在乐句头时它会把
        # 「跳轨」放大成一记硬砸。gain staging 之后「鼓都在 + 电平匹配」几乎恒真
        # (v43 有 21/34 处判成 phrase_drop),乐句条件是唯一能拦住它的判据。
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_role="vocal")
        self.assertEqual(_pick_technique(0.9, 0.9, b_on_phrase=True, **kw),
                         (2, "phrase_drop"))
        # 不满足乐句条件 → 分层鼓桥(B 鼓从 percussion 起,不在满功率叠加)
        self.assertEqual(_pick_technique(0.9, 0.9, b_on_phrase=False, **kw),
                         (4, "bass_swap"))

    def test_phrase_drop_caps_at_max_seconds(self):
        # 跨过八度关系时 B 的小节很长,2 小节 phrase_drop 会变成 8 秒长窗,
        # 不再是「B 砸进来」而是「B 满功率塞进 A 的短尾巴」—— v44 22:13 的
        # 6.9dB 跳变就是这个结构条件。超过时间门限就退到紧切。
        kw = dict(ratio=1.0, a_pct=0.9, b_pct=0.9, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_on_phrase=True, b_role="vocal")
        self.assertEqual(_pick_technique(b_bar=2.5, **kw), (2, "phrase_drop"))
        self.assertEqual(_pick_technique(b_bar=PHRASE_DROP_MAX_SEC / 2.0, **kw),
                         (2, "phrase_drop"))
        self.assertEqual(_pick_technique(b_bar=PHRASE_DROP_MAX_SEC / 2.0 + 0.1, **kw),
                         (4, "bass_swap"))

    def test_sequence_constraint_breaks_run(self):
        # 同一种手法最多连续 2 次。纯鼓 intro 连续两处 bass_swap 后,
        # 下一处该换候选,而不是第三处又 bass_swap。
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_role="instrumental",
                  b_on_phrase=True)
        fade, tech = _pick_technique(0.9, 0.9, recent=["bass_swap", "bass_swap"],
                                     **kw)
        self.assertNotEqual(tech, "bass_swap")
        # 但也有数次历史时不受影响
        fade, tech = _pick_technique(0.9, 0.9, recent=["phrase_drop"], **kw)
        self.assertEqual((fade, tech), (4, "bass_swap"))

    def test_vocal_handoff_replaces_unsafe_phrase_drop(self):
        # v47:A tail active + B immediate vocal 时,不能用 phrase_drop
        # (即使其他条件都满足),应路由到 vocal_handoff。
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_role="vocal",
                  b_on_phrase=True, b_bar=2.0)
        # A 已收句、B 立即起句 → phrase_drop 仍可用
        fade, tech = _pick_technique(0.9, 0.9, a_tail_active=False,
                                     b_immediate_vocal=True, **kw)
        self.assertEqual((fade, tech), (2, "phrase_drop"))
        # A 还在唱、B 也立刻起句 → vocal_handoff
        fade, tech = _pick_technique(0.9, 0.9, a_tail_active=True,
                                     b_immediate_vocal=True, **kw)
        self.assertEqual((fade, tech), (4, "vocal_handoff"))

    def test_sustained_tail_routes_to_echo_throw(self):
        # v50 F4:A 一直唱不肯收(phase=sustained)时,素材没有干净收句出口,
        # 用 echo_throw 把最后一句叠回声散掉,而不是 vocal_handoff 硬收。
        # clearing(A 正在收句)仍走 vocal_handoff。
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_role="vocal",
                  b_on_phrase=True, b_bar=2.0,
                  a_tail_active=True, b_immediate_vocal=True)
        fade, tech = _pick_technique(0.9, 0.9, a_tail_phase="sustained", **kw)
        self.assertEqual((fade, tech), (4, "echo_throw"))
        fade, tech = _pick_technique(0.9, 0.9, a_tail_phase="clearing", **kw)
        self.assertEqual((fade, tech), (4, "vocal_handoff"))

    def test_echo_throw_sequence_constraint(self):
        # echo_throw 连击 2 次后换 blend(回声散掉不能变成背景噪声)
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_role="vocal",
                  b_on_phrase=True, b_bar=2.0,
                  a_tail_active=True, b_immediate_vocal=True,
                  a_tail_phase="sustained",
                  recent=["echo_throw", "echo_throw"])
        fade, tech = _pick_technique(0.9, 0.9, **kw)
        self.assertEqual((fade, tech), (4, "blend"))

    def test_vocal_handoff_not_overridden_by_sequence(self):
        # vocal_handoff 是主唱安全否决,序列多样性约束不能覆盖它
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_role="vocal",
                  b_on_phrase=True, b_bar=2.0,
                  a_tail_active=True, b_immediate_vocal=True,
                  recent=["vocal_handoff", "vocal_handoff"])
        fade, tech = _pick_technique(0.9, 0.9, **kw)
        self.assertEqual(tech, "vocal_handoff")

    def test_tail_with_delayed_b_vocal_preserves_tail_in_blend(self):
        # 不能把「B 后面才开口」误判为立即起句。若 A 尚在收句,应 blend
        # 留住 A 的尾巴,而不是 vocal_handoff/bass_swap 把 B 的词提前推上来。
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_role="vocal",
                  b_on_phrase=True, b_bar=2.0,
                  a_tail_active=True, b_immediate_vocal=False)
        self.assertEqual(_pick_technique(0.9, 0.9, **kw), (4, "blend"))


class TestVocalTiming(unittest.TestCase):
    """主唱时序是事件检测,不是已证伪的「人声重叠质量分」。"""

    @staticmethod
    def _frames(values, hop=0.05):
        n = len(values)
        return BarCurves(
            bars=np.arange(16, dtype=float) * 3.0,
            vocal=np.zeros(16), energy=np.zeros(16), percentile=np.zeros(16),
            rms_db=np.full(16, -14.0), vocal_db=np.full(16, -40.0),
            bass_db=np.full(16, -20.0), drums_db=np.full(16, -20.0),
            frame_t=np.arange(n, dtype=float) * hop,
            frame_vocal=np.asarray(values, dtype=float))

    def test_sustained_tail_is_active(self):
        # A 在实际 fade 内仍持续唱 → tail active
        c = self._frames(np.full(80, -18.0))
        self.assertEqual(_vocal_timing(c, 0.0, 4.0), (True, "sustained"))

    def test_clearing_tail_is_detected(self):
        # 前 0.8 秒仍在唱,之后降至少 8dB → clearing
        c = self._frames(np.r_[np.full(16, -18.0), np.full(64, -32.0)])
        self.assertEqual(_vocal_timing(c, 0.0, 4.0), (True, "clearing"))

    def test_delayed_b_vocal_is_not_immediate(self):
        # B 开头沉默、稍后才有人声 → delayed,不能拿来做 phrase_drop
        c = self._frames(np.r_[np.full(16, -40.0), np.full(64, -18.0)])
        self.assertEqual(_vocal_timing(c, 0.0, 4.0), (True, "delayed"))

    def test_single_frame_spike_is_ignored(self):
        # 一帧尖峰不是人声起音,必须退化为 absent
        x = np.full(80, -40.0)
        x[3] = -10.0
        c = self._frames(x)
        self.assertEqual(_vocal_timing(c, 0.0, 4.0), (False, "absent"))

    def test_window_locality(self):
        # 窗口外的人声不能影响窗口内分类,防止又量成整曲统计
        x = np.full(160, -40.0)
        x[100:] = -15.0
        c = self._frames(x)
        self.assertEqual(_vocal_timing(c, 0.0, 4.0), (False, "absent"))


class TestPhraseOffset(unittest.TestCase):
    """乐句相位推断必须带对照 —— 固定 dB 阈值那一版会在纯噪声上造假相位。

    实测:阈值取 0.5dB 时,每小节 σ=2dB 的纯噪声就能造出 1.97dB 的分差、
    报出余数 3;那一版在 35 首真素材上把 23 首都判成 3 —— 不是「碰巧一致」,
    是 argmax 在噪声上的输出。现在用打乱重排的 95 分位当阈值。
    """

    @staticmethod
    def _curves(n, off, amp, noise, seed=0):
        rng = np.random.default_rng(seed)
        boost = np.where(np.arange(n) % PHRASE_BARS == off, amp, 0.0)
        return BarCurves(
            bars=np.arange(n) * 3.0, vocal=np.zeros(n), energy=np.zeros(n),
            percentile=np.zeros(n), rms_db=np.full(n, -14.0),
            vocal_db=-20.0 + boost + rng.normal(0, noise, n),
            bass_db=np.full(n, -20.0),
            drums_db=-20.0 + boost + rng.normal(0, noise, n),
            frame_t=np.zeros(1), frame_vocal=np.zeros(1))

    def test_recovers_known_offset(self):
        # 乐句头明确时,四个相位都要能复原(噪声 3dB 也要撑住)
        for off in range(PHRASE_BARS):
            for noise in (1.0, 3.0):
                c = self._curves(48, off, 6.0, noise, off * 10 + int(noise))
                self.assertEqual(phrase_offset(c, 0.0, 144.0), off,
                                 f"相位 {off} / 噪声 {noise}dB 没复原")

    def test_pure_noise_does_not_fabricate_offset(self):
        # 对照组:没有乐句结构就必须退化成 0,不能猜一个出来
        bad = sum(phrase_offset(self._curves(48, 0, 0.0, noise, 900 + s),
                                0.0, 144.0) != 0
                  for noise in (0.5, 1.0, 2.0, 4.0) for s in range(5))
        self.assertLessEqual(bad, 1, f"20 组纯噪声里有 {bad} 个假阳性")

    def test_weak_signal_prefers_degrading(self):
        # 信号弱到和起伏分不开时,宁可报 0(退化成原行为)也不要猜
        r = [phrase_offset(self._curves(48, 2, 1.0, 3.0, 700 + s), 0.0, 144.0)
             for s in range(8)]
        self.assertGreaterEqual(r.count(0), 6)

    def test_too_short_returns_zero(self):
        # 小节数不够估不出相位,别硬给
        self.assertEqual(phrase_offset(self._curves(8, 1, 6.0, 0.5), 0.0, 24.0), 0)


class TestEnvelopes(unittest.TestCase):
    def test_power_sum_is_constant(self):
        # 等功率交叉淡化:中点的合成功率不该塌
        env = envelopes(1000, 0.5, 44100)
        u = np.arange(1000) + 0.5
        mid = 500
        a, b = env["a_inst"][mid], env["b_inst"][mid]
        self.assertAlmostEqual(a * a + b * b, 1.0, places=4)

    def test_bass_swap_drums_not_full_from_start(self):
        # v45 后段 7 连 drum_bridge 的毛病:B 鼓从第 0 秒满功率整套压进来,
        # 两套 kick/snare 长期叠。bass_swap 必须让 B 鼓渐入,交接点后才满功率;
        # A 鼓则是前段保持、交接点前退出。
        env = envelopes(4096, 0.5, 44100, mode="bass_swap")
        self.assertLess(env["b_drums"][0], 0.05,
                        "B 鼓不能从窗口起点就满功率")
        mid = len(env["b_drums"]) // 2
        self.assertLess(env["b_drums"][mid * 3 // 4], 1.0,
                        "B 鼓在交接小节前不该满功率")
        self.assertAlmostEqual(env["b_drums"][mid], 1.0,
                               msg="B 鼓应在中点小节线接管")
        self.assertGreater(env["b_drums"][-1], 0.95,
                           "B 鼓在窗口末尾应到满功率")
        self.assertGreater(env["a_drums"][0], 0.95,
                           "A 鼓在前段要保持(A 的律动不能被立刻切掉)")
        self.assertLess(env["a_drums"][-1], 0.05,
                        "A 鼓在交接后应退出")

    def test_bass_swap_bass_delayed_to_handoff(self):
        # B 的 bass / 主 kick 要到交接点才进场 —— 两个 808 不能在窗口前半叠
        env = envelopes(4096, 0.5, 44100, mode="bass_swap")
        mid = len(env["b_bass"]) // 2
        handoff = len(env["b_bass"]) - 1
        self.assertLess(env["b_bass"][0], 0.05,
                        "B 的低频不能从窗口起点就进来")
        self.assertGreater(env["b_bass"][handoff], 0.9,
                           "B 的低频在结尾应接管")
        self.assertGreater(env["a_bass"][mid // 2], 0.9,
                           "A 的低频在接管前要保持完整增益")

    def test_vocal_handoff_no_simultaneous_lead(self):
        # vocal_handoff:A 主唱清掉后 B 主唱才起,不同时存在两个完整主唱
        env = envelopes(4096, 0.5, 44100, mode="vocal_handoff")
        # 找 A vocal 的尾端和 B vocal 的起点
        a_tail_end = 0
        for i in range(len(env["a_vocal"])):
            if env["a_vocal"][i] < 0.05:
                a_tail_end = i
                break
        b_rise_start = len(env["b_vocal"])
        for i in range(len(env["b_vocal"])):
            if env["b_vocal"][i] > 0.05:
                b_rise_start = i
                break
        self.assertLess(a_tail_end, b_rise_start,
                        "A vocal 应在 B vocal 起来前清掉")
        # A/B 主唱同时有实质增益的区域应该很短或不存在
        overlap = sum(1 for i in range(len(env["a_vocal"]))
                      if env["a_vocal"][i] > 0.1 and env["b_vocal"][i] > 0.1)
        self.assertLess(overlap, len(env["a_vocal"]) * 0.1,
                        "A/B 主唱不该长期同时存在")

    def test_vocal_handoff_preserves_bass_swap_drums(self):
        # vocal_handoff 的鼓和低频交接应和 bass_swap 一致,只改主唱时序
        env_vh = envelopes(4096, 0.5, 44100, mode="vocal_handoff")
        env_bs = envelopes(4096, 0.5, 44100, mode="bass_swap")
        # 鼓包络应该基本一致(允许浮点误差)
        np.testing.assert_allclose(env_vh["a_drums"], env_bs["a_drums"],
                                   atol=1e-6)
        np.testing.assert_allclose(env_vh["b_drums"], env_bs["b_drums"],
                                   atol=1e-6)
        # 低频包络也应一致
        np.testing.assert_allclose(env_vh["a_bass"], env_bs["a_bass"],
                                   atol=1e-6)
        np.testing.assert_allclose(env_vh["b_bass"], env_bs["b_bass"],
                                   atol=1e-6)

    def test_echo_throw_does_not_hard_cut_vocal(self):
        # A 的人声不能在窗口前 30% 就掉到 0 —— 那是硬切,不是「散掉」
        env = envelopes(4096, 0.4, 44100, mode="echo_throw")
        hold_idx = int(0.30 * len(env["a_vocal"]))
        self.assertGreater(env["a_vocal"][hold_idx], 0.5,
                            "A 人声在前 30% 应保持完整")
        # 但在窗口末尾必须接近 0(让位给 B)
        self.assertLess(env["a_vocal"][-1], 0.1,
                        "A 人声在窗口末尾应接近 0")
        # 干声必须归零,不能在b_tail接缝从0.25突然被截掉;回声另行延续。
        self.assertLess(env["a_inst"][-1], .001)
        # B 应正常升满
        self.assertGreater(env["b_vocal"][-1], 0.9,
                           "B 人声在末尾应满增益")


class TestClipInvariants(unittest.TestCase):
    def test_min_bars_floor(self):
        # 片段必须有 28 小节,否则放不下进场 crossfade + ramp + 退场
        self.assertGreaterEqual(MIN_BARS, 28)
        self.assertGreaterEqual(MIN_SEC, 55.0)
        # 第一首没有进场过渡,最小 14 = ramp(8)+ 退场 fade(4)+ tail(2)
        self.assertLess(FIRST_MIN_BARS, MIN_BARS)
        self.assertGreaterEqual(FIRST_MIN_BARS, 14)

    def test_plan_clips_converges(self):
        # 排序用「各首片段能量」,而片段又取决于位置 —— 必须迭代到收敛,
        # 不能「选段→排序→选段」一轮就收工(两阶段不一致,17/35 处偏差)。
        # 用一小批可复现的合成曲验证迭代会停止且顺序趋于稳定。
        n_song, bar_len = 46, 3.0
        tracks = []
        for s in range(6):
            bars = np.arange(n_song + 1, dtype=float) * bar_len
            # 各曲能量偏移不同,给排序制造「谁去开头/结尾」的选择
            base = s / 6.0
            pct = np.clip(np.linspace(base, 0.45 + s * 0.09, n_song), 0.0, 1.0)
            c0 = mk_curves(n_song, bar_len)
            c = mk_curves(n_song, bar_len, voc_db=c0.vocal_db, rms_db=c0.rms_db)
            c.percentile = pct
            tracks.append(type("A", (), {
                "grid": mk_grid(bars, 60.0 + s * 3.0),
                "curves": c, "loudness": -11.0, "timbre": None,
                "name": f"t{s}", "sr": 44100,
                "audio": np.zeros((n_song * int(bar_len * 44100), 2),
                                  dtype=np.float32)})())
        clips, order = plan_clips(tracks, 90.0)
        self.assertEqual(sorted(order), list(range(len(tracks))))
        # 全部仍落在 MIN_BARS 以上,且收敛(不因迭代而发散)
        for c in clips:
            self.assertGreaterEqual(c.bars, MIN_BARS)

    def test_first_clip_can_be_shorter_than_min_bars(self):
        # 第一首的片段短于 MIN_BARS 是合法的 —— 它不需要进场空间。
        # 慢 BPM 的歌 reach 目标时长(want)只要 20 小节,而 28 小节的循环
        # 起点会把你 60 秒的片段硬拉成 84+ 秒、分位累计过高的长段。
        # 4.0s/小节 = 60 BPM,want=80s → 20 小节 < MIN_BARS。
        n = 40
        bar = 4.0
        bars = np.arange(n + 1, dtype=float) * bar
        pct = np.linspace(0.05, 1.0, n)      # 能量随小节上涨
        c0 = mk_curves(n, bar)
        c = mk_curves(n, bar, voc_db=c0.vocal_db, rms_db=c0.rms_db)
        c.percentile = pct
        a = type("A", (), {"grid": mk_grid(bars, 60.0),
                           "curves": c,
                           "sr": 44100,
                           "audio": np.zeros((n * 4 * 44100, 2), dtype=np.float32)})()
        clip = _clip_from_start(a, want=80.0, target_pct=0.2)
        self.assertLess(clip.bars, MIN_BARS)
        self.assertGreaterEqual(clip.bars, FIRST_MIN_BARS)

    def test_target_energy_shape(self):
        self.assertAlmostEqual(target_energy(0.0), 0.4)
        self.assertAlmostEqual(target_energy(0.25), 0.6)
        self.assertAlmostEqual(target_energy(0.6), 0.8, places=2)
        # peak 段终点(0.85 之前)到 1.0;cool 段从 0.7 一直落到 0.5
        self.assertAlmostEqual(target_energy(0.84), 0.99, places=2)
        self.assertAlmostEqual(target_energy(0.90), 0.63, places=2)
        self.assertAlmostEqual(target_energy(1.0), 0.5)


class TestEntrySelection(unittest.TestCase):
    """_first_rap_entry 必须量**单个**起始小节,不能量时间窗。

    Redbone 的坑:bar_period_over 带 10ms 抖动(3.0000→3.0100),按 `bars_in
    (t, t+p)` 会多吃进下一个小节,把低人声段拖进来刷掉勉强过线的两小节,
    函数一路走到片段内最后一个 downbeat —— 整首只剩 3 秒。take(t,1) 修的就是
    这个。
    """

    def _analysis(self, n=30, voc_db=None):
        bars = np.arange(n + 1, dtype=float) * 3.0
        if voc_db is None:
            voc_db = np.full(n, -30.0)
            for i in (10, 20):
                voc_db[i] = -20.0      # 只有两小节有人在唱
        a = type("A", (), {
            "grid": mk_grid(bars, 80.0),
            "curves": mk_curves(n, 3.0, voc_db=voc_db),
            "name": "t"})()
        return a

    def _pick(self, a, fade=2):
        n = len(a.curves)
        clip = _Clip(a.curves.bars[0], a.curves.bars[-1] + 3.0)
        t = _first_rap_entry(a, clip, fade)
        return t

    def test_picks_first_qualifying_bar_not_last(self):
        a = self._analysis()
        t = self._pick(a)
        expect = a.curves.bars[10]
        self.assertAlmostEqual(t, expect, places=2)

    def test_entry_leaves_room_for_outgoing(self):
        # 进入点之后至少剩 MIN_ENTRY_TAIL_BARS(+fade)小节
        a = self._analysis()
        clip = _Clip(a.curves.bars[0], a.curves.bars[-1] + 3.0)
        p = a.grid.bar_period_over(0.0, 6.0)
        t = _first_rap_entry(a, clip, 2)
        self.assertLessEqual(t, clip.end - p * (MIN_ENTRY_TAIL_BARS + 2))

    def test_falls_back_to_clip_start(self):
        # 整首没人声 → 从片段开头进,而不是最后的 downbeat
        a = self._analysis(voc_db=np.full(30, -40.0))
        clip = _Clip(a.curves.bars[0], a.curves.bars[-1] + 3.0)
        self.assertEqual(_first_rap_entry(a, clip, 2), clip.start)


class TestMeasurementWindow(unittest.TestCase):
    def test_measure_at_least_level_window(self):
        c = mk_curves(40, 3.0)
        w0, w1 = _measure(c, 9.0, fade=2, bar=3.0)
        self.assertGreaterEqual(w1 - w0, LEVEL_WINDOW_SEC - 1e-6)
        self.assertEqual(int(round((w1 - w0) / 3.0)), max(2, int(np.ceil(
            LEVEL_WINDOW_SEC / 3.0))))


class TestPhaseOneRegression(unittest.TestCase):
    def test_drums_open_retains_filtered_entry_and_returns_to_dry_tail(self):
        sr = 8000
        t = np.arange(sr * 2) / sr
        x = np.repeat((0.5 * np.sin(2 * np.pi * 50 * t + 0.4))[:, None], 2, axis=1)
        filtered = drums_open(x, sr)
        # 对照:开头的 808 确实被滤掉,不能为了解决接缝退回全程满鼓。
        self.assertLess(float(np.std(filtered[sr // 4:sr // 2])),
                        float(np.std(x[sr // 4:sr // 2])) * 0.05)
        # 窗口最后回到原声,接未滤波 b_tail 不出现相位硬切。
        np.testing.assert_allclose(filtered[-1], x[-1], atol=1e-7)
        np.testing.assert_allclose(filtered[-16:], x[-16:], atol=1e-5)

    def test_entry_vocal_reaches_full_gain_independently_of_other(self):
        for mode, full_at in (("bass_swap", 0.16), ("tight", 0.16),
                              ("vocal_handoff", 0.51)):
            with self.subTest(mode=mode):
                env = envelopes(10000, mode=mode)
                i = int(full_at * 10000)
                self.assertAlmostEqual(env["b_vocal"][i], 1.0)
                self.assertLess(env["b_inst"][i], 0.8,
                                "对照:伴奏仍在淡入,人声不能跟着被压")
        env = envelopes(10000, mode="vocal_handoff")
        self.assertEqual(env["a_vocal"][1000], 1.0,
                         "A 的完整尾句同样不能被伴奏包络压低")

    def test_bass_swap_honors_caller_downbeat(self):
        for mode in ("bass_swap", "vocal_handoff"):
            for swap in (0.5, 0.75):
                with self.subTest(mode=mode, swap=swap):
                    env = envelopes(10000, swap=swap, mode=mode)
                    i = round(swap * 10000)
                    self.assertAlmostEqual(env["a_bass"][i] ** 2, 0.5)
                    self.assertAlmostEqual(env["b_bass"][i] ** 2, 0.5)
                    self.assertAlmostEqual(env["a_drums"][i], 0.0)
                    self.assertAlmostEqual(env["b_drums"][i], 1.0)
                    # 错位对照:旧的 0.55 不应仍然是实际换边中点。
                    j = 5500
                    self.assertGreater(abs(env["b_bass"][j] ** 2 - 0.5), 0.2)

    def test_oscillating_plan_keeps_technique_and_window_consistent(self):
        curves = mk_curves(60)
        a = SimpleNamespace(name="A", grid=mk_grid(np.arange(61) * 3.0), curves=curves)
        b = SimpleNamespace(name="B", grid=mk_grid(np.arange(61) * 3.0), curves=curves)
        clip = _Clip(0.0, 180.0)
        calls = []
        def alternating(*args, **kwargs):
            if not kwargs:
                return 4, "blend"
            calls.append(kwargs.get("allow_phrase_drop", True))
            if not calls[-1]:
                return 4, "bass_swap"
            return (2, "phrase_drop") if len(calls) % 2 else (4, "bass_swap")
        with patch("autodj.render._pick_technique", side_effect=alternating):
            plan = plan_transition(a, b, clip, clip, 0.0, 0.0)
        self.assertIn(False, calls, "必须检测到震荡并用长窗口重新规划")
        self.assertEqual((plan["fade"], plan["tech"]), (4, "bass_swap"))
        self.assertAlmostEqual(plan["a_fade_sec"] / plan["ratio"],
                               plan["fade"] * plan["b_bar"])

    def test_ramp_bars_rounding_ping_pong_converges_to_longer_ramp(self):
        """同一 fade 下若 ramp 小节数在相邻整数间乒乓（如 11↔12），必须锁定更长那一侧并验证稳定后收敛。"""
        curves = mk_curves(60)
        a = SimpleNamespace(name="A", grid=mk_grid(np.arange(61) * 3.0), curves=curves)
        b = SimpleNamespace(name="B", grid=mk_grid(np.arange(61) * 3.0), curves=curves)
        clip = _Clip(0.0, 180.0)
        seq = iter([11, 12, 11, 12, 11, 12])
        with patch("autodj.render._ramp_bars", side_effect=lambda _r: next(seq, 12)):
            plan = plan_transition(a, b, clip, clip, 0.0, 0.0)
        self.assertEqual(plan["bars"], 12)
        self.assertEqual(plan["fade"], 4)

    def test_after_window_starts_at_crossfade_end_not_one_ramp_later(self):
        sr = 100
        audio = np.ones((9000, 2), dtype=np.float32) * 0.1
        audio[3000:4000] = 0.2
        t = {"at": 20.0, "bars": 8, "a_bar": 3.0, "fade": 4,
             "b_bar": 2.5, "b_window": [5.0, 15.0], "ramp_start": 10.0}
        levels = measure_levels(audio, sr, t)
        self.assertEqual(levels["after_start"], 30.0)
        self.assertAlmostEqual(levels["jump"], 20.0 * np.log10(2), places=5)
        self.assertAlmostEqual(levels["pre_ramp"], -20.0, places=5)
        # 新 cue 以实际样本接缝为准,不受小节数/周期的舍入误差影响。
        t["crossfade_end"] = 30.01
        self.assertEqual(measure_levels(audio, sr, t)["after_start"], 30.01)

    def test_boundary_click_has_continuous_and_hard_step_controls(self):
        sr = 8000
        x = 0.1 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
        audio = np.repeat(x[:, None], 2, axis=1)
        self.assertFalse(boundary_click(audio, sr, 0.5)[0])
        audio[sr // 2:] += 0.5
        self.assertTrue(boundary_click(audio, sr, 0.5)[0])
        # 连续的高频强信号有正常大斜率,不能因绝对幅度被判咔哒。
        high = np.repeat((0.8 * np.sin(2 * np.pi * 3000 * np.arange(sr) / sr))[:, None], 2, axis=1)
        self.assertFalse(boundary_click(high, sr, 0.5)[0])

    def test_score_reports_actual_technique_counts(self):
        output = StringIO()
        with redirect_stdout(output):
            print_score([{"tech": "bass_swap"}, {"tech": "bass_swap"},
                         {"tech": "blend"}], [])
        self.assertIn("'bass_swap': 2", output.getvalue())
        self.assertIn("'blend': 1", output.getvalue())

    def test_render_records_actual_ramp_and_region_sample_positions(self):
        sr = 1000
        wave = np.repeat((0.1 * np.sin(2 * np.pi * 10 * np.arange(sr * 60) / sr))[:, None],
                         2, axis=1).astype(np.float32)
        tracks = [TrackAnalysis(name=name, audio=wave, sr=sr,
                                grid=mk_grid(np.arange(21) * 3.0), loudness=-20.0,
                                curves=mk_curves(20)) for name in ("A", "B")]
        plan = {"t_exit": 36.0, "ramp_at": 12.0, "a_bar": 3.0, "b_start": 0.0,
                "b_bar": 3.0, "bars": 8, "fade": 4, "ratio": 1.0,
                "bpm_from": 80.0, "bpm_to": 80.0, "tech": "blend", "a_fade_sec": 12.0}
        from autodj.clip import Clip
        with patch("autodj.render._normalize", side_effect=lambda audio, *args: audio):
            audio, trans = render(tracks, [0, 1], [Clip(0, 60, 20)] * 2,
                                  plans=[plan], stems=False)
        self.assertEqual(trans[0].ramp_start, 12.0)
        self.assertEqual(trans[0].at, 36.0)
        self.assertEqual(trans[0].crossfade_end, 48.0)
        self.assertEqual(len(audio), 96 * sr)


if __name__ == "__main__":
    unittest.main()
