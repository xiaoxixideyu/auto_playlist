"""不变式的回归测试(纯 stdlib unittest,pytest 不需要装)。

AGENTS.md 里记了一堆「做下来才知道、重新发现的代价很高」的不变式和反例。
把它们固化成测试:改坏任何一个,这里先炸,不用等听感翻车。

    .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj.analyze.beats import BeatGrid
from autodj.analyze.curves import BarCurves
from autodj.blend import envelopes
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
    phrase_offset,
)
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
        fade, tech = _pick_technique(0.9, 0.9, ratio=1.0,
                                     a_drums_db=-15, b_drums_db=-15,
                                     a_mix_db=-14, b_mix_db=-13)
        self.assertEqual((fade, tech), (2, "phrase_drop"))

    def test_technique_falls_back_to_drum_bridge(self):
        fade, tech = _pick_technique(0.9, 0.9, ratio=1.0,
                                     a_drums_db=-40, b_drums_db=-15,
                                     a_mix_db=-14, b_mix_db=-13)
        self.assertEqual((fade, tech), (4, "drum_bridge"))

    def test_phrase_drop_requires_b_on_phrase(self):
        # phrase_drop 只有 2 小节 fade、B 从起点满功率 —— B 不在乐句头时它会把
        # 「跳轨」放大成一记硬砸。gain staging 之后「鼓都在 + 电平匹配」几乎恒真
        # (v43 有 21/34 处判成 phrase_drop),乐句条件是唯一能拦住它的判据。
        kw = dict(ratio=1.0, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13)
        self.assertEqual(_pick_technique(0.9, 0.9, b_on_phrase=True, **kw),
                         (2, "phrase_drop"))
        self.assertEqual(_pick_technique(0.9, 0.9, b_on_phrase=False, **kw),
                         (4, "drum_bridge"))

    def test_phrase_drop_caps_at_max_seconds(self):
        # 跨过八度关系时 B 的小节很长,2 小节 phrase_drop 会变成 8 秒长窗,
        # 不再是「B 砸进来」而是「B 满功率塞进 A 的短尾巴」—— v44 22:13 的
        # 6.9dB 跳变就是这个结构条件。超过时间门限就退到 drum_bridge。
        kw = dict(ratio=1.0, a_pct=0.9, b_pct=0.9, a_drums_db=-15, b_drums_db=-15,
                  a_mix_db=-14, b_mix_db=-13, b_on_phrase=True)
        self.assertEqual(_pick_technique(b_bar=2.5, **kw), (2, "phrase_drop"))
        self.assertEqual(_pick_technique(b_bar=PHRASE_DROP_MAX_SEC / 2.0, **kw),
                         (2, "phrase_drop"))
        self.assertEqual(_pick_technique(b_bar=PHRASE_DROP_MAX_SEC / 2.0 + 0.1, **kw),
                         (4, "drum_bridge"))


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


if __name__ == "__main__":
    unittest.main()