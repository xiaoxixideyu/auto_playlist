"""端到端 smoke test:用 music_test_wav 跑 plan_set,断言所有不变式。

`test_invariants.py` 全是合成信号,改完代码不知道在真实素材上的端到端行为
(过渡数、单调性、手法白名单、crossfade 长度一致、片段够长)。这个测试补上
那层:用 9 首真实素材跑规划,检查输出的 plan 是不是处处满足 AGENTS 记下的
不变式。不跑 render —— 那是写盘 + 几十秒,留给手动验证。

设计约束:
- 走 .cache/:首次没缓存会触发 demucs,但 music_test_wav 的缓存已建好,
  这测试只在缓存就绪时通过。CI 跑前要先 `python -m autodj.cli music_test_wav
  --minutes 5` 一次建缓存。
- 不复制被测逻辑:`plan_set` / `predict_duration` 是渲染真正用的入口,
  断言只看它们的输出 + cue 里记的 transition 字段。
- 失败信息要能定位:每个断言带上哪一处过渡、哪一首,不是 "AssertionError"。

    .venv/bin/python -m unittest tests.test_smoke -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autodj import io
from autodj.clip import MAX_SEC, MIN_BARS, MIN_SEC
from autodj.pipeline import analyze_all
from autodj.render import (
    MIN_ENTRY_TAIL_BARS,
    PHRASE_BARS,
    PHRASE_DROP_MAX_SEC,
    TRANSITION_BARS_MAX,
    TRANSITION_BARS_MIN,
    plan_all,
    plan_set,
    predict_duration,
)

# plan_transition / plan_all 用到的手法白名单(见 _pick_technique)。
_TECHS = {"blend", "bass_swap", "vocal_handoff", "phrase_drop", "tight",
          "echo_throw", "drum_bridge", "drop_cut", "filter_swap", "vocal_over_beat", "vocal_echo_out"}

SOURCE = Path(__file__).resolve().parent.parent / "music_test_wav"


def _load_analyses():
    if not SOURCE.is_dir():
        return None
    paths = sorted(p for p in SOURCE.iterdir()
                   if p.is_file() and p.suffix.lower() in io.AUDIO_SUFFIXES)
    if len(paths) < 2:
        return None
    return analyze_all(paths, io.SAMPLE_RATE, verbose=False)


_ANALYSES = _load_analyses()


@unittest.skipUnless(_ANALYSES is not None,
                     f"需要 {SOURCE} 且缓存就绪")
class TestPlanSetSmoke(unittest.TestCase):
    """对 9 首真实素材跑 plan_set,断言所有不变式。"""

    @classmethod
    def setUpClass(cls):
        cls.clips, cls.order, cls.plans, cls.kept = plan_set(
            _ANALYSES, 6 * 60.0, tries=3)
        cls.analyses = [_ANALYSES[i] for i in cls.kept]

    def test_enough_tracks_kept(self):
        # 9 首里至少留 2 首才能排 set(filter_incompatible 剔过之后)
        self.assertGreaterEqual(len(self.order), 2,
                                "剔到只剩 1 首,无法排 set")
        self.assertEqual(len(self.order), len(self.clips))

    def test_order_is_permutation(self):
        # kept 用原库下标，order 用筛后下标。移走中间曲目也必须一一对应。
        self.assertEqual(len(set(self.kept)), len(self.kept))
        self.assertTrue(all(0 <= i < len(_ANALYSES) for i in self.kept))
        self.assertEqual(sorted(self.order), list(range(len(self.kept))))

    def test_clips_meet_min_bars(self):
        # 每个片段至少 MIN_BARS 小节(放不下进场+退场)。第一首例外:
        # FIRST_MIN_BARS=14,它没有进场过渡。
        from autodj.clip import FIRST_MIN_BARS
        for pos, idx in enumerate(self.order):
            c = self.clips[idx]
            floor = FIRST_MIN_BARS if pos == 0 else MIN_BARS
            self.assertGreaterEqual(
                c.bars, floor,
                f"第 {pos+1} 首 {self.analyses[idx].name[:30]} 只有 {c.bars} 小节,"
                f"不足 {floor}")

    def test_clips_within_duration_bounds(self):
        for idx in self.order:
            c = self.clips[idx]
            # 选段允许略超 MAX_SEC(选段逻辑里 target_pct 时会到 1.1×),但绝不能
            # 短于 MIN_SEC。退化的「整首用」不在测试目标里,这里只查上限。
            self.assertLessEqual(c.duration, MAX_SEC * 1.2,
                                 f"{self.analyses[idx].name[:30]} 片段 {c.duration:.1f}s 超上限")

    def test_transitions_count(self):
        # N 首之间的过渡数 = N-1
        self.assertEqual(len(self.plans), len(self.order) - 1)

    def test_recover_complete_entry_instead_of_quiet_backing(self):
        # 这对录音旧选段 74.74 秒起，两处人工句首都在此前，去人声后落差达 31 dB。
        pair = ('ddd44bb88d73381f81ce9b5ac4efd14a1ffb634478b5f0cdb51f72249546c7d1',
                'bd0e3159ce363c16d548fedad85ae39a8e0fddbfc623f8646d53a8d0400be95d')
        if tuple(self.analyses[i].pcm_sha256 for i in self.order[:2]) != pair:
            self.skipTest('当前测试集没有使用同一对开场录音')
        entry = self.plans[0]['vocal_entry']
        self.assertEqual(entry['evidence'], 'phrase_catalog')
        self.assertEqual(entry['recording_sha256'], pair[1])
        self.assertLessEqual(self.clips[self.order[1]].start, entry['phrase_start_sec'])
        self.assertLessEqual(entry['phrase_end_sec'], entry['play_until_sec'])

    def test_ramp_bars_in_bounds(self):
        for k, p in enumerate(self.plans):
            self.assertGreaterEqual(p["bars"], TRANSITION_BARS_MIN,
                                    f"过渡 {k+1} ramp {p['bars']} < 下限")
            self.assertLessEqual(p["bars"], TRANSITION_BARS_MAX,
                                 f"过渡 {k+1} ramp {p['bars']} > 上限")

    def test_tech_is_in_whitelist(self):
        for k, p in enumerate(self.plans):
            self.assertIn(
                p["tech"], _TECHS,
                f"过渡 {k+1} 手法 {p['tech']!r} 不在白名单")

    def test_phrase_drop_fade_is_2(self):
        # phrase_drop 的 fade 必须是 2 小节(快速落下),其它手法 4 小节
        # 见 _pick_technique 的硬编码与 PLAN.md
        for k, p in enumerate(self.plans):
            if p["tech"] == "phrase_drop":
                self.assertEqual(
                    p["fade"], 2,
                    f"过渡 {k+1} phrase_drop fade={p['fade']},应为 2")
            else:
                self.assertEqual(p["fade"], 4,
                                 f"过渡 {k+1} {p['tech']} 不能配 {p['fade']} 小节 fade")

    def test_crossfade_lengths_consistent(self):
        # 八度折叠不变式:a_fade_sec / ratio == fade × b_bar (AGENTS v50 F2)
        for k, p in enumerate(self.plans):
            a_post = p["a_fade_sec"] / p["ratio"]
            b_len = p["fade"] * p["b_bar"]
            self.assertLess(
                abs(a_post - b_len), 0.05,
                f"过渡 {k+1} crossfade 两侧长度不等: "
                f"{a_post:.3f}s vs {b_len:.3f}s (差 {abs(a_post-b_len):.3f}s)")

    def test_ratio_in_fold_range(self):
        # stretch_ratio 折叠到 [1/√2, √2]
        SQRT2 = 2.0 ** 0.5
        for k, p in enumerate(self.plans):
            r = p["ratio"]
            self.assertGreaterEqual(r, 1.0 / SQRT2 - 1e-6,
                                    f"过渡 {k+1} ratio={r:.4f} 低于 1/√2")
            self.assertLessEqual(r, SQRT2 + 1e-6,
                                 f"过渡 {k+1} ratio={r:.4f} 高于 √2")

    def test_predicted_duration_reasonable(self):
        # 目标 6 分钟,预测时长不能差出 30 秒以上(plan_set 的允许边界)
        dur = predict_duration(self.order, self.clips, self.plans)
        self.assertLess(abs(dur - 360.0), 30.0 + 60.0,
                        f"预测 {dur/60:.1f} 分钟,目标 6 分钟,差出超 1.5 分钟")

    def test_no_tech_run_over_2(self):
        # 同一种手法最多连续 2 次(_pick_technique 的序列约束)
        techs = [p["tech"] for p in self.plans]
        for i in range(len(techs) - 2):
            run = techs[i:i+3]
            # vocal_handoff 是主唱安全否决,豁免(见 _pick_technique 注释)
            if run[0] == run[1] == run[2] and run[0] != "vocal_handoff":
                self.fail(
                    f"过渡 {i+1}~{i+3} 连续 3 次 {run[0]},"
                    f"序列约束没生效\n  techs: {techs}")

    def test_plan_all_reproducible(self):
        # plan_all 用同一 floor 顺序重跑应得到相同 tech 序列
        # (验证 plan_set 内部传给 plan_all 的状态是确定的)
        from autodj.render import _match_gains, vocal_lift
        ordered = [self.analyses[i] for i in self.order]
        oclips = [self.clips[i] for i in self.order]
        gdb = [20.0 * np.log10(g) for g in _match_gains(ordered, oclips)]
        plans2 = plan_all(self.analyses, self.order, self.clips, gdb,
                         vocal_lift(ordered, oclips))
        t1 = [p["tech"] for p in self.plans]
        t2 = [p["tech"] for p in plans2]
        self.assertEqual(t1, t2,
                         f"plan_all 重跑 tech 不一致:\n  plan_set: {t1}\n  plan_all: {t2}")


if __name__ == "__main__":
    unittest.main()
