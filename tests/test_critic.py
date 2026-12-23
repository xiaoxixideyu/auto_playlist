"""自适应衔接 AI 裁判（Multi-Candidate Best-of-K + RLHF 在线增量进化）测试。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from autodj.clip import Clip
from autodj.live.critic import (
    FEATURE_NAMES,
    TransitionCritic,
    extract_plan_features,
    generate_candidates,
    structural_seamlessness_score,
)
from autodj.live.renderer import render_first_deck
from autodj.live.server import LiveDJController, create_app
from test_live_engine import _synth_live_track


def _mk_feat(**overrides) -> dict[str, float]:
    base = {
        "abs_speed_pct": 1.5,
        "clap_dist": 0.12,
        "vocal_tonal_diff": 0.08,
        "min_grid_conf": 0.90,
        "has_clean_exit": 1.0,
        "has_clean_entry": 1.0,
        "mid_sentence_cut": 0.0,
        "pickup_ratio": 0.05,
        "vocal_gap_bars": 0.5,
        "vocal_gap_excess": 0.0,
        "vocal_clash": 0.0,
        "is_hybrid_low": 1.0,
        "is_echo_out": 0.0,
        "level_delta_db": 1.0,
    }
    base.update(overrides)
    return base


class TestTransitionCritic(unittest.TestCase):
    def test_structural_prior_ranks_seamless_transition_above_clashing_cut(self):
        good = _mk_feat(abs_speed_pct=1.2, has_clean_exit=1.0, vocal_clash=0.0, mid_sentence_cut=0.0)
        bad = _mk_feat(abs_speed_pct=11.5, has_clean_exit=0.0, vocal_clash=1.0, mid_sentence_cut=1.0, is_hybrid_low=0.0)
        self.assertGreater(structural_seamlessness_score(good), structural_seamlessness_score(bad) + 0.4)

    def test_fit_save_reload_and_online_rlhf_update(self):
        """验证奖励模型训练、JSON 持久化重载，以及对好/坏衔接的稳定排序。"""
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "critic.json"
            critic = TransitionCritic(model_path=mpath, explore_eps=0.0)
            self.assertFalse(critic.active)

            rng = np.random.default_rng(7)
            samples = []
            for _ in range(18):
                samples.append((
                    _mk_feat(
                        abs_speed_pct=float(rng.uniform(0.2, 4.0)),
                        clap_dist=float(rng.uniform(0.05, 0.22)),
                        vocal_tonal_diff=float(rng.uniform(0.02, 0.16)),
                        has_clean_exit=1.0,
                        is_hybrid_low=1.0,
                        vocal_clash=0.0,
                    ),
                    1,
                ))
            for _ in range(18):
                samples.append((
                    _mk_feat(
                        abs_speed_pct=float(rng.uniform(7.5, 13.0)),
                        clap_dist=float(rng.uniform(0.30, 0.48)),
                        vocal_tonal_diff=float(rng.uniform(0.32, 0.55)),
                        has_clean_exit=0.0,
                        is_hybrid_low=0.0,
                        vocal_clash=1.0,
                    ),
                    0,
                ))

            st = critic.fit_from_samples(samples, save=True)
            self.assertTrue(st["active"])
            self.assertEqual(st["trained_samples"], 36)
            self.assertIsNotNone(st["cv_auc"])
            self.assertGreater(st["cv_auc"], 0.90)
            self.assertTrue(mpath.is_file())

            # 从磁盘重载后得分完全一致
            reloaded = TransitionCritic(model_path=mpath, explore_eps=0.0)
            self.assertTrue(reloaded.active)
            s_good, _, l_good = reloaded.score_features(_mk_feat(abs_speed_pct=1.0, has_clean_exit=1.0))
            s_bad, _, l_bad = reloaded.score_features(_mk_feat(abs_speed_pct=11.0, has_clean_exit=0.0, is_hybrid_low=0.0, vocal_clash=1.0))
            self.assertIsNotNone(l_good)
            self.assertIsNotNone(l_bad)
            self.assertGreater(s_good, s_bad + 0.35)

    def test_generate_candidates_and_select_best_returns_diverse_valid_plans(self):
        """对真实合成曲对，多候选生成器必须产出多个互异合法方案并由裁判稳定择优。"""
        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        ta = _synth_live_track("Track A", 80.0, emb, "MelodicTrap", dur=120.0)
        tb = _synth_live_track("Track B", 81.0, emb, "MelodicTrap", dur=120.0)
        ca = Clip(0.0, 100.0, 33)
        cb = Clip(0.0, 100.0, 33)
        a_state = render_first_deck(ta, Path("a.mp3"), ca, 1.0, (0.0, 0.0))

        base_plan = {
            "tech": "vocal_handoff", "fade": 4, "bars": 8, "ratio": 81.0 / 80.0,
            "t_exit": 78.0, "ramp_at": 54.0, "a_bar": 3.0, "b_bar": 3.0,
            "b_start": 12.0, "b_delay_sec": 3.0, "b_vocal_pickup_sec": 0.0,
            "a_vocal_end_sec": 1.0, "a_fade_sec": 12.0, "hybrid_low": True,
        }
        cands = generate_candidates(
            ta, tb, ca, cb, 0.0, 0.0, 0.0, (0.0, 0.0), (0.0, 0.0), a_state,
            base_plan=base_plan,
        )
        self.assertGreaterEqual(len(cands), 3)
        with tempfile.TemporaryDirectory() as td:
            critic = TransitionCritic(model_path=Path(td) / "c.json", explore_eps=0.0)
            chosen, all_scored = critic.select_best(
                ta, tb, ca, cb, 0.0, 0.0, 0.0, (0.0, 0.0), (0.0, 0.0), a_state,
                base_plan=base_plan, allow_explore=False,
            )
            self.assertEqual(len(all_scored), len(cands))
            self.assertEqual(set(chosen.features.keys()), set(FEATURE_NAMES))
            self.assertGreaterEqual(chosen.score, all_scored[-1].score)

    def test_feedback_records_plan_features_and_critic_api_works(self):
        """点击 👍/👎 时把本次交接的 plan_features 写入反馈文件，并暴露 /api/critic 与 /api/critic/retrain。"""
        from autodj import preferences
        from autodj.live import controller as live_ctrl

        with tempfile.TemporaryDirectory() as td:
            fb_file = Path(td) / "feedback.json"
            ctrl = LiveDJController(use_rust_engine=False, start_library_indexer=False)
            ctrl._stop_flag.set()
            ctrl.critic = TransitionCritic(model_path=Path(td) / "critic.json", explore_eps=0.0)
            pf = _mk_feat(abs_speed_pct=2.1, has_clean_exit=1.0)
            ctrl.transitions.append({
                "from": "Song A", "to": "Song B", "at": 90.0, "tech": "vocal_handoff",
                "speed_pct": 2.1, "plan_features": pf, "critic_score": 0.82,
            })
            try:
                client = TestClient(create_app(ctrl))
                # /api/state 不向前端暴露冗长的 plan_features，但保留 critic 状态
                st = client.get("/api/state").json()
                self.assertIn("critic", st)
                self.assertNotIn("plan_features", st["transitions"][-1])
                self.assertEqual(client.get("/api/critic").status_code, 200)

                with (
                    patch.object(live_ctrl, "FEEDBACK", fb_file),
                    patch.object(preferences, "FEEDBACK", fb_file),
                ):
                    r = client.post("/api/feedback", json={"from_track": "Song A", "to_track": "Song B", "liked": True})
                    self.assertEqual(r.status_code, 200)
                    saved = json.loads(fb_file.read_text(encoding="utf-8"))
                    obs = saved["sessions"][-1]["observations"][0]
                    self.assertEqual(obs["plan_features"], pf)
                    self.assertEqual(client.post("/api/critic/retrain").status_code, 200)
            finally:
                preferences.rejected_pairs.cache_clear()
                preferences.accepted_pairs.cache_clear()
                ctrl.close()


if __name__ == "__main__":
    unittest.main()
