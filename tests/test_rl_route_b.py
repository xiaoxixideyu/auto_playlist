"""路线 B：专业 DJ 自动换歌检测 + 24 维抗作弊音频特征 + 对抗判别器 + RL 策略闭环测试。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from autodj.clip import Clip
from autodj.rl.discriminator import TransitionDiscriminator, synthesize_hard_negative_clips
from autodj.rl.env import ACTION_SPACE, apply_action_and_plan, extract_pair_state
from autodj.rl.features import AUDIO_FEATURE_NAMES, extract_transition_audio_features
from autodj.rl.policy import TransitionRLPolicy
from autodj.rl.pro_extractor import parse_tracklist_timestamps
from test_live_engine import _synth_live_track


def _synth_20s_clip(sr: int = 44100, *, amp_after: float = 1.0, hole: bool = False) -> np.ndarray:
    n = 20 * sr
    t = np.arange(n, dtype=np.float32) / sr
    # 稳定 120 BPM 脉冲 + 低频 65Hz + 中频 440Hz
    beat = np.exp(-((t % 0.5) * 18.0))
    sig = (0.28 * beat * np.sin(2.0 * np.pi * 65.0 * t) + 0.14 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    if amp_after != 1.0:
        sig[n // 2:] *= amp_after
    if hole:
        sig[n // 2 - sr: n // 2 + sr] *= 0.08
    return np.column_stack([sig, sig * 0.96]).astype(np.float32)


class TestRouteBAdversarialRL(unittest.TestCase):
    def test_tracklist_timestamp_parser_extracts_valid_transitions(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mix.txt"
            p.write_text(
                "00:00 Intro Track\n"
                "02:15 Travis Scott - BUTTERFLY EFFECT\n"
                "02:20 Duplicate timestamp within 15s\n"
                "[05:40] Future - Mask Off\n"
                "1:03:10 Gunna - fukumean\n",
                encoding="utf-8",
            )
            ts = parse_tracklist_timestamps(p)
            self.assertEqual(ts, [135.0, 340.0, 3790.0])

    def test_24dim_audio_features_are_loudness_invariant_and_detect_degradation(self):
        sr = 44100
        clean = _synth_20s_clip(sr)
        # 整段放大 2.5 倍（+8 dB 全局母带差异）特征必须几乎完全不变（证明响度无关）
        louder = clean * 2.5
        f_clean = extract_transition_audio_features(clean, sr, use_clap=False, use_demucs=False)
        f_louder = extract_transition_audio_features(louder, sr, use_clap=False, use_demucs=False)
        self.assertEqual(tuple(f_clean.keys()), AUDIO_FEATURE_NAMES)
        for k in AUDIO_FEATURE_NAMES:
            self.assertAlmostEqual(f_clean[k], f_louder[k], places=3, msg=f"Feature {k} leaked global loudness!")

        # 人工劣化（+6dB 跳变 / 2 秒能量空洞）必须被显著检出
        jumped = _synth_20s_clip(sr, amp_after=2.0)
        holed = _synth_20s_clip(sr, hole=True)
        f_jump = extract_transition_audio_features(jumped, sr, use_clap=False, use_demucs=False)
        f_hole = extract_transition_audio_features(holed, sr, use_clap=False, use_demucs=False)
        self.assertGreater(f_jump["mix_rms_jump_db"], f_clean["mix_rms_jump_db"] + 4.5)
        self.assertLess(f_hole["mix_center_dip_db"], f_clean["mix_center_dip_db"] - 10.0)

    def test_discriminator_fit_save_reload_and_hard_negative_separation(self):
        sr = 44100
        rng = np.random.default_rng(123)
        pos_f, neg_f = [], []
        clean = _synth_20s_clip(sr)
        f0 = extract_transition_audio_features(clean, sr, use_clap=False, use_demucs=False)
        bads = [
            extract_transition_audio_features(bc, sr, use_clap=False, use_demucs=False)
            for _, bc in synthesize_hard_negative_clips(clean, sr)
        ]
        for _ in range(12):
            pos_f.append({k: float(v + rng.normal(0.0, 0.02)) for k, v in f0.items()})
        for i in range(12):
            base = bads[i % len(bads)]
            neg_f.append({k: float(v + rng.normal(0.0, 0.02)) for k, v in base.items()})

        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "disc.pt"
            disc = TransitionDiscriminator(model_path=mpath)
            meta = disc.fit(pos_f, neg_f, epochs=80, save=True)
            self.assertGreater(meta["cv_auc"], 0.90)
            self.assertTrue(mpath.is_file())

            reloaded = TransitionDiscriminator(model_path=mpath)
            self.assertTrue(reloaded.trained)
            p_clean = reloaded.score_features(f0)
            p_bad = reloaded.score_features(bads[0])
            self.assertGreater(p_clean, p_bad + 0.35)

    def test_rl_policy_learns_context_dependent_optimal_action_and_passes_gate(self):
        """上下文 RL 策略必须学会按曲对状态选出严格优于 baseline 的合法动作并通过验证门禁。"""
        rng = np.random.default_rng(7)
        N, K = 32, len(ACTION_SPACE)
        states = rng.normal(0.0, 1.0, size=(N, 12)).astype(np.float32)
        rewards = np.full((N, K), -0.5, dtype=np.float32)
        rewards[:, 0] = 0.0  # baseline reward = 0.0
        # 当 state[:, 0] > 0 时，Action 1 是最优 (+1.2)；当 state[:, 0] <= 0 时，Action 2 是最优 (+1.2)
        for i in range(N):
            if states[i, 0] > 0.0:
                rewards[i, 1] = 1.2
            else:
                rewards[i, 2] = 1.2

        with tempfile.TemporaryDirectory() as td:
            ppath = Path(td) / "policy.pt"
            pol = TransitionRLPolicy(model_path=ppath)
            meta = pol.fit_contextual_bandit(states, rewards, epochs=250, save=True)
            self.assertTrue(meta["gate_passed"])
            self.assertGreater(meta["val"]["gain"], 0.5)
            self.assertTrue(ppath.is_file())

            reloaded = TransitionRLPolicy(model_path=ppath)
            self.assertTrue(reloaded.validated_gate_passed)
            s_pos = np.zeros(12, dtype=np.float32); s_pos[0] = 1.5
            s_neg = np.zeros(12, dtype=np.float32); s_neg[0] = -1.5
            a_pos, _ = reloaded.select_action(s_pos, greedy=True)
            a_neg, _ = reloaded.select_action(s_neg, greedy=True)
            self.assertEqual(a_pos.id, 1)
            self.assertEqual(a_neg.id, 2)

    def test_rl_env_action_space_preserves_plan_invariants(self):
        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        ta = _synth_live_track("Track A", 80.0, emb, "MelodicTrap", dur=120.0)
        tb = _synth_live_track("Track B", 81.0, emb, "MelodicTrap", dur=120.0)
        ca, cb = Clip(0.0, 100.0, 33), Clip(0.0, 100.0, 33)
        s = extract_pair_state(ta, tb, ca, cb)
        self.assertEqual(s.shape, (12,))
        for act in ACTION_SPACE:
            p = apply_action_and_plan(act, ta, tb, ca, cb, 0.0, 0.0, 0.0, (0.0, 0.0), (0.0, 0.0))
            self.assertEqual(p["rl_action"], act.name)
            self.assertLess(p["ramp_at"], p["t_exit"])


if __name__ == "__main__":
    unittest.main()
