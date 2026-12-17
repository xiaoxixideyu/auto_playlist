"""本地 ASR 语义句界 + 5ms 波形精修与人工目录绝对优先权测试。"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from autodj.analyze.asr_phrases import refine_asr_segments
from autodj.phrases import asr_phrase_scope, complete_exit, complete_phrase, recording


class TestAsrPhrases(unittest.TestCase):
    def test_refines_both_post_silence_and_continuous_valley_phrases_and_rejects_hallucinations(self):
        """场景 A(静音后开口)与场景 B(连唱短气口)均精准对齐，幻觉/感叹词严格拒绝。"""
        sr = 44100
        dur = 12.0
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / sr
        voc = np.zeros(n, dtype=np.float32)

        def add_phrase(s: float, e: float, amp: float = 0.25):
            i0, i1 = int(s * sr), int(e * sr)
            st = t[i0:i1] - s
            env = np.minimum(1.0, st / 0.015) * np.minimum(1.0, (e - s - st) / 0.015)
            voc[i0:i1] += (amp * np.sin(2 * np.pi * 440.0 * st)
                           + 0.12 * np.sin(2 * np.pi * 880.0 * st)) * env

        # 句 1：长静音后 2.50s 开口 -> 5.00s 收尾（故意让 ASR 标早 1.2s 到 1.30s 测试场景 A）
        add_phrase(2.50, 5.00)
        # 句 2：连唱仅隔 120ms 低谷，在 5.12s 开口 -> 8.20s 收尾（测试场景 B + Melodic Trap 高 nsp 但高置信度唱腔）
        add_phrase(5.12, 8.20)
        # 连唱低谷处加一点轻微混响底噪，模拟真实分轨
        voc[int(5.00 * sr):int(5.12 * sr)] += 0.04 * np.sin(2 * np.pi * 300.0 * t[:int(0.12 * sr)])

        segs = [
            {"start": 1.30, "end": 5.02, "text": "I have these lucid dreams", "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 1.3},
            {"start": 5.10, "end": 8.22, "text": "You were my everything tonight", "no_speech_prob": 0.85, "avg_logprob": -0.48, "compression_ratio": 1.6},
            {"start": 8.50, "end": 9.50, "text": "Thank you for watching!", "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 1.3},
            {"start": 9.60, "end": 10.40, "text": "Yeah uh oh", "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 1.3},
            {"start": 10.50, "end": 11.40, "text": "Low confidence ghost line", "no_speech_prob": 0.82, "avg_logprob": -0.95, "compression_ratio": 1.3},
        ]
        res = refine_asr_segments(segs, np.column_stack([voc, voc]), sr, dur)
        starts, exits = res["starts"], res["exits"]
        self.assertEqual(len(starts), 2)
        self.assertTrue(all(complete_phrase(r) for r in starts))
        self.assertAlmostEqual(starts[0]["at"], 2.50, delta=0.04)
        self.assertAlmostEqual(starts[1]["at"], 5.12, delta=0.04)
        self.assertGreaterEqual(len(exits), 1)
        self.assertTrue(all(complete_exit(r) for r in exits))

    def test_manual_catalog_recording_is_never_overwritten_or_merged_with_asr(self):
        """已建档人工录音即使开启 asr_phrase_scope 也绝不调用 ASR 或混入自动条目。"""
        manual_row = {"starts": [{"at": 10.0, "end": 13.0, "lead": 0.1, "text": "Manual exact line.", "boundary": "sentence"}]}
        catalog = {"sample_rate": 44100, "recordings": {"known-sha": manual_row}}
        known = SimpleNamespace(sr=44100, pcm_sha256="known-sha", source_path=Path("known.wav"))
        unknown = SimpleNamespace(sr=44100, pcm_sha256="new-sha", source_path=Path("new.wav"))
        asr_row = {"starts": [{"at": 5.0, "end": 8.0, "lead": 0.08, "text": "Auto ASR line.", "boundary": "sentence"}]}

        with (patch("autodj.phrases._catalog", return_value=catalog),
              patch("autodj.analyze.asr_phrases.extract_track_asr_phrases", return_value=asr_row) as mock_asr,
              asr_phrase_scope(True)):
            # 已建档录音必须原样返回人工条目，零调用 ASR
            self.assertEqual(recording(known), manual_row)
            mock_asr.assert_not_called()
            # 全新未建档录音才触发 ASR
            self.assertEqual(recording(unknown), asr_row)
            mock_asr.assert_called_once_with(unknown)

        # 关闭 asr_phrase_scope 时，未建档录音仍严格返回空字典
        with patch("autodj.phrases._catalog", return_value=catalog), asr_phrase_scope(False):
            self.assertEqual(recording(unknown), {})


if __name__ == "__main__":
    unittest.main()
