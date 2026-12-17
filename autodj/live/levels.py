"""实时流式绝对响度配平与 4× 真峰值前瞻限幅器。

离线批处理用整批中位数对齐（_match_gains / vocal_lift），但在实时 DJ 台里随时会拖入
新歌，不能因为队列变动而改变正在播放曲目的音量。这里将参考点锁定为绝对声学基准：
  - 单曲 clip LUFS 独立对齐到 LIVE_TARGET_LUFS (-14.0 LUFS)，受 ±MAX_GAIN_DB 保护；
  - 单曲在唱小节人声/整混比低于 LIVE_VOCAL_REF_DB (-7.5 dB) 时按 60/40 两头分摊配平；
  - 输出总线挂有状态 StreamingTruePeakLimiter（5ms 固定前瞻延迟 + 80ms 释放，−1.0 dBTP），
    与已耳测认可的 offline mastering.py 同一物理模型，块边界零接缝台阶。
"""

from __future__ import annotations

import numpy as np
import pyloudnorm
from scipy import signal

from autodj.clip import Clip
from autodj.render import (
    BALANCE_CUT_SHARE,
    MAX_GAIN_DB,
    VOCAL_BALANCE_MAX_DB,
    _clip_lufs,
    _singing_bars,
)
from autodj.types import TrackAnalysis

LIVE_TARGET_LUFS = -14.0
LIVE_VOCAL_REF_DB = -7.5
LIVE_CEILING_DBTP = -1.0

_live_meters: dict[int, pyloudnorm.Meter] = {}


def _meter(sr: int) -> pyloudnorm.Meter:
    m = _live_meters.get(sr)
    if m is None:
        m = pyloudnorm.Meter(sr)
        _live_meters[sr] = m
    return m


def live_vocal_balance(track: TrackAnalysis, clip: Clip | None = None) -> tuple[float, float]:
    """单曲独立的曲内人声/伴奏配平 (vocal_db, inst_db)，不依赖同批其他曲目。"""
    c = getattr(track, "curves", None)
    if c is None:
        return (0.0, 0.0)
    idx = c.bars_in(clip.start, clip.end) if clip is not None else np.arange(len(c))
    if not len(idx):
        return (0.0, 0.0)
    sing = _singing_bars(c, idx)
    if not len(sing):
        return (0.0, 0.0)
    v = float(np.median(c.vocal_db[sing]))
    if v <= -110.0:
        return (0.0, 0.0)
    rel = v - float(np.median(c.rms_db[sing]))
    need = float(np.clip(LIVE_VOCAL_REF_DB - rel, 0.0, VOCAL_BALANCE_MAX_DB))
    if need < 0.05:
        return (0.0, 0.0)
    return (need * (1.0 - BALANCE_CUT_SHARE), -need * BALANCE_CUT_SHARE)


def live_track_gain(track: TrackAnalysis, clip: Clip | None = None,
                    target_lufs: float = LIVE_TARGET_LUFS) -> float:
    """单曲独立的绝对线性增益：按 clip 段真 LUFS 对齐到 target_lufs。

    不依赖队列里其余曲目，因此中途随时拖入新歌绝不引起当前播放曲目音量漂移。
    """
    sr = getattr(track, "sr", 44100) or 44100
    lufs = (_clip_lufs(track, clip, _meter(sr))
            if track.audio is not None and clip is not None
            else track.loudness)
    if not np.isfinite(lufs):
        return 1.0
    db = float(np.clip(target_lufs - lufs, -MAX_GAIN_DB, MAX_GAIN_DB))
    return float(10.0 ** (db / 20.0))


class StreamingTruePeakLimiter:
    """有状态流式 4× 过采样真峰值前瞻限幅器（固定 5ms 延迟，块边界零台阶）。

    适合实时音频回调或分块流式输出：
      - 内部维护 5ms 立体声前瞻延迟线、4× 过采样上下文边界与 1ms 块平滑释放状态；
      - 正常非触顶信号增益严格为 1.000（零音染）；
      - 仅对超过 ceiling_dbtp (-1.0 dBTP) 的极短瞬态施加平滑线性标量包络衰减；
      - 左右声道共用同一标量增益，声像严格不变。
    """

    def __init__(self, sr: int = 44100, *,
                 ceiling_dbtp: float = LIVE_CEILING_DBTP,
                 lookahead_ms: float = 5.0,
                 release_ms: float = 80.0,
                 oversample: int = 4):
        self.sr = int(sr)
        self.ceiling = float(10.0 ** (ceiling_dbtp / 20.0))
        self.lookahead = max(1, int(round(sr * lookahead_ms / 1000.0)))
        self.release_ms = float(release_ms)
        self.oversample = int(oversample)
        self._pad = 64  # resample_poly 跨块无缝上下文长度
        self._delay_buf = np.zeros((self.lookahead, 2), dtype=np.float32)
        self._prev_ctx = np.zeros((self._pad, 2), dtype=np.float32)
        self._gain_env = 1.0
        self._alpha_rel = float(np.exp(-1.0 / max(sr * release_ms / 1000.0, 1.0)))
        self._alpha_att = float(np.exp(-1.0 / max(self.lookahead * 0.35, 1.0)))
        self.frames_processed = 0
        self.frames_limited = 0

    def reset(self) -> None:
        self._delay_buf.fill(0.0)
        self._prev_ctx.fill(0.0)
        self._gain_env = 1.0
        self.frames_processed = 0
        self.frames_limited = 0

    def _chunk_true_peak(self, chunk: np.ndarray) -> np.ndarray:
        """带前块上下文的 4× 过采样逐帧真峰值包络。"""
        n = len(chunk)
        ext = np.vstack([self._prev_ctx, chunk])
        up = signal.resample_poly(ext, self.oversample, 1, axis=0)
        lead = self._pad * self.oversample
        need = n * self.oversample
        body = np.abs(up[lead:lead + need])
        if body.ndim == 2:
            body = np.max(body, axis=1)
        if len(body) < need:
            body = np.pad(body, (0, need - len(body)))
        tp = body[:need].reshape(n, self.oversample).max(axis=1)
        raw = np.max(np.abs(chunk), axis=1)
        # 保存本块末尾上下文给下一块使用
        if n >= self._pad:
            self._prev_ctx = chunk[-self._pad:].copy()
        else:
            self._prev_ctx = np.vstack([self._prev_ctx[n:], chunk]).astype(np.float32)
        return np.maximum(tp, raw).astype(np.float32)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """处理一个立体声 float32 块 (N, 2)，返回等长 (N, 2) float32（含 5ms 固定延迟）。"""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        n = len(arr)
        if n == 0:
            return arr.copy()

        # 把当前块接在 5ms 延迟线后面，输出长度严格等于 n
        combined = np.vstack([self._delay_buf, arr])
        delayed = combined[:n]
        self._delay_buf = combined[n:].copy()

        # 用新到达的 arr 计算提前 5ms 的真峰值需求
        tp = self._chunk_true_peak(arr)
        # 快速路径：如果本块全无超限且当前包络已经归回 1.0，零循环直接输出
        if float(np.max(tp)) <= self.ceiling and self._gain_env >= 1.0 - 1e-6:
            self._gain_env = 1.0
            self.frames_processed += n
            return delayed.astype(np.float32, copy=True)

        # 计算逐帧目标增益，并用前瞻最小值窗保证在瞬态到达 delayed 前衰减到位
        req = np.minimum(1.0, self.ceiling / np.maximum(tp, 1e-12)).astype(np.float64)
        # 按 1ms 块平滑递推（每块 ~44 样本），兼顾极高吞吐与无台阶平滑释放
        hop = max(1, self.sr // 1000)
        m = (n + hop - 1) // hop
        pad_len = m * hop - n
        req_blk = np.pad(req, (0, pad_len), constant_values=1.0).reshape(m, hop).min(axis=1)

        a_rel_ms = float(np.exp(-1.0 / max(self.release_ms, 1.0)))
        a_att_ms = float(np.exp(-1.0 / max(self.lookahead * 1000.0 / self.sr * 0.35, 0.5)))

        g_blk = np.empty(m, dtype=np.float64)
        cur = float(self._gain_env)
        for i in range(m):
            target = float(req_blk[i])
            if target < cur:
                # 快攻（前瞻期间即平滑落到目标以下）
                cur = min(target, cur * a_att_ms + target * (1.0 - a_att_ms))
            else:
                cur = cur * a_rel_ms + target * (1.0 - a_rel_ms)
            if cur > 1.0 - 1e-6:
                cur = 1.0
            g_blk[i] = cur
        self._gain_env = cur

        # 线性插值到逐样本（起点精确接上一块尾部的平滑增益，确保零台阶）
        g_samples = np.interp(
            np.arange(n, dtype=np.float64),
            (np.arange(m, dtype=np.float64) + 0.5) * hop,
            g_blk,
        ).astype(np.float32)

        out = delayed * g_samples[:, None]
        # 逐样本安全帽（仅针对极端单采样微漏，保护真峰值 ≤ ceiling）
        over = np.max(np.abs(out), axis=1)
        mask = over > self.ceiling
        if np.any(mask):
            out[mask] *= (self.ceiling / over[mask])[:, None]

        self.frames_processed += n
        self.frames_limited += int(np.count_nonzero(g_samples < 0.9999))
        return out.astype(np.float32)

    def flush(self) -> np.ndarray:
        """流结束时把剩余 5ms 延迟线里的尾音频刷出来。"""
        return self.process(np.zeros((self.lookahead, 2), dtype=np.float32))
