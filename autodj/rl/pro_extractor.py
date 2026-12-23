"""专业人类 DJ Mix 自动换歌窗口定位与样本提取器（支持纯无标注长音频或附带时间戳清单）。

工作方式：
  - 若同目录下存在同名 `.txt`（含 `02:15` / `1:04:30` 时间戳）或 `.cue.json`，直接读取真实换歌点；
  - 否则对整场 30~120 分钟无标注音频运行批量 CLAP 语义突变检测（M4 MPS 上每小时音频约 15 秒）：
      1. 每 3 秒切一个 6 秒窗批量提取 512 维 L2 归一 CLAP 向量；
      2. 计算左右各 15 秒窗口均值的余弦距离（Checkerboard Novelty 曲线）；
      3. 过滤静音断层与说话插播，取局部显著峰值（间隔 ≥ 45 秒）作为真实换歌中心点；
  - 围绕每个换歌中心切出 20 秒立体声片段（`[t - 10s, t + 10s]`），提取 24 维抗作弊特征并缓存。
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy import signal

from autodj import io
from autodj.analyze.genre import _load_clap
from autodj.analyze.gpu_lock import GPU_LOCK
from autodj.rl.features import CLIP_SEC, extract_transition_audio_features

_TS_RE = re.compile(r"(?:^|\s|\(|\[)(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\s|\)|\]|-|$)")


def parse_tracklist_timestamps(txt_path: Path) -> list[float]:
    """从 YouTube / SoundCloud / Mixcloud 常见曲目时间表 `.txt` 提取换歌秒数（自动跳过 00:00 开场）。"""
    out: list[float] = []
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _TS_RE.search(line)
        if not m:
            continue
        h = int(m.group(1) or 0)
        mn = int(m.group(2))
        sc = int(m.group(3))
        if mn >= 60 or sc >= 60:
            continue
        sec = float(h * 3600 + mn * 60 + sc)
        if sec >= 25.0:
            out.append(sec)
    out = sorted(set(out))
    # 合并 15 秒内的重复时间戳
    dedup: list[float] = []
    for t in out:
        if not dedup or t - dedup[-1] >= 15.0:
            dedup.append(t)
    return dedup


def detect_transitions_clap(
    audio: np.ndarray,
    sr: int = 44100,
    *,
    win_sec: float = 6.0,
    hop_sec: float = 3.0,
    half_context_sec: float = 15.0,
    min_gap_sec: float = 45.0,
    min_novelty: float = 0.14,
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """从无标注长混音音频中用批量 CLAP 棋盘突变曲线自动检测真实换歌时刻。"""
    import torch

    mono = audio.mean(axis=1).astype(np.float32) if audio.ndim == 2 else audio.astype(np.float32)
    dur = len(mono) / max(sr, 1)
    if dur < 60.0:
        return []

    # 一次性升采样到 48kHz 供 CLAP 切片，避免逐窗重复 resample_poly
    if sr == 44100:
        m48 = signal.resample_poly(mono, 160, 147).astype(np.float32)
        sr48 = 48000
    elif sr != 48000:
        from math import gcd
        g = gcd(sr, 48000)
        m48 = signal.resample_poly(mono, 48000 // g, sr // g).astype(np.float32)
        sr48 = 48000
    else:
        m48 = mono
        sr48 = 48000

    w_len = int(round(win_sec * sr48))
    h_len = int(round(hop_sec * sr48))
    centers: list[float] = []
    chunks: list[np.ndarray] = []
    rms_vals: list[float] = []

    for s0 in range(0, len(m48) - w_len + 1, h_len):
        seg = m48[s0: s0 + w_len]
        centers.append((s0 + 0.5 * w_len) / sr48)
        chunks.append(seg)
        rms_vals.append(float(np.sqrt(np.mean(seg * seg) + 1e-12)))

    if len(chunks) < 12:
        return []

    embs_list: list[np.ndarray] = []
    with GPU_LOCK:
        processor, model, device, _, _ = _load_clap()
        with torch.no_grad():
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i: i + batch_size]
                ainp = processor(audio=batch, sampling_rate=sr48, return_tensors="pt", padding=True).to(device)
                e = model.get_audio_features(**ainp)
                if not isinstance(e, torch.Tensor):
                    e = e.pooler_output
                e = e / e.norm(dim=-1, keepdim=True)
                embs_list.append(e.cpu().numpy().astype(np.float32))

    E = np.vstack(embs_list)  # (T, 512)
    T = len(E)
    ctx_steps = max(2, int(round(half_context_sec / hop_sec)))
    novelty = np.zeros(T, dtype=np.float64)
    rms_arr = np.asarray(rms_vals, dtype=np.float64)
    rms_med = float(np.median(rms_arr))

    for t in range(ctx_steps, T - ctx_steps):
        left = E[t - ctx_steps: t].mean(axis=0)
        right = E[t: t + ctx_steps].mean(axis=0)
        nl = float(np.linalg.norm(left))
        nr = float(np.linalg.norm(right))
        if nl > 1e-8 and nr > 1e-8:
            novelty[t] = float(np.clip(1.0 - float(np.dot(left, right)) / (nl * nr), 0.0, 2.0))

    # 轻度平滑后找局部峰
    if T >= 5:
        novelty_s = np.convolve(novelty, [0.2, 0.6, 0.2], mode="same")
    else:
        novelty_s = novelty

    valid_nov = novelty_s[ctx_steps: T - ctx_steps]
    med_n = float(np.median(valid_nov))
    mad_n = float(np.median(np.abs(valid_nov - med_n))) * 1.4826
    height_thr = max(min_novelty, med_n + 1.15 * max(mad_n, 0.02))
    prom_thr = max(0.035, 0.85 * max(mad_n, 0.02))
    min_dist = max(3, int(round(min_gap_sec / hop_sec)))

    peaks, props = signal.find_peaks(novelty_s, distance=min_dist, height=height_thr, prominence=prom_thr)
    results: list[dict[str, float]] = []
    for pk in peaks:
        t_sec = float(centers[pk])
        if t_sec < 20.0 or t_sec > dur - 20.0:
            continue
        # 过滤静音/死寂段（不是连续混音）
        local_rms = float(np.min(rms_arr[max(0, pk - 1): min(T, pk + 2)]))
        if local_rms < rms_med * 0.12:
            continue
        results.append({
            "at_sec": round(t_sec, 2),
            "novelty": round(float(novelty_s[pk]), 4),
        })
    return results


def _timestamps_from_info_json(info_path: Path) -> list[float]:
    try:
        meta = json.loads(info_path.read_text(encoding="utf-8"))
        chapters = meta.get("chapters") or []
        ts = [
            float(ch["start_time"])
            for ch in chapters
            if isinstance(ch, dict) and ch.get("start_time") is not None and float(ch["start_time"]) >= 25.0
        ]
        if ts:
            dedup: list[float] = []
            for t in sorted(set(ts)):
                if not dedup or t - dedup[-1] >= 15.0:
                    dedup.append(t)
            return dedup
    except Exception:
        pass
    return []


def extract_pro_mix_samples(
    mix_path: Path,
    *,
    sr: int = 44100,
    max_samples: int = 80,
    use_clap: bool = True,
    use_demucs: bool = True,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """从单场专业 DJ Mix 音频中提取全部换歌窗口的 24 维抗作弊特征样本（带磁盘缓存）。"""
    cdir = cache_dir or (Path(".cache") / "pro_mix_features")
    st = mix_path.stat()
    cache_key = f"{mix_path.stem}_s{st.st_size}_m{st.st_mtime_ns}_c{int(use_clap)}_d{int(use_demucs)}.json"
    cache_file = cdir / cache_key
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, list) and cached:
                return cached[:max_samples]
        except Exception:
            pass

    audio = io.load_audio(mix_path, sr)
    dur = len(audio) / sr

    # 优先读取同目录时间戳 sidecar（.info.json YouTube chapters / .txt / .cue.json）
    info_sidecar = mix_path.with_suffix(".info.json")
    txt_sidecar = mix_path.with_suffix(".txt")
    cue_sidecar = mix_path.with_suffix(".cue.json")
    timestamps: list[float] = []
    source_kind = "clap_auto"

    if info_sidecar.is_file():
        timestamps = _timestamps_from_info_json(info_sidecar)
        if timestamps:
            source_kind = "youtube_chapters"
    if not timestamps and txt_sidecar.is_file():
        timestamps = parse_tracklist_timestamps(txt_sidecar)
        if timestamps:
            source_kind = "tracklist_txt"
    if not timestamps and cue_sidecar.is_file():
        try:
            cue = json.loads(cue_sidecar.read_text(encoding="utf-8"))
            timestamps = [float(t["at"]) for t in cue.get("transitions", []) if t.get("at")]
            if timestamps:
                source_kind = "cue_json"
        except Exception:
            timestamps = []

    if not timestamps:
        detected = detect_transitions_clap(audio, sr)
        timestamps = [d["at_sec"] for d in detected]

    half_n = int(round(0.5 * CLIP_SEC * sr))
    samples: list[dict[str, Any]] = []
    for t_sec in timestamps[:max_samples]:
        if t_sec < 10.5 or t_sec > dur - 10.5:
            continue
        center = int(round(t_sec * sr))
        clip = audio[center - half_n: center + half_n]
        if len(clip) < int(round(16.0 * sr)):
            continue
        try:
            feat = extract_transition_audio_features(
                clip, sr, use_clap=use_clap, use_demucs=use_demucs,
            )
        except Exception:
            continue
        samples.append({
            "mix_file": mix_path.name,
            "at_sec": round(t_sec, 2),
            "detector": source_kind,
            "features": feat,
        })

    if samples:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(cache_file)
        except Exception:
            pass
    return samples
