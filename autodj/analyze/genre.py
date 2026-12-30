"""基于预训练音乐语义模型 (LAION-CLAP) 与人声分轨旋律度的曲风识别与相容性度量。

解决原有 9 维鼓型/伴奏特征在同制作人、同 BPM 下的盲区（如 Metro Boomin 制作的
R&B 情歌 Creepin' 与硬核暗黑 Trap Ric Flair Drip 拥有几乎相同的 808 鼓底，
但人耳 0.5 秒就能听出曲风完全不搭）。

设计原则：
  1. 提取 512 维 L2 归一 CLAP 音乐语义向量 + 8 维零样本子流派标签 + 人声谐波旋律度；
  2. 结果按音频内容与算法版本永久缓存到 `.cache/`，二次规划读取 <1ms；
  3. 仅在具备真实 `source_path` 时运行，合成测试对象优雅返回 None，不拖慢测试套件。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal

from autodj.performance import measure
from autodj import cache
from autodj.analyze.gpu_lock import GPU_LOCK
from autodj.analyze.stems import STEM_VERSION, slice_stems

GENRE_VERSION = 1
MODEL_ID = "laion/larger_clap_music_and_speech"

# 在 3 套共 63 首真实歌曲上标定的速度-曲风联合孤岛门槛：
#   全部 61 首同速有曲风相容同伴的歌 <= 0.350；
#   全部 2 首用户明确否决的孤岛歌：TINTS = 0.442，Creepin' = 0.529。
GENRE_ISOLATION_THRESHOLD = 0.42

GENRE_PROMPTS = (
    ("R&B-Slow", "smooth slow contemporary R&B love song with emotional singing and warm synths"),
    ("MelodicTrap", "melodic trap hip-hop with autotune singing and moody atmospheric synths"),
    ("HardTrap", "dark hard aggressive Atlanta trap rap with heavy 808 bass and dry rapping"),
    ("BounceRap", "energetic west coast bounce hyphy hip-hop rap with bouncy drums"),
    ("Funk/Disco", "upbeat funky disco groovy soul dance music with live bass and upbeat rhythm"),
    ("ClubHouse", "deep house club electronic dance music with four-on-the-floor kick"),
    ("ChillTrop", "chill laid-back tropical house R&B summer sunset vibe"),
    ("Drill", "NY drill dark sliding 808 aggressive rap"),
)

_MEM_CACHE: dict[tuple[str, str], dict] = {}


@lru_cache(maxsize=1)
def _load_clap():
    with GPU_LOCK:
        import torch
        from transformers import ClapModel, ClapProcessor

        processor = ClapProcessor.from_pretrained(MODEL_ID)
        model = ClapModel.from_pretrained(MODEL_ID)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.to(device).eval()

        prompts = [p for _, p in GENRE_PROMPTS]
        with torch.no_grad():
            tinp = processor(text=prompts, return_tensors="pt", padding=True).to(device)
            t_emb = model.get_text_features(**tinp)
            if not isinstance(t_emb, torch.Tensor):
                t_emb = t_emb.pooler_output
            t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
            scale = float(model.logit_scale_a.exp().item())
        return processor, model, device, t_emb, scale


def _compute_genre_profile(path, audio: np.ndarray, sr: int) -> dict | None:
    import librosa
    import torch

    mono = audio.mean(axis=1).astype(np.float32) if audio.ndim == 2 else audio.astype(np.float32)
    dur = len(mono) / sr
    if dur < 12.0 or float(np.sqrt(np.mean(mono * mono))) < 1e-5:
        return None

    # 均匀取前、中、后三个 10 秒代表窗，升采样至 CLAP 要求的 48kHz
    chunks = []
    for frac in (0.25, 0.50, 0.75):
        s = int(max(0.0, frac * dur - 5.0) * sr)
        seg = mono[s:s + 10 * sr]
        if len(seg) >= 4 * sr:
            if sr == 44100:
                seg48 = signal.resample_poly(seg, 160, 147).astype(np.float32)
            elif sr != 48000:
                from math import gcd
                g = gcd(sr, 48000)
                seg48 = signal.resample_poly(seg, 48000 // g, sr // g).astype(np.float32)
            else:
                seg48 = seg
            chunks.append(seg48)
    if not chunks:
        return None

    processor, model, device, t_emb, scale = _load_clap()
    with torch.no_grad():
        ainp = processor(audio=chunks, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
        a_emb = model.get_audio_features(**ainp)
        if not isinstance(a_emb, torch.Tensor):
            a_emb = a_emb.pooler_output
        a_emb = a_emb / a_emb.norm(dim=-1, keepdim=True)
        mean_emb = a_emb.mean(dim=0, keepdim=True)
        mean_emb = mean_emb / mean_emb.norm(dim=-1, keepdim=True)
        logits = (mean_emb @ t_emb.T) * scale
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    emb = mean_emb[0].cpu().numpy().astype(np.float32)
    names = [k for k, _ in GENRE_PROMPTS]
    top_i = int(np.argmax(probs))

    # 补充人声分轨谐波旋律度（区分深情演唱 vs 干硬说唱）
    t0 = max(0.0, dur * 0.45 - 4.0)
    vocal_tonal = 0.5
    try:
        voc = slice_stems(path, audio, sr, t0, min(dur, t0 + 8.0))["vocals"].mean(axis=1).astype(np.float32)
        if float(np.sqrt(np.mean(voc * voc))) > 1e-5:
            v11 = signal.resample_poly(voc, 1, 4).astype(np.float32)
            h_part, p_part = librosa.effects.hpss(v11)
            vocal_tonal = float(np.mean(h_part ** 2) / max(float(np.mean(h_part ** 2 + p_part ** 2)), 1e-12))
    except Exception:
        vocal_tonal = 0.5

    return {
        "embedding": emb,
        "genre": names[top_i],
        "genre_probs": {k: round(float(v), 4) for k, v in zip(names, probs)},
        "vocal_tonal": round(float(vocal_tonal), 4),
    }


def compute_lightweight_clap(audio: np.ndarray, sr: int) -> dict | None:
    """轻量 CLAP 曲风提取（仅取 3 段 10 秒窗，不触发 Demucs 分轨），供本地曲库后台索引使用。"""
    import torch

    mono = audio.mean(axis=1).astype(np.float32) if audio.ndim == 2 else audio.astype(np.float32)
    dur = len(mono) / sr
    if dur < 12.0 or float(np.sqrt(np.mean(mono * mono))) < 1e-5:
        return None

    chunks = []
    for frac in (0.25, 0.50, 0.75):
        s = int(max(0.0, frac * dur - 5.0) * sr)
        seg = mono[s:s + 10 * sr]
        if len(seg) >= 4 * sr:
            if sr == 44100:
                seg48 = signal.resample_poly(seg, 160, 147).astype(np.float32)
            elif sr != 48000:
                from math import gcd
                g = gcd(sr, 48000)
                seg48 = signal.resample_poly(seg, 48000 // g, sr // g).astype(np.float32)
            else:
                seg48 = seg
            chunks.append(seg48)
    if not chunks:
        return None

    with GPU_LOCK:
        processor, model, device, t_emb, scale = _load_clap()
        with torch.no_grad():
            ainp = processor(audio=chunks, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
            a_emb = model.get_audio_features(**ainp)
            if not isinstance(a_emb, torch.Tensor):
                a_emb = a_emb.pooler_output
            a_emb = a_emb / a_emb.norm(dim=-1, keepdim=True)
            mean_emb = a_emb.mean(dim=0, keepdim=True)
            mean_emb = mean_emb / mean_emb.norm(dim=-1, keepdim=True)
            logits = (mean_emb @ t_emb.T) * scale
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            emb = mean_emb[0].cpu().numpy().astype(np.float32)

    names = [k for k, _ in GENRE_PROMPTS]
    top_i = int(np.argmax(probs))
    return {
        "embedding": emb,
        "genre": names[top_i],
        "genre_probs": {k: round(float(v), 4) for k, v in zip(names, probs)},
    }


def extract_track_genre(track) -> dict | None:
    """带两级缓存（内存 + 磁盘）的曲风表征提取；无真实音源或缺少依赖时返回 None。"""
    from autodj.pipeline import _algo_version

    path = getattr(track, "source_path", None)
    audio = getattr(track, "audio", None)
    sr = getattr(track, "sr", None)
    if path is None or audio is None or sr is None or sr <= 0:
        return None
    sha = getattr(track, "pcm_sha256", None)
    if not sha:
        return None

    version = _algo_version(GENRE_VERSION, _compute_genre_profile)
    salt = f"clap:s{STEM_VERSION}:{sha[:16]}"
    mem_key = (sha, salt)
    if mem_key in _MEM_CACHE:
        return _MEM_CACHE[mem_key]

    hit = cache.load(path, "genre", version, salt)
    if hit is not None:
        arrays, scalars = hit
        res = {"embedding": arrays["embedding"].astype(np.float32), **scalars}
        _MEM_CACHE[mem_key] = res
        return res

    try:
        with GPU_LOCK, measure('clap_profile'):
            res = _compute_genre_profile(path, audio, sr)
    except Exception:
        return None
    if res is None:
        return None

    scalars = {k: v for k, v in res.items() if k != "embedding"}
    cache.save(path, "genre", version, {"embedding": res["embedding"]}, scalars, salt)
    _MEM_CACHE[mem_key] = res
    return res


def populate_genre_features(tracks) -> list[dict | None]:
    """批量提取曲风并回填到每个 TrackAnalysis 上。"""
    out = []
    for t in tracks:
        if getattr(t, "genre_embedding", None) is not None and getattr(t, "genre_label", None) is not None:
            out.append({
                "embedding": t.genre_embedding,
                "genre": t.genre_label,
                "vocal_tonal": getattr(t, "vocal_tonal", 0.5),
            })
            continue
        info = extract_track_genre(t)
        if info is not None:
            t.genre_embedding = info["embedding"]
            t.genre_label = info["genre"]
            t.vocal_tonal = info["vocal_tonal"]
        out.append(info)
    return out


def genre_distance(a, b) -> float | None:
    """两首歌的 CLAP 曲风余弦距离 (1 - cos)，落在 [0, 2]。缺失嵌入时返回 None。"""
    ea = getattr(a, "genre_embedding", None)
    eb = getattr(b, "genre_embedding", None)
    if ea is None or eb is None:
        return None
    ea = np.asarray(ea, dtype=np.float64)
    eb = np.asarray(eb, dtype=np.float64)
    na, nb = float(np.linalg.norm(ea)), float(np.linalg.norm(eb))
    if na < 1e-9 or nb < 1e-9:
        return None
    return float(np.clip(1.0 - float(np.dot(ea, eb)) / (na * nb), 0.0, 2.0))
