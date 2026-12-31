"""基于本地词级 ASR (faster-whisper) 与 Demucs 人声分轨波形精修的完整句界提取。

设计原则：
  1. 语义先行：只由本地 ASR 转写出的完整语义句段触发，绝不把纯声学气口当句子；
  2. 波形精修：针对两类真实声学场景分别精确对齐 5ms 细分辨率人声包络（150–3800Hz）：
     - 场景 A（长静音后开口，如前奏后/间奏后）：若 ASR start 落在静音内，向右推进到
       首个清晰发声起音前沿；
     - 场景 B（连唱句间短气口/混响尾巴）：在 ASR 词界附近定位局部能量最低谷，将首字
       起音 `at` 钉在低谷右侧能量抬升前沿，将 `lead` 限制在真实低谷宽度内，避免吞字
       或带入前句尾音；
  3. 人工目录始终最高优先级，绝不覆盖 `data/vocal-phrases.json` 已有录音。
"""

from __future__ import annotations

from functools import lru_cache
from math import gcd
from pathlib import Path
import re
import threading

import numpy as np
from scipy import signal

from autodj.performance import measure
from autodj import cache
from autodj.analyze import sentences
from autodj.analyze.stems import STEM_VERSION, slice_vocals

ASR_RAW_VERSION = 1
ASR_PHRASE_VERSION = 3
_MEM_CACHE: dict[tuple[str, str, str | int], dict] = {}
_ASR_LOCK = threading.Lock()

_HALLUCINATION_RE = re.compile(
    r"^\s*(\[.*?\]|\(.*?\)|thank you( for watching)?|thanks for watching|"
    r"subscribe|subtitles by|music|applause|laughter|you|yeah|uh|oh|ah|hmm|ooh|whoa)\W*$",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z0-9'一-鿿]+")
_FILLERS = {
    "uh", "uhh", "um", "umm", "ah", "ahh", "oh", "ohh", "ooh",
    "yeah", "yea", "ya", "ay", "ayy", "yo", "hey", "hmm", "mm", "mhm", "woah", "whoa",
}


@lru_cache(maxsize=2)
def _cpu_model(directory: str):
    from faster_whisper import WhisperModel
    # 限制 CPU 线程数为 4，保证后台预热转写时为声卡、UI 与系统留足核心余量
    return WhisperModel(directory, device="cpu", compute_type="int8", cpu_threads=4)


@lru_cache(maxsize=4)
def _load_model(model_size: str = "base", *, local_only: bool = False):
    from faster_whisper.utils import download_model
    directory = (model_size if Path(model_size).is_dir() else
                 download_model(model_size, local_files_only=local_only))
    return _cpu_model(directory)


def detect_language(sample: np.ndarray) -> tuple[str, float]:
    """仅用已安装模型。与转写共用 CPU 工作线程，不等待整首转写的缓存写锁。"""
    model = _load_model('base', local_only=True)
    lang, prob, _ = model.detect_language(audio=sample)
    return lang, prob


def _clean_text(text: str) -> str:
    return " ".join(text.strip().split())


def _legacy_timing_text(text: str) -> bool:
    """仅复现旧音乐规划的时序锚点，不能用此判断中文或句意。"""
    t = _clean_text(text)
    if len(t) < 6 or _HALLUCINATION_RE.match(t):
        return False
    words = _WORD_RE.findall(t.lower())
    if len(words) < 2:
        return False
    non_fillers = [w for w in words if w not in _FILLERS]
    if len(non_fillers) < 2:
        return False
    if len(set(words)) == 1 and len(words) >= 3:
        return False
    return True


def _vocal_fine_envelope(vocals: np.ndarray, sr: int) -> tuple[np.ndarray, float, float]:
    """返回 (5ms 步进的 150–3800Hz 带通人声 dBFS 曲线, hop_sec, p95_db)。"""
    voc = vocals.mean(axis=1).astype(np.float32) if vocals.ndim == 2 else vocals.astype(np.float32)
    hop = max(1, round(sr * 0.005))   # 5ms
    win = max(16, round(sr * 0.015))  # 15ms
    if len(voc) < win * 10:
        return np.empty(0, dtype=np.float32), hop / sr, -120.0
    sos = signal.butter(4, [150.0, min(3800.0, sr * 0.45)],
                        btype="bandpass", fs=sr, output="sos")
    v_bp = signal.sosfiltfilt(sos, voc)
    frames = np.lib.stride_tricks.sliding_window_view(v_bp, win)[::hop]
    v_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))
    loud = v_db[v_db > -50.0]
    p95 = float(np.percentile(loud, 95)) if len(loud) >= 40 else float(np.percentile(v_db, 95))
    return v_db.astype(np.float32), hop / sr, p95


def refine_asr_segments(segments: list[dict], vocals: np.ndarray, sr: int,
                        duration: float) -> dict:
    """先合并同一句的相邻转写，再在原录音上精修两端。两路共用一次 5ms 包络。"""
    envelope = _vocal_fine_envelope(vocals, sr)
    timing = [s for s in segments if sentences.confident(s)
              and _legacy_timing_text(s.get("text", ""))]
    spans = []
    for i, j, entry, exit_ok in sentences.sentence_spans(segments):
        spans.append({"start": segments[i]["start"], "end": segments[j]["end"],
                      "prev_end": segments[i-1]["end"] if i else 0.,
                      "next_start": segments[j+1]["start"] if j+1 < len(segments) else duration,
                      "entry": entry, "exit": exit_ok,
                      "text": " ".join(s["text"].strip() for s in segments[i:j+1])})
    result = _mark_segments(spans, envelope, duration)
    # 旧锚点用于确定伴奏和音量。实时主唱在这些参数锁定后单独选句。
    result["timing"] = _mark_segments(timing, envelope, duration)
    return result


def _mark_segments(segments, envelope, duration):
    v_db, hop, p95 = envelope
    if len(v_db) < 20 or p95 < -42.0:
        return {"starts": [], "exits": [], "source": "asr_whisper"}

    hi_thr = max(-42.0, p95 - 14.0)
    quiet_thr = max(-52.0, p95 - 19.0)
    n_f = len(v_db)

    def _sec_to_f(t: float) -> int:
        return int(np.clip(round(t / hop), 0, n_f - 1))

    quiet = int(np.ceil(.12 / hop))

    def _pause_onset(seg, f_e, onset_f, lead):
        # 两段转写共用一个词界时，前句拖音内部的小谷也会被当成后句的起音。
        # 只纠正已经与上一句实测尾音重叠、随后有长停顿的候选。正常弱起不能跳过。
        if (onset_f is not None and exits and seg["entry"]
                and onset_f * hop < seg["prev_end"] - .08
                and seg["prev_end"] <= exits[-1]["end"] <= seg["prev_end"] + .55):
            left = _sec_to_f(exits[-1]["end"])
            right = min(f_e - 100, _sec_to_f(seg["start"] + 3.))
            active = np.flatnonzero(v_db[left:right] > quiet_thr)
            if len(active) and active[0] * hop >= .6:
                k = left + int(active[0])
                if np.mean(v_db[k:k+80] > hi_thr) >= .5:
                    return k, .12
        # 轻读的首音可能早于高能元音几百毫秒。仅在上句结束后有持续
        # 空隙、随后确实唱起来时补回弱起。每帧约 5 ms。
        left = max(quiet, _sec_to_f(max(seg["prev_end"], seg["start"] - .5)))
        right = min(f_e - 50, _sec_to_f(seg["start"] + .25))
        if onset_f is not None and lead >= .025:
            # 现有低谷可能在一个轻读音节内部。仅在更早的气口到此处
            # 连续发声时，才允许提前 40–250 ms 补回这一音节。
            left = max(left, onset_f - 50)
            right = min(right, onset_f - 8)
        for k in range(left, right):
            if (v_db[k] > quiet_thr and np.max(v_db[k-quiet:k]) <= quiet_thr
                    and (lead < .025 or np.min(v_db[k:onset_f]) > quiet_thr)
                    and np.mean(v_db[k:k+24] > quiet_thr) >= .5
                    and np.count_nonzero(v_db[k:k+50] > hi_thr) >= 6
                    and np.mean(v_db[k:k+80] > quiet_thr) >= .4):
                return k, .12
        return onset_f, lead

    def _pause_release(seg, onset_f, f_e, end_f, tail):
        # 若现有气口后在同一句内还有 80 ms 发声，找更靠近末词的停顿。
        stop = min(f_e, _sec_to_f(seg["next_start"]))
        if tail >= .04 and np.count_nonzero(v_db[end_f:stop] > hi_thr) < 16:
            return end_f, tail
        # 长气口的最深点可能离尾字很远。只在下一段转写之前找贴近人声
        # 的持续静音。提前收声时，静音必须一直延续到转写末尾。
        left = max(_sec_to_f(seg["end"] - .5), onset_f + 100)
        limit = _sec_to_f(min(seg["next_start"], seg["end"] + .55))
        for k in range(left, limit - quiet + 1):
            if (v_db[k-1] > quiet_thr and v_db[k] <= quiet_thr
                    and np.max(v_db[k:max(f_e, k+quiet)]) <= quiet_thr
                    and np.max(v_db[k-40:k]) >= hi_thr):
                return k, .12
        return end_f, tail

    starts: list[dict] = []
    exits: list[dict] = []

    for seg in segments:
        text = _clean_text(seg["text"])
        t_start = float(seg["start"])
        t_end = float(seg["end"])
        if t_end - t_start < 0.55 or t_start < 0.05 or t_end > duration - 0.05:
            continue

        f_s = _sec_to_f(t_start)
        f_e = _sec_to_f(t_end)

        # --- 1. 精修句首起音 ---
        onset_f = None
        lead_sec = 0.0
        # 情况 A：ASR 起点落在长静音内（如前奏/间奏留白），向右推进到真正发声前沿（最多 2.5s）
        if v_db[f_s] < quiet_thr:
            scan_hi = min(f_e, _sec_to_f(t_start + 2.5))
            above = v_db[f_s:scan_hi] > hi_thr
            run = 0
            for k, val in enumerate(above):
                run = run + 1 if val else 0
                if run == 6:  # 30ms 连续发声
                    cand_f = f_s + k - 5
                    # 防止误抓上一句遗留的短暂尾音：若其后 400ms 内主体又回到长静音则跳过
                    check_hi = min(scan_hi, cand_f + 80)
                    if check_hi > cand_f + 20 and float(np.mean(v_db[cand_f:check_hi] > quiet_thr)) < 0.35:
                        run = 0
                        continue
                    onset_f = cand_f
                    # 向左回溯起音前沿到 quiet_thr
                    back = 0
                    while onset_f > 1 and back < 20 and v_db[onset_f - 1] > quiet_thr:
                        onset_f -= 1
                        back += 1
                    break
            if onset_f is not None:
                clean = 0
                while onset_f - clean - 1 >= 0 and clean < 32 and v_db[onset_f - clean - 1] <= quiet_thr + 4.0:
                    clean += 1
                lead_sec = float(np.clip(min(clean * hop, onset_f * hop - 0.01), 0.0, 0.14))
        else:
            # 情况 B：连唱句间换气/混响尾 —— 在 [t_start - 0.35s, t_start + 0.35s] 找局部能量最低谷
            v_lo = max(1, _sec_to_f(t_start - 0.35))
            v_hi = min(f_e - 10, _sec_to_f(t_start + 0.35))
            if v_hi > v_lo + 4:
                val_f = v_lo + int(np.argmin(v_db[v_lo:v_hi]))
                val_db = float(v_db[val_f])
                post_hi = min(n_f, val_f + 40)  # 后 200ms 峰值
                post_peak = float(np.max(v_db[val_f:post_hi])) if post_hi > val_f else val_db
                # 要求低谷之后确实有清晰的首字抬升（至少比谷底高 4.5 dB 且进入正常演唱电平）
                if post_peak >= hi_thr and (post_peak - val_db) >= 4.5:
                    # 从谷底向右走到刚抬升 3.0 dB 处作为首字前沿
                    rise_f = val_f
                    while rise_f < min(f_e, val_f + 30) and v_db[rise_f] < val_db + 3.0:
                        rise_f += 1
                    onset_f = rise_f
                    # 统计低谷左侧宽容静音宽度作为 lead
                    clean = 0
                    while onset_f - clean - 1 >= 0 and clean < 28 and v_db[onset_f - clean - 1] <= val_db + 4.5:
                        clean += 1
                    lead_sec = float(np.clip(min(clean * hop, onset_f * hop - 0.01), 0.0, 0.12))

        if "prev_end" in seg:
            onset_f, lead_sec = _pause_onset(seg, f_e, onset_f, lead_sec)

        # --- 2. 精修句尾收声 ---
        end_f = None
        tail_sec = 0.0
        if onset_f is not None:
            e_lo = max(onset_f + 80, _sec_to_f(t_end - 0.40))
            e_hi = min(n_f - 2, _sec_to_f(t_end + 0.55))
            if e_hi > e_lo + 4:
                val_e = e_lo + int(np.argmin(v_db[e_lo:e_hi]))
                val_e_db = float(v_db[val_e])
                pre_e_lo = max(onset_f, val_e - 50)
                pre_peak = float(np.max(v_db[pre_e_lo:val_e])) if val_e > pre_e_lo else val_e_db
                if pre_peak >= hi_thr and (pre_peak - val_e_db) >= 5.0:
                    # 从低谷向左退到刚好高于谷底 3.5 dB 的尾字收声处
                    drop_f = val_e
                    while drop_f > max(onset_f + 60, val_e - 30) and v_db[drop_f] < val_e_db + 3.5:
                        drop_f -= 1
                    end_f = drop_f + 1
                    clean = 0
                    while end_f + clean < n_f and clean < 32 and v_db[end_f + clean] <= val_e_db + 4.0:
                        clean += 1
                    tail_sec = float(np.clip(clean * hop, 0.0, 0.16))
            if "next_start" in seg:
                end_f, tail_sec = _pause_release(seg, onset_f, f_e, end_f, tail_sec)
            if end_f is None:
                # 兜底用 ASR 终点供 starts 的 end 字段参考（但不作为 exit 收录）
                end_f = max(onset_f + 100, f_e)

        if onset_f is None or end_f is None:
            continue
        at = onset_f * hop
        end = end_f * hop
        if end <= at + 0.5:
            continue

        if lead_sec >= 0.025 and seg.get("entry", True):
            if not starts or abs(at - starts[-1]["at"]) > 0.30:
                starts.append({
                    "at": round(float(at), 3),
                    "end": round(float(end), 3),
                    "lead": round(float(lead_sec), 3),
                    "text": text,
                    "boundary": "sentence",
                    "source": "asr_whisper",
                })
        if tail_sec >= 0.04 and seg.get("exit", True):
            if not exits or abs(end - exits[-1]["end"]) > 0.30:
                exits.append({
                    "at": round(float(at), 3),
                    "end": round(float(end), 3),
                    "tail": round(float(tail_sec), 3),
                    "boundary": "sentence",
                    "source": "asr_whisper",
                })

    return {"starts": starts, "exits": exits, "source": "asr_whisper"}


def transcribe_vocal_stem(vocals: np.ndarray, sr: int, *,
                          model_size: str = "base",
                          language: str | None = None) -> list[dict]:
    """用 faster-whisper 在 Demucs 人声轨上做词级转写。"""
    voc = vocals.mean(axis=1).astype(np.float32) if vocals.ndim == 2 else vocals.astype(np.float32)
    target_sr = 16000
    if sr != target_sr:
        g = gcd(sr, target_sr)
        voc = signal.resample_poly(voc, target_sr // g, sr // g).astype(np.float32)
    model = _load_model(model_size)
    kwargs = dict(word_timestamps=True, vad_filter=True,
                  vad_parameters=dict(min_silence_duration_ms=220))
    if language:
        kwargs["language"] = language
    raw_segs, _ = model.transcribe(voc, **kwargs)
    out = []
    for s in raw_segs:
        words = list(s.words or [])
        st = float(words[0].start) if words else float(s.start)
        en = float(words[-1].end) if words else float(s.end)
        out.append({
            "start": st,
            "end": en,
            "text": s.text,
            "no_speech_prob": float(getattr(s, "no_speech_prob", 0.0)),
            "avg_logprob": float(getattr(s, "avg_logprob", 0.0)),
            "compression_ratio": float(getattr(s, "compression_ratio", 1.0)),
        })
    return out


@lru_cache(maxsize=1)
def _raw_version():
    from autodj.pipeline import _algo_version
    return _algo_version(ASR_RAW_VERSION, transcribe_vocal_stem)


def _raw_key(pcm_sha: str, model_size: str, language: str | None):
    salt = f"raw:s{STEM_VERSION}:{model_size}:{language or 'auto'}:{pcm_sha[:16]}"
    return _raw_version(), salt


def cached_transcript(track) -> list[dict]:
    """只读自动语种的原始转写，不启动整曲识别或句界精修。"""
    version, salt = _raw_key(track.pcm_sha256, 'base', None)
    hit = cache.load(track.source_path, 'asr_raw', version, salt)
    return hit[1].get('segments', []) if hit else []


def _cached_raw_asr(path, vocals: np.ndarray, sr: int, pcm_sha: str,
                    model_size: str, language: str | None) -> list[dict]:
    version, salt = _raw_key(pcm_sha, model_size, language)
    hit = cache.load(path, "asr_raw", version, salt)
    if hit is not None:
        return hit[1]["segments"]
    with _ASR_LOCK:
        # 二次检查：防止并发线程刚写完缓存时重复跑 Whisper
        hit2 = cache.load(path, "asr_raw", version, salt)
        if hit2 is not None:
            return hit2[1]["segments"]
        with measure('whisper'):
            segs = transcribe_vocal_stem(vocals, sr, model_size=model_size, language=language)
        cache.save(path, "asr_raw", version, {"_empty": np.zeros(1, dtype=np.int8)}, {"segments": segs}, salt)
        return segs


@lru_cache(maxsize=1)
def _phrase_version():
    from autodj.pipeline import _algo_version
    return _algo_version(ASR_PHRASE_VERSION, sentences, _legacy_timing_text, _clean_text,
                         _vocal_fine_envelope, _mark_segments, refine_asr_segments,
                         transcribe_vocal_stem)


def extract_track_asr_phrases(track, *, model_size: str = "base",
                              language: str | None = None) -> dict:
    """带两级磁盘缓存（raw ASR + 波形精修）的单曲语义句界提取。"""
    path = getattr(track, "source_path", None)
    audio = getattr(track, "audio", None)
    sr = getattr(track, "sr", None)
    if path is None or audio is None or sr != 44100:
        return {}
    version = _phrase_version()
    salt = f"s{STEM_VERSION}:{model_size}:{language or 'auto'}:{track.pcm_sha256[:16]}"
    mem_key = (track.pcm_sha256, salt, version)
    if mem_key in _MEM_CACHE:
        return _MEM_CACHE[mem_key]
    hit = cache.load(path, "asr_phrases", version, salt)
    if hit is not None:
        _, scalars = hit
        _MEM_CACHE[mem_key] = scalars
        return scalars
    dur = len(audio) / sr
    # 精修一定需要这段人声，原始转写缺失时直接共用同一份样本。
    vocals = slice_vocals(path, audio, sr, 0.0, dur)
    segs = _cached_raw_asr(path, vocals, sr, track.pcm_sha256, model_size, language)
    result = refine_asr_segments(segs, vocals, sr, dur)
    cache.save(path, "asr_phrases", version, {"_empty": np.zeros(1, dtype=np.int8)}, result, salt)
    _MEM_CACHE[mem_key] = result
    return result


def has_cached_asr_phrases(track, *, model_size: str = "base",
                           language: str | None = None) -> bool:
    """毫秒级判断单曲是否已有现成 ASR 句界缓存（或无需跑 Whisper），供实时调度决定是否跳过慢转写。"""
    path = getattr(track, "source_path", None)
    sr = getattr(track, "sr", None)
    sha = getattr(track, "pcm_sha256", None)
    if path is None or sr != 44100 or not sha:
        return True
    version = _phrase_version()
    salt = f"s{STEM_VERSION}:{model_size}:{language or 'auto'}:{sha[:16]}"
    mem_key = (sha, salt, version)
    if mem_key in _MEM_CACHE:
        return True
    try:
        hit = cache.load(path, "asr_phrases", version, salt)
    except OSError:
        # 移动硬盘下线时，缓存探测不能阻塞已进内存的曲目继续交接。
        return False
    if hit is None:
        return False
    # 调度器只开启已就绪的句界，规划时直接取刚验证过的那份数据。
    _MEM_CACHE[mem_key] = hit[1]
    return True
