"""按主唱语言筛歌。候选池只查歌名和已有结论，声学复核留在分析线程。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path
import re
from types import SimpleNamespace
import unicodedata

import numpy as np
from scipy.signal import resample_poly

from autodj import cache
from autodj.analyze import asr_phrases, sentences, stems
from autodj.performance import count, measure
from autodj.phrases import asr_phrase_scope, recording
from autodj.preferences import clean_name

_HAN = re.compile(r'[㐀-䶿一-鿿]')
_KANA_HANGUL = re.compile(r'[ぁ-ヿ가-힣]')
_CHINESE = {'zh', 'zho', 'chi', 'cmn', 'yue', 'nan', 'hak', 'wuu', 'chinese', 'mandarin',
            'cantonese', '中文', '国语', '國語', '粤语', '粵語', '普通话', '普通話'}


def chinese_title(song: str) -> bool:
    """只传歌名。艺人姓名、翻译、字幕或文件夹中的汉字都不足以确定演唱语言。"""
    song = unicodedata.normalize('NFKC', song).strip()
    if re.search(r'伴奏|纯音乐|純音樂|英文版|日[文语語]版|[韩韓][文语語]版|\binstrumental\b', song, re.I):
        return False
    if re.search(r'(?:中文|[国國粤粵华華][语語]|普通[话話])版|\b(?:Mandarin|Cantonese|Chinese) version\b', song, re.I):
        return True
    if _KANA_HANGUL.search(song):
        return False
    title = re.search(r'《([^》]+)》', song)
    if title:
        song = title[1]
    song = re.sub(r'\[[^]]*\]|【[^】]*】|\([^)]*\)|「[^」]*」|“[^”]*”', ' ', song)
    song = re.sub(r'中英字幕|中文字幕|中字|歌词翻译及注解|百万级装备试听|\b(?:remix|live|feat\..*)\b', '', song, flags=re.I)
    # 带英文歌名的混排标题交给人声复核，不能把中文广告文案当歌词。
    return bool(_HAN.search(song)) and not any(c.isalpha() and not _HAN.match(c) for c in song)


def _tags(path: Path) -> bool | None:
    """读取本地容器的明确语种，不解码音频。PyAV 随 faster-whisper 安装。"""
    try:
        import av
    except ImportError:
        return None
    try:
        options = {'protocol_whitelist': 'file', 'probesize': '32768', 'analyzeduration': '1'}
        with path.open('rb') as src, av.open(src, options=options) as media:
            tags = [*media.streams.audio[0].metadata.items(), *media.metadata.items()]
    except (av.error.FFmpegError, OSError, ValueError, IndexError):
        return None
    for key, value in tags:
        if key.lower() not in ('language', 'tlan'):
            continue
        code = re.split('[-_]', value.strip().lower())[0]
        if code in _CHINESE:
            return True
        if code not in ('und', 'mul', 'unk') and re.fullmatch('[a-z]{2,3}', code):
            return False
    return None


def _title_hint(path: Path) -> bool:
    title = clean_name(path.stem)
    # 有空格的分隔符优先，避免把歌手名中的连字符当成曲名起点。
    parts = re.split(r'\s+[-–—]\s+', title, maxsplit=1)
    return chinese_title(parts[-1] if len(parts) == 2 else title.split('-', 1)[-1])


@dataclass
class _Evidence:
    title_hint: bool
    checked_tags: bool = False
    confirmed: bool | None = None


@lru_cache(maxsize=16384)
def _evidence(path: Path, mtime: int, size: int) -> _Evidence:
    # 内存和磁盘两层都按文件版本隔离。
    return _Evidence(_title_hint(path))


def _inspect(path: Path, *, quick: bool = False) -> _Evidence:
    st = path.stat()
    info = _evidence(path, st.st_mtime_ns, st.st_size)
    # 快筛只查会因标题被淘汰的歌，避免错过能纠正标题的标签或已有结论。
    if not info.checked_tags and (not quick or info.title_hint):
        info.confirmed = _tags(path)
        if info.confirmed is None:
            info.confirmed = _saved_verdict(path)
        info.checked_tags = True
    return info


def chinese_file(path: Path, *, quick: bool = False) -> bool:
    try:
        info = _inspect(path, quick=quick)
    except OSError:
        return _title_hint(path)
    return info.title_hint if info.confirmed is None else info.confirmed


def _from_text(rows: list[dict]) -> bool | None:
    # 按有内容的句段投票，避免偶尔一句中文、重复幻觉或少量日文汉字触发排除。
    lines = {s['text'].strip() for s in rows if s.get('text') and sentences.confident(s)}
    votes = []
    for line in lines:
        if not sentences.standalone(line):
            continue
        han = len(_HAN.findall(line))
        votes.append(han >= 3 and not _KANA_HANGUL.search(line) and han * 2 >= sum(c.isalpha() for c in line))
    if len(votes) < 3:
        return None
    return sum(votes) > len(votes) / 2


def _detect_vocals(track) -> bool | None:
    """取前中后三个有人声的窗口，仅做一次 30 秒内的 CPU 语种识别。"""
    curves, sr, path = track.curves, track.sr, track.source_path
    if sr != 44100 or curves is None or not stems.has_stems(path):
        return None
    active = np.flatnonzero((curves.vocal_db > -42.) & (curves.vocal > .35))
    if len(active) < 3:
        return None
    windows = []
    for group in np.array_split(active, 3):
        center = float(curves.bars[group[len(group) // 2]])
        start = max(0., min(center - 4., track.duration - 10.))
        vocal = stems.slice_vocals(path, track.audio, sr, start, start + 10.)
        windows.append(vocal.mean(axis=1))
    g = gcd(sr, 16000)
    sample = resample_poly(np.concatenate(windows), 16000 // g, sr // g).astype(np.float32)
    lang, prob = asr_phrases.detect_language(sample)
    return lang in _CHINESE if prob >= .65 else None


def _text_verdict(track) -> bool | None:
    with asr_phrase_scope(False):
        manual = recording(track)
    verdict = _from_text(manual.get('starts', []))
    return verdict if verdict is not None else _from_text(asr_phrases.cached_transcript(track))


@lru_cache(maxsize=1)
def _probe_version():
    from autodj.pipeline import _algo_version, _TRACK_V
    probe = _algo_version(stems.STEM_VERSION, _detect_vocals, asr_phrases.detect_language)
    return f'{_TRACK_V}:{probe}:base:{sorted(_CHINESE)}'


def _saved_verdict(path: Path) -> bool | None:
    # 只保留录音指纹和短人声识别结果。每次重启优先查最新标注和转写，
    # 即使歌名为英文，也能在搜索、推荐和入队时筛掉已识别的中文歌。
    try:
        hit = cache.load(path, 'language', _probe_version())
        if not hit:
            return None
        data = hit[1]
        sha, sr = data['pcm_sha256'], data['sr']
        if not isinstance(sha, str) or len(sha) != 64 or sr != 44100:
            return None
        verdict = _text_verdict(SimpleNamespace(source_path=path, pcm_sha256=sha, sr=sr))
        if verdict is None and isinstance(data.get('probe'), bool):
            verdict = data['probe']
        if verdict is not None:
            count('language_cache_hit')
        return verdict
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def chinese_track(track, *, detect: bool = True) -> bool:
    """入队前复核英文名、拼音名等候选。绝不为筛选触发整曲转写或首次分轨。"""
    if getattr(track, 'source_path', None) is None:
        return False
    try:
        info = _inspect(track.source_path)
    except OSError:
        return False
    if info.confirmed is not None:
        return info.confirmed
    try:
        verdict = _text_verdict(track)
        probe = None
        if verdict is None and detect:
            with measure('language_probe'):
                probe = verdict = _detect_vocals(track)
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError):
        # 没安装模型或缓存不可用时，不让可选的语种识别打断播放。
        return info.title_hint
    if verdict is None:
        return info.title_hint
    info.confirmed = verdict
    try:
        # 分析途中被替换的文件不能继承前一首的判断。
        if _inspect(track.source_path, quick=True) is info:
            cache.save(track.source_path, 'language', _probe_version(), {},
                       dict(pcm_sha256=track.pcm_sha256, sr=track.sr, probe=probe))
    except OSError:
        pass
    return verdict
