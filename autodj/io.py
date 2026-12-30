"""音频输入输出。

这批素材的扩展名是 .mp3 但实际是 fragmented MP4/AAC,所以格式探测
一律基于 magic bytes,不信扩展名。解码统一走 ffmpeg。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from autodj.parallel import worker_limit
from autodj.performance import measure

SAMPLE_RATE = 44100

_MAGIC = [
    (b"RIFF", "wav"),
    (b"fLaC", "flac"),
    (b"OggS", "ogg"),
    (b"ID3", "mp3"),
]

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".aiff", ".aif"}


def mix_audio_path(cue: Path, output: str | None = None) -> Path:
    """旧成品可只保留 FLAC；重放和 A/B 始终读取无损母带。"""
    base = cue.with_suffix("").with_suffix(".wav")
    candidates = [Path(output)] if output else []
    candidates.extend((base, base.with_suffix(".flac")))
    for path in candidates:
        if path.suffix.lower() in (".wav", ".flac") and path.is_file():
            return path
    raise FileNotFoundError(f"找不到 cue 对应的 WAV 或 FLAC: {cue}")


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("未找到 ffmpeg,请先 brew install ffmpeg")
    return exe


def _ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("未找到 ffprobe,请先 brew install ffmpeg")
    return exe


def sniff_format(path: Path) -> str:
    """按 magic bytes 判断真实容器格式,扩展名不可信。"""
    head = path.open("rb").read(16)
    for magic, name in _MAGIC:
        if head.startswith(magic):
            return name
    # MP4 家族: 4 字节 box size + 'ftyp'
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return "mp4"
    # 裸 MPEG 帧同步
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        return "mp3"
    return "unknown"


@dataclass
class Track:
    """一首歌的原始信息。"""

    path: Path
    duration: float
    sample_rate: int
    channels: int
    codec: str
    container: str

    @property
    def name(self) -> str:
        return self.path.stem


def probe(path: Path) -> Track:
    """用 ffprobe 拿准确参数。手写容器解析在 fragmented MP4 上会给出错误结果。"""
    out = subprocess.run(
        [
            _ffprobe(), "-v", "error", "-select_streams", "a:0",
            "-show_streams", "-show_format", "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    if not data.get("streams"):
        raise ValueError(f"{path.name}: 没有音频流")
    stream = data["streams"][0]
    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or stream.get("duration") or 0.0)
    return Track(
        path=path,
        duration=duration,
        sample_rate=int(stream["sample_rate"]),
        channels=int(stream["channels"]),
        codec=stream["codec_name"],
        container=sniff_format(path),
    )


def discover(directory: Path) -> list[Track]:
    """扫描目录下的音频文件,按文件名排序返回。"""
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_SUFFIXES
    )
    tracks = []
    for path in files:
        if sniff_format(path) == "unknown":
            continue
        tracks.append(probe(path))
    return tracks


@measure('load_audio')
def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """解码成 float32 立体声,shape (n, 2),归一到 [-1, 1]。

    WAV 直接用 soundfile 读(快);其他格式走 ffmpeg 管道。
    """
    if sniff_format(path) == "wav":
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr == sample_rate:
            return _to_stereo(data)

    raw = subprocess.run(
        [
            _ffmpeg(), "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ar", str(sample_rate), "-ac", "2", "-",
        ],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2).copy()


def _to_stereo(data: np.ndarray) -> np.ndarray:
    if data.shape[1] == 1:
        return np.repeat(data, 2, axis=1)
    return data[:, :2]


def to_mono(audio: np.ndarray) -> np.ndarray:
    """按帧平均。双声道浮点 PCM 直接相加再减半，省去逐行通用归约。"""
    if audio.ndim == 1:
        return audio
    if audio.shape[1] == 2 and audio.dtype in (np.float32, np.float64):
        mono = audio[:, 0] + audio[:, 1]
        mono *= 0.5
        return mono
    return audio.mean(axis=1)


def _pcm16(audio: np.ndarray) -> np.ndarray:
    """沿用 WAV 的向下取整。直接给 FLAC 浮点数会对同一采样四舍五入。"""
    samples = np.asarray(audio) * 32768.
    np.floor(samples, out=samples)
    np.clip(samples, -32768., 32767., out=samples)
    return samples.astype('<i2')


@measure('write_audio')
def write_audio(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """写 16-bit WAV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, _pcm16(audio), sample_rate, subtype="PCM_16")


@measure('write_compressed')
def write_compressed(path: Path, audio: np.ndarray,
                     sample_rate: int = SAMPLE_RATE) -> list[Path]:
    """和 WAV 同名的压缩版(FLAC + MP3),只给试听,不走检查器。

    WAV 留给 verify_mix / source_vs_mix 逐样本比对 —— 压缩格式会干扰。
    这里输出两份:
      FLAC —— 无损、约 1/4 体积,想保留全部细节时听这个
      MP3  —— 有损、约 1/6 体积,手机/网盘默认播放器就是这个
    返回写出的文件列表。
    """
    pcm16 = _pcm16(audio)
    flac, mp3 = path.with_suffix('.flac'), path.with_suffix('.mp3')
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        with tempfile.TemporaryDirectory(dir=mp3.parent) as tmp:
            dest = Path(tmp) / 'mix.mp3'
            # 两个编码器只读同一块已量化 PCM。保留可寻址的输出和 Xing 帧，避免播放时长偏移。
            args = [ffmpeg, '-v', 'error', '-nostdin']
            codec = ['-c:a', 'libmp3lame', '-b:a', '192k', '-write_xing', '1', str(dest)]
            if pcm16.ndim == 2 and pcm16.shape[1] == 2 and len(pcm16) and worker_limit() > 1:
                with ThreadPoolExecutor(1, thread_name_prefix='dj-flac') as pool:
                    writing = pool.submit(sf.write, flac, pcm16, sample_rate, subtype='PCM_16')
                    raw = ['-f', 's16le', '-ar', str(sample_rate), '-ac', '2', '-i', 'pipe:0']
                    proc = subprocess.run([*args, *raw, *codec], stderr=subprocess.PIPE,
                                          input=memoryview(np.ascontiguousarray(pcm16)).cast('B'))
                    writing.result()
            else:
                sf.write(flac, pcm16, sample_rate, subtype='PCM_16')
                proc = None
            if proc is None or proc.returncode:
                proc = subprocess.run([*args, '-y', '-i', str(flac), *codec], stderr=subprocess.PIPE)
            if proc.returncode == 0:
                dest.replace(mp3)
                return [flac, mp3]
            print(f'  FFmpeg MP3 编码失败，尝试 lameenc。{proc.stderr.decode(errors="replace").strip()}', flush=True)
    else:
        sf.write(flac, pcm16, sample_rate, subtype='PCM_16')
    out = [flac]
    try:
        import lameenc
    except ImportError:
        print(f"  (跳过 MP3:{mp3.name} 缺 lameenc)", flush=True)
        return out
    enc = lameenc.Encoder()
    enc.set_bit_rate(192)
    enc.set_in_sample_rate(sample_rate)
    enc.set_channels(2)
    enc.set_quality(2)
    data = enc.encode(pcm16.tobytes()) + enc.flush()
    mp3.write_bytes(data)
    out.append(mp3)
    return out
