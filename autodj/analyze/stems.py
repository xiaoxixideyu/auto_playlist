"""音源分离(Demucs htdemucs),带磁盘缓存。

引入这个依赖是被测量结果推着走的,不是图省事:

- PLAN 指定的人声密度(HPSS 谐波 200-3500Hz 占比)在单曲**内部**几乎是条
  直线(Save Yours 全曲 0.39~0.69,曲线看不出起伏),五处已知答案上
  好 / 坏区间反向重叠。PLAN 里说的「0.3-0.9 动态范围够用」是 11 首歌
  **之间**的差异 —— 那是混音亮度,不是某一小节有没有人在唱。
- 中置提取也走不通:本批有几首实质是单声道(Wanna Kick It 的 side/mid
  只有 0.004,人声频段 0.000),而它恰好出现在用户说好的那两处过渡里。
- 另外八个候选(调性冲突、鼓点相位、频谱抢位、中频掩蔽……)在同一批
  已知答案上全部分不开,见 tools/metric_search.py。

十个指标都失败之后,剩下的选择就是真的把人声分出来。

和 MSAF 的区别很明确:那个要在 .venv 里手工打四处 scipy 补丁、重装即失效,
而且分段质量本身不可用;Demucs 是纯增量安装(不动 torch / numpy / librosa),
不需要改库内代码。

分离出来不只是为了度量。真正解决「人声打架」的不是挑窗口 —— 两首都是密集
说唱时压根没有不撞的窗口 —— 而是让它在结构上不可能发生:A 的整混对上 B 的
**伴奏**,B 的人声等 A 退完再进。这是 DJ 台上的常规做法。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from autodj.analyze.gpu_lock import GPU_LOCK
from autodj.parallel import submit, worker_limit
from autodj.performance import measure

STEM_DIR = Path(".cache/stems")
STEM_VERSION = 1
_BLOCK_FRAMES = 262144   # 双声道 float32 每条编码线程最多暂存 2 MiB
_MODEL_OPTIONS = dict(shifts=1, split=True, overlap=0.25, segment=None, progress=False)

# 只存三个,第四个(other)用「原混减掉这三个」还原。这样既省一份存储,
# 又保证互补是精确的 —— htdemucs 的四轨相加只是近似等于原混,而
# 「原混 - 人声」得到的伴奏才真的不含被分出去的那部分。
STORED = ("vocals", "bass", "drums")
_sep = None


def _dir(path: Path) -> Path:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{STEM_VERSION}"
    return STEM_DIR / hashlib.sha1(raw.encode()).hexdigest()[:16]


class _LockedSeparator:
    """把 Demucs MPS 推理包裹在全局 GPU_LOCK 内，避免与后台 CLAP/beat_this 并发触发 Metal SIGSEGV。"""

    def __init__(self, device):
        import demucs
        from demucs.api import Separator

        self._device = device
        self._inner = Separator(model="htdemucs", device=device, **_MODEL_OPTIONS)
        self._single = None
        # 只有已核对过归一化公式、且不需要模型加权的配置才省略整曲的集成副本。
        if getattr(demucs, '__version__', None) == '4.1.0':
            from demucs.apply import BagOfModels
            bag = self._inner.model
            if (isinstance(bag, BagOfModels) and len(bag.models) == 1
                    and bag.weights == [[1.] * len(bag.sources)]):
                self._single = bag.models[0]

    def separate_tensor(self, wav, sr):
        import torch

        with GPU_LOCK, measure('demucs'):
            model = self._single
            if (model is None or sr != model.samplerate or wav.ndim != 2
                    or wav.shape[0] != model.audio_channels or wav.dtype != torch.float32):
                return self._inner.separate_tensor(wav, sr)

            from demucs.apply import apply_model
            original_device = next(model.parameters()).device
            with torch.inference_mode():
                # 与 Separator.separate_tensor 一样按全曲归一。只复用临时张量，原声还要参与相减。
                ref = wav.mean(0)
                mean, std = ref.mean(), ref.std() + 1e-8
                del ref
                try:
                    out = apply_model(model, (wav - mean).div_(std)[None],
                                      device=self._device, **_MODEL_OPTIONS)
                finally:
                    model.to(original_device)  # 和 BagOfModels 一样，交还模型占用的显存
                out.mul_(std).add_(mean)
                return wav, dict(zip(model.sources, out[0]))


def _separator():
    global _sep
    with GPU_LOCK:
        if _sep is None:
            import torch
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            _sep = _LockedSeparator(dev)
        return _sep


def has_stems(path: Path | None) -> bool:
    """只有分轨已落盘才允许并行读，避免同时启动两个首次分离任务。"""
    if path is None:
        return False
    try:
        d = _dir(Path(path))
        with _cache_lock(d, fcntl.LOCK_SH):
            return (d / 'meta.json').is_file()
    except OSError:
        return False


@contextmanager
def _cache_lock(d: Path, mode: int):
    """只锁同一首歌的文件发布和读取，避免峰值与三条 FLAC 来自不同次分离。"""
    fd = os.open(d, os.O_RDONLY)
    try:
        fcntl.flock(fd, mode)
        yield
    finally:
        os.close(fd)


def _map_stems(fn, frames: int):
    workers = worker_limit() if frames > _BLOCK_FRAMES else 1
    if workers == 1:
        return {name: fn(name) for name in STORED}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='dj-flac') as pool:
        tasks = {name: submit(pool, fn, name) for name in STORED}
        return {name: task.result() for name, task in tasks.items()}


def _load_cached(d: Path, n: int) -> dict[str, np.ndarray] | None:
    def read(name):
        y, sr = sf.read(d / f"{name}.flac", frames=n, dtype="float32", always_2d=True)
        if sr != 44100 or y.shape != (n, 2):
            raise ValueError('分轨缓存与原曲不匹配')
        y *= float(meta["peak"][name])
        return y

    try:
        with _cache_lock(d, fcntl.LOCK_SH):
            meta = json.loads((d / 'meta.json').read_text())
            return _map_stems(read, n)
    except (OSError, ValueError, KeyError, TypeError, sf.SoundFileError):
        return None            # 缓存坏了当没有,重算一次即可


def _write_flac(path: Path, y: np.ndarray) -> float:
    # 仍按整轨峰值归一，分块交织双声道，避免 abs、归一和转置各复制一整轨。
    peak = max(-float(y.min()), float(y.max()))
    peak = peak if peak > 0 else 1.0
    buf = np.empty_like(y[:_BLOCK_FRAMES], order='C')
    with sf.SoundFile(path, 'w', 44100, y.shape[1], subtype='PCM_16') as stream:
        for start in range(0, len(y), _BLOCK_FRAMES):
            block = y[start:start + _BLOCK_FRAMES]
            stream.write(np.divide(block, peak, out=buf[:len(block)]))
    return peak


def _store(d: Path, stems: dict[str, np.ndarray]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=d) as tmp:
        stage = Path(tmp)

        def write(name):
            return _write_flac(stage / f'{name}.flac', stems[name])

        peaks = _map_stems(write, len(stems['vocals']))
        (stage / 'meta.json').write_text(json.dumps({'peak': peaks}))
        # 所有编码都成功后才换文件。中途退出时，缺少 meta 的缓存会在下次重建。
        with _cache_lock(d, fcntl.LOCK_EX):
            (d / 'meta.json').unlink(missing_ok=True)
            for name in STORED:
                (stage / f'{name}.flac').replace(d / f'{name}.flac')
            (stage / 'meta.json').replace(d / 'meta.json')


def separate(path: Path, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """把一首歌分成 vocals / bass / drums / other / instrumental。

    传入已经解码好的 `audio` 而不是让 demucs 自己读文件:它自己读会重采样、
    补零,结果和我们手上的数组差几百个样本 —— 分轨要和原混逐样本对齐才能
    用「原混减人声」求伴奏,也才能拿同一套小节线去索引。
    """
    if sr != 44100:
        raise ValueError(f"htdemucs 的采样率是 44100,收到 {sr}")

    n = len(audio)
    d = _dir(path)
    stems = _load_cached(d, n)
    if stems is None:
        import torch
        wav = torch.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))
        _, sep = _separator().separate_tensor(wav, sr)
        stems = {k: v.cpu().numpy().T[:n].astype(np.float32) for k, v in sep.items()}
        _store(d, {k: stems[k] for k in STORED})

    out = {k: stems[k] for k in STORED}
    out["other"] = (audio - out["vocals"] - out["bass"] - out["drums"]).astype(np.float32)
    out["instrumental"] = (audio - out["vocals"]).astype(np.float32)
    return out


def _read_stored(path: Path, audio: np.ndarray, sr: int, t0: float, t1: float,
                 names: tuple[str, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """按帧定位 FLAC，只解码需要的轨，整混切片沿用同一对截整边界。"""
    d = _dir(path)
    i0 = max(0, int(t0 * sr))
    i1 = min(len(audio), int(t1 * sr))
    if not (d / "meta.json").exists():
        separate(path, audio, sr)            # 先把缓存建起来
    out = {}
    with _cache_lock(d, fcntl.LOCK_SH):
        meta = json.loads((d / "meta.json").read_text())
        for name in names:
            y, _ = sf.read(d / f"{name}.flac", dtype="float32", always_2d=True,
                           start=i0, frames=i1 - i0)
            y *= float(meta["peak"][name])
            out[name] = y
    seg = audio[i0:i1]
    n = min(len(seg), *(len(v) for v in out.values()))
    return seg[:n], {k: v[:n] for k, v in out.items()}


def slice_vocals(path: Path, audio: np.ndarray, sr: int,
                 t0: float, t1: float) -> np.ndarray:
    """整段配平和转写只需要人声，不解码鼓和贝斯，也不重建伴奏。"""
    _, stems = _read_stored(path, audio, sr, t0, t1, ('vocals',))
    return stems['vocals']


def slice_stems(path: Path, audio: np.ndarray, sr: int,
                t0: float, t1: float) -> dict[str, np.ndarray]:
    """分轨过渡需要 [t0, t1) 的全部四轨，other 仍由原混逐样本相减得到。"""
    seg, out = _read_stored(path, audio, sr, t0, t1, STORED)
    out["other"] = (seg - out["vocals"] - out["bass"] - out["drums"]).astype(np.float32, copy=False)
    return out


def stem_curve(stem: np.ndarray, sr: int, bars: np.ndarray) -> np.ndarray:
    """某一轨的逐小节 RMS,dBFS。

    人声密度直接用人声轨的 RMS —— 不再需要「谐波在某个频段的占比」这种
    间接量。它的分母问题、跨曲可比性问题、单曲内几乎不动的问题,全都随之
    消失:这一小节人在唱就是响,没人唱就是安静。
    """
    mono = stem.mean(axis=1) if stem.ndim == 2 else stem
    idx = np.clip((np.asarray(bars) * sr).astype(np.int64), 0, len(mono))
    out = np.full(len(bars) - 1, -120.0)
    for i in range(len(out)):
        seg = mono[idx[i]:idx[i + 1]]
        if len(seg):
            r = float(np.sqrt((seg.astype(np.float64) ** 2).mean()))
            out[i] = 20.0 * np.log10(r) if r > 1e-9 else -120.0
    return out
