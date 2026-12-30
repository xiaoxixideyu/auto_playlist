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

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

STEM_DIR = Path(".cache/stems")
STEM_VERSION = 1

# 只存三个,第四个(other)用「原混减掉这三个」还原。这样既省一份存储,
# 又保证互补是精确的 —— htdemucs 的四轨相加只是近似等于原混,而
# 「原混 - 人声」得到的伴奏才真的不含被分出去的那部分。
STORED = ("vocals", "bass", "drums")
_sep = None


def _dir(path: Path) -> Path:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{STEM_VERSION}"
    return STEM_DIR / hashlib.sha1(raw.encode()).hexdigest()[:16]


from autodj.performance import measure
from autodj.analyze.gpu_lock import GPU_LOCK


class _LockedSeparator:
    """把 Demucs MPS 推理包裹在全局 GPU_LOCK 内，避免与后台 CLAP/beat_this 并发触发 Metal SIGSEGV。"""

    def __init__(self, inner):
        self._inner = inner

    def separate_tensor(self, wav, sr):
        with GPU_LOCK, measure('demucs'):
            return self._inner.separate_tensor(wav, sr)


def _separator():
    global _sep
    with GPU_LOCK:
        if _sep is None:
            import torch
            from demucs.api import Separator
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            _sep = _LockedSeparator(Separator(model="htdemucs", device=dev, progress=False))
        return _sep


def has_stems(path: Path | None) -> bool:
    """只有分轨已落盘才允许并行读，避免同时启动两个首次分离任务。"""
    try:
        return path is not None and (_dir(Path(path)) / 'meta.json').is_file()
    except OSError:
        return False


def _load_cached(d: Path, n: int) -> dict[str, np.ndarray] | None:
    meta_f = d / "meta.json"
    if not meta_f.exists():
        return None
    try:
        meta = json.loads(meta_f.read_text())
        out = {}
        for name in STORED:
            y, _ = sf.read(d / f"{name}.flac", dtype="float32", always_2d=True)
            out[name] = y[:n] * float(meta["peak"][name])
        return out
    except Exception:
        return None            # 缓存坏了当没有,重算一次即可


def _store(d: Path, stems: dict[str, np.ndarray]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    peak = {}
    for name, y in stems.items():
        p = float(np.abs(y).max())
        peak[name] = p if p > 0 else 1.0
        # 峰值归一后再写 16-bit FLAC。分离结果可能超过 ±1,直接写会削掉;
        # 归一化的量存在 meta 里,读回时乘回去,量化噪声相对该轨峰值 -96dB。
        sf.write(d / f"{name}.flac", y / peak[name], 44100, subtype="PCM_16")
    (d / "meta.json").write_text(json.dumps({"peak": peak}))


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
    meta = json.loads((d / "meta.json").read_text())

    out = {}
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
