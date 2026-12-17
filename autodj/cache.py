"""分析结果缓存。

beat_this 加 HPSS 在 11 首素材上要跑几分钟,而标定权重、验收、渲染都需要
反复跑同样的分析。缓存键里含文件的 mtime/size、一个格式版本号,以及调用方
给的 salt(比如网格本身的指纹)—— 换素材、改算法、上游结果变了都会自动失效,
不需要手工清理,也不会拿旧结果糊弄人。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CACHE_DIR = Path(".cache")


def _key(path: Path, tag: str, version: int | str, salt: str) -> Path:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{tag}|{version}|{salt}"
    return CACHE_DIR / f"{tag}-{hashlib.sha1(raw.encode()).hexdigest()[:16]}.npz"


def load(path: Path, tag: str, version: int | str,
         salt: str = "") -> tuple[dict, dict] | None:
    """返回 (数组, 标量),没有缓存或读不出来时返回 None。"""
    f = _key(path, tag, version, salt)
    if not f.exists():
        return None
    try:
        with np.load(f, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "__json__"}
            scalars = json.loads(str(z["__json__"])) if "__json__" in z.files else {}
    except Exception:
        return None                     # 缓存坏了就当没有,重算一次即可
    return arrays, scalars


def save(path: Path, tag: str, version: int | str, arrays: dict,
         scalars: dict | None = None, salt: str = "") -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(
        _key(path, tag, version, salt),
        __json__=np.array(json.dumps(scalars or {})),
        **{k: np.asarray(v) for k, v in arrays.items()},
    )


def fingerprint(*arrays: np.ndarray) -> str:
    """给上游结果做指纹,用作下游缓存的 salt。"""
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(np.round(np.asarray(a, dtype=float), 4)).tobytes())
    return h.hexdigest()[:16]
