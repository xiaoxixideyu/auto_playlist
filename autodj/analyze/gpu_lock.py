"""全局 PyTorch MPS/GPU 互斥锁。

PyTorch 的 Apple Metal (MPS) 后端在多线程并发进入模型推理时存在原生 C++ 竞态
（例如 `MetalShaderLibrary::exec_unary_kernel` 内部 hash_table 无锁并发写入导致 SIGSEGV）。
所有进入 MPS 模型加载与推理的路径（beat_this / Demucs / CLAP）统一通过 `GPU_LOCK` 串行化。
"""

from __future__ import annotations

import threading

GPU_LOCK = threading.RLock()
