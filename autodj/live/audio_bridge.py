"""Python ↔ Rust 实时音频引擎 (autodj-engine) 的零拷贝二进制 IPC 桥接层。

协议极其简洁可靠（通过子进程 stdin 发送指令帧，stdout 逐行读取 JSON 遥测）：
  每个命令帧 = [4B little-endian u32 header_len] + [UTF-8 JSON header] + [optional raw f32le stereo PCM bytes]

支持的指令：
  - {"cmd": "splice", "at_sample": <u64>, "pcm_bytes": <u64>} + raw f32le stereo PCM
      在全局播放流绝对采样点 at_sample 处无缝接管（at_sample=0 表示首曲加载）
  - {"cmd": "play"} / {"cmd": "pause"} / {"cmd": "stop"}
  - {"cmd": "seek", "sample": <u64>}
  - {"cmd": "volume", "gain": <f32>}
  - {"cmd": "quit"}

Rust 引擎在独立线程通过 stdout 每 33ms (30Hz) 输出一行 JSON 遥测：
  {"playing": true, "sample": 441000, "total_samples": 5292000, "vu_l": -14.2, "vu_r": -14.5, "gr_db": 0.0, "tp_db": -1.2}
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import threading
import time
from typing import Callable

import numpy as np


def default_engine_binary() -> Path:
    root = Path(__file__).resolve().parents[2]
    for cand in (
        root / "engine/target/release/autodj-engine",
        root / "engine/target/debug/autodj-engine",
    ):
        if cand.exists():
            return cand
    return root / "engine/target/release/autodj-engine"


class RustAudioBridge:
    """管理 Rust 原生实时音频引擎子进程（cpal CoreAudio + 无锁双缓冲 + 实时真峰值限幅）。"""

    def __init__(self, binary: Path | None = None, *, sr: int = 44100,
                 on_telemetry: Callable[[dict], None] | None = None):
        self.binary = binary or default_engine_binary()
        self.sr = int(sr)
        self._on_telemetry = on_telemetry
        self._proc: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._reader: threading.Thread | None = None
        self.telemetry: dict = {
            "playing": False,
            "sample": 0,
            "total_samples": 0,
            "vu_l": -60.0,
            "vu_r": -60.0,
            "gr_db": 0.0,
            "tp_db": -60.0,
            "backend": "disconnected",
        }

    @property
    def available(self) -> bool:
        return self.binary.exists()

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> bool:
        with self._lock:
            if self.running:
                return True
            if not self.binary.exists():
                return False
            self._proc = subprocess.Popen(
                [str(self.binary), "--sr", str(self.sr)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            self.telemetry["backend"] = "rust-cpal"
            self._reader = threading.Thread(target=self._read_loop, daemon=True,
                                            name="autodj-engine-telemetry")
            self._reader.start()
            return True

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for raw_line in iter(proc.stdout.readline, b""):
            if not raw_line:
                break
            try:
                data = json.loads(raw_line.decode("utf-8", errors="ignore"))
                data["backend"] = "rust-cpal"
                self.telemetry = data
                if self._on_telemetry is not None:
                    self._on_telemetry(data)
            except Exception:
                continue

    def _send(self, header: dict, pcm: np.ndarray | None = None) -> bool:
        with self._lock:
            if not self.running or self._proc is None or self._proc.stdin is None:
                return False
            raw_pcm = b""
            if pcm is not None and len(pcm):
                arr = np.ascontiguousarray(pcm, dtype="<f4")
                if arr.ndim == 1:
                    arr = np.ascontiguousarray(np.column_stack([arr, arr]), dtype="<f4")
                raw_pcm = arr.tobytes()
            header = dict(header, pcm_bytes=len(raw_pcm))
            h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
            try:
                self._proc.stdin.write(struct.pack("<I", len(h_bytes)))
                self._proc.stdin.write(h_bytes)
                if raw_pcm:
                    self._proc.stdin.write(raw_pcm)
                self._proc.stdin.flush()
                return True
            except BrokenPipeError:
                return False

    def splice(self, at_sample: int, pcm: np.ndarray) -> bool:
        return self._send({"cmd": "splice", "at_sample": int(max(0, at_sample))}, pcm)

    def play(self) -> bool:
        return self._send({"cmd": "play"})

    def pause(self) -> bool:
        return self._send({"cmd": "pause"})

    def stop(self) -> bool:
        return self._send({"cmd": "stop"})

    def seek(self, sample: int) -> bool:
        return self._send({"cmd": "seek", "sample": int(max(0, sample))})

    def set_volume(self, gain: float) -> bool:
        return self._send({"cmd": "volume", "gain": float(np.clip(gain, 0.0, 2.0))})

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is not None:
                try:
                    self._send({"cmd": "quit"})
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
                self._proc = None
                self.telemetry["backend"] = "disconnected"


class SoftClockBridge:
    """无 Rust 引擎或纯测试环境下的软件时钟兜底，保持完全一致的遥测接口。"""

    def __init__(self, sr: int = 44100):
        self.sr = int(sr)
        self._playing = False
        self._sample = 0
        self._total = 0
        self._last_ts = time.monotonic()
        self.telemetry: dict = {
            "playing": False, "sample": 0, "total_samples": 0,
            "vu_l": -60.0, "vu_r": -60.0, "gr_db": 0.0, "tp_db": -60.0,
            "backend": "software-clock",
        }

    @property
    def running(self) -> bool:
        return True

    def start(self) -> bool:
        return True

    def _tick(self) -> None:
        now = time.monotonic()
        if self._playing:
            self._sample = min(self._total, self._sample + int((now - self._last_ts) * self.sr))
            if self._sample >= self._total and self._total > 0:
                self._playing = False
        self._last_ts = now
        self.telemetry.update(playing=self._playing, sample=self._sample, total_samples=self._total)

    def splice(self, at_sample: int, pcm: np.ndarray) -> bool:
        self._tick()
        self._total = max(0, int(at_sample)) + len(pcm)
        self.telemetry["total_samples"] = self._total
        return True

    def play(self) -> bool:
        self._tick(); self._playing = True; self.telemetry["playing"] = True; return True

    def pause(self) -> bool:
        self._tick(); self._playing = False; self.telemetry["playing"] = False; return True

    def stop(self) -> bool:
        self._playing = False; self._sample = 0; self._total = 0; self._tick(); return True

    def seek(self, sample: int) -> bool:
        self._tick(); self._sample = int(np.clip(sample, 0, self._total)); self._tick(); return True

    def set_volume(self, gain: float) -> bool:
        return True

    def close(self) -> None:
        self._playing = False
