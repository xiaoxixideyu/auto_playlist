"""分轨过渡:让「人声打架」在结构上不可能发生。

为什么不走「打分挑窗口」那条路:十九个候选指标(人声重叠、调性冲突、鼓点
相位、频谱抢位、中频掩蔽、能量错配……)在用户给过答案的五处过渡上**全部**
分不开好坏,见 `tools/metric_search.py`。其中最有说服力的一条是:换用真正的
人声轨之后,用户说好的那处(#9)重叠得**最多** —— 说明「两个人声同时响」
压根不是他听到的那个毛病,再往下调指标只是在拟合五个点。

两首都是密集说唱时也确实没有不撞的窗口可挑。所以改成让它撞不起来:

  A 的人声在交接点前淡完,B 的人声在交接点后才进 —— 全程只有一个主唱
  低频只有一侧在响,交接点上换边 —— 两个 808 不会叠在一起
  鼓照常叠(对齐过的两套鼓是互相加强,那本来就是 beatmatch 的用处)

这些都不需要预测,也不依赖任何没验证过的指标。
"""

from __future__ import annotations

import numpy as np
from scipy import signal

BASS_XOVER_HZ = 180.0     # 低频交接的分界。808 基频与 kick 都在这以下

# 低频换边占整个 crossfade 窗口的比例。
#
# 原来是固定 0.06 秒。那在两侧电平相当时没问题,但只要 A 这一段偏静,60 毫秒
# 就是一个台阶而不是一次交接:A 侧安静时前半段的低频只有 A 的,交接点上 B 的
# 低频满功率进来,实测在一处过渡上两秒内跳了 11dB(-24.2 → -13.2),而那正是
# verify_mix 连着几版都报不通过的那一处 —— 之前我一直以为是锚点选错了,
# 换了四种锚点判据都没动,因为跳变根本不在锚点上,而在窗口中间的交接点上。
#
# 摊到窗口的三成(一个 8 小节的 crossfade 上约 6~8 秒、两个多小节),
# 低频的移交就变成听得出「在换」而不是「被切」。
SWAP_SPAN = 0.30

# 鼓交接占窗口的比例。比低频宽一些 —— 鼓需要一点重叠来接住律动,硬切会让
# 拍子断一下;但远短于整个窗口,否则两套鼓型会叠很久。0.45 在一个 8 小节的
# crossfade 上约合 3~4 小节。
DRUM_SPAN = 0.45

# phrase_drop 模式下 A 快速淡出的小节数。A 在 B 进来后这么多小节内淡完,
# 给一点重叠让节拍连续(像 beat switch 那样),但不要拖(拖了就是 playlist 感)。
FADE_A_BARS = 1.0

# drop_cut 模式下人声换边的窗口占比。这是「瞬切」的爽感来源 —— 人声在 swap
# 点附近这个比例内快速换边,但整轨/鼓/低频仍走完整 crossfade 保持连续。
# 0.15 在一个 4 小节 crossfade 上约合 0.6 小节(约 1.5 秒),听感是「人声啪一下
# 换过去」但鼓点没断。
DROP_VOCAL_SPAN = 0.15


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def envelopes(n: int, swap: float = 0.5, sr: int = 44100,
              mode: str = "blend") -> dict[str, np.ndarray]:
    """crossfade 窗口内各轨的增益包络,横轴是窗口内的归一化位置。

    `swap` 是交接点(0-1),调用方要把它对到小节线上。

    `mode`:
      "blend"        —— 整轨 + 人声都走全程 cos/sin,大变速用(playlist 感)
      "phrase_drop"  —— DJ drop:B 从窗口起点满功率进,A 1 小节内快速淡出
      "drum_bridge"  —— **鼓先接**:B 的鼓从窗口起点就满功率进来(A 的旋律
                       还在响),两套鼓叠半程(节拍连续,像 beatmatch),
                       然后中点 A 旋律快速淡出 + B 整混满功率进。用于
                       phrase_drop 条件不满足(两边不搭或能量不匹配)时 ——
                       因为 A 和 B 的人声/旋律不直接撞,不会"不搭";B 的
                       鼓先建立有"DJ 在接歌"的感觉,不是 playlist 的"慢慢淡"
      "drop_cut"     —— 丝滑瞬切:整轨 cos/sin,只让人声快速换边
      "tight"        —— 整轨 cos/sin,低频/鼓换边比 blend 窄
    """
    u = (np.arange(n) + 0.5) / n
    out: dict[str, np.ndarray] = {}

    # 交接半程点:drum_bridge 在这里切换"A 旋律在响"→"B 整混满功率"
    BRIDGE = 0.5

    if mode == "drum_bridge":
        # B 的鼓从窗口起点就满功率(A 的旋律还在响),两套鼓叠半程
        out["a_inst"] = np.cos(u * np.pi / 2)   # A 旋律层全程慢淡
        out["b_inst"] = np.sin(u * np.pi / 2)   # B 旋律层全程慢升
        # 鼓:B 鼓从起点满,叠着 A 的鼓(A 鼓全程慢淡)
        out["a_drums"] = np.cos(u * np.pi / 2)
        out["b_drums"] = np.ones(n, dtype=np.float64)
        # 人声:A 在 BRIDGE 前快速淡完,B 在 BRIDGE 后快速升满 —— 不重叠
        va = np.clip(u / max(BRIDGE, 1e-6), 0.0, 1.0)
        vb = np.clip((u - BRIDGE) / max(1.0 - BRIDGE, 1e-6), 0.0, 1.0)
        out["a_vocal"] = np.cos(va * np.pi / 2) * out["a_inst"]
        out["b_vocal"] = np.sin(vb * np.pi / 2) * out["b_inst"]
        swap_span, drum_span = 0.22, 1.0   # 低频中等换边,鼓全程叠(B 满功率)
        swap = BRIDGE
    elif mode == "phrase_drop":
        # DJ drop:B 从窗口起点满功率(爆发),A 在前 FADE_A 小节内快速淡出。
        # fade 总长设为 2 小节,FADE_A=1 小节 —— A 在第一小节淡完,第二小节只有 B。
        # 用 smoothstep 而非线性 —— 起止导数为 0,不会有「咔」。
        fa = FADE_A_BARS / 2.0   # fade=2 小节,FADE_A=1 小节 → 占窗口 0.5
        out["a_inst"] = np.clip(1.0 - _smoothstep(u / fa), 0.0, 1.0)
        out["b_inst"] = np.ones(n, dtype=np.float64)
        # 人声:A 在 fa/2 内快速淡完(更短,人声不重叠),B 从起点满功率
        out["a_vocal"] = np.clip(1.0 - _smoothstep(u / (fa * 0.5)), 0.0, 1.0)
        out["b_vocal"] = np.ones(n, dtype=np.float64)
        # 低频/鼓:在 fa 内换边(B 满功率进,A 快速交出低频和鼓)
        swap_span = fa * 0.8   # 低频比鼓稍快
        drum_span = fa * 1.0   # 鼓和整轨淡出同宽,给一点重叠接律动
        swap = fa * 0.5
    elif mode == "drop_cut":
        # 丝滑瞬切:整轨 cos/sin(节拍连续),只让人声在 swap 点快速换边
        out["a_inst"] = np.cos(u * np.pi / 2)
        out["b_inst"] = np.sin(u * np.pi / 2)
        w = DROP_VOCAL_SPAN
        va = np.clip((u - (swap - w)) / w, 0.0, 1.0)
        vb = np.clip((u - swap) / w, 0.0, 1.0)
        out["a_vocal"] = np.cos(va * np.pi / 2) * out["a_inst"]
        out["b_vocal"] = np.sin(vb * np.pi / 2) * out["b_inst"]
        swap_span, drum_span = 0.22, 0.55
    elif mode == "tight":
        out["a_inst"] = np.cos(u * np.pi / 2)
        out["b_inst"] = np.sin(u * np.pi / 2)
        va = np.clip(u / max(swap, 1e-6), 0.0, 1.0)
        vb = np.clip((u - swap) / max(1.0 - swap, 1e-6), 0.0, 1.0)
        out["a_vocal"] = np.cos(va * np.pi / 2) * out["a_inst"]
        out["b_vocal"] = np.sin(vb * np.pi / 2) * out["b_inst"]
        swap_span, drum_span = 0.15, 0.25
    else:
        out["a_inst"] = np.cos(u * np.pi / 2)
        out["b_inst"] = np.sin(u * np.pi / 2)
        va = np.clip(u / max(swap, 1e-6), 0.0, 1.0)
        vb = np.clip((u - swap) / max(1.0 - swap, 1e-6), 0.0, 1.0)
        out["a_vocal"] = np.cos(va * np.pi / 2) * out["a_inst"]
        out["b_vocal"] = np.sin(vb * np.pi / 2) * out["b_inst"]
        swap_span, drum_span = SWAP_SPAN, DRUM_SPAN

    # 低频换边:以交接点为中心,在窗口的 swap_span 比例内互换。
    # 两条包络的**功率**和恒为 1(不是幅度和)—— 两首歌的低频互不相干,
    # 幅度相加会在中途鼓起来,功率相加才让总能量保持平。
    w = max(int(swap_span * n), 1)
    k = int(swap * n)
    ramp = _smoothstep((np.arange(n) - (k - w / 2)) / w)
    out["a_bass"] = np.sqrt(1.0 - ramp)
    out["b_bass"] = np.sqrt(ramp)

    # 鼓:drum_bridge 已在上面单独设置(B 鼓满功率、A 鼓慢淡);其余模式用换边
    if mode != "drum_bridge":
        wd = max(int(drum_span * n), 1)
        rampd = _smoothstep((np.arange(n) - (k - wd / 2)) / wd)
        out["a_drums"] = np.sqrt(1.0 - rampd)
        out["b_drums"] = np.sqrt(rampd)
    return out


def apply(stems: dict[str, np.ndarray], side: str, env: dict[str, np.ndarray],
          n: int) -> np.ndarray:
    """按包络把一侧的四轨合成回一条音频。

    四轨各有自己的包络:人声不重叠(一次只有一个主唱)、低频换边(一次只有
    一边的 808)、鼓较快交接(避免两套鼓型长时间叠着)、`other`(旋律层)
    跟着整轨走 —— 那一层是和声垫底,叠着反而顺。
    """
    return (stems["vocals"][:n] * env[f"{side}_vocal"][:n, None]
            + stems["bass"][:n] * env[f"{side}_bass"][:n, None]
            + stems["drums"][:n] * env[f"{side}_drums"][:n, None]
            + stems["other"][:n] * env[f"{side}_inst"][:n, None]).astype(np.float32)


def _sos(kind: str, hz: float, sr: int):
    return signal.butter(2, np.clip(hz, 20.0, sr / 2 - 100.0),
                         btype=kind, fs=sr, output="sos")


def sweep_filter(audio: np.ndarray, sr: int, kind: str,
                 f0: float, f1: float, blocks: int = 64) -> np.ndarray:
    """把截止频率从 f0 扫到 f1。分块换系数、把滤波器状态接着往下传,
    所以块界上不会咔。DJ 台上的 filter swap 就是这个动作。"""
    if len(audio) < blocks * 8:
        return audio
    out = np.empty_like(audio)
    edges = np.linspace(0, len(audio), blocks + 1).astype(int)
    freqs = f0 * (f1 / f0) ** _smoothstep(np.linspace(0.0, 1.0, blocks))
    zi = None
    for k in range(blocks):
        sos = _sos(kind, float(freqs[k]), sr)
        if zi is None:
            zi = signal.sosfilt_zi(sos)[:, :, None] * audio[0]
        seg, zi = signal.sosfilt(sos, audio[edges[k]:edges[k + 1]], axis=0, zi=zi)
        out[edges[k]:edges[k + 1]] = seg
    return out.astype(np.float32)


def echo_tail(audio: np.ndarray, sr: int, delay: float,
              taps: int = 3, decay: float = 0.5) -> np.ndarray:
    """给一段加回声尾巴。delay 传一个拍长,回声就落在拍上。"""
    out = audio.astype(np.float32).copy()
    d = max(int(delay * sr), 1)
    for k in range(1, taps + 1):
        g = decay ** k
        if d * k >= len(out):
            break
        out[d * k:] += audio[:len(out) - d * k] * g
    return out


def duck_bass(audio: np.ndarray, sr: int) -> np.ndarray:
    """把一侧的低频整体切掉。用在 B 进场的前半段:B 先只带上半段进来,
    低频等交接点再换 —— 这样两个 808 不会同时在响。"""
    return signal.sosfilt(_sos("highpass", BASS_XOVER_HZ, sr), audio, axis=0
                          ).astype(np.float32)
