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

# bass_swap 的交接点(占窗口的比例)。旧 drum_bridge 让 B 的鼓从第 0 秒满功率
# 整套压进来,两套 kick/snare/808 长期叠,听感是「后一首的完整 beat 提前硬塞进
# 来」。bass_swap 按相位表分层进:B 先只露高频 percussion,交接点前火力渐增,
# 到调用方指定的小节线低频/主 kick 才换边。默认 0.50 对齐 4 小节窗口中点。
# 包络使用传入的 swap;这个默认值只供单独调用 drums_open 时使用。
BASS_SWAP_HANDOFF = 0.50
# A 鼓从交接点前多少开始退。留出一个小节的重叠给节拍连续(beatmatch 的用处),
# 但远短于整个窗口 —— 否则又回到两套鼓叠半程。
BASS_SWAP_A_DRUM_UNLOAD = 0.22
# A 人声淡完的位置。A 的退出锚点本来就在乐句边界,它的 phrase 在此收尾 ——
# 新一首要在 phrase 头接,旧的必须在接手前让位,一段 0.1 左右的短尾即可。
BASS_SWAP_A_VOCAL_OUT = 0.10
# B 鼓从窗口的哪个位置开始渐入。衔接 B 的 phrase 头给极短的前置,之后才推进。
BASS_SWAP_B_DRUM_RAMP = 0.15
# B 人声到达满增益的位置。进入点就是 B 的 phrase 头,人声应在开头即起 ——
# 给 0.15 的短幅避免「咔」,但不能再往后拖,否则把 B 的开头整句吃掉了。
BASS_SWAP_B_VOCAL_RAMP = 0.15

# bass_swap 里 B 鼓的时变高通参数。前段只留高频 percussion / hat(f_close),
# 到交接点把低频打开(f_open)。knee 之前保持高切、之后才落 —— 这样交接点前
# B 的主 kick 确实还没进来,而不是整段均匀地「半滤不滤」。
BASS_SWAP_HP_CLOSE_HZ = 1400.0
BASS_SWAP_HP_OPEN_HZ = 70.0

# vocal_handoff 的主唱交接点:A 的主唱在这里收完,B 的主唱在这里起来。
# 比 bass_swap 的低频交接点更靠后,给 A 的 vocal tail 一个完整的空间。
VOCAL_HANDOFF_U = 0.35
# A 主唱从这个位置开始淡出,到 VOCAL_HANDOFF_U 清掉。
VOCAL_HANDOFF_A_OUT_START = 0.15
# B 主唱从 VOCAL_HANDOFF_U 开始快速升起,到这个位置完整出现。
VOCAL_HANDOFF_B_IN_END = 0.50

# echo_throw 模式的常量。A 的最后一句不做硬收,而是让它散掉:整轨 cos 衰减到
# 一个底噪电平,人声在窗口前 1/3 内仍完整保留,然后快速叠上若干个回声衰减,
# 让听感是「A 那句话的尾音飘走」而不是「啪一下被切掉」。用于没有干净人声
# 出口的曲子(v50 诊断 F4:8/35 首素材真的没有「已收句 + 乐句头 + 鼓在响」的
# 退出位置)。
# A 整轨在窗口这个位置降到 KEEP,之后保持(不归零,A 的旋律层仍在垫底)。
ECHO_THROW_A_KEEP = 0.25
# A 人声在窗口这个比例之前保持完整,之后开始衰减。
ECHO_THROW_VOCAL_HOLD = 0.30
# 回声衰减系数,3 个回声、每拍衰减 ECHO_THROW_DECAY 倍。
ECHO_THROW_DECAY = 0.45
ECHO_THROW_TAPS = 3


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def swap_position(mode: str, swap: float) -> float:
    """历史手法自带固定拍位。成品记录、分轨包络与鼓滤波使用同一位置。"""
    return {'drum_bridge': .5, 'phrase_drop': FADE_A_BARS / 4.,
            'echo_throw': .4}.get(mode, swap)


def envelopes(n: int, swap: float = 0.5, sr: int = 44100,
              mode: str = "blend", a_vocal_end: float | None = None,
              b_delay: float = 0.0, b_vocal_pickup: float = 0.0,
              instrumental_handoff: bool = False,
              melody_span: float = 1.0,
              b_vocal_start: float | None = None,
              rhythm_swap: float | None = None,
              body_end: float = 1., low_swap: float | None = None,
              low_span: float | None = None,
              hold_a_inst_until_b: bool = False) -> dict[str, np.ndarray]:
    """crossfade 窗口内各轨的增益包络,横轴是窗口内的归一化位置。

    `swap` 是默认交接点。rhythm_swap 单独控制鼓和低频，主唱与旋律时序不变。

    `mode`:
      "blend"        —— 整轨 + 人声都走全程 cos/sin,大变速用(playlist 感)
      "phrase_drop"  —— DJ drop:B 从窗口起点满功率进,A 1 小节内快速淡出
      "drum_bridge"  —— **鼓先接**:B 的鼓从窗口起点就满功率进来(A 的旋律
                       还在响),两套鼓叠半程(节拍连续,像 beatmatch),
                       然后中点 A 旋律快速淡出 + B 整混满功率进。用于
                       phrase_drop 条件不满足(两边不搭或能量不匹配)时 ——
                       因为 A 和 B 的人声/旋律不直接撞,不会"不搭";B 的
                       鼓先建立有"DJ 在接歌"的感觉,不是 playlist 的"慢慢淡"
      "bass_swap"    —— **分层鼓桥**:B 的鼓不是从第 0 秒整套满功率压进来,
                       而是按相位表分层进:
                         前 1 小节  A 原鼓和旋律继续,B 只进高频 percussion
                                   / hat(低频和主 kick 由 render 侧的
                                   `drums_open` 滤波扣掉)
                         第 2 小节  A 鼓开始退,B 鼓渐进而非满增益
                         交接小节   A bass/kick 完整交出,B kick/bass 接管
                         交接后     A 旋律用短尾退出,B 人声在 phrase 头
                                   完整出现
                       这一步治的就是「后一首的完整 beat 提前硬塞进来」的
                       听感 —— 后首的「身份」逐层被引进,而不是整套鼓先行。
                       用 v45 后段 7 连 drum_bridge 的反馈换来的。
      "vocal_handoff" —— **主唱交接**:A 主唱还在、B 主唱也立刻进时,给 A
                       的 vocal tail 一个完整的空间,再让 B 主唱接上 ——
                       不是 phrase_drop 的「A 被快速关掉、B 立刻顶上」,
                       而是「A 唱完最后一句 → 短空白 → B 起句」。鼓和低频
                       仍走 bass_swap 的分层交接,只把主唱的时序拉开。
                       v47:修 Fade → TINTS 及后段 7 个 phrase_drop 里
                       A tail active + B immediate vocal 的主唱抢夺问题。
      "drop_cut"     —— 丝滑瞬切:整轨 cos/sin,只让人声快速换边
      "tight"        —— 整轨 cos/sin,低频/鼓换边比 blend 窄
    """
    u = (np.arange(n) + 0.5) / n
    out: dict[str, np.ndarray] = {}
    swap = swap_position(mode, swap)
    beat = swap_position(mode, rhythm_swap) if rhythm_swap is not None else swap

    if mode in ("vocal_handoff", "vocal_over_beat", "vocal_echo_out"):
        # 主唱交接:A 主唱留到 VOCAL_HANDOFF_U 后才完全清掉,B 主唱在那之后才起来。
        # 鼓和低频仍走 bass_swap 的分层交接(这样节拍保持连续),只把主唱时序拉开。
        out["a_inst"] = np.cos(u * np.pi / 2)
        out["b_inst"] = np.sin(u * np.pi / 2)
        # A 鼓和 bass:和 bass_swap 一样,在调用方指定的小节线上交出
        out["a_drums"] = 1.0 - _smoothstep(
            np.clip((u - BASS_SWAP_A_DRUM_UNLOAD)
                    / max(beat - BASS_SWAP_A_DRUM_UNLOAD, 1e-6),
                    0.0, 1.0))
        out["b_drums"] = _smoothstep(
            np.clip((u - BASS_SWAP_B_DRUM_RAMP)
                    / max(beat - BASS_SWAP_B_DRUM_RAMP, 1e-6),
                    0.0, 1.0))
        # A 主唱:从 VOCAL_HANDOFF_A_OUT_START 开始淡出,到 VOCAL_HANDOFF_U 清掉
        a_voc_fade = np.clip(
            (u - VOCAL_HANDOFF_A_OUT_START) / (VOCAL_HANDOFF_U - VOCAL_HANDOFF_A_OUT_START),
            0.0, 1.0)
        out["a_vocal"] = 1.0 - _smoothstep(a_voc_fade)
        # B 主唱:从 VOCAL_HANDOFF_U 开始升起,到 VOCAL_HANDOFF_B_IN_END 完整出现
        b_voc_rise = np.clip(
            (u - VOCAL_HANDOFF_U) / (VOCAL_HANDOFF_B_IN_END - VOCAL_HANDOFF_U),
            0.0, 1.0)
        out["b_vocal"] = _smoothstep(b_voc_rise)
        swap_span, drum_span = 0.14, 1.0
    elif mode == "bass_swap":
        # A 侧:旋律全程慢淡(它要和 B 的旋律同样平滑地交出去);鼓在前
        # BASS_SWAP_A_DRUM_UNLOAD 前保持完整,之后在交接点前快速交出,交接点后
        # A 的鼓不剩什么(不两套鼓长期叠);低频走下面的功率换边,保持到交接。
        out["a_inst"] = np.cos(u * np.pi / 2)
        out["b_inst"] = np.sin(u * np.pi / 2)
        # A 鼓:BASS_SWAP_A_DRUM_UNLOAD 之前满功率,之后平滑退到交接点为零
        out["a_drums"] = 1.0 - _smoothstep(
            np.clip((u - BASS_SWAP_A_DRUM_UNLOAD)
                    / max(beat - BASS_SWAP_A_DRUM_UNLOAD, 1e-6),
                    0.0, 1.0))
        # B 鼓:从 BASS_SWAP_B_DRUM_RAMP 开始渐入,交接点前只到一部分
        # (晚到的低频内容由 render 的高通滤波扣着),交接点后满功率。
        out["b_drums"] = _smoothstep(
            np.clip((u - BASS_SWAP_B_DRUM_RAMP)
                    / max(beat - BASS_SWAP_B_DRUM_RAMP, 1e-6),
                    0.0, 1.0))
        # 人声:A 在 BASS_SWAP_A_VOCAL_OUT 前淡完(让位给 B 的 phrase 头),
        # B 在 BASS_SWAP_B_VOCAL_RAMP 内到达满功率 —— 短幅避免「咔」。
        out["a_vocal"] = np.clip(
            1.0 - _smoothstep(u / BASS_SWAP_A_VOCAL_OUT), 0.0, 1.0)
        out["b_vocal"] = _smoothstep(
            np.clip(u / BASS_SWAP_B_VOCAL_RAMP, 0.0, 1.0))
        swap_span, drum_span = 0.14, 1.0   # 低频在交接点快速换边,鼓不走统一逻辑
    elif mode == "drum_bridge":
        # B 的鼓从窗口起点就满功率(A 的旋律还在响),两套鼓叠半程
        out["a_inst"] = np.cos(u * np.pi / 2)   # A 旋律层全程慢淡
        out["b_inst"] = np.sin(u * np.pi / 2)   # B 旋律层全程慢升
        # 鼓:B 鼓从起点满,叠着 A 的鼓(A 鼓全程慢淡)
        out["a_drums"] = np.cos(u * np.pi / 2)
        out["b_drums"] = np.ones(n, dtype=np.float64)
        # 人声在窗口中点换边。
        va = np.clip(u / swap, 0.0, 1.0)
        vb = np.clip((u - swap) / (1.0 - swap), 0.0, 1.0)
        out["a_vocal"] = np.cos(va * np.pi / 2) * out["a_inst"]
        out["b_vocal"] = np.sin(vb * np.pi / 2) * out["b_inst"]
        swap_span, drum_span = 0.22, 1.0   # 低频中等换边,鼓全程叠(B 满功率)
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
        # 紧切:A 已让出舞台(A 的鼓停了才用这个手法),B 的人声直接
        # 在 phrase 头起来 —— 不再等窗口过半,否则会把 B 的开头整句吃掉。
        out["a_inst"] = np.cos(u * np.pi / 2)
        out["b_inst"] = np.sin(u * np.pi / 2)
        out["a_vocal"] = np.clip(
            1.0 - _smoothstep(u / BASS_SWAP_A_VOCAL_OUT), 0.0, 1.0)
        out["b_vocal"] = _smoothstep(
            np.clip(u / BASS_SWAP_B_VOCAL_RAMP, 0.0, 1.0))
        swap_span, drum_span = 0.15, 0.25
    elif mode == "echo_throw":
        # 旧手法名兼容:干声完整归零,仅人声wet可越过窗口接缝。
        out["a_inst"] = np.cos(u*np.pi/2)
        out["b_inst"] = np.sin(u * np.pi / 2)
        # A 人声:ECHO_THROW_VOCAL_HOLD 前完整,之后快速衰减到 0
        voc_fade = np.clip(
            (u - ECHO_THROW_VOCAL_HOLD) / max(.5 - ECHO_THROW_VOCAL_HOLD, 1e-6),
            0.0, 1.0)
        out["a_vocal"] = 1.0 - _smoothstep(voc_fade)
        out["b_vocal"] = _smoothstep(np.clip((u-.5)/.15, 0.,1.))
        swap_span, drum_span = 0.30, 0.55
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
    k = int(beat * n)
    if body_end < 1.:
        swap_span = body_end / 8.  # 四小节旋律交出后，低频只用两拍换边
    elif low_swap is not None and low_swap != beat:
        swap_span = 2. * (1. - low_swap)
    if low_span is not None:
        if not np.isfinite(low_span) or not 0. < low_span <= 1.:
            raise ValueError('低频交接宽度必须在窗口内')
        swap_span = low_span
    w = max(int(swap_span * n), 1)
    center = k if low_swap is None else int(low_swap * n)
    ramp = _smoothstep((np.arange(n) - (center - w / 2)) / w)
    out["a_bass"] = np.sqrt(1.0 - ramp)
    out["b_bass"] = np.sqrt(ramp)

    # 鼓:drum_bridge / bass_swap 已在上面单独设置各自的分层包络;
    # 其余模式用统一的换边。
    if mode not in ("drum_bridge", "bass_swap", "vocal_handoff", "vocal_over_beat", "vocal_echo_out"):
        wd = max(int(drum_span * n), 1)
        rampd = _smoothstep((np.arange(n) - (k - wd / 2)) / wd)
        out["a_drums"] = np.sqrt(1.0 - rampd)
        out["b_drums"] = np.sqrt(rampd)
    if b_delay > 0.0:
        # 延后的是 B 整段音源,前置样本由 render 补零;包络使用同一条时间轴。
        bu = np.clip((u - b_delay) / max(1.0 - b_delay, 1e-6), 0.0, 1.0)
        out["b_inst"] = np.sin(bu * np.pi / 2)
        if hold_a_inst_until_b:
            # 专业 DJ 等功率托底：B 旋律尚未进场前保持 A 旋律满功率，B 入场后等功率交接，消除 -1.6 dB 中频凹坑
            out["a_inst"] = np.cos(bu * np.pi / 2)
        unload = max(BASS_SWAP_A_DRUM_UNLOAD, b_delay)
        out["a_drums"] = 1.0 - _smoothstep((u - unload) / max(beat - unload, 1e-6))
        out["b_drums"] = _smoothstep((u - b_delay) / max(beat - b_delay, 1e-6))
        out["b_vocal"] = _smoothstep((u - b_delay) / max(0.03 * sr / n, 1e-6))
    if b_vocal_pickup > 0.0:
        # 只补回小节线前已经开始的词句。鼓/低频/旋律仍在原来的拍位进场,
        # 80ms 的淡入位于检测到的起音前空隙内,不把首字做成长淡入。
        out["b_vocal"] = _smoothstep(
            (u - b_delay + b_vocal_pickup) / max(.08 * sr / n, 1e-6))
    if b_vocal_start is not None:
        out['b_vocal'] = _smoothstep((u-b_vocal_start)/max(.08*sr/n, 1e-6))
    if a_vocal_end is not None:
        # 保留最后一个可检测到的词,只在它后面的持续空隙内关掉人声。
        out["a_vocal"] = 1.0 - _smoothstep(
            (u - a_vocal_end) / max(0.08 * sr / n, 1e-6))
    if melody_span < 1.0:
        begin = max(b_delay, swap-melody_span/2.)
        end = min(1., swap+melody_span/2.)
        progress = _smoothstep((u-begin)/max(end-begin, 1e-6))
        out['a_inst'] = np.cos(progress*np.pi/2.)
        out['b_inst'] = np.sin(progress*np.pi/2.)
    if instrumental_handoff:
        # 已反馈拥挤的曲对:先收掉 A 旋律,以鼓承接,再引入 B 旋律。
        # fade=4 时各用半小节;两套旋律不在中点各带 -3dB 长期叠着。
        width = .125
        out["a_inst"] = 1.0 - _smoothstep((u - b_delay) / width)
        out["b_inst"] = _smoothstep((u - max(swap, b_delay + width)) / width)
    if body_end < 1.:
        # 旧鼓比旋律留得久。保持原来的四小节旋律曲线，末尾只交接节奏。
        if not 0. <= b_delay < body_end < beat < 1.:
            raise ValueError('旋律必须在节奏交接前完成')
        out['a_inst'] = np.cos(np.minimum(u/body_end, 1.) * np.pi/2.)
        out['b_inst'] = np.sin(np.clip((u-b_delay)/(body_end-b_delay), 0., 1.) * np.pi/2.)
        # 新歌暂无重鼓时，让上部打击乐先换手。低频的等功率交接只占两拍。
        bar = body_end / 4.
        drums = _smoothstep(1. + (u-beat)/bar)
        out['a_drums'], out['b_drums'] = 1. - drums, drums
    return out


def apply(stems: dict[str, np.ndarray], side: str, env: dict[str, np.ndarray],
          n: int) -> np.ndarray:
    """按包络把一侧的四轨合成回一条音频。

    四轨各有自己的包络:人声不重叠(一次只有一个主唱)、低频换边(一次只有
    一边的 808)、鼓较快交接(避免两套鼓型长时间叠着)、`other`(旋律层)
    跟着整轨走;已反馈拥挤的曲对可通过 instrumental_handoff 分开交出旋律。
    """
    return (stems["vocals"][:n] * env[f"{side}_vocal"][:n, None]
            + stems["bass"][:n] * env[f"{side}_bass"][:n, None]
            + stems["drums"][:n] * env[f"{side}_drums"][:n, None]
            + stems["other"][:n] * env[f"{side}_inst"][:n, None]).astype(np.float32)


def split_low_high(audio: np.ndarray, sr: int,
                   hz: float = BASS_XOVER_HZ) -> tuple[np.ndarray, np.ndarray]:
    """离线零相位LR4幅度响应,互补高通保证low+high逐样本重构。

    二阶Butterworth前后向滤波得到四阶幅度响应,不引入因果LR4的全通相移。
    高通由原声减低通得到,避免量化误差在接缝累积;两端对称扩展减少瞬态。
    """
    dry = np.asarray(audio, dtype=np.float64)
    if len(dry) < 4:
        return np.zeros_like(dry), dry.copy()
    sos = signal.butter(2, hz, fs=sr, output='sos')
    low = signal.sosfiltfilt(sos, dry, axis=0, padlen=min(len(dry)-1, int(.1*sr)))
    return low, dry-low


def late_beat_center(sb, sr, plan, rhythm_swap):
    """第六小节第一拍已是重鼓时，提前一拍换边，完整放出新鼓的起音。"""
    bar, fade = plan['b_bar'], plan['fade']
    pos = rhythm_swap * fade * bar - plan.get('b_delay_sec', 0.)
    # 在补零之前用新鼓的真实配平检测，包含略早于小节线的 kick。
    start = round((pos - bar/8)*sr)
    stop = round((pos + bar/4)*sr)
    low, _ = split_low_high(sb['drums'][start:stop], sr)
    if len(low) and np.mean(low**2) > 10.**(-21./10.):
        return rhythm_swap - .25/fade
    return rhythm_swap


def bass_release(sa, sb, sr, plan, carry_gain, rhythm_swap):
    """延留后接入轻伴奏时，旧低音随首句渐退，避免整小节的低音突然消失。"""
    bar, delay = plan['b_bar'], plan.get('b_delay_sec', 0.)
    pivot = rhythm_swap * plan['fade'] * bar
    entry = plan.get('vocal_entry') or {}
    if (plan.get('accepted_recipe_reused') or not plan.get('hybrid_low')
            or entry.get('evidence') != 'phrase_catalog' or 'swap' in plan):
        return 0.
    def level(stems, start, duration, gain):
        a, b = round(start*sr), round((start+duration)*sr)
        mix = sum(stems[k][a:b] for k in ('drums', 'bass', 'other'))
        if len(mix) < b-a-1 or len(mix) < 8:
            return np.nan, np.nan
        low, _ = split_low_high(mix, sr)
        return 10.*np.log10(1e-12 + np.array([np.mean(low**2), np.mean(mix**2)]) * gain**2)

    rate = plan['ratio']
    if plan.get('body_bars') == 4 and plan['fade'] == 6:
        # 旋律已经交给 B。A 继续走拍，但给新歌独唱的部分让出少量低频。
        start = 3*bar
        prev, _ = level(sa, start*rate, bar*rate, carry_gain)
        new, _ = level(sb, start-delay, bar, 1.)
        if prev > -20. and prev-new > 8.:
            return -float(min(3., .4*(prev-new-8.)))
        return 0.
    if (plan['fade'] != 4 or rhythm_swap != .75 or delay != bar
            or entry['phrase_end_sec'] - plan['b_start'] + delay > pivot - bar):
        return 0.
    prev, full = level(sa, (pivot-bar)*rate, bar*rate, carry_gain)
    new, after = level(sb, pivot-delay, bar, 1.)
    if prev-new > 10. and full-after > 5.:
        return -float(min(5., .4*(prev-new), full-after-2.))
    return 0.


def requested_low_handoff(plan, default):
    """局部试听可单独指定低频小节线和短包络，鼓、主唱及旋律保持原时序。"""
    if 'low_handoff_bars' not in plan:
        return default, None
    if plan.get('accepted_recipe_reused') or not plan.get('hybrid_low'):
        raise ValueError('低频试听不能覆盖认可配方，且需要混合分轨')
    window = plan['fade'] * plan['b_bar']
    at = plan['low_handoff_bars'] * plan['b_bar']
    width = plan.get('low_fade_sec', .08)
    if (not np.isfinite([at, width, window]).all() or window <= 0.
            or not plan.get('b_delay_sec', 0.) <= at < window
            or at <= 0. or not 0. < width <= plan['b_bar']/2.):
        raise ValueError('低频交接必须在 B 实际入场后的小节线上，淡化不超过半小节')
    if abs(plan['low_handoff_bars'] - round(plan['low_handoff_bars'])) > 1e-6:
        raise ValueError('低频交接必须在小节线上')
    return at/window, width/window


def bass_handoff(sb, sr, plan, rhythm_swap, release_db):
    """轻鼓已接手而贝斯尚未出现时，旧低频在末小节单独退完。"""
    if (release_db >= 0. or plan['fade'] != 4 or rhythm_swap != .75
            or plan.get('accepted_recipe_reused') or not plan.get('hybrid_low')):
        return rhythm_swap
    size = round(plan['b_bar']*sr)
    if not size or len(sb['drums']) < size:
        return rhythm_swap
    drums = np.mean(sb['drums'][-size:]**2)
    bass = np.mean(sb['bass'][-size:]**2)
    if 10.**(-35./10.) <= drums < 10.**(-21./10.) and bass < 10.**(-42./10.):
        return .875
    return rhythm_swap


def downbeat_bass_trim(ramp, sa, sr, plan, carry_gain):
    """A 的低频恰在交接第一拍从整小节休止中返回，B 此时还没进场。"""
    from autodj.handoff import short_peak_audio

    bar = plan['b_bar']
    n = round(bar * plan['ratio'] * sr)
    if (not plan.get('hybrid_low') or plan.get('accepted_recipe_reused')
            or plan.get('b_delay_sec', 0.) < bar or plan.get('b_vocal_start_sec') is None
            or plan['b_vocal_start_sec'] < bar or len(ramp) < max(2*n, 4*sr)
            or (plan.get('vocal_entry') or {}).get('evidence') != 'phrase_catalog'):
        return 0.
    back = sum(sa[k][:n] for k in ('drums', 'bass', 'other')) * carry_gain
    if len(back) != n:
        return 0.
    low, _ = split_low_high(np.concatenate((ramp[-2*n:], back)), sr)
    prior, rest, now = 10.*np.log10(1e-12 + np.mean(low.reshape(3, -1)**2, axis=1))
    if min(prior, now) < rest+12. or now < -20.:
        return 0.
    # 只修正整混也有的抬升。保留第一拍的重音，B 的首字不参与衰减。
    rise = short_peak_audio(back, sr) - short_peak_audio(ramp[-4*sr:], sr)
    return -float(np.clip(rise - 2., 0., 3.)) if rise > 3. else 0.


def returning_bass_trim(sa, sb, sr, plan, carry_gain, rhythm_swap):
    """A 的低音停一小节又在 B 开口时猛然回来，按整小节让位一次。

    两侧都已做歌曲与分轨配平。B 尚未补零，A 的小节长度按实际速度折算。
    只处理低音恰好回归一小节便要换边的情况，不追踪单个瞬态。
    """
    delay = plan.get('b_delay_sec', 0.)
    bar = plan['b_bar']
    phrase = plan.get('vocal_entry') or {}
    if (not plan.get('hybrid_low') or plan.get('accepted_recipe_reused')
            or 'swap' in plan or plan['tech'] not in ('vocal_handoff', 'bass_swap')
            or phrase.get('evidence') != 'phrase_catalog' or plan.get('entry_uncertain')
            or delay < bar or abs(rhythm_swap*plan['fade']*bar-delay-bar) > 1e-6
            or not 0. <= phrase['source_sec'] - plan['b_start'] <= bar / 2.):
        return 0.

    def low_db(stems, start, length, gain):
        n = round(sr * length)
        begin = round(sr * start)
        segment = sum(stems[k][begin:begin+n] for k in ('drums', 'bass', 'other'))
        if n < 4 or len(segment) < n:
            return np.nan
        low, _ = split_low_high(segment, sr)
        return 10.*np.log10(max(np.mean(low**2)*gain**2, 1e-12))

    speed = plan['ratio']
    before = low_db(sa, (delay-bar)*speed, bar*speed, carry_gain)
    back = low_db(sa, delay*speed, bar*speed, carry_gain)
    if not (before < -24. and back > before + 12.):
        return 0.
    incoming = low_db(sb, 0., bar, 1.)
    if not (incoming > -24. and back > incoming + 5.):
        return 0.
    return float(max(-6., incoming + 1. - back))


def apply_hybrid(stems: dict[str, np.ndarray], side: str,
                  env: dict[str, np.ndarray], n: int, sr: int,
                  swap: float = .5, carve_db: float = 0., *,
                  return_trim_db: float = 0., return_at: float = 0.,
                  release_db: float = 0.) -> np.ndarray:
    """所有非人声低频共用换边包络,808在哪个分轨都不能绕过低频交接。"""
    total_low = np.zeros_like(stems['vocals'][:n], dtype=np.float64)
    upper = np.zeros_like(total_low)
    for name in ('bass', 'drums', 'other'):
        low, high = split_low_high(stems[name][:n], sr)
        total_low += low
        if name == 'drums':
            if side == 'b':
                high = drums_open(high, sr, handoff=swap)
            gain = env[f'{side}_drums']
        else:
            gain = env[f'{side}_inst']
            if name == 'other' and side == 'a' and carve_db > 0.:
                high = carve_other(high, sr, env, carve_db)
        upper += high * gain[:n, None]
    if side == 'a' and return_trim_db < 0.:
        # 第一拍即回归时从原声平滑接入，其余情况利用回归前的空隙收低。
        t = np.arange(n) / sr
        progress = _smoothstep((t / return_at - .5)*2. if return_at > 0. else t/.04)
        total_low *= (10.**(return_trim_db * progress / 20.))[:, None]
    if side == 'a' and release_db < 0.:
        progress = _smoothstep((np.arange(n)/(n*swap)-.25)/.75)
        total_low *= (10.**(release_db * progress / 20.))[:, None]
    return (stems['vocals'][:n]*env[f'{side}_vocal'][:n, None]
            + total_low*env[f'{side}_bass'][:n, None] + upper).astype(np.float32)


def carve_other(audio: np.ndarray, sr: int, env: dict[str, np.ndarray],
                 db: float = 2.) -> np.ndarray:
    """两旋律重叠时对退出侧300–2500Hz最多轻收2dB,起止精确回到干声。"""
    if len(audio) < 4 or db <= 0.:
        return audio
    sos = signal.butter(2, [300., min(2500., sr*.45)], btype='bandpass', fs=sr, output='sos')
    band = signal.sosfiltfilt(sos, audio, axis=0, padlen=min(len(audio)-1, int(.05*sr)))
    overlap = 4.*env['a_inst'][:len(audio)]**2*env['b_inst'][:len(audio)]**2
    return audio-(1.-10.**(-db/20.))*band*overlap[:, None]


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


def vocal_echo_wet(vocals: np.ndarray, sr: int, beat: float,
                    tail_sec: float = 0., taps: int = 3, decay: float = .4) -> np.ndarray:
    """只接收已按收尾包络处理的人声。逐拍带通衰减,尾部可延续到下一首。

    返回纯wet,不带dry。调用方不能把整混传进来,也不能在region边界截掉返回值。
    """
    n = len(vocals)
    wet = np.zeros((n+int(round(tail_sec*sr)), vocals.shape[1]), dtype=np.float64)
    if n < 4 or not np.any(vocals):
        return wet.astype(np.float32)
    sos = signal.butter(2, [350., min(3500., .45*sr)], fs=sr, btype='bandpass', output='sos')
    delayed = vocals.astype(float)
    step = max(1, int(round(beat*sr)))
    # 只甩最后一拍的尾词,不复制整段verse。淡入在截取窗内抹掉取样边缘。
    active = np.flatnonzero(np.max(np.abs(delayed),axis=1)>1e-7)
    if not len(active):
        return wet.astype(np.float32)
    end = int(active[-1])+1
    begin = max(0, end-step)
    seed = np.zeros_like(delayed)
    seed[begin:end] = delayed[begin:end]
    edge = min(end-begin, max(1,int(.01*sr)))
    seed[begin:begin+edge] *= _smoothstep(np.linspace(0.,1.,edge))[:,None]
    delayed = seed
    for k in range(1,taps+1):
        delayed = signal.sosfilt(sos,delayed,axis=0)
        shift = step*k
        count = min(n,len(wet)-shift)
        if count <= 0:
            break
        # 轻微交替声像,保持主唱中心干声不动。
        pan = np.array([1., .8] if k%2 else [.8, 1.])
        wet[shift:shift+count] += delayed[:count]*decay**k*pan[None,:]
    edge = min(len(wet),max(1,int(.1*sr)))
    wet[-edge:] *= (1.-_smoothstep(np.linspace(0.,1.,edge)))[:,None]
    return wet.astype(np.float32)


def duck_bass(audio: np.ndarray, sr: int) -> np.ndarray:
    """把一侧的低频整体切掉。用在 B 进场的前半段:B 先只带上半段进来,
    低频等交接点再换 —— 这样两个 808 不会同时在响。"""
    return signal.sosfilt(_sos("highpass", BASS_XOVER_HZ, sr), audio, axis=0
                          ).astype(np.float32)


def drums_open(audio: np.ndarray, sr: int, handoff: float = BASS_SWAP_HANDOFF,
               blocks: int = 48) -> np.ndarray:
    """bass_swap 的时变高通:B 的鼓在前段只留高频(hat / percussion),
    到交接点把低频(主 kick)打开。

    包络只能控制「B 鼓大概多响」,真正决定 kick 有没有进来的是滤波:
    从 BASS_SWAP_HP_CLOSE_HZ 开始,smoothstep 后按平滑曲线落到
    BASS_SWAP_HP_OPEN_HZ —— 交接点前 B 的主 kick 确实还没被听见,哪怕 B 的
    鼓包络已经在渐入。分块换系数、滤波器状态连着传,块界上不会咔。
    """
    if len(audio) < blocks * 8:
        return audio
    out = np.empty_like(audio)
    edges = np.linspace(0, len(audio), blocks + 1).astype(int)
    u = np.linspace(0.0, 1.0, blocks)
    knee = min(0.35, handoff * 0.7)          # 之前保持高切
    t = np.clip((u - knee) / max(handoff - knee, 1e-6), 0.0, 1.0)
    freqs = (BASS_SWAP_HP_CLOSE_HZ
             * (BASS_SWAP_HP_OPEN_HZ / BASS_SWAP_HP_CLOSE_HZ)
             ** _smoothstep(t))
    zi = None
    for k in range(blocks):
        sos = _sos("highpass", float(freqs[k]), sr)
        if zi is None:
            zi = signal.sosfilt_zi(sos)[:, :, None] * audio[0]
        seg, zi = signal.sosfilt(sos, audio[edges[k]:edges[k + 1]], axis=0, zi=zi)
        out[edges[k]:edges[k + 1]] = seg
    # 70Hz 高通仍有相位/波形变化,不能在窗口末尾直接切回未滤波的 b_tail。
    # 低频交接之后平滑旁路,最后一个样本完全回到原声;前半仍只露 percussion。
    position = np.arange(len(audio), dtype=float) / max(len(audio) - 1, 1)
    dry = _smoothstep((position - handoff) / max(1.0 - handoff, 1e-6))
    out = out * (1.0 - dry[:, None]) + audio * dry[:, None]
    return out.astype(np.float32)
