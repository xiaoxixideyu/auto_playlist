# AGENTS.md

自动 DJ:把一批歌混成一条连续音轨。每首只用一个片段,片段之间用分轨过渡。

`PLAN.md` 是需求与冲刺计划。这份文件记录**做下来才知道的东西** —— 已经验证为
死路的方案、不变式、检查流程。重新发现这些的代价很高,先读完再动手。

## 跑起来

v70 默认在排序前筛查本批律动和伴奏。只查清单可用
`.venv/bin/python -m autodj.cli music_sum_wav --select-only -o out/check.wav`。
按旧选段重放时用 `tools/replay_mix.py --curate`，完整命令见 [v70](docs/v70-mix.md)。

```bash
.venv/bin/python -m autodj.cli music_wav -o out/playlist_v20.wav --minutes 20
```

首次运行含音源分离(11 首约 4 分钟),之后走 `.cache/`。素材在 `music_wav/`。

## 架构

```
analyze/beats.py    节拍网格(beat_this)。已验证:11 首对齐度 1.74~3.16,错位对照 0.93~2.70
analyze/stems.py    Demucs 分离 + FLAC 缓存。只存 vocals/bass/drums,other 用减法还原
analyze/curves.py   逐小节曲线:vocal / energy / percentile / rms_db / vocal_db / bass_db / drums_db
pipeline.py         串起分析并缓存，算法源码参与版本计算
style.py            在候选片段上比较鼓型和伴奏，再检查筛后曲库的速度邻居
clip.py             选段 + 排序 + 情绪曲线
blend.py            分轨过渡的包络与效果
render.py           渲染。plan_set → plan_all → render
```

## 已验证的死路 —— 不要重走

**1. 语义分段(MSAF)不可用。** 11 首里切出 7 段 chorus、6 秒的碎片段,breakdown
全部漏检,还要在 `.venv` 里手工打四处 scipy 补丁(重装即失效)。已删除
`analyze/structure.py`。改用连续曲线代替分类。

**2. 「人声重叠」不是用户听到的毛病。** 十九个候选指标在用户给过答案的五处过渡上
**全部**分不开好坏(`tools/metric_search.py`)。最有信息量的一条:换用真正的人声轨
之后,用户说好的那处(#9)重叠得**最多**。继续调这个指标只是在拟合五个点。

失败的候选:HPSS 谐波 200-3500Hz 占比(单曲内部几乎是直线,量的是混音亮度,
不是有没有人在唱)、人声轨重叠、调性冲突、鼓点相位、频谱抢位、中频掩蔽、能量错配。

**3. 中置提取走不通。** 本批有几首实质是单声道(Wanna Kick It 的 side/mid 只有
0.0036,人声频段 0.000),而它正好出现在用户说好的那两处过渡里。

**4. 增益混淆过的假阳性。** `mid_min` 一度看起来分得开(+2.98 dB)。查下去它量的是
母带响度,而渲染的 gain staging 正好把那个抹平 —— 乘上真实增益后间隙变成 −0.68。
**任何电平类指标都必须先乘上 `_match_gains` 的输出再比。**

**5. 「响的时候多响」解释不了音量差。** 短时 LUFS 90 分位在那一对上方向是反的
(In My Feelings 比 Mrs Officer 还高 0.76 dB)。

**6. 逐首增益按人声加权(VOCAL_WEIGHT=0.5)更糟,已回退到 0。** 渲出来
In My Feelings 的整混变成全场最响(−8.1 dB)而人声仍是全场最轻(−23.2 dB)——
推人声把它的 808 一起推上去了,一处整混跳 +10.4 dB。扫参数时把「整混极差」和
「人声极差」当成同等重要取最小值是错的:某首人声轻 3 dB 只是不够突出,
过渡处整混跳 10 dB 是明显的切歌,代价不对称。

**7. 「鼓先接」的行不直接「B 的鼓满功率压进来」。** v45 的 drum_bridge 让 B 的
整套 kick/snare/hat 从 crossfade 第 0 秒就满功率参与,和 A 的两套鼓长期叠,
连起来就是「更平滑一点的切歌」,后段 7 连 drum_bridge 被用户否掉。换成
`bass_swap`:B 的鼓在窗口前半只经过时变高通(只剩高频 percussion),主 kick /
bass 到交接点才入场 —— 一次只让一套「低频主体」在响。别再回到「B 鼓全程
满增益」的写法,也别因为 bass_swap 加了滤波就把别处也该做滤波的逻辑一起铺
上去。只在确实需要的交接层加效果器。

**8. 手法选型不能只看「能否接」。** 「两边鼓都在响、电平匹配、在乐句头」这些
判据几乎恒真,只会把一切过渡都送进同一个兜底分支。要看的是 B 这个 phrase 头
里**有什么**(人声起音 / 纯鼓 / 空拍),以及 A 的鼓这时**在不在响**。在响就得
分层让 B 进来,不在响才能让 B 干脆落地。

## 1:28 的毛躁是源素材,不是渲染

v17 成品 88s 处与源素材逐样本对比,残差 −95.7 dBFS;对照组(源素材乘同一增益、
只做一次 16-bit 重量化)也是 −95.7 dBFS,一致到 0.1 dB。**渲染在那里是透明的。**
素材侧:全批 50~67 kbps AAC,99% rolloff 在 12 kHz,11 首里 9 首 peak=1.0000
(ONLY ONE 有 9222 个样本触顶)。过渡逻辑改不动这个。查这类问题用
`tools/source_vs_mix.py`,**必须带对照组**。

## 不变式与坑

**`cur_origin`** = 当前末尾那首歌的本地时刻 0 落在成品的第几秒。拿歌曲本地时间轴
直接定位成品位置是错的:成品持续增长,而每首的尾巴都被变速过,两个时间轴不重合。

**片段至少 `MIN_BARS = 28` 小节。** 要放得下进场 crossfade + ramp + 退场
crossfade + 尾部余量。一个 8 小节的片段配 6 小节的 crossfade,退出点会被排到进场点
**之前**,成品的过渡时刻不再单调递增(v18 第一版静默产出过 2:58 之后接 2:38)。
`render` 里有断言防这个,别拆。

**「有高能段」要用窗口均值,不能要求每一小节都过线。** `percentile` 是曲内排名,
>0.7 的小节按定义只占三成而且常常散落,要求连续 8 小节全部过线在这批素材上经常
一个都找不到,于是掉进退化分支选出碎片。

**ramp 必须一次 timemap 算完。** 早期版本切成几百个小片各自变速再拼 —— rubberband
每次只看到 60ms,不够判断 transient,25 秒里留下 400 个拼接点,听感毛躁卡顿。

**crossfade 长度不跟着 ramp 长度走。** 为了摊薄 13% 变速把 ramp 拉到 16 小节时,
crossfade 曾跟着变成 54 秒,而那恰恰是两套鼓两个人声叠在一起的窗口,越长越浑。
ramp 该长就长(那段只有 A 在响),crossfade 保持 4~8 小节。**例外是
phrase_drop**:它本来就是「A 整句收掉、B 直接落下」的一拍,2 小节淡入是手法
的一部分,不是退化 —— `_pick_technique` 按条件定 fade,别在别处按统一长度覆盖。

**电平静止期判断要加窗内地板,不能只看 crossfade 那几小节。** 人耳按十几秒判,
fade 窗常落在一小段安静嘴上(实测窗内 −26.7dB、之后 10 秒 −11.9dB)。
`_measure`/`_measure_after` 的窗至少 `LEVEL_WINDOW_SEC`=12 秒,选锚点、补偿、
进入点判据用同一个口径(否则三处各量各的又对不上)。

**A 侧退出点电平量退出点«之前»的尾巴,不量整个长窗。** 窗口拖长会把前 12 秒
的正常电平混进中位数,把「A 的尾巴在往下走」整个藏掉 —— 三处 +7dB 失败里两处
就是 A 死尾巴:窗口 −22dB、之前 10 秒只有 −12dB。而 B 侧补偿量 **crossfade
之后**那一段(verify 的 after 窗):耳朵在混音落定后第一个持续接到的电平,
crossfade 里 A 还在响,量化进去反而看不见安静段。

**进入点判据里不能说「整首最后一个小节有 rap」就够。** Redbone:人声中位
−24.8dB、全曲只有两小节勉强过线,按 `bars_in(t, t+p)` 的时间窗量会被 10ms 级
的 bar 周期抖动(3.0000→3.0100)多吃进下一个小节,把过线小节刷掉,函数一路走到
片段最后 —— 离 clip.end 只剩 3 秒。**量单个起始小节用 `take(t, 1)`,不是
`bars_in(t, t+p)`;** 且进入点之后必须剩 `MIN_ENTRY_TAIL_BARS` 小节给退场。

**2026 年 12 月 15 日用户明确取消预告。** 后一首只在正式衔接时连续进入。
旧参数 `tease` 与历史 cue 的预告字段仅为兼容保留。不能为了取消插播而删掉
`b_vocal_pickup_sec`，它补的是紧接正文的抢拍字头。按录音指纹与真实播放窗口
检查首句，见 `tools/check_vocal_phrases.py`。历史版本记录中的预告方案均已停用。

**低频交接时在响的那一侧给满增益。** 两侧各自 equal-power 淡化会让交接点的低频
总和掉到 0.707,听感是「过渡时低音陷了一下」。

**Demucs 只接受 44100。** 而且要传已解码的数组,不能让它自己读文件 —— 它会重采样
补零,结果和手上的数组差几百个样本,「原混减人声」就不精确了。

**rubberband 会吃掉电平,变速后必须把 RMS 拉回去(`_restore_level`)。** 这是
「过渡处能听出切歌」的真正病因,查了七版才找到,别把它改掉:

```
                  倍率 0.90  0.98  1.10
Mrs Officer            -2.83 -2.83 -2.78 dB
In My Feelings         -2.72 -2.75 -2.76 dB
Wanna Kick It          -0.36 -0.36 -0.37 dB
```

损失和**拉伸幅度无关**(0.90 与 1.10 掉一样多),只随**素材**变(2.8 vs 0.36 dB)。
所以既不是拉伸的副作用,也不能用常数补偿 —— 只能逐段量再拉回。

这一条解释了三件之前说不通的事:
- v17~v27 每个版本、**每一处**过渡的电平跳变全是正的 —— A 的尾巴总要过 ramp,
  B 从来不过
- 六种不同的锚点判据都修不动那处 +8.6dB —— 差的不是窗口的选择
- 实测 14:27:A 的素材在自己时间轴上是 -13.5dB(和本曲中位一致),
  成品的 ramp 段却只有 -22.8dB

**教训**:过渡处电平不对时,先排查渲染链路有没有引入增益,再去动选点逻辑。
判断方法是拿同一段素材在「本地时间轴」和「成品」上各量一次 —— 两者该相等。

**电平不能用整段 RMS,要用中位数。** 窗口里 4 秒响 6 秒近乎静音时,整段 RMS 被响的
那部分支配。实测 In My Feelings 退出点前 10 秒整段 RMS 报 −18.4 dB,而后 6 秒实际
只有 −29 dB —— 渲染据此以为两侧只差 0.4 dB,成品跳了 +4.6 dB。

**`verify_mix` 的跨度要用 `b_window` 的长度**,不是 `bars`(那是 ramp 长度,
v18 一处差 39 秒,量到的「之后」其实还在 crossfade 中间)。

**`_level_of` 和 `_match_gains` 的口径必须一致。** 否则逐首增益按一个量把歌推上去,
过渡处的补偿又按另一个量把那份推力抵掉(v19 有两处补偿因此顶到 ±6 dB 上限)。

**分段补偿不要退回到 0。** 两首的电平差往往是整段性的,退回去等于把差异原样放回来
—— 用户原话是「音量差别大**且持续时间长**就能听出切歌」。现在 32 小节内只退 40%。

## 检查流程

改完渲染必须四项全过:

```bash
.venv/bin/python tools/verify_mix.py out/playlist_vN.wav      # 单调/削波/断层/锚点/电平跳变
.venv/bin/python tools/verify_mix.py out/playlist_vN.wav --score  # 同上 + 量化分数段(电平跳变 max/mean/p90、手法熵、预告间隔、变速分布)
.venv/bin/python tools/grid_audio_check.py                     # 网格对齐度 vs 错位对照
.venv/bin/python tools/synth_check.py                          # 合成信号上的摆位,带错位对照
.venv/bin/python tools/check_anchors.py out/playlist_vN.cue.json
.venv/bin/python tools/calibrate_from_choices.py               # 用 out/audition/choices.json 校验手法规则,改了 _pick_technique 必跑
.venv/bin/python -m unittest discover -s tests                 # 不变式回归 + music_test_wav 端到端 smoke test
```

`verify_mix --score` 在 pass/fail 之外追加量化分数段:电平跳变 max/mean/p90、
手法多样性熵、预告间隔、变速幅度。改常量时跑两版对比分数,看趋势而不是
只看通过/不通过(一次 pass/fail 看不出"好一点还是差一点")。

`calibrate_from_choices.py` 读 `audition_transition.py --choose` 记下的偏好,
对每对 A→B 复跑 `plan_transition`(渲染真正用的入口,不复制 `_pick_technique`
逻辑),对比用户选的手法 vs 渲染选的。**目前只有 1 个标注点,改手法规则前
先跑它确认没翻车,等标注多了再当回归基线。**

诊断工具:`level_audit.py`(整场电平/人声摊开)、`anchor_trace.py`(某处过渡的候选表)、
`level_window_check.py`(两处测量对齐)、`metric_search.py`(候选指标筛选)、
`source_vs_mix.py`(成品 vs 源素材)、`audition_transition.py`(给一对素材渲染
全部手法候选供试听)。

**检查器不要复制被测逻辑。** `check_anchors.py` 曾自己算了一遍锚点、漏掉能量匹配,
于是报出渲染从未用过的窗口。一个和被测对象说不上话的检查器,给出的结论没有意义。
`calibrate_from_choices.py` 直接调 `plan_transition`,`verify_mix` 读 cue 里的
`a_window`/`b_window` 而非重算 —— 同一原则。

**每个指标都要有对照组。** 合成 click track 上任何指标都好看,那说明不了什么。

## 缓存自动失效

`pipeline.py` 把算法函数的源码 hash 进版本号(`_algo_version`)。改了
`compute_curves` / `analyze_beats_file` 等函数的实现,源码 hash 变 → 版本号变
→ 旧 `.cache/` 自动失效,**不必再手工 +GRID_VERSION / +TRACK_VERSION**。
`GRID_VERSION` / `TRACK_VERSION` 仍作 base(语义版本),hash 叠加在上面。

例外:`inspect.getsource` 在 REPL / 编译环境里可能失败,这时退回纯 base
版本号 —— 宁可不自动失效,也不要把渲染堵死。

## 用户反馈记录(唯一的 ground truth)

来自 v16/v17 的试听,`tools/inspect_curves.py` 里编码了五处:

| 评价 | 过渡 | 原话 |
|---|---|---|
| 坏 | Mrs Officer → Save Yours | 不自然,人声鼓点都在打架 |
| 坏 | Save Yours → Beat Switch | 依旧人声打架 |
| 好 | MILLION → Wanna Kick It | 衔接得很不错 |
| 好 | Wanna Kick → Ice Frozen | 虽然人声重叠了但没打架的感觉 |
| 中 | ONLY ONE → Luh Kel | 一般般,B 鼓点重 A 结尾舒缓 |

对 v18 的反馈:**衔接丝滑(分轨交接方向对,别动)**,四条都是音量 ——
11 分前后差得大且持续时间长能听出切歌;15 分后面那首人声太小;
17 分前一首太小显得后一首大;最后一首对比其他歌又挺大。

## v51 诊断发现(2026-08)

`tools/level_jump_trace.py` 诊断 verify_mix 报的两处 +6dB 跳变(#8 God's Plan→Bank Account、#21 Cardi B→Joey Bada$$),定位到两层问题:

**1. verify_mix 的 after 窗曾被错误修正(2026-12 Phase 1 已纠正)。**
`Transition.at` 实际是 crossfade 起点:`a_at = (len(head)+len(seg))/sr`,
此时 ramp 已结束。after 应为 `at + (b_window[1]-b_window[0])`,不是再加一遍
`bars×a_bar/ratio`。后者会把观测推后约 25~31 秒。v58 正确口径 max 7.63dB,
#8 7.63dB、#21 6.42dB,不是此前报告的 6.35/6.52。新 cue 直接记录
`ramp_start` / `crossfade_end`,检查器读实际样本位置,不得重新猜成品时间轴。

**2. `b_tail` 段在成品里比预期轻 3-10dB(已修)。** 逐 10s 对比素材与成品:
  - #5 Tyler: 差 -4.84dB / #10 HUMBLE: -6.62 / #15 SZA: -3.42
  - #20 Cardi B: -9.62 / #25 Anderson .Paak: -3.83 / #30 Luh Kel: -5.24
普遍现象,不是单首歌问题。**根因**:`_normalize` 的全局 peak 限制。Redbone
的 peak=1.68 让整体被乘 0.99/1.68=0.59(−4.6dB),所有歌都被压了这么多,
响的歌被压得尤其明显。`_normalize` 先整体推到 target_lufs(−3.07dB)再
全局 peak 限制(−1.55dB),净 −4.62dB。

**修复**:`_normalize` 不再整体推 LUFS(`_match_gains` 已对齐每首),只对
|x|>0.9 的样本做 tanh 形软限,高峰段局部压,其余段保留原电平。v52 实测:
整体 LUFS 从 −15.85 升到 −13.88(接近目标 −14),max jump 从 7.74 降到 6.46。

**但软限被用户否掉(v53 音质全损)。** tanh 软限在 peak=1.68 的高峰段强压到
0.99,波形被扭曲,引入谐波失真,听感是「音质全损」。v53 削波样本 11052 个
(v51 是 0),高频能量占比 35.8% vs 28.6%。**拼接 set 上软限行不通** ——
peak=1.68 的样本被强压必然污染波形,该在选段时避开高 peak 段,而不是事后硬压。

**最终方案(v54)**:`_normalize` 回到全局乘 0.99/peak(无软限失真),但
`_match_gains` 改用 **clip 段真 LUFS**(`_clip_lufs`)而非整曲 LUFS。God's Plan
clip 段比整曲静 3.5dB,按整曲对齐后 clip 段仍差 3.5dB。v54 实测:每首在成品
里的中段电平比 v51 升 5dB(全局 peak 压制没了),max jump 6.52,超 6dB 从 3
处降到 2 处(#8 God's Plan→Bank Account、#21 Cardi B→Joey Bada$$),
peak=0.99/0 削波(音质保真)。这两处是**曲间电平差 4dB** —— clip 选段落在
不同动态段(Cardi B verse 静、Joey Bada$$ 那段响),不是 gain staging 能修的,
该交给用户听感判断。

## v55 手法修正(2026-08)

用户反馈 #25(40:51 Young Thug《Hot》→ Anderson .Paak《TINTS》)「很不搭」。
诊断:手法 echo_throw 不适合此结构。echo_throw 的隐含前提是「A 散掉时 B 只
铺底(B 鼓轻)」,但 #25 是 B 鼓重(-17dB)+ B 立即起句,A 的回声叠在 B 完整
beat + B 主唱上,三层打架。

**修法**:`_pick_technique` 的 sustained 分支加条件 —— B 鼓重(b_drums>
-18)+ A 鼓在响 + A 鼓明显比 B 轻(a_drums < b_drums - 3,A 弱 beat 没法主导
交接)时,改走 bass_swap(B 鼓分层进、主 kick 延后,A 弱鼓自然退)。A 鼓已停
(< -30)时保持 echo_throw(A 没 beat 要交,B 鼓进得干净);A 鼓不弱(≥ B 鼓)
时也保持(A 能主导)。v55 改了 5 处原 echo_throw → bass_swap/blend,保留
#18(B 鼓轻)、#29(A 鼓不弱)的 echo_throw。

**这是逻辑修正,不是审美拟合**:echo_throw 的回声叠在 B 重 beat 上是设计
未预料的结构,有结构分析依据(A 鼓弱无法主导交接)。但仍需用户试听 #25 的
bass_swap 候选确认 —— `audition_transition.py` 已生成 6 个候选在
out/audition/ 下,若 bass_swap 确实更好,这条改动有据;若不如,需重新
审视条件。

## 当前状态(2026-12-31)

- 实时调度不能固定等到片段剩 78 秒才考虑退出。选段器找不到 28 小节稳定区间时
  会退回整曲，《Lie To Me》因此进入 193 秒片段，但最后可用的变速起点在原曲
  71.90 秒。旧调度错过后把 8 首正常候选逐首移进待定区。现在以
  `handoff_lock_at` 共用锁歌时间，调用 `_pick_exit(stable_only=True)`，按常规
  8+4 小节预估并提前 20 秒准备。词句转写也须为该起点留出渲染余量。
- A 侧最终窗口不稳定使用 `UnstableExitError`，候选晚到时保留队首并使用现有
  尾段短过渡。B 单侧异常仍走原判定。不能把 A 的退出失败当成 B 的曲目缺陷。
  新增的调度测试使用非零成品原点及不稳定入口对照。357 项测试通过，8 首本地
  原曲逐一试接通过。14 次连续调度最小提交余量 5.20 秒，既有音频基线相同。
  自然度仍待试听，历史 Cardi B → Migos 偏好差异保留，见 [验证](docs/live-selection.md)。

## 历史状态(2026-12-16)

- 已清理 27 项旧产物、13.24 GiB，系统可用空间增加 11.86 GiB。历史完整 WAV
  合并为同名 FLAC，逐块验证样本相同；旧编码有舍入差时先按 WAV 重新无损编码。
  v69–v71、59:54 原版、全部标注及仍在用的分轨缓存保留。重放和 A/B 工具通过
  `io.mix_audio_path` 读取 WAV 或 FLAC。清理脚本仅处理列明的旧产物，见
  [清理记录](docs/storage-cleanup.md)。
- v72 只有第 6 处提前一小节交出低频，换鼓与首句不动。原有 A 低频 −6 dB、
  B 入口 −4 dB 保持原样，80 毫秒包络使入口上冲约 +3.24→+2.74 dB。
  其余 31 处及 12 处认可窗口逐样本相同。此候选待听者确认，未扩大到全场。
  显式 `--low-handoff 6 1 0.08` 可重跑，认可配方禁止覆盖，见 [v72](docs/v72-mix.md)。
- 局部对照的增益和分轨配平必须按当前完整批次重算。旧 `baseline.json` 的配平
  不能直接搬到新代码。局部基线先与实际成品核对，再与整场正式重放交叉验证。

## 历史状态(2026-12-15)

- v71 第 21 处听者认可的是背景。快说唱接慢唱的问题，先定换鼓，再成对选完整的
  尾句和首句。直接放长 A 的主唱会影响连续变速器对背景的处理。用原时间映射单独变速
  新旧包络差值乘 A 主唱，只加一次，保留原交接。此方案只应用于有明确局部反馈的同向
  录音和窗口。关闭反馈应恢复旧句界。见 [v71](docs/v71-mix.md)。
- v70 为 33 首 55:10.90。v67 第 25 处《Passionfruit》→《TINTS》被听者撤销认可。
  《Fade》有单曲级本场反馈，《TINTS》只被否决搭配，原片段的自动筛选也把它移出了本场。
  其余 12 处认可窗口与 59:54 原版逐样本相同。所有新渲染都禁用预告。
  旧版重放若遇到后续否决会拒绝，按新偏好重排用 `--curate`。
- 筛选只缓存素材窗口特征，不能缓存整批决策。读写键都要带小节与逐曲增益的指纹。
  换一批歌或片段后，近邻、中心和阈值会变。v70 关闭历史反馈对照中，五套选段
  分别有四套筛掉 Fade、三套筛掉 TINTS，单一的短片段还筛掉了 Starboy。
  先查 `.selection.json` 的 sample_clip、votes、neighbors，不能把离群分当审美结论。
- 普通规划的 kept 是原下标，order 是压紧后的下标。重放旧场时保留全批配平，
  order 仍是原下标。校验认可窗口必须按原曲对的实际 ramp 样本位置对齐，
  只有连续且偏移相同的两处才可连读。见 [v70 验证与例外](docs/v70-mix.md)。
- 用户确认十个自然 Mix 的时间点来自 `out/v66_review/same_timeline`（59:54）。
  v67 复用该版实际时间轴。仅用 `--cue` 会重新选锚点，需同时指定 `--keep-timeline`
  和 `--continuous-accepted` 来复现本版，见 `docs/v67-mix.md`。
- 新认可配方核对两侧解码指纹、选段和退出余量。主唱晚于伴奏或在短落前开口时，
  仅凭 pickup 无法还原开门时刻。沿用连续变速和真实开门时刻，重新核对完整句界。
- 第 28、32 处首句结束和下一小节线相差 0.14、0.08 秒。节奏交接可多等一小节，
  但要保留伴奏先行、明显新重拍和已认可的安排。未提及的交接没有负面标签。
  第 6 处需单独控制 A 停一小节后回归的低音，压 B 人声不能解决。
- v66 的两版均无预告，试听和验证见 `docs/v66-continuity.md`。
- `rhythm_at` 记录实际节奏交接点。移动鼓和低频时保持主唱、旋律各自的包络，
  按 B 的入场延迟及 A 的实际源小节数检查两侧，不在已认可配方上重新排拍。
- 连续变速时，对多拍起音一致的偏移可用 `a_beat_shift_sec` 在同一映射中微调。
  不移动 B，不改总帧数。必须复查成品和未校正的对照，单条网格分数不足以校正。

## 历史状态(2026-12-11)

- 用户确认v61的#17与Passionfruit→TINTS「两处都满意」。连同#22与
  Hot→Passionfruit,四处都已保存精确plan/片段边界作为认可配方。
  最新issues变空不能把起句修复一起撤掉:`accepted_recipe`仅在同片段、同方向、
  ramp仍放得下时复用旧plan;后续负面反馈撤销认可,不同片段照常重算。
- Phase 2实现:所有非人声分轨的<180Hz低频统一换边,不依赖Demucs的bass标签。
  Save Yours的低频几乎全在drums,God's Plan也有同类情况;只换bass轨会漏掉。
  `apply_hybrid`统一低频包络,上部鼓仍分层进入,人声时序不改。
- **因果LR4频响平坦不等于能还原干声。** 同一测试波形上因果LP+HP虽幅度平坦,
  与干声残差仍约-1.42dBr(全通相移)。离线用二阶Butterworth前后向得到LR4
  幅度响应,high=dry-low互补,等增益时逐样本重构,接缝回到干声。
- `beat_db`以原drums为基线,只把bass轨中有幅度起音证据的节奏补进来。
  40ms功率平滑/10ms采样先压掉持续55Hz波形的假起伏;持续贝斯对照不能被
  当满鼓。所有鼓存在/phrase_offset/入口候选共同读`curves.rhythm()`。
- 局部chroma只决定other层的交接宽度/最多2dB的中频让位,不排序、不否决曲对,
  也不当作听感质量分。必须除掉每个pitch class投影的带宽:否则白噪声也会
  因线性频率bin数量不均被投成固定和弦。宽带噪声无音高对照应返回零向量。
  不对所有循环移调取最大相容度,否则半音冲突会被变成满分;只在相邻音高类
  间插值容忍轻微detune。两侧旋律不可听时不触发雕刻。
- 四处已认可配方保持原DSP;全场其他过渡改变峰值可能改变统一master增益。
  A/B试听使用所有新版共享的同一个master补偿,不得逐条归一掩盖电平问题;
  认可样本须在消除这一统一增益后保持量化精度内一致。
- v62 Phase 2已渲染(35首59:22.8),95项测试和34处锚点/接缝通过;
  电平超6dB从2→1处,max 7.27→6.42dB。God's Plan→Bank Account与既有
  Cardi B→Migos手法标注仍未通过,没有改门槛/偏好。试听索引
  `out/phase2_review/试听.md`,验证 `docs/phase2-validation.md`。
  待本阶段8组耳测再进Phase 3;整体master约+0.70dB,试听已统一对齐。
- v60 试听的新增 ground truth:#22 Devastated→Yes Indeed「完美」,
  Hot→Passionfruit「挺不错」,必须保留作为正面对照;#17 留白已有但主唱仍硬,
  Passionfruit→TINTS「乱糟糟、烦」。均原文保存到 `data/listening-feedback.json`。
- **小节头不等于词句头。** #17 goosebumps 在 44.56s 入场,但人声约从42.90s
  就已起音,只让B整段后移仍会在半句硬开门。`vocal_pickup` 从持续空隙里补回
  起音前100ms及后续人声,放进已有的留白,鼓/低频/旋律仍按原小节线进入。
  不用长淡入把第一句再次压没;cue 单独记 `b_vocal_pickup_sec`,它不改变
  b_window 的节拍窗口、crossfade_end 或 b_tail 起点。
- 拥挤反馈不直接判为配对否决。Passionfruit→TINTS 先试 `instrumental_handoff`:
  A旋律半小节收掉,鼓承接,B旋律再入,避免两首other全窗cos/sin叠8.8s。
  同时只在前四小节里找有停顿且同速稳定的起句入口,不是全场调和声评分。
  `refine_reported_transition` 只针对最近明确反馈的方向,认可记录覆盖旧问题;
  新版是否更顺仍须试听,不能把消除旋律叠加当作已证明好听。
- v61 已渲染(58:29.695),81项测试、34处锚点与接缝通过。#22/#24摘录与v60
  逐样本相同。原有2处电平门禁、1处手法偏好不匹配仍在,不是全项通过;
  报告 `docs/v60-feedback-validation.md`,试听 `out/feedback_v60/试听.md`。
- Phase 1 试听尚未通过。用户对 v59 的反馈已保存到
  `data/listening-feedback.json`:#10 入口忽然变大、#17 半句被截、#22 主唱太急
  缺少鼓点留白、#25 Hot→TINTS 两版都不搭。不能因为客观检查过了就视为认可。
- 帧级出口不能只看「前 0.8 秒/后面」的中位数。#22 出口前半秒仍在唱,
  后面马上转静音,旧 `_vocal_timing` 报 absent,把未收完的短尾漏掉了。
  新 `handoff.vocal_release` 寻找至少 0.35 秒空隙;能保留的尾句先保留,
  主唱之间留一拍以上空间,B **整段**从后续小节线进入,不把 B 的头几秒词静音。
- 延后 B 后,它实际播放的源片段长度是 `fade*b_bar-b_delay_sec`。plan_all 的
  floor、predict_duration、b_tail 源起点和 cur_origin 必须一起更新;两侧完整
  crossfade 仍等长。cue 记录 b_delay_sec / a_vocal_end_sec 供复核。
- Hot/TINTS 的不搭是用户的配对否决,不再试图用换包络挽救。排序在
  `preferences.pair_rejected` 约束下避开这对;复用旧 cue 可用
  `repair_rejected_adjacencies` 做最少单曲重插,不丢歌。新搭配仍须试听。
- 反馈修订 v60 已渲染(35 首 58:23),试听索引 `out/feedback_v59/试听.md`,
  验证记录 `docs/v59-feedback-validation.md`。#10 入口400ms峰值上升
  +2.24→+0.32dB;#17 退出点 99.58→103.14s,上升 +3.98→+1.33dB;
  #22 保留约0.385s尾音后 B 整段后移4s。短句检测不理解歌词,仍须人耳确认。
- 入口还需测真实 A/B 合成:上处的分段增益、分轨相消会让素材预测失准。
  新入口衰减总量最多4dB,8小节平滑退回;A 自己的起伏不能靠不断压 B 解决。
  v60 77 项测试、34处锚点和接缝通过,原有两处电平超标/一处偏好不匹配仍在;
  全局 peak 缩放使整体 -17.5LUFS,响度和手法多样性仍未达到计划目标。
- 按 `PLAN.md` 的六阶段优化计划执行 Phase 1。先修包络/正拍交接/规划震荡/
  预告变速/测量窗口,再冻结 v58 曲序与片段渲染对照版;后续阶段须先听反馈。
- bass_swap / tight / vocal_handoff 的主唱包络独立于 other 包络。B 在既定
  入口上升到 1.0 后不能再乘 sin 包络,否则第一个词仍被压低约 12.6dB。
- bass_swap / vocal_handoff 的低频与鼓交接共同使用调用方传入的 swap;
  drums_open 使用同一 handoff,不能再用 0.55 覆盖小节线中点 0.50。
- plan_transition 检测 (bars,fade) 震荡后用 4 小节窗口重测并禁用本处
  phrase_drop,只有手法/窗口自洽且最终 tempo 稳定才返回;迭代用尽明确失败。
- `_tease` 的 ratio 是 B hook → 正在播放的 A 的实际速度倍率,用
  `stretch_ratio(bpm_to,bpm_from)` 折叠八度,内部不得再取倒数。
- `out/audition/choices.json` 是不可重建的人耳标注,已从忽略规则中豁免。
  唯一标注 bass_swap vs 当前规划 blend 的不一致是已知基线,不得覆盖偏好。
- `tools/audition_transition.py --compare-cue 旧cue --from-cue 新cue --only ...`
  直接截取两版成品,不重选段或另行归一;manifest 保存真实窗口。
- 新接缝检查在 v58 #17 发现约 0.36 的波形台阶,源素材对照只有约 0.035。
  根因是 drums_open 结束时仍为 70Hz 高通的相移波形,下一样本却换到干声。
  交接点之后平滑旁路至原声,末样本精确回到原声;不能为此删掉前半的鼓滤波。

## 历史状态(v46,2026-02)

- **v46 是当前版本(未渲染),四项检查在 smoke set 上全过。** 核心改动是把
  后段退化成一种手法的系统性问题拆开(见下)。
- **手法不再只有 phrase_drop 和 drum_bridge 两种。** v45 后段 7 连
  drum_bridge 的根因是 `_pick_technique` 的兜底分支把一切不满足 phrase_drop
  的过渡全送进 drum_bridge,而 drum_bridge 让 B 的鼓从第 0 秒满功率整套压进
  (和 A 的两套 kick/snare 长期叠)。改成了三层:
  1. **手法按 B 的进入角色选**(`_b_entry_role`):vocal 起音 / 纯鼓 intro /
     空拍。再按 A 的鼓在不在响走 bass_swap(分层鼓桥)或 tight(紧切)。
  2. **bass_swap 变换出「鼓桥」本来的样子**:B 的鼓从窗口前半只留高频
     percussion(render 侧 `blend.drums_open` 做时变高通包络),主 kick /
     bass 延后到交接点,交接点前 A 的鼓和低频保持完整增益 —— 不再有两套完整
     鼓同时满功率存在。produce 的正是用户说的「后一首的身份逐层被引进」。
  3. **序列约束**:同一种手法最多连续 2 次(`_pick_technique` 收 `recent`,
     `plan_all` 传历史)。35 首上 max run 从 7 连 drum_bridge 压到 2。
- **35 首上手法分布**(v46 规划):phrase_drop 7 / bass_swap 15 / blend 8 /
  tight 4,零 drum_bridge。
- **`tight` 的人声入口修了**:老 tight 的人声要等窗口过半才起来,但进入点本
  来就钉在 B 的 phrase 头 —— 那等于把 B 的开头整句吃掉。现在 tight 和 bass_swap
  一样,B 人声在 phrase 头立刻起来,A 的短尾在 0.1 内让位(见
  `BASS_SWAP_A_VOCAL_OUT`)。
- **试听候选工具**:`tools/audition_transition.py` 对同一对 A→B 渲染全部四种
  手法(bass_swap / phrase_drop / tight / blend)成 out/audition/ 下的短片段,
  用 `--choose 手法` 记录偏好到 choices.json —— 手法选型交给人的耳朵,自动化
  只缩小候选集。**注意**:候选渲染绕过 plan_all 的序列约束,是设计如此。
- v43 基线:`out/playlist_v43.wav`(35 首 31m05s),电平跳变最大 +3.3 dB。
- v43 修复了情绪曲线的顺序/选段失配。`plan_clips` 改成
  选段→排序→带目标重选段→重排,**迭代到顺序不再变化**。旧版只做一轮:
  「选段→排序→重选段」,第二轮片段改了,排序用的却还是旧片段能量 ——
  HUMBLE(高能)被排进 build、低能歌进了 peak,17/35 处偏差 >0.15。
  改后偏差 >0.15 的从 17 处降到 3 处(都是启发式的固有极限,HUMBLE 仍
  在第五位,但偏差本身从 0.355 变 0.474 换到了低能歌)。
- 注:启发式(贪心+2-opt)在 35 首上有个别位置仍是局部最优,不超过 3 处
  偏差 >0.15 是可接受的下限,别再为了压掉它们牺牲舒适区变速。
- v42/v41 可删。v40 留着当基线。
- 预告 13/34,间隔 108~161s,零处挤在上一处 crossfade 里。
- `VOCAL_WEIGHT = 0.4`、`VOCAL_BALANCE_MAX_DB = 8.0`、`BALANCE_CUT_SHARE = 0.4`、
  `MIX_SPREAD_DB = 1.5`、`SEG_GAIN_TRIM_DB = 2.0`、`SWAP_SPAN = 0.30`
- 回归:`tests/test_invariants.py` 33 项,`python -m unittest discover -s tests`
- 待用户试听反馈。若仍报某首偏大偏小,**先问清是整首偏还是只在过渡附近偏** ——
  前者是 gain staging,后者是曲内起伏,病因不同

## 这轮学到的两条顺序关系

**1. 曲内配平要在增益对齐之前。** v19 直接按人声加权对齐,人声极差和整混极差是
对立的(最优点上两者都只能到 5.4 dB),而且渲出来 In My Feelings 整混最响、
人声最轻。先用 `vocal_lift` 把各曲的人声/整混比抹平(收进 -9.6 ~ -4.1),对立
就消失了:同一次扫描在权重 0.4 处两者**同时**到 2.3 dB。比值一致之后,
「对齐人声」和「对齐整混」指的几乎是同一件事。

**2. 曲内配平要两头分摊,不要只推人声。** In My Feelings 的整混本来就是全场最响,
只推人声会把它的 808 一起推上去。改成人声 +4.8 / 伴奏 −3.2(`BALANCE_CUT_SHARE`),
需要的推量减半,而且同时修好了「整混偏响」。

用 `整混×gi + 人声×(gv−gi)` 这个恒等式实现,伴奏**从不需要被重建** ——
若写成「伴奏×gi + 人声×gv」,伴奏得用 `原混−三轨` 算,那条路要担分离误差。

**选歌标准(已量化):人声比整混低超过 13 dB 的歌不适合进 set。**
`tools/level_audit.py` 直接报这个数,加素材时先跑一遍。本批 In My Feelings 是
−17.6,次低的 −10.3,间隔 7.1 dB —— 单首离群,不是分布连续。

## 情绪曲线的现实约束

这批 BPM 是 63.5→98.4 连续分布、没有八度关系,任何贴合「峰后回落」的顺序都得多跨
几次大变速,而大变速正是用户反馈最差的那处(−13.1%)。当前让 tempo 优先,结果是
单调上升。要改就得接受更多 8%+ 的变速 —— 这是取舍,不是 bug。

## 环境

macOS,`.venv/bin/python`(3.11)。demucs 4.1.0 + torch 2.13,MPS 可用,约 3.4×
实时。`.cache/` 403 MB 可重建。磁盘曾到 95%,渲染前先看 `df -h`。

**工具输出偶发乱码。** 本次出现过:三个不同文件报同一个 8419 字节、`ls` 行重复、
`grep` 回显文件名而不是匹配内容、`Read` 说一个刚成功编辑过的文件不存在。
用 Python 的 `os.path.getsize` + `hashlib` 交叉核实,**不要凭记忆重写文件**。
