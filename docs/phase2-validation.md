# Phase 2 验证与试听 (2026-12-11)

用户确认 v61 的 #17 与 Passionfruit→TINTS「两处都满意」后推进本阶段。
连同此前认可的 #22 与 Hot→Passionfruit,四处保存精确片段边界和规划配方。
新版本 `out/playlist_v62_phase2.wav`,35首、59:22.8;试听索引
`out/phase2_review/试听.md`,8组主体对照加4处已认可过渡的回归摘录。

## 低频交接

`tools/low_end_audit.py`核对v61真实cue覆盖的68个源窗口,使用实际clip增益
与伴奏配平系数。它用于核对分轨归属,不是渲染电平或听感质量分。
例如Save Yours进场窗的<180Hz非人声为-15.7dB,bass轨却是-71.3dB,
drums轨为-15.7dB;God's Plan退场窗低频为-15.9dB,bass为-51.6dB。
这说明只交接bass标签会漏掉真实低频,不能仅靠调整bass包络修复。

`split_low_high`采用离线零相位LR4幅度响应:二阶Butterworth前后向滤波得到
低通,高通用dry-low互补。因果LR4对照虽频响平坦,与干声仍有约-1.42dBr
的全通相移残差;零相位互补在等增益下逐样本重构,浮点误差远低于-60dB。

`apply_hybrid`统一所有非人声分轨的低频,共用bass换边包络;上部鼓继续
分层进入,人声包络独立。它显式由plan的hybrid_low控制,旧规划保持原DSP。
本版17/34处启用;四处已认可规划保持原样,不强行替换其混音方式。

同一55Hz+高频测试波形改放bass/drums/other的对照中,旧渲染在低频交接前
的other残留约-29.7dB,新渲染约-71.0dB。合成信号与真实render回归共同验证
低频不再因标签绕过交接、交接中不出现显著低频凹陷、末端回到干声。
180Hz是分频过渡带,并非砖墙滤波;不能把这一测试解释成所有低频绝对零泄漏。

## 节奏证据与局部旋律

`beat_db`以原drums_db为基线,用bass包络的幅度起音补充节奏证据。
40ms功率平滑、10ms采样抑制持续55Hz波形的假起伏,再量多帧上升沿;
持续低音与kick脉冲是对照。鼓存在判断、B入口角色、纯鼓候选和phrase_offset
统一使用curves.rhythm(),旧数组/合成数据仍可回退原鼓轨。

实际窗口有7处由「鼓轨<-30dB」补回有效节奏证据,包含Bank Account、
MILLION、Wanna Kick It、goosebumps、ICEMAN、Devastated。这改变了10处的
锚点/入口/手法参数;其中两处手法改变:Save Yours→rockstar由bass_swap变为
phrase_drop,ICEMAN→Cardi B由tight变为bass_swap。试听差异不能全归于滤波器。

局部chroma只看实际窗口的other+bass,且两侧other都须相对整混可听。
它不参与排序或配对否决。线性频谱投影按每个pitch class的带宽归一,
并拒绝无明显音高的宽带噪声;否则白噪声也会被频率bin密度投成固定和弦。
半音错位、八度等价、持续噪声和静音分别作对照,不循环移调取最大相似度。

本版局部相容度<0.55的10处过渡,other交接收窄到crossfade的30%;
退出侧other在旋律重叠期间最多轻收300–2500Hz约2dB,主唱/鼓/统一低频不受
这一中频处理影响。其余保持宽幅交接。这个阈值只是保守的DSP触发规则,
尚未经本轮耳测确认;不能把chroma值当作「好听程度」或重做全局调性评分。

新增分析函数进入pipeline源码hash,旧曲线缓存自动失效,没有手工改base版本。
新字段缓存往返和旧数组加载均有回归。

## 验证结果

| 检查/指标 | v61 | v62 |
|---|---|---|
| unittest | 81项通过 | 95项通过 |
| grid_audio_check | 11首通过 | 11首通过,带错位对照 |
| synth_check | 通过 | 同速/变速/八度及错位对照通过 |
| check_anchors --source music_sum_wav | 34/34 | 34/34 |
| 单调/长度/静音/削波/接缝 | 通过 | 通过,peak=0.99 |
| 电平跳变max/mean/p90 dB | 7.27/2.16/4.55 | 6.42/2.14/4.50 |
| 超6dB数 | 2 | 1:God's Plan→Bank Account |
| 手法熵 | 1.87bit | 1.76bit,多样性目标未达 |
| calibrate_from_choices --strict | 1处不匹配 | 原有Cardi B→Migos仍不匹配 |
| FFmpeg整体响度 | -17.5 LUFS | -16.8 LUFS |

Cardi B→Joey Bada$$电平差从约6.4降到约4.5dB,来自新节奏证据后的退出点
变化。God's Plan→Bank Account仍约6.42dB,未放宽门槛。
唯一手法标注仍是用户bass_swap、规划blend;没有改用户偏好制造通过。
主唱接力仍17/34,多样性和最终响度留待后续阶段,当前不宣称门禁全过。

四处认可过渡的plan完全一致。新的全场峰值使统一master增益增加0.69836dB,
并非它们局部增益或时序变化。去掉这个共同标量后,#17/#22/#24/#25的残差
约-78.9/-82.4/-79.5/-79.7dBr,与两次16bit量化相符。
试听页对所有新版摘录使用同一个-0.69836dB补偿,没有逐条归一;原始摘录和
完整音轨仍保留实际电平。未加入软限或前瞻限制器,母带算法保持原样。

## 复现

```bash
.venv/bin/python tools/low_end_audit.py out/playlist_v61_feedback.cue.json --source music_sum_wav --output out/phase2_preflight/low_end.json
.venv/bin/python out/phase2_review/render_revision.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/grid_audio_check.py
.venv/bin/python tools/synth_check.py
.venv/bin/python tools/check_anchors.py out/playlist_v62_phase2.cue.json --source music_sum_wav
.venv/bin/python tools/verify_mix.py out/playlist_v62_phase2.wav --score
.venv/bin/python tools/calibrate_from_choices.py --strict
.venv/bin/python out/phase2_review/build_review.py
```

规划、节奏对照、滤波对照、认可样本残差、各检查日志位于out/phase2_review/。
建议先试听#8/#11/#14,确认低频清楚且鼓点不空、旋律退让自然,再决定是否进入
Phase 3。没有提交或推送。
