# v60 反馈后的 v61 修订 (2026-12-11)

用户认可 #22 Devastated→Yes Indeed「完美」以及 Hot→Passionfruit「挺不错」;
#17 留白已有但人声仍硬,Passionfruit→TINTS 仍显乱、烦。
原文追加到 `data/listening-feedback.json`,没有覆盖前一轮观察。

成品 `out/playlist_v61_feedback.wav`,35首、58:29.695。试听索引
`out/feedback_v60/试听.md`,含两处新版、v60前后对照及连续上下文。

## 修改与证据

- #17 goosebumps 原入口44.56s前的人声从约42.90s就已活跃,之前的整段延后
  仍在半句开门。本轮从前置空隙42.80s开始补回1.76s人声;补回部分放进已有
  留白,鼓/低频/旋律仍在原来3.7s延后的小节线上入场。80ms淡入在检测到的
  起音前完成,没有把首字做成长淡入。成品入口两秒最高400ms RMS相对前四秒
  同口径峰值的上升由+1.33降为+0.55dB。这只能校验冲击,不能证明听感自然。
- #25 原TINTS入口62.72s在活跃人声中,other旋律两侧走全程8.8s的cos/sin。
  这轮回到58.32s小节线,补入57.55s起的0.77s人声,完整伴奏延后2.2s。
  只在已反馈拥挤的这一方向启用 `instrumental_handoff`:A旋律在2.2–3.3s
  收掉,B旋律在4.4–5.5s升起,中间由鼓/低频承接,不叠两套旋律。
  这是隔离拥挤来源的试听候选,尚不能断言旋律重叠就是用户不适的全部原因。
- #22和Hot→Passionfruit的实际成品摘录(过渡前后各6s)与v60 **PCM逐样本完全相同**,
  最大差值0。没有用新的客观指标替代用户已经给出的正面判断。

`reported_issues`读取同方向最近一次反馈,认可覆盖旧负面记录;只对本轮明确的
硬入口/拥挤曲对修订,不改变其他过渡。Hot/TINTS原有配对否决保留,
没有把Passionfruit/TINTS直接判为不搭。

`vocal_pickup`只回溯到持续至少0.35s空隙,不理解歌词。补回的人声记录为
`b_vocal_pickup_sec`,它不改变节拍窗口b_window、crossfade_end或b_tail起点。
源起音放不下时才在前四小节找同速稳定入口,不任意挪动鼓点相位。
从当前代码重新执行plan_all与冻结v60后局部修订的全部34处规划完全一致。

## 验证与限制

| 检查 | 结果 |
|---|---|
| unittest discover -s tests | 81项通过 |
| grid_audio_check | 11首通过,带错位对照 |
| synth_check | 同速/变速/八度与错位对照通过 |
| check_anchors --source music_sum_wav | 覆盖34/34,全部通过 |
| verify_mix --score | 单调/削波/静音/锚点/长度/接缝通过;原有2处电平失败 |
| calibrate_from_choices --strict | 原有Cardi B→Migos标注不匹配仍在(bass_swap vs blend) |
| 已认可过渡的实际PCM对照 | #22、#24逐样本相同 |

电平跳变max/mean/p90=7.27/2.16/4.55dB;God's Plan→Bank Account约7.27dB,
Cardi B→Joey Bada$$约6.4dB。未放宽阈值。#17跨过渡前后中位电平差0.36dB,
#25约0.55dB;没有新增上述失败项。

peak=0.99,0削波;FFmpeg ebur128整体-17.5 LUFS。手法熵从1.92降为1.87bit,
主唱接力17/34,多样性目标仍未达到。当前优先修用户指出的两处,没有为了熵值
强行换掉已认可手法,也未提前引入全局限制器。

回归新增:小节线前起音恢复、不在持续人声中伪造开头、鼓继续而旋律不叠、
渲染时首字/鼓点/尾段的位置保持、最新认可不继承旧负面反馈。

```bash
.venv/bin/python out/feedback_v60/render_revision.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/grid_audio_check.py
.venv/bin/python tools/synth_check.py
.venv/bin/python tools/check_anchors.py out/playlist_v61_feedback.cue.json --source music_sum_wav
.venv/bin/python tools/verify_mix.py out/playlist_v61_feedback.wav --score
.venv/bin/python tools/calibrate_from_choices.py --strict
.venv/bin/python tools/audition_transition.py --from-cue out/playlist_v61_feedback.cue.json --compare-cue out/playlist_v60_feedback.cue.json --only 17,22,24,25 --output-dir out/feedback_v60/comparisons
.venv/bin/python out/feedback_v60/build_review.py
```

冻结脚本/规划、各检查日志、认可样本审计都在 `out/feedback_v60/`。
试听候选和数值验证完成,Phase 1仍待本轮人耳确认;没有提交或推送。
