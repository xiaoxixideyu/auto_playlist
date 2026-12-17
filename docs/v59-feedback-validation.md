# v59 试听反馈修订 (2026-12-11)

用户未通过 Phase 1 的四处试听,原文保存在 data/listening-feedback.json。
本轮修订保持每首一个片段,保留全部 35 首;仅将 Hot 和 Passionfruit 的局部顺序交换,
新顺序 Yes Indeed → Hot → Passionfruit → TINTS。新曲对仅为候选,没有冒充人耳认可。
成品 out/playlist_v60_feedback.wav,58:23.09;试听索引 out/feedback_v59/试听.md。

## 变化及直接证据

- #10 Mask Off→HUMBLE:原出口 166.66s 前的 A 主唱弱,而 HUMBLE 入口两秒的主唱突出。
  出口改到 153.86s,保留约 0.915s 短尾,整段 B 延后一个 B 小节(1.6s)。真实成品
  入口两秒最高 400ms RMS 相对前四秒同口径峰值的上升,由 +2.24dB 降为 +0.32dB。
- #17 Ice Frozen Wrist→goosebumps:原出口 99.58s 是仍在唱的半句,被 bass_swap
  前 10% 的人声包络截断。新出口 103.14s 在可检测到的短句空隙,让该句在进入
  crossfade 前先收住,再留一小节(3.7s)主唱空间。入口峰值变化 +3.98→+1.33dB。
- #22 Devastated→Yes Indeed:确实是两首。出口处还剩约 0.385s 的尾音,
  整窗中位数却把它报成 absent。保留短尾后,B 的人声和伴奏整体延后一个小节(4s),
  中间 A 的鼓/伴奏继续。没有把 B 前四秒的人声丢掉。
- #25 Hot→TINTS:用户连续否定 before/after,已保存为明确的配对否决。排序代价
  对这对相邻返回 inf,plan_all 也拒绝直接规划;旧 cue 的重插修复不丢歌。
  替代曲对 #23–25 均已导出,仍需用户判断。

短句检测仅检测持续 ≥0.35s 的人声空隙,并不理解歌词或证明语义上的完整一句。
它用于避开明显的词中截断,最终仍以试听判断。入口控制先用真实增益下的源电平,
再看实际 A/B 分轨合成,对 B 最多临时衰减 4dB、8 小节内平滑恢复,曲内尾段连续。
若 A 自己就在大幅抬升,不再靠一味压 B 追逐不可能的目标。

B 整段延后后,源窗口长度、b_tail 起点、a_floor、cur_origin 和时长预测一起更新。
cue 记录 b_delay_sec / a_vocal_end_sec / entry_trim_db。回归用脉冲对照确认
B 的第一个词和尾段原样保留,主唱留白时鼓不被一起静音。

## 验证

| 检查 | 结果 |
|---|---|
| unittest discover -s tests | 77 项全部通过 |
| grid_audio_check | 11 首全部通过,带错位对照 |
| synth_check | 同速/变速/八度与错位对照全部通过 |
| check_anchors --source music_sum_wav | 34/34 通过 |
| verify_mix --score | 单调/削波/断层/锚点/长度/接缝通过;原有两处电平超标仍在 |
| calibrate_from_choices --strict | 原有 Cardi B→Migos 标注仍不匹配(bass_swap vs blend) |

全场电平跳变 max/mean/p90 = 7.27/2.16/4.55dB,超6dB两处:
God's Plan→Bank Account、Cardi B→Joey Bada$$。本轮未靠放宽门槛消除失败。
主唱接力现在 16/34,手法熵 1.92 bit,多样性目标尚未达成。
FFmpeg ebur128 整体响度 -17.5 LUFS,peak 0.99,相比 v59 的 -16.7 更轻约0.8dB。
这是保留原全局 peak 缩放后的限制,仍待后续母带阶段解决;本轮未提前加入限制器。

## 复现与试听

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tools/grid_audio_check.py
.venv/bin/python tools/synth_check.py
.venv/bin/python tools/check_anchors.py out/playlist_v60_feedback.cue.json --source music_sum_wav
.venv/bin/python tools/verify_mix.py out/playlist_v60_feedback.wav --score
.venv/bin/python tools/calibrate_from_choices.py --strict
.venv/bin/python tools/audition_transition.py --from-cue out/playlist_v60_feedback.cue.json --compare-cue out/playlist_v59_phase1.cue.json --only 10,17,22,23,24,25 --include-new-pairs --output-dir out/feedback_v59/comparisons
```

日志、冻结原片段的渲染脚本、逐处入口电平审计在 out/feedback_v59/。
比较摘录不做逐条归一。新 #23–25 与旧 #25 不是同曲对,已在试听页明确标记。
等待本轮试听,不能视为 Phase 1 通过或所有六阶段已完成。
