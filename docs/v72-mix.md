# v72 · 先交出低音，保留原来的换鼓和首句

[24 秒新版摘录](../out/v72_review/06_v72.mp3) · [切换 v71 / v72](../out/v72_review/对照试听.html) · [连续听 3 分 31 秒](../out/v72_review/continuity.mp3) · [整场 MP3](../out/playlist_v72.mp3) · [FLAC](../out/playlist_v72.flac)

先完成了 [历史数据清理](storage-cleanup.md)，再调整第 6 处《See You Again》→《SICKO MODE》。本次只有这一处发生音频变化，整场仍为 33 首、55:10.90。听感尚待确认。

## 第 6 处的变化

原安排在新歌开口时，旧低音从一小节休止中回归。旧低音已衰减 6 dB，新歌入口已衰减 4 dB。本次保留这两项原配平，用 80 毫秒包络把低频交接提前一小节；上部鼓、旋律及完整首句沿用原安排。

| 项目 | v71 | v72 |
|---|---:|---:|
| 低频交接 | 10:38.08 | 10:34.98 |
| 换鼓 | 10:38.08 | 10:38.08 |
| 新歌第一个字 | 10:35.73 | 10:35.73 |
| 入口 400ms 峰值变化 | +3.24 dB | +2.74 dB |
| 交接后十秒电平差 | 2.46 dB | 2.48 dB |

20、80、200 毫秒的三个候选都降低了短时上冲，80 毫秒版约降低 0.5 dB。长窗口电平差没有改善，不能把这次变化解释为整场音量优化。[候选记录](../out/v72_review/trial.json)

## 对照与验证

- 先按当前 35 首原片段重新计算逐曲增益与分轨配平，局部重放的基线与 v71 最多相差一个 16 位量化单位。随后通过正式 `replay_mix` 流程重放整场；两种方法在第 6 处最多相差一个量化单位，其他位置逐样本相同。[交叉核验](../out/v72_review/replay-comparison.json)
- WAV 与 FLAC 的 146,010,713 帧逐样本相同，MP3 解码帧数相同。相较 v71，变化限于 10:07.29–10:39.92，其余 31 处交接逐样本相同。12 处认可窗口按原曲对的实际 ramp 样本对齐后，与 59:54 原版相同。新低频交接处和原换鼓处均无异常台阶。[回读](../out/v72_review/readback.json)
- [180 项测试](../out/v72_review/tests.log)、[32 处锚点](../out/v72_review/anchors.log)、[句界](../out/v72_review/phrases.log)、[默认 11 首网格](../out/v72_review/grid11.log)与[合成错位对照](../out/v72_review/synth.log)通过。第 6 处的成品六小节网格评分约 2.49，半拍错位约 1.68，两版基本相同。[局部网格](../out/v72_review/local-grid.json)
- [成品检查](../out/v72_review/score.log)无削波、预告、静音断层或异常接缝。电平跳变最大 4.98、均值 1.58、90 分位 2.82 dB，和 v71 基本相同。[独立手法偏好](../out/v72_review/calibration.log)仍有 Cardi B → Migos 一处不符，本场未相邻；扩展曲库的既有整曲网格告警继续保留。

播放器提供五组 A/B，第 6 处是本次改动，第 17、21、24、25 处两版逐样本相同，供连续听感及原安排作参照。所有摘录沿用成品电平，未逐条归一化。[清单](../out/v72_review/ab/manifest.json) · [播放器检查](../out/v72_review/player.log)

## 重跑

用 v69 的完整批次保留原配平，并另存输出。只有显式指定的未认可交接会使用局部低频参数；认可配方禁止覆盖。

```sh
.venv/bin/python tools/replay_mix.py --cue out/playlist_v69.cue.json --source music_sum_wav --output out/v72_check.wav --curate --continuous-accepted --preserve-rounding --low-handoff 6 1 0.08
```

下一轮优先根据这处的试听结果选择安排，再比较 42 分钟的长渐变速和完整句尾换档。35:31 的 v71 主唱修订保持原样，未把未试听位置标为负面反馈。
