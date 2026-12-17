# v71 · 让快说唱先收句，再接慢唱

[36 秒试听](../out/v71_review/cadence.mp3) · [切换 v70 和 v71](../out/v71_review/对照试听.html) · [先旧后新](../out/v71_review/compare.mp3) · [连听到 Yes Indeed](../out/v71_review/continuity.mp3) · [整场 MP3](../out/playlist_v71.mp3) · [FLAC](../out/playlist_v71.flac)

## 35:31 的人声变化

第 21 处从 Cardi B《Bodak Yellow》进入 Joey Bada$$《Devastated》。用户觉得背景接得好，紧接着换成慢唱有重刹感。v69 和 v70 这处的换鼓、首句时间一致。本次以 v70 为对照，在 [试听记录](../data/listening-feedback.json) 里单独记下背景和人声反馈。

| 成品位置 | v70 | v71 |
|---|---:|---:|
| 说唱收完，含短尾 | 35:23.93 | 35:28.81 |
| 两段主唱包络之间的伴奏 | 0.71 秒 | 2.95 秒 |
| 换鼓和低频 | 35:31.36 | 35:31.36 |
| 新歌第一个字 | 35:24.72 | 35:31.84 |
| 第一整句结束 | 35:27.51 | 35:34.48 |

前曲按双倍拍从约 125 降到 123.08 BPM。原版慢唱比换鼓早 6.64 秒。把慢唱留到换鼓后，若仍用原来的说唱收尾，两段主唱之间会空约 7.82 秒。多唱一句会空约 4.87 秒。选用多唱两句的版本，留给伴奏约六拍。新歌从原曲 102.21 秒处的完整副歌起句，速度和伴奏的时间轴保持原样。

## 如何保留伴奏

- 先确定延留旧鼓的时长，随后在换鼓后两拍内找完整的开口。用下一段实际变速起点检查整句能否唱完。只在前曲也有更晚的完整收尾、且能留出一到两小节时同时更新两端。缺少证据就保留原来两句。
- 仅对最新反馈匹配的同方向、同录音指纹、同原曲交接位置应用。保留已认可的其他交接，不为全场套用固定留白。新的说唱句界根据分轨转写和短时波形标注，语义及听感仍需试听确认。
- 直接延长前曲主唱会改变变速器对鼓和伴奏的处理。沿用原来的整混输入，把两条人声包络相减后乘前曲主唱，按同一条连续时间映射单独变速，再叠回去。用局部重放对照，关闭反馈后与原来的重放逐样本相同。合成测试还把人声和伴奏分别放在左右声道，检查伴奏逐样本相等、延续段增益不翻倍、新歌首字完整。

## 核验

- [整场音频对照](../out/v71_review/checks/readback.log)中，33 首曲序和片段不变。WAV 与 FLAC 的 146,010,713 帧相同，MP3 解码长度相同。整场 55:10.90。相较 v70，只有 35:23.813 至 35:31.822 内有帧变化。12 处认可片段与 59:54 原时间轴版逐样本相同，包括紧随其后的《Devastated》→《Yes Indeed》。
- [首字波形核对](../out/v71_review/checks/local.log)中，前 120 毫秒的成品与源人声相关系数为 0.938，故意前后错开 250 毫秒分别为 0.028 和 −0.083。六小节成品的网格对齐度为 2.25，错开半拍为 1.15。原歌入口的八小节缺少持续重鼓，原录音单独测量未优于错位对照。这些检查只能辅助判断时间位置。
- [172 项测试](../out/v71_review/checks/tests.log)、[32 处锚点](../out/v71_review/checks/anchors.log)、[句段](../out/v71_review/checks/phrases.log)、[默认网格](../out/v71_review/checks/grid11.log)、[合成对照](../out/v71_review/checks/synth.log)和[离线播放器](../out/v71_review/checks/player.log)通过。[成品检查](../out/v71_review/checks/score.log)中，96 个接缝无异常，无预告、削波或静音断层。全场电平跳变最大值 4.98 dB、均值 1.58 dB、90 分位 2.82 dB，与 v70 一致。
- [扩展曲库网格](../out/v71_review/checks/grid35.log)仍有 Praise The Lord、Nights、Fade 三首低于 1.50，Fade 已筛掉。[独立手法偏好](../out/v71_review/checks/calibration.log)仍有 Cardi B → Migos 一处不符，本场两首未相邻。保持现有阈值和原有人工标注。

## 重跑

沿用 v69 的全批次配平和筛选方式。下面的命令另存输出，保留试听版本。

~~~sh
.venv/bin/python tools/replay_mix.py --cue out/playlist_v69.cue.json --source music_sum_wav --output out/v71_check.wav --curate --continuous-accepted --preserve-rounding
.venv/bin/python tools/compare_mix.py --pair out/v71_review/ab/manifest.json 21 -o out/v71_review/对照试听.html
~~~
