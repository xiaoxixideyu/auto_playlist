# v66 · 只做正式衔接

2026 年 12 月 15 日。两版均为 35 首、34 处过渡，曲序和候选片段边界与 v65 相同。两版都没有预告。

- [新版整场 MP3](../out/playlist_v66.mp3) 和 [无损 FLAC](../out/playlist_v66.flac) 使用修订后的衔接，长 59:00.70。
- [原时间轴版](../out/v66_review/same_timeline.mp3) 保留上次连续变速版的编排，长 59:54.18。原来单独插播的 9 段共 34.949 秒，用当时正在播的歌曲、原配平和总增益还原。其余 WAV 样本完全相同。还原段与直接从源轨计算的波形最多相差一个 16 位量化单位。[窗口记录](../out/v66_review/checks/reference.json)
- [约 90 秒的重点连听](../out/v66_review/highlights.mp3) 和 [八组逐段试听](../out/v66_review/试听.md) 均取自成品。两版开头 40 秒逐样本相同，总增益比为 1。16 个对照片段均按原电平直接截取。

## 三处值得听的变化

| 位置 | 曲目 | 调整 |
|---|---|---|
| 11:14.2 | See You Again → SICKO MODE | 保住前一曲原录音 76.58–101.04 秒的八小节高能段，进场短时峰值相对前四秒从 +7.85 降到 −4.30 dB。留意新入口是否偏轻。 |
| 46:41.3 | Fade → The Weekend | 对照同一份新编排，只调整前一首的渐变速映射。成品前后两侧重复重音的估计偏差由约 40 毫秒降到 6 毫秒。下一首时间轴和整场时长不动，其他区域与校正前逐样本一致。 |
| 53:05.8 | Pull Up → Nice For What | 让前一首低频多留一小节，等新歌重鼓出现再换边。第三小节后半段 180 Hz 以下的电平从原时间轴版的 −72.8 升到 −20.7 dBFS。两版同时更换了进场点和手法，不能把全部差异都归因于延后换鼓。 |

## 成品测量

| 指标 | 原时间轴版 | v66 |
|---|---:|---:|
| 预告次数 | 0 | 0 |
| 符合完整句首标注的进场 | 34/34 | 34/34 |
| 全场平均绝对电平差 | 1.72 dB | 1.40 dB |
| 前 17 处平均绝对电平差 | 1.31 dB | 1.01 dB |
| 后 17 处平均绝对电平差 | 2.13 dB | 1.79 dB |
| 电平差 90 分位 | 3.76 dB | 2.91 dB |
| 最大绝对电平差 | 4.98 dB | 3.76 dB |
| 入口 400 毫秒最大抬升 | +7.85 dB | +2.57 dB |
| 入口抬升超过 3 dB | 3 处 | 0 处 |
| 交接后第 20–30 秒与交接前相比的最大响度差 | 7.20 LU | 3.23 LU |

电平差取交接前和落定后各十秒的逐秒 RMS 中位数之差。入口另看进入后两秒内的 400 毫秒峰值，对照交接前四秒。长窗使用 K 加权响度。两半场按过渡编号等分。后半场平均电平差依旧较高，数据无法确定曲风是否更合拍。

[原版测量](../out/v66_review/checks/reference_levels.json) · [新版测量](../out/v66_review/checks/final_levels.json) · [逐段低频及认可片段对照](../out/v66_review/checks/comparison.json) · [单独校正拍点的对照](../out/v66_review/checks/align_trial.log)

## 渲染和复核

- 移除预告的取样与混入路径。旧参数仅供兼容。保留正式进场的抢拍字头，按录音指纹、首字和句尾标注核对播放范围。34 次衔接中只有第 8 处换了标注句首，《Bank Account》改从原曲 89.41 秒开唱。没有仅伴奏的退化入口。句段标注可能存在转写与定位误差，歌词是否自然仍须试听。
- 选择出口时，考虑前半段连续停鼓、长空场、短时起伏和能否播完一个完整高能窗口。第 5、10、21、31、34 处将鼓和低频的换边延后一个小节，主唱和旋律有独立的包络。第 27 处是唯一满足多拍一致性、偏差大小和速度条件的局部拍点校正。
- 本次整场使用连续浮点变速，保留第 17、22、24、25 处已认可的选段、手法和进场时序。与无预告原时间轴版对照，含前后各 6 秒的第 17、25 处 WAV 摘录逐样本一致。第 22、24 处受前一段衔接和增益影响，残差分别为 −46.98、−36.92 dBr。第 24 处上游补偿相差 0.32 dB。未将新版标记为听审通过。
- 134 项测试、34 个锚点、102 处接缝、合成错位对照及默认 11 首网格检查通过。WAV 峰值 0.9900，无削波和交接静音断层。历史成品与偏好、句段数据的八份文件校验和未变。
- 另测 35 首时有 3 首全曲网格低于原阈值。《Praise The Lord》1.31、《Fade》1.44、《Nights》1.13，阈值仍为 1.50。《Nights》实际入场窗口为 2.22。《Praise The Lord》实际入口分轨的重复重音偏移约 0 毫秒。《Fade》退出段已在成品局部校正。源音频和全曲网格未修改。[全库检查](../out/v66_review/checks/grid35.log) · [局部检查](../out/v66_review/checks/local_grid.log)
- 仍有三处电平差略高于 3 dB 的目标，分别为第 19、22、23 处。主唱接力从 17 增至 21 处，手法较集中。独立偏好校准的 Cardi B → Migos 仍选 blend，用户选过 bass_swap，这两首在本场未相邻。没有改动反馈或检查阈值。

## 复现

~~~bash
.venv/bin/python tools/replay_mix.py --cue out/playlist_v65_complete_phrases.cue.json --source music_sum_wav --output out/playlist_v66.wav --continuous-accepted
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tools/verify_mix.py out/playlist_v66.wav --score
.venv/bin/python tools/check_anchors.py out/playlist_v66.cue.json --source music_sum_wav
.venv/bin/python tools/check_vocal_phrases.py out/playlist_v66.cue.json --source music_sum_wav
.venv/bin/python tools/transition_audit.py out/playlist_v66.wav
.venv/bin/python tools/synth_check.py
.venv/bin/python tools/ramp_artifacts.py
.venv/bin/python tools/grid_audio_check.py
.venv/bin/python tools/grid_audio_check.py --source music_sum_wav
.venv/bin/python tools/calibrate_from_choices.py --strict
~~~
