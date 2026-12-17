# v70 · 在排歌前筛查律动和伴奏

[70 秒试听](../out/v70_review/passionfruit.mp3) · [新旧对照](../out/v70_review/对照试听.html) · [连听 5 分 15 秒](../out/v70_review/continuity.mp3) · [整场 MP3](../out/playlist_v70.mp3) · [FLAC](../out/playlist_v70.flac) · [曲目和时间表](../out/v70_review/筛选.md)

## 《Passionfruit》之后

v67 在 41:54.7 开始变速，42:12.0 进入《TINTS》，42:13.6 新人声就出现。即使只降速 2.73%、前后电平只差 0.58 dB，听者仍觉得舒缓的前曲和后一首的跳跃感不搭。新的配对否决覆盖了早先对这个交接的认可。《Fade》单独记为本场不合适。两条反馈都保留在 [试听记录](../data/listening-feedback.json)。

v70 沿用 [v69](v69-mix.md) 的片段，跳过《TINTS》和《Fade》。从《Passionfruit》接 SZA 和 Calvin Harris 的《The Weekend (Funk Wav Remix)》，随后进入《No Role Modelz》。全长 55:10.90。保留原文件、旧版和其余 31 处相邻曲对的手法、窗口、起句。没有为补足原时长拉长片段。

- 41:48.2 至 42:12.9，前曲用 11 小节从 112.15 降至 102.13 BPM。减速 8.94% 是本版最大的变速，旧版全场最大为 6.5%。
- 前句约 42:12.4 结束。42:12.9 进入四小节过渡，42:17.6 交出鼓和低频。42:19.6 新主唱开口，42:22.3 第一句结束。两句之间约 7 秒有伴奏。
- 新句取自源文件 25.69–28.41 秒。两段原人声转写都定位到同一句问句。成品识别对首词不稳定。检查了实际包络和成品波形，首字处已经达到设定增益。前 120 毫秒与对应人声的相关系数为 0.759，前后错开 250 毫秒分别为 −0.022 和 0.021。是否听清第一个字仍需耳测。
- 用成品检测的四小节拍点对齐度为 4.57，故意挪半拍后为 1.70。新歌原录音前八小节对应为 2.34 和 0.82。起音检测只用于检查拍位。[局部对照](../out/v70_review/checks/local.log)

## 自动选择如何生效

1. 从现有时间轴重放时用原片段。从头建单时先为每首取约 150 秒的代表片段，再按筛后首数迭代目标时长。对每个片段均匀取五个八小节窗口，跳过速度不稳、近静音或无可靠鼓点的窗口。所有电平先用逐曲实际增益换算。缓存只存窗口特征，比较与取舍每批都重算。
2. 比较低鼓正反拍、高频打击密度、正拍占比、延音、伴奏分轨和频谱占比。用本批中位数和绝对中位差缩放，在九维特征里找最近三首。只有律动和伴奏两方面都远离主体、附近没有相似同伴、至少三个窗口有一致证据，才建议跳过。每首至少四个有效窗口，全批至少十二首可比。自动候选超过可比曲目的五分之一时统一只提示复核。
3. 仍被认可的曲对成员受保护。明确的整场反馈按录音指纹匹配，原批与当前批的交并比达到一半才沿用。原文件改名仍能识别。配对否决单独生效。最后在余下素材中检查速度邻居。筛选结果包含源文件指纹、测量区间、近邻、原下标和取舍原因。

| 原片段的结果 | 同向窗口 | 三个近邻平均距离 | 处理 |
|---|---:|---:|---|
| TINTS | 5/5 | 1.525 | 自动跳过，用户否决的是配对 |
| Fade | 3/5 | 1.446 | 本场明确排除，关掉反馈也达到自动筛选线 |
| Passionfruit | 5/5 | 1.171 | 保留，最近邻是 The Weekend、ONLY ONE 和 No Role Modelz |
| Starboy | 2/5 | 1.178 | 保留供复核 |

本批的近邻距离阈值为 1.361。关闭历史反馈后，在相同片段上也只跳过前两首。阈值在这批录音上探索，尚未经过独立曲库验证。变换片段后结果会变。[五组对照](../out/v70_review/筛选.md)中，《Fade》在四组触发，《TINTS》三组，《Starboy》一组。原片段重复计算的结果一致，读取缓存的对照从 26.84 秒缩至 0.05 秒，均不计初始化。

从头规划 55 分钟的另一次测试只跳过《Fade》，《TINTS》放在开场，避开《Hot》和《Passionfruit》。补充《Save Yours》《No Role Modelz》的完整句首后，两处仅伴奏回退恢复了主唱。33 处均命中句首标注，预测 55:02.9。这次只验证规划。v70 的计划和筛选清单重跑一致。[结果](../out/v70_review/checks/listing.log)

## 验证与限制

- 169 项测试、默认 11 首网格、合成对照、32 处锚点、32 处入口句界、96 个音频接缝通过。14 处使用退出句标注。全场无预告、无削波、无静音断层，最高峰值为 0.99。WAV 与 FLAC 全长 146,010,713 帧逐样本一致，MP3 解码帧数相同，峰值 0.971。
- [59:54 原版](../out/v66_review/same_timeline.wav)标出的 10 处和另外 2 处认可窗口逐样本一致，23:04.6 至 30:50.2 之间连续 20,533,333 帧相同。为维持原版 16 位舍入恢复了 35 个声道样本，每处差异均不超过一个量化单位。
- 全场 10 秒电平差绝对值最大 4.98、均值 1.58、90 分位 2.82 dB。新交接电平差 1.58 dB，入口 400 毫秒峰值变化 −0.03 dB，后续三个 10 秒窗口的响度差分别为 −0.13、−0.36、−0.09 LU。后半场电平差均值 v69 为 2.13，v70 为 2.12 dB，曲目数量已改变。风格是否合适仍以听感为准。
- 扩展到源库 35 首的网格检查中，Praise The Lord 为 1.31、Nights 为 1.13、Fade 为 1.44，低于 1.50 线。前两首仍在场。独立手法偏好 Cardi B → Migos 仍选 blend，试听标注为 bass_swap。该曲对未在本场相邻，保留原门槛和标注。

[音频检查](../out/v70_review/checks/score.log) · [录音对照](../out/v70_review/checks/readback.log) · [句界](../out/v70_review/checks/phrases.log) · [网格](../out/v70_review/checks/grid35.log) · [手法偏好](../out/v70_review/checks/calibration.log) · [测试](../out/v70_review/checks/tests.log)

## 重跑

只筛选新歌单，清单写入同名的 .selection.json。加 --no-style-filter 会关闭自动风格筛选，加 --no-preferences 会停用历史反馈。两者互相独立。

~~~sh
.venv/bin/python -m autodj.cli music_sum_wav -o out/selection_check.wav --select-only
~~~

按原片段重放，保留旧音频。只校验计划时加 --plan-only。

~~~sh
.venv/bin/python tools/replay_mix.py --cue out/playlist_v69.cue.json --source music_sum_wav --output out/v70_check.wav --curate --continuous-accepted --preserve-rounding
~~~

用既有 WAV 摘录重建离线对照播放器。

~~~sh
.venv/bin/python tools/compare_mix.py --pair out/v70_review/ab/manifest.json 25 --pair out/v69_review/ab/manifest.json 21 -o out/v70_review/对照试听.html
~~~
