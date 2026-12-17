# Hip-Hop 14 · 新歌单验证

2026 年 12 月 15 日。整场采用 14 首与原 35 首标注库指纹无交集的录音。每首使用一个连续片段，关闭历史偏好、认可配方和预告。以《20 Min》一类的热门旋律说唱和 Trap 为主，样本集中于相近风格，跨流派表现仍待验证。

[离线播放器](../out/hiphop_holdout/listen.html) · [调整版 MP3](../out/hiphop_holdout/pulse.mp3) · [调整版 FLAC](../out/hiphop_holdout/pulse.flac) · [13 处衔接连听](../out/hiphop_holdout/transitions.mp3) · [20 Min 前后两处](../out/hiphop_holdout/20-min.mp3) · [第 8 处 A/B](../out/hiphop_holdout/handoff-ab.mp3)

## 换歌单后，哪些环节能自动完成

- 通过 [落雪音源仓库](https://github.com/pdone/lx-music-source) 中的轻量音源 GDStudio 线路取得 4 首，星海音乐源网易云线路取得 10 首。[录音清单](../out/hiphop_holdout/recordings.json)记录来源、时长、专辑与文件及解码指纹。14 首均为 320 kbps 双声道 MP3，通过完整解码。FLAC 保存了混音母带的 16 位样本，原素材仍是有损来源。
- [未补标的盲跑](../out/hiphop_holdout/blind.plan.json)仅规划，目标 20 分钟。开启和关闭风格筛选的计划完全一致，14 首全部保留。[筛选明细](../out/hiphop_holdout/blind.selection.json)里仅 Life Is Good 待复核，5 个窗口中有 4 个提示异常。All Girls Are The Same 的演唱小节人声相对整混为 −14.1 dB，低于项目选歌建议。两首均保留，方便复听。这批曲目没有被自动剔除的反例，无法据此判断筛歌准确率。
- 盲跑没有匹配到新录音的句界，13 个入口全部退回仅伴奏。按分轨的两组局部转写、歌词时间和人声波形补充了[独立录音标注](../data/hiphop-holdout/phrases.json)，共 23 处句首和 12 处尾句。没有写入试听偏好。初次补标后自由重排的[计划](../out/hiphop_holdout/mix.plan.json)只匹配 11/13 处，All Girls Are The Same 和 XO TOUR Llif3 换了入口，超出已有标注。换歌单仍需句界资料，补标后也需要检查最终使用的片段。
- [保留盲跑选段的版本](../out/hiphop_holdout/holdout.mp3)长 19:45.05。以自动生成的[曲序与片段](../data/hiphop-holdout/clips.json)重新规划交接，13/13 处可播放完整标注句。另做了 19:30.77 的调整版，仅单独改第 8 处的交接方案。两版均保留初选的曲序及片段边界。第 8 处改变了实际使用的退出和进入时刻，其余曲对的计划沿用原版，上一首可用原速时长随新变速窗口一起复核。

## 为什么调整第 8 处

原方案把 Better Now 撤鼓的部分接到 Life Is Good 说话前的停顿。比较交接前后各十秒时只差 0.24 dB，窗口内仍有持续低谷。调整版让前曲在有鼓时唱完，下一首跳过对白，从说唱段的完整句首接入。先引入高频打击乐，在新歌开口附近换低频。[64 秒对比](../out/hiphop_holdout/handoff-ab.mp3)每段从前一句淡出结束前 12 秒开始，00:00 听原版，00:32 听调整版。摘录保留整场音量，仅在两端淡化 80 毫秒。

| 第 8 处 | 自动交接配合句界 | 单独调整 |
|---|---:|---:|
| 混合开始 | 10:07.05 | 10:00.69 |
| 前句淡出结束至新主唱开门 | 9.38 秒 | 1.37 秒 |
| 下一句首字 | 10:15.07 | 10:07.40 |
| 换鼓与低频 | 10:13.71 | 10:07.45 |
| 入口 400 毫秒峰值变化 | −10.12 dB | +0.25 dB |
| 成品交接段落拍能量与半拍对照 | 0.62 / 1.21 | 2.25 / 2.13 |

调整版的落拍能量仅略高于半拍对照。这一处是专门挑选的方案，尚未纳入自动选点规则。后续应优先验证双侧同时撤鼓、过渡窗口内长时间音量低谷与首句覆盖率，保留可以让人声自然换气的短留白。

## 试听时间表

整场由 Lil Mosey《Blueberry Faygo》开场。13 组连听每组 25 秒，前 7 秒是交接前的音乐。时间均来自调整版实际播放位置。

| 编号 | 连听 | 整场开始交接 | 新主唱首字 | 下一首 | 退出速度变化 | 前后电平差 |
|---:|---:|---:|---:|---|---:|---:|
| 1 | 00:00 | 00:59.47 | 01:01.77 | Lil Tecca - Ransom | -9.0% | 0.33 dB |
| 2 | 00:25 | 02:41.68 | 02:44.44 | Juice WRLD - Lucid Dreams | -7.0% | 0.24 dB |
| 3 | 00:50 | 04:16.27 | 04:22.46 | Playboi Carti - Magnolia | -2.7% | 0.40 dB |
| 4 | 01:15 | 05:53.53 | 05:55.95 | Juice WRLD - All Girls Are The Same | -0.7% | 0.09 dB |
| 5 | 01:40 | 06:32.61 | 06:37.21 | Lil Uzi Vert - XO TOUR Llif3 | -4.5% | 0.40 dB |
| 6 | 02:05 | 07:47.09 | 07:51.81 | Travis Scott - HIGHEST IN THE ROOM | -1.3% | 1.68 dB |
| 7 | 02:30 | 08:44.24 | 08:46.10 | Post Malone - Better Now | -5.1% | 2.93 dB |
| 8 | 02:55 | 10:00.69 | 10:07.40 | Future - Life Is Good | -2.4% | 0.14 dB |
| 9 | 03:20 | 11:32.03 | 11:33.81 | Travis Scott - BUTTERFLY EFFECT | -0.6% | 1.36 dB |
| 10 | 03:45 | 12:58.56 | 13:05.43 | Gunna - fukumean | -8.1% | 0.51 dB |
| 11 | 04:10 | 14:34.80 | 14:37.58 | Don Toliver - No Idea | -1.6% | 2.58 dB |
| 12 | 04:35 | 15:44.45 | 15:50.67 | Lil Uzi Vert - 20 Min | -3.6% | 1.97 dB |
| 13 | 05:00 | 17:42.06 | 17:44.06 | Roddy Ricch - The Box | -5.8% | 0.76 dB |

## 核验与局限

- [调整版成品](../out/hiphop_holdout/checks/pulse-score.log)的 39 个接缝和 [13 处锚点](../out/hiphop_holdout/checks/pulse-anchors.log)通过。零削波、零静音断层、零预告。前后电平差最大 2.93 dB、均值 1.03 dB、90 分位 2.58 dB。[原版](../out/hiphop_holdout/checks/holdout-score.log)对应 2.93、1.04、2.58 dB。最明显的差别发生在混合窗口内。
- [逐处审计](../out/hiphop_holdout/checks/pulse-audit.json)按过渡编号分组，前 6 处平均绝对电平差 0.52 dB，后 7 处 1.46 dB。最大差在 08:44 的 HIGHEST IN THE ROOM → Better Now。前后段的差异仍存在，不能仅凭电平判断人声快慢和风格契合。最大变速在第 1 处，约 −9.0%。
- [录音和句界校验](../out/hiphop_holdout/checks/pulse-phrases.log)的 13 个入口均与源录音及实际时间轴相符，其中 11 处也用了前曲尾句标注。第 10、12 处依靠原有退出策略，首曲开场单独处理。所有入口的前 240 毫秒与原人声波形相关性均优于前后各错开 250 毫秒的对照。分轨残留、词义、口条和舒适度仍需试听。
- [新素材整曲网格](../out/hiphop_holdout/checks/grid_tracks.log)通过 12/14。Blueberry Faygo 对齐度 1.41，低于 1.50。fukumean 为 2.89，半拍对照为 2.92。调整版[实际交接窗口](../out/hiphop_holdout/checks/pulse-readback.log)的 13 处均达到 1.50 并优于半拍对照，包含涉及这两首的第 1、10、11 处。仍保留整曲告警。
- [回读](../out/hiphop_holdout/checks/pulse-readback.log)确认 WAV 和 FLAC 共 51,630,795 帧逐样本相同，MP3 解码长度相同且峰值约 0.963。[174 项单元测试](../out/hiphop_holdout/checks/tests.log)、[默认网格](../out/hiphop_holdout/checks/grid_default.log)、[合成对照](../out/hiphop_holdout/checks/synth.log)和[播放器测试](../out/hiphop_holdout/checks/player.log)通过。[历史手法校准](../out/hiphop_holdout/checks/calibration.log)仍有 Cardi B → Migos 一处不符，两曲均未参与本场。

## 在项目根目录重跑

下列命令分别复查未补标的规划、盲跑选段配合独立标注的交接、调整版的精确窗口。后两项已核对重建的计划和对应成品的计划完全相同。保留本地素材和输出目录以便复现。

~~~sh
root=out/hiphop_holdout
dataset=data/hiphop-holdout
.venv/bin/python tools/replay_mix.py --playlist $dataset/input.json --no-preferences --minutes 20 --plan-only --output $root/work/blind-check.wav
.venv/bin/python tools/replay_mix.py --cue $dataset/clips.json --source $root/tracks --no-preferences --phrase-catalog $dataset/phrases.json --output $root/work/holdout-check.wav
.venv/bin/python tools/replay_mix.py --cue $root/pulse.cue.json --source $root/tracks --keep-timeline --no-preferences --phrase-catalog $dataset/phrases.json --output $root/work/pulse-check.wav
.venv/bin/python tools/check_vocal_phrases.py $root/pulse.cue.json --source $root/tracks --phrase-catalog $dataset/phrases.json
.venv/bin/python tools/grid_audio_check.py --source $root/tracks
~~~
