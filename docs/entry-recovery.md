# 离线混音的首句与音量复查

[六组对照试听](../out/entry_review/对照试听.html) · [11 首整场](../out/entry_review/set-11.flac) · [7 首整场](../out/entry_review/set-07.flac) · [逐处测量](../out/entry_review/checks/levels.json)

两处原本超过 6 dB 的交接都错过了可用的首句，句界保护使整段只剩很轻的伴奏。新版从同一录音找回完整首句，沿用原来的分轨、变速、母带和检查阈值。以下对照使用本地素材，音频和报告留在 `out/entry_review/`，未纳入版本库。听感待确认。

## 建议先听前三组

| 试听顺序 | 新版交接位置 | 曲对 | 原版跳变 | 新版跳变 |
| --- | ---: | --- | ---: | ---: |
| 1 | 13:31.52 | Wanna Kick It → Ice Frozen Wrist | 11.85 dB | 0.85 dB |
| 2 | 00:36.40 | rockstar → God's Plan | 31.09 dB | 0.55 dB |
| 3 | 03:42.16 | SICKO MODE → HUMBLE. | 2.37 dB | 3.66 dB |
| 4 | 01:41.53 | God's Plan → See You Again | 4.84 dB | 0.02 dB |
| 5 | 14:57.76 | Ice Frozen Wrist → What Did I Miss | 0.53 dB | 0.02 dB |
| 6 | 11:29.42 | Turn Up → MILLION DOLLAR BABY | 0.24 dB | 0.24 dB |

播放器按交接起点对齐，默认播放新版。空格播放或暂停，A 和 B 原位切换。每组始于交接前 10 秒。第 3 组要留意新进主唱是否太响，第 6 组是已认可的对照。没有人声入口的摘录会禁用“开口前”。

两版均从实际成品 WAV 截取。11 首和 7 首场次的新版摘录分别统一减去 0.18 和 1.81 dB，抵消整场母带增益的变化，保留曲间的音量差和真峰值保护效果。未逐段归一，整场 FLAC 和 MP3 保留正式导出的音量。[试听清单](../out/entry_review/manifest.json)记录两版各自的起止点和校准量。

## 如何选择入场

1. 照常筛歌、排序和搜索时长，确定最佳方案后才复查仅剩伴奏的交接。在搜索途中提前入场会影响下轮所有歌曲的目标片段长度。独立 14 首测试中，这种做法曾把平均跳变从 1.61 提到 1.92 dB，最终版本保留原结果。
2. 优先在原片段内查找更早的小节线。保留完整句首、起音余量、稳定速度和下一段退场空间，要求入口鼓点能承接。Ice Frozen Wrist 的伴奏起点从原曲 42.70 秒回到 21.36 秒，首句为 26.70–29.10 秒。HUMBLE. 从 90.80 秒回到 81.20 秒，首句为 83.91–87.20 秒。
3. 若可用的标注在原片段前，先按本场逐曲增益和分轨配平，比较上一首退出前 12 秒和交接结束后 12 秒的逐秒 RMS 中位数。仅伴奏时按同帧原混减去人声，并扣除实际入场延迟。预计下降超过 8 dB 时，才尝试平移整段，保留小节数、稳定速度、完整高能窗口和原片段的一部分。God's Plan 仍用 28 小节，从 74.74–161.78 秒移至 24.98–112.04 秒，首句为 28.08–30.60 秒。
4. 试算最多一次。重新计算本场增益、配平及相邻过渡，检查真实退出界和总时长。若会丢失已保留的完整首句、改变认可交接的配平，或换段后落差仍达 8 dB，则撤回。原本已满足 15 秒时长误差的场次须继续满足，超出时只多留一个小节的余量。没有可靠句首时仍只放伴奏。

## 规划耗时

基线为 `794370e`。同机、同一虚拟环境、已有分析和分轨缓存。每版独立启动进程，每组先加载原曲，再预热一次，取三次 `plan_set` 的中位数。计时包含筛歌、排序、选段、配平和交接规划，不含解码、首次分轨、渲染和导出。首句复查已计入新版总时间。

| 输入和目标 | 旧版规划 | 新版规划 | 耗时减少 | 其中首句复查 |
| --- | ---: | ---: | ---: | ---: |
| 11 首，20 分钟 | 4.72 秒 | 2.65 秒 | 44% | 0.11 秒 |
| 9 首筛至 7 首，6 分钟 | 2.40 秒 | 1.40 秒 | 42% | 0.13 秒 |

一次规划内只复用相同录音、网格和时间窗口的节拍对齐结果，原曲短时峰值按录音和窗口复用，乐句相位按曲线及两端边界复用。每次仍按当前增益、曲序和可用长度决定交接。规划结束后即释放。[旧版计时](../out/entry_review/checks/plan-before.json)和[新版计时](../out/entry_review/checks/plan-after.json)包含每轮结果。单独核对复用前后，两组 WAV、FLAC、MP3 和筛选清单均逐字节相同，cue 仅输出路径不同。

## 成品检查

`verify_mix` 按实际交接前 10 秒与交接结束后 10 秒的电平中位数之差取绝对值。两组短场次的筛选与顺序均未变，16 处交接均有完整首句，48 处接缝通过。11 首场次第 9 处变速开始前的音频在母带处理前逐样本相同，包含第 7 处认可窗口。

| 测试 | 新版时长 | 最大跳变 | 平均跳变 | 结果 |
| --- | ---: | ---: | ---: | --- |
| [11 首](../out/entry_review/checks/set-11-score.log) | 16:28.80 | 11.85 → 2.07 dB | 1.95 → 0.80 dB | 仍短于 20 分钟目标 |
| [7 首](../out/entry_review/checks/set-07-score.log) | 06:35.37 | 31.09 → 3.89 dB | 7.19 → 1.59 dB | 仍长于 6 分钟目标 |
| [独立 14 首](../out/entry_review/checks/set-14-score.log) | 20:11.46 | 5.61 dB | 1.61 dB | 53,425,378 帧浮点音频相同，第 8、11 处仍仅伴奏 |
| [33 首重放](../out/entry_review/checks/set-33-score.log) | 55:10.90 | 4.98 dB | 1.58 dB | 146,010,713 帧浮点音频相同，包括 12 处认可窗口 |

333 项 Python 测试、2 项 Rust 测试、节拍网格与合成错位对照通过。四个场次都没有削波、静音断层、异常接缝或预告。实时 11 首和手动切歌对照分别为 39,907,981 帧、6,879,600 帧，浮点音频和交接记录均未变。实时测试使用本地录音和软件时钟，未做声卡长时间播放。独立偏好校验仍有 Cardi B → Migos 一处不符，人工选择 `bass_swap`，规划选择 `blend`。保留原标注和手法规则。

## 复测

```sh
.venv/bin/python -m autodj.cli music_wav --minutes 20 -o out/check11.wav
.venv/bin/python -m autodj.cli music_test_wav --minutes 6 -o out/check07.wav
.venv/bin/python tools/verify_mix.py out/check11.wav --score
.venv/bin/python tools/verify_mix.py out/check07.wav --score
.venv/bin/python tools/check_vocal_phrases.py out/check11.cue.json --source music_wav
.venv/bin/python tools/check_vocal_phrases.py out/check07.cue.json --source music_test_wav
.venv/bin/python tools/benchmark_mix.py --offline music_wav --minutes 20 -o out/check11-times.json
```

基准报告的 `seconds.plan_set` 提供规划耗时，`seconds.recover_entries` 单列首句复查。长场次按 [v72 重放步骤](v72-mix.md)执行，比较浮点音频时不启用历史量化舍入。
