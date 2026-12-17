# Phase 1 验证记录 (2026-12-11)

按用户提供的六阶段优化计划先完成 Phase 1。每个听感阶段先试听确认再进入下一阶段。
本次以 v58 的 35 首曲序与片段为固定输入,重新运行真实 plan_all / render;
新版本 out/playlist_v59_phase1.wav,时长 59:03.185,与 v58 相同。

## 已实现

- bass_swap / tight / vocal_handoff 的 A/B 主唱包络独立于旋律层,
  B 在预定入口达到满增益,不再额外乘 sin 包络。
- 低频/鼓包络与 drums_open 共用调用方指定的小节交接点,不再用 0.55 覆盖 0.50。
- plan_transition 发现 (bars,fade) 震荡时固定长窗口,重新测量并禁用本处
  phrase_drop;仅在手法/窗口自洽且最终 tempo 稳定时返回。#10 的
  bass_swap/fade=2 已修为 bass_swap/fade=4。
- 预告使用 B→A 方向的八度折叠速度倍率,不再原始 bar 比值变速或取倒数。
- cue 记录实际 ramp_start / crossfade_end;verify_mix 按实际接缝量 after,
  同时显示 pre_ramp / pre_xf / after,手法统计打印真实 Counter。
- 新接缝检测发现旧版 #17 的鼓高通→干声相位硬切。交接后平滑旁路到干声,
  前半仍保留 percussion 滤波。同一实际接缝的台阶从 0.3572 降到 0.0129。
- check_anchors 支持 --source,缺素材报错并显示检查覆盖;此前默认 music_wav
  对 35 首集合只实际查了 5 处,现在 music_sum_wav 覆盖 34/34。
- 修正 level_jump_trace 给 plan_all 传线性增益而非 dB 的错误。
- .gitignore 保留唯一人耳偏好 out/audition/choices.json,其他成品与缓存仍忽略。
- audition_transition 增加 --compare-cue 成品摘录,输出 8 组前后对照与 manifest。

## 门禁与对照结果

| 检查 | 结果 |
|---|---|
| unittest discover -s tests -v | 69/69 通过(原 59 + 10 个回归用例) |
| grid_audio_check | 11 首全部通过,保留挪半拍对照 |
| synth_check | 同速/变速/八度/错位对照全部通过 |
| check_anchors --source music_sum_wav | 34/34 通过 |
| verify_mix --score | 时间轴/削波/断层/锚点/长度/接缝通过;原有 2 处电平超标仍失败 |
| calibrate_from_choices --strict | 原有 1 条偏好仍不匹配:用户 bass_swap,当前 blend |

正确测量窗口下,v58 max/mean/p90 为 7.63/2.23/4.89 dB;
Phase 1 为 7.63/2.22/4.92 dB。#8 God's Plan→Bank Account 7.63dB、
#21 Cardi B→Joey Bada$$ 约 6.42dB 尚未处理,不把它们伪装成测量问题。
手法熵仍为 1.93 bit,分布 bass_swap 16/blend 9/phrase_drop 4/echo_throw 3/tight 2。

FFmpeg ebur128 实测整体响度由 -16.2 降至 -16.7 LUFS,两版 peak 均 0.99。
恢复入口人声后峰值更大,现有全局 peak 缩放把整场再压低约 0.5dB。
Phase 1 没有提前引入 Phase 6 的限制器;该响度代价须随试听一并评估。

## 复现

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/grid_audio_check.py
.venv/bin/python tools/synth_check.py
.venv/bin/python tools/check_anchors.py out/playlist_v59_phase1.cue.json --source music_sum_wav
.venv/bin/python tools/verify_mix.py out/playlist_v59_phase1.wav --score
.venv/bin/python tools/calibrate_from_choices.py --strict
.venv/bin/python tools/audition_transition.py --from-cue out/playlist_v59_phase1.cue.json --compare-cue out/playlist_v58.cue.json --only 4,8,10,17,21,22,25,29 --output-dir out/phase1_review/comparisons
```

完整日志、冻结输入的渲染脚本与原始代码快照在 out/phase1_review/。
试听索引 out/phase1_review/试听.md,每条摘录未另行归一。
按计划等待本阶段人耳验收,再进入 Phase 2。
