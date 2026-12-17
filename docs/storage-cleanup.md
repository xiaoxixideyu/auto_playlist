# 2026-12-16 · 清理历史产物

清理了 27 项，共 13.24 GiB 文件。系统可用空间从 94.66 增至 106.52 GiB，实际增加 11.86 GiB；文件大小与系统可用空间分别记录。随后生成 v72，占用空间另计。

## 清理范围

- 16 份旧完整 WAV 合并为同名 FLAC，包括 v58–v68、两份迁移实验及独立曲库的三个旧版本。逐块核对 16 位样本，10 份旧 FLAC 有历史舍入差，先按 WAV 重新无损编码并验证，再删除 WAV。
- 清理 v66、v68 的中间渲染音频，保留脚本、cue、计划及检查记录。
- 清理 `.cache/v64/` 中旧转写环境、依赖和模型，保留转写 JSON、标注生成脚本与日志。主 `.venv` 保持原样。

## 保留与核验

v69–v71 的成品、59:54 的 `v66_review/same_timeline` 原版、全部 `data/` 标注和 `out/audition/choices.json` 均保留。28 个关键文件的 SHA-256 前后相同。69 份现存分轨缓存全部仍能匹配保留的源素材，未清理这些缓存。原始素材、独立曲库素材、历史 FLAC、cue、plan、试听标注和检查报告均保留。

重放和摘录工具现在按 cue 查找 WAV 或 FLAC，因此旧版只有 FLAC 时仍能作精确舍入及 A/B 对照。导出的试听清单同时记录版本，能直接生成离线播放器。

[删除清单及归档 SHA-256](../out/cleanup_20261216/removed.json) · [保留文件的原哈希](../out/cleanup_20261216/protected.json) · [清理后核验](../out/cleanup_20261216/verification.json)

## 下次清理

`tools/cleanup_artifacts.py` 仅处理代码中列明的历史母带、中间渲染及旧转写环境，默认列清单。保留当前用于全批配平的 v69、前后对照 v70/v71、已认可原版及所有源素材。运行清理时另存日志：

```sh
.venv/bin/python tools/cleanup_artifacts.py --manifest out/cleanup_next/plan.json
.venv/bin/python tools/cleanup_artifacts.py --apply --manifest out/cleanup_next/removed.json
```

新版本保留当前 WAV、MP3、FLAC；历史版本保留 FLAC 和规划记录。临时完整渲染在验证结束后清理，人工标注持续保留。
