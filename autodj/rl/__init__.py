"""路线 B：基于专业人类 DJ 真实切歌样本的对抗判别器 + 离线强化学习（RL）衔接优化管线。

模块结构：
  - `features.py`      : 24 维抗作弊（歌手无关 / 编码器无关 / 响度无关）20 秒衔接音频表征；
  - `pro_extractor.py` : 从无标注专业人类 DJ Mix 长音频中自动定位真实换歌窗口（支持时间戳文件或 CLAP 突变检测）；
  - `discriminator.py` : PyTorch 残差 MLP 对抗判别器 + 四重反作弊对照组校验（防编码器/换歌手作弊）；
  - `env.py`           : 100% 合法不变量保护的衔接动作空间（每次动作都完整重跑 `plan_transition` + 渲染 20s 音频）；
  - `policy.py`        : PyTorch 上下文 RL 策略网络（REINFORCE + 基线），在离线自博弈中持续最大化无缝奖励。
"""
