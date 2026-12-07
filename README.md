# 神经元组合效应如何跨层传递？

同时改变前层的三个通道组，哪些下游 ReLU 会打开或关闭？这些变化经过哪些通道，在最终分类得分上叠加或抵消？

实验使用 36 张 dSprites 图像和 6 个独立训练的同架构残差卷积网络。在大小、角度和位置相同的两张形状图之间替换前层通道，测量供体形状与受体形状的分类得分差。三个通道组各自可以替换或保留，共有八种状态。用空组、三个单组和三个双组的响应预测三组全选，再用真实全选响应检验预测。实测全选值减去七个已知状态的二阶外推，就是这里研究的**三阶效应**。

[最终实验报告](reproduction/final/reports/dSprites_七状态预测末层通道与整网干预_2026-12-04.md) · [各阶段实验与结果](reproduction/README.md) · [源码阅读顺序](docs/CODE_GUIDE.md)

## 七个已知状态能预测什么？

模型 291 用于定位通路，另五个模型用于复核。每个模型在 18 个开发配对上选择通道，再在 18 个留出配对上检验。下表为五个复核模型在全强度干预下的等权平均。

| 预测目标 | 七状态预测 | 对照 |
| --- | ---: | --- |
| 两条末层通道的贡献同向或抵消 | 均衡准确率 **64.96%** | 固定末层开关 64.03%，按开发条件取多数方向 56.33% |
| 阻断第二残差块的两个上游通道，整网三阶得分改变多少 | 相对误差 **0.503** | 预测零变化 1.000，取开发条件均值 0.682 |
| 保持上游阻断，恢复第三残差块的两个中继通道，整网三阶得分改变多少 | 相对误差 **0.529** | 预测零变化 1.000，取开发条件均值 0.657 |

相对误差是预测误差的均方根除以实测变化的均方根，越低越好。阻断和恢复各有 **4/5** 个模型优于两条对照。逐一剔除六个留出的大小与角度条件时，整网得分的两项判据在 **6/6** 次复核中均通过，末层方向判据通过 **2/6** 次。以模型 291 的 17、27 号通道为例，根据七个状态提前判断方向，判对 **48/72** 条，给定真实的八个上游状态后判对 **70/72** 条。[逐模型结果](reproduction/final/runs/dsprites_pair_forecast_20261204/model_scores.csv) · [逐条件复核](reproduction/final/runs/dsprites_pair_forecast_20261204/replication.csv) · [逐例得分](reproduction/final/runs/dsprites_pair_forecast_20261204/case_scores.csv)

![六个模型的末层方向均衡准确率与两项整网干预相对误差](reproduction/final/runs/dsprites_pair_forecast_20261204/pair_forecast.png)

## 复现最终实验

克隆或下载仓库后，在仓库根目录使用 Python 3.12 运行以下命令。

```bash
python -m pip install -r reproduction/held_condition/requirements.txt
python -B -X utf8 reproduction/final/experiments/pair_forecast_20261201/reproduce.py --device cpu
```

程序重新选择开发通道，封存留出预测，运行真实干预，然后比对原始数组和 13 张结果表。本次输出保存在 `local_output/pair-forecast-*/`，其中 `replay_comparison.json` 的 `status` 为 `PASS` 表示核对通过。[环境与运行说明](docs/REPRODUCTION.md) · [实验步骤与字段](reproduction/final/experiments/pair_forecast_20261201/README.md)

| 仓库内容 | 入口 |
| --- | --- |
| 冻结模型与输入 | [6 份权重及冻结记录](reproduction/held_condition/runs/dsprites_20260929) · [36 张原图、形状标签及配对](reproduction/held_condition/runs/dsprites_shape_donor_20261010/panel) |
| 实验设计与原始结果 | [七状态实验设计](reproduction/final/experiments/pair_forecast_20261201/DESIGN.md) · [预测、实测和封存记录](reproduction/final/runs/dsprites_pair_forecast_20261204) · [历史实验索引](reproduction/README.md) |
| 实现与核验 | [源码索引](docs/SCRIPT_INDEX.md) · [跨设备复跑](reproduction/final/runs/dsprites_pair_forecast_20261204/replay_comparison.json) · [独立检出复跑](reproduction/final/runs/dsprites_pair_forecast_20261204/clean_replay_comparison.json) |
| 文件来源 | [源码来源](PROVENANCE.json) · [发布文件校验清单](MANIFEST.json) · [第三方数据与许可](THIRD_PARTY.md) |
