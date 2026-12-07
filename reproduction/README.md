# 实验索引

12 月的实验从 11 月定位的上游通道和下游开关出发，检验能否在看到真实三组响应之前预测干预结果。11 月和 12 月的实验沿用同一批 36 张 dSprites 图像，模型取自同一组六份冻结权重。其中一轮专门追踪模型 291 的两对末层通道。[模型权重](held_condition/runs/dsprites_20260929) · [输入图像与配对](held_condition/runs/dsprites_shape_donor_20261010/panel) · [运行环境](../docs/REPRODUCTION.md)

## 留出预测与通路干预

| 完成日期 | 研究问题与结果 | 方案或报告 | 代码与数据 |
| --- | --- | --- | --- |
| 12 月 4 日 | **七个状态能预测整网干预吗？** 五个复核模型上，上游阻断和中继恢复的三阶得分变化相对误差为 0.503、0.529。16 通道方案预测末层方向的均衡准确率为 64.96%。 | [最终报告](final/reports/dSprites_七状态预测末层通道与整网干预_2026-12-04.md) | [复现](final/experiments/pair_forecast_20261201/README.md) · [逐例得分](final/runs/dsprites_pair_forecast_20261204/case_scores.csv) |
| 11 月 26 日 | **模型 291 的两对末层通道由哪里驱动？** 23、30 号通道受上游阻断后翻转方向 14 次，恢复中继挽回 14 次。17、27 号翻转 23 次，挽回 11 次。 | [上游与开关报告](final/reports/dSprites_模型291两对末层通道的上游与开关_2026-11-26.md) | [复现](final/experiments/pair_origins_20261126/README.md) · [开关坐标](final/runs/dsprites_pair_origins_20261126/local_coordinates.csv) |
| 11 月 26 日 | **末层其余 28 个通道怎样分担和抵消贡献？** 开发条件排名前 4、8、14 的通道分别承接组外有符号投影的 36.01%、61.61%、83.17%。每个模型都测量了 28 个单通道和 378 个双通道组合。 | [组外通道报告](final/reports/dSprites_末层组外28通道的承接与抵消_2026-11-26.md) | [复现](final/experiments/outside_channels_20261126/README.md) · [单通道](final/runs/dsprites_outside_channels_20261126/channel_scores.csv) · [通道对](final/runs/dsprites_outside_channels_20261126/pair_scores.csv) |
| 11 月 26 日 | **锁定开关后，剩余效应从哪条支路传递？** 只让卷积分支变化时保留余量 RMS 的 94.20%，只让捷径变化时保留 7.05%。第一处四通道作用的 72.63% 经预选末层四通道以外的通道表达，按有符号投影计算。 | [支路与通道报告](final/reports/dSprites_两层开关阻断后的剩余传递路径_2026-11-26.md) | [复现](final/experiments/remaining_routes_20261126/README.md) · [连接效应](final/runs/dsprites_remaining_routes_20261126/link_scores.csv) |
| 11 月 25 日 | **能否预测 ReLU 翻转？** 两处 ReLU 的翻转 F1 为 0.907、0.816。用预测开关读出的最终三阶得分误差比为 0.4355，两层各锁定 64 个位置后，三阶响应 RMS 平均剩余 91.14%。 | [开关预测报告](final/reports/dSprites_三组通道的开关预测与八状态阻断_2026-11-25.md) | [复现](final/experiments/gate_forecast_20261125/README.md) · [逐模型结果](final/runs/dsprites_gate_forecast_20261125/teacher_scores.csv) |
| 11 月 10 日 | **中间层覆盖和固定梯度各影响多少？** 预测同样四个中间通道，用固定梯度读出时误差比为 1.0031，重新计算下游开关后为 0.4175。扩到 32 个通道并重算开关后为 0.3056。 | [覆盖与门控设计](final/experiments/output_bottleneck_20261110/DESIGN.md) | [与 11 月 25 日连续复现](final/experiments/gate_forecast_20261125/README.md) · [统计汇总](final/runs/dsprites_output_bottleneck_20261110/summary.json) |
| 11 月 1 日 | **固定四通道规则能否从中间层预测到输出？** 中间层三阶响应误差比为 0.8840，整网为 1.0031。四通道阻断和只保留两项的误差比分别为 1.0435、0.9693。 | [四项判据与规则](../docs/RULE_DISCRIMINATION_20261101.md) | [复现脚本](../reproduce_latest.py) · [逐例干预](held_condition/reference/tables/patches.csv) · [模型汇总](../results/rule_discrimination/analysis.json) |

## 从空间位置到通道组合

9 月先在 Fashion-MNIST 上替换前层的空间位置，随后用 dSprites 的方形、椭圆、心形控制输入条件。六个 dSprites 模型分别在 24,576 张图上训练，在 3,072 张受控验证图上形状三分类准确率均为 100%。后续干预使用冻结权重和归一化统计量。[训练、划分与对照](../source/reports/dSprites_旧研究再评估_2026-09-29.md) · [训练记录](../results/dsprites/README.md)

| 阶段 | 干预与读数 |
| --- | --- |
| 9 月 28 日 · 空间位置 | 在 64 张 Fashion-MNIST 测试图上改变前层四个位置。恢复 16 个中介位置后，原交互 RMS 仍剩 87.73%。只移植这些位置的重建误差为 89.55%。[首轮报告](../source/reports/跨层交互_首轮结果_2026-09-28.md) |
| 9 月 29 日 · 选择中介位置 | dSprites 上，全局固定、按类别固定、逐图选择 16 个位置，恢复后交互分别剩 71.20%、62.88%、61.16%。12,960 次主面板非空干预中，类别翻转 0 次。[逐项数值](../source/reports/dSprites_逐项结果表_2026-09-29.md) |
| 10 月 9–10 日 · 梯度 | 全强度下，四个源位置的梯度相对基准平均变化 120.38%，中间层为 14.43%。在形状配对上，起点梯度预测端点变化的相对 RMS 误差为 151.60%，沿替换路径做 32 点积分后为 0.46%。 |
| 10 月 11–13 日 · 三阶抵消 | 在八个通道的 56 个三元组中，纯三阶之和与四至八阶余项的余弦在恢复、移植时分别为 −0.930、−0.872。抹去中间层组合项后，输出的条件成对交互 RMS 剩 63.80%。 |
| 10 月 17 日 · ReLU 失效 | 把中间响应拆为空组与单组构成的基准 A 和组合残差 R。在 539 个强度切换后失效的状态中，只换 A 能重现 533 次失效，只换 R 能重现 15 次。 |
| 10 月 18–25 日 · 联合触发 | 要求整组跨过阈值、去掉任一成员就失效。满足三种背景检验的恢复有 26 条，来自 5 个模型的 15 个不同状态。组外背景有变化的 14 条中，原组的输出作用增强 8 条、削弱 6 条。 |
| 10 月 25 日 · 单点和联合阻断 | 在这 26 条记录中，阻断最强单点后，原组输出作用的 RMS 剩 97.99%。联合阻断最多 256 点后剩 37.63%，两组等预算随机对照剩 93.49%、93.19%。 |

[十月各阶段的逐模型数值与记录指纹](../results/stage_evidence.json) · [早期实验脚本](../source/scripts) · [九月训练与历史档案要求](../docs/REPRODUCTION.md)
