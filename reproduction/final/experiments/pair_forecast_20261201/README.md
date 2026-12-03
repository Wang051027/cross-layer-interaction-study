# 七状态预测与六模型上游干预

每个三组有七个已知子集。在 36 张 dSprites 图像、六个冻结模型上，预测三组全选时两条末层通道对得分的作用方向，并测量上游阻断、中继恢复和单点开关回放引起的输出变化。模型 291 同时使用两处各固定 64 个开关及解除固定的背景。[实验设计与判据](DESIGN.md) · [实验报告](../../reports/dSprites_七状态预测末层通道与整网干预_2026-12-04.md)

## 复现

在 Python 3.12 环境，从公开仓库根目录运行。

```bash
python -m pip install -r reproduction/held_condition/requirements.txt
python -B -X utf8 reproduction/final/experiments/pair_forecast_20261201/reproduce.py --device cpu
```

使用 CUDA 时传入 `--device cuda`。默认输出到 `local_output/pair-forecast-时间戳/`。用 `--out` 指定目录，开发筛选会按模型保存进度。再次使用同一目录，会从已封存阶段接续。开发与留出各为 18 个配对，留出每个配对使用四个三组、两种强度。两个目标通道对读取相同的案例。

- `develop.py` 按开发条件筛选第二块输出 H、第三块第一处 ReLU 后的中继 K 以及各目标对的通道排名，保存形状转换与掩码的基线样本。
- `held.py predict` 只允许生成空、单组和双组源状态。它从预测的全选中间场计算捷径、开关、分类头和预选坐标，全部六模型写完后生成预测校验记录。
- `held.py measure` 在同一批坐标运行真实八状态，用原始分类头测量输出，逐例核对 11 月的已存结果。`routes.py` 定义每种干预及等预算随机对照。
- `score_held.py` 和 `forecast_metrics.py` 汇总判据，并核对七个已知角的开关位图和二阶得分。`compare_results.py` 比对独立复跑的名单、两个原始数组和 13 张表。`figure_results.py` 根据逐模型得分绘图。

## 表和读数

[方向计数](../../runs/dsprites_pair_forecast_20261204/directions.csv)按模型、目标对、强度和贡献阈值分别报告同向与反向召回。[整网误差](../../runs/dsprites_pair_forecast_20261204/output_errors.csv)使用真实与预测的带符号三阶得分，`nrmse` 为误差 RMS 除以实测 RMS，`mae` 单位为 logit。对方向，`control1` 指相同 16 通道固定末层开关，`control2` 指开发条件多数类。对干预，两个对照依次是零变化和开发条件平均变化。[逐模型判据](../../runs/dsprites_pair_forecast_20261204/model_scores.csv) · [五模型重复数及逐格剔除](../../runs/dsprites_pair_forecast_20261204/replication.csv)

[逐例得分](../../runs/dsprites_pair_forecast_20261204/case_scores.csv)中，`dh` 从原状态到阻断 H，`dk` 从阻断 H 到恢复 K，`two_sites` 在阻断 H 后回放两个末层开关。`y` 为八态三阶差分，`endpoint` 为三组全选时供体减受体的形状得分差，`pair` 与 `other30` 为目标两通道和其余 30 通道的合计三阶贡献。[干预幅度](../../runs/dsprites_pair_forecast_20261204/interventions.csv) · [逐例坐标](../../runs/dsprites_pair_forecast_20261204/gate_coordinates.csv) · [解除开关固定对照](../../runs/dsprites_pair_forecast_20261204/unlocked.csv)

`predictions.npz` 与 `measurements.npz` 使用相同轴顺序，`values[记录,干预,读数]`，干预名称和读数字段分别保存在 `arms`、`fields`。`keys` 依次为种子、强度乘 100、配对、三组掩码、目标角色（0 为开发端增强候选，1 为抵消候选）。`metadata` 依次为受体类别、供体类别、大小及角度索引。`positions[记录,名单,名次,坐标]` 包含定向和两份随机名单。坐标依次为通道、行、列，从 0 开始。`gate_bits` 的低七位对应空、单组和双组，第八位对应全选，最后一轴是原背景和 H 阻断背景。目标对的末层开关与实际得分均可按键直接取出。[跨设备数值核对](../../runs/dsprites_pair_forecast_20261204/replay_comparison.json)
