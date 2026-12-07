# 从设想到代码的阅读顺序

## 七状态预测的计算过程

最终实验给三个源通道组 A、B、C 各取“保留”或“替换”两个状态。对任意一个读数 `X`，先用七个已知状态计算 `Q = X_AB + X_AC + X_BC − X_A − X_B − X_C + X_空组`。实测三阶响应为 `X_ABC − Q`。中间层的 `X` 是通道激活图，输出端的 `X` 是供体形状减受体形状的得分差。[最终实验设计](../reproduction/final/experiments/pair_forecast_20261201/DESIGN.md)

| 想看哪一步 | 代码中的计算 |
| --- | --- |
| 上游和中继通道如何选出 | 在开发配对上选择第二残差块的两个上游通道 H、第三残差块第一处 ReLU 的两个中继通道 K，并为两条目标通道的读出排列候选通道。[develop.py](../reproduction/final/experiments/pair_forecast_20261201/develop.py) |
| 七个状态如何得到留出预测 | `predict` 先外推全选时的中间激活，再从同一中间场计算卷积分支、捷径和下游开关。六个模型的预测封存后，`measure` 才运行真实八状态。[held.py](../reproduction/final/experiments/pair_forecast_20261201/held.py) |
| 哪些变化真正传到输出 | 在 H 阻断、K 恢复、末层单点和两点回放等条件下重算分类得分。读出分别记录目标两条通道及其余 30 条的贡献。[routes.py](../reproduction/final/experiments/pair_forecast_20261201/routes.py) |
| 怎样从逐例记录得到主结果 | 先求每条记录的方向和带符号得分误差，再在模型内汇总，比较两条基线并逐一剔除留出条件。[指标定义](../reproduction/final/experiments/pair_forecast_20261201/forecast_metrics.py) · [评分与复核](../reproduction/final/experiments/pair_forecast_20261201/score_held.py) |
| 怎样判断复跑一致 | 核对通道名单、空间坐标、开关位图、两个原始数组和 13 张表。[compare_results.py](../reproduction/final/experiments/pair_forecast_20261201/compare_results.py) |

[各阶段源码索引](SCRIPT_INDEX.md) · [复现命令与结果字段](../reproduction/final/experiments/pair_forecast_20261201/README.md)

## 早期空间位置干预与中介效应

9 月的实验用空间位置建立交互和修补的测量方法，11 月 1 日的实验将干预单位换为前层通道组。[四通道预测规则与阈值](RULE_DISCRIMINATION_20261101.md)

1. **明确要解释的量。** `source/scripts/joint_response.py` 把一次干预组合看成布尔立方体上的一个点，用空、单点和成对响应构造预测。`run_demo.py` 直接用真实缓存响应演示低阶预测何时失效。
2. **把“层间关系”定义成条件交互。** `cross_layer_mechanism.py` 的 `design` 生成 16 个组合与 24 个差分；`pair_difference` 计算背景条件下的二阶有限差分。稳定仿射映射产生零差分，跨越 ReLU 状态可能产生非零差分。
3. **逐层追踪计算。** 同一文件的 `trace` 和 `decomposition` 复用模型权重与残差连接，区分固定基线门控下的传播和非线性修正。分量之和应等于输出交互。
4. **用干预检验传递。** `dsprites_mechanism.py` 的 `patch` 在完整 block2 输出上执行恢复和移植。`project` 定义 margin／中心化向量目标，`contrasts` 定义交互；`finite_scores` 根据真实单点修补评分。
5. **控制替代解释。** `run_dsprites_mechanism.py` 按开发、冻结、逐图半强度选点、冻结、完整强度评价的顺序执行；比较全局固定、按类别固定、逐图、随机、完整可达池等方案。
6. **理解输入和模型。** `prepare_dsprites.py` 下载固定官方源、按因素整组划分、排除跨集合精确像素重复并构造严格平移。`dsprites_teacher.py` 重训六个三类模型，仅用验证损失选权重。模型块定义在 `residual_teacher.py`。
7. **独立核验。** `test_*` 提供已知答案与原 `forward` 钩子对照；`audit_dsprites_results.py` 用另一种差分矩阵和投影运算重算全部结果。运行 `python -B run_checks.py` 执行这些检查。

四个源坐标位于 block1，中介集合位于 block2。

常用数组：`natural[图,组合,类]`；`patched[图,方案,恢复或移植,组合,类]`；`contributions[图,非线性阶段,差分,类]`。每张图的 24 个差分共享同一组原始输出。

两项主要比率分别是恢复后剩余交互 RMS／原交互 RMS，以及移植交互与原交互之差的 RMS／原交互 RMS。两项均越低越好。原交互接近零时，比率留空。
