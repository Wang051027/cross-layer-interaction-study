# 实验复现

## 准备环境

从 GitHub 克隆仓库，或解压下载的 ZIP。以下命令从含有 `README.md` 和 `check_repository.py` 的仓库根目录执行。

```bash
git clone https://github.com/Wang051027/cross-layer-interaction-study.git
cd cross-layer-interaction-study
```

实验使用 Python 3.12。可在 Windows PowerShell 中用 `py -3.12 -m venv .venv` 建立环境，之后用 `.\.venv\Scripts\python.exe` 执行下文的 `python` 命令。Linux 和 macOS 对应的命令为 `python3.12 -m venv .venv`，解释器为 `.venv/bin/python`。

```bash
python -m pip install -r reproduction/held_condition/requirements.txt
python -B check_repository.py
```

安装后即可使用仓库中的六个冻结模型、输入图像和参考记录离线复现。文件校验核对发布清单的 SHA-256，并检查 Python 语法。[固定依赖版本](../reproduction/held_condition/requirements.txt) · [模型权重](../reproduction/held_condition/runs/dsprites_20260929) · [图像和配对](../reproduction/held_condition/runs/dsprites_shape_donor_20261010/panel)

## 12 月 4 日 · 七状态预测与六模型干预

```bash
python -B -X utf8 reproduction/final/experiments/pair_forecast_20261201/reproduce.py --device cpu
```

入口先在开发配对选择通道，再依次封存预测、运行真实八状态、评分并核对参考结果。有兼容 GPU 时可用 `--device cuda`。默认每次在 `local_output/pair-forecast-*/` 生成新的运行目录。需要续跑时，用 `--out` 传入上次的输出目录。

| 核对内容 | 本次输出目录中的文件 |
| --- | --- |
| 运行是否与参考结果一致 | `replay_comparison.json` 中的 `status` 为 `PASS`。名单、坐标和开关位图逐项匹配，浮点数使用报告中的容差。 |
| 每个模型的预测表现 | `model_scores.csv` 给出逐模型判据，`replication.csv` 给出五模型汇总及六次逐条件剔除。 |
| 某一条通道组合的预测与实测 | `case_scores.csv` 按模型、强度、配对、三组掩码和目标通道对记录得分。`gate_coordinates.csv` 给出开关坐标。 |
| 原始响应与冻结顺序 | `predictions.npz`、`measurements.npz` 保存原始数组，`selection_seal.json`、`prediction_seal.json`、`measurement_seal.json` 记录各步文件指纹。 |

[逐步实现与数组字段](../reproduction/final/experiments/pair_forecast_20261201/README.md) · [原始 CPU 与 CUDA 核对](../reproduction/final/runs/dsprites_pair_forecast_20261204/replay_comparison.json) · [独立检出复跑记录](../reproduction/final/runs/dsprites_pair_forecast_20261204/clean_replay_comparison.json)

## 其他实验与示例

11 月 10 日至 26 日各轮的复现入口与结果表可在[实验索引](../reproduction/README.md)按研究问题查找。开关预测入口会连续运行 11 月 10 日和 25 日两轮实验。

- `python -B run_dsprites_demo.py` 从缓存响应重算三张 dSprites 图像的指标。`python -B run_demo.py` 对四张 Fashion-MNIST 图像比较单点和成对预测。两个示例的依赖均在 [requirements-demo.txt](../requirements-demo.txt)。
- `python -B run_checks.py` 核对加性、阈值、高阶交互和中介控制的已知答案，并在固定随机网络上核对前向钩子与显式计算。[数值检查记录](../checks/numerical_controls.json)

## 11 月 1 日 · 四通道规则判别

根目录的 `reproduce_latest.py` 是 11 月 1 日实验的原始复现命令。使用同一 Python 3.12 环境运行。

```bash
python -B -X utf8 reproduce_latest.py --device cpu
```

可用 `--device cuda` 选择 GPU，省略设备参数时自动选择 CUDA 或 CPU。默认输出为 `local_output/held-condition-*/`。此版本用 `--output` 指定待创建的输出目录。[设计与四项主判据](RULE_DISCRIMINATION_20261101.md)

1. 入口校验发布文件，将源码和输入复制到独立工作目录，核对原协议里的七份代码指纹和七个输入指纹。冻结版本存放在 [protocol_sources.zip](../reproduction/held_condition/protocol_sources.zip)。
2. 从 `design.json` 开始，重新划分条件、拟合六组参数并封存，随后生成预测和阻断名单。
3. 测量全部八个子集角上的阻断和只保留，独立核验真实模型前向，计算两种强度下的统计、事后诊断、图表和报告。程序构建并校验新的交付清单。
4. 与原记录核对划分、六组参数、四项主判定、逐案例及阻断结果和模型级统计。浮点比较的相对和绝对容差分别为 `1e-8`、`1e-9`。计数与标识精确核验。参数、预测和实测文件的 SHA-256 匹配数另行记录。

`comparison.json` 在本次输出目录顶层。报告位于 `experiment/source/reports/`，逐例结果位于 `experiment/source/runs/dsprites_rule_discrimination_20261031/tables/`。预测和实测数组位于同一运行目录的 `predictions/` 和 `measurements/`。

2026 年 11 月 10 日的 Windows 复跑使用 Python 3.12.14。CUDA 环境重新生成的 6 个拟合、12 个预测和 12 个实测文件全部与原件逐字节相同。全新 CPU 虚拟环境的数值比较通过，四项判定一致。两次均核对 864 条案例、4,320 条阻断与只保留记录和 516 行模型级统计。[验证记录](../checks/held_condition_replay.json)

[复跑输入](../reproduction/held_condition/runs) 含六个 `teacher.pt`、36 张图的 `panel/data.npz`、原始哈希及 24 个历史参考数组文件。10 月 10 日的十二个参考文件用于比对模型原始 logit，10 月 13 日的十二个文件用于事后梯度投影和中间响应范数。9 月 29 日的交付清单使用公开摘录，保留原清单哈希及所需条目的原始哈希。模型冻结记录、两轮参考数组与清单、[本实验的冻结记录](../reproduction/held_condition/reference) 均保留原文件字节。

## 9 月训练及更早历史实验的额外依赖

11 月 1 日的复跑包使用固定的 36 张图像。`source/` 对应原研究项目根目录。历史入口从 `data/`、`runs/` 和 `audit/` 读取记录。

完整 dSprites 增量运行所需条件：

- 由 `prepare_dsprites.py` 获取的官方固定版本，以及本研究受控划分；解压后的图像数组约 3.02 GB。
- 三份旧交付清单及其所有被核验文件：`runs/cross_layer_20260928/delivery_manifest.json`、`runs/adaptive_mediator_20260928/delivery_manifest.json`、`audit/joint_response_manifest_20260925.json`。
- 原 Fashion 模型、验证图和选点记录，供 `fashion_portability()` 在同一模型上比较新旧公式。
- 原协议列出的源码版本及对应 SHA-256。

## 早期 dSprites 执行顺序（2026 年 9 月 29 日）

准备上述原始档案后，按以下顺序执行各阶段。

```text
prepare_dsprites.py --stage fetch
prepare_dsprites.py --stage extract
prepare_dsprites.py --stage prepare
dsprites_teacher.py --stage init
dsprites_workflow.py --stage train-safe
run_dsprites_mechanism.py --stage init
run_dsprites_mechanism.py --stage develop
run_dsprites_mechanism.py --stage freeze
run_dsprites_mechanism.py --stage select
run_dsprites_mechanism.py --stage seal
run_dsprites_mechanism.py --stage evaluate
run_dsprites_mechanism.py --stage summarize
run_dsprites_mechanism.py --stage verify
audit_dsprites_results.py
audit_dsprites_data.py
summarize_dsprites_factors.py
tabulate_dsprites_results.py
```

初始化时指定新目录。报告脚本会写入研究状态和结果文件。

## 环境与已知问题

- 发布核验使用 Python 3.12.14，具体版本见 `checks/release_checks.json`。历史训练使用 PyTorch 2.12.1+cu132，训练精度为 float32，干预精度为 float64，TF32 关闭。
- 首版 `dsprites_teacher.py` 最后一条日志的 `utc` 键重名。六个检查点、训练历史和模型冻结已在日志异常前保存。`dsprites_workflow.py --stage train-safe` 将训练完成时间写入单独的字段。记录见 `results/dsprites/training_logging_incident.json`。
- 早期报告绘图使用 Windows 中文字体路径；其他系统需要配置可用字体。
- 六个历史打包脚本使用相对路径，运行时需要相应的可视化和文献档案。
- dSprites 的核心投影和修补按张量尺寸适配。早期实验固定四个源点与 64 候选，后续实验使用四个源通道组。各阶段仍使用三类输出、三残差块及各自固定的候选规则。

`results/dsprites/` 保存 9 月 29 日的训练记录、原始协议和审计结果。
