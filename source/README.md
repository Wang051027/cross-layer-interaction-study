# 研究源码

这里保存早期实验的共享代码。[`scripts/`](scripts) 包含截至 2026 年 11 月 1 日的 169 个研究脚本，[`upstream/CAT_MT_phase7_v0.7/`](upstream/CAT_MT_phase7_v0.7) 包含 9 个早期依赖。模型结构、二阶预测和中间层干预都能从这里追溯。[计算过程与源码阅读顺序](../docs/CODE_GUIDE.md)

11 月 1 日的复现脚本把本目录中的代码、已训练模型和输入复制到独立工作目录，重新执行四通道规则实验。[实验协议](../docs/RULE_DISCRIMINATION_20261101.md) · [复现脚本](../reproduce_latest.py)

11 月 10 日至 12 月 4 日的六组实验代码放在 [reproduction/final/experiments](../reproduction/final/experiments)。[最终实验入口](../reproduction/final/experiments/pair_forecast_20261201/README.md) · [全部研究源码索引](../docs/SCRIPT_INDEX.md) · [源码来源与校验值](../PROVENANCE.json)
