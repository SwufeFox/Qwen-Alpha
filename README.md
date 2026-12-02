# Qwen-Alpha

Qwen-Alpha 是一个日频加密资产研究原型。它检验冻结 Qwen 能否改善未来五日因子 RankIC 预测，并研究同一组市场 tokens 能否读出不同的同期市场属性。仓库保存可复算的实验、规格和结果。

## 研究结论

| 研究问题 | 已得到的结果 | 证据 |
|---|---|---|
| 冻结 Qwen 能否改善未来五日 RankIC 预测？ | 在复用开发期，冻结预训练 Qwen 相对训练期因子中位数的 MAE 改善约为 **−0.03%**，95% 配对区间跨零。 | [冻结 Qwen 筛查](experiments/rankic/research/future-qwen-screen-02/report.json) |
| 上下文配对排序能否选出更好的每日 Top-3？ | 单次冻结前向复验中，训练期因子中位数为 **0.12238**，上下文配对排序为 **0.11795**。差值 **−0.00443**，95% 区间 **[−0.01848, +0.01210]**，未达到扩展门槛。 | [前向复验](experiments/rankic/forward-confirmation/validation/report.json) |
| 扩展 Qwen 规模或加 LoRA 能否改善同期市场读出？ | 4B 冻结臂的轮动自然 MAE 低于 0.6B 冻结臂。三条 GPU 实验臂均未通过轮动联合门槛。 | [A/B/C 配对比较](experiments/market-understanding/scale-comparison.json) |
| 能否降低离散度读出受无关偏移的影响？ | **开发期三个种子均通过。** 独立中心化岭回归的自然 MAE 为 **0.01552**，完整观测下漂移为 **0**，指定缺失情形下漂移下降 **64.9%–70.5%**，广度和轮动预测字段逐字节一致。新窗口确认规则已冻结，等待数据。 | [隔离实验](experiments/market-understanding/market-query-isolation-01/report.json) · [确认规格](experiments/market-understanding/specs/market-query-isolation-forward-01.json) |

RankIC 是因子信号与未来五日收益的横截面 Spearman 相关。每日 Top-3 比较的是所选因子的实现 RankIC。同期轮动、广度和离散度读出使用决策时点已可见的面板。当前未来 RankIC 工程基线为训练期因子中位数。

## 仓库导航

| 目录 | 内容 |
|---|---|
| [`experiments/rankic/`](experiments/rankic/README.md) | 未来 RankIC、日度候选排序、基线和前向复验。 |
| [`experiments/market-understanding/`](experiments/market-understanding/README.md) | 同期市场读出、Qwen 规模对照、离散度隔离及干预诊断。 |
| [`qwen-alpha-starter/`](qwen-alpha-starter/README.md) | 当前 Python 包、配置、协议和测试。 |
| [`tools/`](tools/README.md) | 本地复算、专项实验与 Colab 终端入口。 |
| [`reference/starter-v0.1/`](reference/starter-v0.1/README.md) | 初始源码与证据快照。 |

实验目录沿用冻结规格中的任务 ID，例如 `market-query-isolation-01`。目录内的 `experiment.json` 记录实际配置和指纹，`report.json` 记录结果，`verification.json` 保存独立复算。RankIC 的部分历史实验把这些文件放在 `validation/` 下。

## 本地复算

在仓库根目录执行。基础安装使用 Python 3.10+ 和 NumPy，常规回放读取已经归档的证据。

```bash
python -m pip install -e ./qwen-alpha-starter
python -B -m unittest discover -s qwen-alpha-starter/tests
python -B tools/verify_research_results.py
```

需要原始价格的复算使用已验证的 Coin Metrics 缓存。各报告的数据清单记录源版本、资产和可用时点。GPU 运行入口见 [Colab notebook](Qwen_Alpha_Colab.ipynb) 和 [工具索引](tools/README.md)。RankIC 前向复验已完成一次开启，其覆盖、锁和访问记录都已归档。 [PriceUSD 说明](https://coverage.coinmetrics.io/asset-metrics/PriceUSD) · [前向复验索引](experiments/rankic/README.md#前向复验)
