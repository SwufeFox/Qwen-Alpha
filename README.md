# Qwen-Alpha

Qwen-Alpha 是一个**可证伪的日频加密资产研究原型**。它检验两件事：冻结的 Qwen 主干能否在「预测因子未来五日 RankIC」上胜过数值编码器；同一组市场 tokens 能否读出决策时点已可见的同期市场属性（轮动、广度、离散度）。仓库保存规格、代码、逐次运行的证据和复算入口，不是交易系统：没有交易所连接、订单或 API key。

## 研究结论

## 主要结论

|问题|结果|证据|
|---|---|---|
| 冻结 Qwen 能否改善未来五日 RankIC 预测？ | 在复用开发期，冻结预训练 Qwen 相对训练期因子中位数的 MAE 改善约为 **−0.03%**，95% 配对区间跨零。 | [冻结 Qwen 筛查](experiments/rankic/research/future-qwen-screen-02/report.json) |
| 上下文配对排序能否选出更好的每日 Top-3？ | 单次冻结前向复验中，训练期因子中位数为 **0.12238**，上下文配对排序为 **0.11795**。差值 **−0.00443**，95% 区间 **[−0.01848, +0.01210]**，未达到扩展门槛。 | [前向复验](experiments/rankic/forward-confirmation/validation/report.json) |
| 扩展 Qwen 规模或加 LoRA 能否改善同期市场读出？ | 4B 冻结臂的轮动自然 MAE 低于 0.6B 冻结臂。三条 GPU 实验臂均未通过轮动联合门槛。 | [A/B/C 配对比较](experiments/market-understanding/scale-comparison.json) |
| 能否降低离散度读出受无关偏移的影响？ | **开发期三个种子均通过。** 独立中心化岭回归的自然 MAE 为 **0.01552**，完整观测下漂移为 **0**，指定缺失情形下漂移下降 **64.9%–70.5%**，广度和轮动预测字段逐字节一致。新窗口确认规则已冻结，等待数据。 | [隔离实验](experiments/market-understanding/market-query-isolation-01/report.json) · [确认规格](experiments/market-understanding/specs/market-query-isolation-forward-01.json) |

补充口径：RankIC 是因子信号与未来五日收益的横截面 Spearman 相关；每日 Top-3 比较所选因子的实现 RankIC；MAE 改善为相对值（正数表示候选更好），区间来自按日期块的配对 bootstrap；同期读出只用决策时点可见的面板。

## 仓库结构

| 目录 | 内容 |
|---|---|
| [`experiments/rankic/`](experiments/rankic/README.md) | 未来 RankIC、日度候选排序、基线和前向复验。 |
| [`experiments/market-understanding/`](experiments/market-understanding/README.md) | 同期市场读出、Qwen 规模对照、离散度隔离及干预诊断。 |
| [`qwen-alpha-starter/`](qwen-alpha-starter/README.md) | 当前 Python 包、配置、协议和测试。 |
| [`tools/`](tools/README.md) | 本地复算、专项实验与 Colab 终端入口。 |
| [`reference/starter-v0.1/`](reference/starter-v0.1/README.md) | 初始源码与证据快照。 |

实验目录以任务 ID 命名（如 `market-query-isolation-01/`）。`experiment.json` 记录配置与指纹，`report.json` 记录结果与门槛，`data_manifest.json` 记录价格来源与逐资产 SHA-256。RankIC 的部分历史实验把这些放在 `validation/` 下；前向复验没有 `experiment.json`，配方在 `holdout_lock.json` 内。

## 本地复算

基础安装只需要 Python 3.10+ 和 NumPy；回放读取归档证据，不加载模型、不联网。

```bash
python -m pip install -e ./qwen-alpha-starter
python -B -m unittest discover -s qwen-alpha-starter/tests
python -B tools/verify_research_results.py
```

需要原始价格的复算使用已验证的 Coin Metrics 缓存。各报告的数据清单记录源版本、资产和可用时点。GPU 运行入口见 [Colab notebook](Qwen_Alpha_Colab.ipynb) 和 [工具索引](tools/README.md)。RankIC 前向复验已完成一次开启，其覆盖、锁和访问记录都已归档。 [PriceUSD 说明](https://coverage.coinmetrics.io/asset-metrics/PriceUSD) · [前向复验索引](experiments/rankic/README.md#前向复验)
