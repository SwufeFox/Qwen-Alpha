# Qwen-Alpha

Qwen-Alpha 检验冻结 Qwen 能否在数值模型之外改善日频加密资产因子的未来五日 RankIC 预测。RankIC 衡量当前因子信号与未来五日收益的横截面 Spearman 相关。候选排序实验还比较每日 Top-3 的实际 RankIC。

## 研究结论

| 范围 | 对照 | 结果 |
|---|---|---|
| 开发期，931 日 | 冻结预训练 Qwen 对比随机骨干、数值 Transformer 与因子历史中位数 | 预训练臂相对中位数的 MAE 改善为 −0.03%，95% 配对区间跨零。[真实五日筛查](experiments/rankic/research/future-qwen-screen-02/report.json) |
| 开发期，931 日 | 价格资产配对，以及加入 WorldQuant 101 与 Qlib 公开 Alpha 的配对 | 价格配对的 MAE 比中位数高 5.03%。加入公开 Alpha 后，MAE 比价格配对再高 13.48%。[资产配对报告](experiments/rankic/research/future-asset-pairs-01/report.json) |
| 开发期，931 日 | 广义美元指数周变动加入价格岭回归 | MAE 相对价格模型降低 0.21%，95% 配对区间跨零。两折 MAE 均高于历史中位数。[H.10 报告](experiments/rankic/research/h10-dollar-regime-01/report.json) · [覆盖审计](experiments/rankic/research/h10-dollar-regime-01-audit/coverage_audit.json) |
| 前向复验，475 日 | 上下文配对排序对比训练期因子中位数 | Top-3 实现 RankIC 由 0.12238 降至 0.11795，配对差为 −0.00443，95% 区间 [−0.01848, +0.01210]。[前向报告](experiments/rankic/forward-confirmation/validation/report.json) |

因子训练期中位数是当前工程基线。开发期结果使用已查看的日期，结论适用于各报告固定的样本与模型。前向复验已完成单次开启，输入与覆盖范围由锁定协议和覆盖审计记录。[锁定协议](experiments/rankic/forward-confirmation/holdout_lock.json) · [覆盖审计](experiments/rankic/forward-confirmation/coverage_audit.json) · [访问日志](experiments/rankic/forward-confirmation/validation/holdout_access.jsonl)

## 市场理解与查询读出

独立研究线检验同一份连续市场 token 能否回答不同的同期市场结构问题。当前包含解析上限合成控制、真实市场三题读出、选择性干预及 Qwen 规模对照的恢复入口。 [实验记录与复算](experiments/market-understanding/README.md) · [运行状态](experiments/market-understanding/research_state.json)

## 实验档案

| 实验 | 报告 | 内容 |
|---|---|---|
| 快速运行 | [报告](experiments/rankic/quick/validation/report.json) | 8 个验证运行及合成控制 |
| 数值模型对照 | [报告](experiments/rankic/numeric/validation/report.json) | 36 个验证运行。基线区间补充步骤的导入错误保存在同目录 |
| 历史基线 | [报告](experiments/rankic/historical-baselines/historical_baselines_report.json) | 固定与滚动历史基线的独立补充分析 |
| 残差预测 | [报告](experiments/rankic/residual/validation/report.json) | 18 个重拟合及逐因子预测 |
| 候选排序 | [报告](experiments/rankic/ranking/validation/report.json) | 25 个价格候选在 931 个验证日上的同日 Top-3 对照 |
| 数据规模 | [报告](experiments/rankic/ranking-scale/validation/report.json) | 四档训练样本规模与 16 组拟合对照 |
| 开发期诊断 | [实验索引](experiments/rankic/research/experiments.jsonl) · [研究决策](experiments/rankic/research/decisions.md) | 输入依赖、同期读数、描述符开关、未来五日 RankIC 与候选扩展 |

历史实验的文件哈希、原始 ZIP 成员和已展开的源码快照见 [资料清单](experiments/rankic/artifact_manifest.json)。原始 ZIP 与权重留在本地 `.colab-downloads/`，历史报告沿用运行时口径。开发期诊断由各任务的 `receipt.json` 记录回传文件的 SHA-256，远端训练文件另有 checkpoint 清单。

Coin Metrics 快照价格来源及许可证见各运行的数据清单。[PriceUSD 说明](https://coverage.coinmetrics.io/asset-metrics/PriceUSD)

## 代码与复核

- [当前源码、安装与测试](qwen-alpha-starter/README.md)
- [Colab notebook](Qwen_Alpha_Colab.ipynb) 和 [终端启动脚本](tools/colab/)
- [v0.1 初始交付快照](reference/starter-v0.1/)

已归档的开发结果可从仓库根目录用 `python -B tools/verify_research_results.py` 复算。安装、回执和 Colab 会话恢复步骤见 [复算与恢复](experiments/rankic/research/next_actions.md)。
