# Qwen-Alpha

用于检验价格因子未来 RankIC 预测与每日 Top-3 候选排序的实验资料。前向主对照已完成，训练期因子中位数保留为基线。

## 实验结果

| 实验 | 报告 | 内容 |
|---|---|---|
| 快速运行 | [报告](experiments/rankic/quick/validation/report.json) | 8 个验证运行及合成控制 |
| 数值模型对照 | [报告](experiments/rankic/numeric/validation/report.json) | 36 个验证运行。基线区间补充步骤的导入错误保存在同目录 |
| 历史基线 | [报告](experiments/rankic/historical-baselines/historical_baselines_report.json) | 固定与滚动历史基线的独立补充分析 |
| 残差预测 | [报告](experiments/rankic/residual/validation/report.json) | 18 个重拟合及逐因子预测 |
| 候选排序 | [报告](experiments/rankic/ranking/validation/report.json) | 25 个价格候选在 931 个验证日上的同日 Top-3 对照 |
| 数据规模 | [报告](experiments/rankic/ranking-scale/validation/report.json) | 四档训练样本规模与 16 组拟合对照 |
| 前向复验 | [报告](experiments/rankic/forward-confirmation/validation/report.json) | 固定 30 个资产、25 个候选，覆盖 475 个配对日 |
| 开发期诊断 | [实验索引](experiments/rankic/research/experiments.jsonl) · [研究决策](experiments/rankic/research/decisions.md) | 输入依赖、同期读数、描述符开关、未来五日 RankIC 与候选扩展 |

前向复验的合并 Top-3 实现 RankIC 为中位数基线 **0.12238**、上下文配对排序 **0.11795**。差值 **−0.00443**，95% 配对区间 **[−0.01848, +0.01210]**。两折差值方向相反，未达到扩大模型的预设条件。评分使用拼接后的 Coin Metrics 日价格，按 [覆盖审计](experiments/rankic/forward-confirmation/coverage_audit.json) 与 [锁定协议](experiments/rankic/forward-confirmation/holdout_lock.json) 固定输入、资产与时间边界。封存区间的开启与完成记录见 [访问日志](experiments/rankic/forward-confirmation/validation/holdout_access.jsonl)。

历史实验的文件哈希、原始 ZIP 成员和已展开的源码快照见 [资料清单](experiments/rankic/artifact_manifest.json)。原始 ZIP 与权重留在本地 `.colab-downloads/`，历史报告沿用运行时口径。开发期诊断由各任务的 `receipt.json` 记录回传文件的 SHA-256，并为远端训练文件保留 checkpoint 清单。[开发期复算与恢复入口](experiments/rankic/research/next_actions.md)

Coin Metrics 快照价格来源及许可证见各运行的数据清单。[PriceUSD 说明](https://coverage.coinmetrics.io/asset-metrics/PriceUSD)

## 代码与复核

- [当前源码、测试和数据协议](qwen-alpha-starter/README.md)
- [Colab notebook](Qwen_Alpha_Colab.ipynb) 和 [终端启动脚本](tools/colab/)
- [原始研究计划](Qwen_Alpha_Research_Engineering_Plan.pdf) 和 [v0.1 初始交付快照](reference/starter-v0.1/)

在 `qwen-alpha-starter/` 下可以运行 `python -m unittest discover -s tests -p 'test_ranking_*.py'`。排序模块需要 NumPy 和 SciPy，可用 `python -m pip install -e '.[ranking]'` 安装。终端启动脚本从项目根目录执行，依赖 `google-colab-cli==0.8.0`、`PySocks` 和当前 Windows Colab 传输配置。历史脚本所需的原始父归档从 `.colab-downloads/` 读取。前向复验可以通过已有逐日排名、锁定协议和访问日志复核。
