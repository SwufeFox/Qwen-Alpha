# 未来 RankIC 与候选排序

这条研究线使用决策时点可见的数据预测因子的未来五日 RankIC，并比较每日 Top-3 候选的实现 RankIC。当前基线为训练期因子中位数。

## 主要结果

| 档案 | 结果 |
|---|---|
| [冻结 Qwen 筛查](research/future-qwen-screen-02/report.json) | 931 个复用开发日上，预训练臂相对中位数的 MAE 改善约为 −0.03%，95% 配对区间跨零。 |
| [资产配对与公开 Alpha](research/future-asset-pairs-01/report.json) | 价格配对的 MAE 比中位数高 5.03%。加入公开 Alpha 后，MAE 比价格配对再高 13.48%。 |
| [H.10 广义美元指数](research/h10-dollar-regime-01/report.json) | MAE 相对价格模型降低 0.21%，95% 配对区间跨零，两折 MAE 均高于历史中位数。 |

### 前向复验

冻结比较在 475 个评估日上得到 Top-3 实现 RankIC **0.12238**（训练期因子中位数）和 **0.11795**（上下文配对排序）。配对差为 **−0.00443**，95% 区间 **[−0.01848, +0.01210]**。两折方向相反，扩展门槛未通过。该窗口已完成单次开启。 [结果](forward-confirmation/validation/report.json) · [冻结锁](forward-confirmation/holdout_lock.json) · [覆盖审计](forward-confirmation/coverage_audit.json) · [访问记录](forward-confirmation/validation/holdout_access.jsonl)

## 档案与复算

| 路径 | 内容 |
|---|---|
| [`quick/`](quick/validation/report.json) | 早期快速对照及合成控制。 |
| [`numeric/`](numeric/validation/report.json) | 数值模型对照，补充步骤失败见 [运行记录](numeric/remote_failure.txt)。 |
| [`historical-baselines/`](historical-baselines/historical_baselines_report.json) | 固定与滚动历史基线。 |
| [`residual/`](residual/validation/report.json) | 18 个残差预测重拟合。 |
| [`ranking/`](ranking/validation/report.json) | 25 个价格候选的同日 Top-3 对照。 |
| [`ranking-scale/`](ranking-scale/validation/report.json) | 四档训练历史预算与 16 组拟合。 |
| [`research/`](research/experiments.jsonl) | 开发期逐项实验、[研究决策](research/decisions.md)与[预算状态](research/research_state.json)。 |

从仓库根目录运行 `python -B tools/verify_research_results.py`。历史 ZIP 成员与 SHA-256 见[归档清单](artifact_manifest.json)。原始下载和控制器本地状态位于 Git 忽略的 `.colab-downloads/`。 [复算与恢复手册](research/replay-and-recovery.md)
