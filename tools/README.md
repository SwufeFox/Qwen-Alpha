# 实验工具

从仓库根目录运行这些脚本。安装方式、可选依赖和测试命令见[源码指南](../qwen-alpha-starter/README.md)。

| 任务 | 入口 |
|---|---|
| 复算 RankIC 归档 | [`verify_research_results.py`](verify_research_results.py) |
| 独立复算市场标签、误差和干预 | [`verify_market_readout.py`](verify_market_readout.py)、[`verify_market_routing.py`](verify_market_routing.py)、[`verify_market_centering.py`](verify_market_centering.py) |
| 复算 Qwen A/B/C 配对报告 | [`compare_market_qwen_scale.py`](compare_market_qwen_scale.py) |
| 审计新窗口的价格可用性和日期块 | [`audit_market_isolation_coverage.py`](audit_market_isolation_coverage.py) |
| 冻结并单次执行离散度前向确认 | [`run_market_isolation_forward.py`](run_market_isolation_forward.py) |
| 运行或复算离散度隔离 | [`run_market_query_isolation.py`](run_market_query_isolation.py) |
| 诊断缺失资产范围 | [`diagnose_market_dispersion_visibility.py`](diagnose_market_dispersion_visibility.py) |
| 在授权 GPU 上执行规模对照 | [`run_market_qwen_gpu.py`](run_market_qwen_gpu.py) · [Colab 控制器](colab/run_market_understanding_colab.py) |
| 启动和恢复 RankIC 的 Colab 批次 | [`colab/`](colab/) · [复算与恢复手册](../experiments/rankic/research/replay-and-recovery.md) |

`verify_*.py` 用于检查归档证据，`compare_*.py` 生成配对报告，`run_*.py` 启动或重放实验，`diagnose_*.py` 执行专项诊断。Colab 默认回传阶段结果包，模型权重由远端下载。 [市场读出复算命令](../experiments/market-understanding/study-notes.md#恢复与复算)
