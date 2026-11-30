# 恢复入口

先读 [研究状态](research_state.json)、[实验账本](experiments.jsonl) 和 [决策](decisions.md)，以 `receipt.json` 的终态及文件哈希核对每个远端结果。

```bash
python -B tools/verify_research_results.py
python -B tools/colab/run_qwen_alpha_research.py status readout-curve-cpu-01
python -B tools/colab/run_qwen_alpha_research.py status readout-curve-t4-01
```

复算只需 NumPy 与已归档的小文件。Colab 调度通过已授权的 `google-colab-cli` 环境运行。会话仍在服务端时，恢复控制端沿用原批次 ID，同一时间由一个控制端持有队列锁。续训规格使用新的任务 ID 并设置 `resume_from` 指向同批次的终止任务，保留原训练配置。`resume.pt` 从训练端会话磁盘恢复，JSON 里的 checkpoint manifest 提供对应路径、字节数和哈希。

如需实际重放，进入已授权的 Colab CLI Python 环境，在仓库根目录运行以下命令。先设置 `QWEN_BATCH` 为新批次 ID，准备带新任务 ID 的规格文件并将路径设为 `QWEN_SPEC`。全量复用 Quick checkpoint 的批次需要本地原始 Quick 归档。

```bash
python -B tools/colab/run_qwen_alpha_research.py check-account
python -u -B tools/colab/run_qwen_alpha_research.py serve "$QWEN_BATCH" --accelerator T4 --seconds 28800 --quick-checkpoints
```

`serve` 在控制终端持续运行。在另一终端先提交缓存准备和续训测试规格，核对完成回执后再依次提交开发规格，批次结束时提交停止标记。

```bash
python -B tools/colab/run_qwen_alpha_research.py submit "$QWEN_BATCH" "$QWEN_SPEC"
python -B tools/colab/run_qwen_alpha_research.py status "$QWEN_BATCH"
python -B tools/colab/run_qwen_alpha_research.py stop "$QWEN_BATCH"
```

保留控制端已有预算记录。当前工作站通过系统代理连接时，给联网的命令设置 `QWEN_COLAB_USE_PROXY=1`。缺少授权的远端持久存储时，新会话从固定 revision 恢复底座缓存，原会话的续训文件随临时磁盘释放而失效。

同期学习曲线已完成，CPU 和 T4 会话均已释放。同期读数优先采用显式资产配对的数值表示。公开因子扩展和 Qwen 复测的结果见 [数值学习曲线](readout-curve-numeric-01/report.json) 和 [T4 复测](readout-curve-qwen-01/report.json)。真实五日 RankIC 的工程基线仍是因子训练期中位数。[真实预测筛查](future-qwen-screen-02/report.json)
