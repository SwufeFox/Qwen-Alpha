# 恢复入口

先读 [研究状态](research_state.json)、[实验账本](experiments.jsonl) 和 [决策](decisions.md)，以 `receipt.json` 的终态及文件哈希核对每个远端结果。

```bash
python -B tools/verify_research_results.py
python -B tools/colab/run_qwen_alpha_research.py status development-t4-02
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

本轮已关闭，两个会话已释放。依据 [真实五日 RankIC 筛查](future-qwen-screen-02/report.json) 保留因子训练期中位数，结束当前预训练骨干和公开价格候选的扩展。后续若有独立的可得时点证据和新的对照假设，先在开发数据形成可复验增益，再考虑冻结新的确认期。BRAIN 台账和私有表达式由原工作区保管。
