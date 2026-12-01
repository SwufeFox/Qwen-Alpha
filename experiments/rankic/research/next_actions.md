# 复算与恢复

## 已归档结果

先读 [研究状态](research_state.json)、[实验账本](experiments.jsonl) 和 [研究决策](decisions.md)。`experiment.json` 记录实际配置和折，`report.json` 记录结果与门槛，`receipt.json` 绑定 Colab 回传文件的 SHA-256。

从仓库根目录运行下列命令，使用 NumPy 与已归档文件复算开发期 MAE、Top-3 和配对区间。

```bash
python -B tools/verify_research_results.py
```

最近的 H.10 实验已完成。研究结果及回传文件指纹见归档。控制端记录可用时，可查询本地批次状态。[H.10 报告](h10-dollar-regime-01/report.json) · [回执](h10-dollar-regime-01/receipt.json)

```bash
python -B tools/colab/run_qwen_alpha_research.py status h10-dollar-cpu-01
```

## 启动与恢复批次

在仓库根目录使用已授权的 `google-colab-cli==0.8.0` Python 环境。`QWEN_BATCH` 为新批次 ID，`QWEN_SPEC` 为已固定的任务规格路径。CPU 任务使用 `QWEN_ACCELERATOR=NONE`，T4 任务按规格设置为 `T4`。`QWEN_BATCH_SECONDS` 采用本批次预算。当前工作站通过系统代理连接时，为联网命令设置 `QWEN_COLAB_USE_PROXY=1`。

```bash
python -B tools/colab/run_qwen_alpha_research.py check-account
python -B tools/colab/run_qwen_alpha_research.py submit "$QWEN_BATCH" "$QWEN_SPEC"
python -u -B tools/colab/run_qwen_alpha_research.py serve "$QWEN_BATCH" \
  --accelerator "$QWEN_ACCELERATOR" --seconds "$QWEN_BATCH_SECONDS"
```

会话仍在服务端时，沿用原批次 ID 恢复控制端。同一时间由一个控制端持有队列锁。依赖原 Quick checkpoint 的批次用 `--quick-checkpoints`，原始归档从 `.colab-downloads/` 读取。同一会话内可用新任务 ID 和 `resume_from` 从终止任务的 `resume.pt` 恢复，续训沿用原实验配置。会话磁盘随释放失效，新会话从固定 revision 恢复底座缓存。

回传结果并核对回执后，在另一控制终端结束会话。以控制端输出的释放确认和服务端活动分配数为准。

```bash
python -B tools/colab/run_qwen_alpha_research.py stop "$QWEN_BATCH"
```

前向复验用现有归档复核。新的确认期需要独立日期、覆盖审计和新的冻结锁。[前向报告](../forward-confirmation/validation/report.json) · [访问日志](../forward-confirmation/validation/holdout_access.jsonl)

## H.10 数据审计

两折的 H.10 共同覆盖已通过。原件缓存位于 `.colab-downloads/h10-dollar-regime-01/source/`，可从仓库根目录重放归档的审计。价格缓存路径指向已固定的 Coin Metrics 快照。[源文件指纹](h10-dollar-regime-01-audit/h10_source_manifest.json) · [覆盖审计](h10-dollar-regime-01-audit/coverage_audit.json) · [冻结规格](specs/h10-dollar-regime-01.json)

```bash
python -B tools/audit_h10_dollar.py \
  --source-cache .colab-downloads/h10-dollar-regime-01/source \
  --price-cache .colab-downloads/candidate-audit/cache \
  --output experiments/rankic/research/h10-dollar-regime-01-audit \
  --spec experiments/rankic/research/specs/h10-dollar-regime-01.json
```


