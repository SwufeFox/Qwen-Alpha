# RankIC 复算与 Colab 恢复

研究结论和历史档案见 [RankIC 研究索引](../README.md)。

## 已归档结果

先读 [研究状态](research_state.json)、[实验账本](experiments.jsonl) 和 [研究决策](decisions.md)。`experiment.json` 记录实际配置和折，`report.json` 记录结果与门槛，`receipt.json` 绑定 Colab 回传文件的 SHA-256。

从仓库根目录运行下列命令，使用 NumPy 与已归档文件复算开发期 MAE、Top-3 和配对区间。

```bash
python -B tools/verify_research_results.py
```

市场模态轮动的 CPU 监督架构正控制已完成。控制端记录可用时，可查询本地批次状态。[正控制报告](market-rotation-control-01/report.json) · [回执](market-rotation-control-01/receipt.json)

```bash
python -B tools/colab/run_qwen_alpha_research.py status market-rotation-control-cpu-01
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


## 市场模态轮动读出

CPU 实验采用纯 `r1` 与 60 日窗口。可从仓库根目录用既有价格缓存复核固定规格及共同资产覆盖。[实验规格](specs/market-rotation-01.md) · [覆盖审计](market-rotation-01-audit/coverage_audit.json)

```bash
PYTHONPATH=qwen-alpha-starter python -B -m qwen_alpha.research_market_rotation \
  --spec experiments/rankic/research/specs/market-rotation-01.json \
  --cache .colab-downloads/candidate-audit/cache \
  --output experiments/rankic/research/market-rotation-01-audit/coverage_audit.json
```

归档复算核对两折的训练标签、自然预测和置换预测。两折权重保存在 `.colab-downloads/research-runtime/market-rotation-cpu-01/` 下，文件相对路径和校验值见清单。[权重清单](market-rotation-01/checkpoint_manifest.json)

监督架构正控制沿用同一覆盖审计与置换，复算入口同时核对配对 MAE 差和跟踪斜率差。[正控制规格](specs/market-rotation-control-01.json) · [正控制报告](market-rotation-control-01/report.json)


## 面板编码器的轮动读出复算

第二轮 Colab CPU 批次为 `market-rotation-cpu-03`，回传的自监督编码器保存在该批次本地目录的 `results/market-rotation-02/runs/`。置换增强读出以这两份权重为输入，按原切分评分。每折只在原 64 个读出训练日重算 8 份置换标签，自然样本与置换样本各占一半的总权重，每日权重合计为 1。置换增强读出属于复用开发折上的探索性诊断。[冻结读出规格](specs/market-rotation-probe-01.json) · [原权重清单](market-rotation-02/checkpoint_manifest.json)

在具备 PyTorch CPU 环境时，从仓库根目录运行。重放时给 `--output` 指定新的空路径。

```powershell
python -B tools/train_rotation_probe.py `
  --spec experiments/rankic/research/specs/market-rotation-probe-01.json `
  --cache .colab-downloads/candidate-audit/cache `
  --checkpoint-root .colab-downloads/research-runtime/market-rotation-cpu-03 `
  --output .colab-downloads/market-rotation-probe-replay
```

置换增强在复用开发折上通过原判据。多问题读出需要单独冻结规格并安排算力。现有 Colab GPU 诊断额度剩余 182 秒，上一次固定 Qwen 的真实预测筛查仅预训练臂的两折拟合与推断就用了约 531 秒。下一轮的读出工作量和耗时需单独测量。[置换增强读出报告](market-rotation-probe-01/report.json) · [原资源记录](decisions.md)

### 三题数值读出

同一份编码器权重评估轮动、广度和离散度。岭读出与共享注意力读出均使用原训练期置换增强，训练设置及评价定义见冻结规格。复现时指定新的输出目录。[三题规格](specs/market-multireadout-01.md)

```powershell
python -B tools/train_market_multireadout.py `
  --spec experiments/rankic/research/specs/market-multireadout-01.json `
  --cache .colab-downloads/candidate-audit/cache `
  --checkpoint-root .colab-downloads/research-runtime/market-rotation-cpu-03 `
  --output .colab-downloads/market-multireadout-replay
```

### 冻结 Qwen 三题筛查

机器规格固定问题、抽取日期、更新次数和三个输入尺度条件。本地准备 `torch>=2.7.1,<3`、`transformers==4.51.3` 以及规格中的 Hugging Face revision 后，从仓库根目录运行。`--device cpu` 可复用同一规格；各硬件的耗时与计算精度分别记录。重跑时使用新的输出目录。[筛查规格](specs/market-qwen-pilot-01.md)

```powershell
python -B tools/train_market_qwen_pilot.py `
  --spec experiments/rankic/research/specs/market-qwen-pilot-01.json `
  --cache .colab-downloads/candidate-audit/cache `
  --checkpoint-root .colab-downloads/research-runtime/market-rotation-cpu-03 `
  --output .colab-downloads/market-qwen-pilot-replay --device cpu
```


### 完整开发期冻结 Qwen 三题读出（Colab T4，待运行）

已准备 [准备规格](specs/prepare-market-qwen-t4-01.json) 与 [读出规格](specs/market-qwen-readout-01.json)（说明见 [market-qwen-readout-01.md](specs/market-qwen-readout-01.md)），代码已打入 `Qwen_Alpha_Colab.ipynb`，回传后的离线复算入口已写入 `tools/verify_research_results.py`。下一次执行时使用新批次 ID（如 `market-qwen-t4-02`）从仓库根目录运行：

```powershell
$env:QWEN_COLAB_USE_PROXY = '1'
python -B tools/colab/run_qwen_alpha_research.py submit market-qwen-t4-02 experiments/rankic/research/specs/prepare-market-qwen-t4-01.json
Start-Sleep -Milliseconds 200
python -B tools/colab/run_qwen_alpha_research.py submit market-qwen-t4-02 experiments/rankic/research/specs/market-qwen-readout-01.json
python -m uv run --offline --no-project --with "google-colab-cli==0.8.0" --with PySocks --with python-socks python -u -B tools/colab/run_qwen_alpha_research.py serve market-qwen-t4-02 --accelerator T4 --seconds 4800 --idle-seconds 30 --market-encoder-parent market-rotation-02
```
