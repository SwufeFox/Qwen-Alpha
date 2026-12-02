# 同期市场读出

这条研究线检验同一冻结市场编码器生成的连续 tokens 能否回答三个同期问题：最近两个五日窗口的资产排名轮动、最近五日上涨资产占比（广度）及收益离散度。真实市场结果使用复用开发期，两折共 943 个自然日。

## 得到的结果

| 对照 | 结果 | 证据 |
|---|---|---|
| 数值与词袋读出 | 冻结市场表示中可读出三题信号。逐题岭的轮动自然 MAE 为 **0.13534**，数值共享读出的广度自然 MAE 为 **0.10010**。 | [数值诊断](market-readout-diagnostics-01/report.json) |
| Qwen 规模与 LoRA | 4B 冻结臂相对 0.6B 冻结臂的轮动自然 MAE 改善 **0.00803**，95% 区间 **[0.00348, 0.01262]**。三臂均未通过轮动联合门槛。 | [配对比较](scale-comparison.json) |
| 按题路由与联合中心化 | 按题路由通过 2/3 种子的联合门槛。联合中心化通过了三个种子的离散度指标，广度或轮动的旁路指标超限。 | [路由种子复核](market-query-routing-01/seed-replay/report.json) · [中心化](market-query-centering-01/report.json) |
| 独立离散度读出 | 三个种子都通过。自然 MAE 为 **0.01552**，完整观测漂移为 **0**，指定缺失观测下漂移下降 **64.9%–70.5%**。广度和轮动预测字段逐字节一致。三个自然 MAE 配对差值的区间均跨零。 | [隔离报告](market-query-isolation-01/report.json) · [复算](market-query-isolation-01/verification.json) |
| 缺失资产与偏移范围 | 当偏移施加于每天实际可见的全部资产时，平均漂移降至 **1.13×10⁻⁹**，最大预测偏差 **2.56×10⁻⁸**，超过严格容差 **1×10⁻⁸**。 | [逐日可见对照](market-dispersion-visibility-02/report.json) |

独立离散度分支通过了开发期验收。新时间窗的范围、权重和门槛已经冻结，完整快照到位后先审计覆盖。 [确认规格](specs/market-query-isolation-forward-01.json) · [当前状态](research_state.json)

快照准备好后，从仓库根目录执行只读覆盖审计。`$SNAPSHOT` 指向本地 `coinmetrics-<revision>` 目录，`$REVISION` 为快照的完整 Git 提交 SHA。审计出具独立 JSON 回执，记录价格文件指纹及每个端点的连续日期块。

```bash
python -B tools/audit_market_isolation_coverage.py --snapshot "$SNAPSHOT" \
  --revision "$REVISION" --output /path/to/new/coverage-audit.json
```

覆盖审计通过后，在同一个 CPU 环境执行以下两步。`freeze` 核对并保存覆盖回执，绑定快照、协议、模型和代码指纹。`run` 在通过全部检查后占用一次开启机会，保存逐行预测、配对区间和验收结果。开启后发生错误将记录为 `inconclusive`，该窗口仍视为已开启。

```bash
spec=experiments/market-understanding/specs/market-query-isolation-forward-01.json
python -B tools/run_market_isolation_forward.py freeze --spec "$spec" \
  --snapshot "$SNAPSHOT" --coverage /path/to/new/coverage-audit.json
python -B tools/run_market_isolation_forward.py run --spec "$spec" --snapshot "$SNAPSHOT"
```

## 资料位置

- [研究笔记和复算命令](study-notes.md) 串起合成控制、市场编码器重训、数值读出、路由、中心化、隔离和 GPU 规模对照。
- [`specs/`](specs/) 保存实验规则。各任务的结果目录沿用规格中的任务 ID。
- [`gpu_budget.json`](gpu_budget.json) 保存 GPU 任务账本，[`scale-colab-receipts.json`](scale-colab-receipts.json) 保存机器分配与释放回执。两份记录分别计任务耗时和实例占用。

从仓库根目录可以直接用已归档的预测重算三臂配对报告。

```bash
python -B tools/compare_market_qwen_scale.py --results experiments/market-understanding --output scale-comparison-replay.json --arms a b c
```
