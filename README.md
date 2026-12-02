# Qwen-Alpha

Qwen-Alpha 是一个**可证伪的日频加密资产研究原型**。它检验两件事：冻结的 Qwen 主干能否在「预测因子未来五日 RankIC」上胜过数值编码器；同一组市场 tokens 能否读出决策时点已可见的同期市场属性（轮动、广度、离散度）。仓库保存规格、代码、逐次运行的证据和复算入口，不是交易系统：没有交易所连接、订单或 API key。

结论按证据记录，不按期望记录：未通过预注册门槛的结果同样入库，状态只会被降级（`inconclusive`），不会升级为支持。

### 我们得到了

- **一个能保留部分市场信息的编码器**：压成 tokens 后，仍能读出一些当前市场状态。
- **一个有效的小改法**：不同问题分开处理、去掉无关信息，能减少答案被干扰。
- **一套可复用的实验框架，以及少走弯路的依据**：当前这套方案里，接 Qwen、换更大的 Qwen，都没胜过简单数值方法。

### 我们没得到

- **更好的 Alpha 预测或因子选择能力。**
- **Qwen 理解市场、比小模型更有用的证据。**
- **能泛化的新金融模态、自由市场问答或可赚钱的策略。**
- **上述局部改进在全新时间段仍然有效的验证。**

## 主要结论

|问题|结果|证据|
|---|---|---|
|冻结 Qwen 是否改善未来五日 RankIC 预测？|931 个复用开发日上，预训练臂相对训练期因子中位数的相对 MAE 改善为 **−0.0275%**，95% 配对区间 **[−0.36%, +0.27%]**，跨零。|[冻结 Qwen 筛查](experiments/rankic/research/future-qwen-screen-02/report.json)|
|上下文配对排序是否选出更好的每日 Top-3？|前向复验（475 个评估日）：中位数 **0.12238**，上下文配对排序 **0.11795**，差 **−0.00443**，95% 区间 **[−0.01848, +0.01210]**；两折方向相反，扩展门槛未通过。该 holdout 已花费。|[前向复验](experiments/rankic/forward-confirmation/validation/report.json)|
|数值架构（显式 alpha / 市场通道）是否有效？|显式 alpha 相对 MAE 改善 **+0.12%**，区间 **[−0.24%, +0.39%]**；市场通道在 alpha 之上再加 **+0.08%**，区间跨零。均未达到继续投入的门槛。|[数值对照](experiments/rankic/numeric/validation/report.json)|
|扩大 Qwen 规模或加 LoRA 是否改善同期市场读出？|4B 冻结臂相对 0.6B 的轮动自然 MAE 改善 **0.00803**，95% 区间 **[0.00348, 0.01262]**；置换与跟踪斜率的联合门槛三臂均未通过。|[A/B/C 配对比较](experiments/market-understanding/scale-comparison.json)|
|能否抑制离散度读出对无关偏移的敏感性？|开发期三个种子均通过：隔离后的自然 MAE 为 **0.01552**，完整观测下漂移为 **0**，缺失观测下漂移下降 **64.9%–70.5%**；广度与轮动预测逐字节不变。新窗口的确认规格已冻结，等待快照。|[隔离实验](experiments/market-understanding/market-query-isolation-01/report.json)|

补充口径：RankIC 是因子信号与未来五日收益的横截面 Spearman 相关；每日 Top-3 比较所选因子的实现 RankIC；MAE 改善为相对值（正数表示候选更好），区间来自按日期块的配对 bootstrap；同期读出只用决策时点可见的面板。

## 仓库结构

```mermaid
graph LR
  snap[Coin Metrics 快照] --> market[market.prepare_market]
  cfg[configs/colab_rankic.json] --> market
  market --> folds[rankic_data.make_folds]
  folds --> fit[rankic_fit.fit]
  folds --> rank[ranking_models.fit_rankers]
  fit --> rep[reporting.evaluate_predictions]
  rank --> rep
  rep --> ev[experiments/ 归档证据]
  ev -.->|冻结后仅开启一次| lock[holdout_lock.json]
```

|目录|内容|
|---|---|
|`qwen-alpha-starter/qwen_alpha/`|唯一源码包：36 个 `.py` 模块（含 `__init__`），所有 CLI 都是 `python -m qwen_alpha.<module>`。|
|`qwen-alpha-starter/tests/`|20 个 `unittest` 文件；可选依赖缺失时标记为跳过（`… UNTESTED`），不算通过。|
|`qwen-alpha-starter/configs/`|`colab_rankic.json` 是唯一被读取的配置；`prototype.json` 只是 v0.1 文档。|
|`qwen-alpha-starter/protocol/`|数据契约、候选语法、预注册草稿。仅规格，无运行时加载器。|
|`experiments/rankic/`|未来 RankIC、当日候选排序、历史基线、前向复验与研究逐项任务。|
|`experiments/market-understanding/`|同期市场读出、Qwen 规模 A/B/C、路由/中心化、离散度隔离。|
|`tools/`|`verify_*` 复算、`compare_*` 配对报告、`run_*` 启动与重放；`tools/colab/` 是远端入口。|
|`reference/starter-v0.1/`|v0.1 字节级快照，只读，是已发布旧结果的溯源锚点。|

实验目录以任务 ID 命名（如 `market-query-isolation-01/`）。`experiment.json` 记录配置与指纹，`report.json` 记录结果与门槛，`data_manifest.json` 记录价格来源与逐资产 SHA-256。RankIC 的部分历史实验把这些放在 `validation/` 下；前向复验没有 `experiment.json`，配方在 `holdout_lock.json` 内。

## 本地复算

基础安装只需要 Python 3.10+ 和 NumPy；回放读取归档证据，不加载模型、不联网。

```bash
python -m pip install -e ./qwen-alpha-starter
python -B -m unittest discover -s qwen-alpha-starter/tests
python -B tools/verify_research_results.py
```

没有可编辑安装时，用 `PYTHONPATH=./qwen-alpha-starter` 运行同一套测试。`verify_research_results.py` 重算 RankIC 归档的指标与实验指纹（约 16 秒）；以下两个入口同样只读归档、离线可跑：

```bash
python -B tools/verify_market_query_control.py \
  --spec experiments/market-understanding/specs/query-control-01.json \
  --results experiments/market-understanding/query-control-01
python -B tools/compare_market_qwen_scale.py \
  --results experiments/market-understanding --output scale-comparison-replay.json --arms a b c
```

市场读出、路由与中心化的独立复核需要按旧清单核验的价格缓存（`.colab-downloads/price-cache`，Git 忽略）；缺缓存时先用固定快照下载并校验，再执行：

```bash
python -B tools/verify_market_readout.py \
  --results experiments/market-understanding/market-readout-diagnostics-01 \
  --prices .colab-downloads/price-cache
python -B tools/verify_market_routing.py \
  --results experiments/market-understanding/market-query-routing-01 \
  --prices .colab-downloads/price-cache
python -B tools/verify_market_centering.py \
  --results experiments/market-understanding/market-query-centering-01 \
  --parent experiments/market-understanding/market-rotation-rebuild-01 \
  --prices .colab-downloads/price-cache
```

所有需要价格的复核都以各 `data_manifest.json` 记录的快照版本、资产清单和可用时点为口径，缺缓存时不得用其他快照替代。可选依赖按目标安装：`pip install -e './qwen-alpha-starter[ranking]'`（SciPy）或 `[train]`（PyTorch + 固定版本 Transformers）；远端 GPU 入口见 [Colab notebook](Qwen_Alpha_Colab.ipynb) 与 [工具索引](tools/README.md)。

## 证据规则

- **一次开启**：`experiments/rankic/forward-confirmation/` 的锁、覆盖审计和访问记录不可改写。新的确认需要新的冻结锁、新的覆盖审计和新的结果路径。
- **指纹绑定**：`rankic._code_revision()` 对 `qwen_alpha/*.py` 全量哈希；改动任一模块都会改变 `experiment_sha256` 并使旧锁、父实验校验失败。
- **只追加**：候选因子表和 `experiments/*/source/` 代码快照只增不改；失败运行保留 `failure.txt` 与 `events.jsonl`。
- **口径齐全**：报告同时带 `phase`、`claim_scope`、`status`、`expected_runs` 与 `completed_runs`；两者不等即视为未完成。

## 文档索引

|文档|用途|
|---|---|
|[`experiments/rankic/README.md`](experiments/rankic/README.md)|未来 RankIC 与前向复验索引|
|[`experiments/market-understanding/README.md`](experiments/market-understanding/README.md)|同期市场读出与 GPU 对照|
|[`experiments/rankic/research/decisions.md`](experiments/rankic/research/decisions.md)|逐阶段决策与数值依据|
|[`experiments/rankic/research/replay-and-recovery.md`](experiments/rankic/research/replay-and-recovery.md)|Colab 批次启动、恢复与环境变量|
|[`qwen-alpha-starter/README.md`](qwen-alpha-starter/README.md)|安装、测试过滤与 notebook 打包|
|[`tools/README.md`](tools/README.md)|复算、专项实验与 Colab 入口|
|[`AGENTS.md`](AGENTS.md)|给贡献者/助手的代码约定、目录地图与检查命令|
