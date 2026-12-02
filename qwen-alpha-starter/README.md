# Qwen-Alpha 使用指南

当前源码位于 [`qwen_alpha/`](qwen_alpha/)，已完成研究的结论与范围见 [项目首页](../README.md)。[v0.1 归档](../reference/starter-v0.1/README.md) 保存原型结构、合成控制和最初实测记录。

## 安装与测试

使用 Python 3.10 或更新版本，在 `qwen-alpha-starter/` 执行以下命令。基础安装只依赖 NumPy，可检查数据契约并读取已归档结果。

```bash
python -m pip install -e .
python -m unittest discover -s tests -p 'test_data.py' -v
```

候选排序需安装 SciPy，神经模型需安装 PyTorch 和固定版本的 Transformers。按运行目标选择对应依赖组。

```bash
python -m pip install -e '.[ranking]'
python -m unittest discover -s tests -p 'test_ranking_*.py' -v
python -m pip install -e '.[train]'
python -m unittest discover -s tests -p 'test_torch.py' -v
```

可选依赖缺失时，测试对相关性质标记为跳过。

## Colab 与复算

将 [Colab notebook](../Qwen_Alpha_Colab.ipynb) 上传到 Colab 后连接 GPU。默认 `quick` 运行合成控制与数值试跑。用 `RUN_QWEN` 加入冻结预训练和同规模随机 Qwen，用 `RUN_TEXT` 加入文本对照。重放开发期实验时保持 `OPEN_HOLDOUT = False`，前向复验使用已归档的单次开启结果。

改动包源码、配置或测试后，在本目录运行 `python build_colab.py` 重打包。已有结果的复算和终端调度从仓库根目录执行。 [工具索引](../tools/README.md) · [复算与恢复手册](../experiments/rankic/research/replay-and-recovery.md)

## 数据与实验入口

- [`qwen_alpha.rankic`](qwen_alpha/rankic.py) 使用 [Colab 配置](configs/colab_rankic.json) 准备数据、审计折覆盖并执行 RankIC 对照。`prepare` 仅准备开发期数据与样本清单。
- [`qwen_alpha.market`](qwen_alpha/market.py) 在每个决策时点构建价格和因子截面。`observed` 与 `alpha_observed` 分别记录市场通道与因子的可用性。训练折按标签区间结束和发布时间剔除未成熟的训练行。
- [`qwen_alpha.ranking_study`](qwen_alpha/ranking_study.py) 比较同日候选的 Top-3 选择，用同一批成熟标签计分。
- [数据契约](protocol/data_contract.json) 和 [候选表达式](protocol/candidate_grammar.json) 记录字段语义与原始设计。每轮用于复现的实际配置、数据版本与折清单在各自的 `experiment.json` 和 `data_manifest.json` 中。

