# 冻结 Qwen 的完整开发期三题市场读出对照

本实验是本地 CPU 短筛查 `market-qwen-pilot-01` 的完整收敛对照，运行在 Colab T4 GPU，复用 `market-rotation-02` 已校验的两折冻结 `MarketPanelEncoder` 权重与固定价格覆盖，在完整 943 个自然评估日和 7,544 个资产置换面板上评估轮动（`rotation`）、广度（`breadth`）与离散度（`dispersion`）三题读出。结论范围属于复用开发期中的探索性实验，不触碰已封存的前向复验区间。[机器规格](market-qwen-readout-01.json) · [父编码器清单](../market-rotation-02/checkpoint_manifest.json)

## 针对 `market-qwen-pilot-01` 失败原因的修正

1. **修复小步长欠训练与单样本震荡**：由本地 CPU 的 16 次单面板更新改为 T4 GPU 上 128 次成对小批量更新（每折覆盖全部 256 个折前 `pretraining_dates` 共 4 轮，每步抽取 8 个日期并同时配对各自的自然面板与 1 份训练期置换面板，即每步 16 个面板、48 条提示序列，自然与置换天然保持 50%/50% 对齐权重）。
2. **修复输出尺度失衡与梯度爆炸**：在共享标量头前统一加入 `LayerNorm` 并将标量头权重小方差初始化（`std=0.01`），采用瓶颈映射器 `Linear(32, 128) -> GELU -> Linear(128, 1024)`（约 13.9 万可训练参数，较初筛减少约 8 倍），配合 Huber 损失（`delta=1.0`）、线性预热与余弦退火、权重衰减 `0.05` 及 `1.0` 梯度裁剪。
3. **修复稀疏数值查询基准**：数值查询对照改为带残差与 FFN 的 `NumericQueryBlockReadout`（仍使用单一共享标量头），并与同训练池拟合的逐题加权岭回归一起作为非语言对照。

## 对照臂与评价协议

全部八个读出臂（`ridge`、`numeric`、同构随机 Qwen3-0.6B 与预训练 Qwen3-0.6B 各配 `native` / `global_rms` / `token_rms`）共享同一份冻结市场 token、同一组 256 个折前训练日及 8 次训练期置换、同一批更新顺序与标准化目标，并共享 `Qwen/Qwen3-0.6B` 固定 revision（`c1899de289a04d12100db370d81485cdf75e47ca`）。推断期在精确等价的因果前缀 KV 缓存复用下评估完整两折 943 个自然日和每日前 8 次固定置换（与 `market-rotation-02`、`market-multireadout-01` 逐行对齐），按 20 日日期块 bootstrap（2,000 次重采样）报告各臂自然 MAE、相对中位数改善、轮动置换 MAE 与日内跟踪斜率、广度与离散度的无关置换预测变化，以及预训练对同构随机、RMS 标定对原尺度、Qwen 对数值查询与岭回归的配对置信区间。
