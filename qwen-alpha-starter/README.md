# 在 Colab 上运行 Qwen-Alpha

把 [Qwen_Alpha_Colab.ipynb](../Qwen_Alpha_Colab.ipynb) 上传到 Colab，连接 GPU 后运行。默认包含五种合成控制和真实数据 RankIC 数值试跑。`RUN_QWEN` 启用预训练与同规模随机 Qwen 对照，`RUN_TEXT` 启用文本对照，`OPEN_HOLDOUT` 打开单独封存的测试期。配置、训练和导出说明都在 notebook 中。

可编辑代码位于 `qwen_alpha/`。更改后执行 `python build_colab.py`，将代码和配置重新打包进 notebook。

以下保存 v0.1 原型的说明和实测记录。

# Qwen-Alpha starter v0.1

这是研究协议的**最小工程骨架**，不是已经训练好的金融模型。

本版实现：按资产共享的时序编码、横截面集合注意力、32 个金融 latent token、独立的 Alpha signal 输入、冻结 Qwen 的数值分类读出、合成信息交互控制实验、点时可用性过滤，以及真实性质测试。没有交易所访问、自动下单、API 密钥或收益承诺。

## 1. 明确的事实边界

- 已在 CPU 上实际运行性质测试，包含官方 Transformers 中随机初始化的小型 `Qwen3Model` 的前向和反向传播。
- 已跑通纯数值模型的合成 XOR 训练流程，结果见 `results/numeric_xor_smoke.json`。这个简单任务只说明数据、梯度和训练循环接通，不能证明金融预测能力，也不能证明 Qwen 有用。
- **没有下载或训练 Qwen3-0.6B 的预训练权重；没有 GPU 显存或吞吐实测；没有真实金融市场测试。**
- `tiny-random-qwen` 只有结构意义；它不是预训练 Qwen，也不能代替同规模随机骨干对照。
- AST 编码、显式资产关系图、因子失效标签、自然语言问答、LoRA/QLoRA 和多模态协同损失都留在后续研究阶段，未伪装为已实现。

## 2. 安装

Python 3.10+；本次实际测试为 Python 3.12.14。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train]'
python -m unittest discover -s tests -v
```

Windows 激活命令为 `.venv\Scripts\activate`。GPU 机器应先按 [PyTorch 官方版本页](https://pytorch.org/get-started/previous-versions/)安装与驱动匹配的 `torch==2.7.1` CUDA wheel；CPU 测试可以先安装：

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train]'
```

为稳定核对实现，这个原型固定 `transformers==4.51.3`，不宣称它是最新版本。正式实验应同时固定模型 commit、全部依赖、CUDA/驱动版本、数据哈希和脚本 commit。当前完整依赖观测写在 `results/verification.json`；它是本次环境记录，不是跨操作系统通用锁文件。

只有 NumPy 时也可以运行 `python -m unittest discover -s tests -p test_data.py -v`；神经网络测试跳过应报告为未测试，不能算通过。

## 3. 输入契约

| 参数 | shape | 语义 |
|---|---|---|
| `market` | B,T,N,D | 同一决策时点前的资产面板；固定通道定义和单位 |
| `observed` | B,T,N,D | 每个数值是否实际可用，缺失不能伪装为零观测 |
| `alpha` | B,T,N | 一个候选因子对该资产面板给出的历史信号 |
| `alpha_observed` | B,T,N | 因子值是否有效且在决策时点可得 |
| 输出 | B,K,d | 对资产顺序不变的金融 latent token 集合 |

默认 T=64，N=32，D=8，patch=8，K=32，d=128。N 可变化。代码不会假定相邻资产拥有空间邻近意义。

真实数据还必须在上游保存 `asset_id / event_time / available_time / vintage / unit / universe_version / source_hash`。`asof_window` 只负责按事件时间和信息发布时间过滤；无法从“今天修订后的最终数据”恢复历史版本。

```python
window = asof_window(values, observed, event_time, available_time, cutoff)
# 用 window.values 和 window.observed 构建 batch，再输入模型。
```

归一化器必须只拟合训练区间；若使用滚动量，必须遵守其决策时点。收益、价格、股数、换手率、累计 PnL 不得混用。首版不强行施加“任意尺度变换不变”或“删掉资产后不变”；这些不一定保持金融语义。

## 4. 编码结构与性质

每个资产的市场通道和因子信号先分别切时间块、拼接观测 mask、做独立线性投影，再融合为 d=128 的 patch embedding。共享时序 Transformer 保留历史先后顺序；每个时间块上的 cross-asset attention 不使用资产槽位的位置编码；learned-query cross-attention 对整个有效 KV 集合池化成 K=32 个 token。

对于**终端时点预测**，历史窗口内部允许双向编码，因为全窗口都已在 cutoff 前。不能把这个 terminal encoder 直接用于每个内部时点预测，否则内部标签可能看到窗口中的未来。逐时点预测需要各自截窗，或修改所有层的时间因果约束。

资产置换时，市场、Alpha、mask 必须一同置换；若后续加入资产元信息、节点图，也要同样置换，图用 P G P^T。当前实现只对上述已实现的输入契约测试不变性。

所有缺失值在投影前用 `torch.where` 归零。`NaN * 0` 仍然是 NaN，不能用乘法实现遮盖。全缺失样本输出规范零表示；全缺失资产作为 padding 加入时输出不应变化。

## 5. 最小运行

先跑小规模 smoke，这个命令不访问网络：

```bash
python -m qwen_alpha.train --mode numeric --steps 80 --batch-size 16 \
  --window 16 --assets 8 --patch 4 --features 3 --width 32 --latents 8 \
  --eval-samples 256 --output results/numeric_xor_smoke.json
```

更完整的合成控制矩阵：

```bash
python -m qwen_alpha.train --task xor --seed 11 --output results/xor_joint.json
python -m qwen_alpha.train --task xor --ablate alpha --seed 11 --output results/xor_market_only.json
python -m qwen_alpha.train --task xor --ablate market --seed 11 --output results/xor_alpha_only.json
python -m qwen_alpha.train --task unique --seed 11 --output results/unique.json
python -m qwen_alpha.train --task redundant --seed 11 --output results/redundant.json
python -m qwen_alpha.train --task null --seed 11 --output results/null.json
```

种子 11、23、37 分别重复。联合 XOR 标签为 U xor V，U、V 是独立均匀比特，分别只出现在市场与 Alpha 视图，因此单视图的 Bayes accuracy=1/2，联合视图可以完全预测。**该控制特意提供两个独立信息源，不代表完整市场和其确定性派生 Alpha。** 若 A=f(M)，给定完整 M 后 A 不增加关于 Y 的条件互信息，不能将这个 XOR 结果当作现实协同的证明。

`--ablate` 表示从训练开始删除该模态。推理时突然遮盖是不同的问题，可能是分布外扰动；正式报告须分开统计。

## 6. 冻结 Qwen 的接口验证与真实运行

先在随机小模型上验证 API、梯度、优化器流程，仍然不访问网络：

```bash
python -m qwen_alpha.train --mode tiny-random-qwen --steps 20 --batch-size 4 \
  --window 16 --assets 8 --patch 4 --features 3 --width 32 --latents 8 \
  --output results/tiny_qwen_plumbing.json
```

真实预训练骨干必须指定固定 commit SHA，或提供已经锁定版本的本地 checkpoint。默认 `local_files_only=True`，不会偷偷下载大权重。用户明确选择下载时再加 `--allow-download`。

已从官方 Hugging Face API 核验并固定版本 `c1899de289a04d12100db370d81485cdf75e47ca`。本次只核验版本和模型结构，没有下载该版本的预训练权重。

需要保留模型时加 `--save-checkpoint`，同名 `.pt` 只保存 encoder/projector/head 和配置，不复制冻结的 Qwen 权重。它是最终参数快照，不含优化器状态，不能声称支持断点无缝续训。

```bash
# 下列显式 allow-download 命令会在用户运行时下载固定版本权重。
python -m qwen_alpha.train --mode qwen --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca --allow-download \
  --device cuda --checkpointing --batch-size 2 --steps 100 \
  --output results/qwen_pretrained_control.json

# 已下载且保存版本信息的本地路径无需联网：
python -m qwen_alpha.train --mode qwen --model /absolute/path/to/pinned/qwen \
  --device cuda --checkpointing --batch-size 2 --steps 100
```

金融 token 经 `128 -> hidden_size -> hidden_size` 的 MLP projector 后，放在文本 query 之前。`attention_mask` 和 `position_ids` 与拼接长度一致；分类头只读取最后一个 query token。使用 `AutoModel` 的最后层隐状态，避免无谓计算 L×词表大小的语言输出。

冻结参数使用 `requires_grad_(False)`，**不能把骨干前向包在 `torch.no_grad()` 里**，因为输入侧 projector 的梯度必须穿过骨干。`use_cache=False`；可选 non-reentrant gradient checkpointing。训练/推理的 pad 策略、位置编号和金融 token 放置必须一致。

这是一种带固定文本查询的数值读出，还不等于 Qwen 能用自然语言解释金融数据，也没有验证新问题泛化。后续语言对齐应采用显式 chat-template 插入位置、只对 assistant target 计 loss、所有金融/prompt/pad 位置 labels=-100，并单独测试 teacher-forcing 与 generation 的一致性。首版不提供未验证的自然语言生成路径。

## 7. 实测预算，不预填 GPU 数字

```bash
python -m qwen_alpha.benchmark --mode numeric --device cpu --batch-size 4 \
  --warmup 5 --measure 20 --output results/numeric_cpu_benchmark.json
python -m qwen_alpha.benchmark --mode qwen --model /absolute/path/to/pinned/qwen \
  --device cuda --checkpointing --batch-size 2 --warmup 5 --measure 20 \
  --output results/qwen_gpu_benchmark.json
```

benchmark 真正执行 forward + backward + AdamW step，预热后 CUDA synchronize，记录 peak allocated/reserved。批数据预先驻留，**不含数据读取与评估成本**。估时应使用实测 `samples_per_second`：训练小时≈样本数×epochs/吞吐/3600，再另外加入评估、I/O 和重跑成本。

本版没有量化训练实现，不会将 BF16 权重内存当作整体训练显存；冻结也仍然需要反向激活。

### Qwen3-0.6B 参数计数口径

已用官方 config 在 PyTorch `meta` device 上构建 `Qwen3Model` 和 `Qwen3ForCausalLM`，没有下载或分配真实预训练权重。两者独立 `Parameter` 数均为 **596,049,920**；后者按 `state_dict` 每个键分别求和为 **751,632,384**。差额 **155,582,464 = 151,936 × 1,024**，正好是一套词嵌入矩阵。

原因是 `tie_word_embeddings=True` 时，输入 embedding 与输出 `lm_head` 引用同一个 Parameter，而 `state_dict` 保留两个名称。代码实际检验了对象身份相同；因此按独立参数估算 BF16 常驻权重约 **1.11 GiB**，仍须另加激活、workspace、可训练模块、梯度及优化器状态。Hub 元数据的 751,632,384 与逐键计数一致，不能当作独立权重数；本次没有逐张量检查下载文件的存储布局。可复核记录见 `results/qwen_parameter_accounting.json`。

## 8. 科学验收顺序

1. 性质测试通过：资产置换不变、padding 不变、缺失清理、全缺失规范值、晚发布/未来观测不可见。
2. 梯度测试通过：projector/encoder 获得非零有限梯度，冻结 Qwen 无参数梯度。
3. 合成控制按理论行为工作：joint XOR 可学习，单模态与 null 不能系统性超越机会水平；用多个种子和独立样本评估。
4. 小数值模型在真实数据上建立基线后，再比较同一 encoder 的数值 head、预训练 Qwen、同规模随机骨干；公平记录训练参数、总计算和输入信息量。
5. 真实数据按决策时间和标签可用时间切分，并对因子族分组。不能将“同一次回测的指标”输入后预测同一次回测是否通过，称作样本外 Alpha 预测。

测试不能证明有效 Alpha 存在；成功只按预注册范围解释。若 pretrained Qwen 无稳健增益，保留数字编码器并停止增加语言骨干，是有效研究结论。

## 9. 核验的原始资料

- [Qwen3-0.6B 官方 config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)：hidden_size=1024，28 层，16 heads，head_dim=128，8 KV heads；其 head_dim 不能简单假定为 hidden_size/heads。
- [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)：公开权重及 Apache-2.0 标注。
- [Transformers v4.51.3 Qwen3 源码](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)：使用本原型固定的接口版本。
- [当前 Qwen3 接口文档](https://huggingface.co/docs/transformers/en/model_doc/qwen3)：`inputs_embeds / attention_mask / position_ids`；当前版本可能与固定版本不同，不应盲目混用。

本次实验记录与原型创建日期：2026-11-30（Asia/Shanghai）。

## 10. 后续真实数据实验协议

`protocol/proposed_preregistration.json` 固定了首个候选任务：当前信号与下一观测后五期收益的横截面 RankIC；使用 Huber 训练、日期等权 MAE 评估，以及配对时间块 bootstrap。它的状态明确为 `proposed_needs_dataset_freeze`，**尚未正式预注册**。数据、日期边界、资产池、数值 Transformer 对照和真实标签构造仍需完成。

`protocol/data_contract.json` 给出原始观测与八个价格派生通道的契约；`protocol/candidate_grammar.json` 给出候选 DSL 的起点。两者都是待实现规格，不是已存在的市场加载器或表达式执行器。存储字段 `available_at` 对应函数参数 `available_time`，`revision_id` 对应旧草案的 `vintage_id`；协议已记录显式映射。

完整报告另行提供。代码中当前可运行的训练目标仍为合成二元分类，不能直接把同一 CLI 的输出当作真实 RankIC 结果。
