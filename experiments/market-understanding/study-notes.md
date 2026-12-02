# 连续市场 token 的查询读出研究笔记

研究结果摘要与入口见 [同期市场读出](README.md)。

## 仓库、数据和资源

本轮从远端 `main` 的 `99c93fe0ffce5223581d0803e9931146db119327` 开始。初始工作区干净，研究分支为 `research/market-understanding-01`。历史 Future RankIC 的门槛、负面结果与已开启的 holdout 文件保留在原目录。本轮市场面板用同一 Coin Metrics 快照、32 个资产和两个开发折，价格范围截止到 2025-08-01 当日之前。沿用历史窗口和日期安排，折边界未新增 purge。所有真实市场指标都属于复用开发期的探索性结果。 [历史研究状态](../rankic/research/research_state.json) · [历史复算入口](../../tools/verify_research_results.py)

启动时 Cloud 节点只有 5 个可见 AMD EPYC 9V74 vCPU、17 GiB 可见 RAM 和约 30 GiB 可用工作区。容器配额为 4 vCPU 和 16 GiB RAM。未检出 CUDA 设备、Hugging Face 权重缓存、Coin Metrics 缓存或旧父权重。工作区未发现研究任务在运行。旧 Colab 记录的任务已释放。补装 PyTorch 2.7.1+cpu、Transformers 4.51.3、PEFT 0.15.2 后，用 Python 3.12.14 运行 CPU 实验。已恢复 32 资产的价格缓存并校验原清单。工作区是容器文件系统，跨环境交付由 Git 跟踪的小权重和导出的仓库包完成。随后在 Colab T4 完成规模对照。三次实例分配共计 5,229 秒，低于本轮 21,600 秒上限，项目累计占用 8,647 秒。 [本轮状态](research_state.json)

历史 `market-rotation-02`、`market-rotation-probe-01`、`market-multireadout-01` 和 CPU `market-qwen-pilot-01` 均有完整报告。Pilot 两折各每臂 16 次更新，共 24 个自然面板。历史完整读出 `market-qwen-readout-01` 只有规格。旧父权重清单明确指向会话磁盘。本轮以新标识 `market-rotation-rebuild-01` 按原网络、超参数和价格重训，两个折各 768 次更新，实际权重 SHA-256 均有变化。两份新权重与清单存入分支。 [新父规格](specs/market-rotation-rebuild-01.json) · [新父报告](market-rotation-rebuild-01/report.json) · [权重清单](market-rotation-rebuild-01/checkpoint_manifest.json)

## A · 解析上限与查询选择

四种属性组合在独立测试集各有 64 个面板。每个面板评估两题及三种成对干预。面板编码逐日保留截面均值和标准差，问题在编码后输入。词袋仅从训练模板取得词表。逐样本复核用离线面板独立重算标签及扰动，核对全部 22,528 条预测，并对 16 个二值编码逐一遍历 16 个确定性解码器。

| 对照 | 测试准确率 |
|---|---:|
| 只有问题 | 50% |
| 只有市场 | 75% |
| 只保留第一个属性 | 75% |
| 最佳二值编码 | 75% |
| 直接数值、task-ID | 100% |
| 连续市场面板、task-ID | 100% |
| 连续市场面板、保留区分词的未见问题 | 100% |
| 连续市场面板、改写掉主要区分词的问题 | 50% |
| 逐日截面去均值后、task-ID | 75%，第一题 50%，第二题 100% |

只看市场时，两属性相同的面板总能回答正确，两属性相异时只能答对一半。二值编码只需考虑两个码字在两题上的答法，每个码字对应一个候选属性对。两个候选最多覆盖四种真实组合中的两种，其余两种至多各答对一题，总共至多答对八题中的六题。一个实数可以用四个可分辨值编码全部组合，因此该上限针对两个离散取值。一维连续表示的可读性还要看噪声、间距和读出器。

未见问题的关键词保留组与 task-ID 组都通过三个干预的成对正确率门。主要区分词缺失组回到 50%，因此当前自然语言控制只证明词袋范围内的模板迁移。 [冻结规格](specs/query-control-01.json) · [报告](query-control-01/report.json) · [独立复算](query-control-01/verification.json)

## B · 真实市场的 CPU 分层诊断

各折取 256 个训练日，训练置换种子独立于评估置换种子。评估包含 943 个自然面板、7,544 个置换面板和三题共 25,461 行。置换只改较早五天窗口的资产对应关系。独立复算使用平均秩与 Pearson 相关重建轮动，直接从最近五日收益重建广度与离散度，还原了配对日期块区间。标签最大绝对偏差为 `1.11e-16`。广度、离散度和共同资产计数在每个配对内均不变。

| 方法 | 轮动自然 MAE | 广度自然 MAE | 离散度自然 MAE | 轮动置换斜率 | 广度无关漂移 | 离散度无关漂移 |
|---|---:|---:|---:|---:|---:|---:|
| 原始面板解析对照 | 0 | 0 | 0 | 1.0000 | 0 | 0 |
| 随机编码器、逐题岭 | 0.20685 | 0.11204 | 0.01620 | 0.0068 | 0.00903 | 0.00069 |
| 重训编码器、逐题岭 | 0.13534 | 0.13673 | 0.01767 | 0.4974 | 0.05422 | 0.00762 |
| 重训编码器、task-ID 共享 | 0.15213 | 0.10010 | 0.01624 | 0.3780 | 0.06802 | 0.00711 |
| 重训编码器、词袋共享 | 0.15287 | 0.11235 | 0.01613 | 0.3830 | 0.07709 | 0.00607 |

**三题均能从当前 `Z` 读出有用信号。** 逐题岭的轮动误差和置换响应优于随机编码器。共享读出擅长广度，相对逐题岭的自然 MAE 降低约 27%，同时增大无关漂移。预训练父编码器基于岭的广度和离散度点估计反而弱于随机编码器，历史归档中的离散度结论也未复现到这一新权重。词袋与 task-ID 在轮动和离散度上的自然误差接近，词袋的广度误差增加 0.01225。两种共享读出使用相同优化步数、配对样本和结构，词袋查询嵌入的参数数目与初始化不同。结果限于此次固定提示和单种子。

Projector、Qwen 前段和中段层、末位以及最终答案的统一探针入口已经实现。CPU 实验测到了 `Z` 和数值最终答案，预训练模型的层间探针见 C 节。极小随机 Qwen3 的层位、梯度与缓存测试已运行。岭探针的成功只支持给定探针下存在可读信号。 [冻结规格](specs/market-readout-diagnostics-01.json) · [报告](market-readout-diagnostics-01/report.json) · [逐行独立复核](market-readout-diagnostics-01/verification.json)

## 立即执行的选择性对照

固定同一 `Z`、相同初始化、训练样本和 128 步，只对广度与离散度的配对输出施加 Huber 一致性损失，权重 0.5。广度无关漂移从 0.06802 降至 0.05162，下降 24.1%。离散度从 0.00711 降至 0.00458，下降 35.5%。广度自然 MAE 从 0.10010 升至 0.11007，轮动斜率从 0.3780 降至 0.3397。两题漂移至少各降 25%、自然 MAE 增加不超过 5% 且保留 95% 轮动斜率的联合门槛未通过。

随后的路由对照把完整窗口和最近五天都编码到同一份带时间标识的表示，并加入新的共同收益偏移。 [冻结规格](specs/market-selectivity-01.json) · [实跑报告](market-selectivity-01/report.json) · [下一轮设计](specs/market-query-routing-01.md)

## CPU 路由对照已完成

完整窗和最近窗各保留 32 个 tokens，先拼接为一份市场表示，查询在编码后选择能访问的段。三组共享读出使用相同参数初始化、训练样本和 128 次更新，只改注意力掩码。两折均使用已归档的 `market-rotation-rebuild-01` 权重和归一化，训练日期各 256 个。独立复算覆盖 943 个自然面板、7,544 个较早窗口置换、1,886 个最近五日共同偏移，分别核对 25,461 和 5,658 条逐题预测的标签。最大独立标签差为 `1.11e-16`。 [冻结规格](specs/market-query-routing-01.json) · [实跑报告](market-query-routing-01/report.json) · [独立复算](market-query-routing-01/verification.json)

| 种子 11 · 自然 MAE | 自由读取 | 按题限定 |
|---|---:|---:|
| 轮动 | 0.16448 | 0.14725 |
| 广度 | 0.07679 | 0.07503 |
| 离散度 | 0.01551 | 0.01557 |

三个种子下，按题限定都将较早窗口置换造成的广度和离散度漂移压低至浮点误差量级，分别不超过 `3.3e-9` 和 `1.9e-10`。轮动跟踪斜率在种子 11、23、37 分别从 0.3105、0.3484、0.3958 升到 0.4457、0.4186、0.4651。错误地让轮动只读最近窗口时，三个种子的跟踪斜率都约为零。逐题岭也呈现相同的信息分布，完整窗轮动自然 MAE 为 0.13534，最近窗为 0.20665。按题限定改善了匹配的共享读出，轮动自然 MAE 仍高于完整窗逐题岭。

联合门槛通过 **2/3** 个种子。种子 37 仅离散度自然 MAE 超限，从 0.01491 增至 0.01567，增加 5.09%，门槛为 5%。该结果适用于复用开发期。 [种子复核规格](specs/market-query-routing-seed-replay.md) · [三个种子报告](market-query-routing-01/seed-replay/report.json)

未用于训练的最近五日共同偏移只会改变广度真值。按题限定在发生变化的面板上预测广度方向的准确率为 **94.6% 至 95.6%**，但轮动仍有约 0.014 的漂移，离散度仍有约 0.005 至 0.006 的漂移。下一轮单独比较离散度读取原始最近窗和去截面位置后的最近窗，广度继续读取原始最近窗。 [下一轮设计](specs/market-query-centering-01.md)

## 截面中心化对照已完成

同一份 tokens 包含完整窗、原始最近五日和逐日去截面均值的最近五日。两臂均让轮动读完整窗、广度读原始最近窗，唯一区别是离散度读取哪一段。两折、三个种子和两臂共完成 12 次拟合，每次 128 次更新。每个种子独立复算 25,461 条自然与置换标签、31,119 条压力测试标签。完整观测下，943 日的中心化 tokens 在新增偏移前后完全相同；缺失观测测试中，943 日的十日共同资产集与最近五日资产集均不同。 [冻结规格](specs/market-query-centering-01.json) · [主报告](market-query-centering-01/report.json) · [独立复算](market-query-centering-01/verification.json)

| 种子 | 离散度自然 MAE，原始窗 → 中心化窗 | 广度方向准确率变化 | 轮动置换斜率，原始窗 → 中心化窗 | 联合门槛 |
|---|---:|---:|---:|---|
| 11 | 0.01557 → 0.01611 | −3.70 个百分点 | 0.44566 → 0.44525 | 广度超限 |
| 23 | 0.01608 → 0.01585 | −3.52 个百分点 | 0.41864 → 0.41582 | 广度超限 |
| 37 | 0.01567 → 0.01560 | −0.36 个百分点 | 0.46514 → 0.43903 | 轮动超限 |

三个种子都通过离散度的两项主指标。完整观测时，共同偏移下的离散度无关漂移从 0.00636–0.00722 降到低于 `3.5e-10`；缺失观测下仍降低约 73%–77%，但保留了可测漂移。三个种子都因旁路指标未过而未通过联合门槛。结果来自复用开发期和未参与训练的干预。 [种子 11](market-query-centering-01/seed-11/report.json) · [种子 23](market-query-centering-01/seed-23/report.json) · [种子 37](market-query-centering-01/seed-37/report.json)

中心化逐题岭的离散度自然 MAE 为 0.01552，完整观测下的偏移漂移为零，缺失观测下为 0.00204。隔离对照接着检验这一逐题岭能否作为独立离散度分支，同时保住广度和轮动的原输出。 [隔离设计](specs/market-query-isolation-01.md)

## 离散度隔离对照已完成

规格在 `74c625f` 冻结。两折均只在各自的 256 个训练日拟合一个中心化逐题岭。自然日和较早窗口置换直接沿用归档的共享预测。新偏移使用训练折定标的 `±0.75` 和 `±1.5` 倍共同收益，按 `[1, 3, 2, 4, 2]` 分配至最近五日。新偏移及其零偏移对照由同一冻结检查点在同一 CPU 环境推断。缺失观测下，偏移施加于十日共同资产，中心化仍按每日可见资产计算。 [冻结规格](specs/market-query-isolation-01.json) · [报告](market-query-isolation-01/report.json) · [独立复算](market-query-isolation-01/verification.json)

| 种子 | 离散度自然 MAE，原读出 → 隔离 | 完整观测漂移，原读出 → 隔离 | 缺失观测漂移，原读出 → 隔离 | 门槛 |
|---|---:|---:|---:|---|
| 11 | 0.01557 → 0.01552 | 0.00648 → 0 | 0.00609 → 0.00195 | 通过 |
| 23 | 0.01608 → 0.01552 | 0.00586 → 0 | 0.00556 → 0.00195 | 通过 |
| 37 | 0.01567 → 0.01552 | 0.00686 → 0 | 0.00660 → 0.00195 | 通过 |

每个种子核验了 25,461 条自然与置换预测及 28,290 条压力测试记录，轮动和广度共 35,834 个预测字段逐字节一致。缺失观测下，离散度漂移下降 64.9%–70.5%，反事实 MAE 降至 0.01561。三个自然 MAE 配对差值的 95% 区间都跨零，结论限于保住自然精度并降低干预漂移。逐题岭已达到验收门槛，独立小头保持候补。本轮在复用开发期离线完成，新增 GPU 占用为零。

### 缺失观测下的偏移范围诊断

在 943 个复用开发日，冻结同一编码器和岭读出，保留相同的缺失掩码、偏移幅度和每日权重。唯一变动是偏移施加于十日共同资产，还是施加于最近五日每天都有观测的资产。后一组每天比前一组多一个资产。轮动、广度和离散度标签仍基于十日共同资产，两种偏移范围的标签逐行一致，独立标签最大偏差为 `3.33e-16`。 [诊断规格](market-dispersion-visibility-01/experiment.json) · [独立复算](market-dispersion-visibility-01/verification.json)

最近五日完整可见资产上的偏移使离散度平均漂移从 0.001948 降至 0.001134，下降 41.8%，两折方向一致。配对日期块 95% 区间为 [0.000720, 0.000916]，以漂移绝对减少量计。仍有一个资产只在最近五日中的部分日期可见，所受偏移与逐日中心化使用的资产范围仍有差异。该诊断表明偏移范围解释了部分残余漂移。 [对比报告](market-dispersion-visibility-01/report.json)

第三个对照让最近五天里每天实际可见的全部资产都收到同一天的偏移。943 日的 12,259 条记录通过复算。离散度平均漂移从最近五日完整可见资产组的 `0.001134` 降至 `1.13e-9`。中心化输入最大差 `2.78e-17`、编码 token 最大差 `1.43e-6`，均在预定容差内。最终预测最大差 `2.56e-8`，超过预定的 `1e-8`，因此严格联合检查未通过。结果支持资产范围差异是残余漂移的主要来源。 [对照报告](market-dispersion-visibility-02/report.json) · [归档复算](market-dispersion-visibility-02/verification.json)

本机价格缓存的 32 个资产末日为 2026-05-23 或 2026-05-24。新窗口固定为 2026-12-01 至 2028-02-14（截止日不计，共 440 日）。选择最新开发折 `2024-01-01`，锁定父编码器、种子 11／23／37 的共享读出和该折中心化岭系数。每个验收端点须覆盖至少 95% 的日历日及 20 个等效 20 日块。这些门槛沿用现有覆盖和推断设定。等固定窗口的价格快照完整后，先审计覆盖，再冻结快照、运行器与访问记录，且只开启一次。 [确认规格](specs/market-query-isolation-forward-01.json) · [研究状态](research_state.json)

## C · Qwen 规模和 LoRA

A、B、C 在 Colab T4 通过预检，各完成两折、每折 128 次更新及层间探针。三臂使用固定 revision、FP16 主干、相同市场 tokens 和提示。独立复算每臂核对 25,461 行，覆盖 943 个自然日、7,544 个置换面板，标签最大绝对偏差为 `1.11e-16`。配对比较沿用两段开发期和日期块 bootstrap。 [A 复算](market-qwen-scale-a-01/verification.json) · [B 复算](market-qwen-scale-b-01/verification.json) · [C 复算](market-qwen-scale-c-01/verification.json) · [配对比较](scale-comparison.json)

| 臂 | 轮动自然 MAE | 广度自然 MAE | 离散度自然 MAE | 轮动置换斜率 | 广度无关漂移 | 离散度无关漂移 |
|---|---:|---:|---:|---:|---:|---:|
| A · 0.6B 冻结 | 0.20512 | 0.30373 | 0.01919 | 0.05751 | 0.09088 | 0.00625 |
| B · 0.6B rank-4 LoRA | 0.20677 | 0.27621 | 0.01987 | 0.06570 | 0.10970 | 0.00734 |
| C · 4B 冻结 | 0.19709 | 0.29244 | 0.01969 | 0.07826 | 0.06602 | 0.00472 |

相对 A，C 的轮动自然 MAE 降低 0.00803，配对 95% 区间为 [0.00348, 0.01262]。C 的轮动置换 MAE 在 2023 折低于零预测，在 2024 折高于零预测，三臂均未通过轮动联合门槛。数值逐题岭的轮动自然 MAE 为 0.13534，置换斜率为 0.4974。B 相对 A 将广度自然 MAE 降低 0.02752，配对 95% 区间为 [0.02049, 0.03508]，同时无关漂移增加 0.01883。C 的广度和离散度无关漂移在三臂中最低。 [数值对照](market-readout-diagnostics-01/report.json) · [配对比较](scale-comparison.json)

三臂的最终层岭探针在两折、三题上的自然 MAE 均高于输入 `Z`。例如 C 的 2023 折轮动从 `Z` 的 0.12836 升至最终层的 0.15136。基于轮动门槛和 LoRA 的广度精度与漂移取舍，D（4B rank-4 LoRA）继续搁置。 [A 报告](market-qwen-scale-a-01/report.json) · [B 报告](market-qwen-scale-b-01/report.json) · [C 报告](market-qwen-scale-c-01/report.json) · [D 规格](specs/market-qwen-scale-d-01.json)

前两次 4B 正式尝试因分配中断而终止，账本按最后确认释放时间保守结算。第三次分配通过同一实例重连取回完整产物。重连前的旧控制器累计回传了约 513 MB 的中间压缩包，重连后回传的正式结果包为 2.97 MB。三次实例墙钟占用合计 5,229 秒，任务账本合计 4,476 秒，分别反映实例占用与任务耗时。最终预测以 gzip 归档，已校验的可训练权重保存在本地原始 ZIP 中，来源随每臂记录。 [分配回执](scale-colab-receipts.json) · [任务账本](gpu_budget.json)

## 恢复与复算

当前全套 87 项测试通过，历史结果复算通过。单独启动真实市场 CPU 读出后，复用了两折的 token 缓存和已完成的训练状态，逐样本预测文件与首次运行逐字节一致。

当前 Qwen 市场读出用极小随机 Qwen3 和开启 dropout 的真实 PEFT LoRA 进行了三进程中断恢复。第 4 步原子检查点触发进程退出，随后新进程恢复到第 16 步。绝对容差 `1e-7` 下，预测和可训练参数最大差均为 0，损失序列相等。固定小批损失降到起始的 4.42%，projector 和 LoRA 均收到梯度并更新，冻结权重未更新。检查点只存可训练权重、小型推断缓冲、优化器、可重建的余弦进度、采样游标、Python/NumPy/PyTorch 随机状态和指纹。CUDA 状态保存分支、真模型显存与跨 GPU 等价性待在授权节点验证。 [恢复报告](qwen-resume-smoke-01/report.json) · [第 4 步检查点](qwen-resume-smoke-01/checkpoint-step-4.pt)

仓库根目录可执行以下命令。CPU 复核接收已按旧清单核验的价格缓存目录。若缓存不存在，可用新父编码器运行入口从固定快照下载并校验。

```bash
export PYTHONPATH="$PWD/qwen-alpha-starter"
python -B tools/verify_market_query_control.py \
  --spec experiments/market-understanding/specs/query-control-01.json \
  --results experiments/market-understanding/query-control-01
python -B tools/verify_market_readout.py \
  --results experiments/market-understanding/market-readout-diagnostics-01 \
  --prices .colab-downloads/price-cache
python -B tools/verify_market_readout_resume.py --output /path/to/new/smoke-output
```

路由实验可以直接复跑，使用新输出目录；`--state-root` 可以指向该实验归档的 `runs` 的副本。断点绑定冻结样本、规格、token 键与源代码指纹。主实验保存了六个已完成训练检查点，复跑逐字节复现两份预测表。 [检查点清单](market-query-routing-01/checkpoint_manifest.json)

```bash
study=experiments/market-understanding
python -B -m qwen_alpha.research_market_routing \
  --spec "$study/specs/market-query-routing-01.json" \
  --parent "$study/market-rotation-rebuild-01" \
  --prices .colab-downloads/price-cache --output /path/to/new/routing-results \
  --token-cache /path/to/cache --state-root /path/to/routing-state
python -B tools/verify_market_routing.py \
  --results "$study/market-query-routing-01" --prices .colab-downloads/price-cache
```

中心化实验可使用同一父权重、价格缓存和归档状态复跑。复算入口直接读取归档中的压缩预测。

```bash
study=experiments/market-understanding
python -B -m qwen_alpha.research_market_centering \
  --spec "$study/specs/market-query-centering-01.json" \
  --parent "$study/market-rotation-rebuild-01" \
  --prices .colab-downloads/price-cache --output /path/to/new/centering-results \
  --token-cache /path/to/centering-cache --state-root /path/to/centering-state
python -B tools/verify_market_centering.py \
  --results "$study/market-query-centering-01" \
  --parent "$study/market-rotation-rebuild-01" --prices .colab-downloads/price-cache
```

离散度隔离可在已装 PyTorch 的本地 CPU 环境运行。`verify` 仅需 NumPy、SciPy、价格缓存及归档预测。

```bash
study=experiments/market-understanding
prices=.colab-downloads/price-cache
python -B tools/run_market_query_isolation.py run \
  --study "$study" --prices "$prices" --output /path/to/new/isolation-results
python -B tools/run_market_query_isolation.py verify \
  --study "$study" --prices "$prices" --output /path/to/new/isolation-results
```

授权 CUDA 节点上，将 `/path/to/persistent-volume` 替换为已确认的持久卷，同一轮在切换节点时继续使用该目录。按 A、B、C 依次运行，将下列 `spec` 指向相应规格。准备命令只在训练节点下载固定权重，0.6B 的两臂共用缓存；权重、预算账本、训练 checkpoint 和 token 缓存在持久卷。发生中断时用同一命令和状态目录恢复，并保留作业控制端的占用记录。

```bash
spec=experiments/market-understanding/specs/market-qwen-scale-a-01.json
volume=/path/to/persistent-volume
python -B tools/run_market_qwen_gpu.py prepare --spec "$spec" --durable-root "$volume" --seconds 900
python -B tools/run_market_qwen_gpu.py preflight --spec "$spec" --durable-root "$volume" --seconds 1200
python -B tools/run_market_qwen_gpu.py formal --spec "$spec" --durable-root "$volume" --seconds 4500
python -B tools/compare_market_qwen_scale.py \
  --results "$volume/qwen-alpha-market-understanding/results" \
  --output "$volume/qwen-alpha-market-understanding/scale-comparison.json"
```

正式对比要求各臂预处理、固定 tokens 键、折、日期、置换、标签与问题逐项匹配。每个 GPU 占用段先在外部账本预留秒数，结束后核对实际耗时。如果平台已有更低预算，可通过 `--project-seconds` 设定该上限。跨环境挂载的测试取决于目标节点提供的卷。

仓库中的压缩预测可在本地直接复算三臂对比。后续使用 Colab 控制器时，模型权重由远端获取，默认只回传各阶段结果包。`--sync-checkpoints` 可在需要跨实例恢复时显式启用折级检查点回传。

```bash
study=experiments/market-understanding
python -B tools/compare_market_qwen_scale.py \
  --results "$study" --output /path/to/new/scale-comparison.json --arms a b c
```
