"""Build the self-contained Colab entry point from the editable project files."""
from __future__ import annotations

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from textwrap import dedent, wrap
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "Qwen_Alpha_Colab.ipynb"


def cell(kind, source, name, *, hidden=False):
    result = {"cell_type": kind, "metadata": {}, "id": name,
              "source": (dedent(source).strip() + "\n").splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
        if hidden:
            result["metadata"].update(cellView="form", source_hidden=True)
    return result


def source_archive():
    paths = [ROOT / "pyproject.toml"]
    for directory, pattern in (("qwen_alpha", "*.py"), ("tests", "test_*.py"),
                               ("configs", "*.json"), ("protocol", "*.json")):
        paths.extend(sorted((ROOT / directory).glob(pattern)))
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in paths:
            info = ZipInfo(path.relative_to(ROOT).as_posix())
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def main():
    source = source_archive()
    payload = "\n".join(f'    "{line}"' for line in wrap(b64encode(source).decode("ascii"), width=108))
    setup = f'''#@title 展开内置实验代码
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

PROJECT = Path("/content/qwen-alpha")
PROJECT.mkdir(parents=True, exist_ok=True)
source = b64decode(
{payload}
)
if sha256(source).hexdigest() != {sha256(source).hexdigest()!r}:
    raise ValueError("Notebook 内置代码校验失败")
with ZipFile(BytesIO(source)) as bundle:
    bundle.extractall(PROJECT)
del source
print("实验代码已解包", PROJECT)
'''
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU", "colab": {"name": OUTPUT.name},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            cell("markdown", """
                # Qwen-Alpha · 候选因子 RankIC 实验

                在 Colab 上传这个 notebook，选择「运行时 → 更改运行时类型 → GPU」，然后运行全部单元格。代码内置在 notebook 里，模型训练、反向传播和 GPU 测速都在 Colab 执行。

                默认 `quick` 使用一个种子跑五个合成机制和三种输入视图，再跑一次真实数据数值基线。打开 `RUN_QWEN` 可加入预训练和同规模随机冻结 Qwen3-0.6B。`study` 使用两个扩展窗口和三个训练种子。正式增加到五个种子时，修改配置中的 `seeds`。

                预测目标是决策日信号与 `log(P[t+6] / P[t+1])` 的横截面 Spearman 相关。默认数据来源是固定版本的 Coin Metrics `PriceUSD`，按次日 UTC 午夜对齐。公开归档使用便利资产池和假设的发布延迟，结果用于流程诊断。自有数据可提供完整价格修订和历史资产池。预训练权重仅在有相应对照时从 Hugging Face 下载。
            """, "intro"),
            cell("code", setup, "embedded-source", hidden=True),
            cell("code", """
                import subprocess
                import sys

                import torch
                from packaging.version import Version

                if not torch.cuda.is_available():
                    raise RuntimeError("请选择 Colab 的 GPU 运行时，再执行此单元格")
                if not Version("2.7.1") <= Version(torch.__version__.split("+")[0]) < Version("3"):
                    raise RuntimeError(f"此实验需要 PyTorch 2.7.1 至 3.0 之前的 Colab CUDA 环境，当前是 {torch.__version__}")
                subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-e", f"{PROJECT}[train]"], check=True)
                print(torch.cuda.get_device_name(0), "PyTorch", torch.__version__)
            """, "runtime"),
            cell("markdown", """
                ## 实验开关

                `SAVE_TO_DRIVE=True` 会把实验产物写到 Drive，方便 Colab GPU 会话中断后续跑。恢复时沿用运行编号、配置和运行时类型，已完成的模型、折和种子会从磁盘复用。运行前给正式实验单独选一个 `RUN_ID`。

                `PRICE_CSV` 可以指向上传后保存在 `/content` 或 Drive 的文件，列为 `asset,interval_end,available_at,price`。同一资产与端点可有多行修订，以 UTC `available_at` 区分。`UNIVERSE_CSV` 使用 `asset,effective_date,available_at,eligible`。更换标的或数据日期时也调整 `assets`、`min_assets` 和 `split`。
            """, "settings-info"),
            cell("code", """
                import json
                from hashlib import sha256

                PROFILE = "quick"        # quick / study
                RUN_ID = "rankic-study-01"
                RUN_PROPERTY_TESTS = True
                RUN_CONTROLS = True
                RUN_RANKIC = True
                RUN_QWEN = False
                RUN_TEXT = False         # 小面板同信息、同 token 上限两组对照
                OPEN_HOLDOUT = False
                SAVE_TO_DRIVE = False
                GPU_HOUR_LIMIT = 20.0
                MICRO_BATCH = 2
                PRICE_CSV = None
                UNIVERSE_CSV = None

                if PROFILE not in {"quick", "study"}:
                    raise ValueError("PROFILE 必须是 quick 或 study")
                if SAVE_TO_DRIVE:
                    from google.colab import drive
                    drive.mount("/content/drive")
                    storage = Path("/content/drive/MyDrive/Qwen-Alpha")
                else:
                    storage = Path("/content/Qwen-Alpha")
                RESULTS = storage / RUN_ID
                RESULTS.mkdir(parents=True, exist_ok=True)
                CACHE = Path("/content/qwen-alpha-cache/coinmetrics")

                config = json.loads((PROJECT / "configs/colab_rankic.json").read_text())
                config["data"].update(data_csv=PRICE_CSV, universe_csv=UNIVERSE_CSV)
                config["training"].update(gpu_hours=GPU_HOUR_LIMIT, microbatch=MICRO_BATCH)
                if PROFILE == "quick":
                    config["seeds"] = [11]
                    config["split"].update(validation_starts=config["split"]["validation_starts"][-1:],
                                           max_train_dates=64, max_eval_dates=28)
                    config["training"].update(epochs=2, holdout_epochs=2, batch_size=16)
                if not RUN_QWEN:
                    config["methods"] = [entry for entry in config["methods"] if not entry[0].endswith("qwen")]
                if RUN_TEXT:
                    if ["pretrained_qwen", "joint"] not in config["methods"]:
                        config["methods"].append(["pretrained_qwen", "joint"])
                    config["methods"] += [[name, "joint"] for name in
                                          ("native_qwen_small", "text_qwen_full", "text_qwen_summary")]

                config_text = json.dumps(config, indent=2, ensure_ascii=False) + "\\n"
                setting_id = sha256(config_text.encode("utf-8")).hexdigest()[:12]
                RUN_ROOT = RESULTS / f"{PROFILE}-{setting_id}"
                RUN_ROOT.mkdir(parents=True, exist_ok=True)
                CONFIG = RUN_ROOT / "config.json"
                CONFIG.write_text(config_text, encoding="utf-8")

                def python(*args):
                    return subprocess.run([sys.executable, *map(str, args)], cwd=PROJECT, check=True)

                def rankic(output, *args):
                    return python("-m", "qwen_alpha.rankic", "--config", CONFIG, "--output", output,
                                  "--cache", CACHE, "--device", "cuda",
                                  "--budget-log", RUN_ROOT / "gpu_budget.jsonl", *args)

                print("本轮结果目录", RUN_ROOT)
            """, "settings"),
            cell("markdown", """
                ## 合成机制与输入性质

                表中的 `bayes_accuracy` 是生成机制的理论上限。先检查 XOR 双视图可学习、单视图接近机会水平，以及 null 样本外接近机会水平。`source_containment` 的市场视图包含计算 Alpha 的全部变量。
            """, "controls-info"),
            cell("code", """
                import pandas as pd
                from IPython.display import display

                if RUN_PROPERTY_TESTS:
                    python("-m", "unittest", "discover", "-s", "tests", "-v")
                if RUN_CONTROLS:
                    controls = RESULTS / f"controls-{PROFILE}"
                    python("-m", "qwen_alpha.controls", "--device", "cuda", "--output", controls,
                           "--seeds", *config["seeds"])
                    scores = pd.read_csv(controls / "controls.csv")
                    display(scores.pivot_table(index=["task", "view"], values=["accuracy", "bayes_accuracy"]))
            """, "controls"),
            cell("markdown", """
                ## 真实数据验证与 GPU 测速

                首次运行下载日频归档并展示各折样本数。Qwen 开启时，测速包括前向、反向、梯度累积和优化器更新，保存吞吐和显存峰值。预算预测按启用模型的实测吞吐和最大 epoch 数计算，测速、验证与测试共享本配置的 GPU 时间上限。显存不足时可减 `MICRO_BATCH`，有效 batch 由梯度累积维持。

                主比较是冻结预训练 Qwen 对数值 Transformer。随机 Qwen 与预训练 Qwen 使用同一份骨干配置、同一套可训练模块和相同的候选样本。显式 Alpha 对照同步保留候选定义。文本对照单列，同信息使用小面板和统一精度，同 token 上限使用固定统计摘要。
            """, "validation-info"),
            cell("code", """
                VALIDATION = RUN_ROOT / "validation"
                if RUN_RANKIC:
                    rankic(VALIDATION, "prepare")
                    if RUN_QWEN or RUN_TEXT:
                        profile_dir = RUN_ROOT / "gpu-benchmark"
                        rankic(profile_dir, "benchmark")
                        measured = json.loads((profile_dir / "benchmark.json").read_text())
                        display(pd.DataFrame(measured["results"])[["model", "samples_per_second", "peak_allocated_mib",
                                                                 "peak_reserved_mib", "projected_train_hours"]])
                        if (not (VALIDATION / "experiment.json").exists()
                                and measured["projected_train_hours"] + measured["gpu_hours_consumed"] > GPU_HOUR_LIMIT):
                            raise RuntimeError("训练时间预测超过预算。可在设置中减少训练日期、epoch 或模型数。")
                    rankic(VALIDATION, "run")
            """, "validation"),
            cell("markdown", """
                ## 封存与测试

                验证跑完后，先在 `report.json` 核对对照、种子和数据来源。确认方案后打开 `OPEN_HOLDOUT` 并运行设置与本单元格。它会保存包含数据哈希、代码、配置和运行时的锁，按已成熟的历史标签重新拟合，然后记录测试访问并导出预测。测试日期从固定 Qwen 检查点发布之后开始。默认便利样本和短测试期的结果保持探索性。
            """, "holdout-info"),
            cell("code", """
                VALIDATION = RUN_ROOT / "validation"
                HOLDOUT = RUN_ROOT / "holdout"
                if OPEN_HOLDOUT:
                    rankic(HOLDOUT, "freeze", "--validation-run", VALIDATION)
                    rankic(HOLDOUT, "run", "--lock", HOLDOUT / "holdout_lock.json")
            """, "holdout"),
            cell("markdown", """
                ## 结果

                MAE 先在日期内平均因子损失，再对日期等权平均。区间沿连续日期做配对区块 bootstrap。`seen` 是已见因子家族，`unseen` 排除在训练和验证之外，只在测试期评估。短窗口缺少有效日期块时，区间仅用于诊断。

                导出目录含原始逐日期、因子、种子预测、数据来源和哈希、模型参数及耗时、区间和失败日志。选择 Drive 或在会话关闭前下载 ZIP，以保存结果。
            """, "results-info"),
            cell("code", """
                for folder in (VALIDATION, HOLDOUT):
                    report_file = folder / "report.json"
                    if report_file.exists():
                        report = json.loads(report_file.read_text())
                        print(f"{report['phase']} · {report['status']} · {report['claim_scope']}")
                        display(pd.read_csv(folder / "metrics.csv"))
                        if report["comparisons"]:
                            columns = ["name", "scope", "n_dates", "relative_improvement", "ci", "status"]
                            display(pd.DataFrame(report["comparisons"])[columns])
            """, "results"),
            cell("code", """
                DOWNLOAD_RESULTS = False
                if DOWNLOAD_RESULTS:
                    from shutil import make_archive
                    from google.colab import files
                    bundle_path = make_archive(f"/content/{RUN_ID}-results", "zip", root_dir=RESULTS)
                    files.download(bundle_path)
            """, "download"),
        ],
    }
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
