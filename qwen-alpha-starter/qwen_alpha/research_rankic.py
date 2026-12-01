"""Matched development-only residual readout and descriptor comparisons."""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import time
import traceback

import numpy as np

from .rankic import (
    PREDICTION_FIELDS, _code_revision, _digest, _environment, _inventory, _market,
    _prediction_records, _read_json, _record, _write_csv, _write_json,
)
from .rankic_data import FoldInputs, make_folds
from .ranking_study import pair_statistics, rank_order
from .reporting import evaluate_predictions
from .residual_study import history_offsets, inner_fold


BASELINE = "factor_train_median"
FUTURE_MODELS = ("numeric_transformer", "random_qwen", "pretrained_qwen")
DESCRIPTOR_ARMS = ("broadcast_on", "broadcast_off")


def _top3(rows, comparisons, settings):
    by_day = {}
    for row in rows:
        key = row["fold"], row["date"], row["seed"]
        arms = by_day.setdefault(key, {})
        arms.setdefault(row["model"], []).append(row)
    reports = {}
    required = {arm for _, baseline, candidate in comparisons for arm in (baseline, candidate)}
    for seed in sorted({key[2] for key in by_day}):
        daily = []
        for (fold, date, row_seed), arms in sorted(by_day.items()):
            if row_seed != seed or not required <= arms.keys():
                continue
            names = {row["factor"] for row in arms[BASELINE]}
            if len(names) < 3 or any({row["factor"] for row in arms[model]} != names for model in required):
                continue
            selected, realized = {}, {}
            for method in required:
                candidates = arms[method]
                order = rank_order(np.array([row["prediction"] for row in candidates]),
                                   np.array([row["factor"] for row in candidates]))[:3]
                selected[method] = tuple(candidates[i]["factor"] for i in order)
                realized[method] = float(np.mean([candidates[i]["target"] for i in order]))
            daily.append({"fold": fold, "date": date, "selected": selected, "realized_rankic": realized})
        if daily:
            reports[str(seed)] = pair_statistics(daily, comparisons, settings)
    return reports


def _config(spec):
    config = deepcopy(spec["base_config"])
    if (config["data"]["data_csv"] is not None or config["data"]["universe_csv"] is not None
            or config["split"]["test_start"] != "2025-08-01"
            or config["qwen"]["revision"] != "c1899de289a04d12100db370d81485cdf75e47ca"):
        raise ValueError("Use the pinned analysis source, development calendar and backbone")
    config["data"].update(start="2022-01-01", end="2025-08-01")
    config["split"].update(validation_starts=["2023-01-01", "2024-01-01"],
                           max_train_dates=spec["train_dates"], max_eval_dates=spec.get("evaluation_dates"))
    config["training"].update(epochs=spec["epochs"], save_checkpoints=True)
    config["qwen"]["local_files_only"] = True
    config["seeds"] = spec.get("seeds", [11])
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Use at least one distinct model seed")
    return config


def _arm_plan(spec):
    if spec["stage"] == "descriptor_ablation":
        return [(name, "numeric_transformer", name == "broadcast_on") for name in DESCRIPTOR_ARMS], [
            ("descriptor_off_vs_on", "broadcast_on", "broadcast_off"),
            ("broadcast_on_vs_history", BASELINE, "broadcast_on"),
            ("broadcast_off_vs_history", BASELINE, "broadcast_off"),
        ]
    if spec["stage"] != "future_rankic":
        raise ValueError("Unknown RankIC screening stage")
    broadcast = spec["candidate_broadcast"]
    if type(broadcast) is not bool:
        raise ValueError("Freeze a boolean descriptor treatment before comparison")
    return [(model, model, broadcast) for model in FUTURE_MODELS], [
        ("pretrained_vs_history", BASELINE, "pretrained_qwen"),
        ("pretrained_vs_random", "random_qwen", "pretrained_qwen"),
        ("pretrained_vs_numeric", "numeric_transformer", "pretrained_qwen"),
        ("random_vs_history", BASELINE, "random_qwen"),
        ("numeric_vs_history", BASELINE, "numeric_transformer"),
    ]


def run(spec: dict, output: Path, batch: Path) -> None:
    import torch
    from .rankic_fit import fit

    began = time.perf_counter()
    device = torch.device(spec["device"])
    config = _config(spec)
    arms, comparisons = _arm_plan(spec)
    deadline = float(os.environ["QWEN_TASK_DEADLINE"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The RankIC study needs the queued CUDA device")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    def check_budget():
        if time.time() >= deadline:
            raise TimeoutError("The RankIC task reached its time budget")

    data = _market(config, batch / "cache/coinmetrics", "validation")
    folds = make_folds(data, config, "validation")
    selections = {fold.name: inner_fold(data, fold, config, days=spec["inner_dates"]) for fold in folds}
    settings = config["inference"]
    recipe = {
        "phase": "validation", "claim_scope": "exploratory, reused validation periods",
        "code_sha256": _code_revision(), "config": config, "environment": _environment(device),
        "dataset_sha256": _digest(data.manifest), "stage": spec["stage"], "model_arms": arms,
        "primary_comparison": comparisons[0][0], "inner_dates": spec["inner_dates"],
        "folds": [{"outer": _inventory([fold], data)[0], "inner": _inventory([selections[fold.name]], data)[0]}
                  for fold in folds],
        "epoch_selection": "Select by date-balanced MAE on a maturity-purged inner fold and refit over the mature outer-training rows.",
        "target": "Future five-day RankIC; fit a residual from the training-period factor median using the existing residual calibration.",
    }
    identity = _digest(recipe)
    expected = [f"{fold.name}/{label}/{seed}" for fold in folds for label, _, _ in arms for seed in config["seeds"]]
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "experiment.json", recipe)
    _write_json(output / "data_manifest.json", data.manifest)
    fits, records, failures = {}, [], []
    for fold in folds:
        inner = selections[fold.name]
        selection_inputs, outer_inputs = FoldInputs(data, inner), FoldInputs(data, fold)
        selection_offsets, offsets = history_offsets(data, inner), history_offsets(data, fold)
        median = offsets[data.samples.factor[fold.evaluate["seen"]]]
        if not np.isfinite(median).all():
            raise ValueError("Each evaluated factor needs a training-period median")
        for seed in config["seeds"]:
            records.extend(_prediction_records(data, fold, (BASELINE, "joint"), seed, {"seen": median}))
            for label, model, broadcast in arms:
                check_budget()
                name = f"{fold.name}/{label}/{seed}"
                root = output / "runs" / name
                select_dir, refit_dir = root / "select", root / "refit"
                select_dir.mkdir(parents=True, exist_ok=True)
                refit_dir.mkdir(exist_ok=True)
                arm_config = deepcopy(config)
                arm_config["training"].update(candidate_broadcast=broadcast, save_checkpoints=False)
                _record(output / "events.jsonl", "started", run=name)
                print(f"[qwen-research] Select {name}", flush=True)
                try:
                    _, selection = fit((model, "joint"), selection_inputs, inner, arm_config, seed, device,
                                       "validation", select_dir, check_budget, factor_offsets=selection_offsets,
                                       checkpoint_key=f"{identity}/{name}/select")
                    arm_config["training"].update(holdout_epochs=selection["selected_epoch"], save_checkpoints=True)
                    print(f"[qwen-research] Refit {name} for {selection['selected_epoch']} epochs", flush=True)
                    predictions, refit = fit((model, "joint"), outer_inputs, fold, arm_config, seed, device,
                                             "refit", refit_dir, check_budget, factor_offsets=offsets,
                                             checkpoint_key=f"{identity}/{name}/refit")
                except (RuntimeError, ValueError, FloatingPointError, TimeoutError):
                    trace = traceback.format_exc()
                    (root / "failure.txt").write_text(trace, encoding="utf-8")
                    failures.append({"run": name, "error": trace.strip().splitlines()[-1]})
                    _record(output / "events.jsonl", "failed", run=name)
                else:
                    fits[name] = {"selection": selection, "refit": refit}
                    records.extend(_prediction_records(data, fold, (label, "joint"), seed, predictions))
                    _record(output / "events.jsonl", "finished", run=name)
                _write_json(output / "fit_details.json", fits)
                _write_csv(output / "predictions.csv", PREDICTION_FIELDS, records)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    requests = [(name, baseline, "joint", candidate, "joint") for name, baseline, candidate in comparisons]

    def evaluate(values):
        result = evaluate_predictions(values, comparisons=requests, **settings)
        result["comparisons"] = [pair for pair in result["comparisons"] if pair["scope"] == "seen"]
        return result

    report = evaluate(records)
    complete = len(fits) == len(expected)
    primary = report["comparisons"][0]
    supports_qwen = (spec["stage"] == "future_rankic" and complete and primary["status"] == "engineering_support"
                     and all((pair["ci"] or [-1])[0] > 0 and pair["equivalent_blocks"] >= settings["min_blocks"]
                             and not pair["fixed_dates"] for pair in report["comparisons"][1:3]))
    report.update(
        phase="validation", claim_scope=recipe["claim_scope"], experiment_sha256=identity,
        status="complete" if complete else "incomplete", expected_runs=expected, completed_runs=list(fits), failures=failures,
        by_fold={fold.name: evaluate(row for row in records if row["fold"] == fold.name)["comparisons"] for fold in folds},
        by_seed={str(seed): evaluate(row for row in records if row["seed"] == seed)["comparisons"] for seed in config["seeds"]},
        secondary_top3_by_seed=_top3(records, comparisons, settings) if complete else {},
        supports_qwen_development_followup=supports_qwen, elapsed_seconds=time.perf_counter() - began,
    )
    _write_json(output / "report.json", report)
    if not complete:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root)


if __name__ == "__main__":
    main()
