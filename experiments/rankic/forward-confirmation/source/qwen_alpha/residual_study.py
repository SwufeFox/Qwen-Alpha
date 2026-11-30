"""Compare fold-centered RankIC residuals with static and direct numeric forecasts."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from .rankic import (
    PREDICTION_FIELDS, _code_revision, _digest, _environment, _inventory, _market,
    _prediction_records, _read_json, _write_csv, _write_json,
)
from .rankic_data import Fold, FoldInputs, _eligible_before, factor_medians, make_folds
from .reporting import evaluate_predictions


INNER_DATES = 90
METHODS = (
    ("direct_transformer", "joint"),
    ("residual_transformer", "joint"),
    ("residual_transformer", "market"),
)
COMPARISONS = (
    ("residual_vs_factor_median", "factor_train_median", "joint", "residual_transformer", "joint"),
    ("direct_vs_factor_median", "factor_train_median", "joint", "direct_transformer", "joint"),
    ("residual_vs_direct", "direct_transformer", "joint", "residual_transformer", "joint"),
    ("explicit_alpha_for_residual", "residual_transformer", "market", "residual_transformer", "joint"),
)


def inner_fold(data, outer, config, days=INNER_DATES):
    samples = data.samples
    dates = np.unique(samples.day[outer.train])
    if days < 1 or len(dates) <= days:
        raise ValueError(f"{outer.name}: insufficient dates for inner selection")
    start_day = dates[-days]
    start = str(data.dates[start_day])
    eligible = _eligible_before(data, start, config["data"]["decision_hour"], config["split"]["gap_days"])
    train = np.intersect1d(outer.train, eligible, assume_unique=True)
    validation = outer.train[samples.day[outer.train] >= start_day]
    if not len(train) or not len(validation):
        raise ValueError(f"{outer.name}: empty inner training or selection interval")
    return Fold(start, train, {"seen": validation})


def history_offsets(data, fold):
    samples = data.samples
    return factor_medians(samples.target[fold.train], samples.factor[fold.train], len(data.candidates))


def _selection(data, outer, config):
    inner = inner_fold(data, outer, config)
    return {
        "outer": outer.name,
        "inner": _inventory([inner], data)[0],
        "outer_training_rows": len(outer.train),
        "latest_inner_train_label_available": str(data.samples.label_available[inner.train].max()),
        "latest_outer_train_label_available": str(data.samples.label_available[outer.train].max()),
    }, inner


def _check_parent(data, source_manifest, folds, parent):
    for key in ("source", "calendar", "factor_inventory_sha256", "labels"):
        if data.manifest[key] != source_manifest[key]:
            raise ValueError(f"Dataset differs from the saved numeric run at {key}")
    if _inventory(folds, data) != parent["folds"]:
        raise ValueError("Fold inventory differs from the saved numeric study")


def _comparisons(rows, settings):
    return [item for item in evaluate_predictions(rows, comparisons=COMPARISONS, **settings)["comparisons"]
            if item["scope"] == "seen"]


def run(parent, source_manifest, output, cache):
    import torch
    from .rankic_fit import fit

    if parent["phase"] != "validation" or parent["config"]["data"]["data_csv"] is not None:
        raise ValueError("Expected a completed public-data validation study as the parent")
    if not torch.cuda.is_available():
        raise RuntimeError("The residual model study requires a Colab CUDA runtime")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    config = parent["config"]
    output.mkdir(parents=True, exist_ok=True)
    data = _market(config, cache, "validation")
    folds = make_folds(data, config, "validation")
    _check_parent(data, source_manifest, folds, parent)
    _write_json(output / "data_manifest.json", data.manifest)
    splits = [_selection(data, fold, config) for fold in folds]
    recipe = {
        "phase": "validation",
        "claim_scope": "exploratory reused calendar, outer dates excluded from epoch selection",
        "parent_code_sha256": parent["code_sha256"],
        "code_sha256": _code_revision(),
        "environment": _environment(device),
        "config": config,
        "methods": [list(method) for method in METHODS],
        "inner_selection_max_dates": INNER_DATES,
        "epoch_selection": "Minimize date-balanced MAE on the inner selection dates. Refit from the same seed on all mature outer-training samples for the selected epoch count.",
        "residual_calibration": "Subtract the training label median by factor in the target. At inference subtract the training prediction median from the modeled adjustment and add the same factor's training label median.",
        "folds": [selection for selection, _ in splits],
    }
    identity = _digest(recipe)
    _write_json(output / "experiment.json", recipe)
    rows = []
    expected, completed = [], []
    gpu_start = time.perf_counter()
    limit = config["training"]["gpu_hours"] * 3600

    def check_budget():
        if time.perf_counter() - gpu_start >= limit:
            raise RuntimeError("Residual study reached its GPU budget")

    for outer, (selection, inner) in zip(folds, splits, strict=True):
        inner_inputs, outer_inputs = FoldInputs(data, inner), FoldInputs(data, outer)
        inner_offsets, outer_offsets = history_offsets(data, inner), history_offsets(data, outer)
        test_rows = outer.evaluate["seen"]
        constant = outer_offsets[data.samples.factor[test_rows]]
        if not np.isfinite(constant).all():
            raise ValueError(f"{outer.name}: a factor median is undefined")
        for seed in config["seeds"]:
            rows.extend(_prediction_records(data, outer, ("factor_train_median", "joint"), seed, {"seen": constant}))
        print(f"[qwen-residual] Outer {outer.name}, select from {inner.name}: "
              f"{len(inner.train)} inner train, {len(inner.evaluate['seen'])} inner selection, "
              f"{len(outer.train)} refit, {len(test_rows)} outer validation", flush=True)
        for model, view in METHODS:
            for seed in config["seeds"]:
                name = f"{outer.name}/{model}-{view}-{seed}"
                expected.append(name)
                directory = output / "runs" / name
                directory.mkdir(parents=True, exist_ok=True)
                artifact = directory / "result.json"
                if artifact.exists():
                    result = _read_json(artifact)
                    if result["experiment_sha256"] != identity:
                        raise ValueError(f"Existing run belongs to another experiment: {artifact}")
                    rows.extend(result["predictions"])
                    completed.append(name)
                    print(f"[qwen-residual] Reused {name}", flush=True)
                    continue
                check_budget()
                print(f"[qwen-residual] Selecting epochs {name}", flush=True)
                residual = model == "residual_transformer"
                model_method = ("numeric_transformer", view)
                run_config = deepcopy(config)
                run_config["training"]["save_checkpoints"] = False
                _, inner_details = fit(model_method, inner_inputs, inner, run_config, seed, device,
                                       "validation", directory, check_budget,
                                       factor_offsets=inner_offsets if residual else None)
                run_config["training"]["holdout_epochs"] = inner_details["selected_epoch"]
                run_config["training"]["save_checkpoints"] = config["training"]["save_checkpoints"]
                print(f"[qwen-residual] Refitting {name} for {inner_details['selected_epoch']} epochs", flush=True)
                predictions, details = fit(model_method, outer_inputs, outer, run_config, seed, device,
                                           "refit", directory, check_budget,
                                           factor_offsets=outer_offsets if residual else None)
                outer_rows = _prediction_records(data, outer, (model, view), seed, predictions)
                _write_json(artifact, {"experiment_sha256": identity, "split": selection, "inner_fit": inner_details,
                                       "outer_fit": details, "predictions": outer_rows})
                rows.extend(outer_rows)
                completed.append(name)
                print(f"[qwen-residual] Saved {name}", flush=True)
        torch.cuda.empty_cache()
    settings = config["inference"]
    report = evaluate_predictions(rows, comparisons=COMPARISONS, **settings)
    report["comparisons"] = [item for item in report["comparisons"] if item["scope"] == "seen"]
    report["by_fold"] = {fold.name: _comparisons((row for row in rows if row["fold"] == fold.name), settings)
                         for fold in folds}
    report.update(status="complete", phase="validation", claim_scope=recipe["claim_scope"],
                  expected_runs=expected, completed_runs=completed, experiment_sha256=identity,
                  gpu_elapsed_hours=(time.perf_counter() - gpu_start) / 3600)
    _write_csv(output / "predictions.csv", PREDICTION_FIELDS, rows)
    _write_json(output / "report.json", report)
    print(f"[qwen-residual] Complete: {len(completed)}/{len(expected)} refits and {len(rows)} predictions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.parent), _read_json(args.manifest), args.output, args.cache)


if __name__ == "__main__":
    main()
