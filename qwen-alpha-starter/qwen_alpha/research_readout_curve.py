"""Compare as-of Spearman readouts across nested training-date budgets."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import time

import numpy as np

from .market import FEATURES, MarketData, MarketSamples
from .rankic import PREDICTION_FIELDS, _digest, _environment, _market, _prediction_records, _read_json, _write_json
from .rankic_data import Fold, FoldInputs, make_folds
from .research_diagnostics import _DEVELOPMENT_END, _asof_rankic, _evaluate_control, _experiment, _oracle, _publish


_FIELDS = (*PREDICTION_FIELDS, "train_dates")
_FACTOR = "momentum_5"
_SEED = 11
_BASELINE = "train_median"
_ORACLE = "analytic_spearman"
_SECTION = "cross_section_ridge"
_NUMERIC = "numeric_transformer"
_PUBLIC_NUMERIC = "numeric_transformer_public_alphas"
_ARMS = {
    "numeric": (_NUMERIC, _SECTION, _PUBLIC_NUMERIC),
    "qwen": (_NUMERIC, "random_qwen", "pretrained_qwen"),
}
_SECTION_FEATURES = ("pearson_r1", "pearson_r1_clipped_1sd", "pearson_r1_tanh_zscore")


def _label_panel(data: MarketData, start: str, minimum_assets: int) -> MarketData:
    factor = next(index for index, item in enumerate(data.candidates) if item.name == _FACTOR)
    r1 = FEATURES.index("r1")
    days, labels, counts = [], [], []
    for day in np.flatnonzero(data.dates >= np.datetime64(start)):
        label = _asof_rankic(data.alpha[day, :, factor], data.alpha_observed[day, :, factor],
                             data.market[day, :, r1], data.observed[day, :, r1], minimum_assets)
        if label is not None:
            days.append(day)
            labels.append(label[0])
            counts.append(label[1])
    if not days:
        raise ValueError("No eligible as-of labels for the frozen factor")
    dates = np.asarray(days, dtype=np.int64)
    available = data.decision_time[dates]
    samples = MarketSamples(day=dates, factor=np.full(len(dates), factor, dtype=np.int64),
                            target=np.asarray(labels, dtype=np.float32), asset_count=np.asarray(counts, dtype=np.int64),
                            label_end=available, label_available=available)
    manifest = {**data.manifest, "market_manifest_sha256": _digest(data.manifest), "labels": {
        "formula": "Spearman(alpha[t], r1[t])", "factor": _FACTOR, "minimum_assets": minimum_assets,
        "eligibility": "Both channels observed and finite, with nonconstant ranks on the same assets.",
        "maturity": "At the daily decision time. No price or market outcome after that decision contributes.",
        "valid_samples": len(dates), "omitted_dates": int(np.count_nonzero(data.dates >= np.datetime64(start))) - len(dates),
    }}
    return replace(data, samples=samples, manifest=manifest)


def _budget_fold(fold: Fold, days: int) -> Fold:
    if len(fold.train) < days:
        raise ValueError(f"{fold.name} requires {days} eligible training dates")
    train = fold.train[-days:]
    return Fold(fold.name, train, {"in_sample": train, "forward": fold.evaluate["seen"]})


def _section_statistics(alpha, alpha_observed, returns, return_observed) -> np.ndarray:
    valid = alpha_observed & return_observed & np.isfinite(alpha) & np.isfinite(returns)
    a = alpha[valid].astype(np.float64)
    r = returns[valid].astype(np.float64)
    a -= a.mean()
    r -= r.mean()
    r /= r.std()
    variants = np.stack((r, np.clip(r, -1.0, 1.0), np.tanh(r)))
    variants -= variants.mean(axis=1, keepdims=True)
    return (variants @ a) / (np.linalg.norm(variants, axis=1) * np.linalg.norm(a))


def _section_matrix(data: MarketData) -> np.ndarray:
    r1 = FEATURES.index("r1")
    return np.stack([_section_statistics(data.alpha[day, :, factor], data.alpha_observed[day, :, factor],
                                         data.market[day, :, r1], data.observed[day, :, r1])
                     for day, factor in zip(data.samples.day, data.samples.factor, strict=True)])


def _fit_section(matrix, targets, fold, penalty):
    start = time.perf_counter()
    features = matrix[fold.train]
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = (features - mean) / scale
    target = targets[fold.train].astype(np.float64)
    intercept = target.mean()
    gram = design.T @ design + penalty * np.eye(len(mean))
    coefficients = np.linalg.solve(gram, design.T @ (target - intercept))
    predictions = {scope: np.clip(intercept + ((matrix[rows] - mean) / scale) @ coefficients, -1.0, 1.0)
                   for scope, rows in fold.evaluate.items()}
    return predictions, {"fit_device": "cpu", "elapsed_seconds": time.perf_counter() - start,
                         "intercept": float(intercept), "coefficients": coefficients.tolist(),
                         "statistics_mean": mean.tolist(), "statistics_std": scale.tolist()}


def _public_panel(data: MarketData) -> MarketData:
    from .research_qlib import LOADER_URL, OPERATORS_URL, qlib_close
    from .research_wq101 import OPERATOR_REFERENCE, SOURCE, worldquant101_close

    if data.close is None:
        raise ValueError("Public price alphas need the frozen reference close panel")
    wq = worldquant101_close(data.close)
    qlib = qlib_close(data.close)
    values = np.stack((*wq.values(), *qlib.values()), axis=-1, dtype=np.float32)
    observed = np.isfinite(values)
    values[~observed] = 0.0
    channels = [*FEATURES, *wq, *qlib]
    features = {**data.manifest["features"], "channels": channels, "public_alphas": {
        "worldquant_101": list(wq), "qlib_alpha158": [name for name in qlib if name.startswith("qlib158_")],
        "qlib_alpha360": [name for name in qlib if name.startswith("qlib360_")],
        "sources": {"worldquant_101": SOURCE, "worldquant_operators": OPERATOR_REFERENCE,
                    "qlib_loader": LOADER_URL, "qlib_operators": OPERATORS_URL},
        "availability": "以各 UTC 日决策时点冻结的 Coin Metrics PriceUSD 日参考价作为 close。缺失或无定义的信号保留掩码。",
        "omitted_input_requirements": "其余公式需要当前面板缺少的开高低价、成交数量、VWAP 或行业分组等字段。",
        "observed_cells_by_channel": dict(zip(channels[len(FEATURES):], observed.sum(axis=(0, 1)).tolist(), strict=True)),
    }}
    return replace(data, manifest={**data.manifest, "features": features},
                   market=np.concatenate((data.market, values), axis=-1),
                   observed=np.concatenate((data.observed, observed), axis=-1))


def _config(spec):
    config = deepcopy(spec["base_config"])
    split, data, training = (config[key] for key in ("split", "data", "training"))
    starts = split["validation_starts"]
    if (len(starts) != 2 or not data["start"] <= spec["label_start"] < starts[0] < starts[1] < split["test_start"] <= _DEVELOPMENT_END
            or data["data_csv"] is not None or data["universe_csv"] is not None):
        raise ValueError("Use two ordered development folds of the pinned Coin Metrics panel")
    budgets = spec["train_dates"]
    batch_size = training["batch_size"]
    updates = spec["optimizer_updates"]
    if (not budgets or budgets != sorted(set(budgets)) or any(days < batch_size or days % batch_size for days in budgets)
            or updates <= 0 or any(updates % (days // batch_size) for days in budgets)):
        raise ValueError("Each budget must support the same number of whole-batch optimizer updates")
    split.update(max_train_dates=budgets[-1], max_eval_dates=spec["evaluation_dates"], gap_days=0)
    data["end"] = split["test_start"]
    config["qwen"]["local_files_only"] = True
    config["seeds"] = [_SEED]
    config["methods"] = [[model, "joint"] for model in _ARMS[spec["arms"]]]
    return config


def run(spec: dict, output: Path, batch: Path) -> None:
    from .rankic_fit import fit
    import torch

    start = time.perf_counter()
    config = _config(spec)
    models = _ARMS[spec["arms"]]
    all_public = spec.get("public_alpha_inputs", False)
    needs_public = all_public or _PUBLIC_NUMERIC in models
    device = torch.device(spec["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The readout curve needs the queued CUDA device")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    deadline = float(os.environ["QWEN_TASK_DEADLINE"])

    def check_budget():
        if time.time() >= deadline:
            raise TimeoutError("The readout curve reached the task time limit")

    minimum_assets = config["data"]["min_assets"]
    data = _market(config, batch / "cache", "validation", include_close=needs_public)
    if _digest(data.manifest["source"]) != spec["source_sha256"]:
        raise ValueError("Coin Metrics source differs from the frozen source digest")
    data = _label_panel(data, spec["label_start"], minimum_assets)
    public_data = _public_panel(data) if needs_public else None
    public_features = tuple(public_data.manifest["features"]["channels"]) if public_data is not None else None
    folds = make_folds(data, config, "validation")
    budgets = spec["train_dates"]
    if any(len(fold.train) != budgets[-1] or len(fold.evaluate["seen"]) != spec["evaluation_dates"] for fold in folds):
        raise ValueError("The frozen training or evaluation coverage is unavailable")
    if _SECTION in models:
        matrix = _section_matrix(data)
    labels = data.samples.target
    dataset = _digest(data.manifest)
    protocol = {"factor": _FACTOR, "dataset_sha256": dataset, "train_dates": budgets,
                "evaluation_dates": spec["evaluation_dates"], "optimizer_updates": spec["optimizer_updates"],
                "section_features": _SECTION_FEATURES, "folds": [fold.name for fold in folds],
                "models": models, "seed": _SEED, "required_mae_gain_fraction": 0.5,
                "public_alpha_inputs": all_public,
                "public_alpha_manifest_sha256": _digest(public_data.manifest) if public_data is not None else None,
                "numeric_gate": spec.get("numeric_gate")}
    report = {"schema_version": 1, "stage": spec["stage"], "phase": "validation", "status": "running",
              "task_id": spec["task_id"], "config": config, "claim_scope": "开发期同期 Spearman 正对照",
              "environment": _environment(device, require_transformers=spec["arms"] == "qwen"),
              "expected_runs": [f"{fold.name}/{days}/{model}" for fold in folds for days in budgets for model in models],
              "completed_runs": [], "scenarios": {}, "runs": {}}
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "data_manifest.json", data.manifest)
    if public_data is not None:
        _write_json(output / "public_alpha_manifest.json", public_data.manifest)
    _experiment(output, report, protocol)
    rows = []

    def record(fold, days, name, predictions):
        rows.extend({**row, "train_dates": days}
                    for row in _prediction_records(data, fold, (name, "joint"), _SEED, predictions))

    for original in folds:
        for days in budgets:
            fold = _budget_fold(original, days)
            scenario = f"{fold.name}/{days}"
            median = float(np.median(labels[fold.train].astype(np.float64)))
            oracle = _oracle(data, fold, minimum_assets)
            record(fold, days, _ORACLE, oracle)
            record(fold, days, _BASELINE, {scope: np.full(len(index), median) for scope, index in fold.evaluate.items()})
            report["scenarios"][scenario] = {
                "train": [str(day) for day in data.dates[data.samples.day[fold.train]]],
                "forward": [str(day) for day in data.dates[data.samples.day[fold.evaluate["forward"]]]],
                "train_median": median, "oracle": _evaluate_control(data, fold, oracle, median),
            }
            if all_public:
                inputs = FoldInputs(public_data, fold, features=public_features)
            else:
                inputs = FoldInputs(data, fold)
            if _PUBLIC_NUMERIC in models:
                public_inputs = FoldInputs(public_data, fold, features=public_features)
            training = config["training"]
            epochs = spec["optimizer_updates"] // (days // training["batch_size"])
            fit_config = {**config, "training": {**training, "holdout_epochs": epochs}}
            for model in models:
                check_budget()
                run_name = f"{scenario}/{model}"
                print(f"[qwen-research] Fit {run_name}", flush=True)
                if model == _SECTION:
                    forecasts, details = _fit_section(matrix, labels, fold, training["ridge_penalty"])
                else:
                    fit_model = _NUMERIC if model == _PUBLIC_NUMERIC else model
                    fit_inputs = public_inputs if model == _PUBLIC_NUMERIC else inputs
                    forecasts, details = fit((fit_model, "joint"), fit_inputs, fold, fit_config, _SEED, device,
                                             "positive_control", output / "runs" / run_name, check_budget,
                                             checkpoint_key=f"readout_curve/{run_name}")
                    details["market_channels"] = len(fit_inputs.normalization["features"])
                    details["normalization_sha256"] = _digest(fit_inputs.normalization)
                    details["optimizer_updates"] = epochs * (days // training["batch_size"])
                record(fold, days, model, forecasts)
                report["runs"][run_name] = {"fit": details, "metrics": _evaluate_control(data, fold, forecasts, median)}
                report["completed_runs"].append(run_name)
                _publish(output, report, _FIELDS, rows)
    report["passing_train_dates"] = {
        model: [days for days in budgets if all(report["runs"][f"{fold.name}/{days}/{model}"]
                                               ["metrics"]["forward"]["passes_50pct_gate"] for fold in folds)]
        for model in models
    }
    report.update(status="complete", elapsed_seconds=time.perf_counter() - start)
    _publish(output, report, _FIELDS, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root)


if __name__ == "__main__":
    main()
