"""Test whether as-of asset pairing improves forward five-day RankIC forecasts."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import time

import numpy as np

from .market import FEATURES, MarketData
from .rankic import (PREDICTION_FIELDS, _digest, _inventory, _market, _prediction_records,
                     _read_json, _write_csv, _write_json)
from .rankic_data import Fold, make_folds
from .reporting import evaluate_predictions
from .research_diagnostics import _DEVELOPMENT_END, _experiment, _publish
from .research_rankic import BASELINE, _top3
from .research_readout_curve import _public_panel
from .residual_study import history_offsets


_MARGINAL = "marginal_ridge"
_PRICE = "price_pair_ridge"
_PUBLIC = "public_pair_ridge"
_SEED = 11
_TRAIN_FIELDS = ("fold", "date", "factor", "target", "assets", "label_end", "label_available")
_COMPARISONS = (
    ("price_pairs_vs_history", BASELINE, _PRICE),
    ("price_pairs_vs_marginals", _MARGINAL, _PRICE),
    ("public_pairs_vs_price_pairs", _PRICE, _PUBLIC),
    ("public_pairs_vs_history", BASELINE, _PUBLIC),
    ("marginals_vs_history", BASELINE, _MARGINAL),
)


def _center(values, observed):
    count = observed.sum(axis=0)
    mean = np.where(observed, values, 0).sum(axis=0, dtype=np.float64) / np.maximum(count, 1)
    return mean, np.where(observed, values - mean, 0), count


def _paired_features(alpha, alpha_observed, values, observed, minimum_assets):
    shared = alpha_observed[:, None] & observed
    _, signal, count = _center(alpha[:, None], shared)
    _, market, _ = _center(values, shared)
    norm = np.linalg.norm(signal, axis=0) * np.linalg.norm(market, axis=0)
    available = (count >= minimum_assets) & (norm > 0)
    coefficient = np.divide(np.einsum("ij,ij->j", signal, market), norm,
                            out=np.zeros_like(norm), where=available)
    return np.column_stack((np.clip(coefficient, -1.0, 1.0), available))


def _feature_matrix(data: MarketData, rows, price_channels, minimum_assets):
    channels = tuple(data.manifest["features"]["channels"])
    public_channels = channels[len(FEATURES):]
    pair_channels = (*price_channels, *public_channels)
    column_indices = [channels.index(name) for name in pair_channels]
    names = ("alpha:std", "alpha:assets", *(
        f"{name}:{stat}" for name in price_channels for stat in ("mean", "std", "assets")
    ))
    price_width = len(price_channels)
    widths = {_MARGINAL: len(names), _PRICE: len(names) + 2 * price_width}
    names += tuple(f"{name}:{stat}" for name in pair_channels for stat in ("pearson", "pair_available"))
    widths[_PUBLIC] = len(names)
    matrix = np.empty((len(rows), len(names)), dtype=np.float64)
    previous_day = None
    for index, row in enumerate(rows):
        day, factor = data.samples.day[row], data.samples.factor[row]
        if day != previous_day:
            values = data.market[day][:, column_indices]
            observed = data.observed[day][:, column_indices] & np.isfinite(values)
            mean, centered, count = _center(values[:, :price_width], observed[:, :price_width])
            std = np.sqrt(np.square(centered).sum(axis=0) / np.maximum(count, 1))
            marginals = np.column_stack((mean, std, count)).ravel()
            previous_day = day
        alpha = data.alpha[day, :, factor]
        alpha_observed = data.alpha_observed[day, :, factor] & np.isfinite(alpha)
        _, centered, count = _center(alpha, alpha_observed)
        matrix[index, :2] = np.sqrt(centered @ centered / max(count, 1)), count
        matrix[index, 2:widths[_MARGINAL]] = marginals
        matrix[index, widths[_MARGINAL]:] = _paired_features(alpha, alpha_observed, values, observed,
                                                            minimum_assets).ravel()
    return matrix, names, widths


def _calibration(train, factors, factor_count):
    centers = np.zeros((factor_count, train.shape[1]), dtype=np.float64)
    for factor in np.unique(factors):
        centers[factor] = train[factors == factor].mean(axis=0)
    train -= centers[factors]
    scale = np.sqrt(np.einsum("ij,ij->j", train, train) / len(train))
    scale[scale < 1e-8] = 1.0
    train /= scale
    return centers, scale


def _fit_fold(data: MarketData, fold: Fold, rows, matrix, widths, penalty):
    samples = data.samples
    evaluate = fold.evaluate["seen"]
    train_factors, eval_factors = samples.factor[fold.train], samples.factor[evaluate]
    offsets = history_offsets(data, fold)
    if not np.isfinite(offsets[eval_factors]).all():
        raise ValueError("Each evaluation factor needs a mature training median")
    train = matrix[np.searchsorted(rows, fold.train)]
    centers, scale = _calibration(train, train_factors, len(offsets))
    forward = (matrix[np.searchsorted(rows, evaluate)] - centers[eval_factors]) / scale
    gram = train.T @ train
    gram[np.diag_indices_from(gram)] += penalty
    rhs = train.T @ (samples.target[fold.train].astype(np.float64) - offsets[train_factors])
    forecasts = {BASELINE: offsets[eval_factors]}
    fits = {}
    for model, width in widths.items():
        began = time.perf_counter()
        coefficients = np.linalg.solve(gram[:width, :width], rhs[:width])
        prediction = offsets[eval_factors] + forward[:, :width] @ coefficients
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f"Nonfinite forecasts for {fold.name}/{model}")
        forecasts[model] = np.clip(prediction, -1.0, 1.0)
        fits[model] = {"coefficients": coefficients.tolist(), "elapsed_seconds": time.perf_counter() - began}
    training_factors = {data.candidates[factor].name: factor for factor in np.unique(train_factors)}
    details = {"factor_medians": {name: float(offsets[factor]) for name, factor in training_factors.items()},
               "feature_centers": {name: centers[factor].tolist() for name, factor in training_factors.items()},
               "feature_scale": scale.tolist(), "models": fits}
    return forecasts, details


def _evaluate(rows, settings):
    requests = [(name, base, "joint", arm, "joint") for name, base, arm in _COMPARISONS]

    def seen(result):
        return [pair for pair in result["comparisons"] if pair["scope"] == "seen"]

    result = evaluate_predictions(rows, comparisons=requests, **settings)
    result["comparisons"] = seen(result)
    by_fold = {}
    top3_by_fold = {}
    for fold in sorted({row["fold"] for row in rows}):
        selected = [row for row in rows if row["fold"] == fold]
        by_fold[fold] = seen(evaluate_predictions(selected, comparisons=requests, **settings))
        top3_by_fold[fold] = _top3(selected, _COMPARISONS, settings)[str(_SEED)]
    top3 = _top3(rows, _COMPARISONS, settings)
    gates = {"mae": {}, "top3": {}}
    for index, (pair, top) in enumerate(zip(result["comparisons"], top3[str(_SEED)], strict=True)):
        mae_gain = (pair["ci"] is not None and pair["ci"][0] > 0 and not pair["fixed_dates"]
                    and pair["equivalent_blocks"] >= settings["min_blocks"]
                    and all((fold[index]["relative_improvement"] or 0) > 0 for fold in by_fold.values()))
        gates["mae"][pair["name"]] = mae_gain and (pair["baseline_model"] != BASELINE
                                                  or pair["status"] == "engineering_support")
        gates["top3"][top["name"]] = (top["inference_supported"] and top["ci"][0] > 0
                                     and all(fold[index]["rankic_improvement"] > 0 for fold in top3_by_fold.values()))
    return {**result, "by_fold": by_fold, "secondary_top3_by_seed": top3,
            "secondary_top3_by_fold": top3_by_fold, "gates": gates}


def run(spec: dict, output: Path, batch: Path) -> None:
    began = time.perf_counter()
    config = spec["config"]
    section, split = config["data"], config["split"]
    if (spec["device"] != "cpu" or section["data_csv"] is not None or section["universe_csv"] is not None
            or not section["end"] == split["test_start"] == _DEVELOPMENT_END):
        raise ValueError("Use the pinned development-only panel on CPU")
    penalty = spec["ridge_penalty"]
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Use a positive finite ridge penalty")
    data = _market(config, batch / "cache/coinmetrics", "validation", include_close=True)
    if _digest(data.manifest) != spec["dataset_sha256"]:
        raise ValueError("Market manifest differs from the frozen future RankIC study")
    folds = make_folds(data, config, "validation")
    inventory = _inventory(folds, data)
    if inventory != spec["folds"]:
        raise ValueError("Mature train and evaluation rows differ from the frozen coverage")
    public = _public_panel(data)
    if len(public.manifest["features"]["channels"]) != len(FEATURES) + 145:
        raise ValueError("Public price Alpha inventory differs from the frozen learning curve")
    rows = np.unique(np.concatenate([indices for fold in folds for indices in (fold.train, fold.evaluate["seen"])]))
    matrix, names, widths = _feature_matrix(public, rows, spec["price_channels"], section["min_assets"])
    protocol = {"claim_scope": "exploratory, reused validation periods", "folds": inventory,
                "dataset_sha256": spec["dataset_sha256"], "public_alpha_manifest_sha256": _digest(public.manifest),
                "parent_experiments": spec["parent_experiments"], "feature_names": names,
                "model_feature_counts": widths, "ridge_penalty": penalty, "seed": _SEED,
                "primary_comparison": _COMPARISONS[0][0]}
    report = {"schema_version": 1, "task_id": spec["task_id"], "stage": spec["stage"], "phase": "validation",
              "claim_scope": protocol["claim_scope"], "status": "running", "config": config,
              "environment": {"device": "cpu", "python": platform.python_version(), "numpy": np.__version__},
              "primary_comparison": protocol["primary_comparison"],
              "expected_runs": [f"{fold.name}/{model}" for fold in folds for model in widths],
              "completed_runs": [],
              "pair_available_rows": {name: int(matrix[:, column].sum()) for column, name in enumerate(names)
                                      if name.endswith(":pair_available")}, "feature_rows": len(rows)}
    output.mkdir(parents=True, exist_ok=True)
    _experiment(output, report, protocol)
    _write_json(output / "data_manifest.json", data.manifest)
    _write_json(output / "public_alpha_manifest.json", public.manifest)
    records, training, details = [], [], {}
    for fold in folds:
        print(f"[qwen-research] Fit {fold.name}: {len(fold.train)} training and {len(fold.evaluate['seen'])} evaluation rows",
              flush=True)
        forecasts, details[fold.name] = _fit_fold(data, fold, rows, matrix, widths, penalty)
        train = Fold(fold.name, fold.train, {"train": fold.train})
        training.extend(_prediction_records(data, train, (BASELINE, "joint"), _SEED,
                                            {"train": data.samples.target[fold.train]}))
        for model, values in forecasts.items():
            records.extend(_prediction_records(data, fold, (model, "joint"), _SEED, {"seen": values}))
        report["completed_runs"].extend(f"{fold.name}/{model}" for model in widths)
        _write_json(output / "fit_details.json", details)
        _write_csv(output / "training_labels.csv", _TRAIN_FIELDS, training)
        _publish(output, report, PREDICTION_FIELDS, records)
    report.update(_evaluate(records, config["inference"]))
    report.update(status="complete", elapsed_seconds=time.perf_counter() - began)
    _write_json(output / "report.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root)


if __name__ == "__main__":
    main()
