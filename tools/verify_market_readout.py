"""Recompute real-market targets and readout metrics from the price cache and saved rows."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from datetime import date
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen-alpha-starter"))

from qwen_alpha.market import FEATURES
from qwen_alpha.research_market_rotation import _prepare_rotation


def _open_predictions(results: Path, name: str, *, binary: bool = False):
    path = results / name
    options = {} if binary else {"newline": "", "encoding": "utf-8"}
    if path.is_file():
        return path.open("rb" if binary else "rt", **options)
    return gzip.open(path.with_suffix(path.suffix + ".gz"), "rb" if binary else "rt", **options)


def _labels(before, after):
    a, b = rankdata(before), rankdata(after)
    r = np.corrcoef(a, b)[0, 1]
    return r, np.count_nonzero(after > 0) / len(after), np.std(after, ddof=0)


def _resampled_dates(keys, inference):
    groups = []
    previous = None
    for i, (fold, day, *_) in enumerate(keys):
        ordinal = date.fromisoformat(day).toordinal()
        if previous != (fold, ordinal - 1):
            groups.append([])
        groups[-1].append(i)
        previous = fold, ordinal
    length = inference["block_length"]
    reps = inference["replicates"]
    if (reps < 2 or any(len(group) <= length for group in groups)
            or sum(len(group) // length for group in groups) < inference["min_blocks"]):
        return None
    rng = np.random.default_rng(inference["seed"])
    sampled = []
    for group in groups:
        blocks, tail = divmod(len(group), length)
        starts = rng.integers(len(group) - length + 1, size=(reps, blocks))
        sampled.append((group[0] + starts[..., None] + np.arange(length)).reshape(reps, -1))
        if tail:
            starts = rng.integers(len(group) - length + 1, size=reps)
            sampled.append(group[0] + starts[:, None] + np.arange(tail))
    return np.concatenate(sampled, axis=1)


def _check_interval(values, recorded):
    interval = None if values is None else np.quantile(values, [0.025, 0.975])
    if ((interval is None) != (recorded is None)
            or interval is not None and not np.allclose(interval, recorded, atol=1e-12, rtol=0)):
        raise ValueError(f"Independent confidence interval mismatch: {interval}, {recorded}")


def verify(results: Path, prices: Path, *, parent: Path | None = None) -> dict:
    report = json.loads((results / "report.json").read_text())
    parent = parent if parent is not None else results.parent / report["parent"]
    protocol = json.loads((parent / "report.json").read_text())["config"]
    data, coverage = _prepare_rotation(protocol, prices, cached_only=True)
    r1 = FEATURES.index("r1")
    day_index = {str(d): i for i, d in enumerate(data.dates)}
    permutation_count = protocol["intervention"]["permutations_per_date"]
    seed = protocol["intervention"]["seed"]
    questions = ("rotation", "breadth", "dispersion")
    expected = {}
    for fold, info in coverage["folds"].items():
        for day in info["evaluation_dates"][:report["config"].get("max_eval_dates")]:
            i = day_index[day]
            values = data.market[i - 9:i + 1, :, r1]
            mask = data.observed[i - 9:i + 1, :, r1] & np.isfinite(values)
            eligible = np.flatnonzero(np.logical_and.reduce(mask, axis=0))
            before, after = values[:, eligible].reshape(2, 5, -1).sum(axis=1, dtype=np.float64)
            labels = [_labels(before, after)]
            rng = np.random.default_rng([seed, date.fromisoformat(day).toordinal()])
            for _ in range(permutation_count):
                source = np.searchsorted(eligible, rng.permutation(eligible))
                labels.append(_labels(before[source], after))
            for p, targets in enumerate(labels, start=-1):
                for q, y in zip(questions, targets, strict=True):
                    expected[fold, day, p, q] = float(y), len(eligible)

    actual = {}
    predictions = defaultdict(dict)
    medians = {}
    max_error = 0.0
    with _open_predictions(results, "predictions.csv") as stream:
        for row in csv.DictReader(stream):
            key = row["fold"], row["date"], int(row["permutation"]), row["question"]
            target, assets = expected[key]
            error = abs(float(row["target"]) - target)
            if key in actual or not error <= 1e-12 or int(row["assets"]) != assets:
                raise ValueError(f"Label or coverage mismatch at {key}: {error}")
            actual[key] = target
            medians[key] = float(row["median"])
            max_error = max(max_error, error)
            for arm in report["arms"]:
                enabled = report.get("question_arms", {}).get(row["question"], report["arms"])
                if arm in enabled:
                    predictions[arm][key] = float(row[arm])
                elif row[arm]:
                    raise ValueError(f"Unexpected unavailable prediction for {arm} at {key}")
    if actual.keys() != expected.keys():
        raise ValueError("Incomplete evaluation coverage")
    tables = {}
    for q in questions:
        q_rows = sorted(key for key in actual if key[-1] == q and key[2] == -1)
        keys = [[(fold, day, p, q) for p in range(permutation_count)]
                for fold, day, _, _ in q_rows]
        y = np.array([actual[k] for k in q_rows])
        y_perm = np.array([[actual[k] for k in rows] for rows in keys])
        date_draws = _resampled_dates(q_rows, protocol["inference"])
        baseline_losses = np.abs(y - np.array([medians[key] for key in q_rows]))
        tables[q] = {}
        for arm, pred in predictions.items():
            if q_rows[0] not in pred:
                continue
            pn = np.array([pred[k] for k in q_rows])
            pp = np.array([[pred[k] for k in rows] for rows in keys])
            natural_mae = float(np.abs(y - pn).mean())
            permutation_mae = float(np.abs(y_perm - pp).mean())
            shift = float(np.abs(pp - pn[:, None]).mean())
            metrics = report["metrics"][q][arm]
            natural_stats = metrics["natural_vs_median"]["pooled"]
            natural = natural_stats["model_mae"]
            natural_losses = np.abs(y - pn)
            if date_draws is None:
                _check_interval(None, natural_stats["ci"])
            else:
                boot_baseline = baseline_losses[date_draws].mean(axis=1)
                delta = boot_baseline - natural_losses[date_draws].mean(axis=1)
                _check_interval(delta, natural_stats["absolute_ci"])
                _check_interval(delta / boot_baseline, natural_stats["ci"])
            perm = metrics["intervention"]["pooled"]
            if not np.isclose(natural_mae, natural, atol=1e-12, rtol=0):
                raise ValueError(f"Natural MAE mismatch for {q}/{arm}")
            if q == "rotation":
                cy = y_perm - y_perm.mean(axis=1, keepdims=True)
                cp = pp - pp.mean(axis=1, keepdims=True)
                slope = float(np.sum(cy * cp) / np.sum(cy * cy))
                check = [(slope, perm["tracking_slope"]), (permutation_mae, perm["model_mae"])]
                slope_draws = None
                if date_draws is not None:
                    cov = (cy * cp).mean(axis=1)
                    var = (cy**2).mean(axis=1)
                    slope_draws = cov[date_draws].sum(axis=1) / var[date_draws].sum(axis=1)
                _check_interval(slope_draws, perm["tracking_slope_ci"])
            else:
                slope = None
                check = [(shift, perm["prediction_shift_mae"]), (permutation_mae, perm["permutation_mae"])]
                if date_draws is not None:
                    per_date_shift = np.abs(pp - pn[:, None]).mean(axis=1)
                    _check_interval(per_date_shift[date_draws].mean(axis=1), perm["prediction_shift_ci"])
                if not np.all(y_perm == y[:, None]):
                    raise ValueError(f"An earlier-patch permutation changed the {q} target")
            if not all(np.isclose(x, z, atol=1e-12, rtol=0) for x, z in check):
                raise ValueError(f"Intervention metric mismatch for {q}/{arm}")
            tables[q][arm] = {"natural_mae": natural_mae, "permutation_mae": permutation_mae,
                              "prediction_abs_change": shift, "tracking_slope": slope}
    return {"status": "pass", "rows": len(actual), "max_independent_label_error": max_error,
            "paired_block_intervals_recomputed": date_draws is not None, "metrics": tables}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.results, args.prices), indent=2))
