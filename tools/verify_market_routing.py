"""Independently replay routing and unseen-offset labels, metrics, and acceptance gates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from verify_market_readout import FEATURES, _labels, _open_predictions, _prepare_rotation, verify

QUESTIONS = ("rotation", "breadth", "dispersion")


def verify_routing(results, prices, *, parent=None):
    with (results / "report.json").open(encoding="utf-8") as stream:
        report = json.load(stream)
    parent = parent if parent is not None else results.parent / report["parent"]
    with (parent / "report.json").open(encoding="utf-8") as stream:
        protocol = json.load(stream)["config"]
    data, coverage = _prepare_rotation(protocol, prices, cached_only=True)
    day_index = {str(day): i for i, day in enumerate(data.dates)}
    returns = data.market[:, :, FEATURES.index("r1")]
    visible = data.observed[:, :, FEATURES.index("r1")] & np.isfinite(returns)

    def totals(date):
        end = day_index[date] + 1
        available = visible[end - 10:end].all(axis=0)
        recent = visible[end - 5:end].all(axis=0)
        old, new = returns[end - 10:end, available].reshape(2, 5, -1).sum(axis=1, dtype=np.float64)
        recent_returns = returns[end - 5:end, recent].sum(axis=0, dtype=np.float64)
        return old, new, recent_returns, available[recent]

    natural = {}
    with _open_predictions(results, "predictions.csv") as stream:
        for row in csv.DictReader(stream):
            if row["permutation"] == "-1":
                natural[row["fold"], row["date"], row["question"]] = row
    expected_offsets = {}
    membership_disagreement = 0
    tolerance = report["config"]["shift_null_tolerance"]
    for fold, dates in coverage["folds"].items():
        training = [totals(d)[1] for d in dates[report["config"]["train_date_split"]]]
        scale = float(np.median(np.abs(np.concatenate(training))))
        if scale != report["folds"][fold]["total_shift_scale"]:
            raise ValueError(f"Independent offset amplitude mismatch at {fold}")
        for day in dates["evaluation_dates"]:
            old, new, recent, members = totals(day)
            membership_disagreement += int((~members).any())
            for direction in (-1, 1):
                delta = direction * scale
                moved = new + delta
                recent_moved = recent.copy()
                recent_moved[members] += delta
                target = _labels(old, moved)
                baseline = _labels(old, new)
                if not np.allclose([target[0], target[2]], [baseline[0], baseline[2]], rtol=0, atol=tolerance):
                    raise ValueError(f"Offset changed an invariant label at {fold}/{day}")
                analytic_recent = [None, np.count_nonzero(recent_moved > 0) / len(recent_moved), np.std(recent_moved)]
                for q, name in enumerate(QUESTIONS):
                    expected_offsets[fold, day, name, direction] = target[q], analytic_recent[q], delta, len(new)

    grouped = defaultdict(list)
    seen = set()
    maximum = 0.0
    with _open_predictions(results, "shift_predictions.csv") as stream:
        for row in csv.DictReader(stream):
            key = row["fold"], row["date"], row["question"], int(row["direction"])
            target, recent_analytic, shift, n_assets = expected_offsets[key]
            error = abs(float(row["target"]) - target)
            maximum = max(error, maximum)
            if key in seen or not error <= tolerance or int(row["assets"]) != n_assets or float(row["total_shift"]) != shift:
                raise ValueError(f"Offset row mismatch at {key}, label error {error}")
            seen.add(key)
            if recent_analytic is not None and abs(float(row["analytic_recent"]) - recent_analytic) > tolerance:
                raise ValueError(f"Recent-only analytic answer mismatch at {key}")
            original = natural[key[:3]]
            delta = target - float(original["target"])
            for arm in report["question_arms"][key[2]]:
                prediction = float(row[arm])
                motion = prediction - float(original[arm])
                grouped[key[2], arm, str(key[3])].append((delta, motion, abs(prediction - target)))
    if seen != expected_offsets.keys():
        raise ValueError("Offset predictions are incomplete")
    for (q, arm, direction), group in grouped.items():
        delta, motion, error = np.asarray(group).T
        active = np.abs(delta) > tolerance
        expected = {
            "n_active": np.count_nonzero(active), "target_mean_delta": np.mean(delta),
            "prediction_mean_delta": np.mean(motion), "counterfactual_mae": np.mean(error),
            "prediction_abs_change": np.mean(np.abs(motion)), "delta_mae": np.mean(np.abs(delta - motion)),
            "active_direction_accuracy": np.mean(np.sign(motion[active]) == np.sign(delta[active])) if active.any() else None,
            "null_target_drift": np.mean(np.abs(motion[~active])) if (~active).any() else None,
        }
        recorded = report["unseen_shift"][q][arm][direction]
        for field, value in expected.items():
            actual = recorded[field]
            if (value is None) != (actual is None) or value is not None and not np.isclose(value, actual, atol=tolerance, rtol=0):
                raise ValueError(f"Offset summary differs for {q}/{arm}/{direction}/{field}")

    replay = verify(results, prices, parent=parent)
    thresholds = report["config"]["selectivity_gates"]
    endpoints = {}
    for q, metrics in replay["metrics"].items():
        base, selected = metrics["free"], metrics["routed"]
        endpoints[q + "_natural"] = selected["natural_mae"] <= thresholds["max_natural_mae_ratio"] * base["natural_mae"]
        if q == "rotation":
            endpoints["rotation_slope"] = selected["tracking_slope"] >= thresholds["min_rotation_slope_ratio"] * base["tracking_slope"]
        else:
            endpoints[q + "_shift"] = selected["prediction_abs_change"] <= thresholds["max_shift_ratio"] * base["prediction_abs_change"]
    if {"overall": all(endpoints.values()), "endpoints": endpoints} != report["route_gate"]:
        raise ValueError("Independent routing gate does not match")
    files = {}
    for filename in ("predictions.csv", "shift_predictions.csv"):
        with _open_predictions(results, filename, binary=True) as stream:
            files[filename] = file_digest(stream, "sha256").hexdigest()
    for filename in ("report.json", "experiment.json"):
        with (results / filename).open("rb") as stream:
            files[filename] = file_digest(stream, "sha256").hexdigest()
    return {**replay, "shift_rows": len(seen), "shift_max_independent_label_error": maximum,
            "recent_eligibility_differs_on_dates": membership_disagreement, "route_gate": report["route_gate"],
            "artifact_sha256": files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_routing(args.results, args.prices, parent=args.parent), indent=2))
