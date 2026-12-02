"""Independently replay the market centering labels, stress responses, and seed gates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from verify_market_readout import FEATURES, _labels, _open_predictions, _prepare_rotation, verify

QUESTIONS = ("rotation", "breadth", "dispersion")


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _stress_targets(result, protocol, prices):
    spec = result["config"]
    data, audit = _prepare_rotation(protocol, prices, cached_only=True)
    index = {str(x): j for j, x in enumerate(data.dates)}
    channel = FEATURES.index("r1")
    expected = {}
    maximal_raw_center_error = 0.0
    all_complete = {}

    def window(day):
        end = index[day] + 1
        values = data.market[end - 10:end, :, channel].astype(np.float64)
        observed = data.observed[end - 10:end, :, channel] & np.isfinite(values)
        return values, observed

    for fold, dates in audit["folds"].items():
        train = []
        for day in dates[spec["train_date_split"]]:
            values, seen = window(day)
            train.extend(abs(np.add.reduce(values[5:, seen.all(0)], axis=0)))
        scale = float(np.quantile(train, 0.5))
        meta = result["folds"][fold]
        if scale != meta["shift_scale"]:
            raise ValueError(f"Independent offset scale mismatch at {fold}")
        all_complete[fold] = 0
        for day in dates["evaluation_dates"]:
            values, seen = window(day)
            common = np.logical_and.reduce(seen, axis=0)
            all_complete[fold] += int(common.all())
            opts = spec["missingness"]
            rng = np.random.default_rng([opts["seed"], date.fromisoformat(day).toordinal()])
            old, new = rng.choice(np.flatnonzero(common), 2, replace=False)
            incomplete = seen.copy()
            incomplete[10 + opts["earlier_hidden_day"], old] = False
            incomplete[10 + opts["recent_hidden_day"], new] = False
            for family, multipliers, visibility in (
                ("uneven", spec["evaluation_offsets"], seen),
                ("regression", spec["regression_offsets"], seen),
                ("missing", [0.0, *spec["evaluation_offsets"]], incomplete),
            ):
                eligible = np.logical_and.reduce(visibility, axis=0)
                recent_count = np.count_nonzero(np.logical_and.reduce(visibility[5:], axis=0))
                a = np.add.reduce(values[:5, eligible], axis=0)
                b = np.add.reduce(values[5:, eligible], axis=0)
                base = _labels(a, b)
                for multiplier in multipliers:
                    total = scale * multiplier
                    targets = _labels(a, b + total)
                    if not np.allclose([targets[0], targets[2]], [base[0], base[2]], atol=1e-12, rtol=0):
                        raise ValueError(f"Independent rotation or dispersion invariance failed: {fold}/{day}/{family}")
                    if family == "uneven" and eligible.all():
                        w = spec["offset_daily_weights"]
                        shifted = values[5:] + (total / sum(w)) * np.asarray(w)[:, None]
                        original_centered = values[5:] - np.mean(values[5:], axis=1)[:, None]
                        shifted_centered = shifted - np.mean(shifted, axis=1)[:, None]
                        maximal_raw_center_error = max(maximal_raw_center_error, float(np.max(np.abs(shifted_centered - original_centered))))
                    for question, target in zip(QUESTIONS, targets, strict=True):
                        expected[fold, day, question, family, float(multiplier)] = (target, total, int(eligible.sum()), int(recent_count))
        if all_complete[fold] != meta["fully_observed_dates"] or maximal_raw_center_error > 1e-12:
            raise ValueError("Independent complete-panel or centered-input check failed")
    return expected, maximal_raw_center_error


def _verify_seed(folder, parent, prices, expected, thresholds, tolerance):
    report = _read(folder / "report.json")
    natural = {}
    with _open_predictions(folder, "predictions.csv") as stream:
        for row in csv.DictReader(stream):
            if row["permutation"] == "-1":
                natural[row["fold"], row["date"], row["question"]] = row
    stress = {}
    max_error = 0.0
    with _open_predictions(folder, "stress.csv") as stream:
        for row in csv.DictReader(stream):
            key = row["fold"], row["date"], row["question"], row["family"], float(row["multiplier"])
            truth, total, assets, recent = expected[key]
            error = abs(truth - float(row["target"]))
            max_error = max(max_error, error)
            if key in stress or not error <= tolerance or (
                float(row["total_shift"]), int(row["assets"]), int(row["recent_assets"])
            ) != (total, assets, recent):
                raise ValueError(f"Independent stress row mismatch at {key}")
            stress[key] = row
    if stress.keys() != expected.keys():
        raise ValueError("Stress coverage differs from the independent inventory")

    counts = defaultdict(lambda: np.zeros(7, dtype=np.float64))
    for key, row in stress.items():
        base_key = key[:3]
        question, family, multiplier = key[2:]
        if family == "missing" and multiplier != 0.0:
            previous = stress[(*base_key, "missing", 0.0)]
        else:
            previous = natural[base_key]
            if family == "missing":
                family = "missing_vs_natural"
        true = float(row["target"])
        change = true - float(previous["target"])
        active = abs(change) > tolerance
        for arm in report["arms"]:
            value = float(row[arm])
            motion = value - float(previous[arm])
            counts[family, question, arm] += (
                1, active, abs(value - true), abs(change - motion),
                abs(motion) if not active else 0.0, int(not active),
                int(active and np.sign(change) == np.sign(motion)),
            )
    for (family, q, arm), (n, active, err, delta_err, null_sum, null_n, good) in counts.items():
        stats = {"rows": n, "active": active, "counterfactual_mae": err / n, "delta_mae": delta_err / n,
                 "null_drift": null_sum / null_n if null_n else None, "direction_accuracy": good / active if active else None}
        for key, value in stats.items():
            actual = report["stress"][family][q][arm][key]
            if (value is None) != (actual is None) or value is not None and not np.isclose(value, actual, rtol=0, atol=tolerance):
                raise ValueError(f"Independent stress metric mismatch at {folder}/{family}/{q}/{arm}/{key}")

    metric = verify(folder, prices, parent=parent)["metrics"]
    novel = report["stress"]["uneven"]
    gates = {
        "dispersion_null_drift": novel["dispersion"]["raw"]["null_drift"] > 0 and novel["dispersion"]["centered"]["null_drift"]
        / novel["dispersion"]["raw"]["null_drift"] <= thresholds["max_dispersion_shift_ratio"],
        "dispersion_natural": metric["dispersion"]["centered"]["natural_mae"] / metric["dispersion"]["raw"]["natural_mae"]
        <= thresholds["max_dispersion_natural_mae_ratio"],
        "breadth_direction": novel["breadth"]["raw"]["direction_accuracy"] - novel["breadth"]["centered"]["direction_accuracy"]
        <= thresholds["max_breadth_direction_accuracy_drop"],
        "rotation_slope": metric["rotation"]["raw"]["tracking_slope"] > 0 and metric["rotation"]["centered"]["tracking_slope"]
        / metric["rotation"]["raw"]["tracking_slope"] >= thresholds["min_rotation_slope_ratio"],
    }
    if report["gate"] != {"overall": all(gates.values()), "endpoints": gates}:
        raise ValueError(f"Independent acceptance gate mismatch at {folder}")
    hashes = {}
    for file in ("predictions.csv", "stress.csv"):
        with _open_predictions(folder, file, binary=True) as stream:
            hashes[file] = file_digest(stream, "sha256").hexdigest()
    return {"stress_rows": len(stress), "max_stress_label_error": max_error,
            "dates_with_different_recent_and_common_sets": len({
                (r["fold"], r["date"]) for r in stress.values() if int(r["assets"]) != int(r["recent_assets"])
            }), "gate": report["gate"], "prediction_sha256": hashes}


def verify_centering(results, parent, prices):
    report = _read(results / "report.json")
    spec = report["config"]
    protocol = _read(parent / "report.json")["config"]
    expected, raw_error = _stress_targets(report, protocol, prices)
    seeds = {str(seed): _verify_seed(results / f"seed-{seed}", parent, prices, expected,
                                     spec["selectivity_gates"], spec["shift_null_tolerance"])
             for seed in spec["seeds"]}
    if report["all_seed_gate"] != all(x["gate"]["overall"] for x in seeds.values()):
        raise ValueError("Independent aggregate gate mismatch")
    return {"status": "pass", "max_independent_centered_input_error": raw_error, "seeds": seeds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "parent", "prices"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_centering(args.results, args.parent, args.prices), indent=2))
