"""Recompute development results from archived text without loading models."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median, pstdev
import sys


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/rankic"
MODELS = ("numeric_transformer", "random_qwen", "pretrained_qwen")


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def equal(actual, expected):
    if not isclose(actual, expected, rel_tol=2e-7, abs_tol=1e-10):
        raise ValueError(f"Recomputed value {actual!r} disagrees with archived value {expected!r}")


def experiment(folder):
    recipe = read_json(folder / "experiment.json")
    report = read_json(folder / "report.json")
    encoded = json.dumps(recipe, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    if sha256(encoded).hexdigest() != report["experiment_sha256"]:
        raise ValueError(f"Experiment digest mismatch in {folder.name}")
    return recipe, report


def verify_receipt(folder):
    receipt = read_json(folder / "receipt.json")
    entries = receipt.get("files", [])
    files = {entry["name"]: entry for entry in entries}
    if (len(files) != len(entries) or files and files["spec.json"]["sha256"] != receipt["spec_sha256"]
            or not files and receipt["status"] != "out_of_budget"):
        raise ValueError(f"Invalid receipt for {folder.name}")
    for name, entry in files.items():
        data = (folder / name).read_bytes()
        if len(data) != entry["bytes"] or sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Receipt checksum mismatch for {folder.name}/{name}")
    checkpoints = read_json(folder / "checkpoint_manifest.json") if "checkpoint_manifest.json" in files else []
    if len(checkpoints) != receipt.get("checkpoint_count", 0):
        raise ValueError(f"Checkpoint manifest count differs from the receipt for {folder.name}")
    return {"status": receipt["status"], "text_files": len(files), "checkpoints": len(checkpoints),
            "wall_seconds": receipt["finished"] - receipt["started"]}


def archive_quick():
    results = {}
    rows = [row for row in read_rows(ARCHIVE / "quick/validation/predictions.csv") if row["view"] == "joint"]
    for method in MODELS:
        predictions = defaultdict(list)
        per_day = defaultdict(list)
        losses = defaultdict(list)
        for row in rows:
            if row["model"] != method:
                continue
            prediction = float(row["prediction"])
            predictions[row["factor"]].append(prediction)
            per_day[row["date"]].append((prediction, row["factor"]))
            losses[row["date"]].append(abs(prediction - float(row["target"])))
        flat = [value for values in predictions.values() for value in values]
        mean = fmean(flat)
        between = sum(len(values) * (fmean(values) - mean) ** 2 for values in predictions.values())
        total = sum((value - mean) ** 2 for value in flat)
        orderings = {tuple(factor for _, factor in sorted(candidates, key=lambda row: (-row[0], row[1])))
                     for candidates in per_day.values()}
        results[method] = {"dates": len(per_day), "between_factor_variance_share": between / total,
                           "distinct_factor_orders": len(orderings), "date_equal_mae": fmean(map(fmean, losses.values()))}
    return results


def panel_swap(folder):
    _, report = experiment(folder)
    groups = defaultdict(dict)
    for row in read_rows(folder / "predictions.csv"):
        key = row["model"], row["factor"], row["date"]
        variant = row["variant"]
        if variant in groups[key]:
            raise ValueError(f"Duplicate replay {key} {variant}")
        groups[key][variant] = row
    results = {}
    for model, run in report["runs"].items():
        by_factor = defaultdict(list)
        for (owner, factor, date), variants in groups.items():
            if owner != model:
                continue
            if set(variants) != {"real", "date_swap", "masks_off"}:
                raise ValueError("Incomplete matched intervention rows")
            real, swap, masked = (variants[name] for name in ("real", "date_swap", "masks_off"))
            if real["input_date"] != date or masked["input_date"] != date or swap["input_date"] == date:
                raise ValueError("Expected a different date only in the paired input swap")
            donor = groups[model, factor, swap["input_date"]]["real"]
            if donor["factor"] != real["factor"] or any(row["target"] != real["target"] for row in variants.values()):
                raise ValueError("Factor or label mismatched in a panel swap")
            by_factor[factor].append((real, swap, masked))
        replay_error, raw_values = [], []
        result = {}
        for factor, pairs in by_factor.items():
            raw = [float(real["raw_prediction"]) for real, _, _ in pairs]
            swaps = [abs(float(row["raw_prediction"]) - value) for (_, row, _), value in zip(pairs, raw, strict=True)]
            masked = [abs(float(row["raw_prediction"]) - value) for (_, _, row), value in zip(pairs, raw, strict=True)]
            latent = [float(row["latent_rms_difference"]) for _, row, _ in pairs]
            recorded = run["factors"][factor]["variants"]
            equal(pstdev(raw), recorded["real"]["raw_temporal_sd"])
            equal(fmean(swaps), recorded["date_swap"]["raw_mae_to_real"])
            equal(fmean(masked), recorded["masks_off"]["raw_mae_to_real"])
            equal(fmean(latent), recorded["date_swap"]["mean_latent_rms_difference"])
            result[factor] = {"dates": len(pairs), "temporal_sd": pstdev(raw), "swap_mae": fmean(swaps),
                              "masks_off_mae": fmean(masked), "swap_latent_rms": fmean(latent)}
            for panel in pairs:
                real = panel[0]
                replay_error.append(abs(float(real["prediction"]) - float(real["archived_prediction"])))
                raw_values.extend(float(row["raw_prediction"]) for row in panel)
        equal(fmean(replay_error), run["replay"]["mean_absolute_error"])
        equal(max(replay_error), run["replay"]["max_absolute_error"])
        if not all(isfinite(value) for value in raw_values):
            raise ValueError("Nonfinite diagnostic output")
        results[model] = {"factors": result, "replay_mae": fmean(replay_error),
                          "replay_max_error": max(replay_error), "raw_range": [min(raw_values), max(raw_values)],
                          "clipped_share": fmean(not -1 <= value <= 1 for value in raw_values),
                          "optimizer_step_performed": run["diagnostic_optimizer_step"] is not None}
    return results


def readout(folder):
    _, report = experiment(folder)
    errors, labels = defaultdict(list), {}
    for row in read_rows(folder / "predictions.csv"):
        scope, key = row["scope"], (row["scope"], row["date"], row["factor"])
        target = float(row["target"])
        if labels.setdefault(key, target) != target:
            raise ValueError("Different analytical labels in a paired row")
        errors[row["model"], scope].append(abs(float(row["prediction"]) - target))
    fitted_median = median([value for (scope, _, _), value in labels.items() if scope == "in_sample"])
    equal(fitted_median, report.get("train_label_median", report.get("scenario", {}).get("train_median")))
    by_model = {}
    methods = {method for method, _ in errors}
    for method in sorted(methods):
        scopes = {}
        for scope in ("in_sample", "forward"):
            values = errors[method, scope]
            if len(values) != 16:
                raise ValueError("The analytical readout expects 16 paired dates per scope")
            mae = fmean(values)
            base = fmean(errors["train_median", scope])
            if method == "analytic_spearman":
                equal(mae, report["algorithmic_baseline"][scope]["mae"])
                equal(base, report["algorithmic_baseline"][scope]["train_median_mae"])
            elif method != "train_median":
                equal(mae, report["runs"][method]["readouts"][scope]["mae"])
            scopes[scope] = {"mae": mae, "median_mae": base, "relative_gain": 1 - mae / base if base else None}
        by_model[method] = scopes
    return by_model


def redundancy(folder):
    _, report = experiment(folder)
    rows = list(read_rows(folder / "signal_pairs.csv"))
    minimum = report["close_duplicate_threshold"]["matched_dates"]
    threshold = report["close_duplicate_threshold"]["mean_absolute_spearman"]
    results = {}
    for fold, recorded in report["folds"].items():
        marked = []
        for row in rows:
            if row["fold"] != fold:
                continue
            duplicate = int(row["matched_dates"]) >= minimum and float(row["mean_absolute_spearman"]) >= threshold
            if duplicate != (row["close_duplicate"] == "True"):
                raise ValueError("Candidate pair audit flag differs from the frozen rule")
            if duplicate:
                marked.append((row["left"], row["right"], float(row["mean_absolute_spearman"])))
        expected = {(row["left"], row["right"], row["mean_absolute_spearman"]) for row in recorded["close_duplicates"]}
        if expected != set(marked):
            raise ValueError("Candidate audit CSV and report disagree")
        results[fold] = {"train_dates": recorded["training_dates"], "close_duplicates": marked}
    return {"pair_rows": len(rows), "folds": results}


def candidate_comparison(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from qwen_alpha.reporting import _bootstrap, _interval, _segments

    recipe, report = experiment(folder)
    names = ("original", "expanded")
    daily = [(row["fold"], row["date"], tuple(float(row[f"{name}_gain"]) for name in names))
             for row in read_rows(folder / "paired_gains_by_date.csv")]
    keys = [(fold, date) for fold, date, _ in daily]
    if keys != sorted(set(keys)) or set(recipe["folds"]) != {fold for fold, _ in keys}:
        raise ValueError("The candidate pools need one aligned row per fold and date")
    settings = recipe["inference"]
    block = settings["block_length"]
    difference = report["difference_in_gain"]
    overall = {}
    for fold in (None, *recipe["folds"]):
        rows = daily if fold is None else [row for row in daily if row[0] == fold]
        segments = _segments(rows)
        blocks = sum(len(segment) // block for segment in segments)
        supported = blocks >= settings["min_blocks"] and all(len(segment) > block for segment in segments)
        draws = _bootstrap(segments, block, settings["replicates"], settings["seed"], 1.0)
        means = {}
        for index, name in enumerate(names):
            pool = report["pools"][name]
            primary = (pool["paired_top3"] if fold is None else pool["by_fold"][fold])[0]
            mean = fmean(values[index] for _, _, values in rows)
            interval = _interval(draws[index])
            equal(mean, primary["rankic_improvement"])
            for actual, expected in zip(interval, primary["ci"], strict=True):
                equal(actual, expected)
            if (len(rows), blocks, supported) != (
                    primary["n_dates"], primary["equivalent_blocks"], primary["inference_supported"]):
                raise ValueError("The pooled or fold coverage disagrees with the candidate report")
            if fold is None:
                overall[name] = {"gain": mean, "ci": interval, "n_dates": len(rows),
                                 "gate_passed": supported and interval[0] > 0 and all(
                                     pool["by_fold"][key][0]["rankic_improvement"] > 0 for key in recipe["folds"])}
                if overall[name]["gate_passed"] != pool["gate_passed"]:
                    raise ValueError("Candidate gain gate disagrees with the paired rows")
            means[name] = mean
        delta = means["expanded"] - means["original"]
        if fold is None:
            equal(delta, difference["expanded_minus_original_within_pool_gain"])
            interval = _interval(draws[1] - draws[0])
            for actual, expected in zip(interval, difference["ci"], strict=True):
                equal(actual, expected)
            gate = supported and interval[0] > 0 and all(gain > 0 for gain in difference["by_fold"].values())
            if (len(rows), blocks, supported, gate) != (difference["n_dates"], difference["equivalent_blocks"],
                                                        difference["inference_supported"], difference["gate_passed"]):
                raise ValueError("The difference-in-gain coverage or gate disagrees with the paired rows")
            overall["expanded_minus_original"] = {"gain": delta, "ci": interval, "gate_passed": gate}
        else:
            equal(delta, difference["by_fold"][fold])
            if len(rows) != report["coverage"][fold]["validation"]["n_common_dates"]:
                raise ValueError("The fold lacks complete paired dates")
    return overall


def verify_top3(rows, comparisons, settings, recorded):
    import numpy as np
    from qwen_alpha.ranking_study import pair_statistics, rank_order

    methods = {method for _, baseline, _, candidate, _ in comparisons for method in (baseline, candidate)}
    by_date = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["scope"] == "seen":
            by_date[row["seed"], row["fold"], row["date"]][row["model"]].append(row)

    by_seed = defaultdict(list)
    for (seed, fold, date), arms in sorted(by_date.items()):
        selected, realized = {}, {}
        for method in methods:
            candidates = arms[method]
            factors = np.array([row["factor"] for row in candidates])
            scores = np.array([float(row["prediction"]) for row in candidates])
            order = rank_order(scores, factors)[:3]
            selected[method] = tuple(factors[order])
            realized[method] = float(np.mean([float(candidates[index]["target"]) for index in order]))
        by_seed[seed].append({"fold": fold, "date": date, "selected": selected, "realized_rankic": realized})

    pairs = [(name, baseline, candidate) for name, baseline, _, candidate, _ in comparisons]
    if {seed: pair_statistics(daily, pairs, settings) for seed, daily in by_seed.items()} != recorded:
        raise ValueError("Top-3 selections or paired intervals disagree with the recorded result")


def future_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from qwen_alpha.reporting import evaluate_predictions

    recipe, report = experiment(folder)
    specs = [(c["name"], c["baseline_model"], c["baseline_view"], c["candidate_model"], c["candidate_view"])
             for c in report["comparisons"]]
    settings = recipe["config"]["inference"]
    rows = list(read_rows(folder / "predictions.csv"))

    def verify(values, recorded):
        recomputed = evaluate_predictions(values, comparisons=specs, **settings)
        seen = [row for row in recomputed["comparisons"] if row["scope"] == "seen"]
        if seen != recorded:
            raise ValueError("Date-paired errors or bootstrap intervals differ from the recorded result")

    verify(rows, report["comparisons"])
    for field in ("fold", "seed"):
        for value, recorded in report[f"by_{field}"].items():
            verify((row for row in rows if row[field] == value), recorded)
    verify_top3(rows, specs, settings, report["secondary_top3_by_seed"])
    primary, *other = report["comparisons"]
    supports_qwen = (recipe["stage"] == "future_rankic" and primary["status"] == "engineering_support"
                     and all(pair["ci"] is not None and pair["ci"][0] > 0
                             and pair["equivalent_blocks"] >= settings["min_blocks"] and not pair["fixed_dates"]
                             for pair in other[:2]))
    if supports_qwen != report["supports_qwen_development_followup"]:
        raise ValueError("The development follow-up gate disagrees with the paired comparisons")
    return report["comparisons"]


def readout_curve(folder):
    recipe, report = experiment(folder)
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from qwen_alpha.rankic import _digest

    manifest = read_json(folder / "data_manifest.json")
    if _digest(manifest) != recipe["dataset_sha256"]:
        raise ValueError("The learning curve data manifest disagrees with the experiment")
    base_width = len(manifest["features"]["channels"])
    public_width = None
    if recipe["public_alpha_manifest_sha256"] is not None:
        public = read_json(folder / "public_alpha_manifest.json")
        if _digest(public) != recipe["public_alpha_manifest_sha256"]:
            raise ValueError("The public alpha manifest disagrees with the experiment")
        public_width = len(public["features"]["channels"])
    models = recipe["models"]
    methods = {"train_median", "analytic_spearman", *models}
    groups = defaultdict(dict)
    labels = {}
    for row in read_rows(folder / "predictions.csv"):
        if row["factor"] != recipe["factor"] or int(row["seed"]) != recipe["seed"]:
            raise ValueError("A learning curve row has a different factor or seed")
        group = groups[row["fold"], int(row["train_dates"]), row["scope"], row["model"]]
        date = row["date"]
        if date in group or row["label_end"] != row["label_available"] or not row["label_end"].startswith(date + "T"):
            raise ValueError("A learning curve row is duplicated or has an invalid label maturity")
        target, prediction, assets = float(row["target"]), float(row["prediction"]), int(row["assets"])
        if labels.setdefault(date, (target, assets)) != (target, assets):
            raise ValueError("A date has different labels or asset counts across budgets")
        group[date] = target, prediction, assets

    budgets, folds = recipe["train_dates"], recipe["folds"]
    expected = {f"{fold}/{days}/{model}" for fold in folds for days in budgets for model in models}
    if set(report["completed_runs"]) != expected or set(report["expected_runs"]) != expected:
        raise ValueError("The learning curve has incomplete fits")
    for name, fit in report["runs"].items():
        model = name.rsplit("/", 1)[-1]
        if model == "cross_section_ridge":
            continue
        width = public_width if recipe["public_alpha_inputs"] or model == "numeric_transformer_public_alphas" else base_width
        if fit["fit"]["market_channels"] != width or fit["fit"]["optimizer_updates"] != recipe["optimizer_updates"]:
            raise ValueError("A learning curve arm used different channels or update budget")
    scores = {}
    for fold in folds:
        largest = report["scenarios"][f"{fold}/{budgets[-1]}"]
        for days in budgets:
            name = f"{fold}/{days}"
            scenario = report["scenarios"][name]
            train, forward = scenario["train"], scenario["forward"]
            if (len(train) != days or len(forward) != recipe["evaluation_dates"] or train != largest["train"][-days:]
                    or forward != largest["forward"] or max(train) >= fold or min(forward) < fold):
                raise ValueError("Train dates must be nested and forward dates must be shared across budgets")
            center = median(row[0] for row in groups[fold, days, "in_sample", "train_median"].values())
            equal(center, scenario["train_median"])
            scores[name] = {}
            for scope, dates in (("in_sample", train), ("forward", forward)):
                paired = {method: groups.pop((fold, days, scope, method)) for method in methods}
                baseline = paired["train_median"]
                if any(sorted(group) != dates for group in paired.values()) or any(row[1] != center for row in baseline.values()):
                    raise ValueError("Expected identical paired dates and the training-only median")
                baseline_mae = fmean(abs(row[0] - center) for row in baseline.values())
                for method, group in paired.items():
                    if any((target, assets) != (baseline[date][0], baseline[date][2])
                           for date, (target, _, assets) in group.items()):
                        raise ValueError("Paired readouts disagree on their targets or asset counts")
                    mae = fmean(abs(target - prediction) for target, prediction, _ in group.values())
                    if method == "train_median":
                        continue
                    recorded = (scenario["oracle"] if method == "analytic_spearman"
                                else report["runs"][f"{name}/{method}"]["metrics"])[scope]
                    equal(mae, recorded["mae"])
                    equal(baseline_mae, recorded["train_median_mae"])
                    if method == "analytic_spearman" and mae != 0:
                        raise ValueError("The analytical control did not recover the labels exactly")
                    if scope == "forward":
                        scores[name][method] = {"mae": mae, "median_mae": baseline_mae,
                                                "gain": 1 - mae / baseline_mae if baseline_mae else None}
    threshold = recipe["required_mae_gain_fraction"]
    passing = {method: [days for days in budgets if all(
        (scores[f"{fold}/{days}"][method]["gain"] or 0.0) >= threshold for fold in folds)] for method in models}
    if groups or passing != report["passing_train_dates"]:
        raise ValueError("Unexpected prediction rows or inconsistent learning-curve gate")
    return {"forward": scores, "passing_train_dates": passing}


def asset_pair_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    import numpy as np
    from qwen_alpha.data import eligible_train_indices
    from qwen_alpha.rankic import _digest
    from qwen_alpha.research_asset_pairs import _evaluate
    from qwen_alpha.research_rankic import BASELINE

    recipe, report = experiment(folder)
    spec = read_json(folder / "spec.json")
    parent_name, public_parent_name = recipe["parent_experiments"]
    parent = read_json(folder.with_name(parent_name) / "experiment.json")
    manifests = (read_json(folder / "data_manifest.json"), read_json(folder / "public_alpha_manifest.json"))
    if (recipe["dataset_sha256"] != parent["dataset_sha256"] or _digest(manifests[0]) != recipe["dataset_sha256"]
            or _digest(manifests[1]) != recipe["public_alpha_manifest_sha256"]
            or recipe["folds"] != [fold["outer"] for fold in parent["folds"]]
            or any(recipe[key] != spec[key] for key in ("config", "folds", "dataset_sha256", "ridge_penalty"))):
        raise ValueError("The asset-pair experiment differs from its frozen data or fold inventory")
    public_parent = read_json(folder.with_name(public_parent_name) / "public_alpha_manifest.json")
    if manifests[1]["features"]["channels"] != public_parent["features"]["channels"]:
        raise ValueError("The public Alpha channels differ from the learning curve")

    widths = recipe["model_feature_counts"]
    expected = {f"{fold['fold']}/{model}" for fold in recipe["folds"] for model in widths}
    if any(len(report[key]) != len(expected) or set(report[key]) != expected
           for key in ("expected_runs", "completed_runs")):
        raise ValueError("The asset-pair experiment has incomplete fits")
    fits = read_json(folder / "fit_details.json")
    training = defaultdict(list)
    for row in read_rows(folder / "training_labels.csv"):
        training[row["fold"]].append(row)
    hour = recipe["config"]["data"]["decision_hour"]
    gap = recipe["config"]["split"]["gap_days"] * 86400 + hour * 3600
    offsets = {}
    for inventory in recipe["folds"]:
        fold = inventory["fold"]
        labels = training.pop(fold)
        count = inventory["train"]
        keys = {(row["date"], row["factor"]) for row in labels}
        dates = np.array([row["date"] for row in labels], dtype="datetime64[s]")
        cutoff = np.timedelta64(hour, "h")
        eligible = eligible_train_indices(
            dates + cutoff, np.array([row["label_end"] for row in labels], dtype="datetime64[s]"),
            np.datetime64(fold, "s") + cutoff, gap=gap,
            label_available_time=np.array([row["label_available"] for row in labels], dtype="datetime64[s]"),
        )
        if (len(labels) != count["samples"] or len(keys) != len(labels) or len(eligible) != len(labels)
                or len(np.unique(dates)) != count["dates"]):
            raise ValueError(f"Training labels were duplicated or immature in {fold}")
        targets = defaultdict(list)
        for row in labels:
            targets[row["factor"]].append(float(row["target"]))
        medians = {factor: float(np.median(np.asarray(values, dtype=np.float32))) for factor, values in targets.items()}
        if medians != fits[fold]["factor_medians"] or any(
                len(fits[fold]["models"][model]["coefficients"]) != width for model, width in widths.items()):
            raise ValueError(f"Fit inventory or training medians disagree in {fold}")
        offsets[fold] = medians
    if training:
        raise ValueError("Unexpected training folds in the asset-pair experiment")

    def key(row):
        return row["fold"], row["date"], row["factor"]

    label_fields = ("scope", "view", "family", "assets", "target", "label_end", "label_available", "seed")
    reference = {key(row): tuple(row[field] for field in label_fields)
                 for row in read_rows(folder.with_name(parent_name) / "predictions.csv") if row["model"] == BASELINE}
    groups = {model: set() for model in (BASELINE, *widths)}
    rows = []
    for row in read_rows(folder / "predictions.csv"):
        fold, _, factor = entry = key(row)
        group = groups[row["model"]]
        if entry in group or reference.get(entry) != tuple(row[field] for field in label_fields):
            raise ValueError(f"Asset-pair prediction differs from the frozen evaluation row {entry}")
        group.add(entry)
        prediction = float(row["prediction"])
        if not -1 <= prediction <= 1 or (row["model"] == BASELINE and prediction != offsets[fold][factor]):
            raise ValueError(f"Invalid prediction or historical baseline at {entry}")
        rows.append({**row, "prediction": prediction, "target": float(row["target"]), "seed": int(row["seed"])})
    if any(group != reference.keys() for group in groups.values()):
        raise ValueError("Asset-pair evaluation rows are missing")
    replayed = _evaluate(rows, recipe["config"]["inference"])
    if any(report[key] != result for key, result in replayed.items()):
        raise ValueError("Asset-pair MAE, Top-3 RankIC, or inference gates disagree with the predictions")
    return {key: replayed[key] for key in ("comparisons", "by_fold", "secondary_top3_by_seed",
                                          "secondary_top3_by_fold", "gates")}


def h10_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    import numpy as np
    from qwen_alpha.data import eligible_train_indices
    from qwen_alpha.rankic import _digest
    from qwen_alpha.research_h10 import evaluate
    from qwen_alpha.research_rankic import BASELINE

    recipe, report = experiment(folder)
    spec = read_json(folder / "spec.json")
    audit = read_json(folder / "coverage_audit.json")
    local_audit = folder.with_name(folder.name + "-audit")
    source = read_json(local_audit / "h10_source_manifest.json")
    parent = folder.with_name(recipe["parent_experiment"])
    if (audit["status"] != "pass" or audit != read_json(local_audit / "coverage_audit.json")
            or _digest(audit) != recipe["coverage_sha256"] or _digest(source) != recipe["h10_source_manifest_sha256"]
            or _digest(read_json(folder / "data_manifest.json")) != recipe["dataset_sha256"]
            or read_json(parent / "experiment.json")["dataset_sha256"] != recipe["dataset_sha256"]
            or any(recipe[key] != spec[key] for key in ("config", "coverage_sha256", "h10_source_manifest_sha256",
                                                       "dataset_sha256", "parent_experiment", "ridge_penalty"))):
        raise ValueError("H.10 experiment inputs differ from the approved coverage audit")

    widths = recipe["model_feature_counts"]
    expected = {f"{fold['fold']}/{model}" for fold in recipe["folds"] for model in widths}
    if any(len(report[key]) != len(expected) or set(report[key]) != expected
           for key in ("expected_runs", "completed_runs")):
        raise ValueError("Incomplete H.10 fit inventory")
    fits = read_json(folder / "fit_details.json")
    factor_names = set(next(iter(fits.values()))["factor_medians"])
    releases = {row["published"]: row for row in spec["releases"]}
    features = {}
    for row in read_rows(folder / "daily_features.csv"):
        day = row["date"]
        source_row = audit["selected_days"][day]
        if day in features or any(row[key] != str(value) for key, value in source_row.items()):
            raise ValueError(f"Duplicated or altered H.10 feature provenance at {day}")
        current, previous = (releases[row[key]] for key in ("published", "previous_published"))
        feature = np.array([float(row[name]) for name in recipe["feature_names"]])
        equal(feature[-1], np.log(float(current["value"]) / float(previous["value"])))
        if not np.isfinite(feature).all():
            raise ValueError(f"Nonfinite H.10 or price features at {day}")
        features[day] = feature
    if features.keys() != audit["selected_days"].keys():
        raise ValueError("Daily feature dates differ from the H.10 audit")

    def key(row):
        return row["fold"], row["date"], row["factor"]

    training = defaultdict(dict)
    for row in read_rows(folder / "training_labels.csv"):
        fold, day, factor = key(row)
        if (day, factor) in training[fold]:
            raise ValueError(f"Duplicated training label at {fold}/{day}/{factor}")
        training[fold][day, factor] = row
    section, split = (recipe["config"][key] for key in ("data", "split"))
    hour = section["decision_hour"]
    cutoff = np.timedelta64(hour, "h")
    gap = split["gap_days"] * 86400 + hour * 3600
    normalized = {}
    for fold, inventory in audit["folds"].items():
        days = inventory["train_dates"]
        observed = training[fold]
        if observed.keys() != {(day, factor) for day in days for factor in factor_names}:
            raise ValueError(f"Training labels differ from the common dates and factors for {fold}")
        labels = list(observed.values())
        eligible = eligible_train_indices(
            np.array([row["date"] for row in labels], dtype="datetime64[s]") + cutoff,
            np.array([row["label_end"] for row in labels], dtype="datetime64[s]"),
            np.datetime64(fold, "s") + cutoff, gap=gap,
            label_available_time=np.array([row["label_available"] for row in labels], dtype="datetime64[s]"),
        )
        if len(eligible) != len(labels):
            raise ValueError(f"Immature training labels for {fold}")
        fit = fits[fold]
        raw = np.stack([features[day] for day in days])
        constant = np.ptp(raw, axis=0) == 0
        scale = np.where(constant, 1, raw.std(axis=0))
        if (constant.tolist() != fit["constant"] or not np.allclose(raw.mean(axis=0), fit["mean"], atol=1e-12, rtol=0)
                or not np.allclose(scale, fit["scale"], atol=1e-12, rtol=0)):
            raise ValueError(f"Feature normalization differs from the training data for {fold}")
        design = np.where(constant, 0, (raw - fit["mean"]) / fit["scale"])
        for factor in factor_names:
            target = np.asarray([float(observed[day, factor]["target"]) for day in days], dtype=np.float32)
            offset = fit["factor_medians"][factor]
            equal(offset, float(np.median(target)))
            residual = target.astype(np.float64) - offset
            for model, width in widths.items():
                x = design[:, :width]
                weights = np.asarray(fit["coefficients"][model][factor])
                gram = x.T @ x + recipe["ridge_penalty"] * np.eye(width)
                if weights.shape != (width,) or not np.allclose(gram @ weights, x.T @ residual, atol=1e-10, rtol=1e-8):
                    raise ValueError(f"Ridge coefficients fail the normal equations for {fold}/{model}/{factor}")
        normalized[fold] = {day: np.where(constant, 0, (features[day] - fit["mean"]) / fit["scale"])
                            for day in inventory["evaluation_dates"]}

    label_fields = ("scope", "view", "family", "assets", "target", "label_end", "label_available", "seed")
    dates = {(fold, day) for fold, days in normalized.items() for day in days}
    reference = {key(row): tuple(row[name] for name in label_fields)
                 for row in read_rows(parent / "predictions.csv") if row["model"] == BASELINE and (row["fold"], row["date"]) in dates}
    if reference.keys() != {(fold, day, factor) for fold, day in dates for factor in factor_names}:
        raise ValueError("Frozen evaluation records are missing from the parent study")
    observed = {arm: set() for arm in (BASELINE, *widths)}
    rows = []
    for row in read_rows(folder / "predictions.csv"):
        fold, day, factor = context = key(row)
        model = row["model"]
        if context in observed[model] or reference.get(context) != tuple(row[name] for name in label_fields):
            raise ValueError(f"Prediction differs from the frozen development row at {context}")
        observed[model].add(context)
        fit = fits[fold]
        expected = fit["factor_medians"][factor]
        if model != BASELINE:
            expected += normalized[fold][day][:widths[model]] @ fit["coefficients"][model][factor]
        prediction = float(row["prediction"])
        equal(prediction, float(np.clip(expected, -1, 1)))
        rows.append({**row, "target": float(row["target"]), "prediction": prediction, "seed": int(row["seed"])})
    if any(keys != reference.keys() for keys in observed.values()):
        raise ValueError("H.10 prediction inventory differs across methods")
    replayed = evaluate(rows, recipe["config"]["inference"])
    if any(report[key] != value for key, value in replayed.items()):
        raise ValueError("H.10 paired scores, intervals, or decision gate differ from the prediction replay")
    return {key: replayed[key] for key in ("comparisons", "by_fold", "secondary_top3_by_seed",
                                          "secondary_top3_by_fold", "supports_development_followup")}


def rotation_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from qwen_alpha.rankic import _digest
    from qwen_alpha.research_rotation_metrics import _asset_count, _score, evaluate_rotation

    recipe, report = experiment(folder)
    spec = read_json(folder / "spec.json")
    protocol = read_json(folder.parent / "specs" / f"{folder.name}.json")
    audit = read_json(folder / "coverage_audit.json")
    local_audit = read_json(folder.with_name(folder.name + "-audit") / "coverage_audit.json")
    identity = {"task_id": protocol["task_id"], "stage": "market_rotation", "phase": protocol["phase"],
                "protocol_sha256": _digest(protocol), "coverage_sha256": _digest(local_audit),
                "price_manifest_sha256": protocol["price_manifest_sha256"], "config": protocol,
                "environment": report["environment"]}
    if (folder.name != protocol["task_id"] or spec["protocol"] != protocol
            or any(spec[key] != identity[key] for key in ("task_id", "stage", "coverage_sha256"))
            or not spec["device"] == protocol["device"] == report["environment"]["device"] == "cpu"
            or spec["timeout_seconds"] != protocol["pretraining"]["timeout_seconds"]
            or report["status"] != "complete" or report["claim_scope"] != protocol["claim_scope"]
            or any(recipe[key] != value or report[key] != value for key, value in identity.items())
            or audit != local_audit or audit["status"] != "pass" or audit["phase"] != "coverage_only"
            or audit["experiment_sha256"] != identity["protocol_sha256"]
            or audit["price_manifest_sha256"] != identity["price_manifest_sha256"]
            or _digest(read_json(folder / "data_manifest.json")) != identity["price_manifest_sha256"]
            or audit["claim_scope"] != protocol["claim_scope"]):
        raise ValueError("Market rotation identity differs from the frozen protocol or coverage audit")

    price = protocol["price_config"]
    folds = price["split"]["validation_starts"]
    inventory = audit["folds"]
    expected_runs = {f"{fold}/{stage}" for fold in folds for stage in ("pretraining", "probe/random", "probe/pretrained")}
    if (set(inventory) != set(folds) or report["runs"].keys() != expected_runs
            or any(len(report[key]) != len(expected_runs) or set(report[key]) != expected_runs
                   for key in ("expected_runs", "completed_runs"))):
        raise ValueError("Market rotation fit inventory differs from the audited development folds")

    natural = list(read_rows(folder / "natural_predictions.csv"))
    evaluation_dates = {(fold, day) for fold, entry in inventory.items() for day in entry["evaluation_dates"]}
    if len(natural) != len(evaluation_dates) or {(row["fold"], row["date"]) for row in natural} != evaluation_dates:
        raise ValueError("Natural rotation evaluation dates differ from the coverage audit")
    observed_assets = defaultdict(list)
    for row in natural:
        observed_assets[row["fold"]].append(_asset_count(row, price["data"]))
    if any(min(observed_assets[fold], default=None) != inventory[fold]["evaluation_assets_min"] for fold in folds):
        raise ValueError("Natural rotation asset counts differ from the coverage audit")

    probe_dates = {(fold, day) for fold, entry in inventory.items() for day in entry["probe_dates"]}
    labels = {}
    for row in read_rows(folder / "probe_labels.csv"):
        key = row["fold"], row["date"]
        if key not in probe_dates or key in labels:
            raise ValueError(f"Unexpected or duplicate market rotation probe date at {key}")
        _asset_count(row, price["data"])
        labels[key] = _score(row, "target")
    if labels.keys() != probe_dates:
        raise ValueError("Market rotation probe dates differ from the coverage audit")
    medians = {}
    for fold, entry in inventory.items():
        if len(entry["probe_dates"]) != protocol["probe"]["train_dates"]:
            raise ValueError(f"Market rotation probe length differs from the protocol at {fold}")
        medians[fold] = median(labels[fold, day] for day in entry["probe_dates"])
        for arm in ("random", "pretrained"):
            if _score(report["runs"][f"{fold}/probe/{arm}"], "intercept") != medians[fold]:
                raise ValueError(f"Market rotation probe intercept differs from the training median at {fold}")
    if any(_score(row, "median") != medians[row["fold"]] for row in natural):
        raise ValueError("Natural rotation median predictions differ from the probe labels")

    replayed = evaluate_rotation(natural, read_rows(folder / "permutation_predictions.csv"), protocol)
    if any(report[key] != value for key, value in replayed.items()):
        raise ValueError("Market rotation scores, intervals or decision gates differ from the prediction replay")
    return replayed


def rotation_control_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from qwen_alpha.rankic import _digest
    from qwen_alpha.research_rotation_metrics import (
        CONTROL_ARMS, PANEL_CONTROL_ARMS, _asset_count, _score, evaluate_rotation_control,
    )

    approved_arms = {
        "market-rotation-control-01": CONTROL_ARMS,
        "market-rotation-control-02": PANEL_CONTROL_ARMS,
    }
    if folder.name not in approved_arms:
        raise ValueError(f"Unsupported market rotation control folder {folder.name}")
    expected_arms = approved_arms[folder.name]
    recipe, report = experiment(folder)
    spec = read_json(folder / "spec.json")
    specs = folder.parent / "specs"
    frozen_spec = read_json(specs / f"{folder.name}.json")
    protocol_name = frozen_spec["protocol"]["task_id"]
    protocol = read_json(specs / f"{protocol_name}.json")
    parent = folder.with_name(protocol_name)
    parent_recipe, parent_report = experiment(parent)
    audit = read_json(folder / "coverage_audit.json")
    frozen_audit = read_json(parent.with_name(f"{protocol_name}-audit") / "coverage_audit.json")
    protocol_digest = _digest(protocol)
    coverage_digest = _digest(frozen_audit)
    parent_digest = parent_report["experiment_sha256"]
    manifest_digest = protocol["price_manifest_sha256"]
    identity = {"task_id": folder.name, "stage": "market_rotation_control",
                "phase": "validation", "parent_experiment_sha256": parent_digest,
                "rotation_protocol_sha256": protocol_digest, "coverage_sha256": coverage_digest,
                "price_manifest_sha256": manifest_digest, "config": spec, "environment": report["environment"]}
    spec_identity = ("task_id", "stage", "phase", "parent_experiment_sha256", "rotation_protocol_sha256",
                     "coverage_sha256")
    scope = protocol["claim_scope"]
    if (folder.name != identity["task_id"] or spec != frozen_spec or spec["protocol"] != protocol
            or any(spec[key] != identity[key] for key in spec_identity)
            or any(recipe[key] != value or report[key] != value for key, value in identity.items())
            or not spec["device"] == protocol["device"] == report["environment"]["device"] == "cpu"
            or not report["claim_scope"] == spec["claim_scope"] == audit["claim_scope"] == scope
            or report["status"] != "complete" or parent_report["status"] != "complete"
            or parent_recipe["task_id"] != protocol["task_id"] or parent_recipe["stage"] != "market_rotation"
            or parent_recipe["config"] != protocol or parent_recipe["protocol_sha256"] != protocol_digest
            or parent_recipe["coverage_sha256"] != coverage_digest
            or parent_recipe["price_manifest_sha256"] != manifest_digest
            or audit != frozen_audit or audit != read_json(parent / "coverage_audit.json")
            or audit["status"] != "pass" or audit["phase"] != "coverage_only"
            or audit["experiment_sha256"] != protocol_digest or audit["price_manifest_sha256"] != manifest_digest
            or _digest(read_json(folder / "data_manifest.json")) != manifest_digest
            or spec["gates"] != {"tracking_slope_min": 0.8, "tracking_slope_max": 1.2}):
        raise ValueError("Market rotation control identity differs from the frozen spec, parent recipe, or coverage audit")

    price = protocol["price_config"]
    folds = price["split"]["validation_starts"]
    inventory = audit["folds"]
    expected_runs = {f"{fold}/{arm}" for fold in folds for arm in expected_arms}
    if (set(inventory) != set(folds) or tuple(spec["arms"]) != expected_arms
            or report["runs"].keys() != expected_runs
            or any(len(report[key]) != len(expected_runs) or set(report[key]) != expected_runs
                   for key in ("expected_runs", "completed_runs"))):
        raise ValueError("Market rotation control fit inventory differs from the audited development folds")

    def scores(rows, key_fields, score_fields):
        result = {}
        for row in rows:
            key = tuple(row[field] for field in key_fields)
            if key in result:
                raise ValueError(f"Duplicate market rotation control inventory key {key}")
            result[key] = (_asset_count(row, price["data"]), *(_score(row, field) for field in score_fields))
        return result

    def same_targets(actual, frozen):
        return actual.keys() == frozen.keys() and all(
            count == frozen[key][0] and all(isclose(left, right, rel_tol=0, abs_tol=1e-12)
                                            for left, right in zip(targets, frozen[key][1:], strict=True))
            for key, (count, *targets) in actual.items())

    dates = ("fold", "date")
    natural = list(read_rows(folder / "natural_predictions.csv"))
    permutations = list(read_rows(folder / "permutation_predictions.csv"))
    evaluation_dates = {(fold, day) for fold, entry in inventory.items() for day in entry["evaluation_dates"]}
    natural_labels = scores(natural, dates, ("target",))
    if (natural_labels.keys() != evaluation_dates
            or not same_targets(natural_labels, scores(read_rows(parent / "natural_predictions.csv"), dates, ("target",)))
            or any(min((natural_labels[fold, day][0] for day in entry["evaluation_dates"]), default=None)
                   != entry["evaluation_assets_min"] for fold, entry in inventory.items())):
        raise ValueError("Market rotation control evaluation dates, asset counts, or targets differ from the frozen study")
    draw_keys = (*dates, "permutation")
    targets = ("original_target", "target")
    if not same_targets(scores(permutations, draw_keys, targets),
                        scores(read_rows(parent / "permutation_predictions.csv"), draw_keys, targets)):
        raise ValueError("Market rotation control permutation targets differ from the frozen study")

    labels = scores(read_rows(folder / "train_labels.csv"), dates, ("target",))
    train_dates = {(fold, day) for fold, entry in inventory.items() for day in entry["pretraining_dates"]}
    train_count = spec["training"]["train_dates"]
    if (labels.keys() != train_dates or train_count != protocol["pretraining"]["train_dates"]
            or any(len(entry["pretraining_dates"]) != train_count for entry in inventory.values())):
        raise ValueError("Market rotation control training dates differ from the frozen coverage audit")
    probe_labels = scores(read_rows(parent / "probe_labels.csv"), dates, ("target",))
    probe_dates = {(fold, day) for fold, entry in inventory.items() for day in entry["probe_dates"]}
    if (probe_labels.keys() != probe_dates or not probe_dates <= train_dates
            or not same_targets({key: labels[key] for key in probe_dates}, probe_labels)):
        raise ValueError("Market rotation control training labels disagree with the frozen probe labels")
    medians = {fold: median(labels[fold, day][1] for day in entry["pretraining_dates"])
               for fold, entry in inventory.items()}
    if any(_score(row, "median") != medians[row["fold"]] for row in natural):
        raise ValueError("Market rotation control median predictions differ from the training labels")

    replayed = evaluate_rotation_control(natural, permutations, spec)
    if any(report[key] != value for key, value in replayed.items()):
        raise ValueError("Market rotation control metrics, contrasts, or gates differ from the prediction replay")
    return replayed


def rotation_probe_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from qwen_alpha.research_rotation_metrics import evaluate_rotation

    recipe, report = experiment(folder)
    spec = read_json(folder.parent / "specs" / f"{folder.name}.json")
    parent = folder.with_name(spec["parent"])
    _, parent_report = experiment(parent)
    if (recipe["config"] != spec or report["config"] != spec
            or recipe["parent_experiment_sha256"] != parent_report["experiment_sha256"]
            or spec["parent_experiment_sha256"] != parent_report["experiment_sha256"]
            or recipe["coverage_sha256"] != parent_report["coverage_sha256"]
            or report["expected_runs"] != report["completed_runs"]
            or set(report["runs"]) != set(report["expected_runs"])):
        raise ValueError("Rotation probe lineage or fit inventory mismatch")
    natural = list(read_rows(folder / "natural_predictions.csv"))
    shuffled = list(read_rows(folder / "permutation_predictions.csv"))
    for rows, filename, keys, values in (
        (natural, "natural_predictions.csv", ("fold", "date", "assets"), ("target", "median")),
        (shuffled, "permutation_predictions.csv", ("fold", "date", "assets", "permutation"), ("target", "original_target")),
    ):
        for row, reference in zip(rows, read_rows(parent / filename), strict=True):
            if any(row[key] != reference[key] for key in keys):
                raise ValueError("Rotation probe evaluation inventory differs from the parent")
            for key in values:
                equal(float(row[key]), float(reference[key]))
    replayed = evaluate_rotation(natural, shuffled, parent_report["config"])
    if any(report[key] != value for key, value in replayed.items()):
        raise ValueError("Rotation probe metrics differ from the prediction replay")
    return replayed


def market_multireadout_prediction(folder):
    from train_market_multireadout import ARMS, QUESTIONS, check_rotation_reference, summarize

    recipe, report = experiment(folder)
    spec = read_json(folder.parent / "specs" / f"{folder.name}.json")
    parent = folder.with_name(spec["parent"])
    _, reference = experiment(parent)
    expected = [f"{fold}/{arm}" for fold in reference["validation_scope"] for arm in ARMS]
    if (recipe["config"] != spec or report["config"] != spec
            or recipe["parent_experiment_sha256"] != reference["experiment_sha256"]
            or spec["parent_experiment_sha256"] != reference["experiment_sha256"]
            or recipe["coverage_sha256"] != reference["coverage_sha256"]
            or report["expected_runs"] != expected or report["completed_runs"] != expected
            or report["runs"].keys() != set(expected)):
        raise ValueError("Multi-question readout lineage or fit inventory mismatch")
    rows = list(read_rows(folder / "predictions.csv"))
    groups = {q: [] for q in QUESTIONS}
    for row in rows:
        question = row["question"]
        groups[question].append(tuple(row[key] for key in ("fold", "date", "permutation", "assets")))
        low, high = {"rotation": (-1, 1), "breadth": (0, 1), "dispersion": (0, float("inf"))}[question]
        if any(not isfinite(value) or not low <= value <= high
               for value in (float(row[arm]) for arm in ("target", "median", *ARMS))):
            raise ValueError("Invalid market readout value")
    if any(group != groups["rotation"] for group in groups.values()):
        raise ValueError("Questions differ in their evaluation panels")
    check_rotation_reference(rows, parent)
    replayed = summarize(rows, reference["config"])
    if report["metrics"] != replayed:
        raise ValueError("Multi-question metrics differ from the prediction replay")
    return replayed


def summarize_qwen_pilot(target, prediction):
    import numpy as np
    from qwen_alpha.research_market_rotation import _intervention_terms

    result = {}
    rot = _intervention_terms(target[:, 1:, 0], prediction[:, 1:, 0])
    for i, question in enumerate(("rotation", "breadth", "dispersion")):
        error = np.abs(target[..., i] - prediction[..., i])
        result[question] = {"natural_mae": float(error[:, 0].mean()), "permutation_mae": float(error[:, 1:].mean())}
        if question == "rotation":
            variance = rot["target_variance"].mean()
            result[question].update(tracking_slope=float(rot["covariance"].mean() / variance) if variance else None,
                                    permutation_zero_mae=float(rot["zero_mae"].mean()))
        else:
            result[question]["prediction_shift_mae"] = float(np.abs(prediction[:, 1:, i] - prediction[:, :1, i]).mean())
    return result


def market_qwen_pilot_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    import numpy as np

    recipe, report = experiment(folder)
    spec = read_json(folder.parent / "specs" / f"{folder.name}.json")
    _, parent = experiment(folder.with_name(spec["parent"]))
    archive = folder.with_name("market-multireadout-01")
    reference = {(r["fold"], r["date"], r["permutation"], r["question"]): (r["assets"], float(r["target"]))
                 for r in read_rows(archive / "predictions.csv")}
    arms = recipe["arms"]
    questions = ("rotation", "breadth", "dispersion")
    folds = list(parent["validation_scope"])
    expected_runs = [f"{fold}/{arm}" for arm in arms for fold in folds]
    if (spec != recipe["config"] or spec != report["config"]
            or parent["experiment_sha256"] != spec["parent_experiment_sha256"]
            or parent["coverage_sha256"] != recipe["coverage_sha256"]
            or report["completed_runs"] != expected_runs or report["expected_runs"] != expected_runs
            or set(report["runs"]) != set(expected_runs)):
        raise ValueError("Qwen pilot lineage or fit inventory mismatch")
    expected = [(fold, day, str(draw), q) for fold in folds for day in report["eval_dates"][fold]
                for draw in range(-1, spec["eval_draws"]) for q in questions]
    audit = read_json(folder.with_name(spec["parent"]) / "coverage_audit.json")
    for fold in folds:
        dates = audit["folds"][fold]["evaluation_dates"]
        picked = [dates[i] for i in np.linspace(0, len(dates) - 1, spec["eval_dates_per_fold"], dtype=int)]
        if report["eval_dates"][fold] != picked:
            raise ValueError("Evaluation dates differ from the frozen pilot selection")
    columns = ("target", "median", *arms)
    values = []
    for key, row in zip(expected, read_rows(folder / "predictions.csv"), strict=True):
        if key != tuple(row[k] for k in ("fold", "date", "permutation", "question")) or row["assets"] != reference[key][0]:
            raise ValueError(f"Pilot evaluation inventory mismatch for {key}")
        equal(float(row["target"]), reference[key][1])
        numbers = tuple(float(row[column]) for column in columns)
        if not all(map(isfinite, numbers)):
            raise ValueError(f"Nonfinite pilot prediction for {key}")
        values.append(numbers)
    shape = (len(folds), spec["eval_dates_per_fold"], spec["eval_draws"] + 1, len(questions), len(columns))
    panels = np.asarray(values).reshape(shape)
    target, *predictions = np.moveaxis(panels.reshape(-1, *shape[2:]), -1, 0)
    replayed = {arm: summarize_qwen_pilot(target, pred) for arm, pred in zip(columns[1:], predictions, strict=True)}
    def check_metrics(actual, recorded):
        if actual.keys() != recorded.keys():
            raise ValueError("Qwen pilot metric keys differ")
        for key, value in actual.items():
            reference = recorded[key]
            if isinstance(value, dict):
                check_metrics(value, reference)
            elif value is None or reference is None:
                if value != reference:
                    raise ValueError(f"Qwen pilot metric availability differs for {key}")
            else:
                equal(value, reference)

    check_metrics(replayed, report["pooled"])
    for fold, panel in zip(folds, panels, strict=True):
        for arm in arms:
            check_metrics(summarize_qwen_pilot(panel[..., 0], panel[..., columns.index(arm)]),
                          report["runs"][f"{fold}/{arm}"]["metrics"])
    return replayed


def market_qwen_readout_prediction(folder):
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from qwen_alpha.rankic import _digest
    from qwen_alpha.research_market_qwen import QUESTIONS, evaluate_market_qwen

    recipe, report = experiment(folder)
    spec = read_json(folder.parent / "specs" / f"{folder.name}.json")
    frozen = read_json(folder / "spec.json")
    parent = folder.with_name(spec["parent"])
    _, parent_report = experiment(parent)
    arms = tuple(recipe["arms"])
    folds = list(parent_report["validation_scope"])
    expected_runs = [f"{fold}/{arm}" for arm in arms for fold in folds]
    if (spec != frozen or spec != recipe["config"] or spec != report["config"]
            or parent_report["experiment_sha256"] != spec["parent_experiment_sha256"]
            or parent_report["experiment_sha256"] != recipe["parent_experiment_sha256"]
            or parent_report["coverage_sha256"] != recipe["coverage_sha256"]
            or _digest(read_json(folder / "coverage_audit.json")) != recipe["coverage_sha256"]
            or _digest(read_json(folder / "data_manifest.json")) != recipe["price_manifest_sha256"]
            or report["completed_runs"] != expected_runs or report["expected_runs"] != expected_runs
            or set(report["runs"]) != set(expected_runs)):
        raise ValueError("Market Qwen readout lineage or fit inventory mismatch")

    archive = folder.with_name("market-multireadout-01")
    reference = {(r["fold"], r["date"], r["permutation"], r["question"]): (r["assets"], float(r["target"]))
                 for r in read_rows(archive / "predictions.csv")}
    rows = list(read_rows(folder / "predictions.csv"))
    if len(rows) != len(reference):
        raise ValueError("Market Qwen readout row count differs from the frozen multi-question inventory")
    bounds = {"rotation": (-1.0, 1.0), "breadth": (0.0, 1.0), "dispersion": (0.0, float("inf"))}
    seen = set()
    for row in rows:
        key = row["fold"], row["date"], row["permutation"], row["question"]
        if key in seen or key not in reference or row["assets"] != reference[key][0]:
            raise ValueError(f"Market Qwen readout row mismatch at {key}")
        seen.add(key)
        equal(float(row["target"]), reference[key][1])
        low, high = bounds[row["question"]]
        if any(not isfinite(v) or not low <= v <= high for v in (float(row[c]) for c in ("target", "median", *arms))):
            raise ValueError(f"Invalid prediction value at {key}")
    replayed = evaluate_market_qwen(rows, parent_report["config"], arms=arms)
    for section in ("coverage", "metrics", "contrasts"):
        if report[section] != replayed[section]:
            raise ValueError(f"Market Qwen readout {section} differs from prediction replay")
    return replayed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, default=ARCHIVE / "research")
    args = parser.parse_args()
    root = args.research
    verified = {"archive_quick": archive_quick(), "candidate_audit": redundancy(root / "candidates/audit")}
    verified["remote_receipts"] = {path.parent.name: verify_receipt(path.parent)
                                   for path in sorted(root.glob("*/receipt.json"))}
    for path in sorted(root.glob("*/report.json")):
        current = read_json(path)
        if current["status"] != "complete":
            continue
        folder = path.parent
        if current.get("stage") == "input_dependency":
            verified[folder.name] = panel_swap(folder)
        elif current.get("stage") == "positive_control" or folder.name == "control-labels-cpu":
            verified[folder.name] = readout(folder)
        elif current.get("stage") == "readout_curve":
            verified[folder.name] = readout_curve(folder)
        elif current.get("stage") == "future_asset_pairs":
            verified[folder.name] = asset_pair_prediction(folder)
        elif current.get("stage") == "h10_dollar_regime":
            verified[folder.name] = h10_prediction(folder)
        elif current.get("stage") == "market_rotation":
            verified[folder.name] = rotation_prediction(folder)
        elif current.get("stage") == "market_rotation_control":
            verified[folder.name] = rotation_control_prediction(folder)
        elif current.get("stage") == "market_rotation_probe":
            verified[folder.name] = rotation_probe_prediction(folder)
        elif current.get("stage") == "market_multireadout":
            verified[folder.name] = market_multireadout_prediction(folder)
        elif current.get("stage") == "market_qwen_pilot":
            verified[folder.name] = market_qwen_pilot_prediction(folder)
        elif current.get("stage") == "market_qwen_readout":
            verified[folder.name] = market_qwen_readout_prediction(folder)
        elif (folder / "paired_gains_by_date.csv").exists():
            verified[folder.name] = candidate_comparison(folder)
        elif current.get("primary_comparison") in ("descriptor_off_vs_on", "pretrained_vs_history") or (
                (folder / "spec.json").exists() and read_json(folder / "spec.json").get("stage") in ("descriptor_ablation", "future_rankic")):
            verified[folder.name] = future_prediction(folder)
    print(json.dumps(verified, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
