"""Freeze and run a one-time, maturity-purged forward Top-3 comparison."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np

from .market import _EPOCH, _LOOKBACK, _NS_PER_DAY, _NS_PER_SECOND, _custom_prices, _day, _snapshot_prices, prepare_market
from .rankic import _code_revision, _digest, _read_json, _record, _write_csv, _write_json
from .rankic_data import make_folds
from .ranking_catalog import extend_candidates
from .ranking_models import contextual_features, fit_rankers
from .ranking_study import (
    CONTEXT, MEDIAN, METHODS, PAIRS, RIDGE, TOP_K, decision_eligibility, evaluate_fold, matched_days, pair_statistics,
)


def _sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def _price_sources(files, assets):
    return [{key: file[key] for key in ("asset", "url", "sha256")} for file in files if file["asset"] in assets]


def freeze(audit_path, parent_path, source_path, extension, lock_path):
    audit = _read_json(audit_path)
    approved = audit["proposed_30_asset_comparison"]
    source = _read_json(source_path)
    with ZipFile(parent_path) as archive:
        previous = json.loads(archive.read("validation/experiment.json"))
        manifest = json.loads(archive.read("validation/data_manifest.json"))
        report = json.loads(archive.read("validation/report.json"))
    if (previous["phase"] != "validation" or report["status"] != "complete"
            or report["experiment_sha256"] != _digest(previous)):
        raise ValueError("The lock requires the completed original ranking study")
    if (previous["top_k"], previous["ridge_penalty"], tuple(previous["methods"])) != (TOP_K, RIDGE, METHODS):
        raise ValueError("Ranking methods or hyperparameters differ from the previous study")
    old = previous["config"]
    assets = approved["assets"]
    removed = {"mkr", "eos"}
    if set(approved["excluded_assets"]) != removed or len(assets) != 30 or assets != [
        asset for asset in old["data"]["assets"] if asset not in removed
    ]:
        raise ValueError("The lock requires the authorized fixed 30-asset universe")
    reserved, recent = approved["periods"]
    start, middle, stop = reserved["start"], recent["start"], recent["stop_exclusive"]
    if (start != old["split"]["test_start"] or middle != reserved["stop_exclusive"] or middle != old["data"]["end"]
            or middle != source["first_extension_close"] or stop != source["source_end_exclusive"]
            or not date.fromisoformat(start) < date.fromisoformat(middle) < date.fromisoformat(stop)):
        raise ValueError("The source or calendar differs from the authorized forward intervals")
    old_source = manifest["source"]
    bridge = source["bridge_comparison"]
    if (source["historical_revision"] != old_source["revision"]
            or source["historical_csv"] != _price_sources(old_source["files"], assets)
            or bridge["observations"] != bridge["identical"] or bridge["observations"] <= 0
            or source["extension_sha256"] != _sha256(extension)):
        raise ValueError("The original snapshot, price overlap or frozen extension does not match")
    inference = old["inference"]
    if inference != {key: approved["inference"][key] for key in inference}:
        raise ValueError("Inference settings differ from the coverage audit")
    config = {"data": {**old["data"], "assets": assets, "end": stop},
              "split": {**old["split"], "validation_starts": [start, middle], "test_start": stop},
              "encoder": {"window": old["encoder"]["window"]}, "inference": inference}
    environment = previous["environment"]
    protocol = {
        "phase": "forward_confirmation", "config": config, "primary_comparison": PAIRS[0][0],
        "methods": METHODS, "top_k": TOP_K, "ridge_penalty": RIDGE, "removed_assets": sorted(removed),
        "folds": [{"start": interval["start"], "stop_exclusive": interval["stop_exclusive"]}
                  for interval in (reserved, recent)],
        "source": source, "factor_inventory_sha256": manifest["factor_inventory_sha256"],
        "environment": {"device": "cpu", "python_major_minor": environment["python"].rsplit(".", 1)[0],
                        "numpy": environment["numpy"], "scipy": environment["scipy"]},
        "code_sha256": _code_revision(), "previous_experiment_sha256": _digest(previous),
        "coverage_audit_sha256": _sha256(audit_path),
        "date_eligibility": "All 25 candidates need complete nonconstant signals and mature forward labels on all 30 assets.",
        "training": "Use the original 2022 training start and expand at each boundary using only already mature labels, including eligible first-fold dates at the second fit. Refit both comparison arms once per fold.",
        "endpoint": "Mean realized five-day RankIC of the daily Top-3. Resolve equal scores by ascending factor name.",
        "inference": "Resample matched contiguous 20-day blocks within folds and calendar runs; use the pooled 95% interval for the primary comparison.",
        "gate": "Contextual ranker minus train median must be positive in both folds and the supported pooled 95% interval must have positive lower bound.",
        "execution": "One fixed comparison on the reserved and newer dates. Controls are descriptive. The asset universe differs from the earlier exploratory study.",
    }
    lock = {"locked": protocol, "sha256": _digest(protocol), "frozen_utc": datetime.now(timezone.utc).isoformat()}
    with lock_path.open("x", encoding="utf-8") as handle:
        json.dump(lock, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    print(f"[qwen-ranking] Frozen forward protocol {lock['sha256']}", flush=True)


def _checked_lock(lock_path, extension):
    lock = _read_json(lock_path)
    protocol = lock["locked"]
    if (protocol["phase"] != "forward_confirmation" or lock["sha256"] != _digest(protocol)
            or protocol["code_sha256"] != _code_revision()):
        raise ValueError("The forward lock, experiment protocol or code differs from the frozen version")
    if protocol["source"]["extension_sha256"] != _sha256(extension):
        raise ValueError("The extension differs from the frozen PriceUSD input")
    return lock


def _assemble_prices(config, source, extension, cache):
    section = config["data"]
    assets = section["assets"]
    lag = section["snapshot_lag_hours"]
    start = _day(section["start"]) - config["encoder"]["window"] + 1 - _LOOKBACK
    join, stop = _day(source["first_extension_close"]), _day(section["end"])
    old, pinned = _snapshot_prices(cache, assets, start, join, lag)
    if (pinned["revision"] != source["historical_revision"]
            or _price_sources(pinned["files"], assets) != source["historical_csv"]):
        raise ValueError("The pinned daily histories differ from the frozen source")
    newer, _ = _custom_prices(extension, {asset: i for i, asset in enumerate(assets)}, join, stop)
    expected = (stop - join) * len(assets)
    if (len(newer) != expected or len({(record.day, record.asset) for record in newer}) != expected
            or any(not np.isfinite(record.value) or record.available != record.day * _NS_PER_DAY + lag * 3600 * _NS_PER_SECOND
                   for record in newer)):
        raise ValueError("The extension must have one daily close per asset with the frozen publication lag")

    def row(record):
        day = (_EPOCH + timedelta(days=record.day)).isoformat()
        return {"asset": assets[record.asset], "interval_end": f"{day}T00:00:00Z",
                "available_at": f"{day}T{lag:02d}:00:00Z", "price": record.value}

    prices = cache / "forward_prices.csv"
    _write_csv(prices, ("asset", "interval_end", "available_at", "price"), (row(record) for record in chain(old, newer)))
    return prices


def _open_holdout(output, lock_id):
    with (output / "holdout_access.jsonl").open("x", encoding="utf-8") as stream:
        entry = {"event": "opened", "utc": datetime.now(timezone.utc).isoformat(), "lock_sha256": lock_id}
        stream.write(json.dumps(entry) + "\n")
    print(f"[qwen-ranking] Opened forward holdout {lock_id}", flush=True)


def run(lock_path, extension, output, cache):
    import scipy

    lock = _checked_lock(lock_path, extension)
    protocol = lock["locked"]
    config = protocol["config"]
    environment = {"device": "cpu", "python_major_minor": platform.python_version().rsplit(".", 1)[0],
                   "numpy": np.__version__, "scipy": scipy.__version__}
    if environment != protocol["environment"]:
        raise ValueError("The runtime differs from the frozen numerical environment")
    output.mkdir(parents=True, exist_ok=True)
    prices = _assemble_prices(config, protocol["source"], extension, cache)
    _open_holdout(output, lock["sha256"])
    section = config["data"]
    data = prepare_market(cache=cache, data_csv=prices, universe_csv=None, assets=section["assets"],
                          start=section["start"], end=section["end"], decision_hour=section["decision_hour"],
                          snapshot_lag_hours=section["snapshot_lag_hours"], min_assets=section["min_assets"],
                          window=config["encoder"]["window"], extend_candidates=extend_candidates)
    if data.manifest["factor_inventory_sha256"] != protocol["factor_inventory_sha256"]:
        raise ValueError("The realized factor inventory differs from the frozen catalogue")
    data.manifest["source"]["daily_price_provenance"] = protocol["source"]
    _write_json(output / "data_manifest.json", data.manifest)
    excluded = set(config["split"]["holdout_families"])
    names = sorted(candidate.name for candidate in data.candidates if candidate.family not in excluded)
    if len(names) != 25:
        raise ValueError("Expected the frozen 25 price-only candidates")
    eligible = decision_eligibility(data, excluded)
    eligible &= (eligible.sum(axis=1) == len(names))[:, None]
    features, feature_names = contextual_features(data)
    folds = make_folds(data, config, "validation")
    all_days, rankings, fits = [], [], []
    coverage = {}
    for fold, interval in zip(folds, protocol["folds"], strict=True):
        start, stop = np.datetime64(fold.name), np.datetime64(interval["stop_exclusive"])
        train, train_audit = matched_days(data, fold.train, eligible, np.datetime64(section["start"]), start)
        evaluate, eval_audit = matched_days(data, fold.evaluate["seen"], eligible, start, stop)
        coverage[fold.name] = {"train": train_audit, "evaluation": eval_audit}
        print(f"[qwen-ranking] Fold {fold.name}: {len(train)} train days, {len(evaluate)} evaluation days", flush=True)
        scores, fit = fit_rankers(data, train, np.concatenate(evaluate), features, feature_names, ridge=RIDGE)
        fits.append({"fold": fold.name, **fit})
        days, rows = evaluate_fold(data, fold.name, evaluate, scores)
        all_days.extend(days)
        rankings.extend(rows)
    settings = config["inference"]
    comparisons = pair_statistics(all_days, PAIRS, settings)
    by_fold = {fold.name: pair_statistics([day for day in all_days if day["fold"] == fold.name], PAIRS, settings)
               for fold in folds}
    primary = comparisons[0]
    supports = (primary["inference_supported"] and primary["ci"][0] > 0
                and all(comparisons[0]["rankic_improvement"] > 0 for comparisons in by_fold.values()))
    report = {"status": "complete", "phase": protocol["phase"], "lock_sha256": lock["sha256"],
              "expected_runs": [fold["start"] for fold in protocol["folds"]], "completed_runs": [fit["fold"] for fit in fits],
              "primary_comparison": protocol["primary_comparison"], "n_dates": len(all_days), "top_k": TOP_K,
              "assets": list(data.assets), "evaluated_candidates": names, "coverage": coverage,
              "environment": {**environment, "python": platform.python_version()}, "settings": settings,
              "comparisons": comparisons, "by_fold": by_fold, "supports_more_model_compute": supports,
              "mean_top3_rankic": {method: float(np.mean([row["realized_rankic"][method] for row in all_days]))
                                   for method in METHODS}}
    daily = ({"fold": row["fold"], "date": row["date"], "method": method, "candidates": row["candidates"],
              "selected": "|".join(row["selected"][method]), "mean_rankic": row["realized_rankic"][method]}
             for row in all_days for method in METHODS)
    _write_csv(output / "rankings.csv", rankings[0].keys(), rankings)
    _write_csv(output / "top3_by_date.csv", ("fold", "date", "method", "candidates", "selected", "mean_rankic"), daily)
    _write_json(output / "ranker_parameters.json", fits)
    _write_json(output / "report.json", report)
    _record(output / "holdout_access.jsonl", "finished", lock_sha256=lock["sha256"], complete=True)
    print(f"[qwen-ranking] Complete: {len(all_days)} paired dates, {len(rankings)} candidate scores", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freezing = sub.add_parser("freeze")
    freezing.add_argument("--audit", type=Path, required=True)
    freezing.add_argument("--parent", type=Path, required=True)
    freezing.add_argument("--source", type=Path, required=True)
    running = sub.add_parser("run")
    running.add_argument("--output", type=Path, required=True)
    running.add_argument("--cache", type=Path, required=True)
    for command in (freezing, running):
        command.add_argument("--extension", type=Path, required=True)
        command.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.audit, args.parent, args.source, args.extension, args.lock)
    else:
        run(args.lock, args.extension, args.output, args.cache)


if __name__ == "__main__":
    main()
