"""Prepare, benchmark and run forward RankIC experiments."""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
import time
import traceback

import numpy as np

from .market import prepare_market
from .rankic_data import FoldInputs, make_folds
from .reporting import evaluate_predictions


COMPARISONS = (
    ("pretraining_vs_numeric", "numeric_transformer", "joint", "pretrained_qwen", "joint"),
    ("pretraining_vs_random", "random_qwen", "joint", "pretrained_qwen", "joint"),
    ("explicit_alpha", "numeric_transformer", "market", "numeric_transformer", "joint"),
    ("market_in_addition_to_alpha", "numeric_transformer", "alpha", "numeric_transformer", "joint"),
    ("same_information_native_vs_text", "text_qwen_full", "joint", "native_qwen_small", "joint"),
    ("same_token_limit_native_vs_text", "text_qwen_summary", "joint", "pretrained_qwen", "joint"),
)
PREDICTION_FIELDS = ("fold", "scope", "date", "factor", "family", "seed", "model", "view",
                     "target", "prediction", "assets", "label_end", "label_available")


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _record(path, event, **fields):
    with path.open("a", encoding="utf-8") as handle:
        entry = {"event": event, "utc": datetime.now(timezone.utc).isoformat(), **fields}
        handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _code_revision():
    root = Path(__file__).parent
    return _digest({path.name: sha256(path.read_bytes()).hexdigest() for path in root.glob("*.py")})


def _load_config(path):
    config = _read_json(path)
    data, split, enc, training = (config[key] for key in ("data", "split", "encoder", "training"))
    boundaries = [data["start"], *split["validation_starts"], split["test_start"], data["end"]]
    if (not split["validation_starts"] or boundaries != sorted(set(boundaries))
            or any(date.fromisoformat(day).isoformat() != day for day in boundaries)):
        raise ValueError("Use increasing ISO dates with at least one validation fold and a later test start")
    if not 0 <= data["decision_hour"] < 24 or data["snapshot_lag_hours"] < 0:
        raise ValueError("Use a UTC decision hour between 0 and 23 and a nonnegative snapshot lag")
    if not 2 <= data["min_assets"] <= len(data["assets"]):
        raise ValueError("min_assets must be between 2 and the asset count")
    if (min(enc.values()) < 1 or enc["window"] < 2
            or enc["window"] % enc["patch"] or enc["width"] % enc["heads"]):
        raise ValueError("Use a window >=2 divisible by patch and a width divisible by heads")
    if (split["gap_days"] < 0 or any(split[key] is not None and split[key] < 1
                                     for key in ("max_train_dates", "max_eval_dates"))):
        raise ValueError("Use a nonnegative gap and positive date caps")
    if (min(training[key] for key in ("epochs", "holdout_epochs", "patience", "microbatch", "batch_size",
                                      "learning_rate", "projector_lr", "huber_delta", "ridge_penalty", "gpu_hours")) <= 0
            or training["microbatch"] > training["batch_size"] or training["weight_decay"] < 0):
        raise ValueError("Use positive training sizes and budget, with microbatch <= batch_size")
    if not config["seeds"] or len(config["seeds"]) != len(set(config["seeds"])) or min(config["seeds"]) < 0:
        raise ValueError("Use unique nonnegative training seeds")
    methods = [tuple(method) for method in config["methods"]]
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("Provide a nonempty list of distinct [model, view] methods")
    for field in ("data_csv", "universe_csv"):
        if data[field] is not None:
            data[field] = str((path.parent / data[field]).resolve())
    return config


def _market(config, cache, phase, *, include_close=False):
    section = config["data"]
    return prepare_market(
        cache=cache, data_csv=Path(section["data_csv"]) if section["data_csv"] else None,
        universe_csv=Path(section["universe_csv"]) if section["universe_csv"] else None,
        assets=section["assets"], start=section["start"],
        end=config["split"]["test_start"] if phase == "validation" else section["end"],
        decision_hour=section["decision_hour"], snapshot_lag_hours=section["snapshot_lag_hours"],
        window=config["encoder"]["window"], min_assets=section["min_assets"],
        include_close=include_close,
    )


def _inventory(folds, data):
    rows = data.samples

    def counts(indices):
        return {"samples": len(indices), "dates": len(np.unique(rows.day[indices]))}

    return [{"fold": fold.name, "train": counts(fold.train),
             "evaluate": {scope: counts(ids) for scope, ids in fold.evaluate.items()}}
            for fold in folds]


def _environment(device, *, require_transformers=True):
    import torch

    try:
        transformers = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        if require_transformers:
            raise
        transformers = None

    return {"python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "transformers": transformers,
            "cuda": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def _settings_for_model(config):
    from .rankic_models import ALL_MODELS, SMALL_MODELS

    text = config["text"]
    enc = config["encoder"]
    for name, view in config["methods"]:
        if name not in ALL_MODELS or view not in {"joint", "market", "alpha"}:
            raise ValueError(f"Unknown method [{name}, {view}]")
        if name in SMALL_MODELS and (not 1 <= text["small_window"] <= enc["window"]
                or text["small_window"] % enc["patch"] or not 1 <= text["small_assets"] <= len(config["data"]["assets"])
                or not 0 <= text["decimals"] <= 6 or text["max_full_tokens"] < 1):
            raise ValueError("The small text track needs a smaller patch-aligned panel and a valid precision and token limit")


def _prediction_records(data, fold, method, seed, predictions):
    model, view = method
    samples = data.samples
    results = []
    for scope, values in predictions.items():
        for row, prediction in zip(fold.evaluate[scope], values, strict=True):
            index = samples.day[row]
            factor = data.candidates[samples.factor[row]]
            results.append({
                "fold": fold.name, "scope": scope, "date": str(data.dates[index]),
                "factor": factor.name, "family": factor.family, "seed": seed, "model": model, "view": view,
                "target": float(samples.target[row]), "prediction": float(prediction),
                "assets": int(samples.asset_count[row]), "label_end": str(samples.label_end[row]),
                "label_available": str(samples.label_available[row]),
            })
    return results


class BudgetExhausted(RuntimeError):
    pass


def _budget_consumed(events):
    if not events.exists():
        return 0.0
    with events.open(encoding="utf-8") as handle:
        return sum(json.loads(line).get("gpu_seconds", 0.0) for line in handle if line.strip())


def _run(args, config, cache):
    import torch
    from .rankic_fit import fit
    from .rankic_models import CHEAP_MODELS

    _settings_for_model(config)
    device = torch.device(args.device)
    environment = _environment(device)
    phase = "test" if args.lock else "validation"
    code = _code_revision()
    output = args.output
    ledger = output / "events.jsonl"
    budget_ledger = args.budget_log or ledger
    budget_ledger.parent.mkdir(parents=True, exist_ok=True)
    protocol = _read_json(args.lock) if args.lock else None
    if protocol:
        frozen, lock_hash = protocol["locked"], protocol["sha256"]
        if _digest(frozen) != lock_hash or frozen["config"] != config or frozen["code_sha256"] != code:
            raise ValueError("The holdout lock, experiment config or code differs from its frozen version")
        if frozen["environment"] != environment:
            raise ValueError("The runtime differs from the frozen validation runtime")
        _record(output / "holdout_access.jsonl", "requested", lock_sha256=lock_hash)
    data = _market(config, cache, phase)
    if protocol and _digest(data.manifest["source"]) != _digest(frozen["source"]):
        raise ValueError("Holdout source files differ from the frozen source hashes")
    folds = make_folds(data, config, phase)
    methods = [tuple(method) for method in config["methods"]]
    inventory = _inventory(folds, data)
    experiment = {"phase": phase, "config": config, "source": data.manifest["source"],
                  "code_sha256": code, "environment": environment, "folds": inventory,
                  "lock_sha256": protocol["sha256"] if protocol else None}
    identity = _digest(experiment)
    experiment_path = output / "experiment.json"
    if experiment_path.exists() and _digest(_read_json(experiment_path)) != identity:
        raise ValueError("Output already contains a different experiment; choose a new results directory")
    _write_json(experiment_path, experiment)
    _write_json(output / "data_manifest.json", data.manifest)
    if protocol:
        _write_json(output / "holdout_lock.json", protocol)
        _record(output / "holdout_access.jsonl", "opened", lock_sha256=protocol["sha256"], experiment_sha256=identity)
    budget = config["training"]["gpu_hours"] * 3600
    consumed = _budget_consumed(budget_ledger)
    rows, completed, expected, failures = [], [], [], []
    for fold in folds:
        inputs = FoldInputs(data, fold)
        fold_directory = output / "runs" / fold.name
        fold_directory.mkdir(parents=True, exist_ok=True)
        _write_json(fold_directory / "normalization.json", inputs.normalization)
        baselines = {}
        for method in methods:
            name, view = method
            for seed in config["seeds"]:
                identifier = f"{fold.name}/{name}-{view}-{seed}"
                expected.append(identifier)
                directory = output / "runs" / identifier
                directory.mkdir(parents=True, exist_ok=True)
                result_path = directory / "result.json"
                if result_path.exists():
                    result = _read_json(result_path)
                    if result["experiment_sha256"] != identity:
                        raise ValueError(f"Stale run result at {result_path}")
                    rows.extend(result["predictions"])
                    completed.append(identifier)
                    print(f"Reused {identifier}", flush=True)
                    continue
                on_gpu = device.type == "cuda" and name not in CHEAP_MODELS
                if on_gpu and consumed >= budget:
                    failures.append({"run": identifier, "error": "GPU budget exhausted"})
                    continue
                started = time.perf_counter()

                def check_budget():
                    if on_gpu and consumed + time.perf_counter() - started >= budget:
                        raise BudgetExhausted("GPU budget exhausted")

                _record(ledger, "started", run=identifier)
                print(f"Running {identifier}", flush=True)
                try:
                    if method not in baselines:
                        output_pair = fit(method, inputs, fold, config, seed, device, phase, directory, check_budget)
                        if name in CHEAP_MODELS:
                            baselines[method] = output_pair
                    else:
                        values, details = baselines[method]
                        output_pair = values, {**details, "reused_baseline": True, "elapsed_seconds": 0.0}
                    values, details = output_pair
                    predictions = _prediction_records(data, fold, method, seed, values)
                    _write_json(result_path, {"experiment_sha256": identity, "run": identifier,
                                             "fit": details, "predictions": predictions})
                    rows.extend(predictions)
                    completed.append(identifier)
                    event, error = "completed", None
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    event = "failed"
                    failures.append({"run": identifier, "error": error})
                    (directory / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    print(f"{identifier}: {error}", flush=True)
                seconds = time.perf_counter() - started if on_gpu else 0.0
                consumed += seconds
                _record(ledger, event, run=identifier, gpu_seconds=seconds, error=error)
                if on_gpu and budget_ledger != ledger:
                    _record(budget_ledger, event, phase=phase, run=identifier, gpu_seconds=seconds)
                if on_gpu:
                    torch.cuda.empty_cache()
    compared = [comparison for comparison in COMPARISONS
                if tuple(comparison[1:3]) in methods and tuple(comparison[3:5]) in methods]
    report = evaluate_predictions(rows, comparisons=compared, **config["inference"])
    if phase == "validation":
        report["comparisons"] = [entry for entry in report["comparisons"] if entry["scope"] == "seen"]
    complete = len(completed) == len(expected)
    if not complete:
        for comparison in report["comparisons"]:
            if comparison["status"] in {"engineering_support", "not_worth_continuing_under_budget"}:
                comparison.update(status="inconclusive", reason="The planned run inventory is incomplete.",
                                  supports_at_least_five_percent=False)
    report.update(phase=phase, claim_scope="exploratory", experiment_sha256=identity,
                  expected_runs=expected, completed_runs=completed, failures=failures,
                  status="complete" if complete else "incomplete", gpu_hours_consumed=consumed / 3600)
    _write_json(output / "report.json", report)
    _write_csv(output / "predictions.csv", PREDICTION_FIELDS, rows)
    _write_csv(output / "metrics.csv", ("fold", "scope", "model", "view", "status", "mae", "n_rows", "n_dates",
                                         "n_seeds", "seed_mae_sd", "reason"), report["metrics"])
    if protocol:
        _record(output / "holdout_access.jsonl", "finished", lock_sha256=protocol["sha256"], complete=complete)
    print(f"{len(completed)}/{len(expected)} runs saved | {output / 'report.json'}", flush=True)
    if not complete:
        raise SystemExit(1)


def _benchmark(args, config, cache):
    import torch
    from .rankic_fit import benchmark
    from .rankic_models import CHEAP_MODELS

    _settings_for_model(config)
    if args.warmup < 1 or args.steps < 1:
        raise ValueError("Benchmark warmup and measured steps must be positive")
    device = torch.device(args.device)
    data = _market(config, cache, "validation")
    folds = make_folds(data, config, "validation")
    methods = [tuple(method) for method in config["methods"] if method[0] not in CHEAP_MODELS]
    if args.models:
        missing = set(args.models) - {method[0] for method in methods}
        if missing:
            raise ValueError(f"Benchmark methods must be enabled in the config: {sorted(missing)}")
        methods = [method for method in methods if method[0] in args.models]
    selected = {}
    for name, view in methods:
        if view == "joint" or name not in selected:
            selected[name] = view
    if not selected:
        raise ValueError("Enable at least one model with optimizer steps")
    environment = _environment(device)
    artifact_path = args.output / "benchmark.json"
    signature = {"config_sha256": _digest(config), "code_sha256": _code_revision(),
                 "environment": environment, "source_sha256": _digest(data.manifest["source"]),
                 "methods": list(selected), "steps": args.steps, "warmup": args.warmup}
    if artifact_path.exists():
        previous = _read_json(artifact_path)
        if previous["signature"] == signature:
            print(json.dumps(previous, indent=2))
            return
    inputs = FoldInputs(data, folds[0])
    results = []
    budget_ledger = args.budget_log or args.output / "events.jsonl"
    budget_ledger.parent.mkdir(parents=True, exist_ok=True)
    budget_seconds = config["training"]["gpu_hours"] * 3600
    consumed = _budget_consumed(budget_ledger)
    sample_epochs = sum(len(fold.train) for fold in folds) * len(config["seeds"]) * config["training"]["epochs"]
    for name, view in selected.items():
        started = time.perf_counter()

        def check_budget():
            if device.type == "cuda" and consumed + time.perf_counter() - started >= budget_seconds:
                raise BudgetExhausted("GPU budget exhausted during benchmark")

        check_budget()
        try:
            result = benchmark((name, view), inputs, folds[0], config, device,
                               steps=args.steps, warmup=args.warmup, seed=config["seeds"][0], check_budget=check_budget)
        finally:
            if device.type == "cuda":
                seconds = time.perf_counter() - started
                consumed += seconds
                _record(budget_ledger, "benchmark", model=name, gpu_seconds=seconds)
        count = sum(method_name == name for method_name, _ in methods)
        result["projected_train_hours"] = count * sample_epochs / result["samples_per_second"] / 3600
        results.append(result)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    artifact = {"signature": signature, "results": results, "gpu_hours_consumed": consumed / 3600,
                "projected_train_hours": sum(result["projected_train_hours"] for result in results),
                "budget_hours": config["training"]["gpu_hours"],
                "projection_scope": "Upper epoch count on validation folds for measured methods; excludes downloads and evaluation"}
    _write_json(artifact_path, artifact)
    print(json.dumps(artifact, indent=2))


def _freeze(args, config):
    experiment = _read_json(args.validation_run / "experiment.json")
    report = _read_json(args.validation_run / "report.json")
    validation_identity = _digest(experiment)
    expected_config = experiment["config"]
    expected_config["training"]["holdout_epochs"] = config["training"]["holdout_epochs"]
    if (experiment["phase"] != "validation" or report["status"] != "complete"
            or report["experiment_sha256"] != validation_identity
            or expected_config != config or experiment["code_sha256"] != _code_revision()):
        raise ValueError("Freeze requires a completed validation run with identical code and config, except holdout_epochs")
    locked = {"config": config, "source": experiment["source"], "code_sha256": experiment["code_sha256"],
              "environment": experiment["environment"], "validation_run_sha256": report["experiment_sha256"]}
    body = {"locked": locked, "sha256": _digest(locked), "frozen_utc": datetime.now(timezone.utc).isoformat()}
    path = args.output / "holdout_lock.json"
    if path.exists():
        previous = _read_json(path)
        if previous["sha256"] != body["sha256"] or _digest(previous["locked"]) != previous["sha256"]:
            raise ValueError("Output already contains a different or invalid holdout lock")
    else:
        _write_json(path, body)
    print(f"Frozen {body['sha256']} | {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache/coinmetrics"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--budget-log", type=Path, help="share elapsed GPU budget across stages")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="prepare validation-era data and audit the split inventory")
    bench = commands.add_parser("benchmark", help="measure complete optimizer steps on validation-era data")
    bench.add_argument("--models", nargs="+")
    bench.add_argument("--warmup", type=int, default=1)
    bench.add_argument("--steps", type=int, default=3)
    run = commands.add_parser("run", help="train and evaluate a forward comparison")
    run.add_argument("--lock", type=Path, help="open the frozen holdout instead of running validation")
    freeze = commands.add_parser("freeze", help="lock the validation configuration before test access")
    freeze.add_argument("--validation-run", type=Path, required=True)
    args = parser.parse_args()
    config = _load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        data = _market(config, args.cache, "validation")
        inventory = _inventory(make_folds(data, config, "validation"), data)
        _write_json(args.output / "data_manifest.json", data.manifest)
        _write_json(args.output / "folds.json", inventory)
        print(json.dumps(inventory, indent=2))
    elif args.command == "benchmark":
        _benchmark(args, config, args.cache)
    elif args.command == "freeze":
        _freeze(args, config)
    else:
        _run(args, config, args.cache)


if __name__ == "__main__":
    main()
