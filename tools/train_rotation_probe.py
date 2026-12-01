"""Refit matched frozen rotation probes using training-only asset permutations."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np

from verify_research_results import read_rows, verify_receipt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))

from qwen_alpha.rankic import _digest, _environment, _read_json, _write_csv, _write_json
from qwen_alpha.research_diagnostics import _experiment
from qwen_alpha.research_market_rotation import _inputs, _permutations, _prepare_rotation
from qwen_alpha.research_rotation_metrics import evaluate_rotation
from qwen_alpha.research_rotation_run import (
    _NATURAL_FIELDS, _PERMUTATION_FIELDS, _Probe, _features, _label, _probe_design,
    _score_fold, _standardize,
)


def fit_probe(features, targets, median, settings, natural_weight):
    """Give natural and permuted panels half the loss weight each, with unit weight per date."""
    draws = features.shape[1] - 1
    weights = np.full(draws + 1, (1 - natural_weight) / draws)
    weights[0] = natural_weight
    mean = np.average(features, axis=1, weights=weights).mean(axis=0)
    variance = np.average(np.square(features - mean), axis=1, weights=weights).mean(axis=0)
    std = np.sqrt(variance)
    active = std >= settings["feature_scale_floor"]
    scale = np.sqrt(weights)
    design = (_probe_design(features, mean, std, active) * scale[None, :, None]).reshape(-1, len(mean))
    residual = ((targets - median) * scale).ravel()
    gram = design.T @ design + settings["ridge_penalty"] * np.eye(len(mean))
    return _Probe(median, mean, std, active, np.linalg.solve(gram, design.T @ residual))


def check_rows(actual, path, fields, extra=()):
    for row, parent in zip(actual, read_rows(path), strict=True):
        if any(str(row[key]) != parent[key] for key in fields):
            raise ValueError(f"Evaluation row identity differs from the parent: {row['date']}")
        for key in extra:
            if abs(row[key] - float(parent[key])) > 1e-12:
                raise ValueError(f"Evaluation target differs from the parent: {row['date']}/{key}")


def run(spec_path: Path, cache: Path, checkpoint_root: Path, output: Path) -> None:
    import torch

    from qwen_alpha.encoder import EncoderConfig, MarketPanelEncoder

    started = time.perf_counter()
    spec = _read_json(spec_path)
    parent = spec_path.parent.parent / spec["parent"]
    if output.exists():
        raise ValueError("Use a fresh result directory")
    verify_receipt(parent)
    parent_report = _read_json(parent / "report.json")
    parent_recipe = _read_json(parent / "experiment.json")
    if _digest(parent_recipe) != spec["parent_experiment_sha256"] or parent_report["experiment_sha256"] != _digest(parent_recipe):
        raise ValueError("Parent experiment digest differs from the specification")
    protocol = parent_report["config"]
    torch.set_num_threads(spec["cpu_threads"])
    data, audit = _prepare_rotation(protocol, cache, cached_only=True)
    if audit["status"] != "pass" or _digest(audit) != parent_report["coverage_sha256"]:
        raise ValueError("Recomputed local coverage differs from the parent")
    cfg = EncoderConfig(n_features=1, **{key: value for key, value in protocol["encoder"].items()
                                        if key not in {"architecture", "channels"}})
    checkpoints = _read_json(parent / "checkpoint_manifest.json")
    minimum = protocol["price_config"]["data"]["min_assets"]
    indices = {str(day): i for i, day in enumerate(data.dates)}
    report = {"task_id": spec["task_id"], "stage": "market_rotation_probe", "phase": "validation",
              "claim_scope": protocol["claim_scope"], "status": "running", "config": spec,
              "environment": _environment(torch.device("cpu"), require_transformers=False),
              "expected_runs": [f"{fold}/{arm}" for fold in audit["folds"] for arm in ("random", "pretrained")],
              "completed_runs": [], "runs": {}}
    output.mkdir(parents=True, exist_ok=False)
    _experiment(output, report, {"parent_experiment_sha256": spec["parent_experiment_sha256"],
                                 "coverage_sha256": _digest(audit),
                                 "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
    natural, permutations = [], []
    for fold, coverage in audit["folds"].items():
        torch.manual_seed(protocol["pretraining"]["seed"])
        random = MarketPanelEncoder(cfg).eval().requires_grad_(False)
        pretrained = deepcopy(random)
        checkpoint_name = f"results/{parent.name}/runs/{fold}/encoder.pt"
        entry = next(entry for entry in checkpoints if entry["path"] == checkpoint_name)
        checkpoint = checkpoint_root / checkpoint_name
        payload = checkpoint.read_bytes()
        if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {fold}")
        pretrained.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        normalization = parent_report["runs"][f"{fold}/pretraining"]["normalization"]
        targets = []
        features = {"random": [], "pretrained": []}
        for day in coverage["probe_dates"]:
            raw, mask = _inputs(data, indices[day])
            windows = [(raw, mask), *_permutations(raw, mask, day, spec["training_draws"], spec["training_seed"])]
            targets.append([_label(values, observed, minimum)[0] for values, observed in windows])
            values, observed = _standardize(windows, normalization)
            for arm, encoder in (("random", random), ("pretrained", pretrained)):
                features[arm].append(_features(encoder, values, observed))
        targets = np.asarray(targets)
        median = float(np.median(targets[:, 0]))
        probes = {arm: fit_probe(np.stack(rows), targets, median, protocol["probe"], spec["natural_weight_per_date"])
                  for arm, rows in features.items()}
        for arm, probe in probes.items():
            run_id = f"{fold}/{arm}"
            report["runs"][run_id] = probe.details()
            report["completed_runs"].append(run_id)
        rows, draws = _score_fold(data, fold, coverage["evaluation_dates"], indices,
                                 {"random": random, "pretrained": pretrained}, probes, normalization,
                                 minimum, protocol["intervention"], lambda: None)
        natural.extend(rows)
        permutations.extend(draws)
        print(f"[qwen-research] Refit and scored {fold}: {len(rows)} days", flush=True)
    check_rows(natural, parent / "natural_predictions.csv", ("fold", "date", "assets"), ("target", "median"))
    check_rows(permutations, parent / "permutation_predictions.csv", ("fold", "date", "assets", "permutation"),
               ("original_target", "target"))
    report.update(evaluate_rotation(natural, permutations, protocol))
    _write_csv(output / "natural_predictions.csv", _NATURAL_FIELDS, natural)
    _write_csv(output / "permutation_predictions.csv", _PERMUTATION_FIELDS, permutations)
    report.update(status="complete", elapsed_seconds=time.perf_counter() - started)
    _write_json(output / "report.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "cache", "checkpoint-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.spec, args.cache, args.checkpoint_root, args.output)


if __name__ == "__main__":
    main()
