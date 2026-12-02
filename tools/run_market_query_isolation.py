"""Replay a frozen market readout with a separately fitted dispersion branch."""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import file_digest
from io import StringIO
from pathlib import Path
import time

import numpy as np

from verify_market_centering import _stress_targets
from verify_market_readout import _open_predictions, _resampled_dates
from qwen_alpha.rankic import _code_revision, _digest, _environment, _read_json, _write_json
from qwen_alpha.research_market_centering import _conditions, _split
from qwen_alpha.research_market_qwen import QUESTIONS, _BOUNDS, _build_numeric_readout, _fit_weighted_ridge, _predict_ridge
from qwen_alpha.research_market_rotation import _prepare_rotation
from qwen_alpha.research_market_routing import _shift_scale

NORMAL = ("fold", "date", "permutation", "assets", "question", "target", "median", "raw", "isolated")
STRESS = ("fold", "date", "family", "multiplier", "total_shift", "assets", "recent_assets", "question", "target", "raw", "isolated")
DISPERSION = QUESTIONS.index("dispersion")


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked(path: Path, expected: str) -> Path:
    if checksum(path) != expected:
        raise ValueError(f"Frozen input checksum mismatch: {path}")
    return path


def frozen_predictions(baseline: Path, seed: int, verification: dict) -> list[dict]:
    directory = baseline / f"seed-{seed}"
    with _open_predictions(directory, "predictions.csv", binary=True) as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != verification["seeds"][str(seed)]["prediction_sha256"]["predictions.csv"]:
        raise ValueError(f"Frozen prediction checksum mismatch: {directory}")
    with _open_predictions(directory, "predictions.csv") as stream:
        return list(csv.DictReader(stream))


def write_table(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(stream.getvalue().encode("utf-8"), mtime=0))


def replay_raw(path: Path, tokens, cfg, spec: dict) -> np.ndarray:
    import torch

    train = spec["training"]
    mask = np.repeat(np.arange(3)[None, :] != np.asarray(spec["routes"]["raw"])[:, None], cfg.latents, axis=1)
    model = _build_numeric_readout(cfg.width, train["numeric_heads"], segment_mask=mask, segment_count=3).eval()
    # The manifest pins this repository-owned checkpoint before deserialization.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["step"] != train["updates"] or "prediction" not in checkpoint:
        raise ValueError(f"Incomplete frozen readout: {path}")
    model.load_state_dict({**checkpoint["parameters"], **checkpoint["buffers"]}, strict=False)
    if set(checkpoint["parameters"]) != set(dict(model.named_parameters())):
        raise ValueError(f"Frozen readout parameter inventory mismatch: {path}")
    details = checkpoint["details"]
    with torch.inference_mode():
        scores = np.concatenate([model.predict_batch(part).float().numpy()
                                 for part in tokens.flatten(0, 1).split(train["inference_batch_panels"])])
    return np.clip(np.asarray(details["target_mean"]) + scores * details["target_std"], *_BOUNDS).reshape(*tokens.shape[:2], len(QUESTIONS))


def summarize(normal: list[dict], stress: list[dict], protocol: dict, gates: dict) -> dict:
    natural = sorted((r for r in normal if r["question"] == "dispersion" and int(r["permutation"]) == -1),
                     key=lambda r: (r["fold"], r["date"]))
    columns = ("raw", "isolated")
    natural_losses = np.asarray([[abs(float(r[a]) - float(r["target"])) for a in columns] for r in natural])
    means = natural_losses.mean(axis=0)
    draws = _resampled_dates([(r["fold"], r["date"]) for r in natural], protocol["inference"])
    gain_ci = np.quantile((natural_losses[:, 0] - natural_losses[:, 1])[draws].mean(axis=1), [0.025, 0.975])
    endpoints = {"natural_mae": bool(means[1] <= means[0] * gates["max_natural_mae_ratio"])}
    untouched = sum(r["question"] != "dispersion" for r in (*normal, *stress))
    endpoints["rotation_and_breadth_exact"] = all(
        str(r["raw"]).encode() == str(r["isolated"]).encode() for r in (*normal, *stress) if r["question"] != "dispersion"
    )
    stress_stats = {}
    for family in ("uneven", "missing"):
        subset = [r for r in stress if r["family"] == family and r["question"] == "dispersion"]
        anchors = {(r["fold"], r["date"]): r for r in subset if float(r["multiplier"]) == 0}
        shifted = [r for r in subset if float(r["multiplier"]) != 0]
        drift, error = [], []
        for row in shifted:
            anchor = anchors[row["fold"], row["date"]]
            if abs(float(row["target"]) - float(anchor["target"])) > 1e-12:
                raise ValueError("The offset changed the dispersion target")
            drift.append([abs(float(row[a]) - float(anchor[a])) for a in columns])
            error.append([abs(float(row[a]) - float(row["target"])) for a in columns])
        drifts = np.mean(drift, axis=0)
        errors = np.mean(error, axis=0)
        endpoints[f"{family}_null_drift"] = bool(drifts[0] > 0 and drifts[1] <= drifts[0] * gates["max_null_drift_ratio"])
        stress_stats[family] = {"shifted_rows": len(shifted), "null_drift": dict(zip(columns, drifts)),
                                "counterfactual_mae": dict(zip(columns, errors))}
    return {"natural_mae": dict(zip(columns, means)), "natural_mae_gain_ci": gain_ci.tolist(),
            "stress": stress_stats, "unchanged_prediction_fields": untouched,
            "gates": endpoints, "overall": all(endpoints.values())}


def run(spec_path: Path, study: Path, prices: Path, output: Path) -> None:
    import torch
    from qwen_alpha.encoder import EncoderConfig, MarketPanelEncoder

    spec = _read_json(spec_path)
    baseline = study / spec["baseline"]
    inputs = {name: _read_json(checked(baseline / name, digest)) for name, digest in spec["baseline_sha256"].items()}
    original = inputs["report.json"]["config"]
    evaluation = {**original, **{k: spec[k] for k in ("evaluation_offsets", "offset_daily_weights", "regression_offsets")}}
    if set(original["evaluation_offsets"] + original["regression_offsets"]) & set(spec["evaluation_offsets"]):
        raise ValueError("Use novel prespecified offset magnitudes")
    conditions = _conditions(evaluation)
    parent = study / original["parent"]
    reference = _read_json(parent / "report.json")
    if not _digest(_read_json(parent / "experiment.json")) == reference["experiment_sha256"] == original["parent_experiment_sha256"]:
        raise ValueError("Frozen encoder provenance mismatch")
    protocol = reference["config"]
    data, audit = _prepare_rotation(protocol, prices, cached_only=True)
    if audit["status"] != "pass" or _digest(audit) != reference["coverage_sha256"] or _digest(data.manifest) != protocol["price_manifest_sha256"]:
        raise ValueError("Frozen price or coverage mismatch")
    torch.set_num_threads(original["cpu_threads"])
    torch.set_num_interop_threads(1)
    start = time.perf_counter()

    def check():
        if time.perf_counter() - start >= original["timeout_seconds"]:
            raise TimeoutError("Market isolation exceeded its CPU time limit")

    output.mkdir(parents=True, exist_ok=False)
    recipe = {"config": spec, "package_sha256": _code_revision(), "runner_sha256": checksum(Path(__file__)),
              "environment": _environment(torch.device("cpu"), require_transformers=False),
              "parent_experiment_sha256": reference["experiment_sha256"], "coverage_sha256": _digest(audit),
              "price_manifest_sha256": _digest(data.manifest)}
    _write_json(output / "experiment.json", recipe)
    report = {"task_id": spec["task_id"], "config": evaluation, "phase": spec["phase"],
              "claim_scope": spec["claim_scope"], "experiment_sha256": _digest(recipe), "status": "running",
              "expected_runs": [f"{fold}/{seed}" for fold in audit["folds"] for seed in spec["seeds"]],
              "completed_runs": [], "folds": {}, "seeds": {}}
    _write_json(output / "report.json", report)
    _write_json(output / "coverage_audit.json", audit)
    encoders = {Path(item["path"]).parent.name: item for item in _read_json(parent / "checkpoint_manifest.json")}
    checkpoints = {item["path"]: item for item in inputs["checkpoint_manifest.json"]["checkpoints"]}
    cfg = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items() if k not in {"channels", "architecture"}})
    indices = {str(d): i for i, d in enumerate(data.dates)}
    draws = protocol["intervention"]["permutations_per_date"]
    minimum = protocol["price_config"]["data"]["min_assets"]
    normal_candidates, stress = {}, {seed: [] for seed in spec["seeds"]}
    for fold, dates in audit["folds"].items():
        train_dates = dates[original["train_date_split"]]
        eval_dates = dates["evaluation_dates"]
        if set(train_dates) & set(eval_dates):
            raise ValueError(f"Overlapping training and evaluation dates: {fold}")
        scale = _shift_scale(data, indices, train_dates)
        normalization = reference["runs"][f"{fold}/pretraining"]["normalization"]
        encoder = MarketPanelEncoder(cfg).eval().requires_grad_(False)
        path = checked(parent / "runs" / fold / "encoder.pt", encoders[fold]["sha256"])
        encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        common = (encoder, data, indices)
        train, labels, _, _ = _split(*common, train_dates, original["training_draws"], original["training_seed"],
                                     normalization, minimum, evaluation, None, check)
        panels, targets, assets, recent = _split(*common, eval_dates, draws, protocol["intervention"]["seed"],
                                                 normalization, minimum, evaluation, scale, check)
        train_features = train[:, :, 2 * cfg.latents:].mean(-2).numpy()
        eval_features = panels[:, :, 2 * cfg.latents:].mean(-2).numpy()
        target = labels[..., DISPERSION].numpy()
        fit = _fit_weighted_ridge(train_features, target, np.median(target[:, 0]), protocol["probe"]["ridge_penalty"],
                                  protocol["probe"]["feature_scale_floor"], 0.5)
        ridge = np.clip(_predict_ridge(eval_features, [fit])[..., 0], _BOUNDS[0][DISPERSION], _BOUNDS[1][DISPERSION])
        complete = (assets[:, 0] == len(data.assets)).tolist()
        report["folds"][fold] = {"shift_scale": scale, "fully_observed_dates": sum(complete), "ridge": fit}
        for i, day in enumerate(eval_dates):
            for j in range(draws + 1):
                normal_candidates[fold, day, j - 1] = float(ridge[i, j])
        stress_panels = [(0, "uneven", 0.0), *((draws + 1 + j, family, m) for j, (family, m) in enumerate(conditions))]
        for seed in spec["seeds"]:
            key = f"runs/{seed}/{fold}/raw/resume.pt"
            raw = replay_raw(checked(baseline / key, checkpoints[key]["sha256"]), panels, cfg, original)
            for i, day in enumerate(eval_dates):
                for j, family, multiplier in stress_panels:
                    if family == "uneven" and not complete[i]:
                        continue
                    for q, question in enumerate(QUESTIONS):
                        pred = float(raw[i, j, q])
                        stress[seed].append({"fold": fold, "date": day, "family": family, "multiplier": multiplier,
                                             "total_shift": multiplier * scale, "assets": int(assets[i, j]),
                                             "recent_assets": int(recent[i, j]), "question": question,
                                             "target": float(targets[i, j, q]), "raw": pred,
                                             "isolated": float(ridge[i, j]) if q == DISPERSION else pred})
            report["completed_runs"].append(f"{fold}/{seed}")
        print(f"[qwen-isolation] {fold}: {len(train_dates)} train dates, {len(eval_dates)} evaluation dates", flush=True)
    for seed in spec["seeds"]:
        folder = output / f"seed-{seed}"
        folder.mkdir()
        normal = []
        for row in frozen_predictions(baseline, seed, inputs["verification.json"]):
            key = row["fold"], row["date"], int(row["permutation"])
            normal.append({**{k: row[k] for k in NORMAL[:-1]},
                           "isolated": normal_candidates[key] if row["question"] == "dispersion" else row["raw"]})
        write_table(folder / "predictions.csv.gz", NORMAL, normal)
        write_table(folder / "stress.csv.gz", STRESS, stress[seed])
        report["seeds"][str(seed)] = summarize(normal, stress[seed], protocol, spec["gates"])
    report.update(status="complete", all_seed_gate=all(x["overall"] for x in report["seeds"].values()),
                  elapsed_seconds=time.perf_counter() - start)
    _write_json(output / "report.json", report)


def verify(output: Path, study: Path, prices: Path) -> dict:
    report = _read_json(output / "report.json")
    recipe = _read_json(output / "experiment.json")
    if report["status"] != "complete" or report["completed_runs"] != report["expected_runs"] or _digest(recipe) != report["experiment_sha256"]:
        raise ValueError("Incomplete isolation evidence")
    spec = recipe["config"]
    baseline = study / spec["baseline"]
    frozen = _read_json(checked(baseline / "verification.json", spec["baseline_sha256"]["verification.json"]))
    protocol = _read_json(study / report["config"]["parent"] / "report.json")["config"]
    targets, error = _stress_targets(report, protocol, prices)
    fully_observed = {(fold, day) for (fold, day, _, family, _), (_, _, n, _) in targets.items()
                      if family == "uneven" and n == len(protocol["price_config"]["data"]["assets"])}
    targets = {k: v for k, v in targets.items() if k[3] == "missing" or k[:2] in fully_observed}
    result = {}
    for seed in spec["seeds"]:
        folder = output / f"seed-{seed}"
        archived = frozen_predictions(baseline, seed, frozen)
        with _open_predictions(folder, "predictions.csv") as stream:
            normal = list(csv.DictReader(stream))
        natural = {}
        for row, old in zip(normal, archived, strict=True):
            if any(row[k] != old[k] for k in NORMAL[:-1]):
                raise ValueError("An archived natural or permutation prediction changed")
            if int(row["permutation"]) == -1:
                natural[row["fold"], row["date"], row["question"]] = old
        with _open_predictions(folder, "stress.csv") as stream:
            shifted = list(csv.DictReader(stream))
        seen = set()
        for row in shifted:
            key = row["fold"], row["date"], row["question"], row["family"], float(row["multiplier"])
            if key in seen:
                raise ValueError(f"Duplicate shift row: {key}")
            seen.add(key)
            if key[3:] == ("uneven", 0.0) and key[:2] in fully_observed:
                old = natural[key[:3]]
                label, amount, assets, recent = float(old["target"]), 0.0, int(old["assets"]), int(old["assets"])
            else:
                label, amount, assets, recent = targets[key]
            if abs(float(row["target"]) - label) > 1e-12 or (float(row["total_shift"]), int(row["assets"]), int(row["recent_assets"])) != (amount, assets, recent):
                raise ValueError(f"Independent shift row mismatch: {key}")
        anchors = {(*key, "uneven", 0.0) for key in natural if key[:2] in fully_observed}
        if seen != targets.keys() | anchors:
            raise ValueError("Incomplete isolation stress coverage")
        metrics = summarize(normal, shifted, protocol, spec["gates"])
        if metrics != report["seeds"][str(seed)] or not metrics["gates"]["rotation_and_breadth_exact"]:
            raise ValueError(f"Isolation metrics or preserved prediction fields mismatch: {seed}")
        result[str(seed)] = {"normal_rows": len(normal), "stress_rows": len(shifted), "gates": metrics["gates"]}
    if report["all_seed_gate"] != all(all(seed["gates"].values()) for seed in result.values()):
        raise ValueError("Isolation aggregate gate mismatch")
    return {"status": "pass", "max_independent_centered_input_error": error, "seeds": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--study", type=Path, default=Path("experiments/market-understanding"))
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.study / "specs/market-query-isolation-01.json", args.study, args.prices, args.output)
    else:
        _write_json(args.output / "verification.json", verify(args.output, args.study, args.prices))


if __name__ == "__main__":
    main()
