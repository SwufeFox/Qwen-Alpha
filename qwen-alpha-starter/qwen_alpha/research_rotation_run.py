"""Run the frozen market rotation pretraining and permutation validation on CPU."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import time

import numpy as np
from .rankic import _digest, _environment, _read_json, _write_csv, _write_json
from .research_diagnostics import _experiment
from .research_market_rotation import (
    _R1, _anchor_decoder, _bottleneck_decoder, _bottleneck_loss, _encode_market,
    _hidden_assets, _inputs, _permutations, _prepare_rotation, _reconstruction_loss, _rotation_label,
)
from .research_rotation_metrics import evaluate_rotation

_TASKS = {"market-rotation-01", "market-rotation-02", "market-rotation-rebuild-01"}
_STAGE = "market_rotation"
_ARMS = ("random", "pretrained")
_ARCHITECTURES = {"financial", "market_panel"}
_OBJECTIVES = {"masked_anchor", "panel_bottleneck"}
_LABEL_FIELDS = ("fold", "date", "assets", "target")
_NATURAL_FIELDS = (*_LABEL_FIELDS, "median", *_ARMS)
_PERMUTATION_FIELDS = ("fold", "date", "permutation", "assets", "original_target", "target",
                       "original_random", "random", "original_pretrained", "pretrained")


def _protocol(spec):
    protocol = spec.get("protocol")
    coverage = spec.get("coverage_sha256")
    task = spec.get("task_id")
    if (task not in _TASKS or spec.get("stage") != _STAGE or spec.get("device") != "cpu"
            or type(spec.get("timeout_seconds")) is not int or spec["timeout_seconds"] != 600
            or not isinstance(protocol, dict) or protocol.get("task_id") != task
            or protocol.get("device") != "cpu" or protocol.get("phase") != "validation"
            or protocol.get("pretraining", {}).get("timeout_seconds") != spec["timeout_seconds"]
            or protocol.get("encoder", {}).get("architecture", "financial") not in _ARCHITECTURES
            or protocol.get("pretraining", {}).get("objective", "masked_anchor") not in _OBJECTIVES
            or not isinstance(coverage, str) or re.fullmatch(r"[0-9a-f]{64}", coverage) is None):
        raise ValueError("Use an approved frozen market rotation CPU task with its coverage digest")
    return protocol


def _normalization(data, days, window):
    # Count each observed day/asset cell once across all training windows.
    included = np.zeros(len(data.dates), dtype=bool)
    for day in days:
        included[day + 1 - window:day + 1] = True
    values = data.market[included, :, _R1]
    cells = values[data.observed[included, :, _R1] & np.isfinite(values)].astype(np.float64)
    if not len(cells):
        raise ValueError("No eligible r1 cells in the pretraining windows")
    mean, std = float(cells.mean()), float(cells.std())
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("The pretraining r1 normalization needs a finite positive scale")
    return {"feature": "r1", "mean": mean, "std": std, "unique_days": int(included.sum()),
            "eligible_cells": len(cells)}


def _standardize(windows, normalization):
    values, masks = (np.stack(items) for items in zip(*windows, strict=True))
    scaled = np.zeros(values.shape, dtype=np.float32)
    scaled[masks] = (values[masks].astype(np.float64) - normalization["mean"]) / normalization["std"]
    return scaled, masks


def _first_step_gradients(encoder):
    norms = {}
    for name, parameter in encoder.named_parameters():
        if name == "latent_query" or name.startswith(("pool.", "output_norm.")):
            gradient = parameter.grad
            norm = float(gradient.norm()) if gradient is not None else 0.0
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"First reconstruction step produced no finite nonzero gradient for {name}")
            norms[name] = norm
    return norms


def _pretrain(fold, cfg, architecture, settings, values, masks, check_budget):
    import torch

    from .encoder import FinancialEncoder, MarketPanelEncoder

    began = time.perf_counter()
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    encoder = MarketPanelEncoder(cfg) if architecture == "market_panel" else FinancialEncoder(cfg)
    random = deepcopy(encoder).eval().requires_grad_(False)
    objective = settings.get("objective", "masked_anchor")
    n_quantiles = settings.get("n_quantiles", 8)
    decoder = _bottleneck_decoder(cfg, n_quantiles) if objective == "panel_bottleneck" else _anchor_decoder(cfg)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *decoder.parameters()],
                                 lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batch_size = settings["batch_size"]
    if len(values) != settings["train_dates"] or len(values) % batch_size:
        raise ValueError("The audited training dates must cover the whole-batch pretraining schedule")
    epochs = []
    steps = 0
    for epoch in range(1, settings["epochs"] + 1):
        epoch_start = time.perf_counter()
        order = rng.permutation(len(values))
        losses, quantile_losses, transition_losses = [], [], []
        for start in range(0, len(order), batch_size):
            check_budget()
            indices = order[start:start + batch_size]
            batch_values, batch_masks = values[indices], masks[indices]
            optimizer.zero_grad(set_to_none=True)
            if objective == "panel_bottleneck":
                loss, loss_q, loss_t = _bottleneck_loss(
                    encoder, decoder, torch.from_numpy(batch_values), torch.from_numpy(batch_masks),
                    delta=settings["huber_delta"], transition_weight=settings["transition_weight"],
                    n_quantiles=n_quantiles,
                )
                quantile_losses.append(loss_q)
                transition_losses.append(loss_t)
            else:
                hidden = _hidden_assets(batch_values, batch_masks, rng)
                loss = _reconstruction_loss(encoder, decoder, torch.from_numpy(batch_values),
                                            torch.from_numpy(batch_masks), torch.from_numpy(hidden), settings["huber_delta"])
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Nonfinite reconstruction loss in {fold} at optimizer step {steps + 1}")
            loss.backward()
            if steps == 0:
                gradient_norms = _first_step_gradients(encoder)
            optimizer.step()
            steps += 1
            losses.append(loss_value)
        epoch_log = {"epoch": epoch, "optimizer_steps": steps, "mean_batch_loss": float(np.mean(losses)),
                     "elapsed_seconds": time.perf_counter() - epoch_start}
        if objective == "panel_bottleneck":
            epoch_log.update(mean_quantile_loss=float(np.mean(quantile_losses)),
                             mean_transition_loss=float(np.mean(transition_losses)))
        epochs.append(epoch_log)
        print(f"[qwen-research] Rotation {fold} epoch {epoch}: {steps} steps, "
              f"mean batch loss {epoch_log['mean_batch_loss']:.6f}", flush=True)
    encoder.eval().requires_grad_(False)
    encoder.zero_grad(set_to_none=True)
    return {"random": random, "pretrained": encoder}, {
        "optimizer_steps": steps, "epochs": epochs, "first_step_gradient_norms": gradient_norms,
        "elapsed_seconds": time.perf_counter() - began,
    }


def _probe_design(features, mean, std, active):
    return np.divide(features - mean, std, out=np.zeros_like(features), where=active)


@dataclass
class _Probe:
    intercept: float
    mean: np.ndarray
    std: np.ndarray
    active: np.ndarray
    coefficients: np.ndarray

    def predict(self, features):
        design = _probe_design(features, self.mean, self.std, self.active)
        return np.clip(self.intercept + design @ self.coefficients, -1.0, 1.0)

    def details(self):
        return {"intercept": self.intercept, "feature_mean": self.mean.tolist(), "feature_std": self.std.tolist(),
                "active_features": self.active.tolist(), "coefficients": self.coefficients.tolist()}


def _fit_probe(features, targets, median, settings):
    mean, std = features.mean(axis=0), features.std(axis=0)
    active = std >= settings["feature_scale_floor"]
    design = _probe_design(features, mean, std, active)
    gram = design.T @ design + settings["ridge_penalty"] * np.eye(design.shape[1])
    weights = np.linalg.solve(gram, design.T @ (targets - median))
    return _Probe(median, mean, std, active, weights)


def _features(encoder, values, masks):
    import torch

    with torch.inference_mode():
        tokens = _encode_market(encoder, torch.from_numpy(values), torch.from_numpy(masks))
        features = tokens.mean(dim=1).to(torch.float64).numpy()
    if not np.isfinite(features).all():
        raise RuntimeError("Market encoder emitted nonfinite probe features")
    return features


def _label(values, masks, minimum):
    target, assets = _rotation_label(values, masks, minimum)
    if target is None:
        raise ValueError("An audited rotation observation lost its eligible label")
    return target, assets


def _probe_data(data, fold, dates, day_index, normalization, minimum):
    windows = [_inputs(data, day_index[day]) for day in dates]
    values, masks = _standardize(windows, normalization)
    rows = []
    for day, (raw, observed) in zip(dates, windows, strict=True):
        target, assets = _label(raw, observed, minimum)
        rows.append({"fold": fold, "date": day, "assets": assets, "target": target})
    return values, masks, rows


def _score_fold(data, fold, dates, day_index, encoders, probes, normalization, minimum, intervention, check_budget):
    natural, permutations = [], []
    for day in dates:
        check_budget()
        raw, observed = _inputs(data, day_index[day])
        windows = [(raw, observed), *_permutations(raw, observed, day, intervention["permutations_per_date"],
                                                  intervention["seed"])]
        labels = [_label(values, masks, minimum) for values, masks in windows]
        target, assets = labels[0]
        values, masks = _standardize(windows, normalization)
        predictions = {arm: probes[arm].predict(_features(encoders[arm], values, masks)) for arm in _ARMS}
        original = {arm: float(predictions[arm][0]) for arm in _ARMS}
        natural.append({"fold": fold, "date": day, "assets": assets, "target": target,
                        "median": probes["pretrained"].intercept, **original})
        for index, (shuffled_target, shuffled_assets) in enumerate(labels[1:]):
            if shuffled_assets != assets:
                raise ValueError("Rotation permutation changed the common asset count")
            permutations.append({"fold": fold, "date": day, "permutation": index, "assets": assets,
                                 "original_target": target, "target": shuffled_target,
                                 "original_random": original["random"], "random": float(predictions["random"][index + 1]),
                                 "original_pretrained": original["pretrained"],
                                 "pretrained": float(predictions["pretrained"][index + 1])})
    return natural, permutations


def run(spec: dict, output: Path, batch: Path) -> None:
    import torch

    from .encoder import EncoderConfig

    began = time.perf_counter()
    protocol = _protocol(spec)
    coverage_digest = spec["coverage_sha256"]
    deadline = float(os.environ["QWEN_TASK_DEADLINE"])
    if not math.isfinite(deadline):
        raise ValueError("QWEN_TASK_DEADLINE must be a finite Unix timestamp")

    def check_budget():
        if time.time() >= deadline:
            raise TimeoutError("The market rotation task reached its CPU time limit")

    check_budget()
    print("[qwen-research] Recomputing the frozen market rotation coverage audit", flush=True)
    data, audit = _prepare_rotation(protocol, batch / "cache" / "coinmetrics", cached_only=False)
    if audit["status"] != "pass" or _digest(audit) != coverage_digest:
        raise ValueError("Colab input coverage differs from the approved market rotation audit")
    coverage_seconds = time.perf_counter() - began
    check_budget()

    settings = protocol["pretraining"]
    torch.set_num_threads(settings["cpu_threads"])
    torch.set_num_interop_threads(1)
    encoder_spec = protocol["encoder"]
    architecture = encoder_spec.get("architecture", "financial")
    cfg = EncoderConfig(n_features=len(encoder_spec["channels"]),
                        **{name: value for name, value in encoder_spec.items()
                           if name not in {"channels", "architecture"}})
    minimum = protocol["price_config"]["data"]["min_assets"]
    folds = audit["folds"]
    identity = {"protocol_sha256": _digest(protocol), "coverage_sha256": coverage_digest,
                "price_manifest_sha256": protocol["price_manifest_sha256"]}
    report = {"schema_version": 1, "task_id": protocol["task_id"], "stage": _STAGE, "phase": "validation", "status": "running",
              "claim_scope": protocol["claim_scope"], "config": protocol, **identity,
              "environment": _environment(torch.device("cpu"), require_transformers=False),
              "validation_scope": {fold: {"start": fold, "stop_exclusive": coverage["stop_exclusive"]}
                                   for fold, coverage in folds.items()},
              "expected_runs": [f"{fold}/{name}" for fold in folds for name in
                                ("pretraining", *(f"probe/{arm}" for arm in _ARMS))],
              "completed_runs": [], "runs": {}, "timings": {"coverage_seconds": coverage_seconds, "evaluation_seconds": {}}}
    output.mkdir(parents=True, exist_ok=True)
    _experiment(output, report, identity)
    _write_json(output / "coverage_audit.json", audit)
    _write_json(output / "data_manifest.json", data.manifest)

    day_index = {str(day): index for index, day in enumerate(data.dates)}
    natural, permutations, probe_rows = [], [], []
    for fold, coverage in folds.items():
        check_budget()
        print(f"[qwen-research] Fitting rotation fold {fold}", flush=True)
        training_days = [day_index[day] for day in coverage["pretraining_dates"]]
        normalization = _normalization(data, training_days, cfg.window)
        values, masks = _standardize([_inputs(data, day) for day in training_days], normalization)
        encoders, details = _pretrain(fold, cfg, architecture, settings, values, masks, check_budget)
        check_budget()
        encoder_path = Path("runs") / fold / "encoder.pt"
        checkpoint = output / encoder_path
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save(encoders["pretrained"].state_dict(), temporary)
        temporary.replace(checkpoint)
        run_id = f"{fold}/pretraining"
        report["runs"][run_id] = {**details, "normalization": normalization, "encoder": encoder_path.as_posix()}
        report["completed_runs"].append(run_id)
        _write_json(output / "report.json", report)

        probe_values, probe_masks, rows = _probe_data(data, fold, coverage["probe_dates"], day_index, normalization, minimum)
        probe_rows.extend(rows)
        targets = np.asarray([row["target"] for row in rows], dtype=np.float64)
        median = float(np.median(targets))
        probes = {}
        batch_size = settings["batch_size"]
        for arm in _ARMS:
            probe_start = time.perf_counter()
            batches = []
            for start in range(0, len(targets), batch_size):
                check_budget()
                stop = start + batch_size
                batches.append(_features(encoders[arm], probe_values[start:stop], probe_masks[start:stop]))
            features = np.concatenate(batches, axis=0)
            probes[arm] = _fit_probe(features, targets, median, protocol["probe"])
            run_id = f"{fold}/probe/{arm}"
            report["runs"][run_id] = {**probes[arm].details(), "elapsed_seconds": time.perf_counter() - probe_start}
            report["completed_runs"].append(run_id)
        _write_json(output / "report.json", report)

        print(f"[qwen-research] Scoring rotation fold {fold} on {len(coverage['evaluation_dates'])} dates", flush=True)
        evaluation_start = time.perf_counter()
        fold_natural, fold_permutations = _score_fold(data, fold, coverage["evaluation_dates"], day_index, encoders,
                                                      probes, normalization, minimum, protocol["intervention"], check_budget)
        natural.extend(fold_natural)
        permutations.extend(fold_permutations)
        report["timings"]["evaluation_seconds"][fold] = time.perf_counter() - evaluation_start

    check_budget()
    print("[qwen-research] Computing paired rotation metrics", flush=True)
    scoring_start = time.perf_counter()
    report.update(evaluate_rotation(natural, permutations, protocol))
    report["timings"]["scoring_seconds"] = time.perf_counter() - scoring_start
    check_budget()
    _write_csv(output / "probe_labels.csv", _LABEL_FIELDS, probe_rows)
    _write_csv(output / "natural_predictions.csv", _NATURAL_FIELDS, natural)
    _write_csv(output / "permutation_predictions.csv", _PERMUTATION_FIELDS, permutations)
    check_budget()
    report.update(status="complete", elapsed_seconds=time.perf_counter() - began)
    _write_json(output / "report.json", report)
    print(f"[qwen-research] Rotation completed in {report['elapsed_seconds']:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root)


if __name__ == "__main__":
    main()
