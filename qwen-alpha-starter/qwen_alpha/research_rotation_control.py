"""Compare three supervised encoder arms on matched market rotation panels."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np

from .market import _ranks
from .rankic import _digest, _environment, _read_json, _write_csv, _write_json
from .research_diagnostics import _experiment
from .research_market_rotation import _common_assets, _encode_market, _inputs, _permutations, _prepare_rotation
from .research_rotation_metrics import evaluate_rotation_control
from .research_rotation_run import _label, _normalization, _standardize

_STAGE = "market_rotation_control"
_ARMS = {
    "temporal_cross_full": {"order": ["temporal", "cross_assets"], "pool_patches": "all"},
    "temporal_cross_last": {"order": ["temporal", "cross_assets"], "pool_patches": "last"},
    "cross_temporal_last": {"order": ["cross_assets", "temporal"], "pool_patches": "last"},
}
_PANEL_ARMS = {
    "panel_neither": {"architecture": "market_panel", "cs_norm": False, "bilinear_temporal": False},
    "panel_cs_only": {"architecture": "market_panel", "cs_norm": True, "bilinear_temporal": False},
    "panel_bi_only": {"architecture": "market_panel", "cs_norm": False, "bilinear_temporal": True},
    "panel_cs_and_bi": {"architecture": "market_panel", "cs_norm": True, "bilinear_temporal": True},
}
_APPROVED_ARMS = {
    "market-rotation-control-01": _ARMS,
    "market-rotation-control-02": _PANEL_ARMS,
}
_LABEL_FIELDS = ("fold", "date", "assets", "target")


def _field_names(arms):
    scored = (*arms, "analytic")
    natural_fields = (*_LABEL_FIELDS, "median", *scored)
    permutation_fields = ("fold", "date", "permutation", "assets", "original_target", "target",
                          *(field for arm in scored for field in (f"original_{arm}", arm)))
    return natural_fields, permutation_fields


def _check_spec(spec):
    protocol, training = spec["protocol"], spec["training"]
    task = spec.get("task_id")
    if (task not in _APPROVED_ARMS or spec["stage"] != _STAGE or spec["device"] != "cpu"
            or spec["phase"] != protocol["phase"] or spec["claim_scope"] != protocol["claim_scope"]
            or spec["timeout_seconds"] != protocol["pretraining"]["timeout_seconds"]
            or _digest(protocol) != spec["rotation_protocol_sha256"] or spec["arms"] != _APPROVED_ARMS[task]
            or training["train_dates"] != protocol["pretraining"]["train_dates"]
            or training["loss"] != "mse" or training["readout"] != "linear_on_latent_mean"):
        raise ValueError("Use an approved frozen market rotation architecture control")


def _analytic(returns, observed, patch):
    assets = _common_assets(returns, observed)
    ranks = np.stack([_ranks(values[:, assets].sum(0, dtype=np.float64))
                      for values in (returns[-2 * patch:-patch], returns[-patch:])])
    ranks -= ranks.mean(axis=1, keepdims=True)
    ranks /= np.linalg.norm(ranks, axis=1, keepdims=True)
    return float(np.clip((ranks[0] * ranks[1]).sum(), -1, 1))


def _predict(model, values, masks):
    encoder, readout = model
    z = _encode_market(encoder, values, masks)
    return readout(z.mean(dim=1)).squeeze(-1)


def _fit(cfg, arm, arm_spec, settings, values, masks, targets, check_budget):
    import torch
    from torch import nn

    from .encoder import FinancialEncoder, MarketPanelEncoder, _LastPatchEncoder

    started = time.perf_counter()
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    if arm_spec.get("architecture") == "market_panel":
        encoder = MarketPanelEncoder(cfg, cs_norm=arm_spec["cs_norm"],
                                     bilinear_temporal=arm_spec["bilinear_temporal"])
    else:
        encoder = (FinancialEncoder(cfg) if arm == "temporal_cross_full"
                   else _LastPatchEncoder(cfg, cross_assets_first=arm == "cross_temporal_last"))
    readout = nn.Linear(cfg.width, 1)
    model = encoder, readout
    optimizer = torch.optim.AdamW([*encoder.parameters(), *readout.parameters()],
                                 lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batch = settings["batch_size"]
    epochs = []
    for epoch in range(settings["epochs"]):
        order = rng.permutation(len(targets))
        losses = []
        for start in range(0, len(order), batch):
            check_budget()
            index = order[start:start + batch]
            optimizer.zero_grad(set_to_none=True)
            prediction = _predict(model, values[index], masks[index])
            loss = nn.functional.mse_loss(prediction, targets[index])
            error = float(loss.detach())
            if not math.isfinite(error):
                raise FloatingPointError(f"Nonfinite supervised rotation loss for {arm} in epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            losses.append(error)
        epochs.append(float(np.mean(losses)))
    encoder.eval().requires_grad_(False)
    readout.eval().requires_grad_(False)
    with torch.inference_mode():
        predictions = torch.cat([_predict(model, value, mask).clamp(-1, 1)
                                 for value, mask in zip(values.split(batch), masks.split(batch), strict=True)])
    return model, {"epochs_mse": epochs, "optimizer_steps": len(epochs) * (len(targets) // batch),
                   "train_mae": float((predictions - targets).abs().mean()),
                   "parameters": sum(parameter.numel() for module in model for parameter in module.parameters()),
                   "elapsed_seconds": time.perf_counter() - started}


def _score_fold(data, fold, dates, indices, models, median, normalization, protocol, check_budget):
    import torch

    natural, permutations = [], []
    minimum = protocol["price_config"]["data"]["min_assets"]
    settings = protocol["intervention"]
    patch = protocol["encoder"]["patch"]
    with torch.inference_mode():
        for day in dates:
            check_budget()
            raw, observed = _inputs(data, indices[day])
            windows = [(raw, observed), *_permutations(raw, observed, day, settings["permutations_per_date"], settings["seed"])]
            labels = [_label(values, masks, minimum) for values, masks in windows]
            target, assets = labels[0]
            values, masks = map(torch.from_numpy, _standardize(windows, normalization))
            predictions = {arm: _predict(model, values, masks).clamp(-1, 1).tolist()
                           for arm, model in models.items()}
            predictions["analytic"] = [_analytic(values, masks, patch) for values, masks in windows]
            if any(abs(prediction - label) > 1e-12 for prediction, (label, _) in zip(predictions["analytic"], labels, strict=True)):
                raise ValueError(f"Analytic rank products differ from the rotation labels on {day}")
            original = {arm: values[0] for arm, values in predictions.items()}
            natural.append({"fold": fold, "date": day, "assets": assets, "target": target, "median": median, **original})
            reference = {f"original_{arm}": value for arm, value in original.items()}
            for draw, (label, count) in enumerate(labels[1:]):
                if count != assets:
                    raise ValueError(f"Permutation changed the common asset count on {day}")
                permutations.append({"fold": fold, "date": day, "permutation": draw, "assets": assets,
                                     "original_target": target, "target": label, **reference,
                                     **{arm: values[draw + 1] for arm, values in predictions.items()}})
    return natural, permutations


def run(spec: dict, output: Path, batch: Path) -> None:
    import torch

    from .encoder import EncoderConfig

    started = time.perf_counter()
    _check_spec(spec)
    deadline = float(os.environ["QWEN_TASK_DEADLINE"])

    def check_budget():
        if time.time() >= deadline:
            raise TimeoutError("The supervised rotation control reached its CPU time limit")

    check_budget()
    protocol, settings = spec["protocol"], spec["training"]
    torch.set_num_threads(settings["cpu_threads"])
    torch.set_num_interop_threads(1)
    print("[qwen-research] Checking the frozen rotation coverage", flush=True)
    data, audit = _prepare_rotation(protocol, batch / "cache" / "coinmetrics", cached_only=False)
    if audit["status"] != "pass" or _digest(audit) != spec["coverage_sha256"]:
        raise ValueError("Control input coverage differs from the frozen rotation audit")
    config = {key: value for key, value in protocol["encoder"].items() if key not in {"channels", "architecture"}}
    cfg = EncoderConfig(n_features=1, **config)
    minimum = protocol["price_config"]["data"]["min_assets"]
    arms_spec = spec["arms"]
    natural_fields, permutation_fields = _field_names(arms_spec)
    identity = {key: spec[key] for key in ("parent_experiment_sha256", "rotation_protocol_sha256", "coverage_sha256")}
    identity["price_manifest_sha256"] = protocol["price_manifest_sha256"]
    report = {"schema_version": 1, "task_id": spec["task_id"], "stage": _STAGE, "phase": spec["phase"],
              "claim_scope": spec["claim_scope"], "config": spec, "status": "running", **identity,
              "environment": _environment(torch.device("cpu"), require_transformers=False),
              "expected_runs": [f"{fold}/{arm}" for fold in audit["folds"] for arm in arms_spec],
              "completed_runs": [], "runs": {}, "folds": {}}
    output.mkdir(parents=True, exist_ok=True)
    _experiment(output, report, identity)
    _write_json(output / "coverage_audit.json", audit)
    _write_json(output / "data_manifest.json", data.manifest)

    indices = {str(day): index for index, day in enumerate(data.dates)}
    natural, permutations, training_rows = [], [], []
    for fold, coverage in audit["folds"].items():
        dates = coverage["pretraining_dates"]
        if len(dates) != settings["train_dates"] or len(dates) % settings["batch_size"]:
            raise ValueError(f"Fold {fold} does not cover the fixed whole-batch training budget")
        train_indices = [indices[day] for day in dates]
        normalization = _normalization(data, train_indices, cfg.window)
        windows = [_inputs(data, day) for day in train_indices]
        labels = [_label(raw, masks, minimum) for raw, masks in windows]
        training_rows.extend({"fold": fold, "date": day, "assets": assets, "target": label}
                             for day, (label, assets) in zip(dates, labels, strict=True))
        target = np.asarray([label for label, _ in labels], dtype=np.float64)
        median = float(np.median(target))
        report["folds"][fold] = {"normalization": normalization, "train_median": median,
                                 "train_median_mae": float(np.abs(target - median).mean())}
        targets = torch.from_numpy(target.astype(np.float32))
        values, masks = map(torch.from_numpy, _standardize(windows, normalization))
        models = {}
        for arm, arm_spec in arms_spec.items():
            print(f"[qwen-research] Supervised rotation {fold}/{arm}", flush=True)
            models[arm], details = _fit(cfg, arm, arm_spec, settings, values, masks, targets, check_budget)
            run_id = f"{fold}/{arm}"
            report["runs"][run_id] = details
            report["completed_runs"].append(run_id)
            _write_json(output / "report.json", report)
        rows, draws = _score_fold(data, fold, coverage["evaluation_dates"], indices, models, median,
                                  normalization, protocol, check_budget)
        natural.extend(rows)
        permutations.extend(draws)

    check_budget()
    report.update(evaluate_rotation_control(natural, permutations, spec))
    _write_csv(output / "train_labels.csv", _LABEL_FIELDS, training_rows)
    _write_csv(output / "natural_predictions.csv", natural_fields, natural)
    _write_csv(output / "permutation_predictions.csv", permutation_fields, permutations)
    check_budget()
    report.update(status="complete", elapsed_seconds=time.perf_counter() - started)
    _write_json(output / "report.json", report)
    print(f"[qwen-research] Supervised rotation complete in {report['elapsed_seconds']:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root)


if __name__ == "__main__":
    main()
