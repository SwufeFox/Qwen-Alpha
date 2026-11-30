"""Replay quick checkpoints and run a fixed as-of RankIC positive control."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from dataclasses import replace
from datetime import date
from hashlib import sha256
import math
from pathlib import Path
import time

import numpy as np

from .market import FEATURES, MarketData, MarketSamples, _ranks
from .rankic import (
    PREDICTION_FIELDS, _code_revision, _digest, _environment, _inventory, _market,
    _prediction_records, _read_json, _write_csv, _write_json,
)
from .rankic_data import Fold, FoldInputs, make_folds

_MODELS = ("numeric_transformer", "random_qwen", "pretrained_qwen")
_VIEW = "joint"
_SEED = 11
_DEVELOPMENT_END = "2025-08-01"
_CONTROL_DATES = 16
_CONTROL_EPOCHS = 80
_CONTROL_FACTORS = ("momentum_5", "low_volatility_20")
_VARIANTS = ("real", "date_swap", "masks_off")
_ASSOCIATION = ("fold", "scope", "date", "factor", "seed", "model", "view")
_REPLAY_FIELDS = (*PREDICTION_FIELDS, "variant", "input_date", "raw_prediction", "archived_prediction",
                  "latent_rms_difference", "projector_rms_difference", "projected_token_rms",
                  "query_token_rms", "projected_to_query_rms")

# Fingerprints from the published quick artifact manifest.
_QUICK_FILES = {
    "quick_experiment": ("experiment.json", "fcafbc023ef329d06fe64d086c4f16c08975f5346085f16cb22a76870fbcabb7"),
    "quick_manifest": ("data_manifest.json", "9e81190e3187c71a724d0029c6f325f592f5f70e9e5de157dc44110637265725"),
    "quick_normalization": ("normalization.json", "461be1bdd0b15ab1d1316c9e6fa38c52d1f7eb175ddb3954ad2fa17ca1eb55e5"),
    "quick_predictions": ("predictions.csv", "e90085197ee49fcbc8e04d8559111ff7f9788a1768051e4ea48c4ab62b579be5"),
}
_QUICK_CHECKPOINTS = {
    "numeric_transformer": "3c8bc2c053c0660ad1849f5fd87efbb4bde3185dd376b707d490984405492799",
    "random_qwen": "0730bd75f307426017e12af5ad7060b92e7eb409f6f7ff8a01900ce7c0c30990",
    "pretrained_qwen": "f99ad812e36cf1437ac190ba0914bb6bba3dbd05004167897ea7c119c897fe19",
}


def _fingerprint(path: Path, expected: str | None = None) -> dict:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    value = digest.hexdigest()
    if expected is not None and value != expected:
        raise ValueError(f"Archived quick fingerprint mismatch for {path.name}")
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": value}


def _publish(output, report, fields, rows):
    path = output / "predictions.csv"
    temporary = path.with_suffix(".csv.tmp")
    _write_csv(temporary, fields, rows)
    temporary.replace(path)
    _write_json(output / "report.json", report)


def _experiment(output, report, identity):
    identity = {**identity, "stage": report["stage"], "phase": report["phase"],
                "task_id": report["task_id"], "config": report["config"],
                "environment": report["environment"], "code_sha256": _code_revision()}
    report["experiment_sha256"] = _digest(identity)
    path = output / "experiment.json"
    if path.exists() and _digest(_read_json(path)) != report["experiment_sha256"]:
        raise ValueError("Output already contains a different diagnostic experiment")
    _write_json(path, identity)
    _write_json(output / "report.json", report)


def _selected_models(spec):
    models = spec.get("models", list(_MODELS))
    if not isinstance(models, list) or not models or any(model not in _MODELS for model in models):
        raise ValueError("models must be a nonempty list of diagnostic arms")
    if len(models) != len(set(models)):
        raise ValueError("models must not repeat a diagnostic arm")
    return models


def _archived_rows(path, models):
    archive = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] not in models or row["view"] != _VIEW or int(row["seed"]) != _SEED:
                continue
            key = tuple(row[field] for field in _ASSOCIATION)
            if key in archive:
                raise ValueError("Archived quick predictions contain duplicate inference keys")
            archive[key] = row
    return archive


def _link_archive(data, fold, archive, models):
    linked = {}
    for model in models:
        placeholder = {scope: np.zeros(len(rows)) for scope, rows in fold.evaluate.items()}
        records = _prediction_records(data, fold, (model, _VIEW), _SEED, placeholder)
        archived = []
        for record in records:
            key = tuple(str(record[field]) for field in _ASSOCIATION)
            if key not in archive:
                raise ValueError(f"Missing archived quick inference key {key}")
            old = archive.pop(key)
            for field in ("family", "assets", "label_end", "label_available"):
                if str(record[field]) != old[field]:
                    raise ValueError(f"Archived quick {field} differs for {key}")
            if record["target"] != float(old["target"]):
                raise ValueError(f"Archived quick target differs for {key}")
            prediction = float(old["prediction"])
            if not math.isfinite(prediction) or abs(prediction) > 1.0:
                raise ValueError(f"Invalid archived quick prediction for {key}")
            archived.append(prediction)
        linked[model] = records, np.asarray(archived, dtype=np.float64)
    if archive:
        raise ValueError("Archived quick predictions contain unmatched inference keys")
    return linked


def _check_normalization(actual, archived):
    if list(actual["features"]) != list(archived["features"]):
        raise ValueError("Archived quick normalization features differ")
    errors = {}
    for field in ("mean", "std"):
        a, b = np.asarray(actual[field]), np.asarray(archived[field])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Invalid archived quick normalization {field}")
        errors[field] = float(np.max(np.abs(a - b)))
        if errors[field] > 1e-12:
            raise ValueError(f"Archived quick normalization {field} differs")
    return errors


def _restore_model(model, path, name, fold, config, actual_normalization, reference_normalization):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (tuple(checkpoint["method"]) != (name, _VIEW) or checkpoint["fold"] != fold.name
            or checkpoint["seed"] != _SEED or checkpoint["config"] != config
            or not 1 <= checkpoint["epoch"] <= config["training"]["epochs"]
            or "residual_calibration" in checkpoint):
        raise ValueError(f"Archived quick checkpoint metadata differs for {name}")
    normalization = checkpoint["normalization"]
    normalization_hash = _digest(normalization)
    if reference_normalization is not None and normalization_hash != reference_normalization:
        raise ValueError(f"Archived quick checkpoint normalization differs for {name}")
    normalization_errors = _check_normalization(actual_normalization, normalization)
    expected = {key: value for key, value in model.named_parameters() if value.requires_grad}
    state = checkpoint["state_dict"]
    if expected.keys() != state.keys():
        raise ValueError(f"Archived quick trainable parameter names differ for {name}")
    for key, value in state.items():
        current = expected[key]
        if value.shape != current.shape or value.dtype != current.dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid archived quick tensor for {name}.{key}")
    model.load_state_dict(state, strict=False)
    return {"epoch": checkpoint["epoch"], "trainable_names_sha256": _digest(sorted(expected)),
            "trainable_tensor_count": len(expected), "trainable_names_verified": True,
            "normalization_sha256": normalization_hash,
            "normalization_max_absolute_difference": normalization_errors}


def _date_swap(data, rows):
    samples = data.samples
    days, factors = samples.day[rows], samples.factor[rows]
    dates, positions = np.unique(days, return_inverse=True)
    offset = len(dates) // 2
    if not offset:
        raise ValueError("Date swaps require at least two evaluation dates")
    row_at = dict(zip(zip(days, factors), rows, strict=True))
    if len(row_at) != len(dates) * len(np.unique(factors)):
        raise ValueError("Date swaps require a complete date by factor evaluation grid")
    donors = dates[(positions + offset) % len(dates)]
    return np.array([row_at[day, factor] for day, factor in zip(donors, factors, strict=True)]), offset


def _capture_variants(model, batches, rows, donors, device, microbatch, check_budget):
    import torch

    def rms(value):
        return value.float().flatten(1).square().mean(dim=1).sqrt()

    captured = {}

    def capture(key):
        def hook(_module, _args, value):
            captured[key] = value
        return hook

    model.eval()
    hooks = [model.encoder.register_forward_hook(capture("latent"))]
    if hasattr(model, "projector"):
        hooks.append(model.projector.register_forward_hook(capture("projector")))
    result = {variant: {} for variant in _VARIANTS}
    try:
        with torch.no_grad():
            query_rms = None
            if hasattr(model, "projector"):
                embedding = model.backbone.get_input_embeddings()
                query_rms = rms(embedding(model.query_ids))
                if not bool(torch.isfinite(query_rms).all() & (query_rms > 0).all()):
                    raise FloatingPointError("Invalid query embedding RMS")
            for start in range(0, len(rows), microbatch):
                batch_slice = slice(start, start + microbatch)
                real_batch = batches(rows[batch_slice], device)
                real = None
                for variant in _VARIANTS:
                    check_budget()
                    if variant == "real":
                        batch = real_batch
                    elif variant == "date_swap":
                        batch = batches(donors[batch_slice], device)
                        batch["candidate"] = real_batch["candidate"]
                    else:
                        batch = {**real_batch, "observed": torch.zeros_like(real_batch["observed"]),
                                 "alpha_observed": torch.zeros_like(real_batch["alpha_observed"])}
                    raw = model(**batch).flatten()
                    if real is None:
                        real = captured.copy()
                    metrics = {"raw_prediction": raw, "prediction": raw.clamp(-1.0, 1.0),
                               "latent_rms_difference": rms(captured["latent"] - real["latent"])}
                    if query_rms is not None:
                        projected_rms = rms(captured["projector"].to(embedding.weight.dtype))
                        metrics.update(projector_rms_difference=rms(captured["projector"] - real["projector"]),
                                       projected_token_rms=projected_rms,
                                       query_token_rms=query_rms.expand_as(projected_rms),
                                       projected_to_query_rms=projected_rms / query_rms)
                    for key, value in metrics.items():
                        if not torch.isfinite(value).all():
                            raise FloatingPointError(f"Nonfinite quick diagnostic output {key}")
                        result[variant].setdefault(key, []).append(value.cpu().numpy())
    finally:
        for hook in hooks:
            hook.remove()
    return {variant: {key: np.concatenate(values) for key, values in outputs.items()}
            for variant, outputs in result.items()}


def _component(name):
    if name.startswith("encoder.panel."):
        return "financial_encoder"
    if name.startswith("encoder.candidate."):
        return "candidate_descriptor"
    return name.split(".", 1)[0]


def _optimizer_diagnostic(model, batches, inputs, fold, config, device, microbatch, check_budget):
    import torch

    from .rankic_fit import _optimizer, _step

    training = config["training"]
    rows = np.random.default_rng(_SEED).permutation(fold.train)[:training["batch_size"]]
    optimizer, trainable = _optimizer(model, training)
    expected = {id(parameter) for parameter in trainable}
    before = {name: p.detach().clone() for name, p in model.named_parameters() if id(p) in expected}
    component_stats = {}
    model.train()
    check_budget()
    loss = _step(model, batches, rows, inputs.data.samples.target, device, training,
                 optimizer, trainable, microbatch)
    for name, parameter in model.named_parameters():
        stats = component_stats.setdefault(_component(name), {
            "parameters": 0, "trainable_parameters": 0, "parameters_with_gradient": 0,
            "gradient_l2": 0.0, "optimizer_delta_l2": 0.0,
        })
        stats["parameters"] += parameter.numel()
        if name not in before:
            if parameter.requires_grad or parameter.grad is not None:
                raise RuntimeError(f"Unexpected gradient or optimizer omission for {name}")
            continue
        stats["trainable_parameters"] += parameter.numel()
        if parameter.grad is not None:
            stats["parameters_with_gradient"] += parameter.numel()
            stats["gradient_l2"] += float(parameter.grad.detach().float().square().sum().item())
        stats["optimizer_delta_l2"] += float((parameter.detach() - before[name]).float().square().sum().item())
    for stats in component_stats.values():
        for key in ("gradient_l2", "optimizer_delta_l2"):
            stats[key] = math.sqrt(stats[key])
            if not math.isfinite(stats[key]):
                raise FloatingPointError(f"Nonfinite optimizer diagnostic {key}")
    samples = inputs.data.samples
    return {"loss": float(loss.item()), "gradient_stage": "after_global_norm_clipping",
            "sampled_rows": [{"date": str(inputs.data.dates[samples.day[row]]),
                              "factor": inputs.data.candidates[samples.factor[row]].name,
                              "target": float(samples.target[row])} for row in rows],
            "components": component_stats}


def _replay_error(prediction, archived):
    difference = np.abs(prediction.astype(np.float64) - archived)
    return {"mean_absolute_error": float(difference.mean()), "max_absolute_error": float(difference.max()),
            "exact_matches": int(np.count_nonzero(difference == 0)), "rows": len(difference)}


def _replay_summary(records, outputs, archived):
    factors = np.array([row["factor"] for row in records])
    real = outputs["real"]
    summary = {}
    for factor in dict.fromkeys(factors):
        indices = factors == factor
        variations = {}
        for variant, values in outputs.items():
            metrics = {"raw_temporal_sd": float(np.std(values["raw_prediction"][indices], dtype=np.float64)),
                       "clipped_temporal_sd": float(np.std(values["prediction"][indices], dtype=np.float64)),
                       "raw_mae_to_real": float(np.mean(np.abs(values["raw_prediction"][indices]
                                                               - real["raw_prediction"][indices]))),
                       "clipped_mae_to_real": float(np.mean(np.abs(values["prediction"][indices]
                                                                   - real["prediction"][indices])))}
            metrics.update({f"mean_{key}": float(value[indices].mean()) for key, value in values.items()
                            if key not in ("raw_prediction", "prediction")})
            variations[variant] = metrics
        summary[factor] = {"variants": variations,
                           "archived_replay": _replay_error(real["prediction"][indices], archived[indices])}
    return summary


def _input_dependency(spec, batch_root, output, config, data, fold, device, report, check_budget):
    import torch

    from .rankic_fit import _synchronize
    from .rankic_models import NUMERIC_MODELS, build_model

    models = _selected_models(spec)
    diagnostic_update = spec.get("diagnostic_update", True)
    if type(diagnostic_update) is not bool:
        raise ValueError("diagnostic_update must be a boolean")
    inputs_root = batch_root / "inputs" / "quick"
    paths = {field: batch_root / spec[field] if field in spec else inputs_root / filename
             for field, (filename, _) in _QUICK_FILES.items()}
    if "quick_normalization" not in spec and not paths["quick_normalization"].is_file():
        del paths["quick_normalization"]
    artifacts = {field: _fingerprint(path, _QUICK_FILES[field][1]) for field, path in paths.items()}
    checkpoints = {model: inputs_root / f"{model}.pt" for model in models}
    checkpoint_files = {model: _fingerprint(path, _QUICK_CHECKPOINTS[model])
                        for model, path in checkpoints.items()}
    experiment = _read_json(paths["quick_experiment"])
    archived_config = experiment["config"]
    replay_config = deepcopy(archived_config)
    replay_config["data"]["end"] = config["data"]["end"]
    replay_config["qwen"]["local_files_only"] = True
    replay_config["training"]["candidate_broadcast"] = True
    if (experiment["phase"] != "validation" or experiment["lock_sha256"] is not None
            or config != replay_config or fold.name != archived_config["split"]["validation_starts"][0]
            or _inventory([fold], data) != experiment["folds"]):
        raise ValueError("Reconstructed quick configuration or fold differs from the archive")
    archived_data = _read_json(paths["quick_manifest"])
    if (_digest(archived_data) != _digest(data.manifest)
            or archived_data["source"] != experiment["source"]):
        raise ValueError("Reconstructed quick data manifest or source differs from the archive")
    inputs = FoldInputs(data, fold)
    normalization_path = paths.get("quick_normalization")
    normalization_hash = _digest(_read_json(normalization_path)) if normalization_path is not None else None
    linked = _link_archive(data, fold, _archived_rows(paths["quick_predictions"], models), models)
    rows = fold.evaluate["seen"]
    donors, shift = _date_swap(data, rows)
    provenance = {"archived_artifacts": artifacts, "archived_checkpoints": checkpoint_files,
                  "archived_experiment_sha256": _digest(experiment),
                  "archived_environment": experiment["environment"], "source_verified": True,
                  "inference_keys_verified": True, "normalization_source": (
                      "standalone_archive_and_checkpoints" if normalization_path is not None else "checkpoints"),
                  "reconstructed_normalization_sha256": _digest(inputs.normalization), "date_swap_offset": shift,
                  "date_swap_order": "ascending_dates_circular", "folds": _inventory([fold], data),
                  "models": models, "diagnostic_update": diagnostic_update}
    report.update(provenance, expected_runs=models, completed_runs=[], runs={},
                  claim_scope="开发期检查点输入依赖性诊断",
                  interpretation="扰动前后差异衡量已训练读出对输入的依赖程度。预测效果需要独立检验。")
    _experiment(output, report, provenance)
    csv_rows = []
    for name in models:
        check_budget()
        start = time.perf_counter()
        torch.manual_seed(_SEED)
        model, batches, tokens = build_model(name, _VIEW, inputs, config, device)
        restored = _restore_model(model, checkpoints[name], name, fold, archived_config, inputs.normalization,
                                  normalization_hash)
        normalization_hash = restored["normalization_sha256"]
        microbatch = config["training"]["batch_size" if name in NUMERIC_MODELS else "microbatch"]
        outputs = _capture_variants(model, batches, rows, donors, device, microbatch, check_budget)
        records, archived = linked[name]
        for variant, values in outputs.items():
            input_rows = donors if variant == "date_swap" else rows
            for index, record in enumerate(records):
                csv_rows.append({**record, "variant": variant, "archived_prediction": archived[index],
                                 "input_date": str(data.dates[data.samples.day[input_rows[index]]]),
                                 **{key: float(value[index]) for key, value in values.items()}})
        optimizer = (_optimizer_diagnostic(model, batches, inputs, fold, config, device, microbatch, check_budget)
                     if diagnostic_update else None)
        _synchronize(device)
        report["runs"][name] = {
            "checkpoint": {**checkpoint_files[name], **restored}, "inference_microbatch": microbatch,
            "input_tokens": tokens, "backbone_dtype": (str(next(model.backbone.parameters()).dtype)
                                                        if hasattr(model, "backbone") else None),
            "replay": _replay_error(outputs["real"]["prediction"], archived),
            "factors": _replay_summary(records, outputs, archived), "diagnostic_optimizer_step": optimizer,
            "elapsed_seconds": time.perf_counter() - start,
        }
        del model, batches
        report["completed_runs"].append(name)
        _publish(output, report, _REPLAY_FIELDS, csv_rows)
    return _REPLAY_FIELDS, csv_rows


def _matched_ranks(alpha, alpha_observed, r1, r1_observed, minimum_assets):
    valid = alpha_observed & r1_observed & np.isfinite(alpha) & np.isfinite(r1)
    if np.count_nonzero(valid) < minimum_assets:
        return None
    a, r = _ranks(alpha[valid]), _ranks(r1[valid])
    if np.ptp(a) == 0 or np.ptp(r) == 0:
        return None
    return a, r


def _asof_rankic(alpha, alpha_observed, r1, r1_observed, minimum_assets):
    ranks = _matched_ranks(alpha, alpha_observed, r1, r1_observed, minimum_assets)
    if ranks is None:
        return None
    a, r = ranks
    a -= a.mean()
    r -= r.mean()
    score = np.dot(a, r) / (np.linalg.norm(a) * np.linalg.norm(r))
    return float(np.clip(score, -1.0, 1.0)), len(a)


def _control_labels(data: MarketData, original: Fold, minimum_assets: int):
    r1 = FEATURES.index("r1")
    train_days = np.unique(data.samples.day[original.train])
    forward_days = np.unique(data.samples.day[original.evaluate["seen"]])
    factors = {candidate.name: index for index, candidate in enumerate(data.candidates)}

    def labels(days, factor):
        result = []
        for day in days:
            arg = (data.alpha[day, :, factor], data.alpha_observed[day, :, factor],
                   data.market[day, :, r1], data.observed[day, :, r1], minimum_assets)
            label = _asof_rankic(*arg)
            if label is not None:
                result.append((day, *label))
        return result

    availability = {}
    for name in _CONTROL_FACTORS:
        factor = factors[name]
        train = labels(train_days, factor)
        availability[name] = len(train)
        if len(train) >= _CONTROL_DATES:
            break
    else:
        raise ValueError("Neither positive-control factor has enough eligible training dates")
    forward = labels(forward_days, factor)
    if len(forward) < _CONTROL_DATES:
        raise ValueError("Training-selected positive-control factor has too few eligible forward dates")
    train = train[-_CONTROL_DATES:]
    forward = forward[:_CONTROL_DATES]
    days, values, assets = map(np.asarray, zip(*train, *forward, strict=True))
    days = days.astype(np.int64)
    samples = MarketSamples(day=days, factor=np.full(days.size, factor, dtype=np.int64),
                            target=values.astype(np.float32), asset_count=assets.astype(np.int64),
                            label_end=data.dates[days].astype("datetime64[s]"),
                            label_available=data.decision_time[days])
    train_rows = np.arange(_CONTROL_DATES)
    forward_rows = np.arange(_CONTROL_DATES, 2 * _CONTROL_DATES)
    fold = Fold(original.name, train_rows, {"in_sample": train_rows, "forward": forward_rows})
    maturity_boundary = data.decision_time[days[forward_rows[0]]]
    if np.any(samples.label_available[train_rows] >= maturity_boundary):
        raise ValueError("An as-of positive-control training label reaches into forward evaluation")
    return replace(data, samples=samples), fold, name, availability


def _oracle(data, fold, minimum_assets):
    samples = data.samples
    r1 = FEATURES.index("r1")
    predictions = {}
    for scope, rows in fold.evaluate.items():
        scores = []
        for row in rows:
            day, factor = samples.day[row], samples.factor[row]
            ranks = _matched_ranks(data.alpha[day, :, factor], data.alpha_observed[day, :, factor],
                                   data.market[day, :, r1], data.observed[day, :, r1], minimum_assets)
            if ranks is None:
                raise ValueError("An analytical oracle row has no matched ranks")
            scores.append(np.clip(np.corrcoef(*ranks)[0, 1], -1.0, 1.0))
        values = np.asarray(scores, dtype=np.float32)
        if not np.array_equal(values, samples.target[rows]):
            raise FloatingPointError("Analytical oracle did not exactly reproduce stored as-of labels")
        predictions[scope] = values
    return predictions


def _evaluate_control(data, fold, predictions, median):
    result = {}
    for scope, rows in fold.evaluate.items():
        targets = data.samples.target[rows].astype(np.float64)
        baseline = float(np.mean(np.abs(targets - median)))
        mae = float(np.mean(np.abs(targets - predictions[scope])))
        gain = 1.0 - mae / baseline if baseline else None
        result[scope] = {"rows": len(rows), "mae": mae, "train_median_mae": baseline,
                         "mae_gain_fraction": gain, "passes_50pct_gate": gain is not None and gain >= 0.5}
    return result


def _positive_control(spec, output, config, data, original, device, report, check_budget):
    from .rankic_fit import fit

    labels_only = spec.get("labels_only", False)
    if type(labels_only) is not bool:
        raise ValueError("labels_only must be a boolean")
    models = [] if labels_only else _selected_models(spec)
    minimum_assets = config["data"]["min_assets"]
    data, fold, factor, availability = _control_labels(data, original, minimum_assets)
    inputs = FoldInputs(data, fold)
    config["methods"] = [[model, _VIEW] for model in _MODELS]
    config["seeds"] = [_SEED]
    config["training"].update(epochs=_CONTROL_EPOCHS, holdout_epochs=_CONTROL_EPOCHS, save_checkpoints=True)
    training = config["training"]
    train_median = float(np.median(data.samples.target[fold.train].astype(np.float64)))
    oracle = _oracle(data, fold, minimum_assets)
    dates = {scope: [str(day) for day in data.dates[data.samples.day[rows]]]
             for scope, rows in fold.evaluate.items()}
    scenario = {"factor": factor, "dates": dates, "seed": _SEED, "view": _VIEW,
                "original_fold": fold.name, "valid_train_dates_by_considered_factor": availability,
                "label_formula": "Spearman(alpha[t], r1[t])", "min_assets": minimum_assets,
                "label_sha256": _digest(data.samples.target.tolist()),
                "normalization_sha256": _digest(inputs.normalization),
                "epochs": _CONTROL_EPOCHS, "optimizer_steps_per_epoch": math.ceil(len(fold.train) / training["batch_size"]),
                "train_median": train_median, "primary_gate_scope": "forward", "required_mae_gain_fraction": 0.5,
                "algorithmic_expected_mae": 0.0}
    report.update(scenario=scenario, expected_runs=models, completed_runs=[], runs={}, labels_only=labels_only,
                  algorithmic_baseline=_evaluate_control(data, fold, oracle, train_median),
                  claim_scope="开发期同期解析标签正对照",
                  interpretation="以训练集标签中位数为参照。小样本拟合与后续日期的同期标签读出分别报告。")
    _experiment(output, report, {"scenario": scenario, "models": models, "source_sha256": report["source_sha256"]})
    csv_rows = _prediction_records(data, fold, ("analytic_spearman", _VIEW), _SEED, oracle)
    csv_rows.extend(_prediction_records(data, fold, ("train_median", _VIEW), _SEED,
                                        {scope: np.full(len(rows), train_median)
                                         for scope, rows in fold.evaluate.items()}))
    for name in models:
        check_budget()
        run_dir = output / "runs" / f"{name}-{_VIEW}-{_SEED}"
        run_dir.mkdir(parents=True, exist_ok=True)
        key = _digest({"config": config, "scenario": scenario, "model": name,
                       "source_sha256": report["source_sha256"]})
        predictions, details = fit((name, _VIEW), inputs, fold, config, _SEED, device, "positive_control",
                                   run_dir, check_budget, checkpoint_key=key, checkpoint_every=5)
        report["runs"][name] = {
            "fit": details, "checkpoint_key": key, "checkpoint": _fingerprint(run_dir / "trainable.pt"),
            "readouts": _evaluate_control(data, fold, predictions, train_median),
        }
        csv_rows.extend(_prediction_records(data, fold, (name, _VIEW), _SEED, predictions))
        report["completed_runs"].append(name)
        _publish(output, report, PREDICTION_FIELDS, csv_rows)
    return PREDICTION_FIELDS, csv_rows


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    spec = _read_json(args.spec)
    stage = spec["stage"]
    if stage not in ("input_dependency", "positive_control"):
        raise ValueError("Use input_dependency or positive_control")
    config = deepcopy(spec["base_config"])
    data_config = config["data"]
    marker = config["split"]["test_start"]
    if not (date.fromisoformat(data_config["start"]) < date.fromisoformat(marker)
            <= date.fromisoformat(_DEVELOPMENT_END)):
        raise ValueError("Use a positive development window ending by 2025-08-01")
    if data_config["data_csv"] is not None or data_config["universe_csv"] is not None:
        raise ValueError("Use the original pinned quick market source and universe")
    config["qwen"]["local_files_only"] = True
    config["training"].setdefault("candidate_broadcast", True)
    device = torch.device(spec["device"])
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Use an available CPU or CUDA device")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    data = _market(config, args.batch_root / "cache", "validation")
    if data.manifest["calendar"]["source_end_exclusive"] != marker or str(data.dates[-1]) >= marker:
        raise ValueError("Market data exceeds the development-only raw end")
    folds = make_folds(data, config, "validation")
    if len(folds) != 1:
        raise ValueError("The diagnostic stages require the single original quick validation fold")
    _write_json(args.output / "data_manifest.json", data.manifest)
    requires_qwen = (not spec.get("labels_only", False) and
                     any(name.endswith("_qwen") for name in _selected_models(spec)))

    def check_budget():
        if time.perf_counter() - start >= 3600:
            raise RuntimeError("Diagnostic stage reached its one-hour runtime limit")

    report = {"schema_version": 1, "stage": stage, "phase": "validation", "status": "running",
              "task_id": spec["task_id"], "config": config,
              "environment": _environment(device, require_transformers=requires_qwen),
              "source_sha256": _digest(data.manifest["source"]), "source_end_exclusive": marker,
              "source_revision": data.manifest["source"]["revision"]}
    if stage == "input_dependency":
        fields, rows = _input_dependency(spec, args.batch_root, args.output, config, data, folds[0],
                                         device, report, check_budget)
    else:
        fields, rows = _positive_control(spec, args.output, config, data, folds[0], device, report, check_budget)
    report.update(status="complete", elapsed_seconds=time.perf_counter() - start)
    _publish(args.output, report, fields, rows)


if __name__ == "__main__":
    main()
