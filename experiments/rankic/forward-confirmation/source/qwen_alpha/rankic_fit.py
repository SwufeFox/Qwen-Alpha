"""Fit RankIC baselines/readouts and benchmark actual optimizer steps."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .encoder import count_parameters
from .rankic_data import date_weights, factor_medians
from .rankic_models import CHEAP_MODELS, NUMERIC_MODELS, build_model


def _batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def _moments(values, mask, axes):
    seen = mask.sum(axis=axes)
    count = np.maximum(seen, 1)
    mean = np.where(mask, values, 0.0).sum(axis=axes, dtype=np.float64) / count
    second = np.where(mask, np.square(values), 0.0).sum(axis=axes, dtype=np.float64) / count
    possible = math.prod(values.shape[axis] for axis in axes)
    return mean, np.sqrt(np.maximum(second - mean ** 2, 0.0)), seen / possible


def _statistics(inputs, rows, view):
    statistics = []
    for group in _batches(rows, 64):
        panel = inputs.batch(group, view)
        market, observed = panel["market"], panel["observed"]
        alpha, valid = panel["alpha"][..., None], panel["alpha_observed"][..., None]
        stats = []
        for values, mask in ((market, observed), (alpha, valid)):
            stats.extend(_moments(values, mask, (1, 2)))
            stats.extend(_moments(values[:, -1], mask[:, -1], (1,)))
        statistics.append(np.concatenate((*stats, panel["candidate"]), axis=1))
    return np.concatenate(statistics, axis=0)


def _fit_baseline(name, view, inputs, fold, training):
    samples = inputs.data.samples
    weights = date_weights(samples.day[fold.train])
    targets = samples.target[fold.train].astype(np.float64)
    intercept = np.average(targets, weights=weights)
    details = {"intercept": intercept, "parameter_count": 1}
    if name == "mean":
        return ({scope: np.full(len(rows), intercept) for scope, rows in fold.evaluate.items()}, details)
    features = _statistics(inputs, fold.train, view)
    mean = np.average(features, axis=0, weights=weights)
    centered = features - mean
    scale = np.sqrt(np.average(centered ** 2, axis=0, weights=weights))
    scale[scale < 1e-8] = 1.0
    normalized = centered / scale
    weighted = normalized * weights[:, None]
    gram = normalized.T @ weighted
    gram.flat[::len(mean) + 1] += training["ridge_penalty"]
    coefficients = np.linalg.solve(gram, weighted.T @ (targets - intercept))
    predictions = {
        scope: np.clip(intercept + ((_statistics(inputs, rows, view) - mean) / scale) @ coefficients, -1.0, 1.0)
        for scope, rows in fold.evaluate.items()
    }
    details.update(parameter_count=len(coefficients) + 1, statistics_mean=mean.tolist(),
                   statistics_std=scale.tolist(), coefficients=coefficients.tolist())
    return predictions, details


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _vram(device):
    if device.type != "cuda":
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2 ** 20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2 ** 20}


def _optimizer(model, training):
    normal, projector = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = projector if name.startswith("projector.") else normal
            group.append(parameter)
    groups = [{"params": normal, "lr": training["learning_rate"]}]
    if projector:
        groups.append({"params": projector, "lr": training["projector_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=training["weight_decay"])
    return optimizer, normal + projector


def _step(model, batches, rows, targets, device, training, optimizer, parameters, microbatch):
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for group in _batches(rows, microbatch):
        prediction = model(**batches(group, device)).flatten()
        target = torch.from_numpy(targets[group]).to(device)
        loss = F.huber_loss(prediction, target, reduction="sum", delta=training["huber_delta"]) / len(rows)
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total


def _predict(model, batches, rows, device, microbatch, check_budget):
    model.eval()
    predictions = []
    token_lengths = []
    start = time.perf_counter()
    with torch.no_grad():
        for group in _batches(rows, microbatch):
            check_budget()
            batch = batches(group, device)
            predictions.append(model(**batch).flatten().cpu().numpy())
            if "attention_mask" in batch:
                token_lengths.extend(batch["attention_mask"].sum(dim=1).cpu().tolist())
    elapsed = time.perf_counter() - start
    values = np.concatenate(predictions)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite RankIC predictions")
    return values, elapsed, token_lengths


def _trainable_state(model):
    return {name: parameter.detach().to(device="cpu", copy=True)
            for name, parameter in model.named_parameters() if parameter.requires_grad}


def fit(method, inputs, fold, config, seed, device, phase, run_dir, check_budget, *, factor_offsets=None):
    name, view = method
    training = config["training"]
    start = time.perf_counter()
    if name in CHEAP_MODELS:
        if factor_offsets is not None:
            raise ValueError("Factor offsets require a neural readout")
        predictions, details = _fit_baseline(name, view, inputs, fold, training)
        details.update(elapsed_seconds=time.perf_counter() - start, fit_device="cpu")
        return predictions, details

    _reset_peak(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, batches, token_cap = build_model(name, view, inputs, config, device)
    optimizer, parameters = _optimizer(model, training)
    batch_size = training["batch_size"]
    microbatch = batch_size if name in NUMERIC_MODELS else training["microbatch"]
    samples = inputs.data.samples
    targets = samples.target
    factors = samples.factor
    if factor_offsets is not None:
        requested = np.concatenate([fold.train, *fold.evaluate.values()])
        if not np.isfinite(factor_offsets[factors[requested]]).all():
            raise ValueError("Each evaluated candidate needs a training history median")
        fit_targets = targets - factor_offsets[factors]
    else:
        fit_targets = targets

    def residual_center():
        if factor_offsets is None:
            return None
        values, _, _ = _predict(model, batches, fold.train, device, microbatch, check_budget)
        return factor_medians(values, factors[fold.train], len(factor_offsets))

    def predict(rows, center):
        values, elapsed, tokens = _predict(model, batches, rows, device, microbatch, check_budget)
        if center is not None:
            factor = factors[rows]
            values += factor_offsets[factor] - center[factor]
        return np.clip(values, -1.0, 1.0), elapsed, tokens

    best_score, best_state, best_epoch = float("inf"), None, None
    history = []
    max_epochs = training["epochs"] if phase == "validation" else training["holdout_epochs"]
    train_seconds = 0.0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        epoch_start = time.perf_counter()
        for rows in _batches(rng.permutation(fold.train), batch_size):
            check_budget()
            total_loss += len(rows) * _step(model, batches, rows, fit_targets, device,
                                           training, optimizer, parameters, microbatch)
        mean_loss = float(total_loss.cpu()) / len(fold.train)
        if not math.isfinite(mean_loss):
            raise FloatingPointError("Nonfinite Huber loss")
        train_seconds += time.perf_counter() - epoch_start
        log = {"epoch": epoch, "train_huber": mean_loss}
        history.append(log)
        if phase == "validation":
            rows = fold.evaluate["seen"]
            predictions, _, _ = predict(rows, residual_center())
            score = float(np.average(np.abs(predictions - targets[rows]),
                                     weights=date_weights(inputs.data.samples.day[rows])))
            log["seen_validation_mae"] = score
            if score < best_score:
                best_score, best_state, best_epoch = score, _trainable_state(model), epoch
            if epoch - best_epoch >= training["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    center = residual_center()
    calibration = None if center is None else {
        inputs.data.candidates[index].name: {
            "history_median": float(factor_offsets[index]),
            "training_adjustment_median": float(center[index]),
        }
        for index in np.unique(factors[fold.train])
    }
    if training["save_checkpoints"]:
        state = best_state if best_state is not None else _trainable_state(model)
        temporary = run_dir / "trainable.pt.tmp"
        checkpoint = {"state_dict": state, "config": config, "method": method,
                      "normalization": inputs.normalization, "seed": seed, "fold": fold.name,
                      "epoch": best_epoch or max_epochs}
        if calibration is not None:
            checkpoint["residual_calibration"] = calibration
        torch.save(checkpoint, temporary)
        temporary.replace(run_dir / "trainable.pt")
    predictions = {}
    eval_seconds = 0.0
    lengths = []
    for scope, rows in fold.evaluate.items():
        predictions[scope], elapsed, tokens = predict(rows, center)
        eval_seconds += elapsed
        lengths.extend(tokens)
    n_eval = sum(len(rows) for rows in fold.evaluate.values())
    if not lengths:
        lengths = [token_cap]
    details = {
        "parameters": count_parameters(model), "epoch_history": history,
        "selected_epoch": best_epoch or max_epochs, "fit_device": str(device),
        "train_seconds": train_seconds, "elapsed_seconds": time.perf_counter() - start,
        "inference_seconds": eval_seconds, "inference_samples_per_second": n_eval / eval_seconds,
        "training_samples_per_second": len(fold.train) * len(history) / train_seconds,
        "input_tokens": {"limit": token_cap, "mean": float(np.mean(lengths)), "max": max(lengths)},
        "backbone_dtype": str(next(model.backbone.parameters()).dtype) if hasattr(model, "backbone") else None,
        "checkpoint": "trainable.pt" if training["save_checkpoints"] else None,
        **_vram(device),
    }
    if calibration is not None:
        details["residual_calibration"] = calibration
    return predictions, details


def benchmark(method, inputs, fold, config, device, *, warmup, steps, seed, check_budget):
    name, view = method
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    _reset_peak(device)
    model, batches, tokens = build_model(name, view, inputs, config, device)
    model.train()
    training = config["training"]
    size = min(training["batch_size"], len(fold.train))
    microbatch = size if name in NUMERIC_MODELS else training["microbatch"]
    optimizer, parameters = _optimizer(model, training)
    targets = inputs.data.samples.target
    for _ in range(warmup):
        check_budget()
        rows = rng.choice(fold.train, size, replace=False)
        _step(model, batches, rows, targets, device, training, optimizer, parameters, microbatch)
    _synchronize(device)
    start = time.perf_counter()
    for _ in range(steps):
        check_budget()
        rows = rng.choice(fold.train, size, replace=False)
        _step(model, batches, rows, targets, device, training, optimizer, parameters, microbatch)
    _synchronize(device)
    elapsed = time.perf_counter() - start
    return {"model": name, "view": view, "device": str(device), "seed": seed,
            "steps": steps, "warmup_steps": warmup, "microbatch": microbatch, "batch_size": size,
            "seconds": elapsed, "samples_per_second": steps * size / elapsed,
            "parameters": count_parameters(model), "input_token_limit": tokens,
            "backbone_dtype": str(next(model.backbone.parameters()).dtype) if hasattr(model, "backbone") else None,
            **_vram(device)}
