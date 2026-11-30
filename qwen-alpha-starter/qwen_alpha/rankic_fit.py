"""Fit RankIC baselines/readouts and benchmark actual optimizer steps."""
from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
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


def _trainable_state(model, *, copy_to_cpu=True):
    return {
        name: parameter.detach().to(device="cpu", copy=True) if copy_to_cpu else parameter.detach()
        for name, parameter in model.named_parameters() if parameter.requires_grad
    }


def _resume_identity(key, method, inputs, fold, config, seed, phase, device, factor_offsets):
    from .rankic import _code_revision, _digest

    # Source checksums in the manifest and caller key cover the feature panels.
    # Bind the row order and labels locally without reading those large arrays again.
    rows_hash = sha256()

    def add(values):
        values = np.ascontiguousarray(values)
        rows_hash.update(f"{values.dtype.str}:{values.shape}\n".encode("ascii"))
        rows_hash.update(values.view(np.uint8))

    samples = inputs.data.samples
    for rows in (fold.train, *fold.evaluate.values()):
        add(rows)
        add(samples.day[rows])
        add(samples.factor[rows])
        add(samples.target[rows])
    if factor_offsets is not None:
        add(factor_offsets)
    return {
        "format": 1, "key": key, "code_sha256": _code_revision(),
        "config_sha256": _digest(config),
        "data_sha256": _digest({"manifest": inputs.data.manifest,
                                "normalization": inputs.normalization}),
        "rows_sha256": rows_hash.hexdigest(), "method": tuple(method), "fold": fold.name,
        "evaluate": list(fold.evaluate), "seed": seed, "phase": phase,
        "device": str(device), "torch": str(torch.__version__), "numpy": np.__version__,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "optimizer": "AdamW" if method[0] not in CHEAP_MODELS else None,
        "scheduler": None, "grad_scaler": None,
    }


def _save_resume(path, checkpoint):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _rng_state(rng, device):
    return {"sampler": rng.bit_generator.state, "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def _restore_rng(state, rng, device):
    rng.bit_generator.state = state["sampler"]
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def fit(method, inputs, fold, config, seed, device, phase, run_dir, check_budget, *, factor_offsets=None,
        checkpoint_key: str | None = None, checkpoint_every: int = 64):
    """Fit a readout, optionally resuming from a trusted checkpoint in run_dir.

    A stable checkpoint_key binds the caller's external data and model revision.
    checkpoint_every is the number of optimizer updates between periodic saves.
    """
    name, view = method
    training = config["training"]
    start = time.perf_counter()
    saved = None
    elapsed_before = 0.0
    if checkpoint_key is not None:
        if not isinstance(checkpoint_key, str) or not checkpoint_key:
            raise ValueError("Use a nonempty checkpoint_key")
        if type(checkpoint_every) is not int or checkpoint_every < 1:
            raise ValueError("Use a positive integer checkpoint_every")
        run_dir.mkdir(parents=True, exist_ok=True)
        resume_path = run_dir / "resume.pt"
        identity = _resume_identity(checkpoint_key, method, inputs, fold, config, seed, phase,
                                    device, factor_offsets)
        previous_vram = {}
        if resume_path.exists():
            saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            if saved.get("identity") != identity:
                raise ValueError(f"Resume checkpoint identity mismatch at {resume_path}")
            if saved["status"] == "complete":
                return saved["predictions"], saved["details"]
            if saved["status"] not in ("training", "evaluating"):
                raise ValueError(f"Unknown resume checkpoint status at {resume_path}")
            elapsed_before, previous_vram = saved["elapsed_seconds"], saved["vram"]

        def peak_vram():
            return {key: None if value is None else max(value, previous_vram.get(key, 0.0))
                    for key, value in _vram(device).items()}

        def save_resume(status, **payload):
            _save_resume(resume_path, {
                "identity": identity, "status": status, "vram": peak_vram(),
                "elapsed_seconds": elapsed_before + (time.perf_counter() - start), **payload,
            })
    if name in CHEAP_MODELS:
        if factor_offsets is not None:
            raise ValueError("Factor offsets require a neural readout")
        predictions, details = _fit_baseline(name, view, inputs, fold, training)
        details.update(elapsed_seconds=time.perf_counter() - start, fit_device="cpu")
        if checkpoint_key is not None:
            save_resume("complete", predictions=predictions, details=details)
        return predictions, details

    _reset_peak(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, batches, token_cap = build_model(name, view, inputs, config, device)
    resuming_eval = saved is not None and saved["status"] == "evaluating"
    if not resuming_eval:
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
    first_epoch, position, updates = 1, 0, 0
    order = total_loss = None
    if saved is not None:
        history, train_seconds = saved["history"], saved["train_seconds"]
        best_epoch = saved["best_epoch"]
        model.load_state_dict(saved["state_dict"], strict=False)
        if resuming_eval:
            first_epoch = max_epochs + 1
            best_state = saved["state_dict"]
        else:
            optimizer.load_state_dict(saved["optimizer"])
            best_score, best_state = saved["best_score"], saved["best_state"]
            first_epoch, updates = saved["epoch"], saved["updates"]
            order, position = saved["order"], saved["position"]
            if order is not None:
                total_loss = saved["total_loss"].to(device)
        _restore_rng(saved["rng"], rng, device)
        del saved

    if checkpoint_key is not None:
        def save_training(epoch, order, position, loss, seconds):
            save_resume(
                "training", state_dict=_trainable_state(model, copy_to_cpu=False),
                optimizer=optimizer.state_dict(), rng=_rng_state(rng, device),
                epoch=epoch, order=order, position=position, total_loss=loss, updates=updates,
                train_seconds=seconds, history=history, best_score=best_score,
                best_state=best_state, best_epoch=best_epoch,
            )
    for epoch in range(first_epoch, max_epochs + 1):
        model.train()
        if order is None:
            total_loss = torch.zeros((), device=device)
        epoch_start = time.perf_counter()
        if order is None:
            order = rng.permutation(fold.train)
        for rows in _batches(order[position:] if position else order, batch_size):
            check_budget()
            total_loss += len(rows) * _step(model, batches, rows, fit_targets, device,
                                           training, optimizer, parameters, microbatch)
            if checkpoint_key is not None:
                position += len(rows)
                updates += 1
                # Persist before validation, so an interrupted evaluation can be rerun.
                if updates % checkpoint_every == 0 or position == len(order):
                    loss = total_loss.cpu()
                    save_training(epoch, order, position, loss,
                                  train_seconds + (time.perf_counter() - epoch_start))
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
        order, position = None, 0
        if checkpoint_key is not None and epoch < max_epochs:
            save_training(epoch + 1, None, 0, None, train_seconds)
    if best_state is not None and not resuming_eval:
        model.load_state_dict(best_state, strict=False)
    if checkpoint_key is not None and not resuming_eval:
        selected_state = best_state if best_state is not None else _trainable_state(model, copy_to_cpu=False)
        save_resume("evaluating", state_dict=selected_state, rng=_rng_state(rng, device),
                    train_seconds=train_seconds, history=history, best_epoch=best_epoch)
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
        "train_seconds": train_seconds, "elapsed_seconds": elapsed_before + (time.perf_counter() - start),
        "inference_seconds": eval_seconds, "inference_samples_per_second": n_eval / eval_seconds,
        "training_samples_per_second": len(fold.train) * len(history) / train_seconds,
        "input_tokens": {"limit": token_cap, "mean": float(np.mean(lengths)), "max": max(lengths)},
        "backbone_dtype": str(next(model.backbone.parameters()).dtype) if hasattr(model, "backbone") else None,
        "checkpoint": "trainable.pt" if training["save_checkpoints"] else None,
        **(peak_vram() if checkpoint_key is not None else _vram(device)),
    }
    if calibration is not None:
        details["residual_calibration"] = calibration
    if checkpoint_key is not None:
        save_resume("complete", predictions=predictions, details=details)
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
