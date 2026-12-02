"""Train and evaluate matched numeric and frozen-Qwen multi-question market readouts."""
from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
from importlib.metadata import version
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from .rankic import _code_revision, _digest, _environment, _read_json, _write_csv, _write_json
from .reporting import _segments
from .research_diagnostics import _experiment
from .research_market_rotation import _PATCH, _common_assets, _encode_market, _inputs, _intervention_terms, _permutations, _prepare_rotation
from .research_rotation_metrics import _by_scope, _natural_summary, _paired_means, _ratio, _ratio_interval, _intervention_summary
from .research_rotation_run import _label, _probe_design, _standardize


STAGE = "market_qwen_readout"
QUESTIONS = ("rotation", "breadth", "dispersion")
SCALES = ("native", "global_rms", "token_rms")
QWEN_ARMS = tuple(f"{backbone}_{scale}" for backbone in ("random", "pretrained") for scale in SCALES)
ALL_ARMS = ("ridge", "numeric", *QWEN_ARMS)
NEW_ARMS = ("direct", "random_encoder_ridge", "numeric_text", "numeric_selective", "pretrained_lora")
SUPPORTED_ARMS = (*ALL_ARMS, *NEW_ARMS)
QWEN_TRAINING_ARMS = (*QWEN_ARMS, "pretrained_lora")
FIELDS = ("fold", "date", "permutation", "assets", "question", "target", "median", *ALL_ARMS)
_BOUNDS = (np.array([-1.0, 0.0, 0.0], dtype=np.float64), np.array([1.0, 1.0, np.inf], dtype=np.float64))


def question_labels(values: np.ndarray, masks: np.ndarray, minimum: int) -> tuple[tuple[float, float, float], int]:
    """Compute as-of rotation, breadth, and dispersion over the 10-day common asset set."""
    rotation, count = _label(values, masks, minimum)
    assets = _common_assets(values, masks)
    recent = values[-_PATCH:, assets].sum(axis=0, dtype=np.float64)
    return (rotation, float((recent > 0).mean()), float(recent.std())), count


def _fit_weighted_ridge(features: np.ndarray, targets: np.ndarray, median: float, penalty: float,
                        floor: float, natural_weight: float) -> dict:
    draws = features.shape[1] - 1
    if draws < 1 or not 0 < natural_weight < 1:
        raise ValueError("Use at least one permutation draw and a strictly interior natural weight")
    weights = np.full(draws + 1, (1.0 - natural_weight) / draws, dtype=np.float64)
    weights[0] = natural_weight
    flat_x = features.reshape(-1, features.shape[-1]).astype(np.float64)
    flat_y = targets.reshape(-1).astype(np.float64)
    flat_w = np.tile(weights, len(features))
    mean = np.average(flat_x, axis=0, weights=flat_w)
    std = np.sqrt(np.average(np.square(flat_x - mean), axis=0, weights=flat_w))
    active = std >= floor
    design = _probe_design(flat_x, mean, std, active)
    gram = (design * flat_w[:, None]).T @ design + penalty * np.eye(design.shape[1])
    coefficients = np.linalg.solve(gram, (design * flat_w[:, None]).T @ (flat_y - median))
    return {"intercept": float(median), "feature_mean": mean.tolist(), "feature_std": std.tolist(),
            "active_features": active.tolist(), "coefficients": coefficients.tolist()}


def _predict_ridge(features: np.ndarray, fits: list[dict]) -> np.ndarray:
    flat = features.reshape(-1, features.shape[-1]).astype(np.float64)
    columns = []
    for fit in fits:
        mean = np.asarray(fit["feature_mean"], dtype=np.float64)
        std = np.asarray(fit["feature_std"], dtype=np.float64)
        active = np.asarray(fit["active_features"], dtype=bool)
        coef = np.asarray(fit["coefficients"], dtype=np.float64)
        columns.append(fit["intercept"] + _probe_design(flat, mean, std, active) @ coef)
    return np.column_stack(columns).reshape(*features.shape[:-1], len(fits))


def _build_numeric_readout(width: int, heads: int = 4, *, query_features=None, segment_mask=None, segment_count: int = 2):
    import torch
    from torch import nn

    class NumericQueryBlockReadout(nn.Module):
        """Question-conditioned cross-attention and FFN block with one shared scalar head."""

        def __init__(self):
            super().__init__()
            self.query = nn.Parameter(torch.randn(len(QUESTIONS), width) * width ** -0.5)
            if query_features is not None:
                self.register_buffer("query_features", torch.as_tensor(query_features, dtype=torch.float32))
                self.query = nn.Parameter(torch.randn(self.query_features.shape[-1], width) * width ** -0.5)
            self.norm_q = nn.LayerNorm(width)
            self.norm_z = nn.LayerNorm(width)
            self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
            self.ffn = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.GELU(),
                nn.Linear(2 * width, width),
            )
            self.out_norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, 1)
            nn.init.normal_(self.head.weight, std=0.01)
            nn.init.zeros_(self.head.bias)
            self.register_buffer("segment_mask", None)
            if segment_mask is not None:
                mask = torch.as_tensor(segment_mask, dtype=torch.bool)
                if (segment_count < 2 or mask.ndim != 2 or mask.shape[0] != len(QUESTIONS)
                        or mask.shape[1] < segment_count or mask.shape[1] % segment_count or mask.all(1).any()):
                    raise ValueError("Use one nonempty route per question over equal token segments")
                self.segment_mask = mask
                self.segment_embedding = nn.Parameter(torch.randn(segment_count, width) * width ** -0.5)

        def forward(self, z, question_order=None):
            query = self.query if query_features is None else self.query_features @ self.query
            mask = self.segment_mask
            if mask is not None:
                z = z + self.segment_embedding.repeat_interleave(mask.shape[1] // segment_count, dim=0)
            if question_order is not None:
                indices = torch.as_tensor(question_order, device=query.device)
                query = query[indices]
                if mask is not None:
                    mask = mask[indices]
            q = query.unsqueeze(0).expand(len(z), -1, -1)
            z = self.norm_z(z)
            h = q + self.attention(self.norm_q(q), z, z, attn_mask=mask, need_weights=False)[0]
            h = h + self.ffn(h)
            return self.head(self.out_norm(h)).squeeze(-1)

        def predict_batch(self, z):
            return self.forward(z)

    return NumericQueryBlockReadout()


def _build_qwen_readout(backbone, encoded, width: int, projector_hidden: int, scale: str, *, lora=None):
    import torch
    from torch import nn
    from transformers.cache_utils import DynamicCache

    if scale not in SCALES:
        raise ValueError(f"Unsupported RMS scale mode: {scale}")

    class QwenMarketReadout(nn.Module):
        """Frozen Qwen backbone reading shared projected market tokens for multiple prompts."""

        def __init__(self):
            super().__init__()
            self.backbone = backbone.eval().requires_grad_(False)
            self.backbone.config.use_cache = False
            self.scale = scale
            embedding = backbone.get_input_embeddings()
            device = embedding.weight.device
            mask = encoded["attention_mask"].long().to(device)
            if mask.ndim != 2 or mask.shape[0] != len(QUESTIONS):
                raise ValueError("Use one encoded prompt per question")
            # Right-padded prompts are required so mask.sum(1) - 1 addresses the final valid token.
            for row in mask:
                valid = int(row.sum().item())
                if valid < 1 or not bool(row[:valid].all()) or bool(row[valid:].any()):
                    raise ValueError("Prompts must be nonempty and right-padded")
            self.register_buffer("prompt_mask", mask)
            with torch.no_grad():
                prompt = embedding(encoded["input_ids"].long().to(device))
            self.register_buffer("prompt", prompt)
            self.register_buffer("text_rms", prompt.float().square().mean(-1).sqrt()[mask.bool()].mean())
            self.register_buffer("multiplier", torch.ones((), device=device, dtype=torch.float32))
            hidden = backbone.config.hidden_size
            self.projector = nn.Sequential(
                nn.Linear(width, projector_hidden),
                nn.GELU(),
                nn.Linear(projector_hidden, hidden),
            ).to(device)
            self.out_norm = nn.LayerNorm(hidden).to(device)
            self.head = nn.Linear(hidden, 1).to(device)
            nn.init.normal_(self.head.weight, std=0.01)
            nn.init.zeros_(self.head.bias)
            # Match projector and head initialization between frozen and LoRA arms.
            if lora is not None:
                from peft import LoraConfig, get_peft_model

                self.backbone = get_peft_model(self.backbone, LoraConfig(
                    r=lora["rank"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                    target_modules=lora["targets"], bias="none",
                ))

        def train(self, mode: bool = True):
            super().train(mode)
            if lora is None:
                self.backbone.eval()
            return self

        @torch.no_grad()
        def calibrate(self, z):
            native = self.projector(z).float().square().mean(-1).sqrt().mean()
            if self.scale == "global_rms":
                self.multiplier.copy_(self.text_rms / native.clamp_min(1e-8))
            return {"initial_market_rms": float(native), "text_rms": float(self.text_rms),
                    "fixed_multiplier": float(self.multiplier)}

        def project(self, z):
            projected = self.projector(z)
            if self.scale == "token_rms":
                factor = self.text_rms * (projected.float().square().mean(-1, keepdim=True) + 1e-8).rsqrt()
                return projected * factor.to(projected.dtype)
            return projected * self.multiplier.to(projected.dtype)

        def _read(self, z, layers=()):
            projected = self.project(z)
            count, length, dim = projected.shape
            questions = len(self.prompt)
            financial = projected[:, None].expand(-1, questions, -1, -1).reshape(-1, length, dim)
            prompts = self.prompt.repeat(count, 1, 1)
            x = torch.cat((financial.to(prompts.dtype), prompts), dim=1)
            mask = torch.cat((self.prompt_mask.new_ones(len(x), length), self.prompt_mask.repeat(count, 1)), dim=1)
            position_ids = mask.cumsum(-1) - 1
            position_ids = position_ids.clamp_min(0)
            selected = torch.arange(len(x), device=x.device), mask.sum(1) - 1
            out = self.backbone(inputs_embeds=x, attention_mask=mask, position_ids=position_ids,
                                output_hidden_states=bool(layers), use_cache=False, return_dict=True)
            last = out.last_hidden_state[selected].float()
            score = self.head(self.out_norm(last)).reshape(count, questions)
            features = {}
            if layers:
                features = {"projector": projected.float().mean(1),
                            **{f"layer_{i}": out.hidden_states[i][selected].float().reshape(count, questions, dim)
                               for i in layers},
                            "final": last.reshape(count, questions, dim)}
            return score, features

        def forward(self, z):
            return self._read(z)[0]

        def diagnostic_features(self, z, layers):
            return self._read(z, layers)[1]

        @torch.inference_mode()
        def predict_batch(self, z):
            """Reuse the shared market-prefix KV cache across all prompts during inference."""
            projected = self.project(z).to(self.prompt.dtype)
            count, length, _ = projected.shape
            questions = len(self.prompt)
            prefix_mask = self.prompt_mask.new_ones(count, length)
            prefix_pos = torch.arange(length, device=projected.device).unsqueeze(0).expand(count, -1)
            prefix_out = self.backbone(inputs_embeds=projected, attention_mask=prefix_mask,
                                       position_ids=prefix_pos, use_cache=True, return_dict=True)
            past = prefix_out.past_key_values
            cache = DynamicCache()
            for layer_idx, (keys, values) in enumerate(zip(past.key_cache, past.value_cache, strict=True)):
                cache.update(keys.repeat_interleave(questions, dim=0), values.repeat_interleave(questions, dim=0), layer_idx)
            prompts = self.prompt.repeat(count, 1, 1)
            prompt_mask = self.prompt_mask.repeat(count, 1)
            full_mask = torch.cat((self.prompt_mask.new_ones(count * questions, length), prompt_mask), dim=1)
            suffix_pos = length + (prompt_mask.cumsum(-1) - 1).clamp_min(0)
            suffix_out = self.backbone(inputs_embeds=prompts, attention_mask=full_mask, position_ids=suffix_pos,
                                       past_key_values=cache, use_cache=False, return_dict=True)
            last = suffix_out.last_hidden_state[torch.arange(len(prompts), device=projected.device), prompt_mask.sum(1) - 1]
            return self.head(self.out_norm(last.float())).reshape(count, questions)

    return QwenMarketReadout()


def _schedule_batches(n_days: int, n_draws: int, updates: int, batch_days: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic paired (natural, permuted) mini-batch schedule over whole epochs."""
    if batch_days < 1 or batch_days > n_days or n_draws < 1 or updates < 1:
        raise ValueError("Use valid batch_days, permutation draws, and optimizer update counts")
    rng = np.random.default_rng(seed)
    batches = []
    order = np.empty(0, dtype=np.int64)
    cursor = 0
    for _ in range(updates):
        if cursor + batch_days > len(order):
            order = rng.permutation(n_days)
            cursor = 0
        days = order[cursor:cursor + batch_days]
        cursor += batch_days
        draws = rng.integers(1, n_draws + 1, size=batch_days)
        batches.append((days, draws))
    return batches


def _cosine_lr(step: int, total: int, warmup: int, peak_lr: float, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _fit_and_predict(model, train_z, train_target: np.ndarray, test_z, *, lr: float, settings: dict,
                     schedule: list[tuple[np.ndarray, np.ndarray]], check_budget,
                     checkpoint: Path | None = None, identity: dict | None = None,
                     preflight: bool = False, deadline: float | None = None) -> tuple[np.ndarray, dict]:
    import torch
    from torch.nn import functional as F

    from .rankic_fit import _rng_state, _save_resume, _restore_rng, _trainable_state

    device = next(p.device for p in model.parameters())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    n_draws = train_target.shape[1] - 1
    weights = np.full(n_draws + 1, 0.5 / n_draws, dtype=np.float64)
    weights[0] = 0.5
    mean = np.average(train_target, axis=1, weights=weights).mean(axis=0)
    std = np.sqrt(np.average(np.square(train_target - mean), axis=1, weights=weights).mean(axis=0))
    if np.any(std <= 0):
        raise ValueError("Nonconstant training targets are required for every question")
    y = torch.tensor((train_target - mean) / std, dtype=torch.float32, device=device)

    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in trainable]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=settings["weight_decay"])
    updates = len(schedule)
    warmup = settings["warmup_steps"]
    min_ratio = settings["min_lr_ratio"]
    delta = settings["huber_delta"]
    clip = settings["grad_clip"]
    microbatch = settings["microbatch_panels"]
    if microbatch < 2 or microbatch % 2:
        raise ValueError("Use an even microbatch_panels count so natural/permuted pairs stay aligned")

    if preflight:
        schedule = [schedule[0]] * updates
    checkpoint_every = settings.get("checkpoint_every", 8)
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("Use a positive checkpoint interval")
    started = time.perf_counter()
    losses = []
    first_grad_info = {}
    first_step_seconds = None
    prior_fit_seconds = 0.0
    rng = np.random.default_rng(settings.get("seed", 0))
    parameters = dict(trainable)
    buffers = {name: buffer for name, buffer in model.named_buffers() if name in {"multiplier", "text_rms"}}
    state_identity = {
        "format": 1, "run": identity,
        "optimizer": "AdamW", "scheduler": "cosine_from_step", "grad_scaler": None,
        "schedule_sha256": _digest([[days.tolist(), draws.tolist()] for days, draws in schedule]),
        "settings_sha256": _digest(settings), "learning_rate": lr, "torch": str(torch.__version__),
        "target_mean": mean.tolist(), "target_std": std.tolist(),
        "trainable": {name: list(param.shape) for name, param in trainable},
    }
    if checkpoint is not None:
        if identity is None:
            raise ValueError("A readout checkpoint requires data and model identity")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state["identity"] != state_identity:
                raise ValueError(f"Market readout checkpoint identity mismatch: {checkpoint}")
            if state["parameters"].keys() != parameters.keys() or state["buffers"].keys() != buffers.keys():
                raise ValueError(f"Market readout checkpoint parameters mismatch: {checkpoint}")
            with torch.no_grad():
                for name, value in {**parameters, **buffers}.items():
                    value.copy_(state["parameters"].get(name, state["buffers"].get(name)))
            optimizer.load_state_dict(state["optimizer"])
            losses = state["losses"]
            if state["step"] != len(losses) or len(losses) > updates:
                raise ValueError(f"Invalid sampler cursor: {checkpoint}")
            first_grad_info = state["first_grad_info"]
            first_step_seconds = state["first_step_seconds"]
            prior_fit_seconds = state["fit_seconds"]
            _restore_rng(state["rng"], rng, device)
            np.random.set_state(state["numpy_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(state["cuda_rng_all"])
            if "prediction" in state:
                return state["prediction"], state["details"]

    def save(fit_seconds, **extra):
        if checkpoint is not None:
            _save_resume(checkpoint, {
                "identity": state_identity, "step": len(losses), "parameters": _trainable_state(model),
                "buffers": {name: value.detach().cpu() for name, value in buffers.items()},
                "optimizer": optimizer.state_dict(), "rng": _rng_state(rng, device),
                "numpy_rng": np.random.get_state(),
                "cuda_rng_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "losses": losses, "first_grad_info": first_grad_info, "first_step_seconds": first_step_seconds,
                "fit_seconds": fit_seconds, "attempt_budget_deadline": deadline,
                "gpu_budget_receipt": os.environ.get("QWEN_GPU_BUDGET_RECEIPT"), **extra,
            })

    model.train()
    for step in range(len(losses), updates):
        days, draws = schedule[step]
        check_budget()
        if step == 0:
            first_step_start = time.perf_counter()
            initial = {name: p.detach().clone() for name, p in trainable}
            frozen_versions = {name: p._version for name, p in model.named_parameters() if not p.requires_grad}
        current_lr = _cosine_lr(step, updates, warmup, lr, min_ratio)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        day_idx = np.repeat(days, 2)
        draw_idx = np.empty(len(day_idx), dtype=np.int64)
        draw_idx[0::2] = 0
        draw_idx[1::2] = draws
        z_batch = train_z[day_idx, draw_idx]
        y_batch = y[day_idx, draw_idx]
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        total_panels = len(z_batch)
        for start in range(0, total_panels, microbatch):
            zb = z_batch[start:start + microbatch].to(device)
            yb = y_batch[start:start + microbatch]
            pred = model(zb)
            if not torch.isfinite(zb).all() or not torch.isfinite(pred).all():
                raise FloatingPointError(f"Nonfinite readout input or output at step {step + 1}")
            loss = F.huber_loss(pred, yb, reduction="sum", delta=delta) / (total_panels * yb.shape[-1])
            invariance_weight = settings.get("invariance_weight", 0.0)
            if invariance_weight:
                # Only breadth and dispersion are invariant to the earlier-asset permutation.
                diff = pred[1::2, 1:] - pred[0::2, 1:]
                loss = loss + invariance_weight * F.huber_loss(
                    diff, torch.zeros_like(diff), reduction="sum", delta=delta,
                ) / total_panels
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Readout training produced nonfinite loss at step {step + 1}")
            loss.backward()
            step_loss += float(loss.detach())
        if step == 0:
            proj_sq = sum(float(p.grad.detach().float().square().sum()) for name, p in trainable if name.startswith("projector.") and p.grad is not None)
            head_sq = sum(float(p.grad.detach().float().square().sum()) for name, p in trainable if name.startswith("head.") and p.grad is not None)
            total_sq = sum(float(p.grad.detach().float().square().sum()) for _, p in trainable if p.grad is not None)
            lora_sq = sum(float(p.grad.detach().float().square().sum()) for name, p in trainable
                          if ".lora_" in name and p.grad is not None)
            first_grad_info = {"total": total_sq ** 0.5, "projector": proj_sq ** 0.5,
                               "head": head_sq ** 0.5, "lora": lora_sq ** 0.5}
        torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
        optimizer.step()
        losses.append(step_loss)
        if step == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            first_step_seconds = time.perf_counter() - first_step_start
            deltas = {name: float((p.detach().float() - initial[name].float()).norm()) for name, p in trainable}
            first_grad_info.update(
                projector_update=sum(v for name, v in deltas.items() if name.startswith("projector.")),
                lora_update=sum(v for name, v in deltas.items() if ".lora_" in name),
                frozen_unchanged=all(p._version == frozen_versions[name] and p.grad is None
                                     for name, p in model.named_parameters() if not p.requires_grad),
            )
            for group, present in (("projector", hasattr(model, "projector")),
                                   ("lora", any(".lora_" in name for name in parameters))):
                if present and not (first_grad_info[group] > 0 and first_grad_info[f"{group}_update"] > 0):
                    raise RuntimeError(f"The {group} received no gradient or update")
            if not first_grad_info["frozen_unchanged"]:
                raise RuntimeError("A frozen parameter changed in the first readout step")
        if step == 0 or (step + 1) % checkpoint_every == 0 or step + 1 == updates:
            save(prior_fit_seconds + time.perf_counter() - started)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_seconds = prior_fit_seconds + time.perf_counter() - started

    model.eval()
    eval_start = time.perf_counter()
    preds = []
    infer_batch = settings["inference_batch_panels"]
    with torch.inference_mode():
        for start in range(0, len(test_z), infer_batch):
            check_budget()
            zb = test_z[start:start + infer_batch].to(device)
            preds.append(model.predict_batch(zb).float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_seconds = time.perf_counter() - eval_start
    raw = np.concatenate(preds, axis=0)
    prediction = np.clip(mean + raw * std, _BOUNDS[0], _BOUNDS[1])
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Readout produced nonfinite evaluation predictions")
    vram = ({"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2 ** 20,
             "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2 ** 20}
            if device.type == "cuda" else {"peak_allocated_mib": None, "peak_reserved_mib": None})
    stride = max(1, updates // 24)
    sampled_losses = [{"step": i + 1, "loss": losses[i]} for i in range(0, updates, stride)]
    if sampled_losses[-1]["step"] != updates:
        sampled_losses.append({"step": updates, "loss": losses[-1]})
    details = {
        "learning_rate": lr,
        "updates": updates,
        "trainable_parameters": sum(p.numel() for p in params),
        "first_step_grad_norms": first_grad_info,
        "first_step_seconds": first_step_seconds,
        "trainable_parameter_names": list(parameters),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "mean_last_16_loss": float(np.mean(losses[-16:])),
        "sampled_losses": sampled_losses,
        "fit_seconds": fit_seconds,
        "evaluation_seconds": eval_seconds,
        "target_mean": mean.tolist(),
        "target_std": std.tolist(),
        **vram,
    }
    if preflight:
        with torch.inference_mode():
            sample = train_z[:2, 0].to(device)
            observed = model(sample)
            zero_market = model(torch.zeros_like(sample))
            market_effect = observed - zero_market
            if hasattr(model, "diagnostic_features"):
                features = model.diagnostic_features(sample, (1,))
                if not all(torch.isfinite(tensor).all() for tensor in features.values()):
                    raise FloatingPointError("Nonfinite projector or hidden state in the readout preflight")
            details["preflight"] = {
                "fixed_batch_loss_ratio": losses[-1] / max(losses[0], 1e-12),
                "market_ablation_max_abs_delta": float(market_effect.abs().max()),
                "market_question_interaction_max_abs_delta": float((market_effect - market_effect[:, :1]).abs().max()),
                "question_max_abs_delta": float((observed - observed[:, :1]).abs().max()),
            }
        repeat = details["preflight"]
        if not (repeat["fixed_batch_loss_ratio"] <= settings.get("preflight_max_loss_ratio", 0.8)
                and repeat["market_ablation_max_abs_delta"] > 1e-6
                and repeat["question_max_abs_delta"] > 1e-6
                and repeat["market_question_interaction_max_abs_delta"] > 1e-6):
            raise RuntimeError(f"Market readout failed the preflight: {repeat}")
    save(fit_seconds, prediction=prediction, details=details)
    return prediction, details


def _shift_summary(terms, segments, settings, min_blocks):
    (shift, perm_mae), samples = _paired_means(terms, segments, settings, min_blocks)
    return {
        "prediction_shift_mae": shift,
        "prediction_shift_ci": _paired_interval(samples, 0),
        "permutation_mae": perm_mae,
        "permutation_mae_ci": _paired_interval(samples, 1),
    }


def _paired_interval(samples, column: int):
    if samples is None:
        return None
    from .reporting import _interval

    return _interval(samples[column])


def _contrast_summary(terms, segments, settings, min_blocks, *, include_tracking: bool):
    if include_tracking:
        losses, tracking = terms
        (nat_gain, perm_gain), loss_samples = _paired_means(losses, segments, settings, min_blocks)
        (cov_delta, var), track_samples = _paired_means(tracking, segments, settings, min_blocks)
        return {
            "natural_mae_improvement": nat_gain,
            "natural_mae_improvement_ci": _paired_interval(loss_samples, 0),
            "permutation_mae_improvement": perm_gain,
            "permutation_mae_improvement_ci": _paired_interval(loss_samples, 1),
            "tracking_slope_delta": _ratio(cov_delta, var),
            "tracking_slope_delta_ci": _ratio_interval(*track_samples) if track_samples is not None else None,
        }
    (nat_gain, shift_gain), samples = _paired_means(terms, segments, settings, min_blocks)
    return {
        "natural_mae_improvement": nat_gain,
        "natural_mae_improvement_ci": _paired_interval(samples, 0),
        "shift_mae_reduction": shift_gain,
        "shift_mae_reduction_ci": _paired_interval(samples, 1),
    }


def evaluate_market_qwen(rows, protocol: dict, arms: tuple[str, ...] = ALL_ARMS, *,
                         extra_pairs=(), question_arms=None) -> dict:
    """Replay paired natural, permutation, and contrast statistics from prediction rows."""
    price = protocol["price_config"]
    starts = price["split"]["validation_starts"]
    stops = dict(zip(starts, [*starts[1:], price["split"]["test_start"]], strict=True))
    draws = protocol["intervention"]["permutations_per_date"]
    settings = protocol["inference"]
    threshold = protocol["gates"]["min_mae_improvement_vs_median"]

    by_question = {q: [] for q in QUESTIONS}
    for row in rows:
        q = row["question"]
        if q not in by_question:
            raise ValueError(f"Unsupported market question: {q!r}")
        by_question[q].append(row)

    per_arm = {q: {} for q in QUESTIONS}
    contrasts = {q: {} for q in QUESTIONS}
    coverage_report = None
    expected_keys = None
    for question in QUESTIONS:
        enabled = arms if question_arms is None else question_arms[question]
        panels = by_question[question]
        natural = {}
        shuffled = {}
        for row in panels:
            fold, day = row["fold"], row["date"]
            if fold not in stops or not fold <= day < stops[fold]:
                raise ValueError(f"Evaluation date outside fold scope: {(fold, day)!r}")
            perm = int(row["permutation"])
            key = (fold, day)
            if perm == -1:
                if key in natural:
                    raise ValueError(f"Duplicate natural row at {key} for {question}")
                natural[key] = row
                shuffled.setdefault(key, {})
            elif 0 <= perm < draws:
                shuffled.setdefault(key, {})
                if perm in shuffled[key]:
                    raise ValueError(f"Duplicate permutation {perm} at {key} for {question}")
                shuffled[key][perm] = row
            else:
                raise ValueError(f"Invalid permutation index {perm} at {key}")
        keys = sorted(natural)
        if not keys:
            raise ValueError(f"No evaluation rows for {question}")
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise ValueError(f"Evaluation dates for {question} disagree with rotation")
        for key in keys:
            if set(shuffled[key]) != set(range(draws)):
                raise ValueError(f"Incomplete permutations at {key} for {question}")
            if question != "rotation":
                ref_target = float(natural[key]["target"])
                if any(float(shuffled[key][d]["target"]) != ref_target for d in range(draws)):
                    raise ValueError(f"Permuting earlier patch changed {question} target at {key}")

        segments = _segments([(fold, day, i) for i, (fold, day) in enumerate(keys)])
        fold_segments = {fold: [part for part in segments if part[0][0] == fold] for fold in starts}
        if coverage_report is None:
            block = settings["block_length"]
            coverage_report = {
                "evaluation_coverage": {
                    fold: sum(map(len, parts)) / (date.fromisoformat(stops[fold]) - date.fromisoformat(fold)).days
                    for fold, parts in fold_segments.items()
                },
                "equivalent_blocks": sum(len(part) // block for part in segments),
                "fixed_dates": sum(len(part) for part in segments if len(part) <= block),
                "n_natural_dates": len(keys),
                "n_permutation_panels": len(keys) * draws,
            }

        target_nat = np.array([float(natural[k]["target"]) for k in keys], dtype=np.float64)
        median_nat = np.array([float(natural[k]["median"]) for k in keys], dtype=np.float64)
        median_loss = np.abs(target_nat - median_nat)
        target_perm = np.array([[float(shuffled[k][d]["target"]) for d in range(draws)] for k in keys], dtype=np.float64)

        nat_losses = {}
        perm_terms = {}
        shifts = {}
        for arm in enabled:
            pred_nat = np.array([float(natural[k][arm]) for k in keys], dtype=np.float64)
            pred_perm = np.array([[float(shuffled[k][d][arm]) for d in range(draws)] for k in keys], dtype=np.float64)
            if not (np.isfinite(pred_nat).all() and np.isfinite(pred_perm).all()):
                raise ValueError(f"Nonfinite prediction for {arm} on {question}")
            loss = nat_losses[arm] = np.abs(target_nat - pred_nat)
            nat_vs_median = _by_scope(
                lambda t, s, cfg, mb: _natural_summary(t, s, cfg, mb, model_field="model_mae"),
                np.column_stack((median_loss, loss)), segments, fold_segments, settings,
            )
            if question == "rotation":
                terms = perm_terms[arm] = _intervention_terms(target_perm, pred_perm)
                intervention = _by_scope(
                    _intervention_summary,
                    (np.column_stack((terms["zero_mae"], terms["model_mae"])),
                     np.column_stack((terms["covariance"], terms["target_variance"]))),
                    segments, fold_segments, settings,
                )
                med_ok = bool(nat_vs_median["pooled"]["ci"] is not None
                              and nat_vs_median["pooled"]["ci"][0] > 0
                              and nat_vs_median["pooled"]["relative_improvement"] >= threshold
                              and all(s["relative_improvement"] > 0 for s in nat_vs_median["by_fold"].values()))
                mae_ok = bool(intervention["pooled"]["mae_gain_ci"] is not None
                              and intervention["pooled"]["mae_gain_ci"][0] > 0
                              and all(s["mae_gain"] > 0 for s in intervention["by_fold"].values()))
                slope_ok = bool(intervention["pooled"]["tracking_slope_ci"] is not None
                                and intervention["pooled"]["tracking_slope_ci"][0] > 0
                                and all(s["tracking_slope"] is not None and s["tracking_slope"] > 0
                                        for s in intervention["by_fold"].values()))
                per_arm[question][arm] = {
                    "natural_vs_median": nat_vs_median,
                    "intervention": intervention,
                    "gates": {"natural_vs_median": med_ok, "intervention_mae": mae_ok,
                              "intervention_tracking": slope_ok, "overall": bool(med_ok and mae_ok and slope_ok)},
                }
            else:
                shift = shifts[arm] = np.abs(pred_perm - pred_nat[:, None]).mean(axis=1)
                perm_mae = np.abs(pred_perm - target_perm).mean(axis=1)
                intervention = _by_scope(_shift_summary, np.column_stack((shift, perm_mae)),
                                         segments, fold_segments, settings)
                per_arm[question][arm] = {"natural_vs_median": nat_vs_median, "intervention": intervention}

        pair_specs = []
        for scale in SCALES:
            if f"pretrained_{scale}" in nat_losses and f"random_{scale}" in nat_losses:
                pair_specs.append((f"pretrained_vs_random_{scale}", f"random_{scale}", f"pretrained_{scale}"))
        for backbone in ("random", "pretrained"):
            for scale in ("global_rms", "token_rms"):
                if f"{backbone}_{scale}" in nat_losses and f"{backbone}_native" in nat_losses:
                    pair_specs.append((f"{backbone}_{scale}_vs_native", f"{backbone}_native", f"{backbone}_{scale}"))
        for arm in enabled:
            if arm in QWEN_TRAINING_ARMS:
                if "numeric" in nat_losses:
                    pair_specs.append((f"{arm}_vs_numeric", "numeric", arm))
                if "ridge" in nat_losses:
                    pair_specs.append((f"{arm}_vs_ridge", "ridge", arm))
        for base, candidate in (("ridge", "numeric"), ("ridge", "numeric_text"),
                                ("numeric", "numeric_text"), ("random_encoder_ridge", "ridge"),
                                ("pretrained_native", "pretrained_lora"),
                                ("numeric", "numeric_selective")):
            if base in nat_losses and candidate in nat_losses:
                pair_specs.append((f"{candidate}_vs_{base}", base, candidate))

        for name, base, cand in (*pair_specs, *extra_pairs):
            if question == "rotation":
                left, right = perm_terms[base], perm_terms[cand]
                payload = (np.column_stack((nat_losses[base] - nat_losses[cand],
                                            left["model_mae"] - right["model_mae"])),
                           np.column_stack((right["covariance"] - left["covariance"], left["target_variance"])))
                summary = _by_scope(lambda t, s, cfg, mb: _contrast_summary(t, s, cfg, mb, include_tracking=True),
                                    payload, segments, fold_segments, settings)
            else:
                payload = np.column_stack((nat_losses[base] - nat_losses[cand], shifts[base] - shifts[cand]))
                summary = _by_scope(lambda t, s, cfg, mb: _contrast_summary(t, s, cfg, mb, include_tracking=False),
                                    payload, segments, fold_segments, settings)
            contrasts[question][name] = {"baseline": base, "candidate": cand, **summary}

    return {"coverage": coverage_report, "metrics": per_arm, "contrasts": contrasts}


def _text_query_features(prompts: list[str]) -> np.ndarray:
    tokens = [set(re.findall(r"[a-z]+", prompt.lower())) for prompt in prompts]
    vocabulary = sorted(set.union(*tokens))
    features = np.asarray([[word in words for word in vocabulary] for words in tokens], dtype=np.float32)
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def _cached_tokens(path: Path, identity: dict, build):
    import torch

    from .rankic_fit import _save_resume

    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Market token cache identity mismatch: {path}")
        return tuple(saved["tensors"])
    tensors = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_resume(path, {"identity": identity, "tensors": tensors})
    return tensors


def _layer_probes(model, entry, settings, protocol, check_budget):
    import torch

    layer_count = model.backbone.config.num_hidden_layers
    layers = tuple(sorted({1, layer_count // 2} - {0, layer_count}))
    width = entry["train_z"].shape[-1]
    generator = torch.Generator().manual_seed(settings["seed"])
    sketch = torch.randn((model.backbone.config.hidden_size, width), generator=generator) / width ** 0.5
    device = next(model.parameters()).device
    train, test = {}, {}
    with torch.inference_mode():
        for panels, storage in ((entry["train_z"].flatten(0, 1), train), (entry["test_z"], test)):
            for part in panels.split(settings["inference_batch_panels"]):
                check_budget()
                values = model.diagnostic_features(part.to(device), layers)
                values["Z"] = part.mean(dim=-2)
                for name, value in values.items():
                    small = value.cpu() if name == "Z" else value.cpu() @ sketch
                    if not torch.isfinite(small).all():
                        raise FloatingPointError(f"Nonfinite diagnostic features at {name}")
                    storage.setdefault(name, []).append(small.numpy())
    result = {}
    for name in train:
        train_features = np.concatenate(train[name])
        test_features = np.concatenate(test[name])
        train_y, test_y = entry["train_y"], entry["test_y"]
        columns = {}
        for q, question in enumerate(QUESTIONS):
            tr = train_features if train_features.ndim == 2 else train_features[:, q]
            te = test_features if test_features.ndim == 2 else test_features[:, q]
            fit = _fit_weighted_ridge(tr.reshape(*train_y.shape[:2], width), train_y[..., q],
                                     entry["median"][q], protocol["probe"]["ridge_penalty"],
                                     protocol["probe"]["feature_scale_floor"], 0.5)
            prediction = _predict_ridge(te, [fit]).reshape(test_y.shape[:2])
            prediction = np.clip(prediction, _BOUNDS[0][q], _BOUNDS[1][q])
            columns[question] = {
                "natural_mae": float(np.abs(prediction[:, 0] - test_y[:, 0, q]).mean()),
                "permutation_mae": float(np.abs(prediction[:, 1:] - test_y[:, 1:, q]).mean()),
                "prediction_abs_change": float(np.abs(prediction[:, 1:] - prediction[:, :1]).mean()),
            }
        result[name] = columns
    return result


def _validate_spec(spec: dict) -> None:
    from .research_runtime import PINNED_MODELS

    if (spec.get("stage") != STAGE or spec.get("phase") != "validation"
            or spec.get("device") not in {"cpu", "cuda"}
            or spec.get("train_date_split") not in {"pretraining_dates", "probe_dates"}
            or type(spec.get("timeout_seconds")) is not int or spec["timeout_seconds"] < 1
            or tuple(spec.get("questions", ())) != QUESTIONS
            or len(spec.get("prompts", ())) != len(QUESTIONS)
            or re.fullmatch(r"[0-9a-f]{40}", spec.get("revision", "")) is None
            or re.fullmatch(r"[0-9a-f]{64}", spec.get("parent_experiment_sha256", "")) is None):
        raise ValueError("Use an approved frozen market Qwen readout specification")
    arms = tuple(spec.get("arms", ALL_ARMS))
    if not arms or len(arms) != len(set(arms)) or any(arm not in SUPPORTED_ARMS for arm in arms):
        raise ValueError("Specify a deduplicated nonempty subset of approved readout arms")
    if any(arm in QWEN_TRAINING_ARMS for arm in arms) and PINNED_MODELS.get(spec.get("model")) != spec["revision"]:
        raise ValueError("Use a pinned research backbone")
    if "pretrained_lora" in arms and not spec.get("lora"):
        raise ValueError("The LoRA arm requires a frozen adapter configuration")
    if spec.get("encoder_device", spec["device"]) not in {"cpu", spec["device"]}:
        raise ValueError("Use the task device or CPU for the market encoder")
    if spec.get("backbone_precision", "auto") not in {"auto", "float16"}:
        raise ValueError("Unsupported backbone precision")


def run(spec: dict, output: Path, batch: Path, *, cache: Path | None = None,
        parent_dir: Path | None = None, checkpoint_root: Path | None = None,
        state_root: Path | None = None, token_cache: Path | None = None) -> None:
    import torch
    from .encoder import EncoderConfig, MarketPanelEncoder
    from .rankic_models import qwen_dtype

    _validate_spec(spec)
    started = time.perf_counter()
    device = torch.device(spec["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The market Qwen readout needs the assigned CUDA device")
    if spec.get("requires_durable_lease") and not (state_root and os.environ.get("QWEN_GPU_BUDGET_RECEIPT")):
        raise ValueError("Launch this experiment through the durable GPU budget controller")
    encoder_device = torch.device(spec.get("encoder_device", spec["device"]))
    torch.set_num_threads(spec.get("cpu_threads", 2))
    torch.set_num_interop_threads(1)

    deadline = float(os.environ.get("QWEN_TASK_DEADLINE", str(time.time() + spec["timeout_seconds"])))
    if not math.isfinite(deadline):
        raise ValueError("QWEN_TASK_DEADLINE must be finite")

    def check_budget():
        if time.time() >= deadline:
            raise TimeoutError("The market Qwen readout reached its task time limit")

    parent_name = spec["parent"]
    parent = parent_dir if parent_dir is not None else batch / "inputs" / parent_name
    reference = _read_json(parent / "report.json")
    parent_recipe = _read_json(parent / "experiment.json")
    if _digest(parent_recipe) != reference["experiment_sha256"] or reference["experiment_sha256"] != spec["parent_experiment_sha256"]:
        raise ValueError("Parent market encoder experiment digest mismatch")
    protocol = reference["config"]
    price_cache = cache if cache is not None else batch / "cache" / "coinmetrics"
    data, audit = _prepare_rotation(protocol, price_cache, cached_only=cache is not None)
    if audit["status"] != "pass" or _digest(audit) != reference["coverage_sha256"]:
        raise ValueError("Market coverage audit differs from the frozen parent experiment")
    if _digest(data.manifest) != protocol["price_manifest_sha256"]:
        raise ValueError("Coin Metrics manifest differs from the frozen parent experiment")

    arms = tuple(spec.get("arms", ALL_ARMS))
    folds = list(audit["folds"])
    dtype = qwen_dtype(device)
    has_qwen = any(arm in QWEN_TRAINING_ARMS for arm in arms)
    if spec.get("backbone_precision") == "float16":
        if device.type != "cuda":
            raise ValueError("The float16 backbone arm requires CUDA")
        dtype = torch.float16
    state_root = state_root if state_root is not None else output / "runs"
    token_cache = token_cache if token_cache is not None else batch / "cache" / "market-tokens"
    code_sha = _code_revision()
    training = spec["training"]
    identity = {
        "parent": parent_name,
        "parent_experiment_sha256": reference["experiment_sha256"],
        "coverage_sha256": _digest(audit),
        "price_manifest_sha256": protocol["price_manifest_sha256"],
        "arms": list(arms),
    }
    run_spec = {k: v for k, v in spec.items() if k not in {"task_id", "timeout_seconds", "resume_from"}}
    run_spec_digest = _digest(run_spec)
    report = {
        "schema_version": 1,
        "task_id": spec["task_id"],
        "stage": STAGE,
        "phase": "validation",
        "claim_scope": protocol["claim_scope"],
        "status": "running",
        "config": spec,
        "environment": {**_environment(device, require_transformers=has_qwen), "backbone_dtype": str(dtype),
                        "quantization": None,
                        "peft": version("peft")
                        if "pretrained_lora" in arms else None},
        **identity,
        "expected_runs": [f"{fold}/{arm}" for arm in arms for fold in folds],
        "completed_runs": [],
        "runs": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    _experiment(output, report, identity)
    _write_json(output / "coverage_audit.json", audit)
    _write_json(output / "data_manifest.json", data.manifest)
    state_root.mkdir(parents=True, exist_ok=True)

    checkpoints = {row["path"]: row for row in _read_json(parent / "checkpoint_manifest.json")}
    indices = {str(day): idx for idx, day in enumerate(data.dates)}
    minimum = protocol["price_config"]["data"]["min_assets"]
    cfg = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items()
                                         if k not in {"architecture", "channels"}})

    # Pre-encode all training and evaluation panels ONCE per fold with the verified frozen encoder.
    fold_cache = {}
    train_draws = spec["training_draws"]
    eval_draws = protocol["intervention"]["permutations_per_date"]
    eval_seed = protocol["intervention"]["seed"]
    for fold, coverage in audit["folds"].items():
        check_budget()
        rel_path = f"results/{parent_name}/runs/{fold}/encoder.pt"
        entry = checkpoints[rel_path]
        ckpt_path = (checkpoint_root / rel_path) if checkpoint_root is not None else (parent / "runs" / fold / "encoder.pt")
        payload = ckpt_path.read_bytes()
        if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Frozen encoder checksum mismatch for {fold}")
        encoder = MarketPanelEncoder(cfg).eval().requires_grad_(False)
        encoder.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        encoder.to(encoder_device)
        normalization = reference["runs"][f"{fold}/pretraining"]["normalization"]

        def encode_split(dates, draws, seed, market_encoder):
            z_list, y_list, counts = [], [], []
            with torch.inference_mode():
                for day in dates:
                    check_budget()
                    raw, mask = _inputs(data, indices[day])
                    windows = [(raw, mask), *_permutations(raw, mask, day, draws, seed)]
                    targets, c = zip(*(question_labels(v, m, minimum) for v, m in windows), strict=True)
                    targets = np.asarray(targets, dtype=np.float64)
                    if len(set(c)) != 1 or np.any(targets[:, 1:] != targets[:1, 1:]):
                        raise ValueError(f"Earlier-patch permutation changed coverage or recent-patch labels on {day}")
                    vals, obs = map(torch.from_numpy, _standardize(windows, normalization))
                    tokens = _encode_market(market_encoder, vals.to(encoder_device), obs.to(encoder_device)).cpu()
                    if not torch.isfinite(tokens).all():
                        raise FloatingPointError(f"Nonfinite frozen market tokens on {day}")
                    z_list.append(tokens)
                    y_list.append(targets)
                    counts.append(int(c[0]))
            return torch.stack(z_list), torch.from_numpy(np.stack(y_list)), torch.tensor(counts)

        train_dates = coverage[spec["train_date_split"]]
        eval_dates = coverage["evaluation_dates"]
        if spec.get("max_eval_dates"):
            eval_dates = eval_dates[:spec["max_eval_dates"]]
        t0 = time.perf_counter()
        cache_key = {"format": 2, "code_sha256": code_sha, "fold": fold,
                     "price_manifest_sha256": protocol["price_manifest_sha256"],
                     "normalization": normalization, "weights_sha256": entry["sha256"],
                     "encoder": protocol["encoder"],
                     "minimum_assets": minimum, "patch_index": protocol["intervention"]["patch_index"]}
        # Cache by the encoding backend rather than whether language dependencies are installed.
        cache_key["device"] = {k: str(report["environment"][k]) for k in ("torch", "numpy")}
        cache_key["device"].update(device=str(encoder_device),
                                   gpu=report["environment"]["gpu"] if encoder_device.type == "cuda" else None,
                                   cuda=report["environment"]["cuda"] if encoder_device.type == "cuda" else None)
        keys = {}
        def split(dates, draws, seed, market_encoder, key, name):
            cache_id = {**key, "dates": dates, "draws": draws, "seed": seed}
            keys[name] = _digest(cache_id)
            return _cached_tokens(token_cache / f"{keys[name]}.pt", cache_id,
                                  lambda: encode_split(dates, draws, seed, market_encoder))

        train_z, train_y, _ = split(train_dates, train_draws, spec["training_seed"], encoder, cache_key, "train")
        test_z, test_y, test_counts = split(eval_dates, eval_draws, eval_seed, encoder, cache_key, "test")
        random_tokens = None
        if "random_encoder_ridge" in arms:
            torch.manual_seed(protocol["pretraining"]["seed"])
            random_encoder = MarketPanelEncoder(cfg).to(encoder_device).eval().requires_grad_(False)
            weights = sha256()
            for name, value in random_encoder.state_dict().items():
                weights.update(name.encode())
                weights.update(value.cpu().contiguous().numpy().tobytes())
            random_key = {**cache_key, "weights_sha256": weights.hexdigest()}
            tr, _, _ = split(train_dates, train_draws, spec["training_seed"], random_encoder, random_key, "random_train")
            te, _, _ = split(eval_dates, eval_draws, eval_seed, random_encoder, random_key, "random_test")
            random_tokens = (tr, te.flatten(0, 1))
        train_y, test_y, test_counts = train_y.numpy(), test_y.numpy(), test_counts.tolist()
        print(f"[qwen-research] Encoded {fold}: {len(train_dates)} train days, {len(eval_dates)} eval days in {time.perf_counter() - t0:.1f}s", flush=True)
        fold_cache[fold] = {
            "train_z": train_z,
            "train_y": train_y,
            "test_z": test_z.flatten(0, 1),
            "test_y": test_y,
            "eval_dates": eval_dates,
            "test_counts": test_counts,
            "median": np.median(train_y[:, 0], axis=0),
            "predictions": {},
            "token_keys": keys,
            "parent_weights_sha256": entry["sha256"],
            "normalization": normalization,
            "random_tokens": random_tokens,
        }
        del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    report["fold_token_cache_keys"] = {fold: entry["token_keys"] for fold, entry in fold_cache.items()}
    _write_json(output / "report.json", report)

    encoded_prompts = None
    if has_qwen:
        from transformers import AutoTokenizer
        from .backbone import load_qwen

        tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"],
                                                  local_files_only=True, trust_remote_code=False)
        tokenizer.padding_side = "right"
        encoded_prompts = tokenizer(spec["prompts"], padding=True, add_special_tokens=False, return_tensors="pt")

    backbone = None
    previous_backbone = None
    for arm in arms:
        check_budget()
        if arm in QWEN_ARMS:
            backbone_type, _, scale = arm.partition("_")
            if backbone_type != previous_backbone:
                del backbone
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                torch.manual_seed(training["seed"])
                backbone, _ = load_qwen(spec["model"], spec["revision"], local_files_only=True,
                                        random_init=(backbone_type == "random"), dtype=dtype)
                backbone.to(device).eval().requires_grad_(False)
                previous_backbone = backbone_type
        for fold in folds:
            check_budget()
            cache_entry = fold_cache[fold]
            run_id = f"{fold}/{arm}"
            if arm == "direct":
                pred = cache_entry["test_y"].copy()
                details = {"fit_seconds": 0.0, "kind": "analytic_reference"}
            elif arm in {"ridge", "random_encoder_ridge"}:
                t0 = time.perf_counter()
                tr_z, te_z = (cache_entry["random_tokens"] if arm == "random_encoder_ridge"
                              else (cache_entry["train_z"], cache_entry["test_z"]))
                tr_mean = tr_z.mean(dim=-2).numpy().astype(np.float64)
                te_mean = te_z.mean(dim=-2).numpy().astype(np.float64)
                fits = [
                    _fit_weighted_ridge(tr_mean, cache_entry["train_y"][:, :, q], float(cache_entry["median"][q]),
                                        protocol["probe"]["ridge_penalty"], protocol["probe"]["feature_scale_floor"], 0.5)
                    for q in range(len(QUESTIONS))
                ]
                pred = np.clip(_predict_ridge(te_mean, fits), _BOUNDS[0], _BOUNDS[1]).reshape(cache_entry["test_y"].shape)
                details = {"fit_seconds": time.perf_counter() - t0,
                           "fits": dict(zip(QUESTIONS, fits, strict=True))}
            else:
                schedule = _schedule_batches(len(cache_entry["train_z"]), train_draws, training["updates"],
                                             training["batch_days"], training["seed"])
                torch.manual_seed(training["seed"])
                if arm in {"numeric", "numeric_text", "numeric_selective"}:
                    features = _text_query_features(spec["prompts"]) if arm == "numeric_text" else None
                    model = _build_numeric_readout(cfg.width, heads=training["numeric_heads"],
                                                   query_features=features).to(device)
                    rms_info = {}
                    lr = training["numeric_learning_rate"]
                else:
                    _, _, scale = arm.partition("_")
                    adapter = spec["lora"] if arm == "pretrained_lora" else None
                    if adapter is not None:
                        backbone, previous_backbone = None, None
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        adapter_base, _ = load_qwen(spec["model"], spec["revision"], local_files_only=True, dtype=dtype)
                        core, scale = adapter_base.to(device), spec.get("lora_scale", "native")
                        del adapter_base
                    else:
                        core = backbone
                    model = _build_qwen_readout(core, encoded_prompts, cfg.width, training["projector_hidden"],
                                                scale, lora=adapter)
                    del core
                    rms_info = model.calibrate(cache_entry["train_z"][:, 0].to(device))
                    lr = training["qwen_learning_rate"]
                arm_settings = dict(training)
                if arm != "numeric_selective":
                    arm_settings.pop("invariance_weight", None)
                pred_flat, fit_details = _fit_and_predict(
                    model, cache_entry["train_z"], cache_entry["train_y"], cache_entry["test_z"],
                    lr=lr, settings=arm_settings, schedule=schedule, check_budget=check_budget,
                    checkpoint=state_root / fold / arm / "resume.pt",
                    identity={"spec_sha256": run_spec_digest, "code_sha256": code_sha, "fold": fold,
                              "arm": arm, "seed": training["seed"], "tokens": cache_entry["token_keys"],
                              "parent_weights_sha256": cache_entry["parent_weights_sha256"],
                              "input_normalization": cache_entry["normalization"],
                              "model": spec["model"], "revision": spec["revision"],
                              "environment": report["environment"]},
                    preflight=spec.get("preflight", False), deadline=deadline,
                )
                if arm in QWEN_TRAINING_ARMS:
                    if spec.get("layer_probes") and not spec.get("preflight"):
                        probes = state_root / fold / arm / "layer_probes.json"
                        if probes.is_file():
                            fit_details["layer_probes"] = _read_json(probes)
                        else:
                            fit_details["layer_probes"] = _layer_probes(model, cache_entry, training, protocol, check_budget)
                            _write_json(probes, fit_details["layer_probes"])
                    with torch.inference_mode():
                        rms_info["final_market_rms"] = float(
                            model.project(cache_entry["train_z"][:, 0].to(device)).float().square().mean(-1).sqrt().mean()
                        )
                pred = pred_flat.reshape(cache_entry["test_y"].shape)
                ckpt_file = output / "runs" / fold / arm / "trainable.pt"
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                state = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
                state.update({name: b.detach().cpu() for name, b in model.named_buffers() if name in {"multiplier", "text_rms"}})
                tmp = ckpt_file.with_suffix(".pt.tmp")
                torch.save(state, tmp)
                tmp.replace(ckpt_file)
                details = {**fit_details, **rms_info, "checkpoint": ckpt_file.relative_to(output).as_posix()}
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            cache_entry["predictions"][arm] = pred
            report["runs"][run_id] = details
            report["completed_runs"].append(run_id)
            _write_json(output / "report.json", report)
            print(f"[qwen-research] {run_id}: fit={details['fit_seconds']:.1f}s "
                  f"eval={details.get('evaluation_seconds', 0.0):.1f}s "
                  f"loss={details.get('initial_loss', 0.0):.3f}->{details.get('final_loss', 0.0):.3f}", flush=True)

    rows = []
    for fold in folds:
        entry = fold_cache[fold]
        med = entry["median"]
        for day_idx, (day, count) in enumerate(zip(entry["eval_dates"], entry["test_counts"], strict=True)):
            for draw in range(eval_draws + 1):
                for q, question in enumerate(QUESTIONS):
                    rows.append({
                        "fold": fold,
                        "date": day,
                        "permutation": draw - 1,
                        "assets": count,
                        "question": question,
                        "target": float(entry["test_y"][day_idx, draw, q]),
                        "median": float(med[q]),
                        **{arm: float(entry["predictions"][arm][day_idx, draw, q]) for arm in arms},
                    })

    summary = evaluate_market_qwen(rows, protocol, arms=arms)
    if gates := spec.get("selectivity_gates"):
        metrics = summary["metrics"]
        def pooled(question, arm, endpoint, field):
            return metrics[question][arm][endpoint]["pooled"][field]
        def ratio(question, endpoint, field):
            return (pooled(question, "numeric_selective", endpoint, field) /
                    pooled(question, "numeric", endpoint, field))
        decision = {}
        for question in QUESTIONS:
            decision[f"{question}_natural"] = ratio(question, "natural_vs_median", "model_mae") <= gates["max_natural_mae_ratio"]
            if question != "rotation":
                decision[f"{question}_shift"] = ratio(question, "intervention", "prediction_shift_mae") <= gates["max_shift_ratio"]
        decision["rotation_slope"] = ratio("rotation", "intervention", "tracking_slope") >= gates["min_rotation_slope_ratio"]
        summary["selectivity_gates"] = decision
    report.update(summary, status="preflight_complete" if spec.get("preflight") else "complete",
                  elapsed_seconds=time.perf_counter() - started)
    csv_fields = ("fold", "date", "permutation", "assets", "question", "target", "median", *arms)
    _write_csv(output / "predictions.csv", csv_fields, rows)
    _write_json(output / "report.json", report)
    print(f"[qwen-research] Completed {spec['task_id']} in {report['elapsed_seconds']:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-root", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--parent-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--state-root", type=Path, default=None)
    parser.add_argument("--token-cache", type=Path, default=None)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output, args.batch_root,
        cache=args.cache, parent_dir=args.parent_dir, checkpoint_root=args.checkpoint_root,
        state_root=args.state_root, token_cache=args.token_cache)


if __name__ == "__main__":
    main()
