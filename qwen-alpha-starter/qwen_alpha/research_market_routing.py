"""Test task-conditional access to the full and recent segments of cached market tokens."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from .rankic import _code_revision, _digest, _environment, _read_json, _write_csv, _write_json
from .research_diagnostics import _experiment
from .research_market_rotation import _PATCH, _common_assets, _encode_market, _inputs, _permutations, _prepare_rotation
from .research_market_qwen import (
    QUESTIONS, _BOUNDS, _build_numeric_readout, _cached_tokens, _fit_and_predict,
    _fit_weighted_ridge, _predict_ridge, _schedule_batches, evaluate_market_qwen, question_labels,
)
from .research_rotation_run import _standardize

NEURAL = ("free", "routed", "wrong_route")
ARMS = (*NEURAL, "ridge_full", "ridge_recent", "analytic_full", "analytic_recent")
ROUTES = {"both": (False, False), "full": (False, True), "recent": (True, False)}
FIELDS = ("fold", "date", "permutation", "assets", "question", "target", "median", *ARMS)
SHIFT_FIELDS = ("fold", "date", "direction", "total_shift", "assets", "question", "target", *ARMS)


def _shift(raw, observed, total_shift):
    """Shift recent daily returns of the ten-day common assets in float64."""
    shifted = raw.astype(np.float64)
    shifted[-_PATCH:, _common_assets(raw, observed)] += total_shift / _PATCH
    return shifted, observed


def _shift_scale(data, indices, dates):
    totals = []
    for day in dates:
        raw, observed = _inputs(data, indices[day])
        totals.append(np.abs(raw[-_PATCH:, _common_assets(raw, observed)].sum(0, dtype=np.float64)))
    scale = float(np.median(np.concatenate(totals)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Use a finite positive five-day shift scale")
    return scale


def _recent_analytics(values, observed):
    recent = values[-_PATCH:, observed[-_PATCH:].all(axis=0)].sum(0, dtype=np.float64)
    return float(np.mean(recent > 0)), float(np.std(recent))


def _encode_date(encoder, windows, normalization, unchanged_count):
    import torch

    values, masks = map(torch.from_numpy, _standardize(windows, normalization))
    with torch.inference_mode():
        full = _encode_market(encoder, values, masks)
        recent_masks = masks.clone()
        recent_masks[:, :-_PATCH] = False
        recent_values = torch.where(recent_masks, values, 0.0)
        # Equal canonical recent panels intentionally share an encoded value.
        for view in (recent_values, recent_masks):
            if not torch.equal(view[:1].expand_as(view[:unchanged_count]), view[:unchanged_count]):
                raise ValueError("Earlier-asset permutation changed the recent-only encoder input")
        distinct = [0, *range(unchanged_count, len(windows))]
        encoded = _encode_market(encoder, recent_values[distinct], recent_masks[distinct])
        recent = torch.cat((encoded[:1].expand(unchanged_count, -1, -1), encoded[1:]), dim=0)
        if not (torch.isfinite(full).all() and torch.isfinite(recent).all()):
            raise FloatingPointError("Nonfinite tokens from the frozen parent")
        return torch.cat((full, recent), dim=1)


def _split(encoder, data, indices, dates, draws, seed, normalization, minimum, shifts, check_budget):
    import torch

    tokens, targets, recent_targets, counts = [], [], [], []
    for day in dates:
        check_budget()
        raw, observed = _inputs(data, indices[day])
        windows = [(raw, observed), *_permutations(raw, observed, day, draws, seed)]
        windows.extend(_shift(raw, observed, amount) for amount in shifts)
        labels, assets = zip(*(question_labels(v, m, minimum) for v, m in windows), strict=True)
        labels = np.asarray(labels, dtype=np.float64)
        if len(set(assets)) != 1 or not np.all(labels[:draws + 1, 1:] == labels[0, 1:]):
            raise ValueError(f"Earlier permutation changed common assets or recent labels on {day}")
        if shifts and not np.allclose(labels[draws + 1:, [0, 2]], labels[0, [0, 2]], rtol=0, atol=1e-12):
            raise ValueError(f"The common shift changed rotation or dispersion on {day}")
        tokens.append(_encode_date(encoder, windows, normalization, draws + 1))
        targets.append(labels)
        recent_targets.append([_recent_analytics(v, m) for v, m in windows])
        counts.append(assets[0])
    return (torch.stack(tokens), torch.from_numpy(np.stack(targets)),
            torch.tensor(recent_targets, dtype=torch.float64), torch.tensor(counts))


def _offset_metrics(target, predictions, directions, tolerance):
    # Shapes are date, [natural, negative, positive], question.
    truth = target[:, 1:, :] - target[:, :1, :]
    summary = {}
    for q, question in enumerate(QUESTIONS):
        summary[question] = {}
        for arm, candidate in predictions.items():
            if arm == "analytic_recent" and question == "rotation":
                continue
            response = candidate[:, 1:, q] - candidate[:, :1, q]
            error = np.abs(candidate[:, 1:, q] - target[:, 1:, q])
            both = {}
            for j, direction in enumerate(directions):
                changes = truth[:, j, q]
                active = np.abs(changes) > tolerance
                moves = response[:, j]
                both[str(direction)] = {
                    "n_active": int(active.sum()),
                    "target_mean_delta": float(changes.mean()),
                    "prediction_mean_delta": float(moves.mean()),
                    "counterfactual_mae": float(error[:, j].mean()),
                    "prediction_abs_change": float(np.abs(moves).mean()),
                    "delta_mae": float(np.abs(moves - changes).mean()),
                    "active_direction_accuracy": (float((np.sign(moves[active]) == np.sign(changes[active])).mean())
                                                  if active.any() else None),
                    "null_target_drift": float(np.abs(moves[~active]).mean()) if (~active).any() else None,
                }
            summary[question][arm] = both
    return summary


def _gates(metrics, thresholds):
    def relative(question, scope, key):
        baseline = metrics[question]["free"][scope]["pooled"][key]
        routed = metrics[question]["routed"][scope]["pooled"][key]
        return float(routed / baseline) if baseline > 0 else None

    outcomes = {}
    for q in QUESTIONS:
        natural = relative(q, "natural_vs_median", "model_mae")
        outcomes[f"{q}_natural"] = natural is not None and natural <= thresholds["max_natural_mae_ratio"]
        if q != "rotation":
            shift = relative(q, "intervention", "prediction_shift_mae")
            outcomes[f"{q}_shift"] = shift is not None and shift <= thresholds["max_shift_ratio"]
    slope = relative("rotation", "intervention", "tracking_slope")
    outcomes["rotation_slope"] = slope is not None and slope >= thresholds["min_rotation_slope_ratio"]
    return {"overall": all(outcomes.values()), "endpoints": outcomes}


def run(specification: Path, parent: Path, prices: Path, output: Path, cache: Path, state: Path) -> None:
    import torch

    from .encoder import EncoderConfig, MarketPanelEncoder

    spec = _read_json(specification)
    if (spec["stage"], spec["device"], tuple(spec["arms"]), tuple(spec["questions"])) != (
            "market_query_routing", "cpu", ARMS, QUESTIONS):
        raise ValueError("Use the frozen CPU query routing specification")
    torch.set_num_threads(spec["cpu_threads"])
    torch.set_num_interop_threads(1)
    start = time.perf_counter()

    def check_budget():
        if time.perf_counter() >= start + spec["timeout_seconds"]:
            raise TimeoutError("The market query routing task reached its time limit")

    parent_report = _read_json(parent / "report.json")
    parent_digest = _digest(_read_json(parent / "experiment.json"))
    if parent_digest != spec["parent_experiment_sha256"] or parent_digest != parent_report["experiment_sha256"]:
        raise ValueError("Parent encoder experiment fingerprint mismatch")
    protocol = parent_report["config"]
    data, audit = _prepare_rotation(protocol, prices, cached_only=True)
    if audit["status"] != "pass" or _digest(audit) != parent_report["coverage_sha256"]:
        raise ValueError("Market coverage differs from the frozen parent")
    if _digest(data.manifest) != protocol["price_manifest_sha256"]:
        raise ValueError("Coin Metrics manifest differs from the frozen parent")

    code = _code_revision()
    environment = _environment(torch.device("cpu"), require_transformers=False)
    identity = {"parent": spec["parent"], "parent_experiment_sha256": parent_digest,
                "price_manifest_sha256": protocol["price_manifest_sha256"], "coverage_sha256": _digest(audit)}
    report = {
        "task_id": spec["task_id"], "stage": spec["stage"], "phase": spec["phase"],
        "status": "running", "claim_scope": protocol["claim_scope"], "config": spec,
        "environment": environment, "arms": list(ARMS), "runs": {},
        "expected_runs": [f"{fold}/{arm}" for fold in audit["folds"] for arm in ARMS],
        "completed_runs": [], "folds": {}, **identity,
    }
    output.mkdir(parents=True, exist_ok=True)
    _experiment(output, report, identity)
    _write_json(output / "coverage_audit.json", audit)

    training = spec["training"]
    encoder_cfg = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items()
                                                if k not in {"architecture", "channels"}})
    indices = {str(day): idx for idx, day in enumerate(data.dates)}
    minimum = protocol["price_config"]["data"]["min_assets"]
    manifest = {Path(row["path"]).parent.name: row for row in _read_json(parent / "checkpoint_manifest.json")}
    natural_rows, shift_rows, offset_targets = [], [], []
    offset_predictions = {arm: [] for arm in ARMS}
    draws_eval = protocol["intervention"]["permutations_per_date"]
    for fold, coverage in audit["folds"].items():
        check_budget()
        entry = manifest[fold]
        source = parent / "runs" / fold / "encoder.pt"
        payload = source.read_bytes()
        if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Frozen parent checkpoint fingerprint mismatch at {fold}")
        encoder = MarketPanelEncoder(encoder_cfg).eval().requires_grad_(False)
        encoder.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        norm = parent_report["runs"][f"{fold}/pretraining"]["normalization"]
        train_days, eval_days = coverage[spec["train_date_split"]], coverage["evaluation_dates"]
        scale = _shift_scale(data, indices, train_days)
        directions = spec["shift_directions"]
        shifts = tuple(sign * scale for sign in directions)
        keys = {}
        started = time.perf_counter()

        def tokens(name, dates, draws, seed, offsets):
            fingerprint = {"format": 1, "code_sha256": code, "fold": fold, "date_split": dates,
                           "numpy": str(np.__version__), "torch": str(torch.__version__),
                           "data_sha256": identity["price_manifest_sha256"], "normalization": norm,
                           "weights_sha256": entry["sha256"], "encoder": protocol["encoder"],
                           "draws": draws, "seed": seed, "offsets": list(offsets), "cpu_threads": spec["cpu_threads"]}
            digest = _digest(fingerprint)
            keys[name] = digest
            return _cached_tokens(cache / f"{digest}.pt", fingerprint, lambda: _split(
                encoder, data, indices, dates, draws, seed, norm, minimum, offsets, check_budget,
            ))

        tr_z, tr_y, _, _ = tokens("train", train_days, spec["training_draws"], spec["training_seed"], ())
        te_z, te_y, te_recent, counts = tokens("evaluation", eval_days, draws_eval, protocol["intervention"]["seed"], shifts)
        recent_z = te_z[:, :draws_eval + 1, encoder_cfg.latents:]
        if not torch.equal(recent_z, recent_z[:, :1].expand_as(recent_z)):
            raise ValueError(f"Cached recent-only tokens changed under the earlier permutation at {fold}")
        tr_y, te_y = tr_y.numpy(), te_y.numpy()
        median = np.median(tr_y[:, 0], axis=0)
        pred = {"analytic_full": te_y.copy(), "analytic_recent": np.concatenate(
            (np.full((*te_y.shape[:2], 1), np.nan), te_recent.numpy()), axis=-1)}
        details = {"analytic_full": {"scope": "ten_day_common_assets"},
                   "analytic_recent": {"scope": "five_day_complete_assets", "rotation": None}}
        for name, lo, hi in (("ridge_full", 0, encoder_cfg.latents),
                             ("ridge_recent", encoder_cfg.latents, None)):
            x_train = tr_z[:, :, lo:hi].mean(dim=-2).numpy()
            x_eval = te_z[:, :, lo:hi].mean(dim=-2).numpy()
            fit = [_fit_weighted_ridge(x_train, tr_y[..., q], median[q], protocol["probe"]["ridge_penalty"],
                                       protocol["probe"]["feature_scale_floor"], 0.5) for q in range(len(QUESTIONS))]
            pred[name] = np.clip(_predict_ridge(x_eval, fit), *_BOUNDS)
            details[name] = {"fits": dict(zip(QUESTIONS, fit, strict=True))}
        print(f"[qwen-routing] {fold}: cached market segments ready in {time.perf_counter() - started:.1f}s", flush=True)

        schedule = _schedule_batches(len(train_days), spec["training_draws"], training["updates"],
                                     training["batch_days"], training["seed"])
        for arm in NEURAL:
            torch.manual_seed(training["seed"])
            mask = np.repeat([ROUTES[route] for route in spec["routes"][arm]], encoder_cfg.latents, axis=1)
            model = _build_numeric_readout(encoder_cfg.width, training["numeric_heads"], segment_mask=mask)
            prediction, fit_details = _fit_and_predict(
                model, tr_z, tr_y, te_z.flatten(0, 1), lr=training["numeric_learning_rate"],
                settings=training, schedule=schedule, check_budget=check_budget,
                checkpoint=state / fold / arm / "resume.pt",
                identity={"fold": fold, "arm": arm, "code_sha256": code, "spec_sha256": _digest(spec), "tokens": keys},
            )
            order = (2, 0, 1)
            with torch.inference_mode():
                model.eval()
                panel = te_z[:2, 0]
                order_error = float((model(panel, question_order=order) - model(panel)[:, order]).abs().max())
            if order_error > 1e-6:
                raise ValueError("The prediction changed when the query order changed")
            pred[arm] = prediction.reshape(te_y.shape)
            details[arm] = {**fit_details, "query_order_max_abs_error": order_error}
            print(f"[qwen-routing] {fold}/{arm}: {fit_details['updates']} updates; "
                  f"loss {fit_details['initial_loss']:.4f} -> {fit_details['final_loss']:.4f}", flush=True)
        report["folds"][fold] = {"total_shift_scale": scale, "token_keys": keys,
                                  "recent_permutation_tokens_bitwise_equal": True}
        for arm in ARMS:
            run_id = f"{fold}/{arm}"
            report["runs"][run_id] = details[arm]
            report["completed_runs"].append(run_id)
        _write_json(output / "report.json", report)

        offset_targets.append(te_y[:, [0, -2, -1]])
        for arm in ARMS:
            offset_predictions[arm].append(pred[arm][:, [0, -2, -1]])
        for i, day in enumerate(eval_days):
            for j in range(te_y.shape[1]):
                for q, question in enumerate(QUESTIONS):
                    row = {"fold": fold, "date": day, "assets": int(counts[i]), "question": question,
                           "target": float(te_y[i, j, q]),
                           **{arm: float(pred[arm][i, j, q]) for arm in ARMS
                              if (arm, question) != ("analytic_recent", "rotation")}}
                    if j <= draws_eval:
                        natural_rows.append({**row, "permutation": j - 1, "median": float(median[q])})
                    else:
                        k = j - draws_eval - 1
                        shift_rows.append({**row, "direction": directions[k], "total_shift": shifts[k]})

    question_arms = {q: [arm for arm in ARMS if (arm, q) != ("analytic_recent", "rotation")] for q in QUESTIONS}
    summary = evaluate_market_qwen(natural_rows, protocol, arms=ARMS, question_arms=question_arms, extra_pairs=(
        ("routed_vs_free", "free", "routed"), ("wrong_route_vs_routed", "routed", "wrong_route"),
        ("ridge_recent_vs_full", "ridge_full", "ridge_recent"),
    ))
    offsets = _offset_metrics(np.concatenate(offset_targets),
                              {k: np.concatenate(v) for k, v in offset_predictions.items()},
                              directions, spec["shift_null_tolerance"])
    _write_csv(output / "predictions.csv", FIELDS, natural_rows)
    _write_csv(output / "shift_predictions.csv", SHIFT_FIELDS, shift_rows)
    report.update(summary, status="complete", elapsed_seconds=time.perf_counter() - start, question_arms=question_arms,
                  unseen_shift=offsets, route_gate=_gates(summary["metrics"], spec["selectivity_gates"]))
    _write_json(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-cache", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.spec, args.parent, args.prices, args.output, args.token_cache, args.state_root)
