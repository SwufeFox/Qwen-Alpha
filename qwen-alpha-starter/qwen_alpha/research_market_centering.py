"""Test centered recent market tokens for a translation-invariant dispersion readout."""
from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from .rankic import _code_revision, _digest, _environment, _read_json, _write_csv, _write_json
from .research_diagnostics import _experiment
from .research_market_qwen import (
    QUESTIONS, _BOUNDS, _build_numeric_readout, _cached_tokens, _fit_and_predict,
    _fit_weighted_ridge, _predict_ridge, _schedule_batches, evaluate_market_qwen, question_labels,
)
from .research_market_rotation import _PATCH, _common_assets, _encode_market, _inputs, _permutations, _prepare_rotation
from .research_market_routing import _shift_scale
from .research_rotation_run import _standardize


ARMS = ("raw", "centered", "ridge_raw", "ridge_centered")
NORMAL_FIELDS = ("fold", "date", "permutation", "assets", "question", "target", "median", *ARMS)
STRESS_FIELDS = ("fold", "date", "family", "multiplier", "total_shift", "assets", "recent_assets", "question",
                 "target", *ARMS)


def _recent(values, mask, *, centered):
    """Preserve the fixed encoder shape and depend only on the latest patch."""
    visible = np.zeros(mask.shape, dtype=bool)
    visible[-_PATCH:] = mask[-_PATCH:]
    recent = np.where(visible, values, 0.0).astype(np.float64)
    if centered:
        patch = recent[-_PATCH:]
        means = patch.sum(1, keepdims=True) / visible[-_PATCH:].sum(1, keepdims=True).clip(min=1)
        recent[-_PATCH:] = np.where(visible[-_PATCH:], patch - means, 0.0)
    return recent, visible


def _shift(values, mask, total, weight):
    shifted = values.astype(np.float64)
    shifted[-_PATCH:, _common_assets(values, mask)] += total * weight[:, None]
    return shifted, mask


def _missing(values, mask, day, settings):
    assets = _common_assets(values, mask)
    rng = np.random.default_rng([settings["seed"], date.fromisoformat(day).toordinal()])
    earlier, recent = rng.choice(assets, 2, replace=False)
    masked = mask.copy()
    masked[settings["earlier_hidden_day"], earlier] = False
    masked[settings["recent_hidden_day"], recent] = False
    return values, masked


def _conditions(spec):
    shifted = [(family, float(multiplier)) for family, key in (
        ("uneven", "evaluation_offsets"), ("regression", "regression_offsets"),
    ) for multiplier in spec[key]]
    return [*shifted, ("missing", 0.0), *(("missing", m) for m in spec["evaluation_offsets"])]


def _encode(encoder, panels, norm, n_pairs):
    import torch

    def encode(batch):
        values, visible = map(torch.from_numpy, _standardize(batch, norm))
        return _encode_market(encoder, values, visible)

    with torch.inference_mode():
        full = encode(panels)
        views = [full]
        distinct = [0, *range(n_pairs, len(panels))]
        for centered in (False, True):
            recent = [_recent(values, mask, centered=centered) for values, mask in panels]
            if any(not np.array_equal(recent[0][0], x) or not np.array_equal(recent[0][1], m)
                   for x, m in recent[1:n_pairs]):
                raise ValueError("The earlier permutation changed the canonical recent input")
            z = encode([recent[j] for j in distinct])
            views.append(torch.cat((z[:1].expand(n_pairs, -1, -1), z[1:])))
        packed = torch.cat(views, dim=1)
        if not torch.isfinite(packed).all():
            raise FloatingPointError("Nonfinite market tokens")
        return packed


def _split(encoder, data, indices, dates, draws, seed, norm, minimum, spec, scale, check):
    import torch

    conditions = _conditions(spec) if scale is not None else []
    offset_w = np.asarray(spec["offset_daily_weights"], dtype=np.float64)
    regression_w = np.asarray(spec["regression_daily_weights"], dtype=np.float64)
    offset_w /= offset_w.sum()
    regression_w /= regression_w.sum()
    records, labels, counts, recent_counts = [], [], [], []
    for day in dates:
        check()
        raw, mask = _inputs(data, indices[day])
        panels = [(raw, mask), *_permutations(raw, mask, day, draws, seed)]
        if conditions:
            missing = _missing(raw, mask, day, spec["missingness"])
            for family, multiplier in conditions:
                base = missing if family == "missing" else (raw, mask)
                weights = regression_w if family == "regression" else offset_w
                panels.append(_shift(*base, scale * multiplier, weights))
        targets, assets = zip(*(question_labels(v, m, minimum) for v, m in panels), strict=True)
        targets = np.asarray(targets, dtype=np.float64)
        if not np.all(targets[:draws + 1, 1:] == targets[0, 1:]):
            raise ValueError(f"Earlier permutation changed recent targets on {day}")
        meta = np.asarray([int(m[-_PATCH:].all(0).sum()) for _, m in panels])
        for j, (family, multiplier) in enumerate(conditions, start=draws + 1):
            base = draws + 1 + conditions.index(("missing", 0.0)) if family == "missing" else 0
            if (assets[j] != assets[base] or meta[j] != meta[base]
                    or not np.allclose(targets[j, [0, 2]], targets[base, [0, 2]], rtol=0, atol=spec["shift_null_tolerance"])):
                raise ValueError(f"The shift changed invariant labels or coverage at {day}/{family}/{multiplier}")
        records.append(_encode(encoder, panels, norm, draws + 1))
        labels.append(targets)
        counts.append(assets)
        recent_counts.append(meta)
    return (torch.stack(records), torch.from_numpy(np.stack(labels)),
            torch.tensor(counts), torch.tensor(np.stack(recent_counts)))


def _stress_metrics(rows, natural, tolerance):
    from collections import defaultdict

    missing = {(r["fold"], r["date"], r["question"]): r for r in rows
               if r["family"] == "missing" and r["multiplier"] == 0}
    groups = defaultdict(list)
    for row in rows:
        q = row["question"]
        key = row["fold"], row["date"], q
        family = row["family"]
        if family == "missing" and row["multiplier"] == 0:
            family = "missing_vs_natural"
        original = missing[key] if family == "missing" else natural[key]
        for arm in ARMS:
            groups[family, q, arm].append((row["target"] - original["target"], row[arm] - original[arm],
                                         abs(row[arm] - row["target"])))
    summary = {}
    for (family, q, arm), points in groups.items():
        truth, motion, error = np.asarray(points).T
        active = np.abs(truth) > tolerance
        stats = {"rows": len(points), "active": int(active.sum()),
                 "counterfactual_mae": float(error.mean()),
                 "delta_mae": float(np.abs(motion - truth).mean()),
                 "null_drift": float(np.abs(motion[~active]).mean()) if (~active).any() else None,
                 "direction_accuracy": float((np.sign(motion[active]) == np.sign(truth[active])).mean()) if active.any() else None}
        summary.setdefault(family, {}).setdefault(q, {})[arm] = stats
    return summary


def _gates(metrics, stress, config):
    raw = metrics["dispersion"]["raw"]["natural_vs_median"]["pooled"]["model_mae"]
    centered = metrics["dispersion"]["centered"]["natural_vs_median"]["pooled"]["model_mae"]
    slopes = {arm: metrics["rotation"][arm]["intervention"]["pooled"]["tracking_slope"]
              for arm in ("raw", "centered")}
    novel = stress["uneven"]
    drifts = {arm: novel["dispersion"][arm]["null_drift"] for arm in ("raw", "centered")}
    direction = {arm: novel["breadth"][arm]["direction_accuracy"] for arm in ("raw", "centered")}
    outcomes = {
        "dispersion_null_drift": drifts["raw"] > 0 and drifts["centered"] <= config["max_dispersion_shift_ratio"] * drifts["raw"],
        "dispersion_natural": centered <= raw * config["max_dispersion_natural_mae_ratio"],
        "breadth_direction": direction["centered"] >= direction["raw"] - config["max_breadth_direction_accuracy_drop"],
        "rotation_slope": slopes["raw"] > 0 and slopes["centered"] >= config["min_rotation_slope_ratio"] * slopes["raw"],
    }
    return {"overall": all(outcomes.values()), "endpoints": outcomes}


def run(spec, parent, prices, output, cache, state):
    import torch

    from .encoder import EncoderConfig, MarketPanelEncoder

    if (spec["stage"], spec["device"], tuple(spec["arms"]), tuple(spec["questions"])) != (
            "market_query_centering", "cpu", ARMS, QUESTIONS):
        raise ValueError("Use the frozen CPU centering specification")
    torch.set_num_threads(spec["cpu_threads"])
    torch.set_num_interop_threads(1)
    start = time.perf_counter()

    def check():
        if time.perf_counter() >= start + spec["timeout_seconds"]:
            raise TimeoutError("The market centering task reached its time limit")

    reference = _read_json(parent / "report.json")
    parent_digest = _digest(_read_json(parent / "experiment.json"))
    if not parent_digest == spec["parent_experiment_sha256"] == reference["experiment_sha256"]:
        raise ValueError("Parent encoder experiment fingerprint mismatch")
    protocol = reference["config"]
    data, audit = _prepare_rotation(protocol, prices, cached_only=True)
    if audit["status"] != "pass" or _digest(audit) != reference["coverage_sha256"]:
        raise ValueError("Market coverage differs from the frozen parent")
    if _digest(data.manifest) != protocol["price_manifest_sha256"]:
        raise ValueError("Price manifest differs from the frozen parent")
    code = _code_revision()
    environment = _environment(torch.device("cpu"), require_transformers=False)
    identity = {"parent": spec["parent"], "parent_experiment_sha256": parent_digest,
                "price_manifest_sha256": protocol["price_manifest_sha256"], "coverage_sha256": _digest(audit)}
    report = {"task_id": spec["task_id"], "stage": spec["stage"], "phase": spec["phase"], **identity,
              "config": spec, "environment": environment, "status": "running", "claim_scope": protocol["claim_scope"],
              "folds": {}, "seeds": {}}
    output.mkdir(parents=True, exist_ok=True)
    _experiment(output, report, identity)
    _write_json(output / "coverage_audit.json", audit)

    cfg = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items()
                                        if k not in {"architecture", "channels"}})
    indices = {str(day): i for i, day in enumerate(data.dates)}
    minimum = protocol["price_config"]["data"]["min_assets"]
    checkpoints = {Path(x["path"]).parent.name: x for x in _read_json(parent / "checkpoint_manifest.json")}
    conditions = _conditions(spec)
    draws = protocol["intervention"]["permutations_per_date"]
    grouped = {seed: {"normal": [], "stress": [], "fits": {}} for seed in spec["seeds"]}
    for fold, coverage in audit["folds"].items():
        check()
        item = checkpoints[fold]
        source = parent / "runs" / fold / "encoder.pt"
        payload = source.read_bytes()
        if len(payload) != item["bytes"] or sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(f"Frozen encoder checkpoint mismatch at {fold}")
        encoder = MarketPanelEncoder(cfg).eval().requires_grad_(False)
        encoder.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        norm = reference["runs"][f"{fold}/pretraining"]["normalization"]
        training_dates, evaluation_dates = coverage[spec["train_date_split"]], coverage["evaluation_dates"]
        scale = _shift_scale(data, indices, training_dates)
        keys = {}
        def tokens(name, dates, n_draws, seed, amount):
            fingerprint = {"code": code, "spec": _digest(spec), "fold": fold, "dates": dates,
                           "device": {k: str(v) for k, v in environment.items()}, "price": identity["price_manifest_sha256"],
                           "parent_weights": item["sha256"], "normalization": norm, "draws": n_draws,
                           "permutation_seed": seed, "scale": amount}
            digest = _digest(fingerprint)
            keys[name] = digest
            return _cached_tokens(cache / f"{digest}.pt", fingerprint, lambda: _split(
                encoder, data, indices, dates, n_draws, seed, norm, minimum, spec, amount, check,
            ))
        tr_z, tr_y, _, _ = tokens("train", training_dates, spec["training_draws"], spec["training_seed"], None)
        te_z, te_y, assets, recent_assets = tokens("eval", evaluation_dates, draws, protocol["intervention"]["seed"], scale)
        novel = [draws + 1 + j for j, (family, _) in enumerate(conditions) if family == "uneven"]
        center = te_z[:, :, 2 * cfg.latents:]
        complete = (assets[:, 0] == len(data.assets))
        if not complete.any():
            raise ValueError("No fully observed evaluation panels for the invariance check")
        max_error = float((center[complete][:, novel] - center[complete][:, :1]).abs().max())
        if max_error > spec["centered_token_tolerance"]:
            raise ValueError(f"Centered tokens changed beyond tolerance at {fold}: {max_error}")
        report["folds"][fold] = {"shift_scale": scale, "centered_complete_max_token_error": max_error,
                                 "fully_observed_dates": int(complete.sum()), "token_keys": keys}
        tr_y, te_y = tr_y.numpy(), te_y.numpy()
        median = np.median(tr_y[:, 0], axis=0)
        ridge = {}
        for i, arm in enumerate(("ridge_raw", "ridge_centered"), start=1):
            sl = slice(i * cfg.latents, (i + 1) * cfg.latents)
            x, z = tr_z[:, :, sl].mean(-2).numpy(), te_z[:, :, sl].mean(-2).numpy()
            fit = [_fit_weighted_ridge(x, tr_y[..., q], median[q], protocol["probe"]["ridge_penalty"],
                                       protocol["probe"]["feature_scale_floor"], 0.5) for q in range(len(QUESTIONS))]
            ridge[arm] = np.clip(_predict_ridge(z, fit), *_BOUNDS)
        print(f"[qwen-centering] {fold}: encoded {len(training_dates)} / {len(evaluation_dates)} dates", flush=True)
        for seed, results in grouped.items():
            training = {**spec["training"], "seed": seed}
            schedule = _schedule_batches(len(training_dates), spec["training_draws"], training["updates"],
                                         training["batch_days"], seed)
            prediction = dict(ridge)
            for arm in ("raw", "centered"):
                torch.manual_seed(seed)
                mask = np.repeat(np.arange(3)[None, :] != np.asarray(spec["routes"][arm])[:, None], cfg.latents, axis=1)
                model = _build_numeric_readout(cfg.width, training["numeric_heads"], segment_mask=mask, segment_count=3)
                flat, fit = _fit_and_predict(model, tr_z, tr_y, te_z.flatten(0, 1),
                                             lr=training["numeric_learning_rate"], settings=training, schedule=schedule,
                                             check_budget=check, checkpoint=state / str(seed) / fold / arm / "resume.pt",
                                             identity={"code": code, "spec": _digest(spec), "fold": fold,
                                                       "seed": seed, "arm": arm, "tokens": keys})
                prediction[arm] = flat.reshape(te_y.shape)
                results["fits"][f"{fold}/{arm}"] = fit
                print(f"[qwen-centering] {fold}/{seed}/{arm}: {fit['updates']} updates", flush=True)
            for i, day in enumerate(evaluation_dates):
                for j in range(te_y.shape[1]):
                    for q, question in enumerate(QUESTIONS):
                        row = {"fold": fold, "date": day, "assets": int(assets[i, j]), "question": question,
                               "target": float(te_y[i, j, q]), **{a: float(prediction[a][i, j, q]) for a in ARMS}}
                        if j <= draws:
                            results["normal"].append({**row, "permutation": j - 1, "median": float(median[q])})
                        else:
                            family, multiplier = conditions[j - draws - 1]
                            results["stress"].append({**row, "family": family, "multiplier": multiplier,
                                                      "total_shift": multiplier * scale, "recent_assets": int(recent_assets[i, j])})

    for seed, results in grouped.items():
        folder = output / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        natural = {(row["fold"], row["date"], row["question"]): row for row in results["normal"]
                   if row["permutation"] == -1}
        stats = evaluate_market_qwen(results["normal"], protocol, arms=ARMS,
                                      extra_pairs=(("centered_vs_raw", "raw", "centered"),
                                                   ("ridge_centered_vs_raw", "ridge_raw", "ridge_centered")))
        stress = _stress_metrics(results["stress"], natural, spec["shift_null_tolerance"])
        gate = _gates(stats["metrics"], stress, spec["selectivity_gates"])
        summary = {"status": "complete", **identity, "arms": list(ARMS), "config": spec, **stats,
                   "stress": stress, "gate": gate, "runs": results["fits"]}
        _write_csv(folder / "predictions.csv", NORMAL_FIELDS, results["normal"])
        _write_csv(folder / "stress.csv", STRESS_FIELDS, results["stress"])
        _write_json(folder / "report.json", summary)
        report["seeds"][str(seed)] = {"report": f"seed-{seed}/report.json", "gate": gate}
    report.update(status="complete", all_seed_gate=all(s["gate"]["overall"] for s in report["seeds"].values()),
                  elapsed_seconds=time.perf_counter() - start)
    _write_json(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("spec", "parent", "prices", "output", "token-cache", "state-root"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run(_read_json(args.spec), args.parent, args.prices, args.output, args.token_cache, args.state_root)
