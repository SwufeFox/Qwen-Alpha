"""Train and evaluate three numeric questions on shared frozen market tokens."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from train_rotation_probe import check_rows, fit_probe
from verify_research_results import experiment, read_rows, verify_receipt
from qwen_alpha.rankic import _digest, _environment, _read_json, _write_csv, _write_json
from qwen_alpha.reporting import _segments
from qwen_alpha.research_diagnostics import _experiment
from qwen_alpha.research_market_rotation import _PATCH, _common_assets, _encode_market, _inputs, _permutations, _prepare_rotation
from qwen_alpha.research_rotation_metrics import _by_scope, _natural_summary, evaluate_rotation
from qwen_alpha.research_rotation_run import _label, _probe_design, _standardize

QUESTIONS = ("rotation", "breadth", "dispersion")
ENCODERS = ("random", "pretrained")
READOUTS = ("ridge", "attention")
ARMS = tuple(f"{readout}_{arm}" for readout in READOUTS for arm in ENCODERS)
FIELDS = ("fold", "date", "permutation", "assets", "question", "target", "median", *ARMS)


def labels(values, masks, minimum):
    rotation, count = _label(values, masks, minimum)
    assets = _common_assets(values, masks)
    recent = values[-_PATCH:, assets].sum(axis=0, dtype=np.float64)
    return (rotation, float((recent > 0).mean()), float(recent.std())), count


def panel_batches(data, dates, indices, encoders, normalization, minimum, draws, seed):
    import torch

    with torch.inference_mode():
        for day in dates:
            raw, mask = _inputs(data, indices[day])
            windows = [(raw, mask), *_permutations(raw, mask, day, draws, seed)]
            targets, counts = zip(*(labels(values, observed, minimum) for values, observed in windows), strict=True)
            targets = np.asarray(targets)
            if len(set(counts)) != 1 or np.any(targets[:, 1:] != targets[:1, 1:]):
                raise ValueError(f"Asset permutation changed coverage or recent-patch labels on {day}")
            values, observed = map(torch.from_numpy, _standardize(windows, normalization))
            tokens = {arm: _encode_market(encoder, values, observed) for arm, encoder in encoders.items()}
            yield day, targets, counts[0], tokens


def fit_attention(tokens, targets, spec):
    import torch
    from torch import nn

    settings = spec["attention"]
    torch.manual_seed(settings["seed"])
    width = tokens.shape[-1]
    query = nn.Parameter(torch.empty(len(QUESTIONS), width))
    nn.init.normal_(query, std=width ** -0.5)
    attention = nn.MultiheadAttention(width, settings["heads"], batch_first=True)
    head = nn.Linear(width, 1)
    optimizer = torch.optim.AdamW([query, *attention.parameters(), *head.parameters()],
                                  lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    natural_weight = spec["natural_weight_per_date"]
    weights = np.full(targets.shape[1], (1 - natural_weight) / (targets.shape[1] - 1))
    weights[0] = natural_weight
    mean = np.average(targets, axis=1, weights=weights).mean(axis=0)
    std = np.sqrt(np.average(np.square(targets - mean), axis=1, weights=weights).mean(axis=0))
    if np.any(std <= 0):
        raise ValueError("Each question needs nonconstant training targets")
    standardized = torch.tensor((targets - mean) / std, dtype=tokens.dtype)
    weight_tensor = torch.tensor(weights, dtype=tokens.dtype)[None, :, None]

    def predict_z(values):
        queries = query.unsqueeze(0).expand(len(values), -1, -1)
        return head(attention(queries, values, values, need_weights=False)[0]).squeeze(-1)

    flat = tokens.flatten(0, 1)
    for _ in range(settings["updates"]):
        optimizer.zero_grad(set_to_none=True)
        errors = (predict_z(flat).reshape_as(standardized) - standardized).square()
        loss = (errors * weight_tensor).sum(dim=1).mean()
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite shared attention loss")

    @torch.inference_mode()
    def predict(values):
        return predict_z(values).numpy() * std + mean

    return predict, {"label_mean": mean.tolist(), "label_std": std.tolist(), "last_weighted_loss": float(loss.detach())}


def summarize(rows, protocol):
    def rotation_row(row, readout):
        return {**row, **{arm: row[f"{readout}_{arm}"] for arm in ENCODERS}}

    by_question = {q: [row for row in rows if row["question"] == q] for q in QUESTIONS}
    result = {}
    for question, panels in by_question.items():
        natural = [row for row in panels if int(row["permutation"]) == -1]
        shuffled = [row for row in panels if int(row["permutation"]) >= 0]
        originals = {(row["fold"], row["date"]): row for row in natural}
        if len(originals) != len(natural):
            raise ValueError("Duplicate natural evaluation date")
        grouped = {key: {} for key in originals}
        for row in shuffled:
            key = row["fold"], row["date"]
            draw = int(row["permutation"])
            if draw in grouped[key] or (question != "rotation" and row["target"] != originals[key]["target"]):
                raise ValueError("Duplicate draw or changed recent-patch label")
            grouped[key][draw] = row
        draws = protocol["intervention"]["permutations_per_date"]
        if any(set(group) != set(range(draws)) for group in grouped.values()):
            raise ValueError("Incomplete evaluation permutation inventory")
        segments = _segments([(row["fold"], row["date"], i) for i, row in enumerate(natural)])
        fold_segments = {fold: [part for part in segments if part[0][0] == fold]
                         for fold in protocol["price_config"]["split"]["validation_starts"]}
        settings = protocol["inference"]
        target = np.array([float(row["target"]) for row in natural])
        losses = {arm: np.abs(target - [float(row[arm]) for row in natural]) for arm in ("median", *ARMS)}
        result[question] = {}
        for readout in READOUTS:
            if question == "rotation":
                augmented = []
                for row in shuffled:
                    original = originals[row["fold"], row["date"]]
                    augmented.append({**rotation_row(row, readout), "original_target": original["target"],
                                      **{f"original_{arm}": original[f"{readout}_{arm}"] for arm in ENCODERS}})
                result[question][readout] = evaluate_rotation(
                    [rotation_row(row, readout) for row in natural], augmented, protocol,
                )
                continue
            trained = f"{readout}_pretrained"
            comparisons = {f"vs_{name}": _by_scope(_natural_summary, np.column_stack((losses[base], losses[trained])),
                                                       segments, fold_segments, settings)
                           for name, base in (("median", "median"), ("random", f"{readout}_random"))}
            intervention = {}
            for arm in ENCODERS:
                field = f"{readout}_{arm}"
                terms = {}
                for key, original in originals.items():
                    predicted = np.asarray([float(row[field]) for row in grouped[key].values()])
                    terms[key] = (float(np.abs(predicted - float(original[field])).mean()),
                                  float(np.abs(predicted - float(original["target"])).mean()))
                scopes = {"pooled": tuple(terms), **{fold: tuple(key for key in terms if key[0] == fold) for fold in fold_segments}}
                intervention[arm] = {scope: dict(zip(("prediction_shift_mae", "permutation_mae"),
                                                     np.mean([terms[key] for key in keys], axis=0).tolist(), strict=True))
                                     for scope, keys in scopes.items()}
            result[question][readout] = {"natural": comparisons, "intervention": intervention}
    return result


def run(spec_path, cache, checkpoint_root, output):
    import torch
    from qwen_alpha.encoder import EncoderConfig, MarketPanelEncoder

    started = time.perf_counter()
    spec = _read_json(spec_path)
    if tuple(spec["questions"]) != QUESTIONS:
        raise ValueError("Use the frozen question set")
    parent = spec_path.parent.parent / spec["parent"]
    verify_receipt(parent)
    _, reference = experiment(parent)
    if reference["experiment_sha256"] != spec["parent_experiment_sha256"]:
        raise ValueError("Parent experiment digest mismatch")
    protocol = reference["config"]
    data, audit = _prepare_rotation(protocol, cache, cached_only=True)
    if audit["status"] != "pass" or _digest(audit) != reference["coverage_sha256"]:
        raise ValueError("Frozen market coverage mismatch")
    torch.set_num_threads(spec["cpu_threads"])
    cfg = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items() if k not in {"architecture", "channels"}})
    minimum = protocol["price_config"]["data"]["min_assets"]
    indices = {str(day): index for index, day in enumerate(data.dates)}
    report = {"task_id": spec["task_id"], "stage": "market_multireadout", "phase": "validation",
              "claim_scope": protocol["claim_scope"], "status": "running", "config": spec,
              "environment": _environment(torch.device("cpu"), require_transformers=False), "runs": {},
              "expected_runs": [f"{fold}/{arm}" for fold in audit["folds"] for arm in ARMS], "completed_runs": []}
    output.mkdir(parents=True, exist_ok=False)
    _experiment(output, report, {"parent_experiment_sha256": reference["experiment_sha256"],
                                 "coverage_sha256": _digest(audit),
                                 "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
    checkpoints = {row["path"]: row for row in _read_json(parent / "checkpoint_manifest.json")}
    rows = []
    for fold, coverage in audit["folds"].items():
        torch.manual_seed(protocol["pretraining"]["seed"])
        random = MarketPanelEncoder(cfg).eval().requires_grad_(False)
        pretrained = deepcopy(random)
        path = f"results/{parent.name}/runs/{fold}/encoder.pt"
        entry = checkpoints[path]
        checkpoint = checkpoint_root / path
        payload = checkpoint.read_bytes()
        if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {fold}")
        pretrained.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        normalization = reference["runs"][f"{fold}/pretraining"]["normalization"]
        encoders = {"random": random, "pretrained": pretrained}
        shared = data, coverage["probe_dates"], indices, encoders, normalization, minimum
        training = list(panel_batches(*shared, spec["training_draws"], spec["training_seed"]))
        targets = np.stack([item[1] for item in training])
        medians = np.median(targets[:, 0], axis=0)
        probes, attention = {}, {}
        for arm in ENCODERS:
            tokens = torch.stack([item[3][arm] for item in training])
            means = tokens.mean(dim=-2).numpy().astype(np.float64)
            probes[arm] = [fit_probe(means, target, median, protocol["probe"], spec["natural_weight_per_date"])
                           for target, median in zip(targets.transpose(2, 0, 1), medians, strict=True)]
            report["runs"][f"{fold}/ridge_{arm}"] = {q: probe.details() for q, probe in zip(QUESTIONS, probes[arm], strict=True)}
        for arm in ENCODERS:
            tokens = torch.stack([item[3][arm] for item in training])
            attention[arm], report["runs"][f"{fold}/attention_{arm}"] = fit_attention(tokens, targets, spec)
        report["completed_runs"].extend(f"{fold}/{arm}" for arm in ARMS)
        print(f"[qwen-research] Fitted shared readouts for {fold}", flush=True)
        intervention = protocol["intervention"]
        evaluation = panel_batches(data, coverage["evaluation_dates"], indices, encoders, normalization, minimum,
                                   intervention["permutations_per_date"], intervention["seed"])
        for day, targets, count, tokens in evaluation:
            predictions = {}
            for arm in ENCODERS:
                means = tokens[arm].mean(dim=-2).numpy().astype(np.float64)
                predictions[f"ridge_{arm}"] = np.column_stack([
                    probe.intercept + _probe_design(means, probe.mean, probe.std, probe.active) @ probe.coefficients
                    for probe in probes[arm]
                ])
                predictions[f"attention_{arm}"] = attention[arm](tokens[arm])
            predictions = {arm: values.clip([-1, 0, 0], [1, 1, np.inf]) for arm, values in predictions.items()}
            if not all(np.isfinite(values).all() for values in predictions.values()):
                raise FloatingPointError(f"Nonfinite prediction on {day}")
            for index, target in enumerate(targets):
                for q, question in enumerate(QUESTIONS):
                    rows.append({"fold": fold, "date": day, "permutation": index - 1, "assets": count,
                                 "question": question, "target": target[q], "median": medians[q],
                                 **{arm: values[index, q] for arm, values in predictions.items()}})
        print(f"[qwen-research] Scored {len(coverage['evaluation_dates'])} dates for {fold}", flush=True)
    check_rotation_reference(rows, parent)
    report.update(metrics=summarize(rows, protocol), status="complete", elapsed_seconds=time.perf_counter() - started)
    _write_csv(output / "predictions.csv", FIELDS, rows)
    _write_json(output / "report.json", report)


def check_rotation_reference(rows, parent):
    for natural, filename in ((True, "natural_predictions.csv"), (False, "permutation_predictions.csv")):
        fields = ("fold", "date", "assets") if natural else ("fold", "date", "assets", "permutation")
        matched = ({**row, "target": float(row["target"])} for row in rows
                   if row["question"] == "rotation" and (int(row["permutation"]) == -1) == natural)
        check_rows(matched, parent / filename, fields, ("target",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "cache", "checkpoint-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.spec, args.cache, args.checkpoint_root, args.output)


if __name__ == "__main__":
    main()
