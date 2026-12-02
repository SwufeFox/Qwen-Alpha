"""Measure frozen dispersion drift under two offset domains on missing panels."""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np

from run_market_query_isolation import checked, checksum, DISPERSION
from verify_market_readout import _labels, _resampled_dates
from qwen_alpha.rankic import _code_revision, _digest, _environment, _read_json, _write_json
from qwen_alpha.research_market_centering import _encode, _missing
from qwen_alpha.research_market_qwen import _predict_ridge, question_labels
from qwen_alpha.research_market_rotation import _PATCH, _inputs, _prepare_rotation
from qwen_alpha.research_market_routing import _shift_scale

DOMAINS = ("ten_day_common", "recent_five_day_complete")


def diagnose(study: Path, prices: Path, output: Path) -> None:
    import torch
    from qwen_alpha.encoder import EncoderConfig, MarketPanelEncoder

    isolation = study / "market-query-isolation-01"
    prior = _read_json(isolation / "report.json")
    recipe = _read_json(isolation / "experiment.json")
    if prior["status"] != "complete" or _digest(recipe) != prior["experiment_sha256"] or not prior["all_seed_gate"]:
        raise ValueError("Use the verified isolation study")
    spec = prior["config"]
    if prior["claim_scope"] != "exploratory, reused validation periods":
        raise ValueError("Use the development-period mechanism comparison")
    parent = study / spec["parent"]
    reference = _read_json(parent / "report.json")
    protocol = reference["config"]
    data, audit = _prepare_rotation(protocol, prices, cached_only=True)
    if audit["status"] != "pass" or _digest(audit) != recipe["coverage_sha256"] or _digest(data.manifest) != recipe["price_manifest_sha256"]:
        raise ValueError("Use the exact isolation price and coverage inputs")
    torch.set_num_threads(spec["cpu_threads"])
    torch.set_num_interop_threads(1)
    environment = _environment(torch.device("cpu"), require_transformers=False)
    output.mkdir(parents=True, exist_ok=False)
    experiment = {"phase": "validation", "claim_scope": prior["claim_scope"], "status": "frozen",
                  "parent_isolation_sha256": prior["experiment_sha256"], "parent_result_sha256": checksum(isolation / "report.json"),
                  "price_manifest_sha256": _digest(data.manifest), "coverage_sha256": _digest(audit),
                  "runner_sha256": checksum(Path(__file__)), "package_sha256": _code_revision(),
                  "environment": environment, "offsets": spec["evaluation_offsets"],
                  "daily_weights": spec["offset_daily_weights"], "domains": list(DOMAINS),
                  "missingness": spec["missingness"], "target_asset_set": DOMAINS[0]}
    _write_json(output / "experiment.json", experiment)
    expected = list(audit["folds"])
    report = {"phase": "validation", "claim_scope": experiment["claim_scope"], "status": "running",
              "experiment_sha256": _digest(experiment), "expected_runs": expected, "completed_runs": []}
    _write_json(output / "report.json", report)
    cfg = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items() if k not in {"channels", "architecture"}})
    manifest = {Path(item["path"]).parent.name: item for item in _read_json(parent / "checkpoint_manifest.json")}
    minimum = protocol["price_config"]["data"]["min_assets"]
    index = {str(day): i for i, day in enumerate(data.dates)}
    weights = np.array(experiment["daily_weights"], dtype=np.float64)
    weights /= weights.sum()
    rows = []
    max_label_error = 0.0
    for fold, dates in audit["folds"].items():
        encoder = MarketPanelEncoder(cfg).eval().requires_grad_(False)
        path = checked(parent / "runs" / fold / "encoder.pt", manifest[fold]["sha256"])
        encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        fold_reference = prior["folds"][fold]
        scale = _shift_scale(data, index, dates[spec["train_date_split"]])
        if scale != fold_reference["shift_scale"]:
            raise ValueError(f"Offset scale differs from the frozen isolation result at {fold}")
        norm = reference["runs"][f"{fold}/pretraining"]["normalization"]
        for day in dates["evaluation_dates"]:
            values, mask = _missing(*_inputs(data, index[day]), day, experiment["missingness"])
            values = values.astype(np.float64)
            common = mask[-2 * _PATCH:].all(axis=0)
            recent = mask[-_PATCH:].all(axis=0)
            before = np.add.reduce(values[-2 * _PATCH:-_PATCH, common], axis=0)
            after = np.add.reduce(values[-_PATCH:, common], axis=0)
            panels = [(values, mask)]
            cases = [("anchor", 0.0)]
            for domain, eligible in zip(DOMAINS, (common, recent), strict=True):
                for multiplier in experiment["offsets"]:
                    shifted = values.copy()
                    shifted[-_PATCH:, eligible] += weights[:, None] * scale * multiplier
                    panels.append((shifted, mask))
                    cases.append((domain, multiplier))
            tokens = _encode(encoder, panels, norm, 1)[:, 2 * cfg.latents:]
            prediction = np.maximum(0.0, _predict_ridge(tokens.mean(-2).numpy(), [fold_reference["ridge"]])[:, 0])
            for (domain, multiplier), (panel, visible), pred in zip(cases, panels, prediction, strict=True):
                targets, n = question_labels(panel, visible, minimum)
                independent = _labels(before, after + scale * multiplier)
                error = float(np.max(np.abs(np.asarray(targets) - independent)))
                max_label_error = max(max_label_error, error)
                if error > 1e-12 or int(common.sum()) != n:
                    raise ValueError(f"Independent target mismatch at {fold}/{day}/{domain}/{multiplier}")
                drift = abs(float(pred) - float(prediction[0]))
                rows.append({"fold": fold, "date": day, "domain": domain, "multiplier": multiplier,
                             "common_assets": n, "recent_assets": int(recent.sum()), "rotation_target": targets[0],
                             "breadth_target": targets[1], "dispersion_target": targets[DISPERSION],
                             "prediction": pred, "absolute_drift": drift})
        report["completed_runs"].append(fold)
        print(f"[qwen-visibility] {fold}: {len(dates['evaluation_dates'])} evaluation dates", flush=True)
    table = StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = table.getvalue().encode("utf-8")
    (output / "predictions.csv.gz").write_bytes(gzip.compress(payload, mtime=0))
    report.update(status="complete", max_independent_label_error=max_label_error,
                  predictions_sha256=sha256(payload).hexdigest(), **summarize(rows, protocol["inference"]))
    _write_json(output / "report.json", report)


def summarize(rows: list[dict], inference: dict) -> dict:
    grouped = {}
    for row in rows:
        key = row["fold"], row["date"]
        domains = grouped.setdefault(key, {domain: [] for domain in DOMAINS})
        if row["domain"] in DOMAINS:
            domains[row["domain"]].append(float(row["absolute_drift"]))
    keys = sorted(grouped)
    daily = np.asarray([[np.mean(grouped[key][domain]) for domain in DOMAINS] for key in keys])
    delta = daily[:, 0] - daily[:, 1]
    draws = _resampled_dates(keys, inference)
    interval = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    return {"rows": len(rows), "dates": len(daily), "mean_absolute_drift": dict(zip(DOMAINS, daily.mean(axis=0))),
            "drift_reduction": float(delta.mean()), "drift_reduction_ci": interval.tolist(),
            "by_fold": {fold: dict(zip(DOMAINS, daily[[key[0] == fold for key in keys]].mean(axis=0)))
                        for fold in sorted({key[0] for key in keys})}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("experiments/market-understanding"))
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.study, args.prices, args.output)


if __name__ == "__main__":
    main()
