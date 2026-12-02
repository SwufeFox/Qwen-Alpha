"""Freeze and open the prespecified market isolation confirmation once."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

import numpy as np

from audit_market_isolation_coverage import audit, RETURN_WINDOW
from run_market_query_isolation import checked, checksum, replay_raw, summarize, write_table, DISPERSION, STRESS
from verify_market_readout import _resampled_dates
from qwen_alpha.market import _csv_rows, _log_return, _price
from qwen_alpha.rankic import _code_revision, _digest, _environment, _read_json, _write_json
from qwen_alpha.research_market_centering import _encode, _missing, _shift
from qwen_alpha.research_market_qwen import QUESTIONS, _predict_ridge, question_labels
from qwen_alpha.research_market_rotation import _permutations


TOOLS = ("audit_market_isolation_coverage.py", "run_market_isolation_forward.py", "run_market_query_isolation.py",
         "verify_market_centering.py", "verify_market_readout.py")
NORMAL = ("fold", "date", "permutation", "assets", "question", "target", "raw", "isolated")


def _output(spec_path: Path, spec: dict) -> Path:
    task = spec["task_id"]
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", task) or spec_path.name != f"{task}.json":
        raise ValueError("Use the canonical task specification filename")
    return spec_path.parent.parent / task


def _identity(spec_path: Path, snapshot: Path, receipt: dict) -> dict:
    import torch

    spec = _read_json(spec_path)
    study = spec_path.parent.parent
    if spec["phase"] != "forward_confirmation" or spec["opening"]["max_opens"] != 1:
        raise ValueError("Use a single-open forward specification")
    for rel, digest in spec["model"]["inputs_sha256"].items():
        checked(study / rel, digest)
    coverage = audit(spec_path, snapshot, receipt["snapshot_revision"])
    if coverage["status"] != "pass" or coverage != receipt:
        raise ValueError("The supplied coverage receipt must match a passing audit of this snapshot")
    tools = Path(__file__).resolve().parent
    return {"protocol_sha256": checksum(spec_path), "coverage_sha256": _digest(coverage),
            "snapshot_revision": coverage["snapshot_revision"], "model_inputs": spec["model"]["inputs_sha256"],
            "package_sha256": _code_revision(), "tool_sha256": {name: checksum(tools / name) for name in TOOLS},
            "environment": {**_environment(torch.device("cpu"), require_transformers=False), "scipy": version("scipy")}}


def _check_calendar(spec: dict, study: Path) -> None:
    parent = _read_json(study / "market-rotation-rebuild-01" / "report.json")
    lag = parent["config"]["price_config"]["data"]["snapshot_lag_hours"]
    stop = date.fromisoformat(spec["window"]["stop_exclusive"])
    last_close = datetime.combine(stop - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
    if datetime.now(timezone.utc) < last_close + timedelta(hours=lag):
        raise ValueError("Wait for the final frozen close and its publication lag")


def _append(path: Path, mode: str, record: dict) -> None:
    with path.open(mode, encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **record}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def freeze(spec_path: Path, snapshot: Path, receipt: dict) -> Path:
    spec = _read_json(spec_path)
    output = _output(spec_path, spec)
    _check_calendar(spec, output.parent)
    locked = _identity(spec_path, snapshot, receipt)
    output.mkdir(exist_ok=True)
    lock_path = output / "holdout_lock.json"
    _append(lock_path, "x", {"locked": locked, "sha256": _digest(locked)})
    _write_json(output / "coverage_audit.json", receipt)
    return lock_path


def _returns(snapshot: Path, coverage: dict, first: date, stop: date) -> np.ndarray:
    start = first - timedelta(days=RETURN_WINDOW)
    closes = np.full(((stop - start).days, len(coverage["files"])), np.nan)
    for column, item in enumerate(coverage["files"]):
        path = snapshot / f"{item['asset']}.csv"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Snapshot file changed after freeze: {path}")
        for _, row in _csv_rows(raw, ("time", "PriceUSD"), str(path)):
            close = date.fromisoformat(row["time"]) + timedelta(days=1)
            if start <= close < stop:
                closes[(close - start).days, column] = _price(row["PriceUSD"])
    return _log_return(closes[1:], closes[:-1]).astype(np.float32)


def _panels(values, visible, day, enabled, interventions, scale):
    pairs, keys = [(values, visible)], [("anchor", 0.0)]
    if "natural" in enabled:
        draws = interventions["earlier_patch_permutations"]
        pairs.extend(_permutations(values, visible, day, draws, interventions["earlier_patch_permutation_seed"]))
        keys.extend(("permutation", i) for i in range(draws))
    weights = np.asarray(interventions["daily_weights"], dtype=np.float64)
    weights /= weights.sum()
    for name, family in (("complete_stress", "uneven"), ("missing_stress", "missing")):
        if name not in enabled:
            continue
        base = _missing(values, visible, day, interventions["missingness"]) if family == "missing" else (values, visible)
        for multiplier in (0.0, *interventions["multipliers"]):
            pairs.append(_shift(*base, scale * multiplier, weights))
            keys.append((family, multiplier))
    return pairs, keys


def _drift_intervals(rows: list[dict], inference: dict) -> dict:
    report = {}
    for family in ("uneven", "missing"):
        by_date = {}
        for row in rows:
            if row["family"] == family and row["question"] == "dispersion":
                key = row["fold"], row["date"]
                by_date.setdefault(key, {})[row["multiplier"]] = np.asarray([row["raw"], row["isolated"]])
        keys = sorted(by_date)
        deltas = np.array([np.mean([abs(value - by_date[key][0.0]) for m, value in by_date[key].items() if m], axis=0)
                           for key in keys])
        draws = _resampled_dates(keys, inference)
        if draws is None:
            raise ValueError(f"Missing prespecified interval for {family}")
        improvement = deltas[:, 0] - deltas[:, 1]
        report[family] = np.quantile(improvement[draws].mean(axis=1), [0.025, 0.975]).tolist()
    return report


def _score(spec: dict, coverage: dict, study: Path, snapshot: Path, output: Path) -> dict:
    import torch
    from qwen_alpha.encoder import EncoderConfig, MarketPanelEncoder

    fold = spec["model"]["development_fold"]
    seeds = spec["model"]["seeds"]
    prior = _read_json(study / "market-query-isolation-01" / "report.json")
    original = prior["config"]
    parent = study / "market-rotation-rebuild-01"
    reference = _read_json(parent / "report.json")
    protocol = reference["config"]
    torch.set_num_threads(original["cpu_threads"])
    torch.set_num_interop_threads(1)
    config = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items() if k not in {"architecture", "channels"}})
    encoder = MarketPanelEncoder(config).eval().requires_grad_(False)
    encoder.load_state_dict(torch.load(parent / "runs" / fold / "encoder.pt", map_location="cpu", weights_only=True))
    normalization = reference["runs"][f"{fold}/pretraining"]["normalization"]
    scale = prior["folds"][fold]["shift_scale"]
    coefficients = prior["folds"][fold]["ridge"]
    start = date.fromisoformat(spec["window"]["first_date"])
    stop = date.fromisoformat(spec["window"]["stop_exclusive"])
    returns = _returns(snapshot, coverage, start, stop)
    endpoints = {name: set(table["eligible_dates"]) for name, table in coverage["endpoints"].items()}
    day_names = sorted(set.union(*endpoints.values()))
    panels, metadata = [], []
    for day in day_names:
        offset = (date.fromisoformat(day) - start).days
        values = returns[offset:offset + RETURN_WINDOW]
        enabled = {name for name, dates in endpoints.items() if day in dates}
        pairs, keys = _panels(values, np.isfinite(values), day, enabled, spec["interventions"], scale)
        pack = _encode(encoder, pairs, normalization, 1)
        panels.append(pack)
        for (family, multiplier), (panel, visible) in zip(keys, pairs, strict=True):
            targets, assets = question_labels(panel, visible, spec["coverage"]["natural_min_ten_day_common_assets"])
            if not np.isfinite(targets).all():
                raise ValueError(f"Nonfinite holdout targets at {day}/{family}/{multiplier}")
            metadata.append((day, family, multiplier, targets, assets, int(visible[-5:].all(axis=0).sum()), "natural" in enabled))
    tokens = torch.cat(panels)
    centered = tokens[:, 2 * config.latents:].mean(-2).numpy()
    isolated = np.maximum(0, _predict_ridge(centered, [coefficients])[:, 0])
    summaries = {}
    for seed in seeds:
        path = study / "market-query-centering-01" / "runs" / str(seed) / fold / "raw" / "resume.pt"
        raw = replay_raw(path, tokens[None], config, original)[0]
        if not np.isfinite(raw).all() or not np.isfinite(isolated).all():
            raise FloatingPointError(f"Nonfinite holdout predictions for seed {seed}")
        normal, stress = [], []
        for i, (day, family, multiplier, targets, assets, recent, include_natural) in enumerate(metadata):
            if family == "anchor" and not include_natural:
                continue
            for q, question in enumerate(QUESTIONS):
                prediction = float(raw[i, q])
                row = {"fold": start.isoformat(), "date": day, "question": question, "target": targets[q], "assets": assets,
                       "raw": prediction, "isolated": float(isolated[i]) if q == DISPERSION else prediction}
                if family in {"anchor", "permutation"}:
                    normal.append({**row, "permutation": -1 if family == "anchor" else multiplier})
                else:
                    stress.append({**row, "family": family, "multiplier": multiplier, "total_shift": scale * multiplier,
                                   "recent_assets": recent})
        gates = spec["gates"]
        summary = summarize(normal, stress, {"inference": spec["inference"]}, {
            "max_natural_mae_ratio": gates["max_natural_mae_ratio"], "max_null_drift_ratio": gates["max_complete_null_drift_ratio"]})
        missing = summary["stress"]["missing"]["null_drift"]
        summary["gates"]["missing_null_drift"] = bool(missing["raw"] > 0 and missing["isolated"] <= missing["raw"] * gates["max_missing_null_drift_ratio"])
        summary["overall"] = all(summary["gates"].values())
        summary["null_drift_improvement_ci"] = _drift_intervals(stress, spec["inference"])
        folder = output / f"seed-{seed}"
        folder.mkdir()
        write_table(folder / "predictions.csv.gz", NORMAL, normal)
        write_table(folder / "stress.csv.gz", STRESS, stress)
        summaries[str(seed)] = summary
    return summaries


def run(spec_path: Path, snapshot: Path) -> Path:
    spec = _read_json(spec_path)
    output = _output(spec_path, spec)
    _check_calendar(spec, output.parent)
    ledger = output / "holdout_access.jsonl"
    if ledger.exists():
        raise ValueError("This forward window has already been opened")
    lock = _read_json(output / "holdout_lock.json")
    coverage = _read_json(output / "coverage_audit.json")
    locked = _identity(spec_path, snapshot, coverage)
    if lock["locked"] != locked or lock["sha256"] != _digest(locked):
        raise ValueError("Locked forward inputs or runtime changed")
    recipe = {"task_id": spec["task_id"], "phase": spec["phase"], "claim_scope": spec["claim_scope"], "lock_sha256": lock["sha256"]}
    report = {**recipe, "experiment_sha256": _digest(recipe), "status": "inconclusive",
              "expected_runs": [str(seed) for seed in spec["model"]["seeds"]], "completed_runs": []}
    _append(ledger, "x", {"event": "opened", "lock_sha256": lock["sha256"]})
    try:
        _write_json(output / "experiment.json", recipe)
        _write_json(output / "report.json", report)
        summaries = _score(spec, coverage, output.parent, snapshot, output)
        report.update(status="complete", completed_runs=list(summaries), seeds=summaries,
                      all_seed_gate=all(summary["overall"] for summary in summaries.values()))
        _write_json(output / "report.json", report)
    except BaseException as error:
        _append(ledger, "a", {"event": "failed", "lock_sha256": lock["sha256"], "error_type": type(error).__name__})
        raise
    _append(ledger, "a", {"event": "finished", "lock_sha256": lock["sha256"]})
    return output / "report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--coverage", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        if args.coverage is None:
            parser.error("freeze requires --coverage")
        print(freeze(args.spec, args.snapshot, _read_json(args.coverage)))
    else:
        if args.coverage is not None:
            parser.error("run uses the frozen coverage receipt")
        print(run(args.spec, args.snapshot))


if __name__ == "__main__":
    main()
