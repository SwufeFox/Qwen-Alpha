"""Compare completed scale arms on identical market panels and targets."""
from __future__ import annotations

import argparse
import csv
import gzip
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "qwen-alpha-starter"))

from qwen_alpha.rankic import _read_json, _write_json
from qwen_alpha.research_market_qwen import evaluate_market_qwen


ARMS = {"a": ("Qwen/Qwen3-0.6B", "pretrained_native"),
        "b": ("Qwen/Qwen3-0.6B", "pretrained_lora"),
        "c": ("Qwen/Qwen3-4B", "pretrained_native"),
        "d": ("Qwen/Qwen3-4B", "pretrained_lora")}
SHARED = ("parent", "parent_experiment_sha256", "questions", "prompts", "training",
          "train_date_split", "training_seed", "training_draws", "backbone_precision",
          "encoder_device", "layer_probes")


def compare(root: Path, arms: tuple[str, ...]) -> dict:
    rows = {}
    protocol, common_spec, cache_keys = None, None, None
    for arm in arms:
        directory = root / f"market-qwen-scale-{arm}-01"
        report = _read_json(directory / "report.json")
        spec = report["config"]
        model, prediction = ARMS[arm]
        if (report["status"] != "complete" or spec["model"] != model or spec["arms"] != [prediction]
                or report["expected_runs"] != report["completed_runs"]):
            raise ValueError(f"Arm {arm} has no completed comparable result")
        shared = {key: spec[key] for key in SHARED}
        if common_spec is None:
            common_spec = shared
            cache_keys = report["fold_token_cache_keys"]
            parent = REPO / "experiments" / "market-understanding" / spec["parent"]
            protocol = _read_json(parent / "report.json")["config"]
        if shared != common_spec or report["fold_token_cache_keys"] != cache_keys:
            raise ValueError("The scale arms use different specifications or market tokens")
        covered = set()
        csv_path = directory / "predictions.csv"
        stream = (csv_path.open(newline="", encoding="utf-8") if csv_path.is_file()
                  else gzip.open(csv_path.with_suffix(".csv.gz"), "rt", newline="", encoding="utf-8"))
        with stream:
            for row in csv.DictReader(stream):
                key = (row["fold"], row["date"], int(row["permutation"]), row["question"])
                if key in covered:
                    raise ValueError(f"Arm {arm} has duplicate rows")
                covered.add(key)
                if arm == arms[0]:
                    rows[key] = row
                base = rows[key]
                for label in ("target", "median"):
                    if not np.isclose(float(base[label]), float(row[label]), atol=1e-12, rtol=0):
                        raise ValueError(f"Arm {arm} has a mismatched {label} at {key}")
                if base["assets"] != row["assets"]:
                    raise ValueError(f"Arm {arm} has a mismatched asset count at {key}")
                base[arm] = float(row[prediction])
        if covered != rows.keys():
            raise ValueError(f"Arm {arm} has incomplete coverage")
    comparisons = tuple((f"{candidate}_vs_{base}", base, candidate)
                        for base, candidate in combinations(arms, 2))
    return {"status": "complete", "claim_scope": "exploratory, reused validation periods",
            "paired_predictions": len(rows), "arms": arms,
            **evaluate_market_qwen(rows.values(), protocol, arms=arms, extra_pairs=comparisons)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["a", "b", "c"])
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms) or len(args.arms) < 2:
        parser.error("Choose at least two different completed scale arms")
    _write_json(args.output, compare(args.results, tuple(args.arms)))
