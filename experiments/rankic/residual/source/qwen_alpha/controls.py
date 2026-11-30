"""Run the five controlled worlds with three training-time input views."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .data import CONTROL_TASKS
from .train import parser as training_parser, run


# Bayes accuracies in the order joint, market-only, alpha-only.
BAYES = {
    "xor": (1.0, 0.5, 0.5),
    "redundant": (1.0, 1.0, 1.0),
    "unique": (1.0, 1.0, 0.5),
    "null": (0.5, 0.5, 0.5),
    "source_containment": (1.0, 1.0, 1.0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--tasks", nargs="+", choices=CONTROL_TASKS, default=CONTROL_TASKS)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--eval-samples", type=int, default=512)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ("task", "view", "seed", "accuracy", "bayes_accuracy", "n", "log_loss", "brier")
    build_args = training_parser()
    with (args.output / "controls.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for task in args.tasks:
            for view, missing, bayes in zip(("joint", "market", "alpha"), ("none", "alpha", "market"), BAYES[task]):
                for seed in args.seeds:
                    output = args.output / f"{task}-{view}-{seed}.json"
                    command = [
                        "--device", args.device, "--task", task, "--ablate", missing,
                        "--seed", str(seed), "--data-seed", "1729", "--steps", str(args.steps),
                        "--eval-samples", str(args.eval_samples), "--output", str(output),
                        "--window", "16", "--assets", "8", "--patch", "4", "--features", "3",
                        "--width", "32", "--latents", "8",
                    ]
                    run_args = build_args.parse_args(command)
                    try:
                        result = json.loads(output.read_text(encoding="utf-8"))
                    except (FileNotFoundError, json.JSONDecodeError):
                        result = None
                    if result is None or result.get("args") != vars(run_args):
                        result = run(run_args)
                    metrics = result["test"]
                    writer.writerow({
                        "task": task, "view": view, "seed": seed, "bayes_accuracy": bayes,
                        **{key: metrics[key] for key in ("accuracy", "n", "log_loss", "brier")},
                    })
                    handle.flush()
                    print(f"{task:20s} {view:6s} seed={seed} accuracy={metrics['accuracy']:.3f} Bayes={bayes:.1f}", flush=True)


if __name__ == "__main__":
    main()
