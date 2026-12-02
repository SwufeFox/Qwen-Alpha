"""Independently verify the frozen market query control from its saved rows."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

import numpy as np


def verify(root: Path, spec: dict) -> dict:
    report = json.loads((root / "report.json").read_text())
    for name, expected in report["files"].items():
        with (root / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Digest mismatch: {name}")
    if json.loads((root / "experiment.json").read_text())["config"] != spec:
        raise ValueError("Specification differs from the experiment")
    with np.load(root / "panels.npz", allow_pickle=False) as fixture:
        panel = fixture["panel"]
        recorded = fixture["attributes"]
    center = panel.sum(axis=-1) / spec["assets"]
    spread = np.sqrt((panel**2).sum(axis=-1) / spec["assets"] - center**2)
    recovered = np.stack((center > 0, spread > sum(spec["dispersions"]) / 2), axis=-1)
    if not (recovered == recorded[:, :, None]).all():
        raise ValueError("Raw panel label mismatch")
    if panel.shape != (4 * spec["panels_per_cell"]["test"], 4, spec["days"], spec["assets"]):
        raise ValueError("Test fixture shape differs from the specification")
    cell_counts = np.bincount(2 * recorded[:, 0, 0] + recorded[:, 0, 1], minlength=4)
    if not (cell_counts == spec["panels_per_cell"]["test"]).all():
        raise ValueError("Attributes are not balanced and independent")
    changes = recorded[:, 1:] != recorded[:, :1]
    if not (changes == [[True, False], [False, True], [False, False]]).all():
        raise ValueError("Incorrect intervention labels")
    if np.any(np.all(panel[:, 0] == panel[:, 3], axis=(1, 2))):
        raise ValueError("Nuisance intervention includes an unchanged panel")
    interventions = ["original", "flip_first", "flip_second", "nuisance"]
    stored = {}
    with (root / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            arm, idx, q = row["arm"], int(row["panel"]), int(row["query"])
            variant, phrase = row["intervention"], row["template"]
            target, pred = int(row["target"]), int(row["prediction"])
            key = arm, idx, q, phrase, variant
            attrs = recorded[idx, interventions.index(variant)]
            if (key in stored or (int(row["first"]), int(row["second"])) != tuple(attrs)
                    or target != attrs[q] or pred != (float(row["score"]) >= 0.5)):
                raise ValueError(f"Invalid prediction row: {key}")
            stored[key] = target, pred

    expected_keys = set()
    for arm in report["expected_runs"]:
        template_set = {"panel_text_heldout": "test", "panel_text_disjoint": "disjoint_words"}.get(arm)
        templates = spec["templates"][template_set] if template_set else [["0"], ["1"]]
        expected_keys.update((arm, idx, q, phrase, variant)
                             for idx, q, variant in product(range(len(recorded)), range(2), interventions)
                             for phrase in templates[q])
    if stored.keys() != expected_keys:
        raise ValueError("Missing or extra prediction rows")
    counts = defaultdict(lambda: np.zeros(6, dtype=int))
    for (arm, idx, q, phrase, variant), (target, pred) in stored.items():
        orig_target, orig_pred = stored[arm, idx, q, phrase, "original"]
        moved, expected_move = pred != orig_pred, target != orig_target
        counts[arm, f"{variant}/{q}"] += [1, pred == target, moved, expected_move, moved == expected_move,
                                          pred == target and orig_pred == orig_target]
    metric_names = ("accuracy", "observed_change_rate", "expected_change_rate", "response_correctness",
                    "paired_answer_correctness")
    for (arm, key), (size, *tallies) in counts.items():
        actual = {"rows": int(size), **dict(zip(metric_names, (int(x) / int(size) for x in tallies), strict=True))}
        if actual != report["results"][arm][key]:
            raise ValueError(f"Metric mismatch: {arm}/{key}")
    truths = ((0, 0), (0, 1), (1, 0), (1, 1))
    codes = {}
    for code in product((0, 1), repeat=4):
        correct = max(sum(answers[2 * symbol + q] == truth[q] for symbol, truth in zip(code, truths, strict=True)
                          for q in range(2)) for answers in product((0, 1), repeat=4))
        codes[code] = correct / 8
    if codes != {tuple(r["codes"]): r["accuracy"] for r in report["binary_codes"]}:
        raise ValueError("Binary decoder exhaustive search disagrees")
    return {"status": "pass", "prediction_rows": len(stored), "independent_panels": len(recorded),
            "balanced_cell_counts": cell_counts.tolist(), "binary_code_ceiling": max(codes.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.results, json.loads(args.spec.read_text())), indent=2))
