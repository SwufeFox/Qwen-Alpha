"""Run the balanced, two-attribute query control."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
from itertools import product
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from .rankic import _code_revision, _digest, _read_json, _write_csv, _write_json


CELLS = np.asarray(list(product((0, 1), repeat=2)))
INTERVENTIONS = ("original", "flip_first", "flip_second", "nuisance")
FIELDS = ("arm", "panel", "intervention", "query", "template", "first", "second", "target",
          "prediction", "score")


def generate(spec: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(spec["split_seeds"][split])
    count = spec["panels_per_cell"][split]
    attributes = np.repeat(CELLS, count, axis=0)
    shape = (len(attributes), spec["days"], spec["assets"])
    noise = rng.normal(size=(2, *shape))
    noise -= noise.mean(axis=-1, keepdims=True)
    noise /= noise.std(axis=-1, keepdims=True)
    variant_attrs = attributes[:, None] ^ np.asarray([[0, 0], [1, 0], [0, 1], [0, 0]])
    mean = (2 * variant_attrs[..., 0] - 1) * spec["absolute_means"]
    scale = np.asarray(spec["dispersions"])[variant_attrs[..., 1]]
    panels = noise[[0, 0, 0, 1]].transpose(1, 0, 2, 3)
    panels = panels * scale[..., None, None] + mean[..., None, None]
    return variant_attrs, panels


def panel_tokens(panel: np.ndarray, preprocessing: str) -> np.ndarray:
    """Encode before a query is supplied. Keep one continuous token per day."""
    if preprocessing == "center":
        panel = panel - panel.mean(axis=-1, keepdims=True)
    return np.stack((panel.mean(axis=-1), panel.std(axis=-1)), axis=-1)


def query_features(templates: list[list[str]], vocabulary: tuple[str, ...]) -> tuple:
    return tuple(
        (q, phrase, np.asarray([word in set(re.findall(r"[a-z]+", phrase.lower())) for word in vocabulary], float))
        for q, phrases in enumerate(templates)
        for phrase in phrases
    )


def _design(z, query):
    z = z.mean(axis=-2)
    intercept = np.ones((*z.shape[:-1], 1))
    features = np.concatenate((intercept, z), axis=-1)
    interactions = (features[..., None] * query).reshape(*z.shape[:-1], -1)
    return np.concatenate((features, interactions), axis=-1)


def _lookup(key, targets) -> np.ndarray:
    totals = Counter()
    positives = Counter()
    for code, target in zip(key, targets, strict=True):
        totals[code] += 1
        positives[code] += int(target)
    return np.array([positives[code] / totals[code] for code in key])


def binary_codes() -> list[dict]:
    """Exhaust all deterministic maps from four attribute pairs to one binary symbol."""
    results = []
    tasks = np.tile([0, 1], len(CELLS))
    truths = CELLS.ravel()
    for code in product((0, 1), repeat=len(CELLS)):
        keys = list(zip(np.repeat(code, 2), tasks, strict=True))
        probabilities = _lookup(keys, truths)
        results.append({"codes": list(code), "accuracy": float(((probabilities >= 0.5) == truths).mean())})
    return results


def _learn_and_evaluate(arm, tr_z, te_z, train, test, train_queries, test_queries, penalty):
    design = np.concatenate([_design(tr_z[:, 0], q) for _, _, q in train_queries])
    targets = np.concatenate([train[:, 0, q] for q, _, _ in train_queries])
    coef = np.linalg.solve(design.T @ design + penalty * np.eye(design.shape[-1]), design.T @ targets)
    for query, phrase, q in test_queries:
        scores = _design(te_z, q) @ coef
        for (i, j), score in np.ndenumerate(scores):
            first, second = test[i, j]
            yield {"arm": arm, "panel": i, "intervention": INTERVENTIONS[j], "query": query, "template": phrase,
                   "first": int(first), "second": int(second), "target": int(test[i, j, query]),
                   "prediction": int(score >= 0.5), "score": float(score)}


def summarize(rows: list[dict]) -> dict:
    groups = {}
    for row in rows:
        key = row["arm"], row["intervention"], row["query"]
        groups.setdefault(key, []).append(row)
    results = {}
    for arm in sorted({key[0] for key in groups}):
        arm_rows = [r for key, group in groups.items() if key[0] == arm for r in group]
        reference = {(r["panel"], r["query"], r["template"]): r
                     for r in arm_rows if r["intervention"] == "original"}
        metrics = {}
        for (_, intervention, query), group in ((k, v) for k, v in groups.items() if k[0] == arm):
            originals = [reference[(r["panel"], query, r["template"])] for r in group]
            accurate = np.asarray([r["prediction"] == r["target"] for r in group])
            response = np.asarray([r["prediction"] != b["prediction"] for r, b in zip(group, originals, strict=True)])
            expected = np.asarray([r["target"] != b["target"] for r, b in zip(group, originals, strict=True)])
            metrics[f"{intervention}/{query}"] = {
                "rows": len(group), "accuracy": float(accurate.mean()),
                "observed_change_rate": float(response.mean()), "expected_change_rate": float(expected.mean()),
                "response_correctness": float((response == expected).mean()),
                "paired_answer_correctness": float((accurate & [b["prediction"] == b["target"] for b in originals]).mean()),
            }
        results[arm] = metrics
    return results


def run(spec: dict, output: Path) -> None:
    code_sha = _code_revision()
    recipe = {"config": spec, "code_sha256": code_sha, "numpy": np.__version__}
    output.mkdir(parents=True, exist_ok=True)
    if (output / "experiment.json").exists() and _read_json(output / "experiment.json") != recipe:
        raise ValueError("The output already contains a different experiment")
    _write_json(output / "experiment.json", recipe)
    train, train_panel = generate(spec, "train")
    test, test_panel = generate(spec, "test")
    threshold = np.mean(spec["dispersions"])
    for attributes, panel in ((train, train_panel), (test, test_panel)):
        tokens = panel_tokens(panel, "raw")
        recovered = np.stack((tokens[..., 0] > 0, tokens[..., 1] > threshold), axis=-1)
        if not np.all(recovered == attributes[..., None, :]):
            raise ValueError("Panel generation changed the specified attributes")
        if len(set(Counter(map(tuple, attributes[:, 0])).values())) != 1:
            raise ValueError("The four cells must be equally represented")

    numerical = tuple((q, str(q), np.eye(2)[q]) for q in range(2))
    vocabulary = tuple(sorted(set(re.findall(r"[a-z]+", " ".join(
        phrase.lower() for phrases in spec["templates"]["train"] for phrase in phrases
    )))))
    prompts = {name: query_features(template, vocabulary) for name, template in spec["templates"].items()}
    direct = lambda a: a[..., None, :].astype(float)
    raw = lambda p: panel_tokens(p, "raw")
    centered = lambda p: panel_tokens(p, "center")
    inputs = [
        ("direct_task_id", direct(train), direct(test), numerical, numerical),
        ("panel_task_id", raw(train_panel), raw(test_panel), numerical, numerical),
        ("panel_centered_task_id", centered(train_panel), centered(test_panel), numerical, numerical),
        ("panel_text_heldout", raw(train_panel), raw(test_panel), prompts["train"], prompts["test"]),
        ("panel_text_disjoint", raw(train_panel), raw(test_panel), prompts["train"], prompts["disjoint_words"]),
    ]
    rows = []
    for name, tr_z, te_z, tr_q, te_q in inputs:
        rows.extend(_learn_and_evaluate(name, tr_z, te_z, train, test, tr_q, te_q, spec["ridge_penalty"]))

    codes = binary_codes()
    best = max(codes, key=lambda r: r["accuracy"])
    code_table = np.reshape(best["codes"], (2, 2))
    for arm in ("query_only", "market_only", "first_only", "best_binary_code", "complete"):
        # Fit the finite conditional frequencies on the balanced training split.
        def key(first, second, q):
            return {
                "query_only": (q,),
                "market_only": (first, second),
                "first_only": (first, q),
                "best_binary_code": (code_table[first, second], q),
                "complete": (first, second, q),
            }[arm]

        table = {}
        for first, second in train[:, 0]:
            for q in range(2):
                table.setdefault(key(first, second, q), []).append((first, second)[q])
        table = {k: float(np.mean(v)) for k, v in table.items()}
        for i, variants in enumerate(test):
            for intervention, (first, second) in zip(INTERVENTIONS, variants, strict=True):
                for q in range(2):
                    score = table[key(first, second, q)]
                    rows.append(dict(zip(FIELDS, (arm, i, intervention, q, str(q), int(first), int(second),
                                                  int((first, second)[q]), int(score >= 0.5), score), strict=True)))
    results = summarize(rows)
    gates = {}
    for name, threshold in spec["gates"].items():
        arm, _, _ = name.partition("_intervention_correctness")
        intervention = arm != name
        if not intervention:
            arm = name.removesuffix("_accuracy")
        field = "paired_answer_correctness" if intervention else "accuracy"
        gates[name] = min(row[field] for key, row in results[arm].items()
                          if key.startswith("original/") != intervention) >= threshold
    for arm, target in spec["theoretical_accuracy"].items():
        observed = np.mean([results[arm][f"original/{q}"]["accuracy"] for q in range(2)])
        gates[f"{arm}_theory"] = bool(observed == target)
    _write_csv(output / "predictions.csv", FIELDS, rows)
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream, panel=test_panel, attributes=test)
    temporary.replace(output / "panels.npz")
    files = {}
    for name in ("experiment.json", "predictions.csv", "panels.npz"):
        with (output / name).open("rb") as stream:
            files[name] = file_digest(stream, "sha256").hexdigest()
    _write_json(output / "report.json", {
        "status": "complete", "phase": "validation", "claim_scope": "balanced synthetic query control",
        "experiment_sha256": _digest(recipe), "expected_runs": [*spec["theoretical_accuracy"], *(x[0] for x in inputs)],
        "completed_runs": sorted(results), "binary_codes": codes, "gates": gates, "results": results,
        "vocabulary": vocabulary, "files": files,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(_read_json(args.spec), args.output)


if __name__ == "__main__":
    main()
