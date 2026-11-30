# Repository Guidelines

Falsifiable research prototype: **does a frozen Qwen backbone add anything over a numeric encoder** on forward cross-sectional RankIC of daily crypto candidates? The repo is an evidence archive plus the code that produced it — not a trading system. No exchange access, no orders, no API keys.

```
qwen-alpha-starter/  source package (18 modules) + tests + configs + protocol
experiments/rankic/  published studies: JSON reports, CSV predictions, provenance, locks
tools/colab/         terminal launchers that run studies on Colab and download results
reference/           frozen v0.1 subtree — read-only history
```

**Language split**: docs and artifact prose are Chinese (zh-CN); code, docstrings, comments and identifiers are English. Keep that split.

**Result, for orientation**: frozen forward holdout gives merged Top-3 RankIC **0.12238** (factor-median baseline) vs **0.11795** (context-paired ranker), difference **−0.00443**, 95% interval **[−0.01848, +0.01210]**, folds in opposite directions. The predeclared gate for scaling the model was not met. That is a valid negative finding, not a bug.

<!-- Reading map: stop early if you only need one thing. -->

| You want to | Read |
|---|---|
| Understand what this repo claims | §1 Project Overview |
| Know where a file lives | §2 Key Directories |
| Change model/data code | §3 Architecture, §5 Conventions |
| Run anything | §4 Development Commands |
| Add a study or factor | §5 Conventions, §8 Where changes land |
| Check a change | §7 Testing & QA |

---

## 1. Project Overview

The pipeline asks one question and answers it in the data: build a point-in-time panel from a pinned Coin Metrics PriceUSD snapshot, form forward folds with a maturity purge, fit numeric / frozen-Qwen / text readers on a Huber RankIC objective, and compare arms with paired date-block bootstrap on the same rows. A second stack ranks whole candidate factors per day (Top-3) with a pairwise logistic ranker.

**Epistemic discipline is encoded, not just asserted.** Every report carries `phase` (`validation|forward_confirmation|coverage_only`), `claim_scope` (`exploratory`, `exploratory, reused validation periods`), `status`, `experiment_sha256`, and `expected_runs` vs `completed_runs`. `inconclusive` is downgraded, never upgraded to support. Failed runs are preserved (`experiments/rankic/numeric/remote_failure.txt`), never deleted.

**The forward holdout is spent.** One open, recorded in `validation/holdout_access.jsonl`. Do not rerun, patch, or delete it; a new confirmation needs a new frozen lock, a new coverage audit, and a fresh results path.

`reference/starter-v0.1/` is a frozen byte-level snapshot (6 modules, 2 tests). Do not modernize it; it is the provenance anchor for the published v0.1 artifacts.

## 2. Key Directories

| Path | Purpose |
|---|---|
| `qwen-alpha-starter/qwen_alpha/` | The only source package (18 modules). All CLIs live here. |
| `qwen-alpha-starter/tests/` | 11 `unittest` files, one per module area; no `__init__.py`. |
| `qwen-alpha-starter/configs/` | `colab_rankic.json` is the real config (read by `rankic._load_config`); `prototype.json` is documentation only, no reader. |
| `qwen-alpha-starter/protocol/` | Candidate-grammar, data-contract, preregistration **specs**. No runtime loader — the rules are realized in `market.py` code. |
| `qwen-alpha-starter/results/` | v0.1 evidence: `property-tests.txt`, `verification.json`, synthetic-control JSONs. |
| `experiments/rankic/<study>/` | `validation/` outputs, `source/` code snapshot, `parent_*` / `holdout_lock.json` lineage. |
| `tools/colab/` | Colab launchers; run from the repo root. |
| `.colab-downloads/` | Gitignored original ZIPs and checkpoints that `artifact_manifest.json` references. |

Study dirs are kebab-case, one per named study: `quick`, `numeric`, `residual`, `ranking`, `ranking-scale`, `forward-confirmation`, `historical-baselines`. `historical-baselines/` is flat (no `validation/`).

### 2.1 Artifact shape

```
<experiment>/
  validation/
    experiment.json     # recipe: config, code_sha256, folds, environment, governance prose
    report.json         # results: status, expected/completed_runs, comparisons[], gates
    data_manifest.json  # provenance: pinned source, per-asset sha256, features, factor_inventory
    runs/<fold>/<model>-<view>-<seed>/result.json
    predictions.csv | rankings.csv | top3_by_date.csv | ranker_parameters.json
  source/               # code snapshot for residual/ranking/ranking-scale/forward
  parent_experiment.json, parent_data_manifest.json
```

`<fold>` is the fold start date (`2024-01-01`), `<view>` ∈ `joint|market|alpha`, seeds `11/23/37`. Ranking-scale nests `<fold>/<budget>/<offset>` with `budget` ∈ `quarter|half|original|extended`.

| File | Answers |
|---|---|
| `experiment.json` | What was run, with which code hash and folds — written **before** fitting. |
| `report.json` | What came out, and whether the gate passed. |
| `data_manifest.json` | Which bytes of price data produced it (`source.sha256` per asset). |
| `result.json` | One run: `fit` details plus `predictions[]` rows. |
| `ranker_parameters.json` | Fitted weights per fold; `null` for factors absent in that fold. |

`experiments/rankic/artifact_manifest.json` maps every git-tracked text artifact to its original Colab ZIP member and `sha256`; the ZIPs themselves live only in gitignored `.colab-downloads/`.

## 3. Architecture & Data Flow

Strict DAG. `rankic.py` is the shared hub — digests, atomic JSON/CSV I/O, config validation — and **never imports the studies**. Heavy deps stay out of the import path.

```mermaid
graph TD
  cfg[configs/colab_rankic.json] --> market[market.prepare_market]
  snap[pinned CoinMetrics snapshot] --> market
  market --> cand[ranking_catalog.extend_candidates]
  cand --> data[MarketData]
  data --> folds[rankic_data.make_folds]
  folds --> fit[rankic_fit.fit]
  folds --> rank[ranking_models.fit_rankers]
  fit --> rep[reporting.evaluate_predictions]
  rank --> rep
  rep --> art["report.json / predictions.csv / rankings.csv"]
  market --> man[data_manifest.json]
  art --> lock["holdout_lock.json (create-once)"]
```

### 3.1 Layers

| Layer | Modules | Deps |
|---|---|---|
| Data contracts | `data`, `market`, `rankic_data` | NumPy + stdlib only |
| Modeling | `encoder`, `backbone`, `rankic_models` | torch, transformers |
| Statistics | `reporting` | NumPy + stdlib, torch-free |
| Orchestration | `rankic`, `residual_study`, `ranking_study`, `ranking_scale`, `ranking_forward` | hub modules; torch/scipy imported inside functions |
| Synthetic track | `train`, `controls`, `benchmark` | isolated; no study imports them |

### 3.2 Data core

`market.prepare_market` builds `market[T,N,8]`, `observed`, `alpha[T,N,F]`, `alpha_observed`, `candidates`, `dates`, `manifest`. Point-in-time only: records with `available > cutoff` are invisible; `decision_hour` + `snapshot_lag_hours` define the cutoff. Network lives only in `market._download` (pinned revision `f1a36afb…`), never at import.

### 3.3 Folds

`rankic_data.make_folds` takes validation folds from `split.validation_starts`, test from `split.test_start`. Training indices are maturity-purged through `eligible_train_indices` with `gap_seconds = 86400*gap_days + 3600*decision_hour`. `FoldInputs` normalizes from **training rows only**.

### 3.4 The two study stacks

- **RankIC** — `rankic.py` (`prepare|benchmark|freeze|run`) → `rankic_fit.fit` → `runs/<fold>/<model>-<view>-<seed>/result.json` → `reporting.evaluate_predictions`.
- **Ranking** — `ranking_catalog` appends predeclared price factors (append-only, prefix-checked) → `ranking_study` (Top-3, `RIDGE=0.005`) → `ranking_scale` (history budgets) / `ranking_forward` (frozen lock + holdout) / `residual_study`.

## 4. Development Commands

### 4.1 Install

```bash
cd qwen-alpha-starter
python -m pip install -e '.[train]'      # numpy + torch>=2.7.1,<3 + transformers==4.51.3
python -m pip install -e '.[ranking]'    # numpy + scipy>=1.12,<2
```

Editable installs only. Base dep is NumPy; extras are optional — respect that gating in new code.

### 4.2 Verify

```bash
cd qwen-alpha-starter
python -m unittest discover -s tests -v                      # full suite, ~47 methods
python -m unittest discover -s tests -p 'test_ranking_*.py'  # 20 tests, no torch needed
python -m unittest discover -s tests -p test_data.py -v      # NumPy-only subset
```

### 4.3 Run a study

```bash
# RankIC validation
python -m qwen_alpha.rankic --config configs/colab_rankic.json --output results/validation run

# Candidate ranking, chained off a parent experiment
python -m qwen_alpha.ranking_study \
  --parent results/validation/experiment.json \
  --manifest results/validation/data_manifest.json \
  --output results/ranking --cache .cache/coinmetrics

# Notebook (regenerate after any package change)
python build_colab.py     # writes ../Qwen_Alpha_Colab.ipynb
```

`rankic.py` also has `prepare`, `benchmark`, `freeze`; `ranking_forward.py` has `freeze|run`.

### 4.4 Colab launchers (from repo root)

| Command | Produces |
|---|---|
| `python tools/colab/run_qwen_alpha_quick.py T4` | `rankic-colab-quick-results.zip` |
| `python tools/colab/run_qwen_rankic_residual_colab.py T4` | residual study archive |
| `python tools/colab/run_qwen_rankic_ranking_colab.py [--scale]` | ranking / learning-curve archive |
| `python tools/colab/run_qwen_rankic_forward_colab.py --lock … --extension …` | sealed forward result |
| `python tools/colab/run_qwen_rankic_history_colab.py` | historical-baseline archive |

Each launcher installs the relevant extra, runs its own `unittest` filter on the remote box, reflects the result, and downloads into `.colab-downloads/`. Exit codes: `0` success, `1` allocated-but-failed, `69` no allocation.

## 5. Code Conventions & Common Patterns

### 5.1 CLI shape

Every executable module: `def main(): parser = argparse.ArgumentParser(description=__doc__)` plus `if __name__ == "__main__": main()`. Multi-phase tools use subparsers. No console scripts. `controls.py` / `benchmark.py` reuse `train.parser()` rather than duplicating flags.

### 5.2 Dependency gating

`torch` at module level only in `encoder`, `backbone`, `rankic_fit`, `rankic_models`, `train`, `benchmark`; imported inside functions in `rankic` / `residual_study`. `transformers` only inside `load_qwen` / `tiny_random_qwen`; `scipy` only inside `ranking_models` functions. `qwen_alpha` must stay importable without torch or network.

### 5.3 Data structures and typing

Frozen dataclasses hold shared state (`MarketData`, `MarketSamples`, `Candidate`, `Fold`, `ObservationWindow`); there is exactly one mutable `_Inventory`. Type hints on public functions; `from __future__ import annotations` everywhere except `reporting.py` / `benchmark.py`. No NamedTuple, TypedDict, Protocol, or `__all__`. `__init__.py` exports nothing but a docstring and `__version__`.

### 5.4 Errors and failure recording

No `assert` in the package. Config/shape problems → `ValueError("Use …")`. Budget or CUDA failure → `RuntimeError`. Non-finite loss/predictions → `FloatingPointError`. `BudgetExhausted(RuntimeError)` guards the GPU-hours ledger. Study loops catch per-run exceptions, write `failure.txt` with the traceback, and append `{"event","utc",…}` to `events.jsonl`.

### 5.5 I/O and artifacts

JSON through `rankic._write_json` (temp file + `Path.replace`, `indent=2`, `allow_nan=False`). CSV through `csv.DictWriter(..., extrasaction="ignore")` with explicit field tuples. JSONL ledgers are append-only with UTC ISO timestamps. Never hand-roll output paths — reuse `_record` / `_digest`. Logging is `print(..., flush=True)` with bracketed prefixes like `[qwen-ranking]`; no `logging` module.

### 5.6 Determinism

`torch.manual_seed(seed)` + `np.random.default_rng(seed)` at fit start; Qwen arms load inside `torch.random.fork_rng(devices=[])`. Ties resolve by `np.lexsort((names, -scores))` — descending score, **ascending name**. Do not add tolerances to rank comparisons; identical represented ratios must produce exact ties.

### 5.7 Reproducibility is load-bearing

`rankic._code_revision()` hashes **every** `qwen_alpha/*.py`. Any edit changes `experiment_sha256`, invalidates `holdout_lock.json`, and makes `_check_parent` / `freeze` refuse. Do not reformat unrelated modules; expect lock invalidation when adding a module.

### 5.8 Frozen and append-only artifacts

- `holdout_lock.json` is created with `open(..., "x")`; `holdout_access.jsonl` records `opened → finished` and a second open raises.
- `experiment.json` in an existing output dir must match by digest, or the run aborts.
- New candidates may only be **appended**; existing `factor_inventory`, `descriptor_fields`, `labels.per_candidate`, `direction` are immutable (enforced by `_check_source`, `_check_expanded_source`, `_check_parent`).
- Never rewrite, "fix", or delete `experiments/rankic/forward-confirmation/{holdout_lock.json,coverage_audit.json,extension.csv,validation/holdout_access.jsonl}`.

### 5.9 Missing data

No silent imputation or truncation. Mask with `torch.where` (not multiplication: `# NaN * 0 is still NaN`). Delisting returns are never filled. Text batches raise rather than truncate. Comments explain invariants at this bar, not mechanics.

## 6. Runtime/Tooling Preferences

| Item | Value |
|---|---|
| Python | `>=3.10`; observed 3.12.14, 3.13 bytecode present |
| Base deps | `numpy>=1.26,<3` |
| `[train]` | `torch>=2.7.1,<3`, `transformers==4.51.3` (pinned deliberately — Qwen3 API drift) |
| `[ranking]` | `scipy>=1.12,<2` |
| Colab tooling | `google-colab-cli==0.8.0`, `PySocks`, local SOCKS proxy; Windows shells out to `curl.exe` for TLS |
| Line endings | `.gitattributes` sets `* -text`; all tracked files keep original endings because manifest/CSV hashes are byte-based |

- Remote Qwen paths require a pinned 40-char commit SHA; `train.py` defaults to `local_files_only=True` (`--allow-download` to opt in). `rankic_models` passes `local_files_only=False` but always with the pinned revision from config.
- Do not bump `transformers` or `torch` casually; neither is a free upgrade.
- Keep launcher edits UTF-8-safe: they set `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8` and redact OAuth tokens before logging.

**Known-stale artifacts — do not trust as checks:**

| Artifact | Reality |
|---|---|
| `qwen-alpha-starter/DELIVERY_MANIFEST.json` | Byte-identical to the v0.1 manifest; describes 6 modules / 10 tests, not today's 18 / 47. No code reads it. |
| `Qwen_Alpha_Colab.ipynb` | Embedded ZIP predates `ranking_*` and `residual_study`. Run `python build_colab.py` to refresh. |
| `qwen_alpha/__init__.py` `__version__` | Says `0.1.0`; `pyproject.toml` says `0.2.0`. |

## 7. Testing & QA

**Framework**: stdlib `unittest` only — no pytest, no conftest, no CI config, no coverage tooling. Files are `tests/test_<module>.py`, flat, no `__init__.py`, each ending in `unittest.main()`.

**Discovery filters select scope, not failures.** `-p 'test_ranking_*.py'` matches exactly `test_ranking_{catalog,forward,models,scale,study}.py` (20 tests) and is what the Colab ranking/forward runners execute. It does **not** match `test_rankic_data.py` (`rankic` vs `ranking`), `test_market.py`, `test_reporting.py`, `test_residual_study.py`, or `test_torch.py`.

**Optional deps skip, never fail**: `skipUnless(HAS_TORCH, "torch not installed: neural properties UNTESTED")`, `HAS_TRANSFORMERS`, `_HAS_SCIPY` (`"install the ranking extra"`). A skip is reported as untested, not passing — preserve that wording.

**Fixtures** (no network, ever):

- Synthetic price revision rows written **reversed** to prove ordering independence.
- `np.random.default_rng(<fixed>)` random walks, e.g. `rng = np.random.default_rng(174)`.
- `SimpleNamespace` stand-ins for `MarketData` / `samples` over tiny integer arrays, with hand-set `label_end` / `label_available` to probe leakage.
- `tempfile.TemporaryDirectory` with `addCleanup` / `addClassCleanup`.
- Exactly one mock: `patch("scipy.optimize.minimize", …)` pinning the L-BFGS-B contract (`jac`, ridge `0.005`). Prefer real code on small inputs.

**Assert what consumers rely on**: `json.dumps(result, allow_nan=False)` round-trips, re-derived `factor_inventory_sha256`, lock rejection on changed input/protocol/code revision, and a single-open holdout ledger.

**Before claiming a change works**: run the filter covering the touched module, e.g. `python -m unittest discover -s tests -p 'test_ranking_models.py' -v`; if a shared helper changed (`rankic`, `market`, `reporting`, `rankic_data`), run the full suite once.

**Recorded evidence** (update only when you actually re-run the job): `qwen-alpha-starter/results/{property-tests.txt,verification.json}` for the v0.1 10-test run, and `experiments/rankic/*/colab.log` for `Ran N tests … OK` per study.

## 8. Important Files

| File | Why it matters |
|---|---|
| `qwen-alpha-starter/qwen_alpha/rankic.py` | **Start here.** Config validation (`_load_config`), artifact I/O, `prepare/benchmark/freeze/run`. The shared hub. |
| `qwen-alpha-starter/qwen_alpha/market.py` | Pinned snapshot `_SNAPSHOT = "f1a36afb…"`, 8 `FEATURES`, 6 base `_CANDIDATES`, manifest/provenance. Only place with network. |
| `qwen-alpha-starter/qwen_alpha/rankic_data.py` | Folds, maturity purging, train-only normalization. |
| `qwen-alpha-starter/qwen_alpha/reporting.py` | Torch-free statistics: date weights, paired comparisons, block bootstrap, `min_blocks`. |
| `qwen-alpha-starter/qwen_alpha/ranking_forward.py` | Lock freeze + verification + exclusive holdout open. |
| `qwen-alpha-starter/qwen_alpha/backbone.py` | Frozen-Qwen readout; remote models require a 40-char revision. |
| `qwen-alpha-starter/configs/colab_rankic.json` | The real config: `data/split/encoder/training/inference/qwen/text/seeds/methods`. |
| `qwen-alpha-starter/build_colab.py` | Embeds a source ZIP (base64 + SHA-256 check) into `Qwen_Alpha_Colab.ipynb`. |
| `experiments/rankic/artifact_manifest.json` | Maps every git-tracked text artifact to its original ZIP member + `sha256`. |

### 8.1 Where changes land

| Change | Touch | Expect |
|---|---|---|
| New price factor | `ranking_catalog.extend_candidates` (append only) | Manifest prefix check must still pass; existing `factor_inventory_sha256` unchanged for old entries. |
| New model arm | `rankic_models` registries (`NUMERIC_MODELS`, `QWEN_MODELS`, …) + `config.methods` | New `runs/<fold>/<model>-<view>-<seed>/` entries; `expected_runs` grows. |
| New CLI stage | `rankic.py` subparsers + `main()` | Keep `description=__doc__`; write through `_write_json`. |
| New statistic | `reporting.py` (stay torch-free) | Add to `report.json` under a named key; no tolerances. |
| New study | New module importing `rankic` + `market`; `tools/colab/` launcher | `_code_revision()` changes → all locks invalid; register in `artifact_manifest.json`. |
