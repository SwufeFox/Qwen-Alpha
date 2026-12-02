# Repository Guidelines

## Project Overview

Falsifiable research prototype: **does a frozen Qwen backbone add anything over a numeric encoder** on forward cross-sectional RankIC of daily crypto candidates, and can the same market tokens read out contemporaneous market attributes? The repo is an evidence archive plus the code that produced it — not a trading system. No exchange access, no orders, no API keys.

```
qwen-alpha-starter/  python package (36 modules) + 20 test files + configs + protocol
experiments/rankic/            published RankIC studies (JSON reports, CSV predictions, locks)
experiments/market-understanding/  contemporaneous market-readout studies + GPU scale A/B/C
tools/               local replay, audits, and Colab/GPU launchers (tools/colab/)
reference/starter-v0.1/  frozen v0.1 subtree — read-only provenance anchor
```

**Language split**: docs and artifact prose are Chinese (zh-CN); code, docstrings, comments, identifiers and log lines are English. Keep that split. (Some archived JSON `claim_scope` values are Chinese; that is historical, not a license to change prose rules.)

**Headline result**: frozen forward holdout gives merged Top-3 RankIC **0.12238** (factor-median baseline) vs **0.11795** (context-paired ranker), difference **−0.00443**, 95% interval **[−0.01848, +0.01210]**, folds opposite-signed. The predeclared gate was not met. That is a valid negative finding, not a bug.

**The forward holdout is spent.** One open recorded in `experiments/rankic/forward-confirmation/validation/holdout_access.jsonl`. Do not rerun, patch, or delete it; a new confirmation needs a new frozen lock, a new coverage audit, and a fresh results path.

## Architecture & Data Flow

Strict DAG. `rankic.py` is the shared hub — digests, atomic JSON/CSV I/O, event ledgers, config validation, `_code_revision()` — and never imports the study modules. Heavy deps stay out of the import path; `import qwen_alpha` must work with NumPy alone.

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

### Layers

|Layer|Modules|Deps|
|---|---|---|
|Data contracts|`data`, `market`, `rankic_data`|NumPy + stdlib|
|Modeling|`encoder`, `backbone`, `rankic_models`, `rankic_fit`|torch, transformers|
|Statistics|`reporting`, `ranking_models`, `ranking_catalog`|NumPy + stdlib; scipy inside functions|
|Orchestration|`rankic`, `ranking_study`, `ranking_scale`, `ranking_forward`, `residual_study`|hub module; torch/scipy imported inside functions|
|Research track|17 `research_*.py`: 14 study drivers, 2 feature libraries (`research_qlib`, `research_wq101`), 1 tool (`research_runtime`)|reuse `rankic` helpers; torch/scipy/peft inside functions|
|Synthetic track|`train`, `controls`, `benchmark`|isolated; no study imports them|

`rankic` is imported by 12 modules; models are imported lazily inside `rankic._run`, so the CLI parses and validates without torch. `research_*` studies freely import each other's private helpers — refactors there ripple.

### The two study stacks

- **RankIC** — `rankic.py` (`prepare|benchmark|freeze|run`) → `rankic_fit.fit` → `runs/<fold>/<model>-<view>-<seed>/result.json` → `reporting.evaluate_predictions`.
- **Ranking** — `ranking_catalog` appends predeclared price factors (append-only, prefix-checked) → `ranking_study` (Top-3, `RIDGE=0.005`) → `ranking_scale` (history budgets) / `ranking_forward` (frozen lock + holdout) / `residual_study`.

Data core: `market.prepare_market` builds `market[T,N,8]`, `observed`, `alpha[T,N,F]`, `alpha_observed`, `candidates`, `dates`, `manifest`. Point-in-time only: records with `available > cutoff` are invisible; `decision_hour` + `snapshot_lag_hours` define the cutoff. Network lives only in `market._download` (pinned revision `f1a36afb…`), never at import. Folds come from `rankic_data.make_folds`; training indices are maturity-purged through `eligible_train_indices` (`gap_seconds = 86400*gap_days + 3600*decision_hour`), and `FoldInputs` normalizes from **training rows only**.

## Key Directories

|Path|Purpose|
|---|---|
|`qwen-alpha-starter/qwen_alpha/`|The only source package (36 modules). All CLIs live here.|
|`qwen-alpha-starter/tests/`|20 `unittest` files, one per module area; no `__init__.py`.|
|`qwen-alpha-starter/configs/`|`colab_rankic.json` is the real config (read by `rankic._load_config`); `prototype.json` has no reader.|
|`qwen-alpha-starter/protocol/`|Candidate-grammar, data-contract, preregistration **specs**. No runtime loader — rules are realized in `market.py`/`ranking_catalog.py`.|
|`qwen-alpha-starter/results/`|v0.1 evidence only: `property-tests.txt`, `verification.json`, synthetic-control JSONs.|
|`experiments/rankic/<study>/`|`validation/` outputs, `source/` code snapshot, `parent_*` / `holdout_lock.json` lineage; `research/<task>/` for the 28+ spec-driven tasks.|
|`experiments/market-understanding/`|Same-study idiomatic layout keyed by task ID (`market-query-isolation-01/…`), plus `specs/`, `gpu_budget.json`, `scale-comparison.json`.|
|`tools/`|`verify_*.py` replay evidence, `compare_*.py` build paired reports, `run_*.py` launch/replay, `diagnose_*.py` ad-hoc diagnostics.|
|`tools/colab/`|Colab transport core (`run_qwen_alpha_quick.py`), study launchers, remote queue workers.|
|`.colab-downloads/`|Gitignored original ZIPs, checkpoints and controller state referenced by `artifact_manifest.json`.|

Study dirs are kebab-case, one per named study: `quick`, `numeric`, `residual`, `ranking`, `ranking-scale`, `forward-confirmation`, `historical-baselines`. `historical-baselines/` is flat (no `validation/`).

### Artifact shape

```
<experiment>/
  validation/
    experiment.json     # recipe: config, code_sha256, folds, environment, governance prose
    report.json         # results: status, expected/completed_runs, comparisons[], gates
    data_manifest.json  # provenance: pinned source, per-asset sha256, features, factor_inventory
    runs/<fold>/<model>-<view>-<seed>/result.json
    predictions.csv | rankings.csv | top3_by_date.csv | ranker_parameters.json
  source/               # code snapshot shipped to Colab — never edit
  parent_experiment.json, parent_data_manifest.json
```

|File|Answers|
|---|---|
|`experiment.json`|What was run, with which code hash and folds — written **before** fitting.|
|`report.json`|What came out, and whether the gate passed.|
|`data_manifest.json`|Which bytes of price data produced it (`source.sha256` per asset).|
|`result.json`|One run: `fit` details plus `predictions[]` rows.|
|`ranker_parameters.json`|Fitted weights per fold; `null` for factors absent in that fold.|

`forward-confirmation/` has **no `experiment.json`**: its recipe, code hash and gate live inside `holdout_lock.json` (`locked.config`, `locked.code_sha256`, `sha256`). `expected_runs`/`completed_runs` are arrays of run-id strings, not counts.

`experiments/rankic/artifact_manifest.json` maps every git-tracked text artifact to its original Colab ZIP member and `sha256`; the ZIPs live only in gitignored `.colab-downloads/`.

## Development Commands

### Install

```bash
cd qwen-alpha-starter
python -m pip install -e '.[train]'      # numpy + torch>=2.7.1,<3 + transformers==4.51.3
python -m pip install -e '.[ranking]'    # numpy + scipy>=1.12,<2
```

Editable installs only. Base dep is NumPy; extras are optional — respect that gating in new code.

### Verify

```bash
cd qwen-alpha-starter
python -m unittest discover -s tests -v                      # full suite, 87 methods
python -m unittest discover -s tests -p 'test_ranking_*.py'  # 20 tests, no torch needed
python -m unittest discover -s tests -p 'test_research_*.py' # 39 tests, torch/scipy gated
python -m unittest discover -s tests -p test_data.py -v      # NumPy-only subset
```

From the repo root (after `pip install -e ./qwen-alpha-starter`):

```bash
python -B -m unittest discover -s qwen-alpha-starter/tests
python -B tools/verify_research_results.py
```

### Run a study

```bash
# RankIC validation
python -m qwen_alpha.rankic --config configs/colab_rankic.json --output results/validation run

# Candidate ranking, chained off a parent experiment
python -m qwen_alpha.ranking_study \
  --parent results/validation/experiment.json \
  --manifest results/validation/data_manifest.json \
  --output results/ranking --cache .cache/coinmetrics

# Notebook (regenerate after any package change)
python build_colab.py     # writes ../<repo-root notebook>.json
```

`rankic.py` also has `prepare`, `benchmark`, `freeze`; `ranking_forward.py` has `freeze|run`; research stages take `--spec/--output/--batch-root`.

### Colab / GPU launchers (from repo root)

|Command|Produces|
|---|---|
|`python tools/colab/run_qwen_alpha_quick.py T4`|`rankic-colab-quick-results.zip`|
|`python tools/colab/run_qwen_rankic_residual_colab.py T4`|residual study archive|
|`python tools/colab/run_qwen_rankic_ranking_colab.py [--scale]`|ranking / learning-curve archive|
|`python tools/colab/run_qwen_rankic_forward_colab.py --lock … --extension …`|sealed forward result|
|`python tools/colab/run_qwen_rankic_history_colab.py`|historical-baseline archive|
|`python tools/colab/run_qwen_alpha_research.py serve\|submit\|status\|stop`|spec-driven research batch|
|`python tools/colab/run_market_understanding_colab.py run <batch>`|GPU scale A/B/C packages|

Exit codes `0` success, `1` allocated-but-failed, `69` no allocation for the `run_qwen_alpha_quick.run()` family; the history launcher returns `0/1`, the queue controllers raise. Each launcher installs the relevant extra, runs its own `unittest` filter on the remote box, reflects the result, and downloads into `.colab-downloads/`.

## Code Conventions & Common Patterns

### CLI shape

Every executable module: `def main(): parser = argparse.ArgumentParser(description=__doc__)` plus `if __name__ == "__main__": main()`. No console scripts, no entry points — invoke as `python -m qwen_alpha.<module>`. Multi-phase tools use subparsers with `dest="command", required=True` (`rankic.py`, `ranking_forward.py`). `controls.py` / `benchmark.py` reuse `train.parser()` rather than duplicating flags. Study CLIs take `--parent/--manifest/--output/--cache`; research CLIs take `--spec/--output/--batch-root`. Paths are `type=Path, required=True`.

### Dependency gating

`torch` at module level only in `encoder`, `backbone`, `rankic_models`, `rankic_fit`, `train`, `benchmark`; imported inside functions in `rankic`, `residual_study`, and every `research_*` module. `transformers` only inside `load_qwen` / `tiny_random_qwen`; `scipy` only inside `ranking_models` functions; `peft` only in research scale modules. Adding an import at the wrong level breaks the NumPy-only install and the skip-gated test story.

### Data structures and typing

Frozen dataclasses hold shared state (`MarketData`, `MarketSamples`, `Candidate`, `Fold`, `ObservationWindow`); `frozen=True, slots=True` where hot. There is exactly one mutable `_Inventory`. Builtin generics (`dict[str, np.ndarray]`, `Path | None`) with `from __future__ import annotations` in 33/36 modules — missing only in `reporting.py`, `benchmark.py`, `__init__.py`. No `__all__`; `__init__.py` exports a docstring and `__version__` (currently `0.1.0` while `pyproject.toml` says `0.2.0`).

### Errors and failure recording

No `assert` in the package. Config/shape problems → `ValueError("Use …")`. Budget or CUDA failure → `RuntimeError`. Non-finite loss/predictions → `FloatingPointError`. `BudgetExhausted(RuntimeError)` guards the GPU-hours ledger. Study loops catch per-run exceptions, write `failure.txt` with the traceback, and append `{"event","utc",…}` to `events.jsonl`; incomplete runs end with `SystemExit(1)` after the report is written. Nothing is deleted on failure.

### I/O and artifacts

JSON through `rankic._write_json` (temp file + `Path.replace`, `indent=2`, `ensure_ascii=False`, `allow_nan=False`). CSV through `csv.DictWriter(..., extrasaction="ignore")` with explicit field tuples. JSONL ledgers are append-only with UTC ISO timestamps. Never hand-roll output paths — reuse `_record` / `_digest`. Logging is `print(..., flush=True)` with bracketed prefixes (`[qwen-ranking]`, `[qwen-research]`, `[qwen-centering]`, `[qwen-routing]`); no `logging` module.

### Determinism

`torch.manual_seed(seed)` + `np.random.default_rng(seed)` at fit start; Qwen arms load inside `torch.random.fork_rng(devices=[])`. Ties resolve by `np.lexsort((names, -scores))` — descending score, **ascending name**. Do not add tolerances to rank comparisons; identical represented ratios must produce exact ties. Tests rerun dataset order (`reversed(rows)`) and demand identical outputs.

### Governance: frozen and append-only

- `holdout_lock.json` is created with `open(..., "x")`; `holdout_access.jsonl` records `opened → finished` and a second open raises. Launchers pre-check the ledger and refuse before allocating.
- `experiment.json` in an existing output dir must match by digest, or the run aborts.
- New candidates may only be **appended**; existing `factor_inventory`, `descriptor_fields`, `labels.per_candidate`, `direction` are immutable (enforced by `_check_source`, `_check_expanded_source`, `_check_parent`).
- Never rewrite or "fix" `experiments/rankic/forward-confirmation/{holdout_lock.json,coverage_audit.json,extension.csv,validation/holdout_access.jsonl}` or any `experiments/*/source/` snapshot.
- `experiments/rankic/research/<task>/` is spec-driven: `spec.json` is the frozen input, `receipt.json` binds `spec_sha256`, the batch, exit code, and each returned file's `bytes`+`sha256`. Treat a report whose receipt does not match its files as invalid.

### Reproducibility is load-bearing

`rankic._code_revision()` hashes **every** `qwen_alpha/*.py` (name → sha256, then digest). Any edit changes `experiment_sha256`, invalidates `holdout_lock.json`, and makes `_check_parent` / `freeze` refuse. Do not reformat unrelated modules. `tests/` and `configs/` are not hashed — but `build_colab.py` embeds sources and the notebook re-checks the ZIP sha256; regenerate it after package edits.

### Missing data

No silent imputation or truncation. Mask with `torch.where` (not multiplication: `# NaN * 0 is still NaN`). Delisting returns are never filled. Text batches raise rather than truncate. Comments explain invariants at this bar, not mechanics.

## Important Files

|File|Why it matters|
|---|---|
|`qwen-alpha-starter/qwen_alpha/rankic.py`|**Start here.** `_load_config`, `_read_json/_write_json/_record/_write_csv`, `_digest`, `_code_revision`, `prepare/benchmark/freeze/run`. The shared hub.|
|`qwen-alpha-starter/qwen_alpha/market.py`|Pinned snapshot `_SNAPSHOT = "f1a36afb…"`, 8 `FEATURES`, 6 base `_CANDIDATES`, `prepare_market`, manifest/provenance. Only place with network.|
|`qwen-alpha-starter/qwen_alpha/rankic_data.py`|Folds, maturity purging, train-only normalization.|
|`qwen-alpha-starter/qwen_alpha/reporting.py`|Torch-free statistics: date weights, paired comparisons, block bootstrap, `min_blocks`.|
|`qwen-alpha-starter/qwen_alpha/ranking_forward.py`|Lock freeze + verification + exclusive holdout open.|
|`qwen-alpha-starter/qwen_alpha/ranking_study.py`|Top-3 selection; `rank_order` is the tie-break contract.|
|`qwen-alpha-starter/qwen_alpha/research_market_qwen.py`|Largest research driver: matched numeric/frozen-Qwen market readouts, GPU budget receipts.|
|`qwen-alpha-starter/configs/colab_rankic.json`|The real config: `data/split/encoder/training/inference/qwen/text/seeds/methods`.|
|`qwen-alpha-starter/build_colab.py`|Embeds a deterministic source ZIP into the root notebook; `source_archive()` is imported by launchers — keep its name and signature.|
|`tools/verify_research_results.py`|Independent replay of archived reports; the repo's evidence check.|
|`experiments/rankic/artifact_manifest.json`|Maps every git-tracked text artifact to its original ZIP member + `sha256`.|
|`experiments/rankic/forward-confirmation/validation/report.json`|The spent-holdout numbers and `supports_more_model_compute`.|

### Where changes land

|Change|Touch|Expect|
|---|---|---|
|New price factor|`ranking_catalog.extend_candidates` (append only)|Manifest prefix check must still pass; existing `factor_inventory_sha256` unchanged for old entries.|
|New model arm|`rankic_models` registries (`NUMERIC_MODELS`, `QWEN_MODELS`, …) + `config.methods`|New `runs/<fold>/<model>-<view>-<seed>/` entries; `expected_runs` grows.|
|New CLI stage|`rankic.py` subparsers + `main()`|Keep `description=__doc__`; write through `_write_json`.|
|New statistic|`reporting.py` (stay torch-free)|Add to `report.json` under a named key; no tolerances.|
|New study|New module importing `rankic` + `market`; a `tools/` entry point|`_code_revision()` changes → all locks invalid; register in `artifact_manifest.json`.|

## Runtime/Tooling Preferences

|Item|Value|
|---|---|
|Python|`>=3.10`; observed 3.12.14, 3.13 bytecode present. Code relies on `zip(strict=True)` and `str.removesuffix`.|
|Base deps|`numpy>=1.26,<3`|
|`[train]`|`torch>=2.7.1,<3`, `transformers==4.51.3` (pinned deliberately — Qwen3 API drift)|
|`[ranking]`|`scipy>=1.12,<2`|
|Colab tooling|`google-colab-cli==0.8.0`, `PySocks`, local SOCKS proxy; Windows shells out to `curl.exe` for TLS|
|Line endings|`.gitattributes` sets `* -text`; all tracked files keep original endings because manifest/CSV hashes are byte-based|

- Remote Qwen paths require a pinned 40-char commit SHA (`backbone.qwen_options` enforces it); `train.py` defaults to `local_files_only=True` (`--allow-download` to opt in). `rankic_models` passes `local_files_only=False` but always with the pinned revision from config.
- Do not bump `transformers` or `torch` casually; neither is a free upgrade, and the forward lock pins environment versions.
- Keep launcher edits UTF-8-safe: they set `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8`, redact OAuth tokens (`ya29.`, `1//`) and strip URL queries before logging, and require `QWEN_COLAB_USE_PROXY=1` with a live local proxy.

## Testing & QA

**Framework**: stdlib `unittest` only — no pytest, no conftest, no CI config, no coverage or linter tooling. Files are `tests/test_<module>.py`, flat, no `__init__.py`, each ending in `unittest.main()`. 20 files, 27 `TestCase` classes, 87 test methods.

**Discovery filters select scope, not failures.** `-p 'test_ranking_*.py'` matches exactly `test_ranking_{catalog,forward,models,scale,study}.py` (20 tests) and is what the Colab ranking/forward runners execute. It does **not** match `test_rankic_data.py` / `test_rankic_resume.py` (`rankic` vs `ranking`), `test_market.py`, `test_reporting.py`, `test_residual_study.py`, or `test_torch.py`.

**Optional deps skip, never fail**: `HAS_TORCH`, `HAS_TRANSFORMERS`, `_HAS_SCIPY` gates with messages ending `… UNTESTED` (`"torch not installed: neural properties UNTESTED"`, `"install the ranking extra"`). A skip is reported as untested, not passing — preserve that wording.

**Fixtures** (no network, ever):

- Synthetic price revision rows written **reversed** to prove ordering independence; revision rows (`250→500`) prove as-of freezing.
- `np.random.default_rng(<fixed>)` random walks (e.g. `174`), `torch.manual_seed(11|19|29)`, `torch.set_num_threads(2)` restored via `addCleanup`.
- `SimpleNamespace` stand-ins for `MarketData` / `samples` over tiny integer arrays, with hand-set `label_end` / `label_available` to probe leakage.
- `tempfile.TemporaryDirectory` with `addCleanup` / `addClassCleanup`.
- Two mocks only: `patch("scipy.optimize.minimize", …)` pinning the L-BFGS-B contract (`jac`, ridge `0.005`), and `patch.object(rankic_fit, "build_model", …)` proving resume never rebuilds. Prefer real code on small inputs.

**Tests import private helpers** in 13 of 20 files (`_checked_lock`, `_open_holdout`, `_asof_rankic`, `_recent`, `_daily_features`, `_code_revision`, …). Renaming one of those breaks the suite: update the tests in the same edit.

**Assert what consumers rely on**: `json.dumps(result, allow_nan=False)` round-trips, re-derived `factor_inventory_sha256`, lock rejection on changed input/protocol/code revision, single-open holdout ledger, bit-equal resume (`rtol=0, atol=0`), and invariance properties (permutation, padding, NaN≡0, gradients never reach masked cells).

**Before claiming a change works**: run the filter covering the touched module, e.g. `python -m unittest discover -s tests -p 'test_ranking_models.py' -v`; if a shared helper changed (`rankic`, `market`, `reporting`, `rankic_data`), run the full suite once.

**Recorded evidence** (update only when you actually re-run the job): `qwen-alpha-starter/results/{property-tests.txt,verification.json}` for the v0.1 10-test run, and `experiments/*/*/colab.log` for `Ran N tests … OK` per study.

## Stale artifacts — do not trust as checks

|Artifact|Reality|
|---|---|
|`qwen-alpha-starter/DELIVERY_MANIFEST.json`|Byte-identical to the v0.1 manifest; describes 6 modules / 10 tests. No code reads it.|
|Root notebook (`*.json` from `build_colab.py`)|Regenerated on demand; embedded ZIP hash guards drift. Regenerate after package changes instead of trusting it.|
|`qwen-alpha-starter/configs/prototype.json`|v0.1 parameters; no reader anywhere.|
|`qwen-alpha-starter/protocol/*.json`|Spec-only: `"proposed_not_implemented"` statuses; no loader. Behavior lives in `market.py` / `ranking_catalog.py`.|
|`qwen_alpha/__init__.py` `__version__`|Says `0.1.0`; `pyproject.toml` says `0.2.0`.|
|`experiments/rankic/{quick,numeric}/`|Predate the `source/` + `parent_*` convention; `numeric/remote_failure.txt` is a preserved failed attempt, not the result.|
