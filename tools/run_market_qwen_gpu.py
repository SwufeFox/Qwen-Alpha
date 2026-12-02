"""Prepare, verify, and run a pinned market Qwen arm on an authorized GPU node."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "experiments" / "market-understanding"
sys.path.insert(0, str(REPO / "qwen-alpha-starter"))

from qwen_alpha.rankic import _code_revision, _digest, _read_json, _write_json
from qwen_alpha.research_market_qwen import _validate_spec


@contextmanager
def _exclusive(path: Path):
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"A market Qwen controller is already active for {path}") from e
        yield


def _lease(ledger, path: Path, command, *, deadline_seconds: int, mode: str, task: str, env: dict, worker_lock) -> None:
    attempts = ledger["attempts"]
    consumed = sum(item["charged_seconds"] for item in attempts)
    allowance = min(deadline_seconds, ledger["additional_limit_seconds"] - consumed)
    if allowance < 15:
        raise RuntimeError("Insufficient remaining GPU allocation budget")
    started = time.time()
    attempt = {"id": uuid4().hex, "task": task, "mode": mode, "started_unix": started,
               "charged_seconds": allowance, "status": "reserved"}
    attempts.append(attempt)
    _write_json(path, ledger)
    process = None
    exit_code = None
    try:
        process = subprocess.Popen(
            command, start_new_session=True, pass_fds=(worker_lock.fileno(),),
            env={**env, "QWEN_TASK_DEADLINE": str(started + allowance - 4),
                 "QWEN_GPU_BUDGET_RECEIPT": f"{path}#{attempt['id']}"},
        )
        exit_code = process.wait(timeout=max(1, started + allowance - 3 - time.time()))
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        actual = math.ceil(max(0.0, time.time() - started))
        attempt.update(charged_seconds=actual, finished_unix=time.time(),
                       status="complete" if exit_code == 0 else "failed_or_interrupted", exit_code=exit_code)
        _write_json(path, ledger)
    if exit_code != 0:
        raise RuntimeError(f"Market Qwen {mode} exited with status {exit_code}")


def _check_preflight(root: Path, task: str, frozen_spec: dict, preflight_spec: dict, gpu: str, py: str) -> None:
    folder = root / "results" / f"{task}-preflight"
    if not (folder / "report.json").is_file():
        raise ValueError("Run this exact arm's real GPU preflight first")
    report = _read_json(folder / "report.json")
    recipe = _read_json(folder / "experiment.json")
    if (report["status"] != "preflight_complete" or report["config"] != preflight_spec
            or recipe["code_sha256"] != _code_revision() or report["environment"]["gpu"] != gpu
            or report["environment"]["torch"] != py):
        raise ValueError("Preflight does not match the pinned spec, current source, and GPU backend")
    if sorted(report["expected_runs"]) != sorted(report["completed_runs"]):
        raise ValueError("Preflight did not complete both folds")
    estimated = 0.0
    coverage = _read_json(folder / "coverage_audit.json")["folds"]
    for run_id, details in report["runs"].items():
        fold, _ = run_id.split("/", 1)
        step = details["first_step_seconds"]
        short_panels = len(coverage[fold]["evaluation_dates"][:preflight_spec["max_eval_dates"]])
        full_panels = len(coverage[fold]["evaluation_dates"])
        eval_estimate = details["evaluation_seconds"] * full_panels / short_panels
        # Diagnostics use uncached prompt forwards, plus the training split.
        if frozen_spec["layer_probes"]:
            eval_estimate += 3 * eval_estimate * (1 + len(coverage[fold][frozen_spec["train_date_split"]]) / full_panels)
        estimated += frozen_spec["training"]["updates"] * step + eval_estimate
    if estimated > frozen_spec["timeout_seconds"]:
        raise RuntimeError(f"Preflight forecasts {estimated:.0f}s against the frozen {frozen_spec['timeout_seconds']}s task cap")


def run(args) -> None:
    spec = _read_json(args.spec)
    _validate_spec(spec)
    if spec["device"] != "cuda" or spec.get("requires_durable_lease") is not True:
        raise ValueError("Use a frozen GPU scale-arm specification")
    if spec.get("parked_until_abc"):
        raise ValueError("Arm D requires a new frozen decision after A, B, and C")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one authorized CUDA GPU for this run")
    root = args.durable_root.resolve()
    if not root.is_dir():
        raise ValueError("Provide an existing writable persistent volume root")
    root = root / "qwen-alpha-market-understanding"
    root.mkdir(exist_ok=True)
    task = spec["task_id"]
    parent = STUDY / spec["parent"]
    if _digest(_read_json(parent / "experiment.json")) != spec["parent_experiment_sha256"]:
        raise ValueError("The tracked parent recipe differs from the scale specification")

    preflight = deepcopy(spec)
    preflight.update(task_id=task + "-preflight", preflight=True, layer_probes=False,
                     max_eval_dates=spec["preflight_max_eval_dates"])
    preflight["training"].update(updates=spec["preflight_updates"], warmup_steps=2)
    with _exclusive(root / "controller.lock"), (root / "gpu-worker.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = root / "gpu_budget.json"
        historical = _read_json(REPO / "experiments" / "rankic" / "research" / "research_state.json")["budget"]
        limit = min(6 * 3600, historical["gpu_total_limit_seconds"] - historical["charged_seconds"], args.project_seconds)
        ledger = (_read_json(ledger_path) if ledger_path.is_file()
                  else {"additional_limit_seconds": limit, "prior_gpu_seconds": historical["charged_seconds"], "attempts": []})
        ledger["additional_limit_seconds"] = min(limit, ledger["additional_limit_seconds"])
        env = {**os.environ, "PYTHONPATH": str(REPO / "qwen-alpha-starter") + os.pathsep + os.environ.get("PYTHONPATH", ""),
               "HF_HOME": str(root / "huggingface"), "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        if args.mode == "prepare":
            prep = {"stage": "prepare", "device": "cuda", "prepare_lora": "lora" in spec, "persistent_cache": True,
                    "base_config": {"qwen": {"model": spec["model"], "revision": spec["revision"]}}}
            output = root / "prepared" / _digest(prep)
            output.mkdir(parents=True, exist_ok=True)
            if (output / "report.json").is_file() and (output / "spec.json").is_file():
                if _read_json(output / "spec.json") == prep and _read_json(output / "report.json")["status"] == "complete":
                    return
            prep_path = output / "spec.json"
            _write_json(prep_path, prep)
            env["HF_HUB_OFFLINE"] = "0"
            command = [sys.executable, "-B", "-m", "qwen_alpha.research_runtime", "--spec", str(prep_path),
                       "--output", str(output), "--batch-root", str(root)]
        else:
            if args.mode == "formal":
                _check_preflight(root, task, spec, preflight, torch.cuda.get_device_name(), str(torch.__version__))
            chosen = spec if args.mode == "formal" else preflight
            output = root / "results" / chosen["task_id"]
            output.mkdir(parents=True, exist_ok=True)
            if (output / "report.json").is_file():
                status = _read_json(output / "report.json")["status"]
                if status in {"complete", "preflight_complete"}:
                    raise ValueError(f"This immutable result is already {status}")
            frozen = output / "frozen_spec.json"
            if frozen.is_file() and _read_json(frozen) != chosen:
                raise ValueError("The output already contains a different frozen experiment")
            _write_json(frozen, chosen)
            command = [sys.executable, "-B", "-m", "qwen_alpha.research_market_qwen", "--spec", str(frozen),
                       "--output", str(output), "--batch-root", str(root), "--parent-dir", str(parent),
                       "--state-root", str(output / "runs"), "--token-cache", str(root / "market-tokens")]
        _lease(ledger, ledger_path, command, deadline_seconds=min(args.seconds, spec["timeout_seconds"]),
               mode=args.mode, task=task, env=env, worker_lock=worker_lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "formal"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--durable-root", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--project-seconds", type=int, default=6 * 3600)
    args = parser.parse_args()
    if args.seconds < 15 or args.project_seconds < 15:
        parser.error("Use a positive allocation of at least 15 seconds")
    run(args)
