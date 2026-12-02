"""Run a sequential research queue in a Colab assignment."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, suppress
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time


MODULES = {
    "prepare": "research_runtime",
    "resume_smoke": "research_runtime",
    "input_dependency": "research_diagnostics",
    "positive_control": "research_diagnostics",
    "readout_curve": "research_readout_curve",
    "descriptor_ablation": "research_rankic",
    "future_rankic": "research_rankic",
    "future_asset_pairs": "research_asset_pairs",
    "h10_dollar_regime": "research_h10",
    "market_rotation": "research_rotation_run",
    "market_rotation_control": "research_rotation_control",
    "market_qwen_readout": "research_market_qwen",
    "compare": "research_candidates",
}
DIAGNOSTICS = {"prepare", "resume_smoke", "input_dependency", "positive_control", "readout_curve"}
TERMINAL = {"complete", "failed", "timed_out", "cancelled", "interrupted", "out_of_budget"}
SHAREABLE = {".json", ".jsonl", ".csv", ".txt", ".md"}
MAX_RESULT_BYTES = 16 * 2**20


def task_id(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", value) is None:
        raise ValueError("Use 1–63 lowercase letters, digits or hyphens for a task or batch ID")
    return value


def read_json(path: Path):
    return json.loads(path.read_bytes())


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            for attempt in range(5):
                try:
                    temporary.replace(path)
                    break
                except PermissionError as error:
                    if os.name != "nt" or error.winerror not in (5, 32) or attempt == 4:
                        raise
                    time.sleep(0.025 * 2**attempt)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value) -> None:
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@contextmanager
def exclusive(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validate(spec: dict) -> str:
    name = task_id(spec["task_id"])
    if spec["stage"] not in MODULES or spec["device"] not in {"cpu", "cuda"}:
        raise ValueError("Unknown research stage or device")
    if type(spec["timeout_seconds"]) is not int or spec["timeout_seconds"] < 1:
        raise ValueError("Use a positive integer timeout in seconds")
    if spec["stage"] == "compare" and spec["device"] != "cpu":
        raise ValueError("The candidate comparison uses CPU")
    if spec["stage"] == "future_asset_pairs" and spec["device"] != "cpu":
        raise ValueError("The asset-pair study uses CPU")
    if spec["stage"] == "h10_dollar_regime" and spec["device"] != "cpu":
        raise ValueError("The H.10 study uses CPU")
    if spec["stage"] in {"market_rotation", "market_rotation_control"} and spec["device"] != "cpu":
        raise ValueError("The market rotation study uses CPU")
    if source := spec.get("resume_from"):
        if task_id(source) == name or spec["stage"] not in {"positive_control", "readout_curve", "descriptor_ablation", "future_rankic", "market_qwen_readout"}:
            raise ValueError("Use a different interrupted training task as a resume source")
    return name


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    with suppress(ProcessLookupError):
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _restore_runs(root: Path, spec: dict, output: Path, states: dict) -> None:
    previous = task_id(spec["resume_from"])
    status = states.get(previous, {}).get("status")
    if status not in {"timed_out", "interrupted", "failed", "cancelled"}:
        raise ValueError("The resume source must be a terminated training task in the same session")
    ignored = {"task_id", "timeout_seconds", "resume_from"}
    frozen = read_json(root / "queue" / f"{previous}.json")
    if {k: v for k, v in frozen.items() if k not in ignored} != {k: v for k, v in spec.items() if k not in ignored}:
        raise ValueError("The resumed task must preserve the original experiment specification")
    runs = root / "results" / previous / "runs"
    checkpoints = list(runs.rglob("resume.pt"))
    if not checkpoints:
        raise ValueError("The terminated task produced no resumable checkpoint")
    for path in checkpoints:
        target = output / "runs" / path.relative_to(runs)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.hardlink_to(path)
        weights = path.with_name("trainable.pt")
        if weights.is_file():
            target.with_name(weights.name).hardlink_to(weights)


def _publish_results(root: Path, output: Path, log: Path) -> dict:
    checkpoints = [{"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                    "sha256": hash_file(path), "storage": "session_disk"}
                   for path in sorted(output.rglob("*.pt")) if path.is_file()]
    atomic_json(output / "checkpoint_manifest.json", checkpoints)
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 64 * 1024))
        tail = stream.read().decode("utf-8", errors="replace")
    tail = re.sub(r"(https?://[^\s\"'<>?]+)\?[^\s\"'<>]+", r"\1?[redacted]", tail)
    tail = re.sub(r"\b(?:hf_|ya29\.)[A-Za-z0-9_.-]{16,}", "[redacted]", tail)
    atomic_bytes(output / "task_log.txt", tail.encode())
    files = []
    size = 0
    for path in sorted(output.iterdir()):
        if path.is_file() and path.suffix in SHAREABLE:
            size += path.stat().st_size
            if size > MAX_RESULT_BYTES:
                raise ValueError("Text result exceeds the inline transfer budget")
            files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": hash_file(path)})
    return {"files": files, "checkpoint_count": len(checkpoints)}


def serve(root: Path, *, deadline: float, diagnostic_deadline: float, idle_seconds: int) -> None:
    with exclusive(root / "worker.lock"):
        _serve(root, deadline, diagnostic_deadline, idle_seconds)


def _serve(root: Path, deadline: float, diagnostic_deadline: float, idle_seconds: int) -> None:
    inbox = root / "queue"
    status_path = root / "status.json"
    receipts = root / "receipts"
    inbox.mkdir(parents=True, exist_ok=True)
    receipts.mkdir(exist_ok=True)
    states = {}
    for receipt in sorted(receipts.glob("*.json")):
        state = read_json(receipt)
        if state["status"] == "running":
            receipt_id = receipt.stem
            state.update(status="interrupted", reason="Worker restarted during a task", finished=time.time())
            log = root / "logs" / f"{receipt_id}.log"
            if log.is_file():
                state.update(_publish_results(root, root / "results" / receipt_id, log))
            atomic_json(receipt, state)
        states[receipt.stem] = state

    def update(worker_status: str, current: str | None = None) -> None:
        atomic_json(status_path, {"status": worker_status, "current": current, "heartbeat": time.time(),
                                  "deadline": deadline, "tasks": states})

    def stopped() -> bool:
        return (root / "stop.json").exists()

    env = {**os.environ, "HF_HOME": str(root / "cache/huggingface"), "PYTHONUNBUFFERED": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2"}
    idle_start = time.monotonic()
    while time.time() < deadline and not stopped():
        pending = []
        for path in inbox.glob("*.json"):
            if path.stem in states:
                continue
            try:
                spec = read_json(path)
            except (OSError, ValueError):
                # A Jupyter Contents upload can still be finishing its write.
                continue
            name = validate(spec)
            if name != path.stem:
                raise ValueError("Queue filename and task ID disagree")
            pending.append((path.stat().st_mtime_ns, path, spec))
        if not pending:
            if time.monotonic() - idle_start >= idle_seconds:
                update("idle_timeout")
                return
            update("idle")
            time.sleep(4)
            continue

        _, path, spec = min(pending)
        name = spec["task_id"]
        stage = spec["stage"]
        expires = min(deadline, time.time() + spec["timeout_seconds"])
        if stage in DIAGNOSTICS:
            expires = min(expires, diagnostic_deadline)
        receipt = receipts / path.name
        state = {"stage": stage, "spec_sha256": hash_file(path), "started": time.time(), "status": "running"}
        states[name] = state
        if time.time() >= expires:
            state.update(status="out_of_budget", finished=time.time())
            atomic_json(receipt, state)
            update("idle")
            continue

        result = root / "results" / name
        result.mkdir(parents=True, exist_ok=True)
        atomic_bytes(result / "spec.json", path.read_bytes())
        if spec.get("resume_from"):
            try:
                _restore_runs(root, spec, result, states)
            except (OSError, ValueError) as error:
                state.update(status="failed", reason=str(error), finished=time.time())
                state.update(files=[{"name": "spec.json", "bytes": path.stat().st_size,
                                     "sha256": state["spec_sha256"]}], checkpoint_count=0)
                atomic_json(receipt, state)
                update("idle")
                continue
        log = root / "logs" / f"{name}.log"
        log.parent.mkdir(exist_ok=True)
        atomic_json(receipt, state)
        update("running", name)
        args = [sys.executable, "-B", "-m", f"qwen_alpha.{MODULES[stage]}", "--spec", str(path),
                "--output", str(result), "--batch-root", str(root)]
        task_env = {**env, "HF_HUB_OFFLINE": "0" if stage == "prepare" else "1",
                    "QWEN_TASK_DEADLINE": str(expires)}
        with log.open("wb") as stream:
            process = subprocess.Popen(args, cwd=root / "project", env=task_env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            reason = None
            try:
                while process.poll() is None:
                    if time.time() >= expires or stopped():
                        reason = "cancelled" if stopped() else "timed_out"
                        break
                    update("running", name)
                    time.sleep(min(4, max(0, expires - time.time())))
            finally:
                _stop_process(process)
        try:
            report = read_json(result / "report.json") if (result / "report.json").is_file() else {}
            state.update(_publish_results(root, result, log))
            state["status"] = reason or ("complete" if process.returncode == 0 and report.get("status") == "complete" else "failed")
        except (OSError, ValueError) as error:
            state.update(status="failed", reason=f"Result publication: {error}")
        state.update(exit_code=process.returncode, finished=time.time())
        atomic_json(receipt, state)
        update("idle")
        idle_start = time.monotonic()
    update("stopped" if stopped() else "budget_exhausted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--diagnostic-deadline", type=float, required=True)
    parser.add_argument("--idle-seconds", type=int, default=600)
    args = parser.parse_args()
    serve(args.root, deadline=args.deadline, diagnostic_deadline=args.diagnostic_deadline, idle_seconds=args.idle_seconds)


if __name__ == "__main__":
    main()
