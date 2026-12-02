"""Execute market-understanding GPU scale arms sequentially inside a Colab VM."""
from __future__ import annotations

import argparse
from contextlib import suppress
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
from zipfile import ZIP_DEFLATED, ZipFile


ARM_TIMEOUTS = {
    "a": {"prepare": 900, "preflight": 1200, "formal": 4500},
    "b": {"prepare": 900, "preflight": 1200, "formal": 4500},
    "c": {"prepare": 1200, "preflight": 1800, "formal": 9000},
}


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            tmp.replace(path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def atomic_json(path: Path, value) -> None:
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def redact_log(path: Path) -> bytes:
    if not path.is_file():
        return b""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 128 * 1024))
        tail = stream.read().decode("utf-8", errors="replace")
    tail = re.sub(r"(https?://[^\s\"'<>?]+)\?[^\s\"'<>]+", r"\1?[redacted]", tail)
    tail = re.sub(r"\b(?:hf_|ya29\.)[A-Za-z0-9_.-]{16,}", "[redacted]", tail)
    return tail.encode("utf-8")


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def package_zip(outbox: Path, name: str, root: Path, items: list[tuple[Path, str]], log_path: Path | None = None) -> dict:
    target = outbox / f"{name}.zip"
    outbox.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=outbox, suffix=".zip", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for src, arcname in items:
                if src.is_file():
                    archive.write(src, arcname)
            if log_path is not None and log_path.is_file():
                archive.writestr(f"logs/{log_path.name}", redact_log(log_path))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return {"name": target.name, "bytes": target.stat().st_size, "sha256": hash_file(target)}


def collect_tree(folder: Path, prefix: str, *, exclude_names: set[str] = frozenset()) -> list[tuple[Path, str]]:
    if not folder.is_dir():
        return []
    entries = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name not in exclude_names:
            entries.append((path, f"{prefix}/{path.relative_to(folder).as_posix()}"))
    return entries


def write_checkpoint_manifest(folder: Path, durable_sub: Path) -> Path | None:
    if not folder.is_dir():
        return None
    pts = [
        {"path": p.relative_to(durable_sub).as_posix(), "bytes": p.stat().st_size,
         "sha256": hash_file(p), "storage": "durable_archive"}
        for p in sorted(folder.rglob("*.pt")) if p.is_file()
    ]
    manifest = folder / "checkpoint_manifest.json"
    atomic_json(manifest, pts)
    return manifest


def serve(root: Path, deadline: float, arms: list[str], project_seconds: int) -> None:
    repo = root / "repo"
    starter = repo / "qwen-alpha-starter"
    durable = root / "durable"
    durable_sub = durable / "qwen-alpha-market-understanding"
    durable.mkdir(parents=True, exist_ok=True)
    outbox = root / "outbox"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = root / "status.json"

    steps: dict[str, dict] = {}
    packages: list[dict] = []
    allowed_ckpt_files = {
        "frozen_spec.json", "report.json", "experiment.json", "coverage_audit.json",
        "data_manifest.json", "resume.pt", "layer_probes.json", "trainable.pt",
    }

    def upsert_package(entry: dict) -> None:
        packages[:] = [p for p in packages if p["name"] != entry["name"]] + [entry]

    def stopped() -> bool:
        return (root / "stop.json").exists()

    def mem_available_mib() -> int | None:
        meminfo = Path("/proc/meminfo")
        if not meminfo.is_file():
            return None
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) // 1024
        return None

    def publish(worker_status: str, current: str | None = None) -> None:
        ledger_file = durable_sub / "gpu_budget.json"
        budget = json.loads(ledger_file.read_bytes()) if ledger_file.is_file() else None
        atomic_json(status_path, {
            "status": worker_status,
            "current": current,
            "heartbeat": time.time(),
            "deadline": deadline,
            "mem_available_mib": mem_available_mib(),
            "steps": steps,
            "packages": packages,
            "gpu_budget": budget,
        })

    def run_cmd(step_name: str, cmd: list[str], timeout_s: int) -> bool:
        remaining = int(deadline - time.time()) - 10
        if remaining < 20 or stopped():
            steps[step_name] = {"status": "skipped_budget_or_stopped", "started": time.time(), "finished": time.time()}
            publish("running", step_name)
            return False
        limit = min(timeout_s, remaining)
        if "--seconds" in cmd:
            idx = cmd.index("--seconds") + 1
            cmd = [*cmd[:idx], str(limit), *cmd[idx + 1:]]
        log_path = logs / f"{step_name.replace(':', '-')}.log"
        steps[step_name] = {"status": "running", "started": time.time()}
        publish("running", step_name)
        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "USE_TORCH": "1",
            "TRANSFORMERS_NO_TF": "1",
            "TRANSFORMERS_NO_FLAX": "1",
            "MALLOC_ARENA_MAX": "2",
        }
        reason = None
        last_ckpt_sync = 0.0
        last_completed_runs: list[str] = []
        is_formal = step_name.endswith(":formal")
        arm_tag = step_name.split(":", 1)[0] if is_formal else ""
        fm_watch_dir = durable_sub / "results" / f"market-qwen-scale-{arm_tag}-01" if is_formal else None
        with log_path.open("wb") as stream:
            proc = subprocess.Popen(cmd, cwd=starter, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                expires = time.time() + limit + 15
                while proc.poll() is None:
                    if stopped() or time.time() >= expires or time.time() >= deadline - 5:
                        reason = "cancelled" if stopped() else "timed_out"
                        break
                    # Sync intermediate checkpoints only on fold boundary changes to conserve local bandwidth.
                    if is_formal and fm_watch_dir is not None and time.time() - last_ckpt_sync >= 30:
                        last_ckpt_sync = time.time()
                        rep_file = fm_watch_dir / "report.json"
                        if rep_file.is_file():
                            with suppress(Exception):
                                done_runs = list(json.loads(rep_file.read_bytes()).get("completed_runs", []))
                                if done_runs and done_runs != last_completed_runs:
                                    last_completed_runs = done_runs
                                    sync_items = [
                                        (p, f"results/{fm_watch_dir.name}/{p.relative_to(fm_watch_dir).as_posix()}")
                                        for p in sorted(fm_watch_dir.rglob("*"))
                                        if p.is_file() and p.name in allowed_ckpt_files
                                    ]
                                    if (durable_sub / "gpu_budget.json").is_file():
                                        sync_items.append((durable_sub / "gpu_budget.json", "gpu_budget.json"))
                                    upsert_package(package_zip(outbox, f"{arm_tag}-checkpoint", root, sync_items, log_path))
                    publish("running", step_name)
                    time.sleep(5)
            finally:
                stop_process(proc)
        ok = reason is None and proc.returncode == 0
        steps[step_name].update(
            status=reason or ("complete" if ok else "failed"),
            exit_code=proc.returncode,
            finished=time.time(),
        )
        publish("running", step_name)
        return ok

    gpu_runner = str(repo / "tools" / "run_market_qwen_gpu.py")
    comparer = str(repo / "tools" / "compare_market_qwen_scale.py")
    spec_for = lambda arm: str(repo / "experiments" / "market-understanding" / "specs" / f"market-qwen-scale-{arm}-01.json")

    # 1. Run all prepare steps up front so dependencies (including peft==0.15.2) and snapshots are frozen before encoding.
    prep_order = ([a for a in ("b", "a", "c") if a in arms] + [a for a in arms if a not in {"a", "b", "c"}])
    for arm in prep_order:
        if stopped():
            break
        sec = ARM_TIMEOUTS[arm]["prepare"]
        cmd = [sys.executable, "-B", gpu_runner, "prepare", "--spec", spec_for(arm),
               "--durable-root", str(durable), "--seconds", str(sec), "--project-seconds", str(project_seconds)]
        run_cmd(f"{arm}:prepare", cmd, sec)
    prep_items = collect_tree(durable_sub / "prepared", "prepared")
    if (durable_sub / "gpu_budget.json").is_file():
        prep_items.append((durable_sub / "gpu_budget.json", "gpu_budget.json"))
    for p in sorted(logs.glob("*-prepare.log")):
        prep_items.append((p, f"logs/{p.name}"))
    upsert_package(package_zip(outbox, "prepared", root, prep_items))
    publish("running", "prepared")

    # 2. Run preflight -> formal per arm in requested order, shipping results immediately after each stage.
    completed_formal: list[str] = []
    for arm in arms:
        if stopped():
            break
        if steps.get(f"{arm}:prepare", {}).get("status") != "complete":
            steps[f"{arm}:preflight"] = {"status": "skipped_prepare_failed"}
            continue
        pre_dir = durable_sub / "results" / f"market-qwen-scale-{arm}-01-preflight"
        if (pre_dir / "report.json").is_file() and json.loads((pre_dir / "report.json").read_bytes()).get("status") == "preflight_complete":
            now_ts = time.time()
            steps[f"{arm}:preflight"] = {"status": "seeded_complete", "started": now_ts, "finished": now_ts, "exit_code": 0}
            pre_ok = True
            publish("running", f"{arm}:preflight")
        else:
            pre_sec = ARM_TIMEOUTS[arm]["preflight"]
            pre_cmd = [sys.executable, "-B", gpu_runner, "preflight", "--spec", spec_for(arm),
                       "--durable-root", str(durable), "--seconds", str(pre_sec), "--project-seconds", str(project_seconds)]
            pre_ok = run_cmd(f"{arm}:preflight", pre_cmd, pre_sec)
            write_checkpoint_manifest(pre_dir, durable_sub)
            pre_items = collect_tree(pre_dir, f"results/{pre_dir.name}", exclude_names={"resume.pt"})
            if (durable_sub / "gpu_budget.json").is_file():
                pre_items.append((durable_sub / "gpu_budget.json", "gpu_budget.json"))
            upsert_package(package_zip(outbox, f"{arm}-preflight", root, pre_items, logs / f"{arm}-preflight.log"))
            publish("running", f"{arm}:preflight")
        if not pre_ok:
            continue

        fm_sec = ARM_TIMEOUTS[arm]["formal"]
        fm_cmd = [sys.executable, "-B", gpu_runner, "formal", "--spec", spec_for(arm),
                  "--durable-root", str(durable), "--seconds", str(fm_sec), "--project-seconds", str(project_seconds)]
        fm_ok = run_cmd(f"{arm}:formal", fm_cmd, fm_sec)
        fm_dir = durable_sub / "results" / f"market-qwen-scale-{arm}-01"
        write_checkpoint_manifest(fm_dir, durable_sub)
        exclude = {"resume.pt"} if fm_ok else set()
        fm_items = collect_tree(fm_dir, f"results/{fm_dir.name}", exclude_names=exclude)
        if (durable_sub / "gpu_budget.json").is_file():
            fm_items.append((durable_sub / "gpu_budget.json", "gpu_budget.json"))
        upsert_package(package_zip(outbox, f"{arm}-formal", root, fm_items, logs / f"{arm}-formal.log"))
        publish("running", f"{arm}:formal")
        if fm_ok:
            completed_formal.append(arm)
            if len(completed_formal) >= 2:
                tag = "".join(completed_formal)
                cmp_out = durable_sub / f"scale-comparison-{tag}.json"
                cmp_cmd = [sys.executable, "-B", comparer, "--results", str(durable_sub / "results"),
                           "--output", str(cmp_out), "--arms", *completed_formal]
                if run_cmd(f"compare:{tag}", cmp_cmd, 300):
                    cmp_items = [(cmp_out, cmp_out.name)]
                    if completed_formal == list(arms):
                        final_cmp = durable_sub / "scale-comparison.json"
                        atomic_bytes(final_cmp, cmp_out.read_bytes())
                        cmp_items.append((final_cmp, final_cmp.name))
                    if (durable_sub / "gpu_budget.json").is_file():
                        cmp_items.append((durable_sub / "gpu_budget.json", "gpu_budget.json"))
                    upsert_package(package_zip(outbox, f"compare-{tag}", root, cmp_items, logs / f"compare-{tag}.log"))
                    publish("running", f"compare:{tag}")

    publish("stopped" if stopped() else "complete", None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--project-seconds", type=int, default=6 * 3600)
    parser.add_argument("--arms", nargs="+", choices=("a", "b", "c"), default=["a", "b", "c"])
    args = parser.parse_args()
    serve(args.root, args.deadline, list(args.arms), args.project_seconds)


if __name__ == "__main__":
    main()
