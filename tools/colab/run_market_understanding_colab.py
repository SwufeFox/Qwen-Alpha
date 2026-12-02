"""Allocate one Colab GPU and run the frozen market-understanding Qwen scale arms."""
from __future__ import annotations

import argparse
from contextlib import suppress
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import UUID, uuid4
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

from research_worker import atomic_bytes, atomic_json, exclusive, read_json, task_id
from run_qwen_alpha_research import LOCAL as RUNTIME_LOCAL, TOTAL_SECONDS, DIAGNOSTIC_SECONDS, _Files, _budget, _connection


ROOT = Path(__file__).resolve().parents[2]
SCALE_LOCAL = ROOT / ".colab-downloads" / "market-understanding-colab"


def _print(msg: str) -> None:
    print(f"[qwen-scale] {msg}", flush=True)


def _build_bundle(local: Path) -> bytes:
    bundle_path = local / "bundle.zip"
    if bundle_path.is_file():
        return bundle_path.read_bytes()
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from build_colab import source_archive

    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("starter.zip", source_archive())
        zf.write(Path(__file__).with_name("scale_worker.py"), "scale_worker.py")
        include = [
            ROOT / "tools" / "run_market_qwen_gpu.py",
            ROOT / "tools" / "compare_market_qwen_scale.py",
            ROOT / "experiments" / "rankic" / "research" / "research_state.json",
        ]
        include.extend(sorted((ROOT / "experiments" / "market-understanding" / "specs").glob("market-qwen-scale-*.json")))
        rebuild = ROOT / "experiments" / "market-understanding" / "market-rotation-rebuild-01"
        include.extend(p for p in sorted(rebuild.rglob("*")) if p.is_file())
        for path in include:
            info = ZipInfo("repo/" + path.relative_to(ROOT).as_posix())
            info.compress_type = ZIP_DEFLATED
            zf.writestr(info, path.read_bytes())
    data = buf.getvalue()
    atomic_bytes(bundle_path, data)
    return data


def _bootstrap(files: _Files, session_name: str, entry: dict, bundle: bytes, arms: list[str],
               project_seconds: int, seed_budget: bytes | None = None,
               seed_durable_zip: bytes | None = None) -> None:
    from run_qwen_alpha_quick import safe

    files.mkdir("content/qwen-alpha-research")
    files.mkdir(files.prefix)
    files.immutable("bundle.zip", bundle)
    if seed_durable_zip is not None:
        files.immutable("seed_durable.zip", seed_durable_zip)
    if seed_budget is not None:
        files.mkdir(f"{files.prefix}/durable")
        files.mkdir(f"{files.prefix}/durable/qwen-alpha-market-understanding")
        files.immutable("durable/qwen-alpha-market-understanding/gpu_budget.json", seed_budget)
    arms_repr = repr(list(arms))
    seed_sha = sha256(seed_durable_zip).hexdigest() if seed_durable_zip is not None else None
    script = f'''from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

root = Path('/{files.prefix}')
archive = root / 'bundle.zip'
if sha256(archive.read_bytes()).hexdigest() != {sha256(bundle).hexdigest()!r}:
    raise ValueError('Bundle checksum mismatch on remote worker')
if not (root / 'status.json').exists():
    with ZipFile(archive) as zf:
        zf.extractall(root)
    seed_sha = {seed_sha!r}
    if seed_sha is not None:
        seed_archive = root / 'seed_durable.zip'
        if sha256(seed_archive.read_bytes()).hexdigest() != seed_sha:
            raise ValueError('Seed durable archive checksum mismatch')
        durable_target = root / 'durable' / 'qwen-alpha-market-understanding'
        durable_target.mkdir(parents=True, exist_ok=True)
        with ZipFile(seed_archive) as zf:
            zf.extractall(durable_target)
    starter_dir = root / 'repo' / 'qwen-alpha-starter'
    starter_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(root / 'starter.zip') as zf:
        zf.extractall(starter_dir)
    cmd = [sys.executable, '-B', str(root / 'scale_worker.py'), '--root', str(root),
           '--deadline', {str(entry['deadline'])!r}, '--project-seconds', {str(project_seconds)!r},
           '--arms', *{arms_repr}]
    with (root / 'worker.log').open('ab') as log:
        subprocess.Popen(cmd, cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True)
'''
    with TemporaryDirectory(prefix="qwen-scale-") as tmp:
        path = Path(tmp) / "bootstrap.py"
        path.write_text(script, encoding="utf-8")
        launcher = Path(__file__).with_name("run_qwen_alpha_quick.py")
        args = [sys.executable, "-B", str(launcher), "--cli", "exec", "-s", session_name, "-f", str(path), "--timeout", "30"]
        try:
            child = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace", timeout=75)
            returned = child.returncode == 0
            if not returned:
                _print(f"Bootstrap CLI exit {child.returncode}; checking heartbeat")
        except subprocess.TimeoutExpired:
            returned = False
            _print("Bootstrap CLI timed out; checking heartbeat")
        for _ in range(6):
            if files.get("status.json") is not None:
                return
            time.sleep(2)
        diag = "" if returned or "child" not in locals() else safe((child.stdout + child.stderr).strip().splitlines()[-1:][0]) if (child.stdout + child.stderr).strip() else ""
        raise RuntimeError("Scale worker did not publish a heartbeat" + (f": {diag}" if diag else ""))


def _sync(files: _Files, local: Path, seen_steps: dict[str, str], *, sync_checkpoints: bool = False) -> bool:
    raw = files.get("status.json")
    if raw is None:
        raise RuntimeError("Remote scale worker has not published status.json")
    status = json.loads(raw)
    atomic_bytes(local / "status.json", raw)
    for step, info in status.get("steps", {}).items():
        st = info.get("status")
        if seen_steps.get(step) != st:
            seen_steps[step] = st
            elapsed = ""
            if "started" in info and "finished" in info:
                elapsed = f" ({info['finished'] - info['started']:.1f}s)"
            mem_note = f" [MemAvailable={status.get('mem_available_mib')} MiB]" if status.get("mem_available_mib") is not None else ""
            _print(f"Step {step} -> {st}{elapsed}{mem_note}")
    pkg_dir = local / "packages"
    pkg_dir.mkdir(exist_ok=True)
    for pkg in status.get("packages", []):
        if pkg["name"].endswith("-checkpoint.zip") and not sync_checkpoints:
            continue
        dest = pkg_dir / pkg["name"]
        if dest.is_file() and dest.stat().st_size == pkg["bytes"] and sha256(dest.read_bytes()).hexdigest() == pkg["sha256"]:
            continue
        blob = files.get(f"outbox/{pkg['name']}")
        if blob is None or len(blob) != pkg["bytes"] or sha256(blob).hexdigest() != pkg["sha256"]:
            raise RuntimeError(f"Package download checksum mismatch for {pkg['name']}")
        atomic_bytes(dest, blob)
        extract_root = local / "durable" / "qwen-alpha-market-understanding"
        extract_root.mkdir(parents=True, exist_ok=True)
        with ZipFile(BytesIO(blob)) as zf:
            zf.extractall(extract_root)
        _print(f"Collected and verified {pkg['name']} ({pkg['bytes']:,} bytes)")
    if status["status"] != "running":
        wlog = files.get("worker.log")
        if wlog is not None:
            atomic_bytes(local / "worker.log", wlog)
        return False
    if time.time() - status["heartbeat"] > 120:
        raise RuntimeError("Remote scale worker heartbeat is stale")
    if (local / "stop.json").exists():
        files.immutable("stop.json", b"{}\n")
    return True


def run_batch(args) -> None:
    from colab_cli.client import Accelerator, Assignment, Variant
    from colab_cli.state import SessionState
    from requests.exceptions import RequestException
    from run_qwen_alpha_quick import brief, release

    local = SCALE_LOCAL / args.batch
    local.mkdir(parents=True, exist_ok=True)
    # Mirror controller.json in RUNTIME_LOCAL so global GPU budget accounting stays unified.
    runtime_dir = RUNTIME_LOCAL / args.batch
    runtime_dir.mkdir(parents=True, exist_ok=True)
    ctrl_path = runtime_dir / "controller.json"
    bundle = _build_bundle(local)

    transport, state, client = _connection()
    with transport:
        accelerator = Accelerator(args.accelerator)
        variant = Variant.GPU
        active = client.list_assignments()
        if ctrl_path.is_file():
            entry = read_json(ctrl_path)
            if entry["accelerator"] != accelerator.value or entry.get("released"):
                raise ValueError("Use a new batch ID for a new GPU assignment")
        else:
            charged, diagnostics = _budget()
            allowed = min(args.seconds, TOTAL_SECONDS - charged, args.project_seconds)
            if allowed < 60:
                raise RuntimeError("Insufficient remaining GPU budget")
            entry = {
                "accelerator": accelerator.value,
                "request_id": uuid4().hex,
                "source_sha256": sha256(bundle).hexdigest(),
                "allowed_seconds": allowed,
                "diagnostic_seconds": max(0, DIAGNOSTIC_SECONDS - diagnostics),
                "arms": list(args.arms),
            }
            atomic_json(ctrl_path, entry)
        if sha256(bundle).hexdigest() != entry["source_sha256"]:
            raise ValueError("Local bundle archive changed for this batch ID")

        request = UUID(entry["request_id"])
        session_name = f"qwen-scale-{request.hex[:10]}"
        endpoint = entry.get("endpoint")
        assignment = next((a for a in active if a.endpoint == endpoint), None)
        if endpoint and assignment is None:
            entry.update(released=time.time(), release_confirmed=True)
            atomic_json(ctrl_path, entry)
            raise RuntimeError("Previous Colab assignment ended; inspect collected packages")
        ka_proc: subprocess.Popen | None = None
        ka_dir = TemporaryDirectory(prefix="qwen-ka-")
        try:
            if assignment is None:
                for attempt in range(1, 5):
                    _print(f"Requesting {accelerator.value} for {args.batch} (attempt {attempt}/4)")
                    try:
                        assignment = client.assign(request, variant=variant, accelerator=accelerator)
                        break
                    except Exception as error:
                        _print(f"Allocation returned {brief(error)}; reconciling request")
                        assignment = client._get_assignment(request, variant, accelerator)
                        if isinstance(assignment, Assignment):
                            break
                        if attempt == 4:
                            raise RuntimeError(f"Colab allocation failed after 4 attempts: {brief(error)}") from None
                        time.sleep(15 * attempt)
                now = time.time()
                endpoint = assignment.endpoint
                entry.update(endpoint=endpoint, assigned=now, deadline=now + entry["allowed_seconds"], session=session_name)
                atomic_json(ctrl_path, entry)
            proxy = assignment.runtime_proxy_info
            expiry = time.time() + proxy.token_expires_in_seconds
            state.store.add(SessionState(
                name=session_name, endpoint=endpoint, url=proxy.url, token=proxy.token,
                token_expires_at=proxy.expires_at(), variant=variant.value, accelerator=accelerator.value,
            ))
            files = _Files(transport, proxy, args.batch)
            seed_bytes = args.seed_budget.read_bytes() if args.seed_budget is not None else None
            seed_zip_bytes = args.seed_durable.read_bytes() if args.seed_durable is not None else None
            if files.get("status.json") is None:
                _bootstrap(files, session_name, entry, bundle, args.arms, args.project_seconds, seed_bytes, seed_zip_bytes)
            _print(f"Scale worker active on {accelerator.value} ({session_name})")
            launcher = Path(__file__).with_name("run_qwen_alpha_quick.py")
            ka_script = Path(ka_dir.name) / "keepalive.py"
            ka_script.write_text(
                f"from pathlib import Path\nimport time\nroot = Path('/{files.prefix}')\n"
                "for _ in range(720):\n"
                "    if (root / 'stop.json').exists(): break\n"
                "    st = root / 'status.json'\n"
                "    if st.exists() and '\"status\": \"running\"' not in st.read_text(encoding='utf-8', errors='ignore'): break\n"
                "    print('[ka]', flush=True)\n"
                "    time.sleep(15)\n",
                encoding="utf-8",
            )

            def start_keepalive() -> subprocess.Popen:
                return subprocess.Popen(
                    [sys.executable, "-B", str(launcher), "--cli", "exec", "-s", session_name, "-f", str(ka_script), "--timeout", "90"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )

            ka_proc = start_keepalive()
            seen_steps: dict[str, str] = {}
            failures = 0
            while time.time() <= entry["deadline"] + 30:
                try:
                    if failures or time.time() >= expiry - 90:
                        current = next((a for a in client.list_assignments() if a.endpoint == endpoint), None)
                        if current is None:
                            raise RuntimeError("Colab assignment ended mid-run")
                        rproxy = current.runtime_proxy_info
                        files.refresh(rproxy)
                        existing = state.store.get(session_name)
                        state.store.add(SessionState(
                            name=session_name, endpoint=endpoint, url=rproxy.url, token=rproxy.token,
                            token_expires_at=rproxy.expires_at(), variant=variant.value, accelerator=accelerator.value,
                            kernel_id=existing.kernel_id if existing else None,
                            session_id=existing.session_id if existing else None,
                        ))
                        expiry = time.time() + rproxy.token_expires_in_seconds
                    if not _sync(files, local, seen_steps, sync_checkpoints=args.sync_checkpoints):
                        break
                    if ka_proc is None or ka_proc.poll() is not None:
                        ka_proc = start_keepalive()
                    failures = 0
                except (RequestException, RuntimeError) as error:
                    failures += 1
                    if failures > 8:
                        raise
                    _print(f"Sync retry {failures}/8 ({brief(error)})")
                time.sleep(15 * (failures + 1))
        finally:
            if ka_proc is not None and ka_proc.poll() is None:
                with suppress(Exception):
                    ka_proc.terminate()
                    ka_proc.wait(timeout=5)
            with suppress(Exception):
                ka_dir.cleanup()
            if endpoint is None:
                with suppress(Exception):
                    uncertain = client._get_assignment(request, variant, accelerator)
                    if isinstance(uncertain, Assignment):
                        endpoint = uncertain.endpoint
                        entry.setdefault("assigned", time.time())
                        entry["endpoint"] = endpoint
                        atomic_json(ctrl_path, entry)
            if endpoint is not None:
                remaining = release(client, endpoint)
                released_at = time.time()
                wall = math.ceil(max(0.0, released_at - entry["assigned"]))
                entry.update(released=released_at, release_confirmed=True,
                             remaining_assignments=len(remaining), charged_wall_seconds=wall)
                atomic_json(ctrl_path, entry)
                atomic_json(local / "controller_receipt.json", entry)
                state.store.remove(session_name)
                total, diagnostics = _budget()
                _print(f"Released {session_name} after {wall}s; server assignments={len(remaining)}; cumulative GPU seconds={total}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("batch", type=task_id)
    run_p.add_argument("--accelerator", choices=("T4", "L4", "A100"), default="T4")
    run_p.add_argument("--seconds", type=int, default=10800)
    run_p.add_argument("--project-seconds", type=int, default=6 * 3600)
    run_p.add_argument("--arms", nargs="+", choices=("a", "b", "c"), default=["a", "b", "c"])
    run_p.add_argument("--seed-budget", type=Path, default=None)
    run_p.add_argument("--seed-durable", type=Path, default=None)
    run_p.add_argument("--sync-checkpoints", action="store_true")
    stop_p = sub.add_parser("stop")
    stop_p.add_argument("batch", type=task_id)
    stat_p = sub.add_parser("status")
    stat_p.add_argument("batch", type=task_id)
    args = parser.parse_args()
    if args.command == "run":
        with exclusive(RUNTIME_LOCAL / "controller.lock"):
            run_batch(args)
    elif args.command == "stop":
        atomic_bytes(SCALE_LOCAL / args.batch / "stop.json", b"{}\n")
    else:
        st_file = SCALE_LOCAL / args.batch / "status.json"
        print(st_file.read_text(encoding="utf-8") if st_file.is_file() else "{}")


if __name__ == "__main__":
    main()
