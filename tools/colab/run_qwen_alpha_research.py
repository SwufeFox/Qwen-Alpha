"""Control one Colab research assignment and collect text results."""
from __future__ import annotations

import argparse
from base64 import b64encode
from contextlib import suppress
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import quote
from uuid import UUID, uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from research_worker import (TERMINAL, atomic_bytes, atomic_json, exclusive, hash_file, read_json, task_id, validate)


ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / ".colab-downloads" / "research-runtime"
RESULTS = ROOT / "experiments/rankic/research"
QUICK = ROOT / "experiments/rankic/quick/validation"
QUICK_MODELS = ("numeric_transformer", "random_qwen", "pretrained_qwen")
TOTAL_SECONDS = 8 * 3600
DIAGNOSTIC_SECONDS = 3600


def _print(message: str) -> None:
    print(f"[qwen-research] {message}", flush=True)


def _budget() -> tuple[int, int]:
    total = diagnostic = 0
    for path in LOCAL.glob("*/controller.json"):
        entry = read_json(path)
        if entry["accelerator"] == "NONE" or entry.get("assigned") is None:
            continue
        elapsed = math.ceil(max(0, entry.get("released", time.time()) - entry["assigned"]))
        total += elapsed
        diagnostic += min(elapsed, entry["diagnostic_seconds"])
    return total, diagnostic


def _connection(*, interactive=False):
    from run_qwen_alpha_quick import COLAB, Request, State, WindowsTLS, auth, native_session, setup_logging

    setup_logging(False)
    transport = native_session()
    oauth = Request(session=transport)
    auth.Request = lambda: oauth
    if not interactive:
        def require_login(_):
            raise RuntimeError("Colab OAuth is unavailable; verify network access and use check-account --interactive")

        auth._run_remote_flow = require_login
    state = State()
    client = state.client
    client.session._auth_request = oauth
    client.session.mount(COLAB, WindowsTLS())
    return transport, state, client


class _Files:
    def __init__(self, transport, proxy, batch):
        self.transport = transport
        self.refresh(proxy)
        self.prefix = f"content/qwen-alpha-research/{batch}"

    def refresh(self, proxy) -> None:
        self.url = proxy.url.rstrip("/")
        self.headers = {"X-Colab-Runtime-Proxy-Token": proxy.token, "Cache-Control": "no-cache"}

    def _request(self, method, route, path, **options):
        remote = quote(path, safe="/")
        response = self.transport.request(method, f"{self.url}/{route}/{remote}", headers=self.headers,
                                          allow_redirects=False, **options)
        if response.status_code not in {200, 201, 404}:
            raise RuntimeError(f"Colab file {method} returned HTTP {response.status_code}")
        return response

    def get(self, name):
        response = self._request("GET", "files", f"{self.prefix}/{name}")
        return None if response.status_code == 404 else response.content

    def mkdir(self, path):
        response = self._request("GET", "api/contents", path, params={"content": 0})
        if response.status_code == 404:
            response = self._request("PUT", "api/contents", path, json={"type": "directory"})
        if response.status_code == 404 or response.json().get("type") != "directory":
            raise RuntimeError("The remote research directory is unavailable")

    def put(self, name, data):
        response = self._request("PUT", "api/contents", f"{self.prefix}/{name}",
                                 json={"type": "file", "format": "base64", "content": b64encode(data).decode("ascii")})
        if response.status_code == 404:
            raise RuntimeError("The remote research file could not be uploaded")

    def immutable(self, name, data):
        existing = self.get(name)
        if existing is None:
            self.put(name, data)
        elif existing != data:
            raise ValueError(f"Remote research input has changed: {name}")


def _bundle(local: Path) -> bytes:
    path = local / "source.zip"
    if path.is_file():
        return path.read_bytes()
    sys.path.insert(0, str(ROOT / "qwen-alpha-starter"))
    from build_colab import source_archive

    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        bundle.writestr("project.zip", source_archive())
        bundle.write(Path(__file__).with_name("research_worker.py"), "research_worker.py")
    data = buffer.getvalue()
    atomic_bytes(path, data)
    return data


def _quick_inputs(files: _Files) -> None:
    files.mkdir(f"{files.prefix}/inputs")
    files.mkdir(f"{files.prefix}/inputs/quick")
    archive = ROOT / ".colab-downloads/rankic-colab-quick-results.zip"
    with ZipFile(archive) as bundle:
        members = bundle.namelist()
        prefix = next(name.removesuffix("validation/experiment.json") for name in members
                      if name.endswith("/validation/experiment.json"))
        for name in ("experiment.json", "predictions.csv", "data_manifest.json", "normalization.json"):
            member = prefix + ("validation/runs/2024-01-01/" if name == "normalization.json" else "validation/") + name
            files.immutable(f"inputs/quick/{name}", bundle.read(member))
        for model in QUICK_MODELS:
            member = next(name for name in members if name.endswith(f"/{model}-joint-11/trainable.pt"))
            files.immutable(f"inputs/quick/{model}.pt", bundle.read(member))
    files.immutable("inputs/artifact_manifest.json", (RESULTS.parent / "artifact_manifest.json").read_bytes())


def _market_inputs(files: _Files, parent_name: str, checkpoint_root: Path | None) -> None:
    parent = RESULTS / task_id(parent_name)
    receipt = read_json(parent / "receipt.json")
    root = checkpoint_root if checkpoint_root is not None else LOCAL / task_id(receipt["batch"])
    files.mkdir(f"{files.prefix}/inputs")
    files.mkdir(f"{files.prefix}/inputs/{parent_name}")
    files.mkdir(f"{files.prefix}/inputs/{parent_name}/runs")
    for name in ("experiment.json", "report.json", "coverage_audit.json", "checkpoint_manifest.json", "data_manifest.json"):
        files.immutable(f"inputs/{parent_name}/{name}", (parent / name).read_bytes())
    checkpoints = read_json(parent / "checkpoint_manifest.json")
    if not checkpoints:
        raise ValueError(f"Parent {parent_name} has no frozen encoder checkpoints")
    for entry in checkpoints:
        path = PurePosixPath(entry["path"])
        if path.parts[:3] != ("results", parent_name, "runs") or len(path.parts) != 5 or path.name != "encoder.pt":
            raise ValueError(f"Unsupported parent checkpoint path: {entry['path']}")
        fold = path.parts[3]
        date.fromisoformat(fold)
        payload = root.joinpath(*path.parts).read_bytes()
        if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Local parent encoder checksum mismatch for {entry['path']}")
        files.mkdir(f"{files.prefix}/inputs/{parent_name}/runs/{fold}")
        files.immutable(f"inputs/{parent_name}/runs/{fold}/encoder.pt", payload)


def _bootstrap(files: _Files, name: str, entry: dict, source: bytes, *, quick: bool,
               market_parent: str | None, checkpoint_root: Path | None, idle_seconds: int) -> None:
    from run_qwen_alpha_quick import safe

    files.mkdir("content/qwen-alpha-research")
    files.mkdir(files.prefix)
    files.mkdir(f"{files.prefix}/queue")
    files.immutable("source.zip", source)
    if quick:
        _quick_inputs(files)
    if market_parent:
        _market_inputs(files, market_parent, checkpoint_root)
    script = f'''from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
root = Path('/{files.prefix}')
archive = root / 'source.zip'
if sha256(archive.read_bytes()).hexdigest() != {sha256(source).hexdigest()!r}:
    raise ValueError('Source archive does not match the queued code')
if not (root / 'status.json').exists():
    with ZipFile(archive) as bundle:
        bundle.extractall(root)
    with ZipFile(root / 'project.zip') as bundle:
        bundle.extractall(root / 'project')
    with (root / 'worker.log').open('ab') as log:
        subprocess.Popen([sys.executable, '-B', str(root / 'research_worker.py'), '--root', str(root),
                          '--deadline', {str(entry['deadline'])!r},
                          '--diagnostic-deadline', {str(entry['assigned'] + entry['diagnostic_seconds'])!r},
                          '--idle-seconds', {str(idle_seconds)!r}], cwd=root, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
'''
    with TemporaryDirectory(prefix="qwen-research-") as temporary:
        path = Path(temporary) / "bootstrap.py"
        path.write_text(script, encoding="utf-8")
        launcher = Path(__file__).with_name("run_qwen_alpha_quick.py")
        args = [sys.executable, "-B", str(launcher), "--cli", "exec", "-s", name, "-f", str(path), "--timeout", "30"]
        try:
            child = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace", timeout=75)
            returned = child.returncode == 0
            if not returned:
                _print(f"Bootstrap CLI exit {child.returncode}; checking the worker heartbeat")
        except subprocess.TimeoutExpired:
            returned = False
            _print("Bootstrap CLI timed out; checking the worker heartbeat")
        for _ in range(5):
            if files.get("status.json") is not None:
                return
            time.sleep(2)
        diagnostic = "" if returned or 'child' not in locals() else safe((child.stdout + child.stderr).strip().splitlines()[-1:][0]) if (child.stdout + child.stderr).strip() else ""
        raise RuntimeError("The worker did not publish a heartbeat" + (f": {diagnostic}" if diagnostic else ""))


def _collect(files: _Files, name: str, result: dict) -> None:
    folder = RESULTS / task_id(name)
    receipt = folder / "receipt.json"
    summary = {**result, "batch": files.prefix.split("/")[-1]}
    if receipt.is_file():
        if read_json(receipt) != summary:
            raise ValueError(f"Result directory already belongs to a different task: {name}")
        return
    for entry in result.get("files", []):
        filename = entry["name"]
        if Path(filename).name != filename:
            raise ValueError("Unsupported remote result path")
        data = files.get(f"results/{name}/{filename}")
        if data is None or len(data) != entry["bytes"] or sha256(data).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Checksum mismatch for {name}/{filename}")
        atomic_bytes(folder / filename, data)
    if result.get("stage") == "market_rotation" and result.get("checkpoint_count"):
        checkpoints = read_json(folder / "checkpoint_manifest.json")
        if len(checkpoints) != result["checkpoint_count"] or len({entry["path"] for entry in checkpoints}) != len(checkpoints):
            raise ValueError(f"Checkpoint inventory mismatch for {name}")
        batch = LOCAL / task_id(summary["batch"])
        for entry in checkpoints:
            path = PurePosixPath(entry["path"])
            if path.parts[:3] != ("results", name, "runs") or len(path.parts) != 5 or path.name != "encoder.pt":
                raise ValueError(f"Unsupported remote checkpoint path for {name}")
            date.fromisoformat(path.parts[3])
            checkpoint = files.get(path.as_posix())
            if checkpoint is None or len(checkpoint) != entry["bytes"] or sha256(checkpoint).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Checkpoint checksum mismatch for {path}")
            atomic_bytes(batch.joinpath(*path.parts), checkpoint)
    atomic_json(receipt, summary)
    _print(f"{name}: {result['status']}")


def _sync(files: _Files, local: Path) -> bool:
    raw = files.get("status.json")
    if raw is None:
        raise RuntimeError("The remote worker has not published a status")
    status = json.loads(raw)
    for name, result in status["tasks"].items():
        if result["status"] in TERMINAL:
            _collect(files, name, result)
    atomic_bytes(local / "status.json", raw)
    if status["status"] not in {"idle", "running"}:
        return False
    if time.time() - status["heartbeat"] > 90:
        raise RuntimeError("The remote worker heartbeat is stale")
    if (local / "stop.json").exists():
        files.immutable("stop.json", b"{}\n")
        return True
    for path in sorted((local / "queue").glob("*.json"), key=lambda item: item.stat().st_mtime_ns):
        task = status["tasks"].get(path.stem)
        if task:
            if task["spec_sha256"] != hash_file(path):
                raise ValueError(f"Queued specification changed: {path.stem}")
        else:
            files.immutable(f"queue/{path.name}", path.read_bytes())
    return True


def _serve(args) -> None:
    from colab_cli.client import Accelerator, Assignment, Variant
    from colab_cli.state import SessionState
    from run_qwen_alpha_quick import brief, release
    from requests.exceptions import RequestException

    local = LOCAL / args.batch
    path = local / "controller.json"
    source = _bundle(local)
    transport, state, client = _connection()
    with transport:
        accelerator = Accelerator(args.accelerator)
        gpu = accelerator is not Accelerator.NONE
        variant = Variant.GPU if gpu else Variant.DEFAULT
        requested = accelerator if gpu else None
        active = client.list_assignments()
        if path.is_file():
            entry = read_json(path)
            if entry["accelerator"] != accelerator.value or entry.get("released"):
                raise ValueError("Use a new batch ID for a new research assignment")
        else:
            charged, diagnostics = _budget()
            allowed = min(args.seconds, TOTAL_SECONDS - charged) if gpu else args.seconds
            if allowed <= 0:
                raise RuntimeError("The cumulative GPU budget is exhausted")
            entry = {"accelerator": accelerator.value, "request_id": uuid4().hex, "source_sha256": sha256(source).hexdigest(),
                     "allowed_seconds": allowed, "diagnostic_seconds": max(0, DIAGNOSTIC_SECONDS - diagnostics) if gpu else allowed}
            atomic_json(path, entry)
        if sha256(source).hexdigest() != entry["source_sha256"]:
            raise ValueError("The local batch source archive changed")
        request = UUID(entry["request_id"])
        name = f"qwen-research-{request.hex[:10]}"
        endpoint = entry.get("endpoint")
        assignment = next((a for a in active if a.endpoint == endpoint), None)
        if endpoint and assignment is None:
            entry.update(released=time.time(), release_confirmed=True)
            atomic_json(path, entry)
            raise RuntimeError("The previous Colab assignment has ended; inspect its collected results")
        try:
            if assignment is None:
                _print(f"Requesting {accelerator.value if gpu else 'CPU'} for {args.batch}")
                try:
                    assignment = client.assign(request, variant=variant, accelerator=requested)
                except Exception as error:
                    _print(f"Allocation returned {brief(error)}; reconciling the request")
                    assignment = client._get_assignment(request, variant, requested)
                    if not isinstance(assignment, Assignment):
                        raise RuntimeError(f"Colab allocation did not complete: {brief(error)}") from None
                now = time.time()
                endpoint = assignment.endpoint
                entry.update(endpoint=endpoint, assigned=now, deadline=now + entry["allowed_seconds"], session=name)
                atomic_json(path, entry)
            proxy = assignment.runtime_proxy_info
            expiry = time.time() + proxy.token_expires_in_seconds
            state.store.add(SessionState(name=name, endpoint=endpoint, url=proxy.url, token=proxy.token,
                                         token_expires_at=proxy.expires_at(), variant=variant.value, accelerator=accelerator.value))
            files = _Files(transport, proxy, args.batch)
            if files.get("status.json") is None:
                _bootstrap(files, name, entry, source, quick=args.quick_checkpoints,
                           market_parent=args.market_encoder_parent, checkpoint_root=args.checkpoint_root,
                           idle_seconds=args.idle_seconds)
            _print(f"Worker ready on {accelerator.value if gpu else 'CPU'} ({name})")
            failures = 0
            while time.time() <= entry["deadline"] + 25:
                try:
                    if failures or time.time() >= expiry - 60:
                        current = next((a for a in client.list_assignments() if a.endpoint == endpoint), None)
                        if current is None:
                            raise RuntimeError("The Colab assignment ended during research")
                        files.refresh(current.runtime_proxy_info)
                        expiry = time.time() + current.runtime_proxy_info.token_expires_in_seconds
                    if not _sync(files, local):
                        break
                    failures = 0
                except (RequestException, RuntimeError) as error:
                    failures += 1
                    if failures > 2:
                        raise
                    _print(f"Status sync failed ({brief(error)}); refreshing the same assignment")
                time.sleep(6 * (failures + 1))
        finally:
            if endpoint is None:
                with suppress(Exception):
                    uncertain = client._get_assignment(request, variant, requested)
                    if isinstance(uncertain, Assignment):
                        endpoint = uncertain.endpoint
                        entry.setdefault("assigned", time.time())
                        entry["endpoint"] = endpoint
                        atomic_json(path, entry)
            if endpoint is not None:
                remaining = release(client, endpoint)
                entry.update(released=time.time(), release_confirmed=True, remaining_assignments=len(remaining))
                atomic_json(path, entry)
                state.store.remove(name)
                total, diagnostics = _budget()
                _print(f"Released {name}; server assignments={len(remaining)}; cumulative GPU seconds={total} (diagnostic={diagnostics})")


def _submit(batch, specification) -> None:
    spec = read_json(specification)
    name = validate(spec)
    local = LOCAL / batch
    if (local / "stop.json").exists():
        raise ValueError("The batch was asked to stop")
    queue = local / "queue"
    path = queue / f"{name}.json"
    with exclusive(local / "submit.lock"):
        if path.is_file() and read_json(path) != spec:
            raise ValueError("Task IDs bind immutable specifications; choose a new ID")
        if not path.is_file():
            receipt = RESULTS / name / "receipt.json"
            if receipt.is_file():
                raise ValueError("A result for this task ID already exists")
            atomic_json(path, spec)
    _print(f"Queued {name} in {batch}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serving = sub.add_parser("serve", help="Allocate or reconnect to a single research worker")
    serving.add_argument("batch", type=task_id)
    serving.add_argument("--accelerator", choices=("T4", "NONE"), default="T4")
    serving.add_argument("--seconds", type=int, default=TOTAL_SECONDS)
    serving.add_argument("--idle-seconds", type=int, default=600)
    serving.add_argument("--quick-checkpoints", action="store_true")
    serving.add_argument("--market-encoder-parent", type=task_id, default=None)
    serving.add_argument("--checkpoint-root", type=Path, default=None)
    submit = sub.add_parser("submit")
    submit.add_argument("batch", type=task_id)
    submit.add_argument("spec", type=Path)
    for command in ("status", "stop"):
        sub.add_parser(command).add_argument("batch", type=task_id)
    account = sub.add_parser("check-account", help="Check server assignments using the authorized Colab client")
    account.add_argument("--interactive", action="store_true", help="Allow the official OAuth consent prompt")
    args = parser.parse_args()
    if args.command == "check-account":
        transport, _, client = _connection(interactive=args.interactive)
        with transport:
            _print(f"Colab active assignments: {len(client.list_assignments())}")
        return
    local = LOCAL / args.batch
    if args.command == "serve":
        if args.seconds < 1 or args.idle_seconds < 1:
            parser.error("Budgets and idle timeouts must be positive")
        with exclusive(LOCAL / "controller.lock"):
            _serve(args)
    elif args.command == "submit":
        _submit(args.batch, args.spec)
    elif args.command == "stop":
        atomic_bytes(local / "stop.json", b"{}\n")
    else:
        total, diagnostics = _budget()
        status = read_json(local / "status.json") if (local / "status.json").is_file() else None
        print(json.dumps({"gpu_seconds": total, "diagnostic_gpu_seconds": diagnostics, "remote_status": status}, indent=2))


if __name__ == "__main__":
    main()
