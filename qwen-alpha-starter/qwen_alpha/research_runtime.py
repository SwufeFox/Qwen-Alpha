"""Prepare pinned research dependencies and verify restart behavior."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import subprocess
import sys
import unittest
from io import StringIO

from .rankic import _code_revision, _read_json, _write_json


MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def _prepare(spec, batch):
    train = spec.get("prepare_qwen", True)
    dependency = ".[train,ranking]" if train else ".[ranking]"
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-e", dependency], check=True)
    import numpy as np
    import scipy

    result = {"runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "device": spec["device"]}, "cache": None}
    if not train:
        return result

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    if spec["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The assigned runtime did not expose CUDA")
    qwen = spec["base_config"]["qwen"]
    if (qwen["model"], qwen["revision"]) != (MODEL, REVISION):
        raise ValueError("The initial research backbone must match the pinned Qwen revision")
    result["runtime"].update(torch=torch.__version__, transformers=transformers.__version__,
                             cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if spec["device"] == "cuda" else None)
    snapshot = Path(snapshot_download(MODEL, revision=REVISION,
                                      allow_patterns=("config.json", "model*.safetensors*", "tokenizer*", "vocab.json",
                                                      "merges.txt", "added_tokens.json", "special_tokens_map.json")))
    if snapshot.name != REVISION:
        raise ValueError("Hugging Face returned a different model revision")
    files = [{"name": path.name, "bytes": path.stat().st_size} for path in sorted(snapshot.iterdir()) if path.is_file()]
    if not any(file["name"].endswith(".safetensors") and file["bytes"] > 0 for file in files):
        raise ValueError("The pinned snapshot has no complete safetensors weights")
    AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False)
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False)
    result["cache"] = {"model": MODEL, "revision": REVISION, "snapshot": str(snapshot), "cache_root": str(batch / "cache/huggingface"),
                       "storage": "session_disk", "files": files}
    return result


def _resume_smoke():
    stream = StringIO()
    suite = unittest.defaultTestLoader.discover("tests", pattern="test_rankic_resume.py")
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    text = stream.getvalue()
    print(text, end="", flush=True)
    if not result.testsRun or result.skipped or not result.wasSuccessful():
        raise RuntimeError("The interruption and resume smoke test did not pass")
    return {"test": "test_rankic_resume.py", "tests_run": result.testsRun, "result": text.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-root", required=True, type=Path)
    args = parser.parse_args()
    spec = _read_json(args.spec)
    if spec["stage"] == "prepare":
        evidence = _prepare(spec, args.batch_root)
    elif spec["stage"] == "resume_smoke":
        evidence = _resume_smoke()
    else:
        raise ValueError("Unknown runtime preparation task")
    args.output.mkdir(parents=True, exist_ok=True)
    _write_json(args.output / "report.json", {"status": "complete", "stage": spec["stage"], "code_sha256": _code_revision(), **evidence})


if __name__ == "__main__":
    main()
