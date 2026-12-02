"""Interrupt and resume the Qwen market readout in separate CPU processes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen-alpha-starter"))

from qwen_alpha.rankic import _code_revision
from qwen_alpha.research_market_qwen import _build_qwen_readout, _fit_and_predict, _layer_probes, _schedule_batches


def _fixture():
    import torch
    from qwen_alpha.backbone import tiny_random_qwen

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(3204)
    backbone, _ = tiny_random_qwen()
    encoded = {"input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0], [7, 8, 9, 0]]),
               "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])}
    lora = {"rank": 2, "alpha": 4, "dropout": 0.15, "targets": ["q_proj", "v_proj"]}
    model = _build_qwen_readout(backbone, encoded, 16, 24, "global_rms", lora=lora)
    z = torch.randn(4, 3, 6, 16)
    x = z.mean(dim=2).numpy()
    targets = np.stack((np.tanh(x[..., 0]), 0.5 + 0.1 * x[..., 1], 0.05 + 0.01 * x[..., 2]), axis=-1)
    model.calibrate(z[:, 0])
    settings = {"weight_decay": 0.01, "warmup_steps": 2, "min_lr_ratio": 0.5,
                "huber_delta": 1.0, "grad_clip": 1.0, "microbatch_panels": 4,
                "inference_batch_panels": 4, "checkpoint_every": 4, "seed": 3204}
    return model, z, targets, settings


def _child(root: Path, mode: str) -> None:
    model, z, targets, settings = _fixture()
    schedule = _schedule_batches(4, 2, updates=16, batch_days=2, seed=settings["seed"])

    calls = 0
    def budget():
        nonlocal calls
        calls += 1
        if mode == "interrupt" and calls == 5:
            os._exit(75)

    identity = {"fold": "synthetic", "arm": "real_qwen3_module_lora", "code_sha256": _code_revision(),
                "seed": settings["seed"], "revision": "tiny_random_qwen",
                "data_sha256": hashlib.sha256(z.numpy().tobytes() + targets.tobytes()).hexdigest()}
    checkpoint = root / ("continuous.pt" if mode == "continuous" else "resume.pt")
    preflight = mode == "preflight"
    if preflight:
        checkpoint = root / "preflight.pt"
    result, details = _fit_and_predict(
        model, z, targets, z.flatten(0, 1), lr=0.005, settings=settings, schedule=schedule,
        check_budget=budget, checkpoint=checkpoint, identity=identity, preflight=preflight,
    )
    if preflight:
        entry = {"train_z": z, "train_y": targets, "test_z": z.flatten(0, 1),
                 "test_y": targets, "median": np.median(targets[:, 0], axis=0)}
        details["synthetic_layer_probe_smoke"] = _layer_probes(
            model, entry, settings, {"probe": {"ridge_penalty": 10, "feature_scale_floor": 1e-8}}, budget,
        )
    np.save(root / f"{mode}.npy", result)
    (root / f"{mode}.json").write_text(json.dumps(details, indent=2) + "\n")


def run(root: Path) -> dict:
    import torch

    root.mkdir(parents=True, exist_ok=False)
    for mode, expected in (("continuous", 0), ("interrupt", 75), ("resume", 0), ("preflight", 0)):
        result = subprocess.run([sys.executable, "-B", __file__, "--output", str(root), "--child", mode], check=False)
        if result.returncode != expected:
            raise RuntimeError(f"{mode} exited {result.returncode}, expected {expected}")
        if mode == "interrupt":
            shutil.copy2(root / "resume.pt", root / "checkpoint-step-4.pt")
    partial = torch.load(root / "checkpoint-step-4.pt", map_location="cpu", weights_only=False)
    continuous = torch.load(root / "continuous.pt", map_location="cpu", weights_only=False)
    resumed = torch.load(root / "resume.pt", map_location="cpu", weights_only=False)
    delta = abs(continuous["prediction"] - resumed["prediction"]).max()
    if partial["step"] != 4 or resumed["step"] != 16 or delta > 1e-7:
        raise RuntimeError(f"Restart equivalence failed: {delta}")
    names = continuous["parameters"]
    parameter_delta = max(float((continuous["parameters"][k] - resumed["parameters"][k]).abs().max()) for k in names)
    if parameter_delta > 1e-7 or continuous["losses"] != resumed["losses"]:
        raise RuntimeError("Restarted fit changed the parameters or loss trace")
    return {
        "status": "pass", "backbone": "randomly initialized tiny Qwen3 used for execution verification",
        "interrupted_exit_code": 75, "checkpoint_step": partial["step"], "final_step": resumed["step"],
        "absolute_tolerance": 1e-7, "max_prediction_delta": float(delta), "max_parameter_delta": parameter_delta,
        "loss_trace_equal": True, "frozen_backbone_serialized": any(k.startswith("backbone.") and ".lora_" not in k for k in names),
        "first_step_gradients_and_updates": continuous["first_grad_info"],
        "first_step_seconds": continuous["first_step_seconds"],
        "preflight": json.loads((root / "preflight.json").read_text())["preflight"],
        "layer_probe_positions_executed": list(json.loads((root / "preflight.json").read_text())["synthetic_layer_probe_smoke"]),
        "checkpoint_sha256": hashlib.sha256((root / "checkpoint-step-4.pt").read_bytes()).hexdigest(),
        "code_sha256": _code_revision(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child", choices=("continuous", "interrupt", "resume", "preflight"))
    args = parser.parse_args()
    if args.child:
        _child(args.output, args.child)
    else:
        print(json.dumps(run(args.output), indent=2))
