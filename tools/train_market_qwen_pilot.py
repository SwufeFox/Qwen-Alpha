"""Screen frozen Qwen readouts and RMS calibration on matched market panels."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from train_market_multireadout import QUESTIONS, panel_batches
from verify_research_results import experiment, summarize_qwen_pilot, verify_receipt
from qwen_alpha.backbone import load_qwen
from qwen_alpha.encoder import EncoderConfig, MarketPanelEncoder
from qwen_alpha.rankic import _digest, _environment, _read_json, _write_csv, _write_json
from qwen_alpha.research_diagnostics import _experiment
from qwen_alpha.research_market_rotation import _prepare_rotation

SCALES = ("native", "global_rms", "token_rms")
ARMS = ("numeric", *(f"{backbone}_{scale}" for backbone in ("random", "pretrained") for scale in SCALES))
FIELDS = ("fold", "date", "permutation", "assets", "question", "target", "median", *ARMS)


class NumericReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Parameter(torch.randn(len(QUESTIONS), width) * width ** -0.5)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, z):
        query = self.query.expand(len(z), -1, -1)
        return self.head(self.attention(query, z, z, need_weights=False)[0]).squeeze(-1)


class QwenReadout(nn.Module):
    def __init__(self, backbone, encoded, width, scale):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.scale = scale
        embedding = backbone.get_input_embeddings()
        self.register_buffer("prompt_mask", encoded.attention_mask.to(embedding.weight.device))
        with torch.no_grad():
            prompt = embedding(encoded.input_ids.to(embedding.weight.device))
        self.register_buffer("prompt", prompt)
        self.register_buffer("text_rms", prompt.float().square().mean(-1).sqrt()[self.prompt_mask.bool()].mean())
        self.register_buffer("multiplier", torch.ones((), device=prompt.device))
        hidden = backbone.config.hidden_size
        self.projector = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden)).to(prompt.device)
        self.head = nn.Linear(hidden, 1).to(prompt.device)

    @torch.no_grad()
    def calibrate(self, z):
        native = self.projector(z).square().mean(-1).sqrt().mean()
        if self.scale == "global_rms":
            self.multiplier.copy_(self.text_rms / native.clamp_min(1e-8))
        return {"initial_market_rms": float(native), "text_rms": float(self.text_rms),
                "fixed_multiplier": float(self.multiplier)}

    def project(self, z):
        projected = self.projector(z)
        if self.scale == "token_rms":
            return projected * (self.text_rms * (projected.square().mean(-1, keepdim=True) + 1e-8).rsqrt())
        return projected * self.multiplier

    def forward(self, z):
        projected = self.project(z)
        count, length, width = projected.shape
        questions = len(self.prompt)
        financial = projected[:, None].expand(-1, questions, -1, -1).reshape(-1, length, width)
        prompts = self.prompt.repeat(count, 1, 1)
        x = torch.cat((financial.to(prompts.dtype), prompts), dim=1)
        mask = torch.cat((self.prompt_mask.new_ones(len(x), length), self.prompt_mask.repeat(count, 1)), dim=1)
        hidden = self.backbone(inputs_embeds=x, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
        last = hidden[torch.arange(len(x), device=x.device), mask.sum(1) - 1]
        return self.head(last.float()).reshape(count, questions)


def fit(model, train_z, target, test_z, spec, schedule):
    offset = target[:, 0].mean(0)
    scale = target[:, 0].std(0)
    if np.any(scale <= 0):
        raise ValueError("Nonconstant natural training targets are required")
    y = torch.tensor((target - offset) / scale, dtype=torch.float32, device=train_z.device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=spec["learning_rate"],
                                  weight_decay=spec["weight_decay"])
    started = perf_counter()
    losses = []
    for day, draw in schedule:
        optimizer.zero_grad(set_to_none=True)
        loss = (model(train_z[day, draw].unsqueeze(0))[0] - y[day, draw]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Readout training produced nonfinite loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    fit_seconds = perf_counter() - started
    started = perf_counter()
    with torch.inference_mode():
        pred = torch.cat([model(z).cpu() for z in test_z.split(spec["inference_batch_panels"])]).numpy()
    pred = (offset + pred * scale).clip([-1, 0, 0], [1, 1, np.inf])
    if not np.isfinite(pred).all():
        raise FloatingPointError("Readout produced nonfinite predictions")
    return pred, {"train_losses": losses, "fit_seconds": fit_seconds, "evaluation_seconds": perf_counter() - started,
                  "target_mean": offset.tolist(), "target_std": scale.tolist()}


def run(spec_path, cache, checkpoint_root, output, device_name, arms):
    from transformers import AutoTokenizer

    spec = _read_json(spec_path)
    torch.set_num_threads(spec["cpu_threads"])
    started = perf_counter()
    parent = spec_path.parent.parent / spec["parent"]
    verify_receipt(parent)
    _, reference = experiment(parent)
    if reference["experiment_sha256"] != spec["parent_experiment_sha256"]:
        raise ValueError("Parent experiment digest mismatch")
    protocol = reference["config"]
    data, audit = _prepare_rotation(protocol, cache, cached_only=True)
    if audit["status"] != "pass" or _digest(audit) != reference["coverage_sha256"]:
        raise ValueError("Frozen market coverage mismatch")
    device = torch.device(device_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    report = {"task_id": spec["task_id"], "stage": "market_qwen_pilot", "phase": "validation",
              "claim_scope": protocol["claim_scope"], "status": "running", "config": spec,
              "environment": {**_environment(device), "backbone_dtype": str(dtype)},
              "expected_runs": [f"{fold}/{arm}" for arm in arms for fold in audit["folds"]],
              "completed_runs": [], "runs": {}, "eval_dates": {}}
    output.mkdir(parents=True, exist_ok=False)
    _experiment(output, report, {"coverage_sha256": _digest(audit), "arms": list(arms),
                                 "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
    checkpoints = {row["path"]: row for row in _read_json(parent / "checkpoint_manifest.json")}
    indices = {str(day): index for index, day in enumerate(data.dates)}
    minimum = protocol["price_config"]["data"]["min_assets"]
    cfg = EncoderConfig(n_features=1, **{k: v for k, v in protocol["encoder"].items() if k not in {"architecture", "channels"}})
    folds = {}
    for fold, coverage in audit["folds"].items():
        encoder = MarketPanelEncoder(cfg).eval().requires_grad_(False)
        path = f"results/{parent.name}/runs/{fold}/encoder.pt"
        checkpoint = checkpoint_root / path
        if sha256(checkpoint.read_bytes()).hexdigest() != checkpoints[path]["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {fold}")
        encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        normalize = reference["runs"][f"{fold}/pretraining"]["normalization"]
        dates = coverage["evaluation_dates"]
        dates = [dates[index] for index in np.linspace(0, len(dates)-1, spec["eval_dates_per_fold"], dtype=int)]
        report["eval_dates"][fold] = dates
        train = list(panel_batches(data, coverage["probe_dates"], indices, {"market": encoder}, normalize,
                                   minimum, spec["training_draws"], spec["training_seed"]))
        test = list(panel_batches(data, dates, indices, {"market": encoder}, normalize, minimum,
                                  spec["eval_draws"], protocol["intervention"]["seed"]))
        folds[fold] = (train, test, {})
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    encoded = tokenizer(spec["prompts"], padding=True, add_special_tokens=False, return_tensors="pt")
    backbone = None
    previous = None
    for arm in arms:
        backbone_type, _, scale = arm.partition("_")
        if backbone_type != previous and backbone_type != "numeric":
            del backbone
            if device.type == "cuda":
                torch.cuda.empty_cache()
            torch.manual_seed(spec["seed"])
            backbone, _ = load_qwen(spec["model"], spec["revision"], local_files_only=True,
                                    random_init=backbone_type == "random", dtype=dtype)
            backbone.to(device)
        previous = backbone_type
        for fold, (train, test, predictions) in folds.items():
            train_z = torch.stack([row[3]["market"] for row in train]).to(device)
            test_z = torch.stack([row[3]["market"] for row in test]).flatten(0, 1).to(device)
            train_target = np.stack([row[1] for row in train])
            test_target = np.stack([row[1] for row in test])
            rng = np.random.default_rng(spec["seed"])
            schedule = [(int(day), 0 if step % 2 == 0 else int(rng.integers(1, train_z.shape[1])))
                        for step, day in enumerate(rng.permutation(len(train))[:spec["updates"]])]
            torch.manual_seed(spec["seed"])
            model = NumericReadout(cfg.width).to(device) if arm == "numeric" else QwenReadout(backbone, encoded, cfg.width, scale)
            rms = {} if arm == "numeric" else model.calibrate(train_z[:, 0])
            pred, details = fit(model, train_z, train_target, test_z, spec, schedule)
            if arm != "numeric":
                with torch.inference_mode():
                    rms["final_market_rms"] = float(model.project(train_z[:, 0]).square().mean(-1).sqrt().mean())
            predictions[arm] = pred.reshape(test_target.shape)
            name = f"{fold}/{arm}"
            report["runs"][name] = {**details, **rms, "metrics": summarize_qwen_pilot(test_target, predictions[arm])}
            report["completed_runs"].append(name)
            _write_json(output / "report.json", report)
            print(f"[qwen-research] {name}: {details['fit_seconds']:.1f}s train, {details['evaluation_seconds']:.1f}s eval", flush=True)
            del model
    rows = []
    for fold, (train, test, predictions) in folds.items():
        median = np.median([row[1][0] for row in train], axis=0)
        for day_index, (day, target, count, _) in enumerate(test):
            for draw, labels in enumerate(target):
                for q, question in enumerate(QUESTIONS):
                    rows.append({"fold": fold, "date": day, "permutation": draw-1, "assets": count, "question": question,
                                 "target": labels[q], "median": median[q],
                                 **{arm: pred[day_index, draw, q] for arm, pred in predictions.items()}})
    targets = np.concatenate([np.stack([row[1] for row in test]) for _, test, _ in folds.values()])
    all_predictions = {arm: np.concatenate([pred[arm] for _, _, pred in folds.values()]) for arm in arms}
    all_predictions["median"] = np.concatenate([
        np.broadcast_to(np.median([row[1][0] for row in train], axis=0), (len(test), *test[0][1].shape))
        for train, test, _ in folds.values()
    ])
    report.update(status="complete", pooled={arm: summarize_qwen_pilot(targets, pred) for arm, pred in all_predictions.items()},
                  elapsed_seconds=perf_counter() - started)
    _write_csv(output / "predictions.csv", FIELDS, rows)
    _write_json(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "cache", "checkpoint-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    run(args.spec, args.cache, args.checkpoint_root, args.output, args.device, args.arms)


if __name__ == "__main__":
    main()
