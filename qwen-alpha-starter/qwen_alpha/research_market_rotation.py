"""Audit the market-only rotation study and define its reconstruction contracts."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np

from .market import FEATURES, MarketData, _SNAPSHOT, _ranks
from .rankic import _digest, _market, _read_json, _write_json
from .reporting import _segments
from .research_diagnostics import _DEVELOPMENT_END


_WINDOW = 60
_PATCH = 5
_EARLIER = slice(-2 * _PATCH, -_PATCH)
_RECENT = slice(-_PATCH, None)
_R1 = FEATURES.index("r1")


def _inputs(data: MarketData, day: int) -> tuple[np.ndarray, np.ndarray]:
    if not _WINDOW - 1 <= day < len(data.dates):
        raise ValueError("Use a decision day with a full 60-day window")
    history = slice(day + 1 - _WINDOW, day + 1)
    returns = data.market[history, :, _R1]
    return returns, data.observed[history, :, _R1] & np.isfinite(returns)


def _common_assets(returns, observed):
    return np.flatnonzero((observed[-2 * _PATCH:] & np.isfinite(returns[-2 * _PATCH:])).all(axis=0))


def _rotation_label(returns, observed, min_assets):
    assets = _common_assets(returns, observed)
    if len(assets) < min_assets:
        return None, len(assets)
    before = _ranks(returns[_EARLIER, assets].sum(axis=0, dtype=np.float64))
    after = _ranks(returns[_RECENT, assets].sum(axis=0, dtype=np.float64))
    before -= before.mean()
    after -= after.mean()
    norm = np.linalg.norm(before) * np.linalg.norm(after)
    if norm == 0:
        return None, len(assets)
    return float(np.clip((before @ after) / norm, -1, 1)), len(assets)


def _permutations(returns, observed, day: str, draws: int, seed: int):
    assets = _common_assets(returns, observed)
    rng = np.random.default_rng([seed, date.fromisoformat(day).toordinal()])
    for _ in range(draws):
        order = rng.permutation(assets)
        shuffled = returns.copy()
        mask = observed.copy()
        shuffled[_EARLIER, assets] = returns[_EARLIER, order]
        mask[_EARLIER, assets] = observed[_EARLIER, order]
        yield shuffled, mask


def _intervention_terms(targets, predictions):
    """Return one set of loss and centered slope terms per evaluation date."""
    targets, predictions = np.asarray(targets, dtype=np.float64), np.asarray(predictions, dtype=np.float64)
    if (targets.ndim != 2 or targets.shape != predictions.shape or targets.shape[1] < 2
            or not (np.isfinite(targets).all() and np.isfinite(predictions).all())):
        raise ValueError("Use paired finite date-by-permutation arrays with at least two draws per date")
    # Centering changes from the original gives the same products as centering
    # the permuted values. It removes any constant shift from detecting a splice.
    centered_targets = targets - targets[:, :1]
    centered_predictions = predictions - predictions[:, :1]
    centered_targets -= centered_targets.mean(axis=1, keepdims=True)
    centered_predictions -= centered_predictions.mean(axis=1, keepdims=True)
    return {"zero_mae": np.abs(targets).mean(axis=1), "model_mae": np.abs(targets - predictions).mean(axis=1),
            "covariance": (centered_targets * centered_predictions).mean(axis=1),
            "target_variance": np.square(centered_targets).mean(axis=1)}


def _hidden_assets(returns, observed, rng):
    hidden = np.zeros((len(returns), returns.shape[2]), dtype=bool)
    for row, (values, mask) in enumerate(zip(returns, observed, strict=True)):
        assets = _common_assets(values, mask)
        hidden[row, rng.choice(assets, size=len(assets) // 2, replace=False)] = True
    return hidden


def _encode_market(encoder, returns, observed):
    import torch

    return encoder(returns.unsqueeze(-1), observed.unsqueeze(-1), torch.zeros_like(returns), torch.zeros_like(observed))


def _anchor_decoder(cfg):
    from torch import nn

    return nn.ModuleDict({
        "query": nn.Linear(_PATCH, cfg.width),
        "attention": nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True, bias=False),
        "output": nn.Linear(cfg.width, _PATCH, bias=False),
    })


def _decode(decoder, anchor, z):
    query = decoder["query"](anchor)
    values, _ = decoder["attention"](query, z, z, need_weights=False)
    return decoder["output"](values)


def _reconstruct(encoder, decoder, returns, observed, hidden):
    import torch

    valid = observed & torch.isfinite(returns)
    complete = valid[:, -2 * _PATCH:].all(dim=1)
    if (not hidden.any(dim=1).all() or (hidden & ~complete).any()
            or not (complete & ~hidden).any(dim=1).all()):
        raise ValueError("Hide a nonempty proper subset of assets with both complete patches")
    visible = valid.clone()
    visible[:, _RECENT] &= ~hidden[:, None, :]
    anchor = torch.where(valid[:, _EARLIER], returns[:, _EARLIER], 0).transpose(1, 2)
    z = _encode_market(encoder, returns, visible)
    return z, _decode(decoder, anchor, z)


def _reconstruction_loss(encoder, decoder, returns, observed, hidden, delta):
    from torch.nn.functional import huber_loss

    _, forecast = _reconstruct(encoder, decoder, returns, observed, hidden)
    target = returns[:, _RECENT].transpose(1, 2)[hidden]
    return huber_loss(forecast[hidden], target, delta=delta)


def _cs_patch_path(patch_values, valid_assets):
    import torch

    path = torch.where(valid_assets[:, None, :], patch_values, 0.0).cumsum(dim=1).transpose(1, 2)
    mask = valid_assets.unsqueeze(-1)
    count = valid_assets.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1).to(path.dtype)
    mean = torch.where(mask, path, 0.0).sum(dim=1, keepdim=True) / count
    centered = torch.where(mask, path - mean, 0.0)
    var = centered.square().sum(dim=1, keepdim=True) / count
    return torch.where(mask & (var > 1e-8), centered * torch.rsqrt(var.clamp(min=1e-8)), 0.0)


def _patch_distribution_targets(patch_values, valid_assets, n_quantiles: int):
    import torch

    sums = torch.where(valid_assets[:, None, :], patch_values, 0.0).sum(dim=1)
    grid = torch.linspace(1.0 / (n_quantiles + 1), n_quantiles / (n_quantiles + 1), n_quantiles,
                          device=patch_values.device, dtype=patch_values.dtype)
    rows = []
    for values, mask in zip(sums, valid_assets, strict=True):
        observed = values[mask]
        if observed.numel() < 1:
            raise ValueError("Use panels with at least one common observed asset for quantile targets")
        location = observed.mean()
        centered_quantiles = torch.quantile(observed - location, grid)
        rows.append(torch.cat((location.unsqueeze(0), 2.0 * centered_quantiles)))
    return torch.stack(rows, dim=0)


def _bottleneck_decoder(cfg, n_quantiles: int = 8):
    from torch import nn

    dist_dim = n_quantiles + 1
    return nn.ModuleDict({
        "quantile_head": nn.Linear(cfg.width, 2 * dist_dim),
        "anchor_map": nn.Linear(_PATCH, cfg.width, bias=False),
        "z_mod": nn.Linear(cfg.width, cfg.width, bias=False),
        "trans_out": nn.Linear(cfg.width, _PATCH, bias=False),
    })


def _bottleneck_reconstruct(encoder, decoder, returns, observed, n_quantiles: int = 8):
    import torch

    valid = observed & torch.isfinite(returns)
    common = valid[:, -2 * _PATCH:].all(dim=1)
    if not common.any(dim=1).all():
        raise ValueError("Each pretraining window must have at least one asset observed across the last two patches")
    z = _encode_market(encoder, returns, valid)
    z_bar = z.mean(dim=1)
    anchor_cs = _cs_patch_path(returns[:, _EARLIER], common)
    dist_dim = n_quantiles + 1
    quantiles = decoder["quantile_head"](z_bar).reshape(z.size(0), 2, dist_dim)
    query = torch.tanh(decoder["anchor_map"](anchor_cs))
    modulation = decoder["z_mod"](z_bar).unsqueeze(1)
    transition = decoder["trans_out"](query * modulation)
    return z, quantiles, transition, common


def _bottleneck_loss(encoder, decoder, returns, observed, *, delta: float, transition_weight: float, n_quantiles: int = 8):
    import torch
    from torch.nn.functional import huber_loss, mse_loss

    _, quantiles, transition, common = _bottleneck_reconstruct(encoder, decoder, returns, observed, n_quantiles)
    q_target = torch.stack((
        _patch_distribution_targets(returns[:, _EARLIER], common, n_quantiles),
        _patch_distribution_targets(returns[:, _RECENT], common, n_quantiles),
    ), dim=1)
    t_target = _cs_patch_path(returns[:, _RECENT], common)
    loss_q = huber_loss(quantiles, q_target, delta=delta)
    loss_t = mse_loss(transition[common], t_target[common])
    return loss_q + transition_weight * loss_t, float(loss_q.detach()), float(loss_t.detach())


def _prepare_rotation(spec: dict, cache: Path, *, cached_only: bool) -> tuple[MarketData, dict]:
    config = spec["price_config"]
    section, split, encoder = config["data"], config["split"], spec["encoder"]
    starts = split["validation_starts"]
    if (spec["device"] != "cpu" or spec["phase"] != "validation" or section["data_csv"] is not None
            or section["universe_csv"] is not None or not section["end"] == split["test_start"] == _DEVELOPMENT_END
            or len(starts) != 2 or not section["start"] < starts[0] < starts[1] < _DEVELOPMENT_END
            or (encoder["window"], encoder["patch"], encoder["channels"]) != (_WINDOW, _PATCH, ["r1"])
            or spec["intervention"]["patch_index"] != _WINDOW // _PATCH - 2):
        raise ValueError("Use the two development folds and the frozen market-only patch layout")
    if cached_only:
        folder = cache / f"coinmetrics-{_SNAPSHOT}"
        missing = [asset for asset in section["assets"] if not (folder / f"{asset}.csv").is_file()]
        if missing:
            raise ValueError(f"The frozen local price cache is missing: {', '.join(missing)}")
    data = _market(config, cache, "validation")
    if _digest(data.manifest) != spec["price_manifest_sha256"]:
        raise ValueError("The price cache differs from the frozen Coin Metrics manifest")
    minimum = section["min_assets"]
    calendar = data.dates >= np.datetime64(section["start"], "D")
    assets_by_date, excluded = {}, {}
    for day in np.flatnonzero(calendar):
        values, observed = _inputs(data, int(day))
        score, count = _rotation_label(values, observed, minimum)
        name = str(data.dates[day])
        if score is None:
            excluded[name] = "insufficient_assets" if count < minimum else "constant_patch_returns"
        else:
            assets_by_date[name] = count

    coverage = {}
    eval_entries = []
    pretrain_count, probe_count = spec["pretraining"]["train_dates"], spec["probe"]["train_dates"]
    if not 0 < probe_count <= pretrain_count:
        raise ValueError("Probe dates must be a nonempty subset of pretraining dates")
    for start, stop in zip(starts, [*starts[1:], split["test_start"]], strict=True):
        train = [day for day in assets_by_date if day < start][-pretrain_count:]
        evaluate = [day for day in assets_by_date if start <= day < stop]
        calendar_count = (date.fromisoformat(stop) - date.fromisoformat(start)).days
        eval_entries.extend((start, day, None) for day in evaluate)
        coverage[start] = {"stop_exclusive": stop, "pretraining_dates": train, "probe_dates": train[-probe_count:],
                           "evaluation_dates": evaluate, "evaluation_calendar_days": calendar_count,
                           "evaluation_assets_min": min((assets_by_date[day] for day in evaluate), default=None),
                           "excluded_evaluation_dates": {day: reason for day, reason in excluded.items() if start <= day < stop},
                           "passed": (len(train) == pretrain_count
                                      and len(evaluate) >= calendar_count * spec["gates"]["min_evaluation_coverage"])}
    block = spec["inference"]["block_length"]
    segments = _segments(eval_entries)
    blocks = sum(len(segment) // block for segment in segments)
    fixed_dates = sum(len(segment) for segment in segments if len(segment) <= block)
    passed = all(item["passed"] for item in coverage.values()) and blocks >= spec["inference"]["min_blocks"] and not fixed_dates
    audit = {"phase": "coverage_only", "claim_scope": spec["claim_scope"], "status": "pass" if passed else "inconclusive",
             "experiment_sha256": _digest(spec), "price_manifest_sha256": spec["price_manifest_sha256"],
             "folds": coverage, "equivalent_blocks": blocks, "fixed_dates": fixed_dates,
             "expected_runs": [], "completed_runs": []}
    return data, audit


def audit_rotation(spec: dict, cache: Path) -> dict:
    """Check the frozen development sample inventory from the existing price cache."""
    _, audit = _prepare_rotation(spec, cache, cached_only=True)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_rotation(_read_json(args.spec), args.cache)
    if args.output.exists() and _read_json(args.output) != report:
        raise ValueError("Use a new path for a different frozen audit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, report)
    for fold, coverage in report["folds"].items():
        print(f"[qwen-research] {fold}: {len(coverage['pretraining_dates'])} pretraining, "
              f"{len(coverage['probe_dates'])} probe, {len(coverage['evaluation_dates'])} evaluation dates", flush=True)
    print(f"[qwen-research] Rotation audit: {report['status']}, {report['equivalent_blocks']} equivalent blocks", flush=True)
    if report["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
