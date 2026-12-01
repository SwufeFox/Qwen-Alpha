"""Replay the paired natural and asset-permutation endpoints of the rotation study."""
from __future__ import annotations

from datetime import date
from functools import partial
from math import isclose, isfinite
from operator import index

import numpy as np

from .reporting import _bootstrap, _interval, _segments
from .research_market_rotation import _intervention_terms


CONTROL_ARMS = ("temporal_cross_full", "temporal_cross_last", "cross_temporal_last")
PANEL_CONTROL_ARMS = ("panel_neither", "panel_cs_only", "panel_bi_only", "panel_cs_and_bi")
_FROZEN_ARMS = ("random", "pretrained")


def _integer(value, field):
    try:
        if not isinstance(value, (bool, np.bool_)):
            return int(value) if isinstance(value, str) else index(value)
    except (TypeError, ValueError):
        pass
    raise ValueError(f"Invalid integer in rotation field {field!r}: {value!r}")


def _asset_count(row, settings):
    count = _integer(row.get("assets"), "assets")
    if not settings["min_assets"] <= count <= len(settings["assets"]):
        raise ValueError(f"Invalid rotation asset count at {row.get('date')}: {count}")
    return count


def _score(row, field):
    value = row.get(field)
    try:
        if not isinstance(value, (bool, np.bool_)):
            number = float(value)
            if -1 <= number <= 1:
                return number
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"Invalid rotation {field} at {row.get('date')}: {value!r}")


def _evaluation_key(row, stops):
    fold, day = row.get("fold"), row.get("date")
    try:
        if (fold in stops and date.fromisoformat(day).isoformat() == day
                and fold <= day < stops[fold]):
            return fold, day
    except (TypeError, ValueError):
        pass
    raise ValueError(f"Invalid rotation evaluation fold or date: {(fold, day)!r}")


def _panels(natural, permutations, stops, asset_settings, draws, arms=_FROZEN_ARMS):
    fields = ("target", *arms)
    original_fields = tuple(f"original_{field}" for field in fields)
    reference = {}
    for row in natural:
        key = _evaluation_key(row, stops)
        if key in reference:
            raise ValueError(f"Duplicate natural rotation row at {key}")
        reference[key] = (_asset_count(row, asset_settings), *(
            _score(row, field) for field in (*fields, "median")
        ))

    shuffled = {key: {} for key in reference}
    for row in permutations:
        key = _evaluation_key(row, stops)
        draw = _integer(row.get("permutation"), "permutation")
        original = (_asset_count(row, asset_settings), *(
            _score(row, field) for field in original_fields
        ))
        if key not in reference or original != reference[key][:-1]:
            raise ValueError(f"Permutation reference differs from the natural rotation row at {key}")
        if not 0 <= draw < draws or draw in shuffled[key]:
            raise ValueError(f"Unexpected or duplicate rotation permutation {draw} at {key}")
        shuffled[key][draw] = tuple(_score(row, field) for field in fields)

    keys = sorted(reference)
    for key in keys:
        if len(shuffled[key]) != draws:
            raise ValueError(f"Missing rotation permutations at {key}")
    values = np.asarray([reference[key][1:] for key in keys], dtype=np.float64).reshape(-1, len(fields) + 1)
    permuted = np.asarray([[shuffled[key][draw] for draw in range(draws)] for key in keys],
                          dtype=np.float64).reshape(-1, draws, len(fields))
    return keys, values, permuted


def _paired_means(terms, segments, settings, min_blocks):
    if not segments:
        return (None, None), None
    means = terms[[i for segment in segments for _, _, i in segment]].mean(axis=0).tolist()
    block = settings["block_length"]
    if (settings["replicates"] < 2 or any(len(segment) <= block for segment in segments)
            or sum(len(segment) // block for segment in segments) < min_blocks):
        return means, None
    losses = [[(fold, day, terms[i]) for fold, day, i in segment] for segment in segments]
    return means, _bootstrap(losses, block, settings["replicates"], settings["seed"], 1.0)


def _ratio(numerator, denominator):
    if denominator is None or denominator <= 0:
        return None
    value = numerator / denominator
    return value if isfinite(value) else None


def _ratio_interval(numerators, denominators):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratios = numerators / denominators
    return _interval(ratios) if np.isfinite(ratios).all() else None


def _natural_summary(terms, segments, settings, min_blocks, *, model_field="pretrained_mae"):
    (baseline, model), samples = _paired_means(terms, segments, settings, min_blocks)
    gain = baseline - model if baseline is not None else None
    result = {"baseline_mae": baseline, model_field: model, "absolute_improvement": gain,
              "relative_improvement": _ratio(gain, baseline), "absolute_ci": None, "ci": None}
    if samples is not None:
        base_draws, model_draws = samples
        gain_draws = base_draws - model_draws
        result.update(absolute_ci=_interval(gain_draws), ci=_ratio_interval(gain_draws, base_draws))
    return result


def _intervention_summary(terms, segments, settings, min_blocks):
    losses, tracking = terms
    (zero, model), loss_samples = _paired_means(losses, segments, settings, min_blocks)
    (covariance, variance), tracking_samples = _paired_means(tracking, segments, settings, min_blocks)
    result = {"zero_mae": zero, "model_mae": model, "mae_gain": zero - model if zero is not None else None,
              "mae_gain_ci": None, "tracking_slope": _ratio(covariance, variance), "tracking_slope_ci": None}
    if loss_samples is not None:
        result["mae_gain_ci"] = _interval(loss_samples[0] - loss_samples[1])
        result["tracking_slope_ci"] = _ratio_interval(*tracking_samples)
    return result


def _by_scope(summarize, terms, segments, fold_segments, settings):
    return {"pooled": summarize(terms, segments, settings, settings["min_blocks"]),
            "by_fold": {fold: summarize(terms, parts, settings, 1) for fold, parts in fold_segments.items()}}


def _check(group, metric, interval):
    directions = [summary[metric] for summary in group["by_fold"].values()]
    pooled = group["pooled"]
    ci = pooled[interval]
    defined = pooled[metric] is not None and ci is not None and all(value is not None for value in directions)
    return defined and ci[0] > 0 and all(value > 0 for value in directions), defined


def evaluate_rotation(natural, permutations, protocol) -> dict:
    """Validate the matched prediction panels and recompute the frozen endpoints and gates."""
    price = protocol["price_config"]
    starts = price["split"]["validation_starts"]
    stops = dict(zip(starts, [*starts[1:], price["split"]["test_start"]], strict=True))
    draws = protocol["intervention"]["permutations_per_date"]
    keys, values, permuted = _panels(natural, permutations, stops, price["data"], draws)
    segments = _segments([(fold, day, i) for i, (fold, day) in enumerate(keys)])
    fold_segments = {fold: [part for part in segments if part[0][0] == fold] for fold in starts}
    settings = protocol["inference"]

    target, random, pretrained, median = values.T
    model_loss = np.abs(target - pretrained)
    natural_result = {
        f"vs_{arm}": _by_scope(_natural_summary, np.column_stack((np.abs(target - baseline), model_loss)),
                              segments, fold_segments, settings)
        for arm, baseline in (("random", random), ("median", median))
    }

    intervention_result = {}
    for col, arm in enumerate(("random", "pretrained"), start=1):
        terms = _intervention_terms(permuted[:, :, 0], permuted[:, :, col])
        paired = (np.column_stack((terms["zero_mae"], terms["model_mae"])),
                  np.column_stack((terms["covariance"], terms["target_variance"])))
        intervention_result[arm] = _by_scope(_intervention_summary, paired, segments, fold_segments, settings)

    random_passed, random_defined = _check(natural_result["vs_random"], "relative_improvement", "ci")
    median_passed, median_defined = _check(natural_result["vs_median"], "relative_improvement", "ci")
    improvement = natural_result["vs_median"]["pooled"]["relative_improvement"]
    threshold = protocol["gates"]["min_mae_improvement_vs_median"]
    median_passed = median_passed and (improvement >= threshold or isclose(improvement, threshold, rel_tol=1e-13))
    trained = intervention_result["pretrained"]
    mae_passed, mae_defined = _check(trained, "mae_gain", "mae_gain_ci")
    slope_passed, slope_defined = _check(trained, "tracking_slope", "tracking_slope_ci")
    coverage = {fold: sum(map(len, parts)) / (date.fromisoformat(stops[fold]) - date.fromisoformat(fold)).days
                for fold, parts in fold_segments.items()}
    block = settings["block_length"]
    if any(fraction < protocol["gates"]["min_evaluation_coverage"] for fraction in coverage.values()):
        status = "coverage_only"
    elif not all((random_defined, median_defined, mae_defined, slope_defined)):
        status = "inconclusive"
    else:
        status = "pass" if all((random_passed, median_passed, mae_passed, slope_passed)) else "fail"
    gates = {"natural_vs_random": random_passed, "natural_vs_median": median_passed,
             "intervention_mae": mae_passed, "intervention_tracking": slope_passed,
             "evaluation_coverage": coverage, "equivalent_blocks": sum(len(part) // block for part in segments),
             "fixed_dates": sum(len(part) for part in segments if len(part) <= block),
             "overall": status == "pass", "status": status}
    return {"natural": natural_result, "intervention": intervention_result, "gates": gates}


def _control_contrast(terms, segments, settings, min_blocks):
    losses, tracking = terms
    (natural, permuted), loss_samples = _paired_means(losses, segments, settings, min_blocks)
    (covariance, variance), tracking_samples = _paired_means(tracking, segments, settings, min_blocks)
    return {"natural_mae_delta": natural, "permutation_mae_delta": permuted,
            "tracking_slope_delta": _ratio(covariance, variance),
            "natural_mae_delta_ci": _interval(loss_samples[0]) if loss_samples is not None else None,
            "permutation_mae_delta_ci": _interval(loss_samples[1]) if loss_samples is not None else None,
            "tracking_slope_delta_ci": _ratio_interval(*tracking_samples) if tracking_samples is not None else None}


def evaluate_rotation_control(natural, permutations, spec) -> dict:
    """Replay the supervised arms and analytic reference on the matched rotation dates."""
    protocol = spec["protocol"]
    price = protocol["price_config"]
    starts = price["split"]["validation_starts"]
    stops = dict(zip(starts, [*starts[1:], price["split"]["test_start"]], strict=True))
    spec_arms = tuple(spec["arms"])
    if spec_arms not in (CONTROL_ARMS, PANEL_CONTROL_ARMS):
        raise ValueError("Unsupported supervised rotation control arm inventory")
    arms = (*spec_arms, "analytic")
    draws = protocol["intervention"]["permutations_per_date"]
    keys, values, permuted = _panels(natural, permutations, stops, price["data"], draws, arms)
    segments = _segments([(fold, day, i) for i, (fold, day) in enumerate(keys)])
    fold_segments = {fold: [part for part in segments if part[0][0] == fold] for fold in starts}
    settings = protocol["inference"]
    block = settings["block_length"]
    coverage = {fold: sum(map(len, parts)) / (date.fromisoformat(stops[fold]) - date.fromisoformat(fold)).days
                for fold, parts in fold_segments.items()}
    coverage_passed = all(value >= protocol["gates"]["min_evaluation_coverage"] for value in coverage.values())

    def summarize(method, terms):
        return _by_scope(method, terms, segments, fold_segments, settings)

    target, median = values[:, 0], values[:, -1]
    baseline_loss = np.abs(target - median)
    natural_result, intervention_result, arm_gates = {}, {}, {}
    natural_losses, interventions = {}, {}
    threshold = protocol["gates"]["min_mae_improvement_vs_median"]
    natural_summary = partial(_natural_summary, model_field="model_mae")
    slope_min = spec["gates"]["tracking_slope_min"]
    slope_max = spec["gates"]["tracking_slope_max"]
    for col, arm in enumerate(arms, start=1):
        loss = natural_losses[arm] = np.abs(target - values[:, col])
        terms = interventions[arm] = _intervention_terms(permuted[:, :, 0], permuted[:, :, col])
        natural_result[arm] = summarize(natural_summary, np.column_stack((baseline_loss, loss)))
        intervention_result[arm] = summarize(
            _intervention_summary, (np.column_stack((terms["zero_mae"], terms["model_mae"])),
                                    np.column_stack((terms["covariance"], terms["target_variance"]))))
        if arm == "analytic":
            natural_exact = bool(len(keys) and np.allclose(target, values[:, col], rtol=0, atol=1e-12))
            permutation_exact = bool(len(keys) and np.allclose(permuted[:, :, 0], permuted[:, :, col], rtol=0, atol=1e-12))
            checks = {"natural_exact": natural_exact, "permutation_exact": permutation_exact}
            defined = bool(keys)
        else:
            median_passed, median_defined = _check(natural_result[arm], "relative_improvement", "ci")
            improvement = natural_result[arm]["pooled"]["relative_improvement"]
            median_passed = median_passed and (
                improvement >= threshold or isclose(improvement, threshold, rel_tol=1e-13))
            intervention = intervention_result[arm]
            mae_passed, mae_defined = _check(intervention, "mae_gain", "mae_gain_ci")
            slope_passed, slope_defined = _check(intervention, "tracking_slope", "tracking_slope_ci")
            slope = intervention["pooled"]["tracking_slope"]
            checks = {"natural_vs_median": median_passed, "intervention_mae": mae_passed,
                      "intervention_tracking": slope_passed,
                      "tracking_slope_in_range": slope is not None and slope_min <= slope <= slope_max}
            defined = median_defined and mae_defined and slope_defined
        if not coverage_passed:
            status = "coverage_only"
        elif not defined:
            status = "inconclusive"
        else:
            status = "pass" if all(checks.values()) else "fail"
        arm_gates[arm] = {**checks, "overall": status == "pass", "status": status}

    pairs = (
        (("endpoint_pool", "temporal_cross_last", "temporal_cross_full"),
         ("layer_order", "cross_temporal_last", "temporal_cross_last"))
        if spec_arms == CONTROL_ARMS else
        (("cs_without_bilinear", "panel_cs_only", "panel_neither"),
         ("bilinear_without_cs", "panel_bi_only", "panel_neither"),
         ("cs_given_bilinear", "panel_cs_and_bi", "panel_bi_only"),
         ("bilinear_given_cs", "panel_cs_and_bi", "panel_cs_only"))
    )
    contrasts = {}
    for name, first, second in pairs:
        left, right = interventions[first], interventions[second]
        losses = np.column_stack((natural_losses[first] - natural_losses[second],
                                  left["model_mae"] - right["model_mae"]))
        tracking = np.column_stack((left["covariance"] - right["covariance"], left["target_variance"]))
        contrasts[name] = {"arms": [first, second], **summarize(_control_contrast, (losses, tracking))}

    gates = {"by_arm": arm_gates, "evaluation_coverage": coverage,
             "equivalent_blocks": sum(len(part) // block for part in segments),
             "fixed_dates": sum(len(part) for part in segments if len(part) <= block)}
    return {"natural": natural_result, "intervention": intervention_result, "contrasts": contrasts, "gates": gates}
