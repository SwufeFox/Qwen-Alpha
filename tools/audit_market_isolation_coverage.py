"""Audit local Coin Metrics snapshot coverage without constructing targets or scoring models."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from hashlib import sha256
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen-alpha-starter"))
from qwen_alpha.market import _csv_rows, _price
from qwen_alpha.rankic import _read_json, _write_json


RETURN_WINDOW = 60
QUESTION_WINDOW = 10


def _endpoint(days: list[date], start: date, stop: date, rules: dict) -> dict:
    segments: list[int] = []
    previous = None
    for day in days:
        if previous is None or (day - previous).days != 1:
            segments.append(0)
        segments[-1] += 1
        previous = day
    block_days = rules["block_days"]
    blocks = sum(length // block_days for length in segments)
    fraction = len(days) / (stop - start).days
    return {
        "eligible_dates": [day.isoformat() for day in days],
        "coverage_fraction": fraction,
        "contiguous_run_lengths": segments,
        "equivalent_blocks": blocks,
        "pass": (fraction >= rules["min_calendar_fraction"] and blocks >= rules["min_equivalent_blocks"]
                 and all(length > block_days for length in segments)),
    }


def audit(spec_path: Path, snapshot: Path, revision: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or snapshot.name != f"coinmetrics-{revision}":
        raise ValueError("Use a local coinmetrics-<revision> folder and a full lowercase commit SHA")
    spec = _read_json(spec_path)
    assets = spec["model"]["asset_universe"]
    parent_path = spec_path.parent.parent / "market-rotation-rebuild-01" / "report.json"
    expected = spec["model"]["inputs_sha256"]["market-rotation-rebuild-01/report.json"]
    if sha256(parent_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Frozen price contract checksum mismatch")
    price = _read_json(parent_path)["config"]["price_config"]["data"]
    if price["assets"] != assets or price["data_csv"] is not None or price["universe_csv"] is not None:
        raise ValueError("Use the frozen fixed-universe Coin Metrics contract")
    start = date.fromisoformat(spec["window"]["first_date"])
    stop = date.fromisoformat(spec["window"]["stop_exclusive"])
    if (stop - start).days != spec["window"]["calendar_days"]:
        raise ValueError("Frozen calendar length differs from the date window")

    earliest_close = start - timedelta(days=RETURN_WINDOW)
    available: dict[date, set[str]] = {}
    last_interval_end = None
    files = []
    for asset in assets:
        path = snapshot / f"{asset}.csv"
        raw = path.read_bytes()
        seen = set()
        for line, row in _csv_rows(raw, ("time", "PriceUSD"), str(path)):
            try:
                close = date.fromisoformat(row["time"]) + timedelta(days=1)
                if close in seen:
                    raise ValueError("Duplicate interval in frozen snapshot")
                seen.add(close)
                if earliest_close <= close < stop and math.isfinite(_price(row["PriceUSD"])):
                    available.setdefault(close, set()).add(asset)
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
        last = max(seen, default=None)
        if last is not None and (last_interval_end is None or last > last_interval_end):
            last_interval_end = last
        files.append({"asset": asset, "sha256": sha256(raw).hexdigest(),
                      "last_interval_end": last.isoformat() if last else None})
    report = {"phase": "coverage_only", "task_id": spec["task_id"], "claim_scope": "data availability",
              "protocol_sha256": sha256(spec_path.read_bytes()).hexdigest(), "snapshot_revision": revision,
              "files": files, "latest_interval_end": last_interval_end.isoformat() if last_interval_end else None,
              "window": spec["window"]}
    if last_interval_end is None or last_interval_end < stop - timedelta(days=1):
        return {**report, "status": "awaiting_full_window"}

    days = [start + timedelta(days=i) for i in range((stop - start).days)]
    rules = spec["coverage"]
    endpoints: dict[str, list[date]] = {"natural": [], "complete_stress": [], "missing_stress": []}
    # Ten consecutive one-day return masks require eleven consecutive closes.
    # A same-day close is unavailable when the contractual lag exceeds the decision hour.
    if price["snapshot_lag_hours"] <= price["decision_hour"]:
        for day in days:
            common = set(assets)
            for offset in range(QUESTION_WINDOW + 1):
                common.intersection_update(available.get(day - timedelta(days=offset), ()))
            n_common = len(common)
            if n_common >= rules["natural_min_ten_day_common_assets"]:
                endpoints["natural"].append(day)
            if n_common == rules["complete_stress_required_assets"]:
                endpoints["complete_stress"].append(day)
            # The frozen stress intervention masks two distinct common assets.
            if n_common - 2 >= rules["missing_stress_min_ten_day_common_assets_after_mask"]:
                endpoints["missing_stress"].append(day)
    checks = {name: _endpoint(dates, start, stop, rules) for name, dates in endpoints.items()}
    return {**report, "status": "pass" if all(check["pass"] for check in checks.values()) else "insufficient_coverage",
            "endpoints": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=Path("experiments/market-understanding/specs/market-query-isolation-forward-01.json"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.spec, args.snapshot, args.revision)
    _write_json(args.output, result)
    print(f"[qwen-coverage] {result['status']}")
    if result["status"] != "pass":
        sys.exit(1)


if __name__ == "__main__":
    main()
