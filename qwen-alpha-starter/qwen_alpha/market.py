"""Daily point-in-time market panels and realized forward RankIC samples."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np


FEATURES = (
    "r1", "r5", "r20", "vol20", "drawdown20", "market_r1", "relative_r1",
    "cross_section_rank_r1",
)
_SNAPSHOT = "f1a36afb962731c387bb03982758ab0103063da5"
_SNAPSHOT_URL = f"https://raw.githubusercontent.com/coinmetrics/data/{_SNAPSHOT}"
_EPOCH = date(1970, 1, 1)
_NS_PER_SECOND = 1_000_000_000
_SECONDS_PER_DAY = 86_400
_NS_PER_DAY = _SECONDS_PER_DAY * _NS_PER_SECOND
_LOOKBACK = 20
_ENTRY = 1
_EXIT = 6
_DIVISION_FLOOR = 1e-12
_TIMESTAMP = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})[T ](?P<hour_minute>\d{2}:\d{2})"
    r"(?::(?P<second>\d{2})(?:[.,](?P<fraction>\d{1,9}))?)?"
    r"(?P<offset>Z|[+-]\d{2}:?\d{2})?"
)
_DESCRIPTOR_FIELDS = (
    *(f"numerator_{name}" for name in FEATURES),
    *(f"denominator_{name}" for name in FEATURES),
    "absolute_numerator", "direction", "denominator_floor",
)


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    expression: str
    descriptor: np.ndarray
    numerator: int
    denominator: int | None
    absolute: bool
    direction: int
    descriptor_fields: tuple[str, ...] = _DESCRIPTOR_FIELDS


_CandidateExtension = Callable[
    [np.ndarray, np.ndarray, np.ndarray, tuple[Candidate, ...], np.ndarray, np.ndarray],
    tuple[tuple[Candidate, ...], np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class MarketSamples:
    day: np.ndarray
    factor: np.ndarray
    target: np.ndarray
    asset_count: np.ndarray
    label_end: np.ndarray
    label_available: np.ndarray


@dataclass(frozen=True)
class MarketData:
    dates: np.ndarray
    decision_time: np.ndarray
    market: np.ndarray
    observed: np.ndarray
    alpha: np.ndarray
    alpha_observed: np.ndarray
    candidates: tuple[Candidate, ...]
    assets: tuple[str, ...]
    manifest: dict
    window: int
    samples: MarketSamples
    close: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class _Price:
    day: int
    asset: int
    available: int
    value: float


@dataclass(frozen=True, slots=True)
class _Membership:
    day: int
    asset: int
    available: int
    eligible: bool

    @property
    def activation(self) -> int:
        return max(self.day * _NS_PER_DAY, self.available)


def _candidate(name, family, expression, numerator, *, denominator=None, absolute=False, direction=1):
    numerator_index = FEATURES.index(numerator)
    denominator_index = FEATURES.index(denominator) if denominator is not None else None
    descriptor = np.zeros(len(_DESCRIPTOR_FIELDS), dtype=np.float32)
    descriptor[numerator_index] = 1
    if denominator_index is not None:
        descriptor[len(FEATURES) + denominator_index] = 1
    descriptor[-3:] = (absolute, direction, _DIVISION_FLOOR if denominator_index is not None else 0)
    descriptor.setflags(write=False)
    return Candidate(name, family, expression, descriptor, numerator_index, denominator_index,
                     absolute, direction)


_CANDIDATES = (
    _candidate("momentum_5", "momentum", "rank_cs(r5)", "r5"),
    _candidate("momentum_20", "momentum", "rank_cs(r20)", "r20"),
    _candidate("risk_adjusted_momentum_20", "momentum", "rank_cs(safe_div(r20,vol20))",
               "r20", denominator="vol20"),
    _candidate("low_volatility_20", "realized_volatility", "rank_cs(neg(vol20))", "vol20",
               direction=-1),
    _candidate("shallow_drawdown_20", "drawdown", "rank_cs(drawdown20)", "drawdown20"),
    _candidate("near_market_1", "market_deviation", "rank_cs(neg(abs(relative_r1)))",
               "relative_r1", absolute=True, direction=-1),
)


def _day(value: str) -> int:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"expected a UTC date in YYYY-MM-DD format, got {value!r}")
    return (date.fromisoformat(value) - _EPOCH).days


def _utc_nanoseconds(value: str, *, require_offset: bool) -> int:
    parts = _TIMESTAMP.fullmatch(value)
    if not parts:
        raise ValueError(f"expected an ISO timestamp with at most nine fractional digits, got {value!r}")
    whole = f"{parts['date']}T{parts['hour_minute']}:{parts['second'] or '00'}"
    offset = parts["offset"]
    if offset is None and require_offset:
        raise ValueError("available_at must include an explicit UTC offset or Z")
    if offset is not None:
        whole += "+00:00" if offset == "Z" else f"{offset[:3]}:{offset[-2:]}"
    instant = datetime.fromisoformat(whole)
    if offset is not None:
        instant = instant.astimezone(timezone.utc)
    days = (instant.date() - _EPOCH).days
    seconds = instant.hour * 3600 + instant.minute * 60 + instant.second
    fraction = int((parts["fraction"] or "").ljust(9, "0"))
    return days * _NS_PER_DAY + seconds * _NS_PER_SECOND + fraction


def _interval_day(value: str) -> int:
    if len(value) == 10:
        return _day(value)
    days, remainder = divmod(_utc_nanoseconds(value, require_offset=False), _NS_PER_DAY)
    if remainder:
        raise ValueError("interval_end must fall at midnight UTC")
    return days


def _csv_rows(raw: bytes, columns: tuple[str, ...], source: str):
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{source}: missing CSV columns {', '.join(sorted(missing))}")
        for row in reader:
            if any(row[column] is None for column in columns):
                raise ValueError(f"{source}:{reader.line_num}: incomplete CSV row")
            yield reader.line_num, row


def _price(value: str) -> float:
    if not value.strip():
        return math.nan
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"price must be positive and finite or blank, got {value!r}")
    return number


def _download(path: Path, url: str) -> bytes:
    if path.is_file():
        return path.read_bytes()
    for attempt in range(3):
        try:
            with urlopen(url, timeout=40) as response:
                raw = response.read()
            break
        except (URLError, ConnectionError, TimeoutError, IncompleteRead) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}):
                raise RuntimeError(f"Could not download Coin Metrics data from {url}") from exc
            time.sleep(2 ** attempt)

    # A complete file becomes visible in the cache only after the download finishes.
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(raw)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return raw


def _snapshot_prices(cache, assets, raw_start, raw_end, lag_hours):
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", asset) for asset in assets):
        raise ValueError("Coin Metrics asset IDs must contain lowercase letters, digits, underscores, or hyphens")
    folder = cache / f"coinmetrics-{_SNAPSHOT}"
    folder.mkdir(parents=True, exist_ok=True)

    def read_asset(item):
        index, asset = item
        url = f"{_SNAPSHOT_URL}/csv/{asset}.csv"
        raw = _download(folder / f"{asset}.csv", url)
        records = []
        for line, row in _csv_rows(raw, ("time", "PriceUSD"), url):
            try:
                # PriceUSD names the start of the interval ending at the reported close.
                day = _day(row["time"]) + 1
                if raw_start <= day < raw_end:
                    value = _price(row["PriceUSD"])
                    if math.isfinite(value):
                        available = day * _NS_PER_DAY + lag_hours * 3600 * _NS_PER_SECOND
                        records.append(_Price(day, index, available, value))
            except ValueError as exc:
                raise ValueError(f"{url}:{line}: {exc}") from exc
        return records, {
            "asset": asset, "url": url, "sha256": hashlib.sha256(raw).hexdigest(),
            "price_field": "PriceUSD", "interval_end_day_offset": 1,
        }

    prices = []
    files = []
    with ThreadPoolExecutor(max_workers=min(8, len(assets))) as pool:
        for records, metadata in pool.map(read_asset, enumerate(assets)):
            prices.extend(records)
            files.append(metadata)
    source = {
        "kind": "coin_metrics_audit_snapshot",
        "revision": _SNAPSHOT,
        "license": "CC BY-NC 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "license_evidence_url": f"https://github.com/coinmetrics/data/blob/{_SNAPSHOT}/README.md#license",
        "price": "Daily closing PriceUSD. The vendor date is the UTC interval start, one day before interval_end.",
        "timing_evidence_url": "https://docs.coinmetrics.io/service-and-support/faqs#what-timestamp-conventions-does-coin-metrics-use",
        "assumed_publication_lag_hours": lag_hours,
        "availability": "interval_end plus the assumed publication lag. Blank prices are absent.",
        "vintage": "The pinned audit snapshot has a single value per interval. Historical releases, revisions and actual publication times cannot be reconstructed; this is not a certified point-in-time price archive.",
        "files": files,
    }
    return prices, source


def _custom_prices(path, asset_indices, raw_start, raw_end):
    raw = path.read_bytes()
    records = []
    columns = ("asset", "interval_end", "available_at", "price")
    for line, row in _csv_rows(raw, columns, str(path)):
        asset = asset_indices.get(row["asset"].strip())
        if asset is None:
            continue
        try:
            day = _interval_day(row["interval_end"].strip())
            if not raw_start <= day < raw_end:
                continue
            available = _utc_nanoseconds(row["available_at"].strip(), require_offset=True)
            if available < day * _NS_PER_DAY:
                raise ValueError("available_at precedes interval_end")
            records.append(_Price(day, asset, available, _price(row["price"])))
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    return records, {
        "kind": "custom_csv",
        "files": [{"sha256": hashlib.sha256(raw).hexdigest()}],
        "price": "Daily closing price supplied by the user. Interval ends must be UTC midnight.",
        "availability": "User-supplied available_at with an explicit offset, inclusive at the cutoff. Blank price rows mark that vintage missing.",
        "vintage": "Historical correctness requires the file to contain all relevant price vintages with accurate publication times. Licenses and provenance are supplied by the data provider.",
    }


def _membership(path, asset_indices, raw_end):
    if path is None:
        return [], {
            "kind": "fixed_convenience_universe",
            "policy": "Every configured asset is eligible at each decision. Missing prices are handled separately. The convenience list is not a historical listing archive and may reflect selection or survivorship bias.",
        }
    raw = path.read_bytes()
    events = []
    seen = set()
    columns = ("asset", "effective_date", "available_at", "eligible")
    booleans = {"true": True, "false": False, "1": True, "0": False}
    for line, row in _csv_rows(raw, columns, str(path)):
        asset = asset_indices.get(row["asset"].strip())
        if asset is None:
            continue
        try:
            day = _day(row["effective_date"].strip())
            if day >= raw_end:
                continue
            available = _utc_nanoseconds(row["available_at"].strip(), require_offset=True)
            value = row["eligible"].strip().lower()
            if value not in booleans:
                raise ValueError(f"eligible must be 1, 0, true, or false, got {value!r}")
            key = (day, asset, available)
            if key in seen:
                raise ValueError("duplicate membership revision for asset, effective_date, available_at")
            seen.add(key)
            events.append(_Membership(day, asset, available, booleans[value]))
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    events.sort(key=lambda event: event.activation)
    return events, {
        "kind": "point_in_time_membership_csv",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "policy": "Initially ineligible. At each decision use the latest effective date on or before the panel date that was published by the cutoff, then the latest revision of that effective date.",
    }


def _ranks(values):
    """Average ranks, starting at one; equality uses the supplied floating-point values."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    bounds = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1, len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((bounds[:-1] + bounds[1:] + 1) / 2, np.diff(bounds))
    return ranks


def _rank_channel(values, valid, output, observed):
    count = np.count_nonzero(valid)
    if count >= 2:
        output[valid] = (_ranks(values[valid]) - 1) / (count - 1)
        observed[valid] = True


def _log_return(after, before):
    # Compute the ratio first so identical represented ratios produce exact rank ties.
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        result = np.log(after / before)
    extreme = ~np.isfinite(result) & np.isfinite(after) & np.isfinite(before)
    result[extreme] = np.log(after[extreme]) - np.log(before[extreme])
    return result


def _market_row(prices, eligible, output, observed):
    last = prices[-1]
    r1 = _log_return(last, prices[-2])
    valid_r1 = eligible & np.isfinite(r1)
    output[valid_r1, 0] = r1[valid_r1]
    observed[valid_r1, 0] = True
    for channel, lookback in enumerate((5, 20), start=1):
        before = prices[-1 - lookback]
        valid = eligible & np.isfinite(last) & np.isfinite(before)
        output[valid, channel] = _log_return(last[valid], before[valid])
        observed[valid, channel] = True

    complete = eligible & np.all(np.isfinite(prices), axis=0)
    trailing = prices[:, complete]
    output[complete, 3] = np.std(_log_return(trailing[1:], trailing[:-1]), axis=0, ddof=0)
    observed[complete, 3] = True

    drawdown_prices = prices[-20:]
    complete = eligible & np.all(np.isfinite(drawdown_prices), axis=0)
    output[complete, 4] = last[complete] / drawdown_prices[:, complete].max(axis=0) - 1
    observed[complete, 4] = True

    if np.any(valid_r1):
        returns = r1[valid_r1]
        mean = returns.mean()
        output[eligible, 5] = mean
        observed[eligible, 5] = True
        output[valid_r1, 6] = returns - mean
        observed[valid_r1, 6] = True
        _rank_channel(output[:, 0], valid_r1, output[:, 7], observed[:, 7])


def _alpha_row(market, observed, alpha, alpha_observed):
    for factor, candidate in enumerate(_CANDIDATES):
        numerator = market[:, candidate.numerator].astype(np.float64)
        valid = observed[:, candidate.numerator]
        if candidate.absolute:
            numerator = np.abs(numerator)
        if candidate.denominator is not None:
            denominator = market[:, candidate.denominator].astype(np.float64)
            valid = valid & observed[:, candidate.denominator] & (np.abs(denominator) >= _DIVISION_FLOOR)
            np.divide(numerator, denominator, out=numerator, where=valid)
        _rank_channel(numerator * candidate.direction, valid, alpha[:, factor], alpha_observed[:, factor])


def _panels(prices, memberships, fixed_universe, raw_start, panel_start, raw_end, decision_seconds, assets, close):
    panel_days = len(decision_seconds)
    current = np.full((raw_end - raw_start, assets), np.nan, dtype=np.float64)
    first = np.full_like(current, np.nan)
    first_available = np.zeros(current.shape, dtype=np.int64)
    prices.sort(key=lambda record: (record.available, record.day, record.asset))
    previous = None
    for record in prices:
        if previous is not None and (record.available, record.day, record.asset) == (
            previous.available, previous.day, previous.asset
        ):
            raise ValueError("duplicate price revision for asset, interval_end, available_at")
        previous = record
        cell = (record.day - raw_start, record.asset)
        if math.isfinite(record.value) and not np.isfinite(first[cell]):
            first[cell] = record.value
            # Ceil to seconds so a fractional-second release cannot mature early.
            first_available[cell] = (record.available + _NS_PER_SECOND - 1) // _NS_PER_SECOND

    market = np.zeros((panel_days, assets, len(FEATURES)), dtype=np.float32)
    observed = np.zeros(market.shape, dtype=bool)
    alpha = np.zeros((panel_days, assets, len(_CANDIDATES)), dtype=np.float32)
    alpha_observed = np.zeros(alpha.shape, dtype=bool)
    membership = np.zeros((panel_days, assets), dtype=bool)
    eligible = np.full(assets, fixed_universe, dtype=bool)
    latest = [None] * assets
    next_price = next_member = 0
    for index, second in enumerate(decision_seconds):
        cutoff = int(second) * _NS_PER_SECOND
        while next_price < len(prices) and prices[next_price].available <= cutoff:
            record = prices[next_price]
            current[record.day - raw_start, record.asset] = record.value
            next_price += 1
        while next_member < len(memberships) and memberships[next_member].activation <= cutoff:
            event = memberships[next_member]
            key = event.day, event.available
            if latest[event.asset] is None or key > latest[event.asset]:
                eligible[event.asset] = event.eligible
                latest[event.asset] = key
            next_member += 1
        membership[index] = eligible
        row = panel_start + index - raw_start
        if close is not None:
            np.copyto(close[index], current[row], where=eligible)
        _market_row(current[row - _LOOKBACK:row + 1], eligible, market[index], observed[index])
        _alpha_row(market[index], observed[index], alpha[index], alpha_observed[index])
    offset = panel_start - raw_start
    return market, observed, alpha, alpha_observed, membership, first[offset:], first_available[offset:]


def _sample_rows(start_index, dates, alpha, observed, membership, first, first_available,
                 min_assets, candidates):
    counts = [{
        "name": candidate.name, "dates_evaluated": 0, "eligible_asset_rows": 0,
        "missing_signal": 0, "missing_entry_only": 0, "missing_exit_only": 0,
        "missing_both_endpoints": 0, "invalid_min_assets": 0,
        "invalid_constant_input": 0, "valid_samples": 0,
    } for candidate in candidates]
    days, factors, targets, sizes, ends, maturity = [], [], [], [], [], []
    for day in range(start_index, len(dates) - _EXIT):
        eligible = membership[day]
        entry, exit = day + _ENTRY, day + _EXIT
        entry_valid, exit_valid = np.isfinite(first[entry]), np.isfinite(first[exit])
        endpoints = entry_valid & exit_valid
        returns = np.zeros(len(eligible), dtype=np.float64)
        returns[endpoints] = _log_return(first[exit, endpoints], first[entry, endpoints])
        for factor, report in enumerate(counts):
            has_signal = eligible & observed[day, :, factor]
            use = has_signal & endpoints
            count = int(np.count_nonzero(use))
            report["dates_evaluated"] += 1
            report["eligible_asset_rows"] += int(np.count_nonzero(eligible))
            report["missing_signal"] += int(np.count_nonzero(eligible & ~has_signal))
            report["missing_entry_only"] += int(np.count_nonzero(has_signal & ~entry_valid & exit_valid))
            report["missing_exit_only"] += int(np.count_nonzero(has_signal & entry_valid & ~exit_valid))
            report["missing_both_endpoints"] += int(np.count_nonzero(has_signal & ~entry_valid & ~exit_valid))
            if count < min_assets:
                report["invalid_min_assets"] += 1
                continue
            a = _ranks(alpha[day, use, factor])
            r = _ranks(returns[use])
            a -= a.mean()
            r -= r.mean()
            norm = np.linalg.norm(a) * np.linalg.norm(r)
            if norm == 0:
                report["invalid_constant_input"] += 1
                continue
            report["valid_samples"] += 1
            known = max(first_available[entry, use].max(), first_available[exit, use].max())
            days.append(day)
            factors.append(factor)
            targets.append(np.clip(np.dot(a, r) / norm, -1, 1))
            sizes.append(count)
            ends.append(dates[exit])
            maturity.append(int(known))
    samples = MarketSamples(
        day=np.asarray(days, dtype=np.int64), factor=np.asarray(factors, dtype=np.int64),
        target=np.asarray(targets, dtype=np.float32), asset_count=np.asarray(sizes, dtype=np.int64),
        label_end=np.asarray(ends, dtype="datetime64[s]"),
        label_available=np.asarray(maturity, dtype="datetime64[s]"),
    )
    return samples, {
        "formula": "Spearman(alpha[t], log(P[t+6] / P[t+1]))",
        "entry_offset_observations": _ENTRY,
        "exit_offset_observations": _EXIT,
        "eligibility": "Freeze membership and the factor signal at t. Use the first published nonblank price for both endpoints. Available-case evaluation excludes missing signals or endpoints; subsequent eligibility, delisting and publication delays do not alter t membership. Missing delisting returns are never imputed.",
        "missing_counts": "Per candidate and signal date, count missing signals among eligible assets first, then partition endpoint omissions among eligible assets with a signal. A missing endpoint means the source has no published nonblank price there. Exit endpoints outside the source bound are counted separately by date and are never evaluated.",
        "maturity": "Latest first-price publication time across both endpoints of all assets used, rounded up to whole UTC seconds. Publications can follow the exclusive interval-end bound.",
        "minimum_assets": min_assets,
        "undefined": "Omit samples with fewer than minimum_assets or a constant matched signal or return cross section.",
        "dates_outside_source_bound": min(_EXIT, len(dates) - start_index),
        "valid_samples": len(samples.day),
        "per_candidate": counts,
    }


def prepare_market(
    *, cache: Path, data_csv: Path | None, universe_csv: Path | None, assets: Sequence[str],
    start: str, end: str, decision_hour: int, snapshot_lag_hours: int, window: int, min_assets: int,
    extend_candidates: _CandidateExtension | None = None,
    include_close: bool = False,
) -> MarketData:
    """Build frozen daily panels and optionally extend the signals before creating labels."""
    assets = tuple(assets)
    if not assets or any(not isinstance(asset, str) or not asset or asset.strip() != asset for asset in assets):
        raise ValueError("assets must contain nonempty asset IDs without surrounding whitespace")
    asset_indices = {asset: index for index, asset in enumerate(assets)}
    if len(asset_indices) != len(assets):
        raise ValueError("assets must be unique")
    for name, value, minimum in (
        ("decision_hour", decision_hour, 0), ("snapshot_lag_hours", snapshot_lag_hours, 0),
        ("window", window, 1), ("min_assets", min_assets, 2),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer at least {minimum}")
    if decision_hour >= 24:
        raise ValueError("decision_hour must be within the UTC day")
    modeled_start, raw_end = _day(start), _day(end)
    if modeled_start >= raw_end:
        raise ValueError("start must precede end")
    panel_start = modeled_start - window + 1
    raw_start = panel_start - _LOOKBACK
    days = np.arange(panel_start, raw_end, dtype=np.int64)
    dates = days.astype("datetime64[D]")
    decision_seconds = days * _SECONDS_PER_DAY + decision_hour * 3600
    decision_time = decision_seconds.astype("datetime64[s]")

    if data_csv is None:
        prices, source = _snapshot_prices(Path(cache), assets, raw_start, raw_end, snapshot_lag_hours)
    else:
        prices, source = _custom_prices(Path(data_csv), asset_indices, raw_start, raw_end)
    memberships, universe = _membership(None if universe_csv is None else Path(universe_csv), asset_indices, raw_end)
    close = np.full((len(dates), len(assets)), np.nan, dtype=np.float64) if include_close else None
    source["universe"] = universe
    market, observed, alpha, alpha_observed, membership, first, first_available = _panels(
        prices, memberships, universe_csv is None, raw_start, panel_start, raw_end,
        decision_seconds, len(assets), close,
    )
    candidates = _CANDIDATES
    if extend_candidates is not None:
        candidates, alpha, alpha_observed = extend_candidates(
            market, observed, membership, candidates, alpha, alpha_observed,
        )
    samples, labels = _sample_rows(window - 1, dates, alpha, alpha_observed, membership,
                                  first, first_available, min_assets, candidates)
    inventory = [{"name": c.name, "family": c.family, "expression": c.expression,
                  "descriptor": c.descriptor.tolist()} for c in candidates]
    if extend_candidates is not None:
        for record, candidate in zip(inventory, candidates):
            record["direction"] = candidate.direction
    manifest = {
        "schema_version": 1,
        "source": source,
        "assets": list(assets),
        "universe": universe,
        "calendar": {
            "frequency": "daily, including weekends and missing days",
            "timezone": "UTC",
            "modeled_start": start,
            "panel_start": str(dates[0]),
            "source_start": str(np.datetime64(raw_start, "D")),
            "source_end_exclusive": end,
            "price_revision_records": len(prices),
            "membership_revision_records": len(memberships),
            "decision_hour_utc": decision_hour,
            "window": window,
            "feature_lookback_days": _LOOKBACK,
        },
        "features": {
            "channels": list(FEATURES),
            "availability": "Each row uses the newest price revision published at or before its own cutoff for intervals ending at or before that row's date. The finished row is frozen. Ineligible or unobserved channel cells are zero with a false mask.",
            "returns": "Log price ratios at one, five and twenty daily lags; requires both endpoints.",
            "vol20": "Population standard deviation (ddof=0) of 20 consecutive one-day log returns; requires 21 closes.",
            "drawdown20": "Current close divided by the maximum of the 20 daily closes including today, minus one; requires all 20 closes.",
            "market_r1": "Equal-weight mean across eligible assets with an observed r1; shared by all eligible assets whenever at least one r1 is known.",
        },
        "ranks": {
            "tie_method": "average ranks; exact floating-point equality, without tolerance or rounding",
            "cross_section": "Scale average ranks to [0, 1]; eligible observed assets only, at least two. Constant inputs give tied ranks of 0.5.",
            "precision": "Price math and return ranks use float64. Cross-sectional r1 ranks use the stored float32 r1 channel. Candidate formulas use the stored float32 channels evaluated in float64 and their ranks are stored in float32; Spearman uses those stored ranks and computes correlation in float64.",
        },
        "factor_inventory": inventory,
        "factor_inventory_sha256": hashlib.sha256(json.dumps(
            inventory, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        "descriptor_fields": list(candidates[0].descriptor_fields),
        "factor_policy": {
            "orientation": "Fixed in code before observing outcomes. Candidate ranks use only the eight current-day channels. Momentum horizon and risk-adjustment variants share one family.",
            "safe_division_floor": _DIVISION_FLOOR,
        },
        "labels": labels,
    }
    if extend_candidates is not None:
        manifest["factor_policy"].update({
            "orientation": "Fixed in code before observing outcomes. Candidate formulas use only current and frozen past market rows.",
            "trailing_windows": "Ranges t-a:t include both endpoints and use consecutive calendar rows. Each input must be observed and finite. Standard deviation, variance, covariance and z-scores use population moments.",
            "scope": "Scale each candidate across current eligible assets with a valid score. Store zero with a false mask for all other cells and when fewer than two scores are valid.",
            "family_grouping": "Variants of a signal, including sign, horizon and risk adjustment, retain their family.",
            "division": "The denominator must be finite with magnitude at least safe_division_floor. Correlation uses the product of the two population standard deviations.",
        })
    return MarketData(dates, decision_time, market, observed, alpha, alpha_observed,
                      candidates, assets, manifest, window, samples, close)
