"""Audit first-edition H.10 releases and freeze the matched development inventory."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


_ROOT = Path(__file__).resolve().parents[1]
_FED = "https://www.federalreserve.gov/releases/h10/"
_ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
_START = date(2021, 12, 13)
_STOP = date(2025, 8, 1)
_SAMPLE_VINTAGES = ("20211213", "20220705", "20221227", "20230109", "20240108", "20240116",
                    "20240805", "20250106", "20250728")
_FED_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/132.0.0.0 Safari/537.36",
                "Accept": "text/html, application/json"}


def _fetch(cache: Path, filename: str, url: str) -> bytes:
    path = cache / filename
    if path.is_file():
        return path.read_bytes()
    request = Request(url, headers=_FED_HEADERS if url.startswith(_FED) else {})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=18) as response:
                raw = response.read()
            break
        except (URLError, TimeoutError, ConnectionError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}):
                raise RuntimeError(f"Could not retrieve {url}") from error
            sleep(2 ** attempt)
    with NamedTemporaryFile(dir=cache, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return raw


def _cells(html: str) -> list[str]:
    return [" ".join(unescape(re.sub(r"<[^>]+>", "", cell)).split())
            for cell in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", html, flags=re.I | re.S)]


def _printed_date(html: str, label: str) -> date:
    matches = re.findall(rf"{label}:\s*([A-Za-z]+ \d{{1,2}}, \d{{4}})", html, flags=re.I)
    if len(matches) != 1:
        raise ValueError(f"Expected one {label} date on the release page")
    return datetime.strptime(matches[0], "%B %d, %Y").date()


def _weekly_page(raw: bytes, key: str) -> dict:
    html = raw.decode("utf-8-sig", errors="replace")
    published = _printed_date(html, "Release Date")
    updated = _printed_date(html, "Last Update")
    archive = datetime.strptime(key, "%Y%m%d").date()
    if not published <= archive <= updated:
        raise ValueError(f"Unexpected release/edition dates for {key}: {published}, {updated}")
    tables = [table for table in re.findall(r"<table\b[^>]*>(.*?)</table>", html, flags=re.I | re.S)
              if re.search(r">\s*1\)\s*BROAD\s*<", table)]
    if len(tables) != 1:
        raise ValueError(f"Expected one H.10 Broad index table for {key}")
    header, = re.findall(r"<thead\b[^>]*>(.*?)</thead>", tables[0], flags=re.I | re.S)
    headings = _cells(header)
    broad, = [cells for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", tables[0], flags=re.I | re.S)
              if (cells := _cells(row)) and cells[0] == "1) BROAD"]
    if len(headings) != 7 or len(broad) != 7 or headings[:2] != ["COUNTRY", "CURRENCY"] or broad[1] != "JAN06=100":
        raise ValueError(f"Unexpected Broad index row or date headers for {key}")
    observations = {}
    week_start = published - timedelta(days=published.weekday() + 7)
    for offset, (heading, cell) in enumerate(zip(headings[2:], broad[2:], strict=True)):
        day = week_start + timedelta(days=offset)
        if heading.replace(".", "").replace("Sept ", "Sep ") != f"{day:%b} {day.day}":
            raise ValueError(f"Observation heading {heading!r} does not match {day} for {key}")
        if cell == "ND":
            continue
        try:
            value = Decimal(cell)
        except InvalidOperation as error:
            raise ValueError(f"Invalid Broad index cell {cell!r} for {key}") from error
        if not value.is_finite() or value <= 0:
            raise ValueError(f"Use positive Broad index levels for {key}")
        observations[day.isoformat()] = str(value)
    release_cutoff = datetime.combine(published + timedelta(days=1), datetime.min.time(), ZoneInfo("America/New_York"))
    return {"archive_date": archive.isoformat(), "published": published.isoformat(), "last_update": updated.isoformat(),
            "available_at_utc": release_cutoff.astimezone(timezone.utc).replace(tzinfo=None).isoformat(),
            "week_start": week_start.isoformat(), "observations": observations,
            "url": f"{_FED}{key}/", "sha256": sha256(raw).hexdigest()}


def _verify_vintage(cache: Path, page: dict) -> dict:
    published = page["published"]
    key = published.replace("-", "")
    start = date.fromisoformat(page["week_start"])
    url = _ALFRED + "?" + urlencode({"id": "DTWEXBGS", "cosd": str(start),
                                     "coed": str(start + timedelta(days=4)), "vintage_date": published})
    raw = _fetch(cache, f"alfred-{key}.csv", url)
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    column = f"DTWEXBGS_{key}"
    if reader.fieldnames != ["observation_date", column]:
        raise ValueError(f"ALFRED did not return the requested DTWEXBGS vintage for {published}")
    observed = {row["observation_date"]: Decimal(row[column]) for row in reader if row[column] not in {"", "."}}
    expected = {day: Decimal(value) for day, value in page["observations"].items()}
    return {"vintage_date": published, "url": url, "sha256": sha256(raw).hexdigest(),
            "matched": observed == expected, "published_values": len(expected), "vintage_values": len(observed)}


def collect(cache: Path) -> tuple[dict, list[dict]]:
    cache.mkdir(parents=True, exist_ok=True)
    calendar_url = _FED + "releaseDates.json"
    raw = _fetch(cache, "releaseDates.json", calendar_url)
    keys = sorted({key for year in json.loads(raw) for month in year["Months"] for key in month["Dates"]
                   if f"{_START:%Y%m%d}" <= key < f"{_STOP:%Y%m%d}"})

    def load(key):
        return _weekly_page(_fetch(cache, f"{key}.html", f"{_FED}{key}/"), key)

    with ThreadPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(load, keys))
    first = {}
    for page in pages:
        week = page["week_start"]
        if week not in first:
            if page["archive_date"] != page["published"]:
                raise ValueError(f"The original H.10 release is missing for week {week}")
            first[week] = page
            page["edition"] = "first_weekly"
        else:
            page["edition"] = "additional_archive"
    sampled = set(_SAMPLE_VINTAGES)
    checks = [page for page in first.values() if page["published"].replace("-", "") in sampled
              or page["last_update"] != page["published"]]
    if not sampled <= {page["published"].replace("-", "") for page in checks}:
        raise ValueError("One or more fixed ALFRED verification dates are missing from the release archive")
    with ThreadPoolExecutor(max_workers=6) as pool:
        vintages = list(pool.map(lambda page: _verify_vintage(cache, page), checks))
    disputed = {check["vintage_date"] for check in vintages if not check["matched"]}
    releases = []
    for page in first.values():
        observed = page["observations"]
        day = max(observed, default=None)
        releases.append({"published": page["published"], "available_at_utc": page["available_at_utc"],
                         "week_start": page["week_start"], "observation": day,
                         "value": observed[day] if day is not None and page["published"] not in disputed else None})
    return {"schema_version": 1, "series": "DTWEXBGS", "calendar": {"url": calendar_url, "sha256": sha256(raw).hexdigest(),
            "start": str(_START), "stop_exclusive": str(_STOP)}, "pages": pages, "vintage_checks": vintages}, releases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--price-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(_ROOT / "qwen-alpha-starter"))
    from qwen_alpha.rankic import _digest, _read_json, _write_json
    from qwen_alpha.research_h10 import prepare_inputs

    research = _ROOT / "experiments/rankic/research"
    parent = _read_json(research / "future-qwen-screen-02/experiment.json")
    config = {key: parent["config"][key] for key in ("data", "split", "encoder", "inference")}
    config["encoder"] = {"window": config["encoder"]["window"]}
    config["split"] = {**config["split"], "max_train_dates": None}
    config["inference"] = {**config["inference"], "block_length": 28}
    manifest, releases = collect(args.source_cache)
    spec = {"task_id": "h10-dollar-regime-01", "stage": "h10_dollar_regime", "device": "cpu", "timeout_seconds": 600,
            "config": config, "dataset_sha256": parent["dataset_sha256"],
            "parent_experiment": "future-qwen-screen-02", "expected_development_folds": [fold["outer"] for fold in parent["folds"]],
            "h10_source_manifest_sha256": _digest(manifest), "releases": releases,
            "train_dates": 256, "min_training_releases": 30, "min_evaluation_fraction": 0.95,
            "max_release_age_days": 10, "ridge_penalty": 10.0}
    _, _, _, coverage = prepare_inputs(spec, args.price_cache)
    if coverage["status"] == "pass":
        spec["coverage_sha256"] = _digest(coverage)
    if args.spec.exists() and _read_json(args.spec) != spec:
        raise ValueError("The output spec already binds a different audited input")
    args.output.mkdir(parents=True, exist_ok=True)
    _write_json(args.output / "h10_source_manifest.json", manifest)
    _write_json(args.output / "coverage_audit.json", coverage)
    print(f"H.10 pages={len(manifest['pages'])}; first weekly releases={len(releases)}; "
          f"verified vintages={sum(check['matched'] for check in manifest['vintage_checks'])}/{len(manifest['vintage_checks'])}", flush=True)
    for fold, item in coverage["folds"].items():
        print(f"{fold}: train days={len(item['train_dates'])}; train releases={item['train_releases']}; "
              f"evaluation days={len(item['evaluation_dates'])}/{item['eligible_evaluation_dates']}", flush=True)
    print(f"Audit status={coverage['status']}; equivalent blocks={coverage['equivalent_blocks']}", flush=True)
    if coverage["status"] != "pass":
        raise SystemExit(2)
    if not args.spec.exists():
        args.spec.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.spec, spec)


if __name__ == "__main__":
    main()
