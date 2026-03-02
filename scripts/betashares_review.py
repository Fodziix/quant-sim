#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from bs4 import BeautifulSoup
except ImportError as exc:  # pragma: no cover - runtime guard
    raise SystemExit(
        "Missing dependency: beautifulsoup4 (and lxml recommended). "
        "Install with: python3 -m pip install beautifulsoup4 lxml"
    ) from exc


FUNDS_LIST_URL = "https://www.betashares.com.au/api/funds-list.json"
USER_AGENT = "quant-sim-betashares-review/1.0"

RETURN_LABEL_TO_KEY = {
    "1 month": "1m",
    "3 months": "3m",
    "6 months": "6m",
    "1 year": "1y",
    "3 year p.a.": "3y_pa",
    "5 year p.a.": "5y_pa",
    "10 year p.a.": "10y_pa",
    "Since inception p.a.": "since_inception_pa",
}

COMMON_PAIRS = [
    ("NDQ", "HNDQ"),
    ("QUS", "HQUS"),
    ("QLTY", "HQLT"),
    ("ETHI", "HETH"),
    ("BGBL", "HGBL"),
    ("F100", "H100"),
]


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _as_float_percent(value: str) -> float | None:
    value = value.strip()
    if not value or value == "-":
        return None
    value = value.replace("%", "").replace(",", "").strip()
    try:
        return float(value)
    except ValueError:
        return None


def _as_float_money(value: str) -> float | None:
    value = value.strip()
    if not value or value == "-":
        return None
    value = value.replace("$", "").replace(",", "").strip()
    try:
        return float(value)
    except ValueError:
        return None


def fetch_text(url: str, *, timeout_seconds: int = 25, retries: int = 3) -> str:
    headers = {"User-Agent": USER_AGENT}
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        req = Request(url, headers=headers)
        try:
            with urlopen(req, timeout=timeout_seconds) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 * attempt)
    if last_error is None:
        raise RuntimeError(f"request failed for {url}")
    raise RuntimeError(f"request failed for {url}: {last_error}")


@dataclass
class Holding:
    name: str
    weight_pct: float | None


def parse_fund_page(url: str, html: str) -> dict[str, Any]:
    soup = BeautifulSoup(html, "lxml")

    # Overview / objective
    objective = ""
    overview = soup.find("div", id="overview")
    if overview:
        marker = overview.find(
            lambda tag: tag.name in {"h2", "h3"} and "Fund objective" in tag.get_text(" ", strip=True)
        )
        if marker:
            p = marker.find_next("p")
            if p and p.find_parent("div", id="overview"):
                objective = _clean(p.get_text(" ", strip=True))

    # Key facts table
    key_facts: dict[str, str] = {}
    key_facts_section = soup.find("div", id="key-facts")
    if key_facts_section:
        table = key_facts_section.find("table")
        if table:
            for tr in table.find_all("tr"):
                th = tr.find("th")
                td = tr.find("td")
                if th and td:
                    key_facts[_clean(th.get_text(" ", strip=True))] = _clean(td.get_text(" ", strip=True))

    management_cost_pct = None
    for k, v in key_facts.items():
        key_l = k.lower()
        if "management fee" in key_l or "management costs" in key_l:
            management_cost_pct = _as_float_percent(v)
            if management_cost_pct is not None:
                break

    net_assets_aud = None
    if key_facts_section:
        net_asset_value = key_facts_section.select_one(".v2-net-assets .v2-value")
        if net_asset_value:
            net_assets_aud = _as_float_money(_clean(net_asset_value.get_text(" ", strip=True)))

    # Index information table
    index_info: dict[str, str] = {}
    for h in soup.find_all(["h2", "h3"]):
        if "Index information" in h.get_text(" ", strip=True):
            table = h.find_next("table")
            if table:
                for tr in table.find_all("tr"):
                    th = tr.find("th")
                    td = tr.find("td")
                    if th and td:
                        index_info[_clean(th.get_text(" ", strip=True))] = _clean(td.get_text(" ", strip=True))
            break

    # Performance table
    performance: dict[str, dict[str, str]] = {}
    performance_section = soup.find("div", id="performance")
    if performance_section:
        h = performance_section.find(lambda tag: tag.name in {"h2", "h3"} and "Fund returns after fees" in tag.get_text(" ", strip=True))
        if h:
            table = h.find_next("table")
            if table:
                rows = table.find_all("tr")
                for tr in rows[1:]:
                    cells = tr.find_all(["th", "td"])
                    if len(cells) >= 3:
                        label = _clean(cells[0].get_text(" ", strip=True))
                        fund_val = _clean(cells[1].get_text(" ", strip=True))
                        index_val = _clean(cells[2].get_text(" ", strip=True))
                        performance[label] = {"fund": fund_val, "index": index_val}

    performance_as_at = None
    if performance_section:
        m = re.search(r"As at (\d{1,2} [A-Za-z]+ \d{4})", performance_section.get_text(" ", strip=True))
        if m:
            performance_as_at = m.group(1)

    # Top-10 holdings
    top10_holdings: list[Holding] = []
    top10 = soup.find("div", id="portfolio-holdings-top-10")
    if top10:
        table = top10.find("table")
        if table:
            for tr in table.find_all("tr"):
                # Top-10 table usually uses <th> for name and <td> for weight.
                name_el = tr.find("th")
                weight_el = tr.find("td")
                if not name_el or not weight_el:
                    continue
                name = _clean(name_el.get_text(" ", strip=True))
                weight = _as_float_percent(_clean(weight_el.get_text(" ", strip=True)))
                if name:
                    top10_holdings.append(Holding(name=name, weight_pct=weight))

    top10_weight_sum = sum(h.weight_pct for h in top10_holdings if h.weight_pct is not None) if top10_holdings else None

    # navData script block (for chart diagnostics)
    nav_rows = None
    nav_row_len = None
    nav_last_nav = None
    nav_last_total_return = None
    nav_last_benchmark_return = None
    nav_tracking_gap = None
    nav_match = re.search(r"let\s+navData\s*=\s*(\[[\s\S]*?\]);\s*let\s+benchmark", html)
    if nav_match:
        try:
            nav_data = json.loads(nav_match.group(1))
            if nav_data and isinstance(nav_data, list):
                nav_rows = len(nav_data)
                nav_row_len = len(nav_data[0])
                last_row = nav_data[-1]
                if len(last_row) >= 2:
                    nav_last_nav = float(last_row[1])
                if len(last_row) >= 3:
                    nav_last_total_return = float(last_row[2])
                if len(last_row) >= 4:
                    nav_last_benchmark_return = float(last_row[3])
                    nav_tracking_gap = nav_last_total_return - nav_last_benchmark_return
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

    result: dict[str, Any] = {
        "url": url,
        "objective": objective,
        "management_cost_pct": management_cost_pct,
        "net_assets_aud": net_assets_aud,
        "index_info": index_info,
        "performance_as_at": performance_as_at,
        "performance": performance,
        "top10_holdings": [{"name": h.name, "weight_pct": h.weight_pct} for h in top10_holdings],
        "top10_weight_sum_pct": top10_weight_sum,
        "nav_rows": nav_rows,
        "nav_row_len": nav_row_len,
        "nav_last_nav": nav_last_nav,
        "nav_last_total_return": nav_last_total_return,
        "nav_last_benchmark_return": nav_last_benchmark_return,
        "nav_tracking_gap": nav_tracking_gap,
    }
    return result


def build_flat_record(base: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": base.get("id"),
        "ticker": base.get("short_code", ""),
        "title": base.get("title", ""),
        "url": base.get("url", ""),
        "categories": "|".join(cat.get("name", "") for cat in base.get("categories", [])),
        "category_slugs": "|".join(cat.get("slug", "") for cat in base.get("categories", [])),
        "objective": parsed.get("objective"),
        "management_cost_pct": parsed.get("management_cost_pct"),
        "net_assets_aud": parsed.get("net_assets_aud"),
        "performance_as_at": parsed.get("performance_as_at"),
        "index_name": parsed.get("index_info", {}).get("Index"),
        "index_provider": parsed.get("index_info", {}).get("Index provider"),
        "index_ticker": parsed.get("index_info", {}).get("Bloomberg index ticker")
        or parsed.get("index_info", {}).get("Index ticker"),
        "top10_weight_sum_pct": parsed.get("top10_weight_sum_pct"),
        "top10_holdings": json.dumps(parsed.get("top10_holdings", []), ensure_ascii=True),
        "nav_rows": parsed.get("nav_rows"),
        "nav_row_len": parsed.get("nav_row_len"),
        "nav_last_nav": parsed.get("nav_last_nav"),
        "nav_last_total_return": parsed.get("nav_last_total_return"),
        "nav_last_benchmark_return": parsed.get("nav_last_benchmark_return"),
        "nav_tracking_gap": parsed.get("nav_tracking_gap"),
    }

    perf: dict[str, dict[str, str]] = parsed.get("performance", {})
    for label, key in RETURN_LABEL_TO_KEY.items():
        fund_raw = perf.get(label, {}).get("fund")
        index_raw = perf.get(label, {}).get("index")
        fund_val = _as_float_percent(fund_raw) if fund_raw is not None else None
        index_val = _as_float_percent(index_raw) if index_raw is not None else None
        alpha = None
        if fund_val is not None and index_val is not None:
            alpha = fund_val - index_val

        record[f"fund_{key}_pct"] = fund_val
        record[f"index_{key}_pct"] = index_val
        record[f"alpha_{key}_pct"] = alpha

    return record


def summarize_opportunities(records: list[dict[str, Any]]) -> dict[str, Any]:
    # Keep funds with a listed ASX code.
    universe = [r for r in records if r.get("ticker")]

    # Tracking-style funds: objective mentions index tracking.
    trackers = [
        r
        for r in universe
        if isinstance(r.get("objective"), str)
        and "track the performance of an index" in r["objective"].lower()
        and r.get("alpha_1y_pct") is not None
    ]
    trackers_sorted = sorted(trackers, key=lambda r: abs(float(r["alpha_1y_pct"])))

    positive_alpha = sorted(
        [r for r in universe if r.get("alpha_1y_pct") is not None],
        key=lambda r: float(r["alpha_1y_pct"]),
        reverse=True,
    )
    negative_alpha = sorted(
        [r for r in universe if r.get("alpha_1y_pct") is not None],
        key=lambda r: float(r["alpha_1y_pct"]),
    )

    big_funds = sorted(
        [r for r in universe if r.get("net_assets_aud") is not None],
        key=lambda r: float(r["net_assets_aud"]),
        reverse=True,
    )

    concentrated = sorted(
        [r for r in universe if r.get("top10_weight_sum_pct") is not None],
        key=lambda r: float(r["top10_weight_sum_pct"]),
        reverse=True,
    )

    by_ticker = {r["ticker"]: r for r in universe}
    hedged_pair_spreads: list[dict[str, Any]] = []
    for unhedged, hedged in COMMON_PAIRS:
        a = by_ticker.get(unhedged)
        b = by_ticker.get(hedged)
        if not a or not b:
            continue
        a1y = a.get("fund_1y_pct")
        b1y = b.get("fund_1y_pct")
        if a1y is None or b1y is None:
            continue
        hedged_pair_spreads.append(
            {
                "unhedged_ticker": unhedged,
                "hedged_ticker": hedged,
                "unhedged_1y_pct": a1y,
                "hedged_1y_pct": b1y,
                "spread_unhedged_minus_hedged_1y_pct": a1y - b1y,
            }
        )

    hedged_pair_spreads.sort(key=lambda x: abs(x["spread_unhedged_minus_hedged_1y_pct"]), reverse=True)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "universe_size": len(universe),
        "best_tracking_1y": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "alpha_1y_pct": r["alpha_1y_pct"],
                "management_cost_pct": r["management_cost_pct"],
                "net_assets_aud": r["net_assets_aud"],
            }
            for r in trackers_sorted[:15]
        ],
        "largest_positive_alpha_1y": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "alpha_1y_pct": r["alpha_1y_pct"],
                "fund_1y_pct": r["fund_1y_pct"],
                "index_1y_pct": r["index_1y_pct"],
            }
            for r in positive_alpha[:15]
        ],
        "largest_negative_alpha_1y": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "alpha_1y_pct": r["alpha_1y_pct"],
                "fund_1y_pct": r["fund_1y_pct"],
                "index_1y_pct": r["index_1y_pct"],
            }
            for r in negative_alpha[:15]
        ],
        "largest_funds_by_net_assets": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "net_assets_aud": r["net_assets_aud"],
                "management_cost_pct": r["management_cost_pct"],
            }
            for r in big_funds[:20]
        ],
        "most_concentrated_top10": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "top10_weight_sum_pct": r["top10_weight_sum_pct"],
                "fund_1y_pct": r["fund_1y_pct"],
            }
            for r in concentrated[:20]
        ],
        "hedged_pair_spreads_1y": hedged_pair_spreads,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path, max_workers: int, include_non_ticker: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] fetching fund list: {FUNDS_LIST_URL}")
    fund_list = json.loads(fetch_text(FUNDS_LIST_URL))
    if not isinstance(fund_list, list):
        raise RuntimeError("unexpected response from funds list endpoint")

    if include_non_ticker:
        selected = fund_list
    else:
        selected = [f for f in fund_list if f.get("short_code")]

    print(f"[info] funds discovered={len(fund_list)} selected={len(selected)}")

    parsed_records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    lock = threading.Lock()

    def worker(fund: dict[str, Any]) -> None:
        url = fund.get("url")
        if not url:
            with lock:
                errors.append({"ticker": fund.get("short_code", ""), "url": "", "error": "missing url"})
            return
        try:
            html = fetch_text(url)
            parsed = parse_fund_page(url, html)
            flat = build_flat_record(fund, parsed)
            with lock:
                parsed_records.append(flat)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append({"ticker": fund.get("short_code", ""), "url": url, "error": str(exc)})

    print(f"[info] crawling fund pages with max_workers={max_workers}")
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(worker, fund) for fund in selected]
        for i, fut in enumerate(as_completed(futures), start=1):
            _ = fut.result()
            if i % 10 == 0 or i == len(futures):
                print(f"[info] completed {i}/{len(futures)}")

    parsed_records.sort(key=lambda r: (r.get("ticker") or "", r.get("title") or ""))

    summary = summarize_opportunities(parsed_records)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    json_path = output_dir / f"betashares_funds_review_{ts}.json"
    csv_path = output_dir / f"betashares_funds_review_{ts}.csv"
    summary_path = output_dir / f"betashares_opportunities_{ts}.json"
    errors_path = output_dir / f"betashares_errors_{ts}.json"

    json_path.write_text(json.dumps(parsed_records, indent=2, ensure_ascii=True), encoding="utf-8")
    write_csv(csv_path, parsed_records)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    errors_path.write_text(json.dumps(errors, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"[done] wrote {json_path}")
    print(f"[done] wrote {csv_path}")
    print(f"[done] wrote {summary_path}")
    print(f"[done] wrote {errors_path}")
    print(f"[done] success={len(parsed_records)} errors={len(errors)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Review all BetaShares funds and compare vs index/underlying data.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory where report files will be written (default: reports).",
    )
    parser.add_argument("--max-workers", type=int, default=10, help="Parallel page fetch workers (default: 10).")
    parser.add_argument(
        "--include-non-ticker",
        action="store_true",
        help="Include entries without an ASX code (default excludes them).",
    )
    args = parser.parse_args()

    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")

    run(
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        include_non_ticker=bool(args.include_non_ticker),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
