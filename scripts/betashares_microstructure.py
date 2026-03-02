#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import requests
from bs4 import BeautifulSoup


FUNDS_LIST_URL = "https://www.betashares.com.au/api/funds-list.json"
YOURIR_API = "https://yourir.info/api/v4/symbols/{symbol}"
YOURIR_APP_ID = "c4da19bcce80a21d"
INAV_PRICES_URL = "https://etf.betashares.com.au/inavs/v1/prices"

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def to_float_money(text: str) -> float | None:
    text = clean(text).replace("$", "").replace(",", "")
    if not text or text == "-":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def fetch_url_text(url: str, timeout_seconds: int = 30) -> str:
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=timeout_seconds) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def parse_page_nav_and_symbol(html: str) -> dict[str, Any]:
    soup = BeautifulSoup(html, "lxml")

    nav_unit = None
    nav_as_at = None
    inav_code = None
    yourir_symbol = None

    # Parse data-yourir context symbol for market data lookup.
    context_el = soup.find(attrs={"data-yourir": re.compile(r"context symbol=", re.I)})
    if context_el is not None:
        attr_val = context_el.get("data-yourir", "")
        m = re.search(r"context\s+symbol=([a-z0-9.]+)", attr_val, re.I)
        if m:
            yourir_symbol = m.group(1).lower()

    # Parse NAV table fields.
    nav_table = None
    for table in soup.find_all("table"):
        th = table.find("th")
        if th and "NAV" == clean(th.get_text(" ", strip=True)):
            nav_table = table
            break
    if nav_table is not None:
        # NAV/Unit row
        for tr in nav_table.find_all("tr"):
            th = tr.find("th")
            td = tr.find("td")
            if not th:
                continue
            th_text = clean(th.get_text(" ", strip=True))
            if "NAV/Unit" in th_text and td:
                nav_unit = to_float_money(td.get_text(" ", strip=True))
            if "ASX iNav code" in th_text and td:
                inav_code = clean(td.get_text(" ", strip=True))
            if "As at" in th_text:
                m = re.search(r"As at ([0-9]{1,2} [A-Za-z]+ [0-9]{4})", th_text)
                if m:
                    nav_as_at = m.group(1)

    return {
        "yourir_symbol": yourir_symbol,
        "nav_unit": nav_unit,
        "nav_as_at": nav_as_at,
        "inav_code": inav_code,
    }


def fetch_quote(symbol: str, referer_url: str) -> dict[str, Any] | None:
    headers = {
        "User-Agent": UA,
        "Referer": referer_url,
        "Origin": "https://www.betashares.com.au",
        "Accept": "application/json, text/plain, */*",
    }
    params = {"appID": YOURIR_APP_ID, "liveness": "delayed"}
    url = YOURIR_API.format(symbol=symbol)
    r = requests.get(url, params=params, headers=headers, timeout=25)
    if r.status_code != 200:
        return None
    try:
        obj = r.json()
    except json.JSONDecodeError:
        return None
    quote = obj.get("quote")
    if not isinstance(quote, dict):
        return None
    return {
        "symbol": obj.get("symbol"),
        "tz": obj.get("tz"),
        "quote": quote,
    }


def fetch_live_inav_map() -> dict[str, dict[str, Any]]:
    try:
        r = requests.get(INAV_PRICES_URL, timeout=25)
        if r.status_code != 200:
            return {}
        obj = r.json()
    except (requests.RequestException, json.JSONDecodeError, ValueError):
        return {}

    out: dict[str, dict[str, Any]] = {}
    for item in obj.get("data", []):
        if not isinstance(item, dict):
            continue
        ident = item.get("identifier")
        if not isinstance(ident, str) or not ident.startswith("INAV-"):
            continue
        ticker = ident.removeprefix("INAV-").upper()
        raw_val = item.get("value")
        try:
            value = float(raw_val)
        except (TypeError, ValueError):
            continue
        ts_ms = item.get("timestamp")
        ts_utc = None
        if isinstance(ts_ms, (int, float)):
            ts_utc = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).isoformat()
        out[ticker] = {"live_inav": value, "live_inav_timestamp_ms": ts_ms, "live_inav_timestamp_utc": ts_utc}
    return out


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def bucket_trade_time(last_trade: datetime | None) -> str:
    if last_trade is None:
        return "unknown"
    hhmm = last_trade.hour * 60 + last_trade.minute
    if hhmm < 10 * 60:
        return "pre_open_or_invalid"
    if hhmm < 11 * 60:
        return "open_hour"
    if hhmm < 14 * 60:
        return "midday"
    if hhmm < 15 * 60 + 30:
        return "afternoon"
    if hhmm <= 16 * 60 + 15:
        return "close_window"
    return "post_close"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


@dataclass
class ScanConfig:
    output_dir: Path
    max_workers: int


def run_scan(cfg: ScanConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    funds = json.loads(fetch_url_text(FUNDS_LIST_URL))
    funds = [f for f in funds if f.get("short_code")]
    live_inav_map = fetch_live_inav_map()

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    lock = threading.Lock()

    def worker(fund: dict[str, Any]) -> None:
        ticker = fund.get("short_code", "")
        url = fund.get("url", "")
        try:
            html = fetch_url_text(url)
            parsed = parse_page_nav_and_symbol(html)
            yourir_symbol = parsed.get("yourir_symbol") or f"{ticker.lower()}.asx"
            quote_obj = fetch_quote(yourir_symbol, referer_url=url)
            if not quote_obj:
                with lock:
                    errors.append({"ticker": ticker, "url": url, "error": "quote_unavailable"})
                return

            q = quote_obj["quote"]
            price = q.get("price")
            bid = q.get("bid")
            ask = q.get("ask")
            vwap = q.get("vwap")
            prev_close = q.get("prevClose")
            volume = q.get("volume")
            trade_count = q.get("tradeCount")

            # Core microstructure metrics
            mid = None
            spread = None
            spread_bps = None
            if isinstance(bid, (int, float)) and isinstance(ask, (int, float)):
                mid = (bid + ask) / 2.0
                spread = ask - bid
                if mid and mid > 0:
                    spread_bps = (spread / mid) * 10_000.0

            premium_to_nav_pct = None
            mid_to_nav_pct = None
            nav_unit = parsed.get("nav_unit")
            if isinstance(price, (int, float)) and isinstance(nav_unit, (int, float)) and nav_unit > 0:
                premium_to_nav_pct = (price / nav_unit - 1.0) * 100.0
            if isinstance(mid, (int, float)) and isinstance(nav_unit, (int, float)) and nav_unit > 0:
                mid_to_nav_pct = (mid / nav_unit - 1.0) * 100.0

            live_inav_entry = live_inav_map.get(ticker.upper())
            live_inav = live_inav_entry.get("live_inav") if live_inav_entry else None
            live_inav_ts_ms = live_inav_entry.get("live_inav_timestamp_ms") if live_inav_entry else None
            live_inav_ts_utc = live_inav_entry.get("live_inav_timestamp_utc") if live_inav_entry else None

            premium_to_live_inav_pct = None
            mid_to_live_inav_pct = None
            if isinstance(price, (int, float)) and isinstance(live_inav, (int, float)) and live_inav > 0:
                premium_to_live_inav_pct = (price / live_inav - 1.0) * 100.0
            if isinstance(mid, (int, float)) and isinstance(live_inav, (int, float)) and live_inav > 0:
                mid_to_live_inav_pct = (mid / live_inav - 1.0) * 100.0

            price_vs_vwap_bps = None
            if isinstance(price, (int, float)) and isinstance(vwap, (int, float)) and vwap > 0:
                price_vs_vwap_bps = (price / vwap - 1.0) * 10_000.0

            quote_time = parse_dt(q.get("time"))
            last_trade_time = parse_dt(q.get("lastTradeTime"))
            lag_minutes = None
            if quote_time and last_trade_time:
                lag_minutes = (quote_time - last_trade_time).total_seconds() / 60.0

            # Minutes from close auction end proxy (16:10) to last trade.
            mins_before_close = None
            if last_trade_time:
                close_proxy = last_trade_time.replace(hour=16, minute=10, second=0, microsecond=0)
                mins_before_close = (close_proxy - last_trade_time).total_seconds() / 60.0

            row = {
                "ticker": ticker,
                "title": fund.get("title"),
                "fund_url": url,
                "yourir_symbol": yourir_symbol,
                "tz": quote_obj.get("tz"),
                "quote_status": q.get("status"),
                "quote_time": q.get("time"),
                "last_trade_time": q.get("lastTradeTime"),
                "trade_time_bucket": bucket_trade_time(last_trade_time),
                "lag_minutes_quote_minus_last_trade": lag_minutes,
                "minutes_before_1610_close_proxy": mins_before_close,
                "price": price,
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "spread": spread,
                "spread_bps": spread_bps,
                "vwap": vwap,
                "price_vs_vwap_bps": price_vs_vwap_bps,
                "prev_close": prev_close,
                "change": q.get("change"),
                "pct_change": q.get("pctChange"),
                "day_open": q.get("open"),
                "day_high": q.get("high"),
                "day_low": q.get("low"),
                "volume": volume,
                "trade_count": trade_count,
                "value": q.get("value"),
                "nav_unit": nav_unit,
                "nav_as_at": parsed.get("nav_as_at"),
                "inav_code": parsed.get("inav_code"),
                "premium_to_nav_pct": premium_to_nav_pct,
                "mid_to_nav_pct": mid_to_nav_pct,
                "live_inav": live_inav,
                "live_inav_timestamp_ms": live_inav_ts_ms,
                "live_inav_timestamp_utc": live_inav_ts_utc,
                "premium_to_live_inav_pct": premium_to_live_inav_pct,
                "mid_to_live_inav_pct": mid_to_live_inav_pct,
                "locked_market": (
                    isinstance(bid, (int, float))
                    and isinstance(ask, (int, float))
                    and abs(ask - bid) < 1e-12
                ),
                "crossed_market": (
                    isinstance(bid, (int, float))
                    and isinstance(ask, (int, float))
                    and ask < bid
                ),
            }
            with lock:
                rows.append(row)
        except (HTTPError, URLError, TimeoutError, requests.RequestException, ValueError) as exc:
            with lock:
                errors.append({"ticker": ticker, "url": url, "error": str(exc)})

    with ThreadPoolExecutor(max_workers=cfg.max_workers) as ex:
        futures = [ex.submit(worker, f) for f in funds]
        for fut in as_completed(futures):
            fut.result()

    rows.sort(key=lambda r: r["ticker"])

    # Derived screens
    valid_spread = [r for r in rows if isinstance(r.get("spread_bps"), (int, float))]
    valid_premium = [r for r in rows if isinstance(r.get("premium_to_nav_pct"), (int, float))]
    valid_live_premium = [r for r in rows if isinstance(r.get("premium_to_live_inav_pct"), (int, float))]
    valid_lag = [r for r in rows if isinstance(r.get("lag_minutes_quote_minus_last_trade"), (int, float))]

    potential_arb = [
        r
        for r in rows
        if isinstance(r.get("premium_to_nav_pct"), (int, float))
        and abs(r["premium_to_nav_pct"]) >= 0.5
        and isinstance(r.get("spread_bps"), (int, float))
        and r["spread_bps"] <= 30
        and isinstance(r.get("trade_count"), (int, float))
        and r["trade_count"] >= 50
    ]
    potential_arb.sort(key=lambda r: abs(r["premium_to_nav_pct"]), reverse=True)

    potential_live_arb = [
        r
        for r in rows
        if isinstance(r.get("premium_to_live_inav_pct"), (int, float))
        and abs(r["premium_to_live_inav_pct"]) >= 0.5
        and isinstance(r.get("spread_bps"), (int, float))
        and r["spread_bps"] <= 100
        and isinstance(r.get("trade_count"), (int, float))
        and r["trade_count"] >= 100
    ]
    potential_live_arb.sort(key=lambda r: abs(r["premium_to_live_inav_pct"]), reverse=True)

    stale_candidates = [
        r
        for r in rows
        if isinstance(r.get("minutes_before_1610_close_proxy"), (int, float))
        and r["minutes_before_1610_close_proxy"] >= 60
    ]
    stale_candidates.sort(key=lambda r: r["minutes_before_1610_close_proxy"], reverse=True)

    bucket_stats: dict[str, dict[str, Any]] = {}
    for bucket in sorted({r["trade_time_bucket"] for r in rows}):
        bucket_rows = [r for r in rows if r["trade_time_bucket"] == bucket]
        spreads = [r["spread_bps"] for r in bucket_rows if isinstance(r.get("spread_bps"), (int, float))]
        prem = [r["premium_to_nav_pct"] for r in bucket_rows if isinstance(r.get("premium_to_nav_pct"), (int, float))]
        bucket_stats[bucket] = {
            "count": len(bucket_rows),
            "median_spread_bps": statistics.median(spreads) if spreads else None,
            "median_abs_premium_to_nav_pct": statistics.median([abs(x) for x in prem]) if prem else None,
        }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_funds": len(rows),
        "num_errors": len(errors),
        "num_with_nav": len([r for r in rows if isinstance(r.get("nav_unit"), (int, float))]),
        "num_with_spread": len(valid_spread),
        "num_with_premium": len(valid_premium),
        "num_with_live_inav": len([r for r in rows if isinstance(r.get("live_inav"), (int, float))]),
        "num_with_live_premium": len(valid_live_premium),
        "num_with_lag": len(valid_lag),
        "median_spread_bps": statistics.median([r["spread_bps"] for r in valid_spread]) if valid_spread else None,
        "p90_spread_bps": (
            statistics.quantiles([r["spread_bps"] for r in valid_spread], n=10)[-1]
            if len(valid_spread) >= 10
            else None
        ),
        "median_abs_premium_to_nav_pct": (
            statistics.median([abs(r["premium_to_nav_pct"]) for r in valid_premium]) if valid_premium else None
        ),
        "median_abs_premium_to_live_inav_pct": (
            statistics.median([abs(r["premium_to_live_inav_pct"]) for r in valid_live_premium]) if valid_live_premium else None
        ),
        "num_locked_market": len([r for r in rows if r.get("locked_market") is True]),
        "num_crossed_market": len([r for r in rows if r.get("crossed_market") is True]),
        "bucket_stats": bucket_stats,
        "top_widest_spread_bps": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "spread_bps": r["spread_bps"],
                "price": r["price"],
                "bid": r["bid"],
                "ask": r["ask"],
                "trade_count": r["trade_count"],
                "volume": r["volume"],
                "last_trade_time": r["last_trade_time"],
            }
            for r in sorted(valid_spread, key=lambda x: x["spread_bps"], reverse=True)[:25]
        ],
        "top_abs_premium_to_nav_pct": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "premium_to_nav_pct": r["premium_to_nav_pct"],
                "price": r["price"],
                "nav_unit": r["nav_unit"],
                "spread_bps": r["spread_bps"],
                "trade_count": r["trade_count"],
                "last_trade_time": r["last_trade_time"],
            }
            for r in sorted(valid_premium, key=lambda x: abs(x["premium_to_nav_pct"]), reverse=True)[:25]
        ],
        "top_abs_premium_to_live_inav_pct": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "premium_to_live_inav_pct": r["premium_to_live_inav_pct"],
                "price": r["price"],
                "live_inav": r["live_inav"],
                "spread_bps": r["spread_bps"],
                "trade_count": r["trade_count"],
                "last_trade_time": r["last_trade_time"],
            }
            for r in sorted(valid_live_premium, key=lambda x: abs(x["premium_to_live_inav_pct"]), reverse=True)[:25]
        ],
        "potential_arb_candidates": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "premium_to_nav_pct": r["premium_to_nav_pct"],
                "spread_bps": r["spread_bps"],
                "trade_count": r["trade_count"],
                "volume": r["volume"],
                "last_trade_time": r["last_trade_time"],
                "quote_time": r["quote_time"],
            }
            for r in potential_arb[:25]
        ],
        "potential_live_arb_candidates": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "premium_to_live_inav_pct": r["premium_to_live_inav_pct"],
                "spread_bps": r["spread_bps"],
                "trade_count": r["trade_count"],
                "volume": r["volume"],
                "last_trade_time": r["last_trade_time"],
                "quote_time": r["quote_time"],
                "live_inav": r["live_inav"],
                "live_inav_timestamp_utc": r["live_inav_timestamp_utc"],
            }
            for r in potential_live_arb[:25]
        ],
        "stale_trade_candidates": [
            {
                "ticker": r["ticker"],
                "title": r["title"],
                "minutes_before_1610_close_proxy": r["minutes_before_1610_close_proxy"],
                "last_trade_time": r["last_trade_time"],
                "spread_bps": r["spread_bps"],
                "premium_to_nav_pct": r["premium_to_nav_pct"],
                "trade_count": r["trade_count"],
                "volume": r["volume"],
            }
            for r in stale_candidates[:25]
        ],
        "errors": errors,
    }

    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan BetaShares ETFs for spread, lag and premium/discount anomalies.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--max-workers", type=int, default=10)
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")

    rows, summary = run_scan(ScanConfig(output_dir=args.output_dir, max_workers=args.max_workers))

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    csv_path = args.output_dir / f"betashares_microstructure_{ts}.csv"
    json_path = args.output_dir / f"betashares_microstructure_{ts}.json"
    write_csv(csv_path, rows)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"[done] rows={len(rows)} summary_errors={summary['num_errors']}")
    print(f"[done] wrote {csv_path}")
    print(f"[done] wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
