from __future__ import annotations

import csv
import io
import json
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np


_KNOWN_CRYPTO_PREFIXES = {
    "BTC",
    "ETH",
    "SOL",
    "XRP",
    "DOGE",
    "ADA",
    "BNB",
    "LTC",
    "DOT",
    "AVAX",
    "LINK",
    "MATIC",
}


def _looks_like_crypto_ticker(ticker: str) -> bool:
    ticker_u = ticker.upper().strip()
    if "-" in ticker_u:
        base = ticker_u.split("-", 1)[0]
        if base in _KNOWN_CRYPTO_PREFIXES:
            return True
    return ticker_u in _KNOWN_CRYPTO_PREFIXES


def infer_periods_per_year(asset_class: str, ticker: str) -> int:
    """Choose annualization frequency for log-return estimators."""
    if asset_class == "equity":
        return 252
    if asset_class == "crypto":
        return 365
    return 365 if _looks_like_crypto_ticker(ticker) else 252


def _extract_yahoo_close_series(payload: dict[str, Any]) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    chart = payload.get("chart", {})
    error = chart.get("error")
    if error:
        message = error.get("description") or str(error)
        raise ValueError(f"Yahoo Finance API error: {message}")

    results = chart.get("result") or []
    if not results:
        raise ValueError("Yahoo Finance returned no result")
    result = results[0]

    timestamps = result.get("timestamp") or []
    quotes = ((result.get("indicators") or {}).get("quote") or [])
    closes_raw = (quotes[0].get("close") if quotes else None) or []

    records: list[tuple[str, float]] = []
    for ts, close in zip(timestamps, closes_raw):
        if close is None:
            continue
        close_val = float(close)
        if close_val <= 0:
            continue
        day = datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()
        records.append((day, close_val))

    if len(records) < 3:
        raise ValueError("Not enough usable close prices returned from Yahoo Finance")

    dates = [r[0] for r in records]
    closes = np.array([r[1] for r in records], dtype=float)
    meta = result.get("meta", {})
    return dates, closes, meta


def fetch_yahoo_closes(
    ticker: str,
    lookback_days: int = 365,
    interval: str = "1d",
    timeout_seconds: int = 20,
) -> dict[str, Any]:
    """Fetch daily closes from Yahoo Finance chart endpoint."""
    if lookback_days < 3:
        raise ValueError("lookback_days must be >= 3")
    if interval != "1d":
        raise ValueError("only interval=1d is currently supported")

    period2 = int(time.time())
    period1 = period2 - lookback_days * 86_400

    query = urlencode(
        {
            "interval": interval,
            "period1": period1,
            "period2": period2,
            "events": "div,splits",
            "includePrePost": "false",
        }
    )
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}?{query}"
    req = Request(url, headers={"User-Agent": "quant-sim/0.1"})

    try:
        with urlopen(req, timeout=timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        raise ValueError(f"Yahoo Finance HTTP error {exc.code} for ticker {ticker}") from exc
    except URLError as exc:
        raise ValueError(f"Yahoo Finance request failed for ticker {ticker}: {exc.reason}") from exc

    dates, closes, meta = _extract_yahoo_close_series(payload)
    return {
        "source": "yahoo",
        "ticker": ticker.upper(),
        "currency": meta.get("currency"),
        "exchange": meta.get("exchangeName"),
        "timezone": meta.get("exchangeTimezoneName"),
        "start_date": dates[0],
        "end_date": dates[-1],
        "dates": dates,
        "closes": closes,
    }


def _normalize_stooq_ticker(ticker: str) -> str:
    ticker_l = ticker.strip().lower()
    if ticker_l.endswith(".ax"):
        return f"{ticker_l[:-3]}.au"
    return ticker_l


def fetch_stooq_closes(
    ticker: str,
    lookback_days: int = 365,
    timeout_seconds: int = 20,
) -> dict[str, Any]:
    """
    Fetch daily closes from Stooq CSV endpoint.
    Example symbols:
      - cba.au (ASX CBA)
      - btcusd (BTC/USD)
    """
    if lookback_days < 3:
        raise ValueError("lookback_days must be >= 3")

    stooq_symbol = _normalize_stooq_ticker(ticker)
    url = f"https://stooq.com/q/d/l/?s={quote(stooq_symbol)}&i=d"
    req = Request(url, headers={"User-Agent": "quant-sim/0.1"})

    try:
        with urlopen(req, timeout=timeout_seconds) as resp:
            text = resp.read().decode("utf-8")
    except HTTPError as exc:
        raise ValueError(f"Stooq HTTP error {exc.code} for ticker {ticker}") from exc
    except URLError as exc:
        raise ValueError(f"Stooq request failed for ticker {ticker}: {exc.reason}") from exc

    rows = csv.DictReader(io.StringIO(text))
    cutoff = date.today() - timedelta(days=lookback_days)
    records: list[tuple[str, float]] = []
    for row in rows:
        day_s = (row.get("Date") or "").strip()
        close_s = (row.get("Close") or "").strip()
        if not day_s or not close_s or close_s.upper() == "N/D":
            continue
        try:
            day = date.fromisoformat(day_s)
            close_val = float(close_s)
        except ValueError:
            continue
        if day < cutoff or close_val <= 0:
            continue
        records.append((day.isoformat(), close_val))

    if len(records) < 3:
        raise ValueError("Not enough usable close prices returned from Stooq")

    records.sort(key=lambda x: x[0])
    dates = [d for d, _ in records]
    closes = np.array([c for _, c in records], dtype=float)

    return {
        "source": "stooq",
        "ticker": ticker.upper(),
        "currency": None,
        "exchange": "STOOQ",
        "timezone": "UTC",
        "start_date": dates[0],
        "end_date": dates[-1],
        "dates": dates,
        "closes": closes,
    }


def estimate_drift_vol_from_closes(closes: np.ndarray, periods_per_year: int) -> dict[str, float | int]:
    """Estimate annualized drift and volatility from close-to-close log returns."""
    if closes.ndim != 1:
        raise ValueError("closes must be a 1D array")
    if len(closes) < 3:
        raise ValueError("at least 3 prices are required")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be > 0")

    log_returns = np.diff(np.log(closes))
    if len(log_returns) < 2:
        raise ValueError("at least 2 returns are required")

    mu_daily = float(np.mean(log_returns))
    sigma_daily = float(np.std(log_returns, ddof=1))
    mu_annual = mu_daily * periods_per_year
    sigma_annual = sigma_daily * np.sqrt(periods_per_year)

    return {
        "prices_used": int(len(closes)),
        "returns_used": int(len(log_returns)),
        "last_close": float(closes[-1]),
        "mu_daily_log_return": mu_daily,
        "sigma_daily_log_return": sigma_daily,
        "mu_annual": float(mu_annual),
        "sigma_annual": float(sigma_annual),
    }
