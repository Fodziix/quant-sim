from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from quant_sim.forecast import (
    forecast_gbm_terminal_prices,
    forecast_gbm_terminal_prices_analytic,
)
from quant_sim.ingest import estimate_drift_vol_from_closes


def _quantile_label(q: float) -> str:
    return f"p{int(round(q * 100)):02d}"


def _parse_iso_date(value: str | None) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid ISO date: {value}") from exc


def _pinball_loss(y_true: float, y_pred: float, q: float) -> float:
    diff = y_true - y_pred
    if diff >= 0:
        return q * diff
    return (1.0 - q) * (-diff)


def run_rolling_backtest(
    dates: list[str],
    closes: np.ndarray,
    *,
    periods_per_year: int,
    lookbacks: list[int],
    horizons: list[int],
    quantiles: list[float],
    step: int = 5,
    start_date: str | None = None,
    end_date: str | None = None,
    engine: str = "analytic",
    n_paths: int = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Rolling backtest across lookback/horizon combinations.

    - For each evaluation point t, estimate mu/sigma on prior lookback window.
    - Forecast S_{t+h}.
    - Compare predicted distribution against realized close at t+h.
    """
    if len(dates) != len(closes):
        raise ValueError("dates and closes length mismatch")
    if len(closes) < 20:
        raise ValueError("not enough price history for backtest")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be > 0")
    if step <= 0:
        raise ValueError("step must be > 0")
    if not lookbacks or any(lb < 3 for lb in lookbacks):
        raise ValueError("lookbacks must contain integers >= 3")
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("horizons must contain integers >= 1")
    if not quantiles or any((q <= 0.0 or q >= 1.0) for q in quantiles):
        raise ValueError("quantiles must be in (0, 1)")
    if engine not in {"analytic", "mc"}:
        raise ValueError("engine must be one of: analytic, mc")

    q_set = sorted(set(float(q) for q in quantiles))
    if 0.5 not in q_set:
        q_set.append(0.5)
        q_set.sort()

    date_start = _parse_iso_date(start_date)
    date_end = _parse_iso_date(end_date)
    if date_start and date_end and date_start > date_end:
        raise ValueError("start_date must be <= end_date")

    n = len(closes)
    results: list[dict[str, Any]] = []

    for lookback in sorted(set(lookbacks)):
        for horizon in sorted(set(horizons)):
            if lookback >= n or horizon >= n:
                continue

            actual: list[float] = []
            spot: list[float] = []
            pred_up_prob: list[float] = []
            pred_q: dict[str, list[float]] = {_quantile_label(q): [] for q in q_set}
            target_dates: list[str] = []

            combo_offset = lookback * 10_000 + horizon
            eval_idx_min = lookback - 1
            eval_idx_max = n - horizon - 1

            for eval_idx in range(eval_idx_min, eval_idx_max + 1, step):
                target_idx = eval_idx + horizon
                target_d = date.fromisoformat(dates[target_idx])
                if date_start and target_d < date_start:
                    continue
                if date_end and target_d > date_end:
                    continue

                train_slice = closes[eval_idx - lookback + 1 : eval_idx + 1]
                stats = estimate_drift_vol_from_closes(train_slice, periods_per_year=periods_per_year)

                s0 = float(closes[eval_idx])
                mu = float(stats["mu_annual"])
                sigma = float(stats["sigma_annual"])

                if engine == "analytic":
                    fc = forecast_gbm_terminal_prices_analytic(
                        s0=s0,
                        mu=mu,
                        sigma=sigma,
                        horizon_days=float(horizon),
                        quantiles=q_set,
                    )
                else:
                    fc = forecast_gbm_terminal_prices(
                        s0=s0,
                        mu=mu,
                        sigma=sigma,
                        horizon_days=float(horizon),
                        quantiles=q_set,
                        n_paths=n_paths,
                        seed=seed + combo_offset + eval_idx,
                    )

                quantile_map = fc["quantiles"]
                for q in q_set:
                    label = _quantile_label(q)
                    pred_q[label].append(float(quantile_map[label]))

                pred_up_prob.append(float(fc["probability_above_spot"]))
                spot.append(s0)
                actual.append(float(closes[target_idx]))
                target_dates.append(dates[target_idx])

            if not actual:
                continue

            y = np.asarray(actual, dtype=float)
            s = np.asarray(spot, dtype=float)
            q50 = np.asarray(pred_q["p50"], dtype=float)

            err = q50 - y
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            mape = float(np.mean(np.abs(err) / np.maximum(y, 1e-12)) * 100.0)

            dir_pred = np.sign(q50 - s)
            dir_real = np.sign(y - s)
            directional_accuracy = float(np.mean(dir_pred == dir_real))

            up_obs = (y > s).astype(float)
            up_prob = np.asarray(pred_up_prob, dtype=float)
            brier_up = float(np.mean((up_prob - up_obs) ** 2))

            cal: dict[str, float] = {}
            pinball: dict[str, float] = {}
            cal_abs_errs: list[float] = []
            pinball_vals: list[float] = []
            for q in q_set:
                label = _quantile_label(q)
                pred = np.asarray(pred_q[label], dtype=float)
                empirical = float(np.mean(y <= pred))
                cal[f"{label}_empirical_cdf"] = empirical
                cal[f"{label}_target_cdf"] = q
                cal[f"{label}_cdf_error"] = empirical - q
                abs_err = abs(empirical - q)
                cal[f"{label}_abs_cdf_error"] = abs_err
                cal_abs_errs.append(abs_err)

                loss = float(np.mean([_pinball_loss(yy, pp, q) for yy, pp in zip(y, pred)]))
                pinball[f"{label}_pinball_loss"] = loss
                pinball_vals.append(loss)

            lower_q = q_set[0]
            upper_q = q_set[-1]
            lower_label = _quantile_label(lower_q)
            upper_label = _quantile_label(upper_q)
            lower_pred = np.asarray(pred_q[lower_label], dtype=float)
            upper_pred = np.asarray(pred_q[upper_label], dtype=float)
            interval_coverage = float(np.mean((y >= lower_pred) & (y <= upper_pred)))
            interval_target = float(upper_q - lower_q)

            mean_realized_log_return = float(np.mean(np.log(np.maximum(y, 1e-12) / np.maximum(s, 1e-12))))
            mean_pred_log_return = float(np.mean(np.log(np.maximum(q50, 1e-12) / np.maximum(s, 1e-12))))

            combo = {
                "lookback_bars": int(lookback),
                "horizon_bars": int(horizon),
                "n_forecasts": int(len(y)),
                "first_target_date": target_dates[0],
                "last_target_date": target_dates[-1],
                "mae_p50": mae,
                "rmse_p50": rmse,
                "mape_p50_pct": mape,
                "directional_accuracy": directional_accuracy,
                "brier_up": brier_up,
                "mean_abs_quantile_calibration_error": float(np.mean(cal_abs_errs)),
                "mean_pinball_loss": float(np.mean(pinball_vals)),
                "interval_coverage": interval_coverage,
                "interval_target": interval_target,
                "interval_coverage_error": interval_coverage - interval_target,
                "mean_realized_log_return": mean_realized_log_return,
                "mean_predicted_log_return_p50": mean_pred_log_return,
                "quantile_calibration": cal,
                "quantile_pinball_loss": pinball,
            }
            results.append(combo)

    if not results:
        raise ValueError("no valid backtest windows for the requested settings")

    results_sorted = sorted(results, key=lambda r: (r["mae_p50"], r["rmse_p50"]))
    best_by_mae = results_sorted[0]
    best_by_brier = min(results, key=lambda r: r["brier_up"])
    best_by_direction = max(results, key=lambda r: r["directional_accuracy"])
    best_by_calibration = min(results, key=lambda r: r["mean_abs_quantile_calibration_error"])

    return {
        "config": {
            "periods_per_year": periods_per_year,
            "lookbacks": sorted(set(lookbacks)),
            "horizons": sorted(set(horizons)),
            "quantiles": q_set,
            "step": step,
            "start_date": start_date,
            "end_date": end_date,
            "engine": engine,
            "mc_n_paths": n_paths if engine == "mc" else None,
        },
        "summary": {
            "num_combinations": len(results),
            "best_by_mae": best_by_mae,
            "best_by_brier_up": best_by_brier,
            "best_by_directional_accuracy": best_by_direction,
            "best_by_calibration": best_by_calibration,
        },
        "results": results_sorted,
    }
