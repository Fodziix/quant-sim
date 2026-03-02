from __future__ import annotations

import numpy as np
from scipy.stats import norm


def forecast_gbm_terminal_prices(
    s0: float,
    mu: float,
    sigma: float,
    horizon_days: float,
    quantiles: list[float] | tuple[float, ...] = (0.10, 0.50, 0.90),
    n_paths: int = 100_000,
    seed: int = 42,
) -> dict[str, float | int | dict[str, float]]:
    """
    Monte Carlo forecast of terminal price distribution under GBM.

    Returns quantile prices and summary statistics for S_T.
    """
    if s0 <= 0:
        raise ValueError("s0 must be > 0")
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if horizon_days <= 0:
        raise ValueError("horizon_days must be > 0")
    if n_paths <= 1:
        raise ValueError("n_paths must be > 1")
    if not quantiles:
        raise ValueError("quantiles must not be empty")
    if any((q <= 0.0 or q >= 1.0) for q in quantiles):
        raise ValueError("all quantiles must be in (0, 1)")

    t_years = horizon_days / 365.0
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    st = s0 * np.exp((mu - 0.5 * sigma**2) * t_years + sigma * np.sqrt(t_years) * z)

    mean_price = float(np.mean(st))
    std_price = float(np.std(st, ddof=1))
    se_mean = std_price / np.sqrt(n_paths)
    mean_ci_low = mean_price - 1.96 * se_mean
    mean_ci_high = mean_price + 1.96 * se_mean
    prob_up_vs_spot = float(np.mean(st > s0))

    q_vals = np.quantile(st, np.asarray(quantiles, dtype=float))
    q_map = {f"p{int(round(q * 100)):02d}": float(v) for q, v in zip(quantiles, q_vals)}

    return {
        "horizon_days": float(horizon_days),
        "t_years": float(t_years),
        "sample_size": int(n_paths),
        "expected_price": mean_price,
        "std_price": std_price,
        "mean_price_ci_95_low": float(mean_ci_low),
        "mean_price_ci_95_high": float(mean_ci_high),
        "probability_above_spot": prob_up_vs_spot,
        "quantiles": q_map,
    }


def forecast_gbm_terminal_prices_analytic(
    s0: float,
    mu: float,
    sigma: float,
    horizon_days: float,
    quantiles: list[float] | tuple[float, ...] = (0.10, 0.50, 0.90),
) -> dict[str, float | dict[str, float]]:
    """
    Closed-form GBM forecast for terminal-price moments and quantiles.
    """
    if s0 <= 0:
        raise ValueError("s0 must be > 0")
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if horizon_days <= 0:
        raise ValueError("horizon_days must be > 0")
    if not quantiles:
        raise ValueError("quantiles must not be empty")
    if any((q <= 0.0 or q >= 1.0) for q in quantiles):
        raise ValueError("all quantiles must be in (0, 1)")

    t_years = horizon_days / 365.0
    drift = (mu - 0.5 * sigma**2) * t_years
    vol = sigma * np.sqrt(t_years)

    # E[S_T] and Var[S_T] for GBM.
    expected_price = s0 * np.exp(mu * t_years)
    variance_price = (s0**2) * np.exp(2 * mu * t_years) * (np.exp(sigma**2 * t_years) - 1.0)
    std_price = float(np.sqrt(max(variance_price, 0.0)))

    prob_above_spot = float(norm.cdf(drift / vol)) if vol > 0 else float(expected_price > s0)

    q_vals = [s0 * np.exp(drift + vol * norm.ppf(q)) for q in quantiles]
    q_map = {f"p{int(round(q * 100)):02d}": float(v) for q, v in zip(quantiles, q_vals)}

    return {
        "horizon_days": float(horizon_days),
        "t_years": float(t_years),
        "expected_price": float(expected_price),
        "std_price": std_price,
        "probability_above_spot": prob_above_spot,
        "quantiles": q_map,
    }
