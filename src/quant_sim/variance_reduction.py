from __future__ import annotations

import numpy as np
from scipy.stats import norm


def importance_sampling_rare_event(
    s0: float,
    crash_fraction: float,
    sigma: float,
    t: float,
    n_paths: int = 100_000,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """
    Importance sampling estimate for P(S_T < S0 * (1 - crash_fraction)).
    Drift is risk-neutral style (-0.5 * sigma^2) for the base process.
    """
    if n_paths <= 1:
        raise ValueError("n_paths must be > 1")
    if not (0.0 < crash_fraction < 1.0):
        raise ValueError("crash_fraction must be in (0, 1)")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if t <= 0:
        raise ValueError("t must be > 0")

    rng = np.random.default_rng(seed)
    k = s0 * (1.0 - crash_fraction)
    mu_original = -0.5 * sigma**2
    log_threshold = np.log(k / s0)
    mu_tilt = log_threshold / t

    z_tilt = rng.standard_normal(n_paths)
    log_returns_tilted = mu_tilt * t + sigma * np.sqrt(t) * z_tilt
    st_tilt = s0 * np.exp(log_returns_tilted)

    log_lr = (
        -0.5 * ((log_returns_tilted - mu_original * t) / (sigma * np.sqrt(t))) ** 2
        + 0.5 * ((log_returns_tilted - mu_tilt * t) / (sigma * np.sqrt(t))) ** 2
    )
    lr = np.exp(log_lr)

    payoffs = (st_tilt < k).astype(float)
    is_terms = payoffs * lr
    p_is = float(is_terms.mean())
    se_is = float(is_terms.std(ddof=1) / np.sqrt(n_paths))
    ci_is_low = max(0.0, p_is - 1.96 * se_is)
    ci_is_high = min(1.0, p_is + 1.96 * se_is)

    z_crude = rng.standard_normal(n_paths)
    st_crude = s0 * np.exp(mu_original * t + sigma * np.sqrt(t) * z_crude)
    p_crude = float((st_crude < k).mean())
    se_crude = float(np.sqrt(p_crude * (1.0 - p_crude) / n_paths))
    ci_crude_low = max(0.0, p_crude - 1.96 * se_crude)
    ci_crude_high = min(1.0, p_crude + 1.96 * se_crude)

    variance_reduction: float | None
    if se_is == 0.0 and se_crude > 0.0:
        variance_reduction = float("inf")
    elif se_is > 0.0 and se_crude > 0.0:
        variance_reduction = (se_crude / se_is) ** 2
    else:
        # Crude estimator variance cannot be estimated when no rare hits occur.
        variance_reduction = None

    return {
        "is_probability": p_is,
        "is_std_error": se_is,
        "is_ci_95_low": ci_is_low,
        "is_ci_95_high": ci_is_high,
        "crude_probability": p_crude,
        "crude_std_error": se_crude,
        "crude_ci_95_low": ci_crude_low,
        "crude_ci_95_high": ci_crude_high,
        "variance_reduction": variance_reduction,
        "sample_size": n_paths,
    }


def antithetic_binary(
    s0: float,
    k: float,
    sigma: float,
    t: float,
    n_paths: int = 100_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Antithetic variates estimator for P(S_T > K) under GBM."""
    if n_paths < 2:
        raise ValueError("n_paths must be >= 2")
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if t <= 0:
        raise ValueError("t must be > 0")

    n_pairs = n_paths // 2
    if n_pairs == 0:
        raise ValueError("n_paths must produce at least one antithetic pair")

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_pairs)
    drift = (-0.5 * sigma**2) * t
    vol = sigma * np.sqrt(t)

    st_pos = s0 * np.exp(drift + vol * z)
    st_neg = s0 * np.exp(drift - vol * z)

    paired = ((st_pos > k).astype(float) + (st_neg > k).astype(float)) / 2.0
    p_hat = float(paired.mean())
    se = float(paired.std(ddof=1) / np.sqrt(n_pairs)) if n_pairs > 1 else 0.0
    ci_low = max(0.0, p_hat - 1.96 * se)
    ci_high = min(1.0, p_hat + 1.96 * se)

    return {
        "probability": p_hat,
        "std_error": se,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "sample_size": n_pairs,
    }


def stratified_binary(
    s0: float,
    k: float,
    sigma: float,
    t: float,
    n_paths: int = 100_000,
    strata: int = 10,
    seed: int = 42,
) -> dict[str, float | int]:
    """Stratified Monte Carlo estimator for P(S_T > K)."""
    if n_paths <= 0:
        raise ValueError("n_paths must be > 0")
    if strata <= 1:
        raise ValueError("strata must be > 1")
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if t <= 0:
        raise ValueError("t must be > 0")

    n_per = n_paths // strata
    if n_per == 0:
        raise ValueError("n_paths must be at least as large as strata")

    rng = np.random.default_rng(seed)
    j = np.arange(strata)[:, None]
    u = (rng.random((strata, n_per)) + j) / strata
    z = norm.ppf(u)
    st = s0 * np.exp((-0.5 * sigma**2) * t + sigma * np.sqrt(t) * z)
    indicators = (st > k).astype(float)
    stratum_means = indicators.mean(axis=1)
    if n_per > 1:
        stratum_vars = indicators.var(axis=1, ddof=1)
    else:
        stratum_vars = np.zeros(strata)

    p_hat = float(stratum_means.mean())
    # Var(\hat p_strat) = sum_h w_h^2 * Var_h / n_h with equal weights w_h=1/strata.
    se = float(np.sqrt(np.sum(stratum_vars) / (strata**2 * n_per)))
    ci_low = max(0.0, p_hat - 1.96 * se)
    ci_high = min(1.0, p_hat + 1.96 * se)

    return {
        "probability": p_hat,
        "std_error": se,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "sample_size": n_per * strata,
        "strata": strata,
    }
