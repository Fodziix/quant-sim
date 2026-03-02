from __future__ import annotations

import numpy as np


def estimate_binary_gbm(
    s0: float,
    k: float,
    mu: float,
    sigma: float,
    t: float,
    n_paths: int = 100_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Estimate P(S_T > K) under GBM with a 95% confidence interval."""
    if n_paths <= 0:
        raise ValueError("n_paths must be > 0")
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if t <= 0:
        raise ValueError("t must be > 0")

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    st = s0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * np.sqrt(t) * z)

    payoffs = (st > k).astype(float)
    p_hat = float(payoffs.mean())
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / n_paths))
    ci_low = max(0.0, p_hat - 1.96 * se)
    ci_high = min(1.0, p_hat + 1.96 * se)

    return {
        "probability": p_hat,
        "std_error": se,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "sample_size": n_paths,
    }
