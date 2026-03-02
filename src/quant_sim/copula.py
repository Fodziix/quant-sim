from __future__ import annotations

import numpy as np
from scipy.stats import norm, t as t_dist


def equicorrelation_matrix(dim: int, rho: float) -> np.ndarray:
    if dim < 2:
        raise ValueError("at least two probabilities are required")
    # Positive definiteness condition for equicorrelation.
    if not (-1.0 / (dim - 1) < rho < 1.0):
        raise ValueError(f"rho must be in (-1/{dim - 1}, 1)")
    mat = np.full((dim, dim), rho, dtype=float)
    np.fill_diagonal(mat, 1.0)
    return mat


def simulate_correlated_outcomes_gaussian(
    probs: list[float],
    corr_matrix: np.ndarray,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    d = len(probs)
    l = np.linalg.cholesky(corr_matrix)
    z = rng.standard_normal((n_paths, d))
    x = z @ l.T
    u = norm.cdf(x)
    return (u < np.asarray(probs)).astype(np.int8)


def simulate_correlated_outcomes_t(
    probs: list[float],
    corr_matrix: np.ndarray,
    nu: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    d = len(probs)
    l = np.linalg.cholesky(corr_matrix)
    z = rng.standard_normal((n_paths, d))
    x = z @ l.T
    s = rng.chisquare(df=nu, size=n_paths) / nu
    t_vals = x / np.sqrt(s[:, None])
    u = t_dist.cdf(t_vals, df=nu)
    return (u < np.asarray(probs)).astype(np.int8)


def compare_joint_extremes(
    probs: list[float],
    rho: float = 0.6,
    nu: int = 4,
    n_paths: int = 200_000,
    seed: int = 42,
) -> dict[str, float | int]:
    if n_paths <= 0:
        raise ValueError("n_paths must be > 0")
    if nu <= 2:
        raise ValueError("nu must be > 2")
    if any((p <= 0.0 or p >= 1.0) for p in probs):
        raise ValueError("all probs must be in (0, 1)")

    corr = equicorrelation_matrix(len(probs), rho)
    rng = np.random.default_rng(seed)

    gauss = simulate_correlated_outcomes_gaussian(probs, corr, n_paths, rng)
    t_out = simulate_correlated_outcomes_t(probs, corr, nu, n_paths, rng)

    p_sweep_gauss = float(np.all(gauss == 1, axis=1).mean())
    p_lose_gauss = float(np.all(gauss == 0, axis=1).mean())
    p_sweep_t = float(np.all(t_out == 1, axis=1).mean())
    p_lose_t = float(np.all(t_out == 0, axis=1).mean())

    p_sweep_ind = float(np.prod(probs))
    p_lose_ind = float(np.prod([1 - p for p in probs]))

    sweep_ratio = float("inf") if p_sweep_gauss == 0 else p_sweep_t / p_sweep_gauss
    lose_ratio = float("inf") if p_lose_gauss == 0 else p_lose_t / p_lose_gauss

    return {
        "independent_sweep_all": p_sweep_ind,
        "gaussian_sweep_all": p_sweep_gauss,
        "t_copula_sweep_all": p_sweep_t,
        "independent_lose_all": p_lose_ind,
        "gaussian_lose_all": p_lose_gauss,
        "t_copula_lose_all": p_lose_t,
        "t_vs_gaussian_sweep_ratio": sweep_ratio,
        "t_vs_gaussian_lose_ratio": lose_ratio,
        "sample_size": n_paths,
        "nu": nu,
        "rho": rho,
    }
