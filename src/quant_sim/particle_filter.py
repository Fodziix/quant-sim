from __future__ import annotations

import numpy as np
from scipy.special import expit, logit


class PredictionMarketParticleFilter:
    """Bootstrap particle filter with systematic resampling."""

    def __init__(
        self,
        n_particles: int = 5_000,
        prior_prob: float = 0.5,
        process_vol: float = 0.05,
        obs_noise: float = 0.03,
        seed: int = 42,
    ) -> None:
        if n_particles <= 0:
            raise ValueError("n_particles must be > 0")
        if not (0.0 < prior_prob < 1.0):
            raise ValueError("prior_prob must be in (0, 1)")
        if process_vol <= 0:
            raise ValueError("process_vol must be > 0")
        if obs_noise <= 0:
            raise ValueError("obs_noise must be > 0")

        self.n = n_particles
        self.process_vol = process_vol
        self.obs_noise = obs_noise
        self.rng = np.random.default_rng(seed)

        logit_prior = logit(prior_prob)
        self.logit_particles = logit_prior + self.rng.normal(0.0, 0.5, n_particles)
        self.weights = np.ones(n_particles) / n_particles
        self.history: list[float] = []

    def update(self, observed_price: float) -> float:
        if not (0.0 <= observed_price <= 1.0):
            raise ValueError("observed_price must be in [0, 1]")

        self.logit_particles += self.rng.normal(0.0, self.process_vol, self.n)
        prob_particles = expit(self.logit_particles)

        log_likelihood = -0.5 * ((observed_price - prob_particles) / self.obs_noise) ** 2
        log_weights = np.log(self.weights + 1e-300) + log_likelihood

        log_weights -= np.max(log_weights)
        self.weights = np.exp(log_weights)
        self.weights /= np.sum(self.weights)

        ess = 1.0 / np.sum(self.weights**2)
        if ess < self.n / 2:
            self._systematic_resample()

        estimate = self.estimate()
        self.history.append(estimate)
        return estimate

    def _systematic_resample(self) -> None:
        cumsum = np.cumsum(self.weights)
        u = (np.arange(self.n) + self.rng.uniform()) / self.n
        indices = np.searchsorted(cumsum, u)
        self.logit_particles = self.logit_particles[indices]
        self.weights = np.ones(self.n) / self.n

    def estimate(self) -> float:
        probs = expit(self.logit_particles)
        return float(np.average(probs, weights=self.weights))

    def credible_interval(self, alpha: float = 0.05) -> tuple[float, float]:
        probs = expit(self.logit_particles)
        order = np.argsort(probs)
        probs_sorted = probs[order]
        weights_sorted = self.weights[order]
        cumw = np.cumsum(weights_sorted)
        low_idx = np.searchsorted(cumw, alpha / 2)
        high_idx = np.searchsorted(cumw, 1 - alpha / 2)
        low_idx = min(low_idx, self.n - 1)
        high_idx = min(high_idx, self.n - 1)
        return float(probs_sorted[low_idx]), float(probs_sorted[high_idx])


def run_filter(
    observations: list[float],
    n_particles: int = 5_000,
    prior_prob: float = 0.5,
    process_vol: float = 0.05,
    obs_noise: float = 0.03,
    seed: int = 42,
) -> dict[str, float | int | list[float]]:
    if not observations:
        raise ValueError("observations must not be empty")

    pf = PredictionMarketParticleFilter(
        n_particles=n_particles,
        prior_prob=prior_prob,
        process_vol=process_vol,
        obs_noise=obs_noise,
        seed=seed,
    )
    for obs in observations:
        pf.update(obs)

    ci_low, ci_high = pf.credible_interval(alpha=0.05)
    return {
        "final_probability": pf.estimate(),
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "num_observations": len(observations),
        "history": [float(x) for x in pf.history],
    }
