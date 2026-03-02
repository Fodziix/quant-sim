from __future__ import annotations

import numpy as np


class PredictionMarketABM:
    """Simple agent-based simulation for prediction-market price discovery."""

    def __init__(
        self,
        true_prob: float,
        n_informed: int = 10,
        n_noise: int = 50,
        n_mm: int = 5,
        seed: int = 42,
    ) -> None:
        if not (0.0 < true_prob < 1.0):
            raise ValueError("true_prob must be in (0, 1)")
        if min(n_informed, n_noise, n_mm) < 0:
            raise ValueError("agent counts must be >= 0")
        if (n_informed + n_noise + n_mm) == 0:
            raise ValueError("at least one agent is required")

        self.true_prob = true_prob
        self.price = 0.50
        self.price_history = [self.price]
        self.best_bid = 0.49
        self.best_ask = 0.51
        self.n_informed = n_informed
        self.n_noise = n_noise
        self.n_mm = n_mm
        self.volume = 0.0
        self.informed_pnl = 0.0
        self.noise_pnl = 0.0
        self.rng = np.random.default_rng(seed)

    def step(self) -> None:
        total = self.n_informed + self.n_noise + self.n_mm
        r = self.rng.random()
        if r < self.n_informed / total:
            self._informed_trade()
        elif r < (self.n_informed + self.n_noise) / total:
            self._noise_trade()
        else:
            self._mm_update()
        self.price_history.append(self.price)

    def _informed_trade(self) -> None:
        signal = self.true_prob + self.rng.normal(0.0, 0.02)
        if signal > self.best_ask + 0.01:
            size = min(0.1, abs(signal - self.price) * 2)
            self.price += size * self._kyle_lambda()
            self.volume += size
            self.informed_pnl += (self.true_prob - self.best_ask) * size
        elif signal < self.best_bid - 0.01:
            size = min(0.1, abs(self.price - signal) * 2)
            self.price -= size * self._kyle_lambda()
            self.volume += size
            self.informed_pnl += (self.best_bid - self.true_prob) * size
        self.price = float(np.clip(self.price, 0.01, 0.99))
        self._update_book()

    def _noise_trade(self) -> None:
        direction = self.rng.choice([-1, 1])
        size = float(self.rng.exponential(0.02))
        self.price += direction * size * self._kyle_lambda()
        self.price = float(np.clip(self.price, 0.01, 0.99))
        self.volume += size
        self.noise_pnl -= abs(self.price - self.true_prob) * size * 0.5
        self._update_book()

    def _mm_update(self) -> None:
        spread = max(0.02, 0.05 * (1 - self.volume / 100))
        self.best_bid = self.price - spread / 2
        self.best_ask = self.price + spread / 2

    def _kyle_lambda(self) -> float:
        sigma_v = abs(self.true_prob - self.price) + 0.05
        sigma_u = 0.1 * np.sqrt(max(self.n_noise, 1))
        return sigma_v / (2 * sigma_u)

    def _update_book(self) -> None:
        spread = self.best_ask - self.best_bid
        self.best_bid = self.price - spread / 2
        self.best_ask = self.price + spread / 2

    def run(self, steps: int = 1_000) -> np.ndarray:
        if steps <= 0:
            raise ValueError("steps must be > 0")
        for _ in range(steps):
            self.step()
        return np.asarray(self.price_history)


def run_agent_based(
    true_prob: float,
    n_informed: int = 10,
    n_noise: int = 50,
    n_mm: int = 5,
    steps: int = 2_000,
    seed: int = 42,
) -> dict[str, float | int]:
    sim = PredictionMarketABM(
        true_prob=true_prob,
        n_informed=n_informed,
        n_noise=n_noise,
        n_mm=n_mm,
        seed=seed,
    )
    prices = sim.run(steps=steps)
    final_price = float(prices[-1])

    return {
        "true_probability": true_prob,
        "starting_price": 0.50,
        "final_price": final_price,
        "convergence_error": abs(final_price - true_prob),
        "price_t_25pct": float(prices[max(1, steps // 4)]),
        "price_t_50pct": float(prices[max(1, steps // 2)]),
        "price_t_75pct": float(prices[max(1, (3 * steps) // 4)]),
        "total_volume": float(sim.volume),
        "informed_pnl": float(sim.informed_pnl),
        "noise_pnl": float(sim.noise_pnl),
        "steps": steps,
    }
