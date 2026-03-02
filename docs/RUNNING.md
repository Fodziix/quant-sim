# Running quant-sim

This file is the practical run guide for this project.

## 1) Prerequisites

- Python 3.10+
- `numpy`
- `scipy`

If either package is missing:

```bash
python3 -m pip install numpy scipy
```

## 2) Run Without Installing (Recommended)

From the project root:

```bash
cd /home/zxc/Projects/Code/Cloned/quant-sim
./quant-sim --help
```

This launcher sets `PYTHONPATH=src` automatically and runs the CLI.

## 3) Quick Smoke Test

Run all model families in one command:

```bash
./quant-sim run-all
```

Machine-readable output:

```bash
./quant-sim run-all --json
./quant-sim run-all --csv
```

## 4) Individual Commands

### Monte Carlo

```bash
./quant-sim monte-carlo \
  --s0 195 --k 200 --mu 0.08 --sigma 0.20 --t 0.0821917808 \
  --n-paths 100000 --seed 42
```

### Variance Reduction

Importance sampling:

```bash
./quant-sim variance-reduction \
  --method importance \
  --s0 5000 --crash-fraction 0.20 --sigma 0.15 --t 0.01984127 \
  --n-paths 100000 --seed 42
```

Antithetic variates:

```bash
./quant-sim variance-reduction \
  --method antithetic \
  --s0 100 --k 105 --sigma 0.20 --t 0.0821917808 \
  --n-paths 100000 --seed 42
```

Stratified sampling:

```bash
./quant-sim variance-reduction \
  --method stratified \
  --s0 100 --k 105 --sigma 0.20 --t 0.0821917808 \
  --n-paths 100000 --strata 10 --seed 42
```

### Particle Filter

```bash
./quant-sim particle-filter \
  --observations 0.50,0.52,0.55,0.58,0.61 \
  --prior-prob 0.50 --n-particles 5000 --process-vol 0.03 --obs-noise 0.03 \
  --seed 42
```

### Copula Modeling

```bash
./quant-sim copula \
  --probs 0.52,0.53,0.51,0.48,0.50 \
  --rho 0.6 --nu 4 --n-paths 200000 --seed 42
```

### Agent-Based Simulation

```bash
./quant-sim agent-based \
  --true-prob 0.65 --n-informed 10 --n-noise 50 --n-mm 5 \
  --steps 2000 --seed 42
```

### Market Ingest (Yahoo Finance)

Requires outbound internet access.

CBA (ASX):

```bash
./quant-sim ingest \
  --ticker CBA.AX --source yahoo --lookback-days 365 --asset-class equity
```

Bitcoin:

```bash
./quant-sim ingest \
  --ticker BTC-USD --source yahoo --lookback-days 365 --asset-class crypto
```

Alternative source (Stooq):

```bash
./quant-sim ingest \
  --ticker btcusd --source stooq --lookback-days 365 --asset-class crypto
```

Ingest + immediate probability estimate (example threshold):

```bash
./quant-sim ingest \
  --ticker CBA.AX --lookback-days 365 --asset-class equity \
  --k 170 --horizon-days 30 --n-paths 200000 --json
```

Notes:
- Google Finance does not expose a stable public API for direct CLI ingest.
- Stooq symbol formats differ from Yahoo (`BTC-USD` on Yahoo vs `btcusd` on Stooq).
- For ASX equities like `CBA.AX`, use Yahoo (`--source yahoo`).

### Forecast Price Quantiles (p10 / p50 / p90)

Example for CBA (30-day horizon):

```bash
./quant-sim forecast \
  --source yahoo --ticker CBA.AX --lookback-days 365 --asset-class equity \
  --horizon-days 30 --quantiles 0.1,0.5,0.9 --n-paths 200000 --json
```

Example for Bitcoin:

```bash
./quant-sim forecast \
  --source yahoo --ticker BTC-USD --lookback-days 365 --asset-class crypto \
  --horizon-days 30 --quantiles 0.1,0.5,0.9 --n-paths 200000 --json
```

Outputs include:
- `forecast.quantiles.p10`
- `forecast.quantiles.p50`
- `forecast.quantiles.p90`
- `forecast.expected_price`
- `forecast.mean_price_ci_95_low` / `forecast.mean_price_ci_95_high`

### Rolling Backtest (Accuracy Across Combinations)

Backtest multiple training windows and horizons in one run:

```bash
./quant-sim backtest \
  --source yahoo --ticker CBA.AX --lookback-days 1825 --asset-class equity \
  --lookbacks 63,126,252 --horizons 5,20,60 --quantiles 0.1,0.5,0.9 \
  --step 5 --json
```

Key outputs:
- `summary.best_by_mae`
- `summary.best_by_brier_up`
- `summary.best_by_directional_accuracy`
- `summary.best_by_calibration`
- `results[]` for every lookback/horizon combination

Notes:
- `lookbacks` and `horizons` are in bars (daily observations), not calendar days.
- For equities, `horizon=20` is roughly one trading month.
- Use `--start-date` / `--end-date` to constrain evaluation windows.
- Use `--engine mc --n-paths ...` if you want Monte Carlo backtest forecasts instead of analytic GBM.

## 5) Output Modes

All commands support:

- Text (default)
- JSON (`--json`)
- CSV (`--csv`)

Example:

```bash
./quant-sim agent-based --true-prob 0.65 --json
./quant-sim agent-based --true-prob 0.65 --csv
```

Note: `--json` and `--csv` are mutually exclusive.

## 6) Optional Installed Usage

If you want a global `quant-sim` executable in your Python environment:

```bash
python3 -m pip install -e . --no-build-isolation
quant-sim --help
```

If your environment blocks user-site installs, keep using `./quant-sim`.

## 7) BetaShares ETF Review (Full Crawl)

Run a full review of BetaShares ETF pages with objective/index/holdings/performance extraction:

```bash
python3 scripts/betashares_review.py --output-dir reports --max-workers 10
```

Outputs:
- `reports/betashares_funds_review_*.csv`
- `reports/betashares_funds_review_*.json`
- `reports/betashares_opportunities_*.json`
- `reports/betashares_errors_*.json`

The script excludes entries without an ASX code by default.  
To include those, add:

```bash
python3 scripts/betashares_review.py --output-dir reports --include-non-ticker
```

## 8) Troubleshooting

### `Permission denied` during `pip install -e .`

Use the local launcher:

```bash
./quant-sim --help
```

### `No module named quant_sim`

Run from project root and use the launcher:

```bash
cd /home/zxc/Projects/Code/Cloned/quant-sim
./quant-sim --help
```

### Check available command options

```bash
./quant-sim <command> --help
```

Examples:

```bash
./quant-sim run-all --help
./quant-sim monte-carlo --help
./quant-sim ingest --help
./quant-sim forecast --help
./quant-sim backtest --help
```
