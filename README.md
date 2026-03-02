# quant-sim

Local CLI for prediction-market simulation methods:
- Monte Carlo
- Variance reduction
- Particle filter
- Copula dependency modeling
- Agent-based simulation
- Market data ingest (Yahoo/Stooq)
- Price forecast quantiles (p10/p50/p90)
- Rolling backtests across multiple lookback/horizon combinations

## How To Run

```bash
cd /home/zxc/Projects/Code/Cloned/quant-sim
./quant-sim --help
```

Fast smoke test (runs all model families with defaults):

```bash
./quant-sim run-all
```

For a full step-by-step guide, see:
- [docs/RUNNING.md](/home/zxc/Projects/Code/Cloned/quant-sim/docs/RUNNING.md)

## Output Formats

Use one output mode at a time:
- default text: no flag
- JSON: `--json`
- CSV: `--csv`

Examples:

```bash
./quant-sim run-all --json
./quant-sim run-all --csv
./quant-sim monte-carlo --s0 195 --k 200 --mu 0.08 --sigma 0.20 --t 0.0821917808 --json
./quant-sim ingest --source yahoo --ticker CBA.AX --lookback-days 365 --asset-class equity --json
./quant-sim ingest --source yahoo --ticker BTC-USD --lookback-days 365 --asset-class crypto --json
./quant-sim ingest --source stooq --ticker btcusd --lookback-days 365 --asset-class crypto --json
./quant-sim forecast --source yahoo --ticker CBA.AX --lookback-days 365 --horizon-days 30 --quantiles 0.1,0.5,0.9 --json
./quant-sim backtest --source yahoo --ticker CBA.AX --lookback-days 1825 --lookbacks 63,126,252 --horizons 5,20,60 --step 5 --json
```

`ingest` requires internet access. Google Finance is not included because it has no stable public API for this CLI workflow.
For ASX symbols like `CBA.AX`, Yahoo is the recommended source.

## BetaShares ETF Review (Full Crawl)

Run a full review of BetaShares ETF pages (objective, index info, holdings summary, fund-vs-index returns):

```bash
python3 scripts/betashares_review.py --output-dir reports --max-workers 10
```

This writes:
- `reports/betashares_funds_review_*.csv` (all parsed fields per ETF)
- `reports/betashares_funds_review_*.json` (raw structured rows)
- `reports/betashares_opportunities_*.json` (screened opportunities summary)
- `reports/betashares_errors_*.json` (crawl/parse errors)
