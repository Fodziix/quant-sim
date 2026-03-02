# BetaShares ETF Review (As of 2 March 2026)

- Universe reviewed: 102 BetaShares ASX-coded ETFs (live crawl completed 2 March 2026 UTC).
- Main outputs: `reports/betashares_funds_review_20260302_085533Z.csv` and `reports/betashares_opportunities_20260302_085533Z.json`.
- Performance figures are fund-page values and are mostly marked "As at 30 January 2026" on BetaShares pages.

## 1) Core Tracker Quality (Fund vs Index 1Y)

| Ticker | 1Y Fund | 1Y Index | 1Y Alpha | Fee | Net Assets |
|---|---:|---:|---:|---:|---:|
| A200 | 7.45% | 7.38% | +0.07pp | 0.04% | $9.79b |
| BGBL | 7.08% | 6.94% | +0.14pp | 0.08% | $3.43b |
| HGBL | 17.06% | 17.11% | -0.05pp | 0.11% | $2.10b |
| EX20 | 10.72% | 10.72% | +0.00pp | 0.25% | $0.65b |
| AGVT | 3.09% | 3.28% | -0.19pp | 0.22% | $1.16b |
| OZBD | 3.66% | 3.80% | -0.14pp | 0.19% | $1.10b |
| QPON | 5.19% | 5.36% | -0.17pp | 0.22% | $1.91b |

Observation: broad/core index products generally show tight 1Y tracking spreads (roughly +/-0.2pp for the strongest examples).

## 2) Hedged vs Unhedged (1Y Regime Signal)

| Pair | Unhedged 1Y | Hedged 1Y | Spread (Unhedged - Hedged) |
|---|---:|---:|---:|
| NDQ vs HNDQ | 6.05% | 18.20% | -12.15pp |
| QUS vs HQUS | -1.43% | 9.99% | -11.42pp |
| BGBL vs HGBL | 7.08% | 17.06% | -9.98pp |
| QLTY vs HQLT | 0.93% | 10.42% | -9.49pp |
| ETHI vs HETH | -3.28% | 6.51% | -9.79pp |
| F100 vs H100 | 19.31% | 20.62% | -1.31pp |

Observation: hedged variants outperformed materially over the last year in major global-equity pairs, consistent with an AUD-strength tailwind during that lookback window.

## 3) Non-Geared / Non-Short Dispersion (1Y)

Top 10:
- `MNRS` 140.47% (Global Gold Miners Currency Hedged ETF)
- `XMET` 108.39% (Energy Transition Metals ETF)
- `QAU` 78.28% (Gold Bullion Currency Hedged ETF)
- `URNM` 76.80% (Global Uranium ETF)
- `ARMR` 53.75% (Global Defence ETF)
- `ASIA` 48.45% (Asia Technology Tigers ETF)
- `QRE` 42.04% (Australian Resources Sector ETF)
- `BNKS` 39.85% (Global Banks Currency Hedged ETF)
- `SMLL` 34.27% (Australian Small Companies Select ETF)
- `HJPN` 32.81% (Japan Currency Hedged ETF)

Bottom 10:
- `CLDD` -28.19% (Cloud Computing ETF)
- `ATEC` -21.20% (S&#038;P/ASX Australian Technology ETF)
- `IIND` -10.29% (India Quality ETF)
- `HACK` -9.04% (Global Cybersecurity ETF)
- `USD` -7.57% (U.S. Dollar ETF)
- `CRYP` -7.08% (Crypto Innovators ETF)
- `FAIR` -6.56% (Australian Sustainability Leaders ETF)
- `ETHI` -3.28% (Global Sustainability Leaders ETF)
- `QNDQ` -1.48% (Nasdaq 100 Equal Weight ETF)
- `UMAX` -1.48% (S&#038;P 500 Yield Maximiser Complex ETF)

## 4) Structural-Drag Products (Trading Instruments, Not Buy-and-Hold Core)

- `BBUS`: 1Y fund -34.68%, 1Y index 15.90%, alpha -50.58pp, fee 1.32%.
- `BBOZ`: 1Y fund -10.72%, 1Y index 7.37%, alpha -18.09pp, fee 1.29%.
- `BEAR`: 1Y fund -2.75%, 1Y index 7.37%, alpha -10.12pp, fee 1.48%.
- `YANK`: 1Y fund -22.20%, 1Y index 12.19%, alpha -34.39pp, fee 1.38%.
- `BBFD`: 1Y fund -6.64%, 1Y index 2.50%, alpha -9.14pp, fee 0.99%.
- `BBAB`: 1Y fund 7.15%, 1Y index -3.08%, alpha +10.23pp, fee 0.99%.
- `GGFD`: 1Y fund 9.89%, 1Y index 2.50%, alpha +7.39pp, fee 0.99%.
- `GEAR`: 1Y fund 8.69%, 1Y index 7.37%, alpha +1.32pp, fee 0.78%.
- `GGUS`: 1Y fund 15.18%, 1Y index 15.90%, alpha -0.72pp, fee 0.80%.

Observation: inverse/geared outcomes show large path dependence and financing drag; these are tactical tools, not passive core allocations.

## 5) Potential Opportunities To Research

- **Core + satellite barbell**: keep core in low-fee, high-AUM broad exposures (`A200`, `BGBL`/`HGBL`) and size thematic satellites explicitly.
- **Currency-view expression**: use hedged vs unhedged pairs (`NDQ/HNDQ`, `QUS/HQUS`, `BGBL/HGBL`) as an AUD macro overlay rather than changing sector exposure.
- **Defensive carry sleeve**: cash/short-duration exposures (`AAA`, `MMKT`, `QPON`) show relatively stable positive 1Y outcomes with lower drawdown profile.
- **Concentration-aware momentum**: strong 1Y performers in commodities/resources (`QAU`, `URNM`, `MNRS`, `XMET`) can be treated as tactical trend sleeves, with strict risk limits.
- **Avoid long-horizon holding of inverse/geared shorts** unless using explicit short-term risk-off triggers and predefined exits.

## 6) Risk Flags

- 6 funds have management fees >= 1.00%, mostly in geared/short/complex strategies.
- 31 funds have net assets under A$50m, which can imply wider spreads and lower secondary-market depth.
- 19 funds do not yet show a full 1Y return history on the current page snapshot.

## Not Financial Advice

This is a quantitative screen from public ETF page data and should be validated against mandate fit, tax constraints, liquidity, and your risk budget before trading.
