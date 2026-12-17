# Cross-asset rotation, momentum and trend-timed leverage

Reproduce, from the repo root:
`.venv/bin/python -m research.rotation.fetch`, then `validate`, `run_dev`, `run_holdout`. All are `-m research.rotation.<name>`. Tables are in `research/rotation/out/` (gitignored).

## Protocol
- **Windows.** Dev is 2008-01-01 to 2021-12-31, because the data start 2006-12. Holdout is 2022-01-01 to 2026-12-16, evaluated once.
- **Variants.** 132 variants were tried, all on dev only. One was picked per family by dev Sharpe. Two canonical rules were added (SPY/SMA200/cash and 3x SPY/SMA200/cash). That makes 8 holdout evaluations. Nothing was tuned after the holdout.
- **Timing.** Signals use data through the prior close. Fills are at the next open, with open-to-open returns.
- **Costs.** 2 bps per side, or 3 bps for leveraged, EEM, DBC and VNQ. The cash leg earns the 13-week T-bill yield (`^IRX`) minus 10 bps. Sharpe uses a 4% risk-free rate, per protocol. That is harsh on 2008-2021, when rates were near 0.
- **Leveraged ETFs.** Simulated as L x open-to-open return, minus the expense ratio, minus (L-1) x (T-bill rate + 0.5%). Validation against the real ETFs (`out/validation.csv`) is below.
- **t-stats.** Circular block bootstrap, 20-day blocks, 2,000 draws. `t_rf` tests mean return over 4%. `t_vsSPY` tests the daily difference against SPY.
- **Placebo.** 1,000 circular shifts of the whole weight path inside the holdout. This keeps exposure, holdings, turnover and costs, and destroys timing. The percentile is the share of placebos with a lower Sharpe.

### Simulated leveraged ETFs vs real (close-to-close, total return, 0.5% spread)
| ETF | start | real CAGR | sim CAGR | daily corr | cumulative sim/real |
|---|---|---|---|---|---|
| SSO | 2006 | 13.5% | 13.7% | 0.996 | 1.03 |
| UPRO | 2009-07 | 29.8% | 30.1% | 0.998 | 1.04 |
| QLD | 2006 | 22.7% | 22.9% | 0.996 | 1.03 |
| TQQQ | 2010-02 | 37.6% | 37.8% | 0.999 | 1.03 |
| TMF | 2009-04 | -6.4% | -6.3% | 0.997 | 1.03 |

The simulation is accurate to about 3% cumulative over 14-17 years. The rule run on real UPRO and SSO matches the simulated run:
- UPRO, dev: 28.3% CAGR real vs 28.2% simulated.
- UPRO, holdout: 10.9% real vs 11.4% simulated.
- SSO holdout: Sharpe 0.31 real vs 0.32 simulated.

## Family results: dev winners, then holdout
Families:
- A: SPY/QQQ trend switch to cash, IEF or TLT.
- B: cross-sectional momentum (sector and asset-class ETFs).
- C: weekly sector reversal.
- D: trend-timed 2x/3x ETF.
- E: vol-managed exposure.
- F: GEM dual momentum.

`n` is the number of variants in the family. "% > SPY" is the share of the family's variants whose dev Sharpe beat SPY.

| Fam | n | dev median Sharpe | % > SPY | chosen on dev |
|---|---|---|---|---|
| A | 18 | 0.50 | 78% | SPY SMA100 / IEF |
| B | 36 | 0.37 | 22% | asset universe, 3-month lookback, top 1 |
| C | 12 | 0.25 | 0% | 1-week loser, top 1 |
| D | 40 | 0.62 | 100% | 3x SPY SMA100 / IEF |
| E | 24 | 0.50 | 67% | QQQ, 20-day vol, 20% target, cap 1x |
| F | 2 | 0.39 | 0% | SPY/EFA, 12-1 momentum, IEF |

SPY buy-and-hold on dev: CAGR 11.0%, Sharpe 0.42, MaxDD -52%.

| Rule | dev CAGR | dev Sharpe | dev MaxDD | **hold CAGR** | **hold Sharpe** | **hold MaxDD** | Expo | Trd/yr | t_rf | t vs SPY | placebo pct (Sharpe) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E vol-managed QQQ | 15.3% | 0.68 | -33% | 11.2% | 0.45 | -27% | 100% | 26 | 1.08 | 0.55 | 83 |
| D 3x SPY SMA100/IEF | 29.0% | 0.80 | -47% | 11.4% | 0.37 | -50% | 73% | 8.5 | 0.90 | 0.64 | 76 |
| D canonical 3x SPY SMA200/cash | 20.8% | 0.60 | -58% | 8.1% | 0.29 | -49% | 77% | 6.9 | 0.67 | 0.32 | 61 |
| A canonical SPY SMA200/cash | 8.8% | 0.44 | -25% | 7.2% | 0.31 | -18% | 77% | 6.9 | 0.73 | -0.61 | 62 |
| A SPY SMA100/IEF | 12.8% | 0.73 | -19% | 6.1% | 0.22 | -23% | 73% | 8.5 | 0.51 | -0.78 | 59 |
| F GEM | 9.7% | 0.41 | -32% | 5.1% | 0.14 | -22% | 82% | 2.0 | 0.38 | -1.02 | 38 |
| C 1-week reversal | 11.3% | 0.37 | -56% | 2.6% | 0.06 | -34% | 100% | 45 | 0.15 | -0.77 | 21 |
| B asset momentum | 15.3% | 0.60 | -32% | 1.8% | 0.01 | -43% | 97% | 6 | 0.01 | -0.72 | 26 |

### Holdout benchmarks
| | CAGR | Sharpe | MaxDD |
|---|---|---|---|
| SPY | 9.3% | 0.36 | -26% |
| QQQ | 10.5% | 0.37 | -36% |
| 2x SPY (sim) | 9.7% | 0.33 | -49% |
| 3x SPY (sim) | 7.7% | 0.33 | -66% |
| 3x QQQ (sim) | 3.6% | 0.35 | -81% |
| IEF | -1.2% | | -19% |
| TLT | -7.8% | | -40% |
| Cash at 4% | 4.0% | | 0% |

## Leverage view: SPY timed by SMA100, with IEF as the off asset
| Leverage | dev CAGR / Sharpe / MaxDD | hold CAGR / Sharpe / MaxDD | full 2008-26 CAGR / Sharpe / MaxDD |
|---|---|---|---|
| 1x | 12.8% / 0.73 / -19% | 6.1% / 0.22 / -23% | 11.0% / 0.59 / -23% |
| 2x | 20.9% / 0.77 / -34% | 9.1% / 0.32 / -37% | 17.7% / 0.65 / -37% |
| 3x | 29.0% / 0.80 / -47% | 11.4% / 0.37 / -50% | 24.1% / 0.69 / -50% |

Sharpe barely improves with leverage. Leverage mostly scales beta, so the drawdown scales with it.

**Monte Carlo.** 5,000 paths, 20-day blocks, 5 years, $5k start. Returns are drawn from the full 2008-2026 sample, so this includes 2008, which was in dev.

| Strategy | P(DD >= 50%) | P(end >= 10x) | median end | P(loss) | 10th-pct end |
|---|---|---|---|---|---|
| SPY buy-and-hold | 3% | 0% | $8.3k | 10% | $5.0k |
| 3x SPY buy-and-hold | 88% | 8.7% | $10.5k | 27% | $2.0k |
| Timed 1x | 0% | 0% | $8.4k | 2% | $6.2k |
| Timed 2x | 2% | 0% | $11.3k | 4% | $6.4k |
| Timed 3x | 19% | 3.4% | $14.7k | 5% | $6.3k |
| SMA200/cash 3x | 44% | 2.4% | $11.5k | 15% | $4.0k |

The 3x numbers are regime-dependent. Bootstrapping only dev gives P(DD >= 50%) of 13% and P(10x) of 6.6%. Bootstrapping only the holdout gives P(DD >= 50%) of 41%, P(10x) of 0.4% and a median end of $8.9k. The holdout figure is a short sample.

## Adversarial notes
- **Selection bias.** The best dev t_rf of about 3.2-3.4 is the maximum of 132 correlated trials. SMA100 beating SMA200 on dev is probably mostly 2008, a single crash. Dev was 14 years with essentially one major crisis.
- **Holdout Sharpe.** Every holdout Sharpe is at or below SPY's (0.36), except E at 0.45 and D at 0.37.
  - Both E and D have a placebo percentile under 85 and a t vs SPY under 0.7.
  - The holdout is 5 years with one bear year (2022), so statistical power is low. A Sharpe difference of about 0.3 is not detectable.
- **What the trend filter did in 2022.** The SMA100/IEF filter cut MaxDD from SPY's -26% to -23% (1x), and the SMA200/cash filter to -18%. That cost return in the whipsaw rebounds. Bonds also fell in 2022, so IEF as the off asset lost its diversification benefit.
- **Rotation (B, C, F).** Cross-sectional momentum and GEM were worse than SPY on dev, and the best variants were still dead out of sample. Weekly sector reversal had 45 trades per year, a dev Sharpe of 0.37 (below SPY) and holdout Sharpe 0.06.
- **Leveraged ETFs.** Leverage was not a source of edge. 3x buy-and-hold had a holdout Sharpe of 0.33, equal to SPY, with a -66% drawdown. Timing capped the drawdown but still left -50% in 2022.
- **Vol-managed (E).** E was long 100% of the time with a cap of 1x. It is a QQQ beta reducer, not a market timer, so a placebo shift keeps most of its exposure.
- **Account fit.** All chosen rules hold overnight with multi-day holds, so the PDT rule is not binding. Rule E rebalances weekly.
