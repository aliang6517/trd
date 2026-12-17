# ML combination of weak features (walk-forward) - research report

Reproduce: `research/ml/run.sh research/ml/run_wf.py; ... pick_config.py; ... placebo.py -1 0; placebo.py 0 50; placebo.py 50 100; ... holdout.py; .venv/bin/python research/ml/build_report.py`
(`run.sh` only exists because LightGBM on macOS needs libomp; it borrows the copy bundled with scikit-learn.)

## Verdict up front
The ML combination does **not** find a tradeable long-only edge that single rules miss. Out-of-sample rank skill is real but tiny and is mostly
macro/vol-regime drift timing (top features: `irx_d20`, `irx_d5`, `vix_minus_rv`, `tnx`), which is a beta-timing effect, not stock-picking.
Once a trading rule is imposed and costs are charged, exposure-matched alpha is statistically indistinguishable from the shuffled-label null before 2022
and is either economically negligible (A) or negative (B) in the sealed 2022+ holdout.

| Rank | Candidate (frozen on 2011-2021) | Holdout CAGR | Sharpe | MaxDD | alpha t (NW / block-boot) | Placebo pctl (holdout t / Sharpe), 100 runs | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | **A**: LightGBM, sign of next-day return, pooled panel of 10 ETFs, long when p>0.55, weight=clip((p-0.55)/0.10,0,1)/10 | 4.9% (cash 4.1%) | 0.72 | -0.9% | 2.06 / 2.07 | 99th / 90th (selection-aware: 99th / 94th) | **WEAK**: avg exposure 1.6%, alpha 0.7%/yr of capital ($35/yr on $5k). Pre-2022 selection t was 1.64 = 50th pct of the best-of-64 placebo, so the holdout hit is 1 of 2 tries at ~1%, not a robust signal |
| 2 | **B**: linear (L2 logistic), sign of 5d return, per-symbol, SPY only, long when p>0.55 | 4.6% | 0.10 | -15.7% | -0.21 / -0.21 | 57th / 37th | **DEAD**: beta at 25% exposure with zero alpha; SPY B&H 9.3% / Sharpe 0.37 |
| - | Everything else (62 other configs; the 8 magnitude/IC-only sets) | not traded / not selected | | | | | **DEAD** as trading rules |

Configurations tried: 16 walk-forward prediction sets (linear/LightGBM x sign/magnitude x 1d/5d x pooled/per-symbol; hyperparameters fixed a priori, not tuned);
8 sign sets x 4 thresholds (0.50/0.55/0.60/0.65) x 2 universes (panel / SPY-only) = **64 trading configs** for selection; 2 frozen candidates went through the holdout.
Disclosure: after generating the all-config table I printed its holdout columns once (before writing the freeze script); the candidates were defined mechanically
from `select_pre2022.csv` and would not have changed, but the holdout is not perfectly virgin. Threshold grid was widened from 3 to 4 values before that peek.

## Design
- Data: `research/data.py` (read-only) for 10 ETFs + ^VIX/^VIX3M/^IRX; `^TNX` cached in `research/ml/data/`. Panel 2008-01 .. 2026-12-15, 47.7k symbol-days, 34 features, all computed from data up to close t (returns 1/5/20/60/252, RSI2/14, distance to SMA20/50/200, realized vol 5/20/60, vol ratio, VIX level/changes/z/term/VIX-minus-RV, ^IRX & ^TNX level/changes, slope, relative returns, VIX x ret5, day-of-week, turn-of-month).
- Targets: close-t -> close-t+1 and close-t -> close-t+5 return sign and (clipped, 3 sd) magnitude; pooled panel and per-symbol.
- Walk-forward: expanding window, retrain every calendar year (test years 2011..2026), training rows end at least 6 trading days before the first test day (5-day purge + embargo for overlapping 5d labels). Features standardised on train only.
- Models: L2 logistic (C=0.02) / Ridge; LightGBM (150 trees, lr 0.02, 4 leaves, depth 3, min_child 300 pooled / 40 per-symbol, subsample 0.7, colsample 0.5, lambda 50).
- Rule: decide at close t, hold to close t+1 (needs MOC-type fills; no PDT issue for the daily rebalance only if done as MOC on a cash account - otherwise this is ~100-300 day trades/yr and hits the PDT limit in margin accounts under $25k). Long-only, cash earns 4%. Costs: max(2 bp, $0.01/share) per unit of turnover (adjusted prices overstate old per-share cost slightly = conservative).
- Statistic used for selection and "alpha": return over an **exposure-matched** mix of the buy-and-hold benchmark and 4% cash (removes the free beta from a long-only rule), Newey-West t (10 lags); block-bootstrap t (10-day blocks, 2,000 reps) reported for the candidates.
- Placebo: all training labels permuted inside each training window, full walk-forward, 8 sets x 64 configs, 100 runs. Two comparisons: same config, and selection-aware (pick the best-of-64 on pre-2022 t in every placebo run, then look at its holdout).

## Findings, adversarially
1. **Skill exists as IC, not as P&L.** Within-symbol OOS AUC for sign targets is 0.50-0.52 (A's model: 0.510 pre-2022, 0.511 holdout; positive in 11/16 years, with 2012-2014 and 2022 negative). 5d magnitude IC is 0.04-0.06 (LightGBM, positive in 13-14 of 16 years) but 5-day labels overlap, so its effective t is far smaller than it looks, and I did not trade it (doing so would add configs).
2. **Probabilities are too compressed for the rule.** Equity up-day base rate ~54%, models rarely reach p>0.55; exposure is 0-4% for the 1d models and the high Sharpe ratios of those rules are Sharpe of a tiny sleeve over cash. The 5d per-symbol models are almost always >0.5 and degenerate into buy-and-hold at 60-78% exposure with exposure-matched alpha t of 0.2-0.6 pre-2022.
3. **Selection is the story.** The best of 64 pre-2022 configs has alpha t = 1.64; the placebo's best-of-64 averages 1.67 (p95 2.44, max 2.98). I.e. the in-sample selection gain is exactly what luck produces. Nothing clears even t=2 before 2022.
4. **Holdout.** A's holdout t of 2.06 is the only result above the placebo's typical range, but it earns 0.7%/yr on capital with 1.6% average exposure; scaling the sleeve (k=10, post-hoc, no borrowing needed) gives 11.6% CAGR / Sharpe 0.71 / maxDD -9.4% in-holdout, which is a post-hoc number on a window that already selected it by t; I do not count it. B loses to the benchmark and its leverage is destructive (3x: maxDD -46%, P(50% DD in 5y) 29%).
5. **Placebo comparability caveat.** Shuffled-label models have almost no probability dispersion, so their average holdout exposure for A is 0.3% vs 1.6% real; "same config" percentiles favour A mechanically. The selection-aware column (99th/94th) and the pre-2022 column (50th) are the fairer reads.
6. **Importance stability.** LightGBM per-year importances are stable (consecutive-year Spearman 0.83-0.90, top-5 Jaccard ~0.6), dominated by short-rate changes and VIX-minus-realized-vol. Stable != causal: with ~19 years of data, rate-change features are a handful of independent regimes (2008-09, 2013 taper, 2020, 2022 hikes). Price-pattern features (RSI, SMA distance, returns) hardly appear in the top 5 of the tree models, i.e. combining many weak technical features adds nothing the single rules did not already (not) have. Linear coefficient signs are consistent in only 50% of features across years.
7. **Costs / PDT.** Daily rebalancing of a 10-ETF sleeve is hundreds of trades/yr; fine on costs at 2 bp for liquid ETFs but not compatible with a margin account under $25k unless held multi-day.

## Leverage / Monte Carlo
Because neither candidate is a real edge, leverage is not recommended; the table in the appendix shows it anyway (1x/2x/3x on holdout returns, borrowing 7% only on exposure above 100%, 5,000-path 20-day block bootstrap, 5 years, $5k). No path reaches 10x for A, and for B 3x has a 29% probability of a 50% drawdown.

## Open leads (not tested, to avoid unrecorded extra configs)
- Trading the 5d magnitude predictions (IC 0.05) with vol-targeted sizing; likely still macro-regime timing.
- Rate-change features deserve a pure macro-timing study with proper degrees-of-freedom accounting.


# Appendix: generated tables

## Frozen candidates (chosen on 2011-2021 only)
- A (max alpha-t, all 64): lgbm/sign1/pooled/thr=0.55/panel  (pre-2022 alpha-t 1.64, expo 0.04, Sharpe 0.54)
- B (max alpha-t, expo>15%): linear/sign5/persym/thr=0.55/spy  (pre-2022 alpha-t 0.55, expo 0.59, Sharpe 0.56)

## Candidates: pre-2022 vs sealed holdout (net of costs; t = block-bootstrap, block=10d)
`alpha` = return over exposure-matched mix of benchmark and 4% cash. `t_boot_sr` = t of excess-over-cash mean.
|                  |   CAGR |   Sharpe |   MaxDD |   Expo |   Trd_yr |   alpha_ann |   alpha_t_nw |   t_boot_alpha |   t_boot_sr |    N |
|:-----------------|-------:|---------:|--------:|-------:|---------:|------------:|-------------:|---------------:|------------:|-----:|
| ('A', 'pre2022') |  0.05  |    0.544 |  -0.031 |  0.038 |  638.418 |       0.005 |        1.639 |          1.644 |       2.544 | 2769 |
| ('A', 'holdout') |  0.049 |    0.722 |  -0.009 |  0.016 |  336.338 |       0.007 |        2.064 |          2.065 |       2.292 | 1243 |
| ('B', 'pre2022') |  0.114 |    0.56  |  -0.337 |  0.59  |  128.594 |       0.01  |        0.552 |          0.546 |       2.151 | 2769 |
| ('B', 'holdout') |  0.046 |    0.101 |  -0.157 |  0.245 |  140.901 |      -0.006 |       -0.215 |         -0.212 |       0.253 | 1243 |

## Benchmarks over holdout window (2022-01-03 -> 2026-12-15)
|                    |   CAGR |   Sharpe |   MaxDD |   Expo |    N |
|:-------------------|-------:|---------:|--------:|-------:|-----:|
| SPY buy&hold       |  0.093 |    0.368 |  -0.245 |      1 | 1243 |
| EW 10-ETF buy&hold |  0.095 |    0.43  |  -0.185 |      1 | 1243 |
| 4% cash            |  0.041 |  nan     |   0     |      0 | 1243 |
| QQQ buy&hold       |  0.105 |    0.37  |  -0.34  |      1 | 1243 |
| GLD buy&hold       |  0.15  |    0.606 |  -0.349 |      1 | 1243 |
| TLT buy&hold       | -0.075 |   -0.686 |  -0.398 |      1 | 1243 |

## Leverage view on holdout returns (risky exposure x k, cash stays 4%, borrow 7%/yr only above 100% exposure; k=10 is informational/post-hoc) and 5-yr block-bootstrap MC from $5k (5,000 paths, block 20d, resampled from holdout days)
|                     |   CAGR |   Sharpe |   MaxDD |   P_dd50 |   P_10x |   median_end_usd |
|:--------------------|-------:|---------:|--------:|---------:|--------:|-----------------:|
| ('A', 1)            |  0.049 |    0.722 |  -0.009 |    0     |   0     |          6351.97 |
| ('A', 2)            |  0.057 |    0.722 |  -0.018 |    0     |   0     |          6603.49 |
| ('A', 3)            |  0.064 |    0.721 |  -0.028 |    0     |   0     |          6861.41 |
| ('A', 10)           |  0.116 |    0.709 |  -0.094 |    0     |   0     |          8779.57 |
| ('B', 1)            |  0.046 |    0.101 |  -0.157 |    0     |   0     |          6544.48 |
| ('B', 2)            |  0.039 |    0.082 |  -0.322 |    0.033 |   0     |          6613.04 |
| ('B', 3)            |  0.02  |    0.068 |  -0.464 |    0.286 |   0     |          6332.18 |
| ('B', 10)           | -0.306 |    0.04  |  -0.966 |    0.997 |   0.021 |          1349.5  |
| ('SPY buy&hold', 1) |  0.093 |    0.368 |  -0.245 |    0.005 |   0     |          8562.12 |
| ('SPY buy&hold', 2) |  0.081 |    0.282 |  -0.484 |    0.388 |   0.005 |          8844.95 |
| ('SPY buy&hold', 3) |  0.036 |    0.254 |  -0.664 |    0.855 |   0.032 |          7890.76 |

## OOS yearly metrics: lgbm/sign1/pooled  (candidate A)
|   year |   ic_pooled |   ic_sym |   auc_pooled |   auc_sym |
|-------:|------------:|---------:|-------------:|----------:|
|   2011 |       0.02  |    0.02  |        0.524 |     0.523 |
|   2012 |      -0.014 |   -0.015 |        0.487 |     0.485 |
|   2013 |      -0.028 |   -0.027 |        0.483 |     0.484 |
|   2014 |      -0.029 |   -0.029 |        0.484 |     0.482 |
|   2015 |       0.038 |    0.033 |        0.529 |     0.526 |
|   2016 |       0.033 |    0.03  |        0.509 |     0.507 |
|   2017 |       0.045 |    0.047 |        0.519 |     0.521 |
|   2018 |       0.012 |    0.017 |        0.51  |     0.51  |
|   2019 |       0.034 |    0.04  |        0.512 |     0.514 |
|   2020 |       0.032 |    0.045 |        0.535 |     0.545 |
|   2021 |       0.034 |    0.048 |        0.513 |     0.514 |
|   2022 |      -0.065 |   -0.054 |        0.473 |     0.477 |
|   2023 |      -0.005 |   -0.006 |        0.509 |     0.508 |
|   2024 |       0.067 |    0.07  |        0.534 |     0.533 |
|   2025 |       0.069 |    0.073 |        0.535 |     0.536 |
|   2026 |       0.004 |    0.016 |        0.496 |     0.5   |

mean within-symbol AUC pre-2022: 0.5101, holdout: 0.5107; years with AUC_sym>0.5: 11/16

## OOS yearly metrics: linear/sign5/persym  (candidate B)
|   year |   ic_pooled |   ic_sym |   auc_pooled |   auc_sym |
|-------:|------------:|---------:|-------------:|----------:|
|   2011 |       0.096 |    0.133 |        0.539 |     0.559 |
|   2012 |       0.025 |    0.118 |        0.506 |     0.553 |
|   2013 |      -0.091 |   -0.087 |        0.465 |     0.465 |
|   2014 |      -0.056 |   -0.057 |        0.475 |     0.47  |
|   2015 |       0.114 |    0.077 |        0.566 |     0.535 |
|   2016 |       0.004 |    0.048 |        0.5   |     0.511 |
|   2017 |      -0.011 |    0.007 |        0.492 |     0.51  |
|   2018 |      -0.002 |    0.042 |        0.498 |     0.527 |
|   2019 |      -0.02  |   -0.057 |        0.489 |     0.469 |
|   2020 |       0.042 |    0.03  |        0.518 |     0.518 |
|   2021 |       0.101 |    0.095 |        0.554 |     0.536 |
|   2022 |       0.037 |    0.068 |        0.519 |     0.531 |
|   2023 |      -0.021 |    0.01  |        0.494 |     0.513 |
|   2024 |       0.091 |    0.086 |        0.545 |     0.531 |
|   2025 |      -0.05  |   -0.055 |        0.486 |     0.477 |
|   2026 |       0.01  |    0.035 |        0.499 |     0.512 |

mean within-symbol AUC pre-2022: 0.5139, holdout: 0.5129; years with AUC_sym>0.5: 12/16

## All 16 walk-forward prediction sets: mean OOS IC / AUC (within-symbol = time-series skill; pooled mixes in cross-sectional)
|                               |   IC_sym_pre |   IC_sym_hold |   IC_pool_pre |   IC_pool_hold | pos_years   |   AUC_sym_pre |   AUC_sym_hold |
|:------------------------------|-------------:|--------------:|--------------:|---------------:|:------------|--------------:|---------------:|
| ('linear', 'sign1', 'pooled') |      -0.0032 |       -0.0022 |       -0.0043 |         0.0032 | 6/16        |        0.4999 |         0.4961 |
| ('linear', 'sign1', 'persym') |       0.0118 |        0.0121 |        0.0071 |         0.0071 | 10/16       |        0.5072 |         0.5059 |
| ('linear', 'sign5', 'pooled') |      -0.0097 |        0.0127 |       -0.0233 |         0.0101 | 9/16        |        0.4957 |         0.4991 |
| ('linear', 'sign5', 'persym') |       0.0317 |        0.0287 |        0.0185 |         0.0136 | 12/16       |        0.5139 |         0.5129 |
| ('linear', 'mag1', 'pooled')  |       0.0203 |        0.0074 |        0.0149 |         0.0048 | 11/16       |      nan      |       nan      |
| ('linear', 'mag1', 'persym')  |       0.0253 |        0.0148 |        0.0132 |         0.002  | 12/16       |      nan      |       nan      |
| ('linear', 'mag5', 'pooled')  |       0.0382 |        0.0522 |        0.0212 |         0.0465 | 12/16       |      nan      |       nan      |
| ('linear', 'mag5', 'persym')  |       0.0483 |        0.0691 |        0.0128 |         0.0368 | 13/16       |      nan      |       nan      |
| ('lgbm', 'sign1', 'pooled')   |       0.0191 |        0.02   |        0.0161 |         0.0142 | 11/16       |        0.5101 |         0.5107 |
| ('lgbm', 'sign1', 'persym')   |       0.0099 |        0.029  |        0.0091 |         0.0203 | 11/16       |        0.5074 |         0.5203 |
| ('lgbm', 'sign5', 'pooled')   |       0.0334 |        0.0454 |        0.0262 |         0.0397 | 12/16       |        0.5106 |         0.5191 |
| ('lgbm', 'sign5', 'persym')   |       0.0532 |        0.0325 |        0.0381 |         0.0015 | 13/16       |        0.5244 |         0.5162 |
| ('lgbm', 'mag1', 'pooled')    |       0.0274 |        0.0379 |        0.0221 |         0.0323 | 11/16       |      nan      |       nan      |
| ('lgbm', 'mag1', 'persym')    |       0.0318 |        0.03   |        0.0274 |         0.0211 | 13/16       |      nan      |       nan      |
| ('lgbm', 'mag5', 'pooled')    |       0.0434 |        0.0548 |        0.0273 |         0.0488 | 13/16       |      nan      |       nan      |
| ('lgbm', 'mag5', 'persym')    |       0.061  |        0.0605 |        0.0328 |         0.0212 | 14/16       |      nan      |       nan      |

## Feature-importance stability (pooled models, per-year refits)
- lgbm/sign1: mean consecutive-year Spearman of |importance| = 0.88; mean top-5 Jaccard = 0.60; most frequent top-5: irx_d5(16/16), tnx_d5(13/16), vix_minus_rv(12/16), tnx_d20(9/16), ret1(8/16), irx_d20(6/16)
- lgbm/sign5: mean consecutive-year Spearman of |importance| = 0.86; mean top-5 Jaccard = 0.59; most frequent top-5: irx_d20(16/16), vix_minus_rv(15/16), tnx(12/16), irx(10/16), vix(6/16), tnx_d20(5/16)
- lgbm/mag5: mean consecutive-year Spearman of |importance| = 0.90; mean top-5 Jaccard = 0.61; most frequent top-5: irx_d20(15/16), vix_minus_rv(10/16), irx(9/16), tnx(9/16), tnx_d20(8/16), vix_term(6/16)
- linear/sign5: mean consecutive-year Spearman of |importance| = 0.83; mean top-5 Jaccard = 0.61, share of coefs with same sign in >=80% of years 0.50; most frequent top-5: rel20(13/16), rel20_spy(12/16), rv60(10/16), vix_x_ret5(10/16), vix_term(6/16), ret60(5/16)

## Shuffled-label placebo (100 runs; every training set label-permuted, full walk-forward, all 64 configs)
|                                                              |   real_pre_t |   pctl_pre_t |   real_hold_t |   pctl_hold_t |   real_hold_sharpe |   pctl_hold_sharpe |   placebo_hold_sharpe_p95 |
|:-------------------------------------------------------------|-------------:|-------------:|--------------:|--------------:|-------------------:|-------------------:|--------------------------:|
| ('A', 'same config, placebo vs real')                        |        1.639 |         1    |         2.064 |          0.99 |              0.722 |               0.9  |                     0.803 |
| ('B', 'same config, placebo vs real')                        |        0.552 |         0.85 |        -0.215 |          0.57 |              0.101 |               0.37 |                     0.656 |
| ('A', 'selection-aware (best of 64 by pre-2022 t, per run)') |        1.639 |         0.5  |         2.064 |          0.99 |              0.722 |               0.94 |                     0.808 |
| ('B', 'selection-aware (best of 64 by pre-2022 t, per run)') |        0.552 |         0.19 |        -0.215 |          0.69 |              0.101 |               0.18 |                     0.485 |

Placebo distribution of the pre-2022 max alpha-t (best of 64): mean 1.67, p95 2.44, max 2.98; real = 1.64
Placebo mean holdout exposure of same-config A: 0.003 vs real 0.016

