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
