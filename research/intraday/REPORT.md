# Intraday patterns in SPY 1-min SIP bars - research report

Data: SPY 1-min SIP, 2023-12-18 -> 2026-12-16 (752 RTH sessions). Develop on < 2026-01-01 (2 years, ~500 sessions); holdout 2026-01-01 -> 2026-12-16 evaluated once.
Variants tried (dev grid, n>=30 trades): **89** across 5 hypotheses (plus ~0 post-holdout tuning). Fixed design choices (SPY only, 1% catastrophic stop) not tuned.
Costs: 2 bps/side (4 bps round trip; SPY's 1c half-spread = 0.2 bp so the 2 bp floor binds), 3 bps/side for leveraged ETFs. Entry = open of bar after signal bar; exit = open of bar x or the 15:59 bar close. 1% stop checked intrabar.
PDT = greedy causal rule, <=3 day trades per rolling 5 sessions, full equity per trade. CASH = cash account, T+1 settlement => ~50% of equity per daily trade. UNCON = unconstrained reference only (not achievable at <$25k margin).
Sharpe uses 4% rf; strategy return includes 4% on idle cash (generous: Alpaca pays less), so Sharpe = Sharpe of the trading overlay. CAGR - 4% = overlay alpha.

## Benchmarks

| window | CAGR | Sharpe | MaxDD |
|---|---|---|---|
| SPY B&H holdout (n=241d) | 2.2% | -0.04 | -11.6% |
| SPY B&H dev (n=511d) | 19.9% | 0.98 | -19.0% |
| 4% cash | 4.0% | - | 0% |

## Chosen rule per hypothesis: dev vs holdout (SPY)

| family | rule | dev n | dev gross bps | dev net bps | dev boot-t | HO n | HO gross bps | HO net bps | RT cost bps | HO boot-t (clustered, 5d blocks) | placebo pct (random days / random time) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H1_intraday_mom | f30|z>0.5|e330 | 50 | 16.4 | 12.4 | 1.82 | 32 | 5.6 | 1.6 | 4.0 | 0.23 | 90 / 44 |
| H2_letf_flow | dayz>2|e360 | 32 | 9.3 | 5.3 | 0.77 | 18 | -5.1 | -9.1 | 4.0 | -2.34 | 13 / 0 |
| H3_close_imbalance | lasthrz>0.5|cont|e380 | 34 | 4.6 | 0.6 | 0.12 | 16 | 5.8 | 1.8 | 4.0 | 0.62 | 94 / 83 |
| H4_gap_fade | gapz>1|both|x120 | 53 | 7.7 | 3.7 | 0.47 | 38 | 1.3 | -2.7 | 4.0 | -0.39 | 59 / 55 |
| H5_lunch_breakout | ratio<0.8|w300|x360 | 169 | 2.0 | -2.0 | -0.79 | 67 | 3.8 | -0.2 | 4.0 | -0.08 | nan / nan |

H5 placebo n/a in closed form (event-timed entries); its holdout net is negative anyway.

## Holdout portfolio results by constraint (1x, SPY shares)

| rule | mode | trades/yr | exposure | CAGR | Sharpe | MaxDD |
|---|---|---|---|---|---|---|
| f30|z>0.5|e330 (H1) | uncon | 33 | 2.0% | 4.6% | 0.22 | -1.7% |
| f30|z>0.5|e330 (H1) | pdt | 31 | 1.9% | 4.7% | 0.28 | -1.7% |
| f30|z>0.5|e330 (H1) | cash | 33 | 1.0% | 4.3% | 0.22 | -0.7% |
| dayz>2|e360 (H2) | uncon | 19 | 0.6% | 2.3% | -1.93 | -0.7% |
| dayz>2|e360 (H2) | pdt | 19 | 0.6% | 2.3% | -1.93 | -0.7% |
| dayz>2|e360 (H2) | cash | 19 | 0.3% | 3.2% | -1.93 | -0.3% |
| lasthrz>0.5|cont|e380 (H3) | uncon | 17 | 0.2% | 4.4% | 0.63 | -0.1% |
| lasthrz>0.5|cont|e380 (H3) | pdt | 17 | 0.2% | 4.4% | 0.63 | -0.1% |
| lasthrz>0.5|cont|e380 (H3) | cash | 17 | 0.1% | 4.2% | 0.63 | -0.1% |
| gapz>1|both|x120 (H4) | uncon | 40 | 4.8% | 2.9% | -0.38 | -2.7% |
| gapz>1|both|x120 (H4) | pdt | 40 | 4.8% | 2.9% | -0.38 | -2.7% |
| gapz>1|both|x120 (H4) | cash | 40 | 2.4% | 3.5% | -0.38 | -1.2% |
| ratio<0.8|w300|x360 (H5) | uncon | 70 | 7.1% | 3.9% | -0.08 | -0.5% |
| ratio<0.8|w300|x360 (H5) | pdt | 66 | 6.6% | 3.7% | -0.23 | -0.5% |
| ratio<0.8|w300|x360 (H5) | cash | 70 | 3.5% | 4.0% | -0.08 | -0.2% |

## Leverage view (PDT mode, holdout, via 3bp/side leveraged ETF) and 5y block-bootstrap MC from $5k

MC resamples the holdout daily series (blocks of 10d, 5,000 paths, 1,260 days). Only ~240 holdout days -> wide uncertainty; a negative-edge series is simply bootstrapped as negative.

| rule | lev | CAGR | Sharpe | MaxDD | P(DD>=50%) | P(10x) | median end $ |
|---|---|---|---|---|---|---|---|
| f30|z>0.5|e330 (H1) | 1x | 4.1% | 0.01 | -1.8% | 0.0% | 0.0% | 6,139 |
| f30|z>0.5|e330 (H1) | 2x | 6.0% | 0.41 | -3.5% | 0.0% | 0.0% | 6,769 |
| f30|z>0.5|e330 (H1) | 3x | 7.9% | 0.55 | -5.2% | 0.0% | 0.0% | 7,433 |
| dayz>2|e360 (H2) | 1x | 1.9% | -2.26 | -0.8% | 0.0% | 0.0% | 5,481 |
| dayz>2|e360 (H2) | 2x | 0.9% | -1.76 | -1.5% | 0.0% | 0.0% | 5,214 |
| dayz>2|e360 (H2) | 3x | -0.1% | -1.57 | -2.6% | 0.0% | 0.0% | 4,958 |
| lasthrz>0.5|cont|e380 (H3) | 1x | 4.0% | -0.08 | -0.1% | 0.0% | 0.0% | 6,103 |
| lasthrz>0.5|cont|e380 (H3) | 2x | 5.1% | 0.97 | -0.2% | 0.0% | 0.0% | 6,409 |
| lasthrz>0.5|cont|e380 (H3) | 3x | 6.1% | 1.29 | -0.3% | 0.0% | 0.0% | 6,729 |
| gapz>1|both|x120 (H4) | 1x | 2.1% | -0.65 | -2.8% | 0.0% | 0.0% | 5,443 |
| gapz>1|both|x120 (H4) | 2x | 2.5% | -0.24 | -5.9% | 0.0% | 0.0% | 5,441 |
| gapz>1|both|x120 (H4) | 3x | 2.8% | -0.10 | -9.0% | 0.0% | 0.0% | 5,413 |
| ratio<0.8|w300|x360 (H5) | 1x | 2.3% | -1.00 | -0.9% | 0.0% | 0.0% | 5,499 |
| ratio<0.8|w300|x360 (H5) | 2x | 4.6% | 0.15 | -1.6% | 0.0% | 0.0% | 6,024 |
| ratio<0.8|w300|x360 (H5) | 3x | 6.9% | 0.54 | -2.3% | 0.0% | 0.0% | 6,593 |

## Same rules on QQQ (holdout, unconstrained, 2bp/side) - cross-asset check, no re-tuning

| rule | HO n | gross bps | net bps | boot-t |
|---|---|---|---|---|
| f30|z>0.5|e330 | 46 | 3.9 | -0.1 | -0.03 |
| dayz>2|e360 | 19 | 5.4 | 1.4 | 0.25 |
| lasthrz>0.5|cont|e380 | 13 | 12.4 | 8.4 | 1.42 |
| gapz>1|both|x120 | 44 | 0.8 | -3.2 | -0.35 |
| ratio<0.8|w300|x360 | 56 | -3.3 | -7.3 | -1.94 |

## Dev grid (top 3 per family by dev net t; full table in out/grid_dev.csv)

| family | name | n | gross_bps | net_bps | t_net | t_gross_naive | hit | family_null_p | t_naive_daily |
|---|---|---|---|---|---|---|---|---|---|
| H1_intraday_mom | f30|z>0.5|e330 | 50 | 16.43 | 12.43 | 1.82 | 2.6 | 0.6 | 0.0 | 1.92 |
| H1_intraday_mom | f30|z>0.5|e360 | 50 | 8.13 | 4.13 | 1.16 | 2.05 | 0.46 | 0.12 | 1.04 |
| H2_letf_flow | dayz>2|e360 | 32 | 9.28 | 5.28 | 0.77 | 1.42 | 0.47 | 0.2 | 0.81 |
| H4_gap_fade | gapz>1|both|x120 | 53 | 7.72 | 3.72 | 0.47 | 0.89 | 0.51 | 0.49 | 0.43 |
| H4_gap_fade | gapz>0.75|longonly|x120 | 41 | 6.66 | 2.66 | 0.27 | 0.59 | 0.54 | 0.56 | 0.24 |
| H4_gap_fade | gapz>1|longonly|x120 | 32 | 6.87 | 2.87 | 0.22 | 0.54 | 0.53 | 0.56 | 0.23 |
| H2_letf_flow | dayz>2|e375 | 32 | 4.86 | 0.86 | 0.13 | 0.83 | 0.5 | 0.47 | 0.15 |
| H3_close_imbalance | lasthrz>0.5|cont|e380 | 34 | 4.63 | 0.63 | 0.12 | 0.81 | 0.56 | 0.57 | 0.11 |
| H2_letf_flow | dayz>2|e330 | 31 | 3.11 | -0.89 | -0.08 | 0.26 | 0.42 | 0.58 | -0.08 |
| H1_intraday_mom | f30|hiVolume|e330 | 151 | 2.95 | -1.05 | -0.32 | 0.93 | 0.47 | 0.8 | -0.33 |
| H5_lunch_breakout | ratio<0.8|w300|x360 | 169 | 2.04 | -1.96 | -0.79 | 0.79 | 0.43 | 0.66 | -0.76 |
| H3_close_imbalance | lasthrz>0.5|rev|e380 | 34 | -3.15 | -7.15 | -1.16 | -0.47 | 0.38 | 1.0 | -1.07 |
| H3_close_imbalance | dayretz>1.5|cont|e380 | 72 | 0.93 | -3.07 | -1.19 | 0.33 | 0.43 | 1.0 | -1.1 |
| H5_lunch_breakout | ratio<0.8|w300|x390 | 169 | 0.03 | -3.97 | -1.3 | 0.01 | 0.42 | 0.85 | -1.28 |
| H5_lunch_breakout | ratio<99|w300|x360 | 344 | 1.57 | -2.43 | -1.38 | 0.92 | 0.45 | 0.89 | -1.43 |

## Verdicts (adversarial)

Reproduce: `.venv/bin/python research/intraday/fetch.py spy; fetch.py QQQ TQQQ; explore.py; final.py` (run from research/intraday). Holdout was computed by final.py only (first run crashed on a markdown formatter at the very end; rerun is deterministic, no rule changes).

- H1 intraday momentum (first 30-min return -> last hour, |z|>0.5): REAL-looking in dev (+16 bps gross, family-null p=0.003 on the sign-flip max-t test, 0.015 Bonferroni over 5 families) but the dev edge is all 2025 (2024: +1.8 bps gross, 19 trades; 2025: +25 bps, dominated by April-2025 tail days, one trade +235 bps). Holdout: 32 trades, +5.6 gross / +1.6 net bps, boot-t 0.23, placebo 90th pct (days) / 44th (time). Verdict: WEAK/DEAD. Holdout net edge ~ 0, cannot be distinguished from noise; 4 bps round-trip cost eats it.
- H3 last-10-min continuation after strong last hour: 16 holdout trades, +1.8 bps net, t 0.6, placebo 94/83; dev t 0.1 (34 trades). Too few trades to claim anything. Verdict: DEAD (untestable at SPY costs; 4 bps RT vs ~10-min SPY moves of a few bps).
- H2 leveraged-ETF rebalancing flow: dev +9 gross on 32 trades (not significant), holdout -5 gross / -9 net, t -2.3. DEAD.
- H4 gap fade: holdout net -2.7 bps, t -0.4. DEAD. H5 lunch-compression breakout: dev net negative in every variant, holdout -0.2 bps. DEAD.
- Constraints: every rule trades 17-70 times/yr, so PDT (<=3 per 5 days) barely binds; cash account halves capital. None earns more than ~0.7% over the 4% cash yield in holdout; max exposure under 7% so leverage 3x only scales ~0 edge (MC: P(50% DD)=0%, P(10x)=0% for all; the MC just compounds the ~4% cash yield).
- Caveat: with 4 bps round-trip cost on SPY, an intraday signal needs >=~8 bps gross per trade AND frequent firing to matter; the best candidate fires ~30x/yr, so even a real 10 bps edge is ~0.03%/day of equity at 1x. This family cannot move a $5k account without leverage and is not a path to 10x.
