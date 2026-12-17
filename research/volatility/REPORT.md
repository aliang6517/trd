# Volatility regime / vol-carry research (SPY, VIX ETPs)

Code: `fetch.py` (data), `lib.py` (engine/stats), `dev.py` (dev-only exploration, data < 2022-01-01), `final.py` (frozen rules, holdout 2022-01-03 -> 2026-12-16, writes `out/results.md` with every full table).
Run: `.venv/bin/python research/volatility/fetch.py; ... dev.py; ... final.py`.

## Conventions
- Signal at close t, trade at close t+1 (conservative one-day delay), return earned from t+2. Idle cash earns 4%. Costs 3 bps/side for SVXY/VIXY/SSO/UPRO, 2 bps for SPY. Borrow 7%/yr on levered portion for scaled-return leverage.
- Stats: Sharpe with 4% rf; t = Newey-West (10 lags) on daily excess returns. Placebo = 1,000 circular shifts of the position series (same trades, same exposure), percentile of real Sharpe.
- Variants tried (dev): S1 16, S2 12 (8 vol/ratio + 4 VRP), S3 9, S4 6 = **43 backtests**, plus 3 predictive regressions. Thresholds in the "robustness" tables are shown for information, not used for selection.
- Data caveat: SVXY actual history = -1x until 2018-02-28, -0.5x after. VIXY/UVXY/VXX are adjusted-price series with extreme decay; SVIX only from 2022-03 (not used for rules). Holdout is therefore entirely the -0.5x SVXY.

## Findings (all on the sealed holdout, 1x, after costs)

| Rule | Dev Sharpe / MaxDD | Holdout CAGR | Sharpe | MaxDD | NW t | Placebo pctile | Verdict |
|---|---|---|---|---|---|---|---|
| S1 hold SVXY when VIX/VIX3M<0.90 (16 variants) | 0.89 / -35% | -1.4% | -0.20 | -39% | -0.47 | 5 (worse than random) | DEAD |
| S2 hold SPY when VIX/VIX3M<0.95 else cash (12) | 0.64 / -13% | 4.4% | 0.09 | -33% | 0.19 | 15 | DEAD |
| S3 buy SPY after VIX +15% day & backwardation, hold 10d (9) | 0.13 / -39% | 5.9% | 0.25 | -9% | 0.73 | 59 | DEAD (noise; 9% exposure) |
| S4 long VIXY after VIX +15% day (6) | 0.18 / -44% | -11.9% | -0.70 | -58% | -1.55 | 15 | DEAD |

Benchmarks, holdout: SPY BH 9.4% CAGR, Sharpe 0.37, DD -24.5%; SVXY BH 10.9%, Sharpe 0.36, DD -46%; cash 4%. Dev: SPY BH (2007-21) 10.6%, Sharpe 0.40, DD -55%; SVXY BH (2011-21) 10.2%, DD -95%.

Honest bottom line: nothing here is REAL. Two rules looked good in dev (S1 NW t 2.9, S2 Sharpe 0.64 with DD -13% vs -55%) and both collapsed out of sample. Both were products of a single threshold cliff: neighbouring thresholds (0.85/0.95) already differed wildly in dev, a classic overfit signature.

## S1: short-vol carry (SVXY, contango filter)
- Dev (2011-10..2021): 33.8% CAGR, DD -35%, 62% exposure, 29 trades/yr. But the real instrument was -1x; with pre-2018 returns halved (counterfactual -0.5x) dev is 17.4%, Sharpe 0.67 vs 0.43 for buy-hold. Edge there is mostly drawdown avoidance, not return.
- Feb 2018: SVXY fell -32% (Feb 5) and -83% (Feb 6). The rule was flat on both days only because VIX/VIX3M was already above 0.90 by Jan 31/Feb 1 (1.02 on Feb 2) and with a 1-day delay. This is partly luck: a gap from a 0.85 ratio to a -80% day cannot be filtered. Unfiltered BH SVXY dev DD -95%.
- Holdout: -1.4% CAGR vs +10.9% for just holding SVXY. The filter exits after vol has spiked and re-enters after it has already mean-reverted (whipsaw, 26 trades/yr), so it keeps the losses and misses the rebound. Placebo percentile 5: a random same-exposure schedule beats it 95% of the time.
- Leverage (holdout, scaled, 7% borrow): 2x CAGR -11%, DD -66%; 3x CAGR -23%, DD -83%. MC (holdout bootstrap) P(DD>=50%) 19% / 86% / 99%; P(10x) ~0%. With a single -80% day at a random time (position-weighted) P(DD>=50%) at 1x rises to 63%; with a -40% day (what Feb-2018 does to a -0.5x ETF) 54%. Bootstrapping full history (contains the real Feb-2018 day) gives 1x P(DD>=50%) 19%, P(10x) 2.5%, but that rests on a 2011-2017 bull in short vol; not evidence of an edge.
- Unconditional SVXY buy-hold has a real carry premium in holdout (10.9%, Sharpe 0.36, t 0.9) but carries -46% to -95% drawdowns and is no better than SPY per unit risk.
- Availability: SVXY, SVIX, VIXY, UVXY, VXX are ordinary listed products and are typically tradable (long) at Alpaca; I could not verify shortability. Short UVXY/VXX/VIXY is usually hard-to-borrow with high fees, so I only tested long SVXY (also no short-side borrow modelled). Treat as unverified.

## S2: equity exposure by term structure (VIX/VIX3M)
- Dev looked excellent (Sharpe 0.64 vs 0.40, DD -13% vs -55%), mostly by sidestepping 2008 and 2020. Holdout: 4.4% CAGR, Sharpe 0.09, DD -33% (worse than SPY BH DD -24.5% because whipsaws leave you out on rebounds and in on selloffs, e.g. Apr 2025). Placebo pctile 15.
- Vol-level and VIX-jump filters tested in dev were no better. VIX level cap (<20) cut returns without improving Sharpe.
- VRP (VIX minus 21d realized vol) as predictor of 21d forward SPY return: dev beta +0.33%/sd (NW t 0.8), holdout -0.16% (t -0.3): no predictive power either way. VIX/VIX3M ratio flipped sign (holdout +1.21%/sd, t 2.2: more backwardation -> higher forward returns), i.e. opposite to the timing rule, consistent with the rule failing; with 43+ looks, treat as noise-but-not-supportive.
- Leveraged (SSO/UPRO actual, holdout): 2x CAGR 1.7%, DD -56%, P(DD>=50%) 38%; 3x CAGR -1.7%, DD -72%, P(DD>=50%) 78%, P(10x) 0.3%. Buy-hold UPRO had 7.7%/DD -64%/P(10x) 3.5%, so timing made leverage worse.

## S3: buy SPY after VIX spike with backwardation
- 9 variants; in dev only the loosest (N=15%, hold 10d) was positive, and weakly; larger spikes (N>=25%) had negative Sharpe, the opposite of the "bigger panic, bigger bounce" story (events are in 2008/2020 where selling continued). Holdout 5.9% CAGR at 9% exposure but t 0.7, placebo 59th percentile. DEAD, low-conviction either way.

## S4: long vol timing (VIXY)
- Unconditional long VIXY: -54%/yr in dev, -41%/yr in holdout (structural roll decay). No tested trigger (backwardation, VIX9D/VIX>1, VVIX/VIX, VIX jump) produced positive expectancy in dev (best Sharpe 0.18); the dev-best lost 12%/yr in holdout. DEAD. Long vol is at best a convex hedge, not a return source.

## Risks / caveats
- Holdout is ~5 years with essentially two vol events (Oct-2022 regime, Aug-2024 and Apr-2025 spikes); low power. A DEAD verdict here means "no evidence", and the dev edge for S1/S2 failed cheaply, which is the stronger statement.
- Yahoo VIX9D/VIX3M closes are used contemporaneously with SPY closes; no intraday timing issues considered. Costs of 3 bps are likely optimistic for SVXY in a spike.
- PDT: all signals trade at the close and hold overnight, so they are not day trades in themselves; 20-30 round trips a year is fine in a margin account.
- Not tested: short VIXY/UVXY (HTB, Alpaca shortability unverified), actual VIX futures/term-structure roll yield, SVIX (-1x) rules, options.

Full tables: `out/results.md` (gitignored; regenerate with `final.py`).
