# Calendar / event / overnight anomalies (daily OHLC, 2006-12 .. 2026-12)

Reproduce: `.venv/bin/python research/calendar_effects/run.py` (log in `out/run_log.txt`, tables in `out/*.csv`). Engine: `engine.py`. FOMC list: `fomc_dates.csv`
(scheduled meeting decision days 2005-2026 typed from the Fed's FOMC calendars, https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm; no unscheduled
meetings; **entered from memory, not machine-verified** - a few dates could be wrong).

## Method
- Two legs per day: overnight (close[t-1]->open[t]) and intraday (open->close). Every rule is a 0/1 position per leg; trades happen only at MOC/MOO.
- Costs per side = max(2 bp, $0.01/adj. price) charged on every position change (SPY 2 bp; adj. prices understate old prices so the 1c floor is conservative). 2x-cost sensitivity shown.
- Excess return = strategy - 4%/252 charged only while invested (idle cash earns 4%, generous vs Alpaca). t-stat = Newey-West (10 lags) on daily excess. Sharpe uses 4% rf.
- Placebo = same run structure (same number/length of holds) placed at random dates in the same period, 1,000 draws, statistic = mean daily excess; percentile of the real result.
- Dev = before 2022-01-01 (15 yr); holdout = 2022-01-01 -> 2026-12-16 (~5 yr), evaluated once. Signals (down day, VIX) use the same-day close (MOC at ~3:50pm; minor look-ahead).
- Variants tried: 29 rules x 10 ETFs = **290** dev scans (thresholds fixed round numbers, none tuned). Bonferroni 5% needs |t| >= 3.76 (best dev t on SPY was 2.4).
- Disclosure: an early run had a cash-accrual bug (idle cash credited twice a day) which made everything look like a Sharpe 1-4 anomaly; fixed. Holdout figures from that buggy run
  were seen before finalists were re-picked under the stated rule (top-3 distinct dev t on SPY + the a-priori FOMC overnight). Nothing was tuned on them, but treat the holdout as slightly contaminated.

## 1. Overnight vs intraday (the headline anomaly is real gross, dead net)
Mean gross return, % per year (simple, dev | holdout): SPY ON 8.7|7.3 vs ID 3.3|3.3; QQQ 12.4|9.6 vs 5.3|3.5; IWM 12.8|10.5 vs -1.4|-3.5; XLF 12.2|4.3 vs -3.0|5.3; TLT 3.3|-8.4 vs 4.1|1.2.
Overnight > intraday on most equity ETFs in both samples. But SPY gross overnight edge = 3.4 bp/night (dev), 2.9 bp (hold) vs 4 bp round-trip cost (2 bp x 2 sides, before any auction slippage).
QQQ 4.9/3.8 bp vs 4 bp. So net: SPY ON_all holdout CAGR -2.1%, Sharpe -0.53, maxDD -27.5%, t -1.25 (dev t -1.5). Conditional versions (after down day / VIX>20 / VIX>25 / down&VIX>20 / down<-1%) are
all below 3.8 t even gross-of-multiplicity (dev t 0.1 .. 1.3) and holdout t -0.8 .. 0.75. **Overnight-only holding: DEAD after costs** (works only if you can execute at ~0.5 bp, i.e. not for a retail Alpaca account).

## 2. Final candidates (SPY, costs included). Dev -> Holdout
| Rule | Dev t | Dev placebo pct | Hold CAGR | Hold Sharpe | Hold maxDD | Hold t (NW) | Hold placebo pct | t @2x cost | Expo | Trades/yr |
|---|---|---|---|---|---|---|---|---|---|---|
| FOMC 2-day (close t-2 -> close t) | 2.38 | 99.4 | 3.8% | -0.03 | -5.3% | -0.06 | 47.6 | -0.21 | 6% | 8 |
| Combo: TOM(last2+first3) or pre-FOMC day or pre-holiday day or ON after (down day & VIX>20) | 1.89 | 97.5 | 11.1% | 0.66 | -13.2% | 1.55 | 96.1 | 1.08 | 39% | 54 |
| Turn of month, first 3 days | 1.55 | 88.0 | 5.1% | 0.19 | -9.3% | 0.39 | 60.9 | 0.23 | 14% | 12 |
| FOMC overnight (a priori, close t-1 -> open t) | 0.99 | 92.9 | 5.3% | 0.90 | -0.5% | 2.03 | 94.6 | 1.48 | 2% | 8 |
Benchmarks holdout: SPY B&H CAGR 9.5%, Sharpe 0.38, maxDD -24.6%, expo 100%; QQQ B&H 10.8%, Sharpe 0.38, DD -34.8%; cash 4%. (Dev: SPY 10.4%, Sharpe 0.39, DD -55%.)
Everything else on SPY (28 rules) has dev t < 2.4. Pre-holiday day: dev t 0.6 (hold 1.2); NFP (approx first-Friday) dev t -0.4; Opex week dev -0.3; quarter-end -0.7; Monday/Friday/weekend all |t|<1.2 dev.
Cross-ETF holdout (not used for selection): FOMC overnight t>0 on 8/10 ETFs (QQQ 2.5, XLK 2.5, TLT 2.7, IWM 1.9); 2-day FOMC ~0 everywhere; combo positive on 8/10 but max t 1.7.

## 3. Verdicts
- **FOMC overnight drift (close before -> open of announcement day): WEAK.** Right sign in both samples and 8/10 ETFs, ~+0.2%/event gross; placebo ~93-95th pct in both, holdout t 2.0, but only 40 holdout events,
  dev t 1.0, fails 2x cost (t 1.5) and the post-2015 literature says the drift decayed. Profit ~1%/yr on the whole account. Not tradable as a standalone: $5k x 8 events/yr x 0.2% = ~$80/yr.
- **Event/stress basket (combo): WEAK.** Holdout CAGR 11.1% vs B&H 9.5% with maxDD -13% vs -25% (39% exposure), placebo 96th pct both samples, but t only 1.5 (1.9 dev), 54 trades/yr, t 1.1 at 2x cost, 266 events overlapping with
  an equity-premium exposure. It is mostly "be long 39% of the time, in the better days", not a proven edge. Unadjusted for ~290 variants it is nowhere near significance.
- **Turn of month / FOMC 2-day / pre-holiday / NFP / opex / quarter-end / DOW / conditional overnight: DEAD** (dev not significant, holdout ~0 or negative).
Overall the family has no REAL finding after realistic costs; the famous gross anomalies are smaller than the ~4 bp of MOC/MOO round-trip cost or too sparse to matter.

## 4. Leverage and Monte Carlo (SPY, scaled returns, 7% borrow on levered portion; MC = 5,000 x 5y block-bootstrap (20d) of full-sample daily returns, start $5k)
| Rule | L | Hold CAGR | Hold Sharpe | Hold maxDD | P(50% DD) | P(10x) | Median end $ |
|---|---|---|---|---|---|---|---|
| FOMC overnight | 1/2/3 | 5.3/6.4/7.5% | 0.90/0.88/0.87 | -0.5/-1.0/-1.5% | 0/0/0 | 0/0/0 | 6.4k/6.6k/6.9k |
| Combo | 1/2/3 | 11.1/15.9/19.5% | 0.66/0.60/0.59 | -13/-28/-41% | 0/6.7%/40% | 0/0/0.9% | 7.9k/8.7k/9.3k |
| TOM first3 | 1/2/3 | 5.1/5.2/5.0% | 0.19/0.15/0.14 | -9/-21/-33% | 0/0.2%/8% | 0/0/0 | 6.7k/7.1k/7.5k |
| FOMC 2-day | 1/2/3 | 3.8/3.2/2.4% | -0.03 | -5/-14/-23% | ~0 | 0 | 6.8k/7.3k/7.7k |
| ON_all (control) | 1/2/3 | -2.1/-10.9/-19.7% | -0.5..-0.7 | -28/-56/-75% | 3/56/88% | 0 | 4.8k/3.1k/1.9k |
| SPY B&H | 1/2/3 | 9.5/8.5/4.2% | 0.38/0.29/0.26 | -25/-49/-67% | 3/58/89% | 0/0.3/3.3% | 8.4k/8.1k/6.6k |
Leverage does not rescue a low-exposure edge: even 3x on the best rule gives a median 5-yr end value under $10k (<2x) and ~0-1% chance of 10x. Only the always-invested 3x B&H has a visible (3%) 10x tail, with 89% odds of a 50% drawdown.
(Leverage figures here are scaled returns, not actual UPRO/SSO data; sparse-event rules would use leveraged ETFs only on the hold days.)

## Caveats
Daily bars only (no 2pm FOMC timing); NFP uses first-Friday approximation; CPI skipped (no verified dates); holdout is 5 years, so power per rule is low; PDT is not binding (all holds are overnight), but the combo trades 54x/yr with MOC/MOO orders.
