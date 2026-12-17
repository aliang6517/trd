# Options-overlay research: can a $2k-$10k account profit from BUYING calls/puts on daily signals?

Reproduce: `.venv/bin/python -m research.run_phase1 && .venv/bin/python -m research.run_phase2` (pip deps in `research/requirements.txt`; data cached in `research/data/`, outputs in `research/out/`; full tables in `research/out/phase1_tables.md`, `phase2_tables.md`). Data: yfinance adjusted daily bars, 2006-12 to 2026-12-16; signals usable from 2007-12 (SMA200 / 12-1 momentum warm-up and ^VIX3M). Live OSB rules replicated exactly (simple, non-Wilder RSI(2); entry at close; exit RSI>=55 or 5 days; `.env` has entry 5 / hold 5). Tests: `tests/research/` (8 tests); full suite 60 passed (52 pre-existing + 8 new; the task said 53 but the repo had 52).

## Bottom line
**No signal + option combination that is actually tradeable on a $2k-$10k account beats shares and cash out of sample after costs.** Nothing, buy-and-hold SPY included, clears all three bars at once.
1. The OSB edge (RSI(2)<5/10/15/25 above SMA200) is NOT detectable once drift is removed: pooled over 10 ETFs the 5-day excess return is about +0.08% (t=2.9 naive, **t=0.6 once events are de-clustered by date**), and the 2015+ half is about +0.05%. Option theta/spread/IV-crush costs are 5-10x larger than that edge. In the model every OSB option combo (420 per OSB variant) has a negative median return of about -7% of premium per trade; only 0-1% of combos are positive in either period.
2. The only thing that showed a positive, train-and-test-stable, after-cost option expectancy is a **high-VIX regime filter** (`VIX>=20` and/or VIX/VIX3M>1, combined with oversold-in-uptrend: `bull_score>=4`, `osb25&vix>=20`) bought as deep-ITM (0.85 delta) 14-day calls on SPY/QQQ/IWM held up to 10 days: about +6-8% of premium per trade in both <2016 and 2016+ (month-clustered t 2.3-4.2, survives dropping 2008/09/20/22). But: (a) it is basically leveraged crisis-bounce beta on a handful of episodes (underlying excess t_decl only 1.2-1.5); (b) **it dies at 2x the assumed spreads** (mean about 0%, t about 0.2-0.3; negative at 3x); (c) **each contract costs about $1,800 (median, 2016+)**, so it is unaffordable at any 5-10% risk budget on a $5k account (0-1 trades taken out of 554 events); (d) with fractional contracts (not purchasable) 2016+ CAGR is 7.6-8.4% at 5% risk (max DD 21-41%) and 11.6-14.7% at 10% risk (max DD 38-70%), vs. SPY buy-and-hold 13.8% (DD 34%), cash 4%, shares of the same signal 3.9-4.3%.
3. The put side (RSI(2)>90 below SMA200) looked good in Phase 1 pre-2015 (t_decl 2.5) but is dead 2015+ and loses in the option model (-2% to -5% per trade, t about -1.8 on 2016+; per-year positive in only 23% of years).
4. Affordability is a hard, separate blocker: with SPY about $650, ask for 0.5 delta/30d is about $870 and 0.85 delta/30d about $2,400 per contract (table P2-5). At $5k the 5% budget is $250. Trades only exist for ~7-14 DTE near-the-money options, which lose money systematically.

## Phase 1 - signals on underlyings (10 ETFs pooled, 2007-12 .. 2026-12; 47,780 symbol-days)
Returns in trade direction; "exc" = minus that symbol's unconditional drift over the same period; `t_naive` = t of 5d excess over all events (overstated: overlapping/serially & cross-sectionally correlated); `t_decl` = per-date average excess, thinned to >=5-day spacing (use this one). `mfe5_z` = mean of best close within 5 days, in units of 20d-realised-vol * sqrt(5/252). **Unconditional baseline mfe5_z = 0.53-0.59 for every symbol (D table), so a signal needs to be well above ~0.58 to be a "bigger than normal" move.**

| signal | period | n | indep | mean5% | exc5% | hit5 | exc20% | t_naive | t_decl | mfe5_z | mfe5% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| osb5 | all / <2015 / 2015+ | 6789 | 791 | 0.31 | 0.09 | .58 | 0.13 | 3.1 / 2.4 / 1.9 | 0.56 / -0.14 / 0.64 | 0.64 | 1.33 |
| osb10 | all | 7331 | 813 | 0.30 | 0.08 | .58 | 0.13 | 2.85 | 0.57 | 0.64 | 1.32 |
| osb10 | <2015 / 2015+ | 2607 / 4724 | 297 / 516 | .28 / .32 | .10 / .07 | .58 | .26 / .03 | 2.0 / 1.9 | -0.13 / 0.64 | .67 / .62 | |
| osb15 | all | 7972 | 822 | 0.30 | 0.08 | .58 | 0.12 | 2.9 | 0.17 | 0.64 | 1.32 |
| osb25 | all | 9385 | 852 | 0.32 | 0.10 | .58 | 0.13 | 3.9 | 0.86 | 0.64 | 1.33 |
| trend (>SMA200) | all | 34018 | 984 | 0.22 | -0.01 | .57 | -0.01 | -0.6 | -0.15 | 0.58 | 1.19 |
| 12-1 momentum>0 | all | 35210 | 986 | 0.22 | -0.01 | .57 | -0.03 | -0.4 | -0.17 | 0.58 | 1.28 |
| VIX<15 | all | 14530 | 349 | 0.11 | -0.11 | .56 | -0.36 | -7.0 | -1.7 | 0.54 | 0.90 |
| VIX 20-30 | all (<2015 / 2015+) | 12650 | 340 | 0.31 | 0.09 | .58 | 0.39 | 3.3 | 1.2 (0.8 / 0.9) | 0.58 | 1.67 |
| VIX>30 | all (<2015 / 2015+) | 4470 | 111 | 0.49 | 0.27 | .56 | 0.99 | 3.2 | 1.1 (0.3 / 1.3) | 0.59 | 3.03 |
| VIX/VIX3M>1 (backwardation) | all (<2015 / 2015+) | 4870 | 152 | 0.51 | 0.29 | .59 | 0.55 | 3.7 | 0.9 (0.3 / 1.0) | 0.66 | 2.70 |
| VIX/VIX3M<0.9 | all | 25900 | 628 | 0.18 | -0.04 | .56 | -0.18 | -2.8 | 0.2 | 0.54 | 1.08 |
| bull_score==0/1/2 | all | 2307/6949/23654 | | .14/.08/.15 | -.03/-.11/-.08 | | | | -0.25/0.09/-1.1 | .54/.50/.55 | |
| bull_score==3 | all (<2015 / 2015+) | 11407 | 877 | 0.31 | 0.09 | .58 | 0.29 | 3.0 | 0.1 (0.5 / -0.4) | 0.60 | 1.59 |
| **bull_score==4** | all (<2015 / 2015+) | 2915 | 346 | 0.70 | 0.48 | .61 | 1.13 | 6.9 | 1.2 (0.15 / 1.3) | **0.73** | 2.15 |
| bull_score==5 | all (<2015 / 2015+) | 548 | 102 | 0.54 | 0.33 | .62 | -0.19 | 2.0 | 1.1 (-0.2 / 2.2) | 0.81 | 2.08 |
| osb10 & VIX>=20 | all (<2015 / 2015+) | 2217 | 325 | 0.48 | 0.27 | .60 | 0.87 | 3.8 | 1.4 (0.3 / 1.5) | 0.70 | 1.80 |
| osb25 & VIX>=20 | all (<2015 / 2015+) | 2846 | 342 | 0.55 | 0.33 | .61 | 0.95 | 5.5 | 1.7 (0.8 / 1.6) | 0.71 | 1.83 |
| osb10 & backwardation | all (<2015 / 2015+) | 705 | 114 | 0.53 | 0.31 | .60 | 0.24 | 2.3 | 1.5 (0.3 / 2.1) | 0.81 | 1.97 |
| SHORT RSI2>90 & <SMA200 (put dir.) | all | 3402 | 613 | 0.18 | 0.38 | .47 | 0.28 | 6.3 | 2.2 | 0.47 | 1.80 |
| SHORT, <2015 / 2015+ | | 1365 / 2037 | 224 / 389 | .53 / -.05 | .71 / .15 | .51 / .44 | 1.34 / -.48 | 6.5 / 2.2 | 2.5 / 1.0 | .51 / .45 | |
| bear_score>=4 (<2015 / 2015+) | | 233 / 84 | 34 / 29 | 1.62 / -.39 | 1.8 / -.2 | | 3.8 / -3.5 | | 1.85 / 0.5 | | |

`bull_score` = count of {close>SMA200, 12-1 mom>0, RSI2<10, VIX>=20, VIX/VIX3M>1}; `bear_score` = {close<SMA200, mom<0, RSI2>90, VIX/VIX3M>1}.

Per symbol (osb10, all years, de-clustered t of 5d excess): SPY 0.1, QQQ -0.5, IWM 1.1, DIA -1.4, XLF 0.8, XLE -0.1, XLK -0.3, XLV -0.8, GLD 1.0, TLT 0.8. SPY alone: excess5 +0.07% (<2015 +0.18%, 2015+ +0.02%). The SPY-share edge cited in the brief (~0.33%/trade) is mostly drift: the unconditional SPY 5-day drift is already 0.23%.

Phase 1 read-out
- The only condition clusters with a t_decl above 2 in the pooled set: SHORT RSI2>90 (all years, but sign flips 2015+), bull_score==5 (2015+ only, n_indep=47). None is stable across both halves. Nothing meets "t>2 and stable".
- Larger moves in sigma units exist only in the high-VIX/backwardation states (mfe5_z 0.70-0.81 vs 0.58 baseline). That is the one thing options could in principle exploit, which is why Phase 2 tests it.
- Phase 1 split is 2015; Phase 2 split is 2016. Phase 2 signal list was pre-specified (not mined), see below.

## Phase 2 - option overlay (Black-Scholes model; not real fills)
Signals tested: osb5 (live config), osb10, osb25&VIX>=20, bull_score>=3, bull_score>=4, short RSI2>90 (puts), plus a PLACEBO of 6,000 random above-SMA200 days (calls) as a control. Grid 5 DTE x 4 delta x 7 exits x 3 scopes (SPY / SPY+QQQ+IWM / all 10) = 420 per signal; **2,940 combos tested (2,520 on real signals + 420 placebo)**, only 6 signal definitions (selected by me looking at Phase 1, so the "pre-specified" claim is soft). Exits: RSI signal exit (>=55 / <=45, max 5d), hold 1/3/5/10 days, TP+50%/SL-50%, TP+100%/SL-50% (10d cap). Positions are force-closed with >=1 calendar day left. Selection used the <2016 train period only (t-stat of per-trade return, n>=30); 2016+ is the out-of-sample test.

**P2-1 Grid summary (combos with >=30 trades in both periods; fraction positive by mean return, % of premium, net of costs/spread/commission)**

| signal | combos | pos train | pos test | median mean train | median mean test | best test mean | # with t>2 train AND test |
|---|---|---|---|---|---|---|---|
| PLACEBO (random trend days) | 420 | 1.2% | 0% | -6.5% | -7.5% | -1.0% | 0 |
| osb5 (live cfg) | 420 | 0.5% | 0.5% | -6.6% | -7.6% | +1.1% | 0 |
| osb10 | 420 | 1.2% | 0.7% | -6.7% | -7.5% | +1.3% | 0 |
| osb25 & VIX>=20 | 420 | 18.6% | 14.3% | -6.4% | -6.1% | +9.5% | 1 |
| bull_score>=3 | 420 | 0% | 11.9% | -7.2% | -6.0% | +4.5% | 0 |
| bull_score>=4 | 420 | 23.6% | 26.9% | -5.6% | -3.7% | +9.2% | 9 |
| short RSI2>90 & <SMA (puts) | 420 | 4.5% | 2.4% | -6.4% | -10.2% | +3.5% | 0 |

Multiple-testing context: 31 of 2,520 real combos have train t>2 (the combos are strongly correlated, they are really about 2 distinct signals), all of them in the two high-VIX signals.

**P2-2 Train-selected combos (top by <2016 t-stat) and their out-of-sample 2016+ results (mean = % of premium per trade, net)**

A. Unconstrained pick (always lands on 14d / 0.85 delta, i.e. nearly shares with leverage; SPY only):

| signal | scope/dte/delta/exit | n train | mean train | t train | n test | mean test | t test | median cost/contract 2016+ | share affordable (<=$500) |
|---|---|---|---|---|---|---|---|---|---|
| osb10 | SPY/14/.85/tp100sl50 | 313 | +1.1% | 0.4 | 487 | +0.5% | 0.2 | $1,591 | 3.5% |
| osb5 | SPY/14/.85/tp100sl50 | 289 | +0.5% | 0.2 | 447 | +0.3% | 0.1 | $1,601 | 3.1% |
| osb25&vix>=20 | SPY/14/.85/tp100sl50 | 118 | +14.4% | 3.0 | 160 | +1.0% | 0.3 | $1,923 | 0% |
| bull_score>=4 | SPY/14/.85/tp100sl50 | 127 | +14.9% | 3.1 | 215 | +5.4% | 1.4 | $1,912 | 0% |
| bull_score>=3 | SPY/14/.85/hold10 | 654 | -0.3% | -0.2 | 902 | +4.5% | 2.5 | $1,759 | 1.9% |
| short RSI2>90 | SPY/30/.5/signal | 153 | +2.8% | 0.9 | 116 | 0.0% | 0.0 | $1,074 | 14.7% |
| PLACEBO | SPY/7/.85/tp100sl50 | 263 | +1.5% | 0.5 | 385 | -3.3% | -1.5 | $1,045 | 19.7% |

(Note the SPY-only train t of 3.1 shrinks to +5.4%/t 1.4 out of sample, a 64% decay.)

B. Forced to be affordable (>=50% of 2016+ contracts cost <=$500): every OSB variant is a 7-DTE 0.5-delta option and loses **-8% to -15% per trade, t of -4.7 to -5.3** in 2016+ (osb10 7d/.5/tp50sl50: -14.7%; osb5: -14.9%; osb10 hold1: -8.3%, t -5.2; bull_score>=3: -10%, t -4.3; puts 14d/.3d: -10%, t -1.7). bull_score>=4 7d/.5: +1.3% (t 0.2, n=215, not different from 0).

C. SPY+QQQ+IWM scope (liquid, best case for the model); picks and 2016+ results:

| signal | combo | train mean (t) | test mean (t) | month-clustered t, all yrs | mean ex 2008/09/20/22 (t) | median $/contract |
|---|---|---|---|---|---|---|
| bull_score>=4 | 14d/.85/tp100sl50 | +7.9% (2.9) | +7.5% (3.1) | 4.2 | +10.6% (5.3) | $1,819 |
| osb25&vix>=20 | 14d/.85/hold10 | +5.2% (1.8) | +9.5% (3.8) | 2.0 | +8.3% (3.7) | $1,896 |
| bull_score>=3 | 14d/.85/hold10 | -0.5% (-0.4) | +3.9% (3.6) | 3.1 | +2.9% (3.1) | $1,654 |
| osb10 | 14d/.85/hold10 | -1.7% (-1.0) | +0.2% (0.1) | 0.3 | -0.8% | $1,399 |
| osb5 | 14d/.85/hold10 | -0.9% | -0.2% | 0.3 | -0.7% | $1,397 |
| short RSI2>90 | 30d/.5/signal | -1.1% | -2.9% (-1.8) | -1.2 | -10.9% (-6.8) | $796 |
| PLACEBO | 30d/.85/hold10 | -1.0% | -1.3% (-1.2) | -2.5 | -1.0% | $1,837 |

Interpretation: only the two VIX-conditioned signals have a stable positive expectancy, and a 0.85-delta 14-day call is almost shares (leverage about 5-7x on the premium), so this is largely 5-7x leverage on a small regime-conditional drift (shares of the same signal: +0.3-0.5% per trade).

**P2-3c Spread sensitivity (SPY+QQQ+IWM, 14d/.85; mean % of premium, 2016+ test; spec = max($0.02, 3% of premium) half-spread)**

| signal / exit | 0.33x spread | 1x (spec) | 2x | 3x |
|---|---|---|---|---|
| bull_score>=4 tp100sl50 | +11.4% (t 4.5) | +7.5% (3.1) | +0.6% (0.3) | -4.7% (-2.3) |
| bull_score>=4 tp50sl50 | +10.5% | +6.2% | +0.4% | -4.9% |
| osb25&vix>=20 hold10 | +14.0% | +9.5% | +3.1% (1.3) | -2.9% |
| bull_score>=3 hold10 | +8.1% | +3.9% | -2.2% (-2.2) | -7.9% |

The 3%-of-premium rule is harsh for $18 ITM options (real SPY ITM spreads are often $0.05-0.20, about 0.3-1%) and light for OTM weeklies; real-world spread for 14-day 0.85-delta on QQQ/IWM is uncertain, and on a stressed day (the days these signals fire, VIX>=20) spreads are wider than normal. This sensitivity decides the question and the answer is "unknown, plausibly zero".

**P2-3 Portfolio simulation, 2016+ OUT-OF-SAMPLE, $5k start, max 3 positions, one per symbol, realised-equity sizing** (shares = same signal/exit with 5% stop, size = min(risk/5%, 1/3 equity)). SPY+QQQ+IWM, 14d/.85 calls:

| strategy | risk | trades taken / events | expectancy | win | final $ | CAGR | max DD | worst losing streak | MC P(DD>=50%) | MC P(<$500) |
|---|---|---|---|---|---|---|---|---|---|---|
| bull>=4 options (whole contracts), tp100sl50 | 5% | 0 / 554 | - | - | 5,000 | 0% | 0% | 0 | - | - |
| bull>=4 options (whole contracts) | 10% | 1 / 554 | - | - | 5,346 | 0.6% | 0% | 0 | - | - |
| bull>=4 options, FRACTIONAL (not purchasable) | 5% | 239 | +8.5% | 58% | 11,213 | 7.6% | 40.6% | 12 | 0% | 0% |
| bull>=4 options, FRACTIONAL | 10% | 239 | +8.5% | 58% | 16,697 | 11.6% | 69.8% | 12 | 12.9% | 0% |
| osb25&vix>=20 options, FRACTIONAL, hold10 | 5% | 176 | +10.8% | 58% | 11,460 | 7.8% | 24.4% | 7 | 0% | 0% |
| osb25&vix>=20 options, FRACTIONAL, tp100sl50 | 10% | 189 | +10.8% | 59% | 22,626 | 14.7% | 38.3% | 7 | 1.3% | 0% |
| bull>=4 shares | 5% (=1/3 cap) | 339 | +0.4% | 73% | 7,594 | 3.9% | 29.1% | 11 | 0% | 0% |
| osb25&vix>=20 shares | | 261 / 169 | +0.5% / +1.6% | 76% / 69% | 7,946 / 11,484 | 4.3% / 7.9% | 8.5% / 9.5% | | | |
| osb10 options FRACTIONAL, hold10 | 5% | 480 | +0.5% | 51% | 4,054 | -1.9% | 57% | 10 | 34% | 0% |
| osb10 options FRACTIONAL, hold10 | 10% | 480 | +0.5% | 51% | 1,638 | -9.6% | 87.7% | 10 | 99.96% | 0.1% |
| osb10 shares (hold10, 5% stop) | | 469 | +0.6% | 63% | 12,367 | 8.6% | 12.7% | 9 | 0% | 0% |
| osb10 options WHOLE contracts, 30d/.85 | 10% | 6 / 1350 | | | 5,192 | 0.3% | 2.4% | | | |

Baselines 2016+: SPY buy-and-hold 13.8% CAGR, max DD 33.7% (2008-2015: 6.6%, DD 51.9%); 4% cash. Monte Carlo = 5,000 reshuffles of the realised trades' per-trade equity fractions. SPY-only whole-contract sims, set A/B picks and train-period (2008-15) results are in `phase2_tables.md` (SPY-only osb10 whole-contract at 10% risk: 11 trades in 16 years of 2016+, CAGR about 1%).

Answer to "beats shares AND cash out of sample after costs?"
- OSB (RSI(2) pullbacks): **no**. Options lose money (median -7% per trade; best out-of-sample combo +0.5%, t 0.2). Shares of OSB beat cash modestly (CAGR 2-9% depending on hold rule) but do not beat buy-and-hold SPY (13.8%).
- High-VIX-filtered oversold bounce as deep-ITM 14d calls: **beats shares and cash in the model only if fractional contracts and spec spreads hold, and still does not beat SPY buy-and-hold at comparable drawdown** (11.6-14.7% CAGR at 10% risk with 38-70% max DD vs 13.8%/34%). With whole contracts on $5k it is not executable (contract = $1,800 = 36% of the account).
- Puts: **no**.

## Assumptions and limitations (read adversarially)
- **Option prices are a model.** IV for SPY = VIX/100 (a 30-day, mostly-ATM index vol applied to every strike and DTE; no term structure, so the 7d and 60d IVs are wrong in opposite directions in stress). Others: 20d realised x clip(VIX/100 / SPY rv20, 1.1, 3.0) (my cap of 3.0 is not in the brief). The model has IV moving with VIX/realised vol daily, so vol-crush after a bounce is captured only through those proxies. Real options on stressed days have wider spreads, stale/jumpy IVs and skew steepening that this ignores. **Modeled fills are almost certainly optimistic relative to real fills on the days the profitable signals fire.**
- Skew: puts only, +2 vol pts per 0.1 delta below 0.5; calls have none. Dividend yield 0 (SPY ~1.3%, TLT ~3%: overstates call, understates put prices slightly). Risk-free from ^IRX (floored 0; 4% fallback). European exercise, continuous strikes at exact delta, any DTE available (real chains have 5-7 expiries and $1-5 strike increments; 7-14d on XLF/XLE etc. are thin).
- Costs: half-spread max($0.02, 3% premium) for SPY/QQQ/IWM, 5% others, $0.65/contract/side placeholder (Alpaca actual $0 plus small regulatory fees). Shares: 1bp/side (liquid), 2bp others, 0 commission. Signals trade at the same close they are computed (MOC-style fill); entry ask/exit bid at that close's model mid.
- Statistical power: signals cluster heavily (stress episodes: 2008-09, 2011, 2015, 2018, 2020, 2022). bull_score>=4 has only 346 independent 5-day windows pooled over 10 ETFs (about 115 months with events for SPY/QQQ/IWM); the 2015+ half is dominated by 2020 and 2022. Phase-1 t_naive values overstate significance 3-5x versus t_decl. Selection used 6 hand-picked signal definitions after viewing Phase-1 results, plus 2,520 combos, and the 2016 split date differs from Phase-1's 2015: some leakage of judgment is unavoidable. The "affordable" selection (B) filter used 2016+ contract prices (not returns), which is the only look at the test period used for selection.
- Portfolio sim marks realised equity only (drawdowns understated vs daily mark-to-market, and gaps/overnight moves on the stop/TP exits are ignored since exits trigger on closes). Contracts whole in "options", fractional in "options_frac" (a diagnostic, not a strategy). The $5k start is fixed in nominal dollars while SPY rose from ~$150 to ~$650: early-period (2008-15) options were far more affordable than 2016+ ones, so train-period whole-contract sims are not comparable with test-period sims (see skip_aff columns).
- No intraday paths, no early assignment, no taxes/PDT rules (a sub-$25k margin account is subject to the pattern-day-trader rule if round-tripping within a day; hold1+ avoids same-day round trips).
- Survivorship: universe = today's large liquid ETFs; fine for ETFs, but the "who is liquid" choice is hindsight.
- Ruin metric: MC reshuffles whatever trades the sim took; with whole contracts on $5k few or zero trades are taken so MC is vacuous there (shown as '-').

## Recommendation
Do not move OSB to options. The only candidate worth a closer look is "oversold-in-uptrend while VIX>=20 / VIX3M term structure inverted", and then as shares or very cheap capital-efficient exposure, not as $1,800 contracts. Verification needed before any money: real historical option chains (spread and IV on those days) for 20-30 signal dates, and a check of the high-VIX regime signal on shares first (Phase-1 t_decl 1.4-1.7, not yet significant).
