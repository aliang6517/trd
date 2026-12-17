# Stress report: live strategies, standalone $100k each

Data: SPY SIP 1-min, 2023-12-18 -> 2026-12-16 (754 sessions, 1094 calendar days; requested 1095). Sizing: risk 0.5%/trade, maxpos 30%, gross 60%. Costs: $0.01/sh/side (+$0.01 MOC extra for OSB), TAF, SEC, 0.3%/yr borrow. Blocks are slices of one continuous run, trades attributed by exit date.

SPY buy&hold by block: Y1 (oldest) 2023-12-18..2024-12-16 +28.8%, Y2 2024-12-17..2025-12-16 +12.0%, Y3 (contaminated, latest) 2025-12-17..2026-12-16 +3.1%; full +48.8%


## gap_fill

**1. Per-block (standalone)**

| block | trades | net ret | Sharpe | maxDD | win | PF | avg net $ |
|---|---|---|---|---|---|---|---|
| Y1 (oldest) | 36 | -0.17% | -0.37 | -0.60% | 50% | 0.86 | -4.63 |
| Y2 | 37 | +0.28% | 0.45 | -0.61% | 54% | 1.22 | +7.64 |
| Y3 (contaminated, latest) | 32 | +0.79% | 1.68 | -0.20% | 62% | 2.23 | +24.74 |
| FULL | 105 | +0.91% | 0.58 | -1.02% | 55% | 1.29 | +8.65 |

**2. Significance (full window)**

| trades | mean net $/trade | mean ret/trade | t-stat | Sharpe | boot 95% CI Sharpe | P(Sharpe<=0) |
|---|---|---|---|---|---|---|
| 105 | +8.65 | +0.0086% | 1.00 | 0.58 | [-0.54, 1.81] | 16.4% |

**3. Cost sensitivity (full window)**

| slippage | trades | net ret | Sharpe | net $ |
|---|---|---|---|---|
| x1 ($0.01/sh/side) | 105 | +0.91% | 0.58 | +908 |
| x2 ($0.02/sh/side) | 105 | +0.84% | 0.54 | +843 |
| x4 ($0.04/sh/side) | 105 | +0.72% | 0.46 | +717 |

**4. Direction split**

| block | side | n | net $ | win | PF | SPY ret |
|---|---|---|---|---|---|---|
| Y1 (oldest) | long | 12 | -337 | 42% | 0.45 | +28.8% |
| Y1 (oldest) | short | 24 | +170 | 54% | 1.31 | +28.8% |
| Y2 | long | 19 | +146 | 58% | 1.20 | +12.0% |
| Y2 | short | 18 | +137 | 50% | 1.24 | +12.0% |
| Y3 (contaminated, latest) | long | 13 | +1,015 | 85% | 14.17 | +3.1% |
| Y3 (contaminated, latest) | short | 19 | -223 | 47% | 0.61 | +3.1% |
| FULL | long | 44 | +824 | 61% | 1.59 | +48.8% |
| FULL | short | 61 | +84 | 51% | 1.05 | +48.8% |

Flag: none

**5. Regime split (SPY prior-20d return: up>+2%, down<-2%, else flat), by entry date**

| regime | sessions | trades | net $ | avg net $ | PF |
|---|---|---|---|---|---|
| up | 324 | 35 | +41 | +1.18 | 1.05 |
| flat | 286 | 38 | +810 | +21.32 | 1.99 |
| down | 121 | 30 | -64 | -2.13 | 0.95 |
| n/a | 23 | 2 | +121 | +60.25 | inf |

**6. Parameter fragility (full-window Sharpe; base = 0.58)**

| param | base | -25% | +25% |
|---|---|---|---|
| GAP_MIN_PCT | 0.005 | 0.00375: Sh 0.32 ret +0.6% n=143 | 0.00625: Sh 0.41 ret +0.6% n=79 |
| GAP_STOP_MULT | 2.0 | 1.5: Sh 0.50 ret +1.0% n=105 | 2.5: Sh 0.59 ret +0.7% n=105 |
| GAP_EXIT_HOUR | 12 | 11: Sh 0.38 ret +0.5% n=105 | 13: Sh 0.29 ret +0.5% n=105 |

**7. Exit anatomy**

| exit | n | net $ | avg net $ | win |
|---|---|---|---|---|
| time_exit | 85 | -1,084 | -12.75 | 46% |
| take_profit | 19 | +2,323 | +122.27 | 100% |
| stop_loss | 1 | -331 | -331.45 | 0% |

avg winner +68.73, avg loser -65.49, payoff 1.05; net total +908; top-5 trades +850 = 94% of total; total ex-top-5 +58

**8. Hold / edge**: avg hold 2.2 h (0.35 sessions); gross edge +5.70 bps/trade of notional, round-trip cost 0.62 bps, gross/cost = 9.22x


## vwap_trend

**1. Per-block (standalone)**

| block | trades | net ret | Sharpe | maxDD | win | PF | avg net $ |
|---|---|---|---|---|---|---|---|
| Y1 (oldest) | 129 | +0.05% | 0.13 | -0.40% | 51% | 1.03 | +0.41 |
| Y2 | 157 | -0.13% | -0.13 | -1.03% | 51% | 0.97 | -0.82 |
| Y3 (contaminated, latest) | 168 | +0.63% | 1.17 | -0.49% | 58% | 1.25 | +3.73 |
| FULL | 454 | +0.55% | 0.28 | -1.31% | 54% | 1.07 | +1.22 |

**2. Significance (full window)**

| trades | mean net $/trade | mean ret/trade | t-stat | Sharpe | boot 95% CI Sharpe | P(Sharpe<=0) |
|---|---|---|---|---|---|---|
| 454 | +1.22 | +0.0012% | 0.44 | 0.28 | [-0.84, 1.41] | 29.3% |

**3. Cost sensitivity (full window)**

| slippage | trades | net ret | Sharpe | net $ |
|---|---|---|---|---|
| x1 ($0.01/sh/side) | 454 | +0.55% | 0.28 | +552 |
| x2 ($0.02/sh/side) | 454 | +0.10% | 0.05 | +102 |
| x4 ($0.04/sh/side) | 454 | -0.78% | -0.38 | -779 |

**4. Direction split**

| block | side | n | net $ | win | PF | SPY ret |
|---|---|---|---|---|---|---|
| Y1 (oldest) | long | 61 | +76 | 51% | 1.08 | +28.8% |
| Y1 (oldest) | short | 68 | -23 | 51% | 0.98 | +28.8% |
| Y2 | long | 59 | +454 | 53% | 1.35 | +12.0% |
| Y2 | short | 98 | -582 | 50% | 0.77 | +12.0% |
| Y3 (contaminated, latest) | long | 74 | +524 | 61% | 1.52 | +3.1% |
| Y3 (contaminated, latest) | short | 94 | +102 | 55% | 1.07 | +3.1% |
| FULL | long | 194 | +1,055 | 55% | 1.33 | +48.8% |
| FULL | short | 260 | -503 | 52% | 0.90 | +48.8% |

Flag: BETA FLAG: all edge on one side that matches SPY drift

**5. Regime split (SPY prior-20d return: up>+2%, down<-2%, else flat), by entry date**

| regime | sessions | trades | net $ | avg net $ | PF |
|---|---|---|---|---|---|
| up | 324 | 137 | -35 | -0.25 | 0.98 |
| flat | 286 | 190 | +494 | +2.60 | 1.17 |
| down | 121 | 119 | +151 | +1.27 | 1.04 |
| n/a | 23 | 8 | -59 | -7.32 | 0.58 |

**6. Parameter fragility (full-window Sharpe; base = 0.28)**

| param | base | -25% | +25% |
|---|---|---|---|
| ATF_SLOPE_THRESHOLD | 0.0003 | 0.000225: Sh 0.35 ret +0.7% n=626 | 0.000375: Sh 0.42 ret +0.8% n=360 |
| ATF_STOP_SIGMA | 1.0 | 0.75: Sh 0.24 ret +0.5% n=454 | 1.25: Sh 0.34 ret +0.6% n=453 |
| ATF_EXHAUSTION_SIGMA | 2.5 | 1.875: Sh 0.04 ret +0.1% n=456 | 3.125: Sh 0.39 ret +0.8% n=449 |

**7. Exit anatomy**

| exit | n | net $ | avg net $ | win |
|---|---|---|---|---|
| exhaustion_exit | 251 | +8,763 | +34.91 | 97% |
| stop_loss | 166 | -6,372 | -38.38 | 0% |
| trailing_stop | 37 | -1,840 | -49.72 | 0% |

avg winner +36.20, avg loser -39.07, payoff 0.93; net total +552; top-5 trades +1,375 = 249% of total; total ex-top-5 -823

**8. Hold / edge**: avg hold 0.2 h (0.02 sessions); gross edge +1.00 bps/trade of notional, round-trip cost 0.61 bps, gross/cost = 1.65x  **FLAG: gross edge < 2x cost**


## pm_momentum

**1. Per-block (standalone)**

| block | trades | net ret | Sharpe | maxDD | win | PF | avg net $ |
|---|---|---|---|---|---|---|---|
| Y1 (oldest) | 31 | -0.30% | -1.27 | -0.32% | 32% | 0.53 | -9.61 |
| Y2 | 43 | +0.00% | 0.02 | -0.32% | 51% | 1.01 | +0.11 |
| Y3 (contaminated, latest) | 49 | +0.16% | 0.64 | -0.22% | 35% | 1.31 | +3.18 |
| FULL | 123 | -0.14% | -0.17 | -0.46% | 40% | 0.93 | -1.12 |

**2. Significance (full window)**

| trades | mean net $/trade | mean ret/trade | t-stat | Sharpe | boot 95% CI Sharpe | P(Sharpe<=0) |
|---|---|---|---|---|---|---|
| 123 | -1.12 | -0.0011% | -0.29 | -0.17 | [-1.33, 0.96] | 60.0% |

**3. Cost sensitivity (full window)**

| slippage | trades | net ret | Sharpe | net $ |
|---|---|---|---|---|
| x1 ($0.01/sh/side) | 123 | -0.14% | -0.17 | -137 |
| x2 ($0.02/sh/side) | 123 | -0.24% | -0.30 | -244 |
| x4 ($0.04/sh/side) | 123 | -0.45% | -0.55 | -448 |

**4. Direction split**

| block | side | n | net $ | win | PF | SPY ret |
|---|---|---|---|---|---|---|
| Y1 (oldest) | long | 23 | -145 | 39% | 0.70 | +28.8% |
| Y1 (oldest) | short | 8 | -153 | 12% | 0.05 | +28.8% |
| Y2 | long | 23 | -37 | 57% | 0.88 | +12.0% |
| Y2 | short | 20 | +41 | 45% | 1.09 | +12.0% |
| Y3 (contaminated, latest) | long | 25 | -138 | 32% | 0.60 | +3.1% |
| Y3 (contaminated, latest) | short | 24 | +294 | 38% | 2.96 | +3.1% |
| FULL | long | 71 | -319 | 42% | 0.72 | +48.8% |
| FULL | short | 52 | +182 | 37% | 1.23 | +48.8% |

Flag: one-sided edge (opposite to SPY drift)

**5. Regime split (SPY prior-20d return: up>+2%, down<-2%, else flat), by entry date**

| regime | sessions | trades | net $ | avg net $ | PF |
|---|---|---|---|---|---|
| up | 324 | 31 | +69 | +2.23 | 1.18 |
| flat | 286 | 62 | -183 | -2.96 | 0.83 |
| down | 121 | 25 | +72 | +2.87 | 1.20 |
| n/a | 23 | 5 | -95 | -18.93 | 0.24 |

**6. Parameter fragility (full-window Sharpe; base = -0.17)**

| param | base | -25% | +25% |
|---|---|---|---|
| PMM_MIN_MOVE_PCT | 0.004 | 0.003: Sh -0.75 ret -0.7% n=172 | 0.005: Sh -0.46 ret -0.3% n=80 |
| PMM_TARGET_MULT | 1.0 | 0.75: Sh -0.22 ret -0.2% n=123 | 1.25: Sh -0.17 ret -0.1% n=123 |
| PMM_MAX_MOVE_PCT | 0.018 | 0.0135: Sh -0.26 ret -0.2% n=117 | 0.0225: Sh -0.23 ret -0.2% n=125 |

**7. Exit anatomy**

| exit | n | net $ | avg net $ | win |
|---|---|---|---|---|
| time_exit | 97 | +115 | +1.18 | 49% |
| stop_loss | 25 | -384 | -15.38 | 0% |
| take_profit | 1 | +132 | +132.26 | 100% |

avg winner +36.35, avg loser -25.93, payoff 1.40; net total -137; top-5 trades +517 = n/a (total<=0) of total; total ex-top-5 -654

**8. Hold / edge**: avg hold 0.5 h (0.08 sessions); gross edge -0.11 bps/trade of notional, round-trip cost 0.60 bps, gross/cost = -0.18x  **FLAG: gross edge < 2x cost**


## oversold_bounce

**1. Per-block (standalone)**

| block | trades | net ret | Sharpe | maxDD | win | PF | avg net $ |
|---|---|---|---|---|---|---|---|
| Y1 (oldest) | 27 | +1.73% | 2.44 | -0.29% | 85% | 11.51 | +64.06 |
| Y2 | 21 | +0.05% | 0.06 | -0.60% | 62% | 1.06 | +3.55 |
| Y3 (contaminated, latest) | 33 | +0.95% | 1.20 | -0.50% | 82% | 1.94 | +28.50 |
| FULL | 81 | +2.74% | 1.21 | -0.60% | 78% | 2.17 | +33.88 |

**2. Significance (full window)**

| trades | mean net $/trade | mean ret/trade | t-stat | Sharpe | boot 95% CI Sharpe | P(Sharpe<=0) |
|---|---|---|---|---|---|---|
| 81 | +33.88 | +0.0335% | 2.55 | 1.21 | [0.08, 2.28] | 1.7% |

**3. Cost sensitivity (full window)**

| slippage | trades | net ret | Sharpe | net $ |
|---|---|---|---|---|
| x1 ($0.01/sh/side) | 81 | +2.74% | 1.21 | +2,745 |
| x2 ($0.02/sh/side) | 81 | +2.69% | 1.19 | +2,692 |
| x4 ($0.04/sh/side) | 81 | +2.59% | 1.14 | +2,585 |

**4. Direction split**

| block | side | n | net $ | win | PF | SPY ret |
|---|---|---|---|---|---|---|
| Y1 (oldest) | long | 27 | +1,730 | 85% | 11.51 | +28.8% |
| Y1 (oldest) | short | 0 | - | - | - | +28.8% |
| Y2 | long | 21 | +75 | 62% | 1.06 | +12.0% |
| Y2 | short | 0 | - | - | - | +12.0% |
| Y3 (contaminated, latest) | long | 33 | +940 | 82% | 1.94 | +3.1% |
| Y3 (contaminated, latest) | short | 0 | - | - | - | +3.1% |
| FULL | long | 81 | +2,745 | 78% | 2.17 | +48.8% |
| FULL | short | 0 | - | - | - | +48.8% |

Flag: BETA FLAG: all edge on one side that matches SPY drift

**5. Regime split (SPY prior-20d return: up>+2%, down<-2%, else flat), by entry date**

| regime | sessions | trades | net $ | avg net $ | PF |
|---|---|---|---|---|---|
| up | 324 | 37 | +1,731 | +46.78 | 3.29 |
| flat | 286 | 38 | +1,163 | +30.61 | 2.02 |
| down | 121 | 4 | -276 | -69.03 | 0.39 |
| n/a | 23 | 2 | +127 | +63.33 | inf |

**6. Parameter fragility (full-window Sharpe; base = 1.21)**

| param | base | -25% | +25% |
|---|---|---|---|
| OSB_RSI_ENTRY | 5.0 | 3.75: Sh 1.21 ret +2.7% n=81 | 6.25: Sh 1.33 ret +3.1% n=83 |
| OSB_MAX_HOLD_DAYS | 5 | 4: Sh 1.35 ret +3.0% n=81 | 6: Sh 1.08 ret +2.4% n=79 |
| OSB_MA_PERIOD | 200 | 150: Sh 1.67 ret +3.6% n=78 | 250: Sh 1.17 ret +2.7% n=83 |

**7. Exit anatomy**

| exit | n | net $ | avg net $ | win |
|---|---|---|---|---|
| rsi_exit | 72 | +4,672 | +64.88 | 88% |
| max_hold | 8 | -1,410 | -176.26 | 0% |
| stop_loss | 1 | -517 | -516.80 | 0% |

avg winner +80.74, avg loser -130.12, payoff 0.62; net total +2,745; top-5 trades +1,130 = 41% of total; total ex-top-5 +1,615

**8. Hold / edge**: avg hold 84.9 h (13.05 sessions); gross edge +32.65 bps/trade of notional, round-trip cost 0.92 bps, gross/cost = 35.42x


## combined

**1. Per-block (standalone)**

| block | trades | net ret | Sharpe | maxDD | win | PF | avg net $ |
|---|---|---|---|---|---|---|---|
| Y1 (oldest) | 182 | +1.42% | 1.47 | -0.58% | 52% | 1.44 | +7.78 |
| Y2 | 206 | +0.21% | 0.15 | -1.61% | 55% | 1.04 | +1.19 |
| Y3 (contaminated, latest) | 225 | +2.36% | 2.11 | -0.92% | 58% | 1.60 | +10.54 |
| FULL | 613 | +4.03% | 1.11 | -1.61% | 55% | 1.31 | +6.58 |

**2. Significance (full window)**

| trades | mean net $/trade | mean ret/trade | t-stat | Sharpe | boot 95% CI Sharpe | P(Sharpe<=0) |
|---|---|---|---|---|---|---|
| 613 | +6.58 | +0.0065% | 2.11 | 1.11 | [-0.07, 2.23] | 3.4% |

**3. Cost sensitivity (full window)**

| slippage | trades | net ret | Sharpe | net $ |
|---|---|---|---|---|
| x1 ($0.01/sh/side) | 613 | +4.03% | 1.11 | +4,031 |
| x2 ($0.02/sh/side) | 613 | +3.49% | 0.97 | +3,492 |
| x4 ($0.04/sh/side) | 613 | +2.42% | 0.68 | +2,417 |

**4. Direction split**

| block | side | n | net $ | win | PF | SPY ret |
|---|---|---|---|---|---|---|
| Y1 (oldest) | long | 119 | +1,341 | 55% | 1.62 | +28.8% |
| Y1 (oldest) | short | 63 | +75 | 48% | 1.07 | +28.8% |
| Y2 | long | 119 | +735 | 57% | 1.21 | +12.0% |
| Y2 | short | 87 | -491 | 52% | 0.80 | +12.0% |
| Y3 (contaminated, latest) | long | 142 | +2,477 | 64% | 2.04 | +3.1% |
| Y3 (contaminated, latest) | short | 83 | -107 | 48% | 0.93 | +3.1% |
| FULL | long | 380 | +4,553 | 59% | 1.57 | +48.8% |
| FULL | short | 233 | -523 | 49% | 0.90 | +48.8% |

Flag: BETA FLAG: all edge on one side that matches SPY drift

**5. Regime split (SPY prior-20d return: up>+2%, down<-2%, else flat), by entry date**

| regime | sessions | trades | net $ | avg net $ | PF |
|---|---|---|---|---|---|
| up | 324 | 210 | +1,968 | +9.37 | 1.59 |
| flat | 286 | 248 | +1,705 | +6.87 | 1.37 |
| down | 121 | 139 | +277 | +1.99 | 1.06 |
| n/a | 23 | 16 | +81 | +5.05 | 1.31 |

**6. Parameter fragility (full-window Sharpe; base = 1.11)**

n/a for combined

**7. Exit anatomy**

| exit | n | net $ | avg net $ | win |
|---|---|---|---|---|
| exhaustion_exit | 194 | +7,141 | +36.81 | 98% |
| stop_loss | 151 | -6,034 | -39.96 | 0% |
| time_exit | 146 | -872 | -5.97 | 47% |
| rsi_exit | 72 | +4,685 | +65.07 | 88% |
| trailing_stop | 26 | -1,517 | -58.36 | 0% |
| take_profit | 16 | +2,037 | +127.28 | 100% |
| max_hold | 8 | -1,409 | -176.10 | 0% |

avg winner +50.36, avg loser -47.59, payoff 1.06; net total +4,031; top-5 trades +1,809 = 45% of total; total ex-top-5 +2,221

**8. Hold / edge**: avg hold 11.7 h (1.79 sessions); gross edge +5.90 bps/trade of notional, round-trip cost 0.65 bps, gross/cost = 9.08x


## Summary

| strategy | full ret | Sharpe | t | boot CI | Sharpe @x2/x4 slip | min perturb Sharpe | gross/cost | dir flag |
|---|---|---|---|---|---|---|---|---|
| gap_fill | +0.9% | 0.58 | 1.00 | [-0.54, 1.81] | 0.54/0.46 | 0.29 | 9.2x | none |
| vwap_trend | +0.6% | 0.28 | 0.44 | [-0.84, 1.41] | 0.05/-0.38 | 0.04 | 1.7x | BETA FLAG: all edge on one side that matches SPY drift |
| pm_momentum | -0.1% | -0.17 | -0.29 | [-1.33, 0.96] | -0.30/-0.55 | -0.75 | -0.2x | one-sided edge (opposite to SPY drift) |
| oversold_bounce | +2.7% | 1.21 | 2.55 | [0.08, 2.28] | 1.19/1.14 | 1.08 | 35.4x | BETA FLAG: all edge on one side that matches SPY drift |
| combined | +4.0% | 1.11 | 2.11 | [-0.07, 2.23] | 0.97/0.68 | nan | 9.1x | BETA FLAG: all edge on one side that matches SPY drift |


## Verdicts (strictly from the numbers above)

- gap_fill: ADJUST (not KEEP). Full Sharpe 0.58, t=1.00, bootstrap CI [-0.54, 1.81]; Y1 (oldest) is negative (-0.37), Y2 +0.45, all of the apparent edge is Y3 (contaminated). Top-5 trades = 94% of net P&L (ex-top-5 +$58); 85 time_exits lose $1,084 while 19 take_profits earn $2,323. Short side is ~zero (PF 1.05); the long side is only good in Y3. Perturbing live params (+-25%) drops Sharpe from 0.58 to 0.29-0.41 on GAP_MIN_PCT/GAP_EXIT_HOUR (positive but roughly halved). ADJUST: drop shorts (PF 1.05) or treat as unproven at minimal size; no demonstrated edge.
- vwap_trend: KILL. Sharpe 0.28, t=0.44, CI [-0.84, 1.41]; Y1 0.13, Y2 -0.13, only Y3 positive. Gross edge 1.0 bps vs 0.61 bps cost (1.65x < 2x). Sharpe 0.05 at 2x slippage and -0.38 at 4x. Net ex-top-5 trades is -$823. Longs +$1,055 / shorts -$503 in a +49% SPY window (beta pattern); ATF_EXHAUSTION_SIGMA -25% drops Sharpe to 0.04.
- pm_momentum: KILL. Negative in full window (Sharpe -0.17, t=-0.29), negative or zero in Y1/Y2, gross edge -0.11 bps (below zero before costs), worse at every perturbation of MIN_MOVE. Only Y3 positive, and that is the contaminated year.
- oversold_bounce: KEEP, with caveats (the only one with t > 2: t=2.55, CI [0.08, 2.28], 81 trades). Positive in all three years, but Y2 (true OOS) was ~flat (Sharpe 0.06, +0.05%, PF 1.06) and Y1 carried it (PF 11.5). Long-only by design, so edge = long equity beta + dip timing; it was in the market only 13 sessions avg per trade; DOWN regime lost (4 trades, -$276). Insensitive to costs (35x gross/cost) and robust to +-25% params (Sharpe 1.08-1.67 across all 6 perturbations of live .env values). Payoff ratio 0.62: 8 max_hold exits lose $1,410 and one stop lost $517. Caveat: tiny absolute return (+2.7% in 3 years on $100k, ~0.9%/yr).
- combined: not a separate decision. +4.0% / Sharpe 1.11 over 3y is carried by oversold_bounce plus the long side of the others (long +$4,553, short -$523); the short side loses money overall. Y2 combined Sharpe 0.15.
