# TRD: I built a trading bot, then built the tools to prove it didn't work

A Python bot that traded SPY through Alpaca with 8 intraday strategies. It reported profits. After an audit, an honest backtester and six research tracks, none of the strategies beat holding the index. This repo is the record of how that was found out.

**Status:** not trading (`DRY_RUN=true`). Next step: an SEC EDGAR data pipeline.

## 1. The bot was broken

An audit of the original code found bugs that made both risk controls and P&L meaningless:

- **Equity ignored open positions.** Every loss-limit check and equity snapshot was wrong while a trade was open.
- **Short trades never touched cash.** Realized P&L and the cash balance drifted apart.
- **The "daily" loss limit never reset.** It was really a lifetime limit.
- **Unrealized losses weren't counted.** An intraday drawdown couldn't trip the kill switch.
- **One position slot was shared by all 8 strategies.** Whichever fired first blocked the other seven.
- **Overnight positions were forgotten.** The bot restarted every day at 16:00 and lost track of positions still held at the broker.
- **Fills were recorded at the bar's close** before the broker confirmed them.

All of these were fixed, with tests.

## 2. The backtests lied

| Flaw | Fix |
|---|---|
| Signals filled at the same price that triggered them (look-ahead) | Fill at the next bar's open |
| Stops filled at the close, ignoring gaps | Check stops against the bar's high and low; a gap fills at the open |
| Only $0.01/share for costs | Half-spread, FINRA TAF, SEC fee and short-borrow cost |
| Parameters tuned and judged on the same data | Pick on the first 70% of data, report on the last 30% |
| IEX data, about 2–3% of market volume | Full-market SIP data |
| Positions sized at 115% of equity in backtests but 20% live | One sizing function shared by backtest and live |

## 3. The strategies didn't survive

Each strategy was backtested over 3 years of SIP data, with costs, and judged on the years not used to choose it:

| Strategy | Result |
|---|---|
| Momentum, midday reversal, VWAP reversion, ORB | Lost money after costs |
| Gap fill, VWAP trend, PM momentum | Not significant (t ≤ 1.0); profits came from a few trades |
| Oversold bounce (RSI-2) | t = 2.55 on SPY, but t = 0.57 across 10 ETFs once trades on the same days are accounted for. Mostly market drift |

## 4. Research swarm: looking for any edge

Six research tracks used the same protocol:
- rules chosen only on data before a sealed date;
- one run on the data after it;
- t-stats that account for trades clustered on the same days;
- comparison with the same trades at random dates;
- realistic costs on every number.

| Track | Variants tried | Result |
|---|---|---|
| Options on the signals (2,940 combinations) | 2,940 | Dead: time decay and spreads eat the edge; contracts unaffordable on a small account |
| Volatility / VIX ETPs | 43 | Dead: the best rule earned 34%/yr before 2022 and -1.4%/yr after |
| Sector and asset-class rotation, trend-timed leverage | 132 | Weak at best: Sharpe no better than SPY |
| Calendar and event effects | 290 | Weak: an event basket had Sharpe 0.66 vs SPY's 0.38, but wasn't significant |
| Intraday minute-bar patterns | 89 | Dead: the edge per trade was smaller than the cost |
| Machine learning (LightGBM, walk-forward) | 64 | Dead: indistinguishable from the same model trained on shuffled labels |

**What is real:** nearly all of the equity return happens overnight (t = 3–4.5 before 2022). That's a risk premium, not alpha, and holding only overnight doesn't beat buy-and-hold.

**Conclusion:** public price data on liquid ETFs is efficient to within retail trading costs. Edges, if any, come from data other people don't process.

## 5. Next: alternative data

An ingestion pipeline for SEC EDGAR (insider trades from Form 4, changes in 10-K wording), built point-in-time so the research doesn't use data that wasn't available yet.

## Layout

```
main.py, config.py        live bot (APScheduler loop, DRY_RUN aware)
algo/                     oversold bounce strategy (kept as the reference implementation)
services/, core/, db/     risk, sizing, execution, portfolio, state, SQLite
backtest/                 honest intraday backtester (fills, costs, out-of-sample grid search)
research/                 the research tracks; each folder has a REPORT.md
tests/                    pytest suite
```

## Running

```bash
cp .env.example .env               # Alpaca keys; DRY_RUN=true
pip install -r requirements.txt
pytest
python -m backtest.main --days 365
pip install -r research/requirements.txt
python research/overnight.py SPY QQQ
```
