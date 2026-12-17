# Handover: next session

## Where things stand

- **The bot is off.** Do not trade anything until research finds a real edge. `.env` has `DRY_RUN=true`.
- **Every strategy tested failed** to beat buy-and-hold after costs. See `README.md` (case study) and `research/*/REPORT.md`.
- **Next task: a point-in-time SEC EDGAR pipeline** in `research/edgar/`.

User context:
- Data engineer, not a quant.
- Small account ($2k–10k) and high risk tolerance, but no trading yet.
- No crypto.
- Commits go to `main`, with no co-author lines.
- Keep replies concise.

## Pipeline plan

**Sources (free, official, automated access allowed):**
- **Submissions API:** `https://data.sec.gov/submissions/CIK##########.json`, a company's filing index.
- **Filing documents:** under `https://www.sec.gov/Archives/edgar/data/...`.
- **Bulk downloads:** nightly `submissions.zip` and `companyfacts.zip` from `https://www.sec.gov/Archives/edgar/daily-index/bulkdata/`.
- **Quarterly indexes:** `full-index/`, for backfilling filings by quarter.
- **Rate limit:** stay under 10 requests per second.
- **User-Agent:** every request must carry one with a name and email. Ask the user for it; don't invent one or commit it. Read it from `.env` as `SEC_USER_AGENT`.

**Layers:**
1. **raw:** filings exactly as downloaded, never modified. Key by accession number, so re-runs are idempotent.
2. **parsed:** one row per Form 4 transaction, with:
   - issuer CIK, owner CIK, owner role (officer, director, 10% owner);
   - transaction code, shares, price, shares owned afterward;
   - derivative vs non-derivative.
3. **point-in-time tables:** every row keyed by the filing's `acceptanceDateTime`, the moment the market could know it, not the transaction date. Amendments (`4/A`) become new rows; never overwrite the original.

**Form 4 details that matter:**
- Code **P** (open-market purchase) is the signal. S, A, M, F and G are mostly noise: sales, grants, option exercises, tax withholding and gifts.
- Parse the XML, not the HTML.
- Watch for filings that combine several owners in one, and for footnoted prices (weighted averages).
- Separate "opportunistic" insiders from "routine" ones that trade the same month every year (Cohen, Malloy & Pomorski, 2012). Only opportunistic trades predict returns.

**Mapping filings to tickers, the hard part:**
- `company_tickers.json` only has current tickers. Tickers change and companies delist, so the history needs CIK-to-ticker mappings with start and end dates.
- **Survivorship bias:** yfinance drops delisted stocks. Using it alone overstates returns, especially in small caps. Find a price source that includes delisted names before trusting any backtest. Open question: does Alpaca's history include them? Check.

## First hypotheses

1. **Insider purchase clusters:** two or more distinct insiders buying in the open market within 30 days, at small or micro caps. Measure returns from the filing time, not the trade date.
2. **Opportunistic vs routine insiders:** the same test, keeping only insiders who don't trade on a regular calendar.
3. **"Lazy Prices":** year-over-year text similarity of 10-K and 10-Q filings, especially the risk factors and MD&A sections. Low similarity predicts underperformance (Cohen, Malloy & Nguyen, 2020).

## Research protocol (same as the swarm)

- Choose rules before a sealed date, then run them on the later data once.
- Report the number of variants tried.
- Use t-stats clustered by date.
- Compare against the same trades placed at random dates.
- Costs: small caps need **20–100 bps per side**, not 2 bps. Model the spread from price and volume.
- Benchmarks: an equal-weight small-cap index (IWM), SPY, and 4% cash.

## Worth checking (known loose ends)

- **Calendar research:** the FOMC dates in `research/calendar_effects/fomc_dates.csv` were typed from memory. Verify them against the Fed's site.
- **Calendar and ML sealed test periods** were each viewed once before the final runs (disclosed in their reports). Treat the "weak" results there as weaker still.
- **Options research** used Black-Scholes prices, not real historical option chains.
- **Bot (only if revived):**
  - Oversold bounce's count of days held isn't restored after a restart.
  - The backtester skips `on_bars` while a position is open, but the live bot doesn't.
  - Rejected signals log at INFO every minute.
  - The event bus has no subscribers. The first one to add is a kill-switch alert.
- **Backtest overlap:** `backtest/main.py` and `backtest/osb.py` overlap. Merge or delete them if the bot is revived.
- **Data:** the SPY minute-bar cache for intraday research is in `research/intraday/data/`, and is git-ignored.
