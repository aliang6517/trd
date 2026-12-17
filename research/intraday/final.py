"""ONE-SHOT holdout evaluation of the rules chosen in explore.py (out/chosen.json), + leverage, MC, report.
Run order: explore.py -> final.py. Holdout = 2026-01-01 -> latest. No tuning after this."""
import json, numpy as np, pandas as pd
import lib, variants as V

chosen = json.load(open("out/chosen.json")); grid = pd.read_csv("out/grid_dev.csv")
NVAR = len(grid)
def build(sym):
    d = lib.load(sym); f = V.features(d); vs = {}
    for gen in V.ALL:
        for v in gen(d, f): vs[(v["family"], v["name"])] = v
    return d, vs

def trade_arrays(d, v):
    ND = len(d["dates"])
    if np.isscalar(v["e"]):
        g, net, hold = lib.run_trades(d, v["dir"], v["e"], v["x"]); ee = np.full(ND, v["e"])
    else:
        g, net, _ = lib.run_events(d, np.arange(ND), v["e"], v["dir"], v["x"]); ee = v["e"]
        hold = int(np.nanmean(np.where(v["dir"] != 0, (390 if v["x"] >= 390 else v["x"]) - ee, np.nan)))
    return g, net, hold

def sim(d, g, net, hold, idx, mode, lev=1.0, letf=False):
    """Daily return series over day-indices idx under constraint mode. letf: trade via 3bp/side leveraged ETF."""
    n_tr = np.isfinite(net)[idx]
    mask = n_tr.copy()
    if mode == "pdt": mask = lib.pdt_filter(mask)
    frac = 0.5 if mode == "cash" else 1.0
    gg = g[idx]
    if letf: pnl = lev * gg - 2 * 3.0 / 1e4
    else: pnl = lev * gg - 2 * 2.0 / 1e4 * lev
    pnl = np.where(mask & np.isfinite(gg), pnl * frac, 0.0)
    r = pnl + lib.RF / 252
    return r, pnl, mask

def fmt(m): return f"{m['CAGR']*100:6.1f}% {m['Sharpe']:5.2f} {m['MaxDD']*100:6.1f}%"

def mc(r, paths=5000, years=5, block=10, seed=3, start=5000.0):
    rng = np.random.default_rng(seed); n = years * 252; r = np.asarray(r); T = len(r)
    nb = int(np.ceil(n / block)); st = rng.integers(0, T - block + 1, (paths, nb))
    idx = (st[:, :, None] + np.arange(block)).reshape(paths, -1)[:, :n]
    eq = start * np.cumprod(1 + r[idx], axis=1)
    peak = np.maximum.accumulate(eq, axis=1); dd = (eq / peak - 1).min(1)
    return (dd <= -0.5).mean(), (eq[:, -1] >= 10 * start).mean(), np.median(eq[:, -1])

out = ["# Intraday patterns in SPY 1-min SIP bars - research report\n",
       f"Data: SPY 1-min SIP, 2023-12-18 -> 2026-12-16 (752 RTH sessions). Develop on < 2026-01-01 (2 years, ~500 sessions); holdout 2026-01-01 -> 2026-12-16 evaluated once.",
       f"Variants tried (dev grid, n>=30 trades): **{NVAR}** across 5 hypotheses (plus ~0 post-holdout tuning). Fixed design choices (SPY only, 1% catastrophic stop) not tuned.",
       "Costs: 2 bps/side (4 bps round trip; SPY's 1c half-spread = 0.2 bp so the 2 bp floor binds), 3 bps/side for leveraged ETFs. Entry = open of bar after signal bar; exit = open of bar x or the 15:59 bar close. 1% stop checked intrabar.",
       "PDT = greedy causal rule, <=3 day trades per rolling 5 sessions, full equity per trade. CASH = cash account, T+1 settlement => ~50% of equity per daily trade. UNCON = unconstrained reference only (not achievable at <$25k margin).",
       "Sharpe uses 4% rf; strategy return includes 4% on idle cash (generous: Alpaca pays less), so Sharpe = Sharpe of the trading overlay. CAGR - 4% = overlay alpha.\n"]

d, vs = build("SPY"); dq, vq = build("QQQ")
dates = d["dates"]; dev = np.where(dates < lib.HOLDOUT)[0]; ho = np.where(dates >= lib.HOLDOUT)[0]
# benchmark
spyc = d["C"][:, 389]; bh = spyc[1:] / spyc[:-1] - 1
def bench(idx):
    r = np.r_[np.nan, bh][idx]; r = r[np.isfinite(r)]; m = lib.metrics(r); return m
mb = bench(ho); mbd = bench(dev)
out.append("## Benchmarks\n\n| window | CAGR | Sharpe | MaxDD |\n|---|---|---|---|")
out.append(f"| SPY B&H holdout (n={len(ho)}d) | {mb['CAGR']*100:.1f}% | {mb['Sharpe']:.2f} | {mb['MaxDD']*100:.1f}% |")
out.append(f"| SPY B&H dev (n={len(dev)}d) | {mbd['CAGR']*100:.1f}% | {mbd['Sharpe']:.2f} | {mbd['MaxDD']*100:.1f}% |")
out.append("| 4% cash | 4.0% | - | 0% |\n")

res = []
for c in chosen:
    key = (c["family"], c["name"]); v = vs[key]
    g, net, hold = trade_arrays(d, v)
    row = dict(key=key, g=g, net=net, hold=hold, v=v)
    res.append(row)

out.append("## Chosen rule per hypothesis: dev vs holdout (SPY)\n")
out.append("| family | rule | dev n | dev gross bps | dev net bps | dev boot-t | HO n | HO gross bps | HO net bps | RT cost bps | HO boot-t (clustered, 5d blocks) | placebo pct (random days / random time) |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in res:
    g, net, v = r["g"], r["net"], r["v"]
    sd = np.isfinite(net)[dev]; sh = np.isfinite(net)[ho]
    dd = np.where(sd, net[dev], 0); dh = np.where(sh, net[ho], 0)
    tdev = lib.boot_t(dd); tho = lib.boot_t(dh)
    if np.isscalar(v["e"]): pl = lib.placebo(d, v["dir"], v["e"], v["x"], ho)
    else: pl = dict(pct_days=np.nan, pct_time=np.nan)
    r["tho"] = tho; r["pl"] = pl
    out.append(f"| {r['key'][0]} | {r['key'][1]} | {sd.sum()} | {np.nanmean(g[dev])*1e4:.1f} | {np.nanmean(net[dev])*1e4:.1f} | {tdev:.2f} | {sh.sum()} | "
               f"{np.nanmean(g[ho])*1e4:.1f} | {np.nanmean(net[ho])*1e4:.1f} | {(np.nanmean(g[ho])-np.nanmean(net[ho]))*1e4:.1f} | {tho:.2f} | {pl['pct_days']:.0f} / {pl['pct_time']:.0f} |")
out.append("\nH5 placebo n/a in closed form (event-timed entries); its holdout net is negative anyway.\n")

out.append("## Holdout portfolio results by constraint (1x, SPY shares)\n")
out.append("| rule | mode | trades/yr | exposure | CAGR | Sharpe | MaxDD |\n|---|---|---|---|---|---|---|")
series = {}
for r in res:
    for mode in ("uncon", "pdt", "cash"):
        rr, pnl, mask = sim(d, r["g"], r["net"], r["hold"], ho, mode)
        m = lib.metrics(rr); frac = 0.5 if mode == "cash" else 1
        expo = mask.sum() * frac * r["hold"] / 390 / len(ho)
        out.append(f"| {r['key'][1][:28]} ({r['key'][0][:2]}) | {mode} | {mask.sum()/len(ho)*252:.0f} | {expo*100:.1f}% | {m['CAGR']*100:.1f}% | {m['Sharpe']:.2f} | {m['MaxDD']*100:.1f}% |")
        series[(r["key"], mode)] = rr
out.append("")

out.append("## Leverage view (PDT mode, holdout, via 3bp/side leveraged ETF) and 5y block-bootstrap MC from $5k\n")
out.append("MC resamples the holdout daily series (blocks of 10d, 5,000 paths, 1,260 days). Only ~240 holdout days -> wide uncertainty; a negative-edge series is simply bootstrapped as negative.\n")
out.append("| rule | lev | CAGR | Sharpe | MaxDD | P(DD>=50%) | P(10x) | median end $ |\n|---|---|---|---|---|---|---|---|")
for r in res:
    for L in (1, 2, 3):
        rr, _, _ = sim(d, r["g"], r["net"], r["hold"], ho, "pdt", lev=L, letf=True)
        m = lib.metrics(rr); p50, p10, med = mc(rr)
        out.append(f"| {r['key'][1][:28]} ({r['key'][0][:2]}) | {L}x | {m['CAGR']*100:.1f}% | {m['Sharpe']:.2f} | {m['MaxDD']*100:.1f}% | {p50*100:.1f}% | {p10*100:.1f}% | {med:,.0f} |")
out.append("")

out.append("## Same rules on QQQ (holdout, unconstrained, 2bp/side) - cross-asset check, no re-tuning\n")
out.append("| rule | HO n | gross bps | net bps | boot-t |\n|---|---|---|---|---|")
hoq = np.where(dq["dates"] >= lib.HOLDOUT)[0]
for r in res:
    vv = vq[r["key"]]; g, net, _ = trade_arrays(dq, vv)
    sh = np.isfinite(net)[hoq]
    if sh.sum() < 3: continue
    out.append(f"| {r['key'][1]} | {sh.sum()} | {np.nanmean(g[hoq])*1e4:.1f} | {np.nanmean(net[hoq])*1e4:.1f} | {lib.boot_t(np.where(sh, net[hoq], 0)):.2f} |")
out.append("")
# dev grid summary
out.append("## Dev grid (top 3 per family by dev net t; full table in out/grid_dev.csv)\n")
gt = grid.sort_values("t_net", ascending=False).groupby("family").head(3).round(2)
out.append("| " + " | ".join(gt.columns) + " |"); out.append("|" + "---|" * len(gt.columns))
for _, rw in gt.iterrows(): out.append("| " + " | ".join(str(x) for x in rw.values) + " |")
open("REPORT.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
