import sys, json
from engine import *
rng = np.random.default_rng(7)
EQ = ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "XLV", "GLD", "TLT"]
vix = D.load("^VIX")["Close"]
insts = {s: Inst(s) for s in EQ}
rules = {s: build_rules(insts[s], vix) for s in EQ}
names = list(rules["SPY"].keys())
print("rules", len(names), "x instruments", len(EQ), "=", len(names) * len(EQ), "dev variants")


def full_metrics(I, p, lo_day, hi_day, **kw):
    d, en, ex = I.daily(p, **kw)
    return metrics(d[lo_day:hi_day], en[lo_day:hi_day], ex[lo_day:hi_day], I.dates[lo_day:hi_day]), d

def bh(I):
    p = np.ones(2 * I.n); return p

pd.set_option("display.width", 250, "display.max_rows", 500)
# Selection rule (stated before the final run): top-3 distinct families by DEV NW t on SPY after costs, plus FOMC_overnight (a-priori literature hypothesis)
FIN = ["FOMC_2day(t-2->t)", "COMBO_TOM|FOMC|PreHol|ON_down&VIX>20", "TOM_first3", "FOMC_overnight"]
rows = []
for s in EQ:
    I = insts[s]; k = I.split_idx
    for nm in names:
        d, en, ex = I.daily(rules[s][nm]); rows.append(dict(inst=s, rule=nm, **metrics(d[:k], en[:k], ex[:k], I.dates[:k])))
dev = pd.DataFrame(rows); dev.to_csv(HERE / "out" / "dev_scan.csv", index=False)
NVAR = len(names) * len(EQ)
print("DEV variants (rules x instruments):", NVAR, "(basket added after dev look: counted)")
print("Bonferroni 5% t-threshold ~", round(float(__import__('scipy.stats',fromlist=['norm']).norm.isf(0.025 / NVAR)), 2))
piv = dev.pivot(index="rule", columns="inst", values="t").round(1); print(piv.to_string())

# gross vs net overnight/intraday per ETF, dev and holdout
print("\n== Overnight vs intraday (ann. gross return, simple mean*252, %)")
for s in EQ:
    I = insts[s]; k = I.split_idx
    ron = I.r[0::2]; rid = I.r[1::2]
    print(s, "dev ON %.1f ID %.1f | hold ON %.1f ID %.1f" % (ron[:k].mean() * 25200, rid[:k].mean() * 25200, ron[k:].mean() * 25200, rid[k:].mean() * 25200))

I = insts["SPY"]; k = I.split_idx; n = I.n
out = []
print("\n== FINALISTS on SPY")
for nm in FIN:
    p = rules["SPY"][nm]
    md, d = full_metrics(I, p, 0, k)
    mh, _ = full_metrics(I, p, k, n)
    pdv = placebo(I, p, 0, 2 * k, rng); real_d = np.mean(d[:k] - RFD)
    pho = placebo(I, p, 2 * k, 2 * n, rng); real_h = np.mean(d[k:] - RFD)
    pc_d = (pdv < real_d).mean(); pc_h = (pho < real_h).mean()
    _, d4 = full_metrics(I, p, k, n, cost_mult=2.0)
    ex4 = d4[k:] - RFD
    nev_d = len(runs_of(p[:2 * k])); nev_h = len(runs_of(p[2 * k:]))
    print(nm, "\n dev", {a: round(b, 3) for a, b in md.items()}, "placebo pct", pc_d, "events", nev_d,
          "\n HOLD", {a: round(b, 3) for a, b in mh.items()}, "placebo pct", pc_h, "events", nev_h, "t@2xcost", round(nw_t(ex4), 2))
    out.append(dict(rule=nm, **{"dev_" + a: b for a, b in md.items()}, dev_pl=pc_d, **{"hold_" + a: b for a, b in mh.items()}, hold_pl=pc_h, hold_t_2xcost=nw_t(ex4), ev_dev=nev_d, ev_hold=nev_h))
pd.DataFrame(out).to_csv(HERE / "out" / "finalists_spy.csv", index=False)

# benchmarks
print("\n== Benchmarks (SPY B&H, 4% cash)")
for s in ["SPY", "QQQ"]:
    I2 = insts[s]
    for lab, a, b in [("dev", 0, I2.split_idx), ("hold", I2.split_idx, I2.n)]:
        m, _ = full_metrics(I2, bh(I2), a, b); print(s, "B&H", lab, {x: round(y, 3) for x, y in m.items()})
ca = 0.04
print("cash 4%: CAGR 0.04 Sharpe n/a")

# same rules on other instruments, holdout (not used for selection)
print("\n== Holdout, all instruments (for consistency only)")
for nm in FIN:
    r = []
    for s in EQ:
        I2 = insts[s]; m, _ = full_metrics(I2, rules[s][nm], I2.split_idx, I2.n); r.append("%s t=%.1f ex=%.1f%%" % (s, m["t"], m["exAnn"] * 100))
    print(nm, " | ".join(r))

# all SPY rules holdout (context; flagged post-hoc)
print("\n== SPY all rules: dev t vs holdout t")
rr = []
for nm in names:
    p = rules["SPY"][nm]; md, d = full_metrics(I, p, 0, k); mh, _ = full_metrics(I, p, k, n)
    rr.append((nm, md["t"], mh["t"], mh["CAGR"], mh["Sharpe"], mh["MaxDD"], mh["Expo"]))
print(pd.DataFrame(rr, columns=["rule", "dev_t", "hold_t", "hold_CAGR", "hold_Sharpe", "hold_MDD", "hold_expo"]).sort_values("dev_t", ascending=False).round(3).to_string())

# leverage + Monte Carlo (full sample, block bootstrap block=20)
def mc(d, rng, paths=5000, days=1260, blk=20, start=5000):
    nb = days // blk; nn = len(d)
    st = rng.integers(0, nn - blk, size=(paths, nb))
    idx = (st[:, :, None] + np.arange(blk)).reshape(paths, -1)
    eq = np.cumprod(1 + d[idx], axis=1) * start
    dd = (eq / np.maximum.accumulate(np.maximum(eq, start), axis=1) - 1).min(1)
    return (dd <= -0.5).mean(), (eq[:, -1] >= 10 * start).mean(), np.median(eq[:, -1])
print("\n== Leverage view (SPY, full sample, scaled returns w/ 7% borrow) + MC 5y from $5k")
lrows = []
for nm in FIN + ["ON_all"]:
    p = rules["SPY"][nm]
    for L in (1, 2, 3):
        d, en, ex = I.daily(p, lev=L)
        mh = metrics(d[k:], en[k:], ex[k:], I.dates[k:]); mf = metrics(d, en, ex, I.dates)
        p50, p10x, med = mc(d, rng)
        lrows.append(dict(rule=nm, L=L, hold_CAGR=mh["CAGR"], hold_Sh=mh["Sharpe"], hold_MDD=mh["MaxDD"], full_CAGR=mf["CAGR"], full_MDD=mf["MaxDD"], P_DD50=p50, P_10x=p10x, med_end=med))
lv = pd.DataFrame(lrows); print(lv.round(3).to_string()); lv.to_csv(HERE / "out" / "leverage.csv", index=False)
# B&H leverage for reference
for L in (1, 2, 3):
    d, en, ex = I.daily(bh(I), lev=L); mh = metrics(d[k:], en[k:], ex[k:], I.dates[k:]); p50, p10x, med = mc(d, rng)
    print("SPY B&H", L, "x hold CAGR %.3f Sh %.2f MDD %.3f | P(DD50)=%.3f P(10x)=%.4f med=%.0f" % (mh["CAGR"], mh["Sharpe"], mh["MaxDD"], p50, p10x, med))
