"""DEV-ONLY grid (dates < 2026-01-01). Never touches holdout. Writes out/grid_dev.csv and out/chosen.json."""
import json, numpy as np, pandas as pd, sys
import lib, variants as V
d = lib.load("SPY"); f = V.features(d); ND = len(d["dates"])
dev = np.where(d["dates"] < lib.HOLDOUT)[0]
rows = []; store = {}
for gen in V.ALL:
    for v in gen(d, f):
        days = np.arange(ND)
        e = v["e"]
        if np.isscalar(e):
            g, net, hold = lib.run_trades(d, v["dir"], e, v["x"]); ee = np.full(ND, e)
            u = np.where(v["dir"] != 0, (d["C"][:, 389] if v["x"] >= 390 else d["O"][:, v["x"]]) / d["O"][:, e] - 1, np.nan)
        else:
            g, net, u = lib.run_events(d, days, e, v["dir"], v["x"]); ee = e
        m = np.zeros(ND, bool); m[dev] = True
        sel = m & np.isfinite(net)
        n = sel.sum()
        if n < 30: continue
        daily = np.where(sel, net, 0.0)[dev]
        rows.append(dict(family=v["family"], name=v["name"], n=n, gross_bps=np.nanmean(g[sel]) * 1e4, net_bps=np.nanmean(net[sel]) * 1e4,
                         t_net=lib.boot_t(daily[daily != 0] if False else daily), t_gross_naive=lib.naive_t(g[sel]), hit=(net[sel] > 0).mean()))
        store[(v["family"], v["name"])] = (u, v["dir"], g, net, sel)
df = pd.DataFrame(rows)
# sign-flip null for max net-t per family (does direction predict?): flip sign of each trade's direction at random
rng = np.random.default_rng(7); null = {}
cost = 2 * 2.0 / 1e4
for fam, sub in df.groupby("family"):
    mx = np.empty(300)
    for p in range(300):
        flip = rng.choice([-1, 1], ND)
        best = -1e9
        for nm in sub.name:
            u, dr, g, net, sel = store[(fam, nm)]
            x = np.where(sel, flip * dr * u - cost, 0.0)[dev]   # (stops ignored in null)
            best = max(best, x.mean() / (x.std() / np.sqrt(len(x))) if x.std() > 0 else -9)
        mx[p] = best
    null[fam] = mx
df["family_null_p"] = 1.0
df["t_naive_daily"] = [lib.naive_t(np.where(store[(r.family, r.name)][4], store[(r.family, r.name)][3], 0.0)[dev]) for r in df.itertuples()]
for fam, sub in df.groupby("family"):
    df.loc[sub.index, "family_null_p"] = [(null[fam] >= t).mean() for t in sub.t_naive_daily]
df.to_csv("out/grid_dev.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
print(f"variants run: {len(df)}")
for fam, sub in df.groupby("family"):
    print(f"\n== {fam}: {len(sub)} variants; null 95th pct of max net-t = {np.percentile(null[fam],95):.2f}")
    print(sub.sort_values("t_net", ascending=False).head(6).round(3).to_string(index=False))
best = df.loc[df.groupby("family").t_net.idxmax()]
json.dump(best[["family", "name"]].to_dict("records"), open("out/chosen.json", "w"))
