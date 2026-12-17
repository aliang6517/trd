"""Phase 2: modeled long-option overlay on Phase-1 signals. Writes research/out/phase2_*.csv|md"""
from __future__ import annotations
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from research.data import UNIVERSE, load_all
from research.options_model import (Costs, LIQUID, add_iv, add_rate, build_paths, monte_carlo, option_paths,
                                    option_returns, run_portfolio, share_returns)
from research.run_phase1 import md
from research.signals import build_panel

OUT = Path(__file__).parent / "out"
SPLIT = pd.Timestamp("2016-01-01")
START = 5000.0
DTES = (7, 14, 30, 45, 60)
DELTAS = (0.3, 0.5, 0.7, 0.85)
EXITS = {"signal": ("signal",), "hold1": ("hold", 1), "hold3": ("hold", 3), "hold5": ("hold", 5), "hold10": ("hold", 10),
         "tp50/sl50": ("tpsl", 0.5, 0.5, 10), "tp100/sl50": ("tpsl", 1.0, 0.5, 10)}
SCOPES = {"SPY": ("SPY",), "SPY+QQQ+IWM": LIQUID, "ALL10": tuple(UNIVERSE)}
COSTS = Costs()


def make_panel():
    data = load_all()
    p = build_panel(data, UNIVERSE)
    p = add_rate(add_iv(p), data["^IRX"]["Close"])
    p = p[p[["sma200", "mom", "vix3m", "iv", "rsi2"]].notna().all(axis=1)]
    return p.sort_values(["sym", "date"]).reset_index(drop=True), data


def signal_defs(p):
    """Pre-specified (not mined) list. Chosen from Phase 1 on pre-2015 evidence + the live bot's own config."""
    rng = np.random.default_rng(0)
    trend_idx = np.flatnonzero(p["trend"].to_numpy())
    placebo = np.zeros(len(p), bool)
    placebo[rng.choice(trend_idx, size=6000, replace=False)] = True
    return {
        "osb5 (live cfg)": (p["osb5"], +1),
        "osb10": (p["osb10"], +1),
        "osb25&vix>=20": (p["osb25"] & (p["vix"] >= 20), +1),
        "bull_score>=3": (p["bull_score"] >= 3, +1),
        "bull_score>=4": (p["bull_score"] >= 4, +1),
        "short rsi2>90&<SMA (puts)": (p["short_rsi90"], -1),
        "PLACEBO random trend days (calls)": (pd.Series(placebo, index=p.index), +1),
    }


class Sim:
    def __init__(self, p, sigs):
        self.p, self.sigs = p, sigs
        self.paths = {}
        self.opt_cache = {}
        for d in (+1, -1):
            m = np.zeros(len(p), bool)
            for nm, (mask, dr) in sigs.items():
                if dr == d:
                    m |= mask.to_numpy()
            self.paths[d] = build_paths(p, np.flatnonzero(m))
            ev = self.paths[d].ev
            # event membership per signal (events matched by row identity via (sym,date))
        self.key = {d: pd.MultiIndex.from_frame(self.paths[d].ev[["sym", "date"]]) for d in self.paths}
        self.member = {}
        for nm, (mask, dr) in sigs.items():
            sel = p.loc[mask.to_numpy(), ["sym", "date"]]
            self.member[nm] = self.key[dr].isin(pd.MultiIndex.from_frame(sel))

    def opt(self, d, dte, delta):
        k = (d, dte, delta)
        if k not in self.opt_cache:
            P = self.paths[d]
            self.opt_cache[k] = option_paths(P, d, dte, delta, COSTS)
        return self.opt_cache[k]

    def trades(self, nm, scope, dte, delta, exit_name, kind="options"):
        d = self.sigs[nm][1]
        P = self.paths[d]
        sel = self.member[nm] & np.isin(P.ev["sym"], SCOPES[scope])
        if kind != "shares":
            ask0, bid, allowed = self.opt(d, dte, delta)
            ret, k, cost = option_returns(ask0, bid, allowed, P.rsi, EXITS[exit_name], d, COSTS)
        else:
            spec = EXITS[exit_name] if EXITS[exit_name][0] in ("signal", "hold") else ("signal",)
            ret, k = share_returns(P, spec, d, COSTS)
            cost = np.zeros(len(k))
        t = pd.DataFrame({"sym": P.ev["sym"], "date": P.ev["date"], "exit_date": pd.to_datetime(P.dates[np.arange(len(k)), k]),
                          "ret": ret, "cost": cost, "k": k})
        return t[sel].reset_index(drop=True)


def tstats(x):
    return stats.ttest_1samp(x, 0).statistic if len(x) > 2 and np.std(x) > 0 else np.nan


def agg(t):
    r = t["ret"].to_numpy()
    w, l = r[r > 0], r[r <= 0]
    return dict(n=len(r), mean=r.mean() if len(r) else np.nan, med=np.median(r) if len(r) else np.nan, t=tstats(r),
                win=(r > 0).mean() if len(r) else np.nan, avg_win=w.mean() if len(w) else np.nan,
                avg_loss=l.mean() if len(l) else np.nan, cost_med=t["cost"].median() if len(r) else np.nan,
                aff10=(t["cost"] <= 500).mean() if len(r) else np.nan, aff5=(t["cost"] <= 250).mean() if len(r) else np.nan)


def grid(sim):
    rows = []
    for nm in sim.sigs:
        for dte, delta, ex in itertools.product(DTES, DELTAS, EXITS):
            for sc in SCOPES:
                t = sim.trades(nm, sc, dte, delta, ex)
                for per, tt in (("train<2016", t[t["date"] < SPLIT]), ("test2016+", t[t["date"] >= SPLIT])):
                    rows.append(dict(signal=nm, scope=sc, dte=dte, delta=delta, exit=ex, period=per, **agg(tt)))
        print("grid done", nm, flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    p, data = make_panel()
    sigs = signal_defs(p)
    sim = Sim(p, sigs)
    print({k: int(v.sum()) for k, v in sim.member.items()})
    G = grid(sim)
    G.to_csv(OUT / "phase2_grid.csv", index=False)
    ncombo = G.groupby(["signal", "scope", "dte", "delta", "exit"]).ngroups
    real = ~G["signal"].str.startswith("PLACEBO")
    n_real_combos = G[real].groupby(["signal", "scope", "dte", "delta", "exit"]).ngroups
    wide = G.pivot_table(index=["signal", "scope", "dte", "delta", "exit"], columns="period",
                         values=["n", "mean", "t", "win", "avg_win", "avg_loss", "cost_med", "aff10", "aff5"])
    wide.columns = [f"{a}_{b[:5]}" for a, b in wide.columns]
    wide = wide.reset_index()
    wide.to_csv(OUT / "phase2_grid_wide.csv", index=False)

    lines = [f"Combos tested: {ncombo} total ({n_real_combos} on real signals; {ncombo-n_real_combos} placebo).\n"]

    # --- summary of grid per signal: how many combos positive, etc.
    rows = []
    for nm, g in wide.groupby("signal"):
        g = g[(g["n_train"] >= 30) & (g["n_test2"] >= 30)]
        rows.append(dict(signal=nm, combos=len(g), pos_train=(g["mean_train"] > 0).mean(), pos_test=(g["mean_test2"] > 0).mean(),
                         med_mean_train=g["mean_train"].median(), med_mean_test=g["mean_test2"].median(),
                         best_test_mean=g["mean_test2"].max(), t_gt2_both=((g["t_train"] > 2) & (g["t_test2"] > 2)).sum(),
                         tr_gt2_test_pos=((g["t_train"] > 2) & (g["mean_test2"] > 0)).sum(), tr_gt2=(g["t_train"] > 2).sum()))
    S = pd.DataFrame(rows)
    lines += ["### P2-1. Grid summary per signal (combos with >=30 trades in both periods; returns are % of premium, net of costs)\n", md(S, fmt=3), ""]

    # --- selection on train only
    cols = ["signal", "scope", "dte", "delta", "exit", "n_train", "mean_train", "t_train", "n_test2", "mean_test2", "t_test2",
            "win_train", "win_test2", "avg_win_test2", "avg_loss_test2", "cost_med_test2", "aff10_test2", "aff5_test2"]
    chosen, sets = [], {}
    for tag, need_aff, scope_f, topn in (("A. unconstrained", False, None, 2),
                                         ("B. must be affordable (>=50% of 2016+ contracts cost <=$500)", True, None, 2),
                                         ("C. scope restricted to SPY+QQQ+IWM", False, "SPY+QQQ+IWM", 2)):
        rows = []
        for nm, g in wide.groupby("signal"):
            g = g[(g["n_train"] >= 30) & (g["n_test2"] >= 10)]
            if need_aff:
                g = g[g["aff10_test2"] >= 0.5]
            if scope_f:
                g = g[g["scope"] == scope_f]
            for _, r in g.sort_values("t_train", ascending=False).head(topn).iterrows():
                rows.append(r)
                key = (nm, r["scope"], int(r["dte"]), float(r["delta"]), r["exit"])
                if key not in chosen:
                    chosen.append(key)
        sets[tag] = pd.DataFrame(rows)
        lines += [f"### P2-2{tag[0]}. Top-2 per signal by TRAIN (<2016) t-stat only; {tag}. 2016+ columns are out-of-sample (mean = % of premium)\n",
                  md(sets[tag], cols, fmt=3), ""]
    top_test = wide[(wide["n_test2"] >= 50) & ~wide["signal"].str.startswith("PLACEBO")].sort_values("mean_test2", ascending=False).head(12)
    lines += ["### P2-2C. DESCRIPTIVE ONLY (selected on the test period = look-ahead): best 2016+ combos by mean return\n", md(top_test, cols, fmt=3), ""]

    # --- portfolio sims for chosen
    tests = (SPLIT, pd.Timestamp("2027-01-01"))
    train = (pd.Timestamp("2008-01-01"), SPLIT)
    prow, mcs = [], []
    for nm, sc, dte, delta, ex in chosen:
        for kind in ("options", "options_frac", "shares"):
            t = sim.trades(nm, sc, dte, delta, ex, kind)
            for risk in (0.05, 0.10):
                if kind == "shares" and risk == 0.10:
                    continue  # shares are capped at 1/3 equity per position -> identical to 5% here
                for per, w in (("train", train), ("TEST 2016+", tests)):
                    r = run_portfolio(t, START, risk, kind, window=w)
                    mc = monte_carlo(r["eq_frac"], START) if per != "train" else {}
                    prow.append(dict(signal=nm, combo=f"{sc}/{dte}d/d{delta}/{ex}", kind=kind, risk=risk, period=per,
                                     events=r["events"], trades=r["trades"], skip_aff=r["skip_afford"], expect=r["expectancy"],
                                     win=r["win_rate"], avg_win=r["avg_win"], avg_loss=r["avg_loss"], final=r["final"],
                                     cagr=r["cagr"], max_dd=r["max_dd"], streak=r["worst_streak"],
                                     p_dd50=mc.get("p_dd50", np.nan), p_ruin=mc.get("p_ruin", np.nan), mc_p5_final=mc.get("p5_final", np.nan)))
    PF = pd.DataFrame(prow)
    PF.to_csv(OUT / "phase2_portfolio.csv", index=False)
    pc = ["signal", "combo", "kind", "risk", "period", "events", "trades", "skip_aff", "expect", "win", "avg_win", "avg_loss",
          "final", "cagr", "max_dd", "streak", "p_dd50", "p_ruin"]
    lines += ["### P2-3. Portfolio sim ($5k start, max 3 positions, whole contracts; shares = same signal/exit, 5% stop, 1/3-equity cap)\n",
              md(PF[(PF["period"] == "TEST 2016+") & ~PF["signal"].str.startswith("PLACEBO")], pc, fmt=3), "",
              "Train-period (2008-2015) sims for the same combos:\n", md(PF[(PF["period"] == "train") & ~PF["signal"].str.startswith("PLACEBO")], pc[:-2], fmt=3), ""]

    # --- robustness of set C picks (clustered t, per-year, ex-crisis)
    rob = []
    for _, rr in sets[[k for k in sets if k.startswith("C")][0]].iterrows():
        t = sim.trades(rr["signal"], rr["scope"], int(rr["dte"]), float(rr["delta"]), rr["exit"])
        t["ym"] = t["date"].dt.to_period("M")
        m = t.groupby("ym")["ret"].mean()
        ex = t[~t["date"].dt.year.isin([2008, 2009, 2020, 2022])]
        rob.append(dict(signal=rr["signal"], combo=f'{rr["scope"]}/{int(rr["dte"])}d/d{rr["delta"]}/{rr["exit"]}', n=len(t), months=len(m),
                        mean=t["ret"].mean(), t_naive=tstats(t["ret"].to_numpy()), t_month_clustered=tstats(m.to_numpy()),
                        mean_ex_08_09_20_22=ex["ret"].mean(), n_ex=len(ex), t_ex=tstats(ex["ret"].to_numpy()),
                        worst_year=t.groupby(t["date"].dt.year)["ret"].mean().min(), best_year=t.groupby(t["date"].dt.year)["ret"].mean().max(),
                        yrs_pos=(t.groupby(t["date"].dt.year)["ret"].mean() > 0).mean()))
    RB = pd.DataFrame(rob)
    lines += ["### P2-3b. Robustness of set-C picks (all years; month-clustered t; excluding 2008/09/20/22)\n", md(RB, fmt=3), ""]

    # --- cost sensitivity for set-C picks (test period 2016+ and train)
    sens = []
    for _, rr in sets[[k for k in sets if k.startswith("C")][0]].iterrows():
        if rr["signal"].startswith("PLACEBO") or not rr["signal"].startswith(("bull", "osb25")):
            continue
        for mult in (0.33, 1.0, 2.0, 3.0):
            cst = Costs(min_half_spread=0.02 * mult, hs_liquid=0.03 * mult, hs_other=0.05 * mult)
            d = sim.sigs[rr["signal"]][1]
            P = sim.paths[d]
            ask0, bid, allowed = option_paths(P, d, int(rr["dte"]), float(rr["delta"]), cst)
            ret, k, cost = option_returns(ask0, bid, allowed, P.rsi, EXITS[rr["exit"]], d, cst)
            sel = sim.member[rr["signal"]] & np.isin(P.ev["sym"], SCOPES[rr["scope"]])
            for per, pm in (("train", P.ev["date"] < SPLIT), ("test", P.ev["date"] >= SPLIT)):
                x = ret[sel & pm.to_numpy()]
                sens.append(dict(signal=rr["signal"], combo=f'{rr["scope"]}/{int(rr["dte"])}d/d{rr["delta"]}/{rr["exit"]}',
                                 spread_mult=mult, period=per, n=len(x), mean=x.mean(), t=tstats(x)))
    SN = pd.DataFrame(sens)
    lines += ["### P2-3c. Spread sensitivity (spread_mult x spec: 1.0 = max($0.02,3%) liquid / 5% other half-spread)\n", md(SN, fmt=3), ""]

    # --- baselines
    spy = data["SPY"]["Close"]
    base = []
    for lab, a, b in (("train 2008-2015", train[0], train[1]), ("TEST 2016+", tests[0], tests[1])):
        s = spy[(spy.index >= a) & (spy.index < b)]
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        base.append(dict(period=lab, strat="SPY buy&hold", cagr=(s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1,
                         max_dd=float((1 - s / s.cummax()).max())))
        base.append(dict(period=lab, strat="4% cash", cagr=0.04, max_dd=0.0))
    BL = pd.DataFrame(base)
    lines += ["### P2-4. Baselines\n", md(BL, fmt=3), ""]

    # --- affordability table (2016+, median $/contract ask, SPY and others, calls)
    aff = []
    P = sim.paths[+1]
    for dte, delta in itertools.product(DTES, DELTAS):
        ask0, _, _ = sim.opt(+1, dte, delta)
        ev = P.ev
        m16 = ev["date"] >= SPLIT
        row = {"dte": str(dte), "delta": f"{delta:.2f}"}
        for s in ("SPY", "QQQ", "IWM", "XLF", "TLT"):
            mm = m16 & (ev["sym"] == s)
            row[s] = float(np.median(100 * ask0[mm])) if mm.any() else np.nan
        aff.append(row)
    AF = pd.DataFrame(aff)
    lines += ["### P2-5. Median ask $ per contract (model, 2016+ call events incl. half-spread); >$500 = >10% of $5k\n", md(AF, fmt=0), ""]

    (OUT / "phase2_tables.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
