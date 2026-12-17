"""Strategy registry. Each builder returns W (weights by holding date). All signals use data through prior close."""
import itertools
import numpy as np, pandas as pd
from research.rotation.lib import *

OFF = ["CASH", "IEF", "TLT"]


def tsm_rule(ctx, u, rule):
    C = ctx.C[u]
    if rule == "sma100": return C > ctx.sma(u, 100)
    if rule == "sma200": return C > ctx.sma(u, 200)
    if rule == "mom12_1": return ctx.mom(u, 231, 21) > 0
    if rule == "sma200_rv25": return (C > ctx.sma(u, 200)) & (ctx.rv(u, 20) < 0.25)
    if rule == "sma200_ts": return (C > ctx.sma(u, 200)) & (ctx.vix < ctx.vix3)
    if rule == "sma200_vix30": return (C > ctx.sma(u, 200)) & (ctx.vix < 30)
    raise ValueError(rule)


def timing(ctx, risk_col, rule_u, rule, off):
    on = tsm_rule(ctx, rule_u, rule)
    T = pd.DataFrame(0.0, index=ctx.R.index, columns=sorted({risk_col, off}))
    T[risk_col] = on.astype(float)
    T[off] = T[off] + (~on).astype(float)
    return to_W(ctx, T)


def xsmom(ctx, uni, lb, k, absf):
    syms = SECT if uni == "sector" else ASSETS
    m = pd.DataFrame({s: ctx.mom(s, lb, 21) for s in syms})
    me = month_ends(ctx.R.index)
    T = pd.DataFrame(0.0, index=ctx.R.index, columns=syms + ["CASH"])
    for d in me:
        row = m.loc[d].dropna()
        if len(row) < k: continue
        top = row.sort_values(ascending=False).iloc[:k]
        for s, v in top.items():
            if absf and v <= 0: T.loc[d, "CASH"] += 1 / k
            else: T.loc[d, s] += 1 / k
    T = T.loc[me]
    return to_W(ctx, T)


def reversal(ctx, lb, k, mkt):
    r = pd.DataFrame({s: ctx.C[s] / ctx.C[s].shift(lb) - 1 for s in SECT})
    we = week_ends(ctx.R.index)
    T = pd.DataFrame(0.0, index=we, columns=SECT + ["CASH"])
    ok = (ctx.C["SPY"] > ctx.sma("SPY", 200)) if mkt else pd.Series(True, index=ctx.R.index)
    for d in we:
        row = r.loc[d].dropna()
        if len(row) < k: continue
        if not ok.loc[d]: T.loc[d, "CASH"] = 1; continue
        for s in row.sort_values().index[:k]: T.loc[d, s] = 1 / k
    return to_W(ctx, T)


def volman(ctx, u, win, tgt, cap):
    rv = ctx.rv(u, win)
    we = week_ends(ctx.R.index)
    w = (tgt / rv).clip(upper=cap).loc[we]
    T = pd.DataFrame({u: w, "CASH": (1 - w).clip(lower=0), "BORROW": (w - 1).clip(lower=0)}).fillna(0.0)
    return to_W(ctx, T)


def gem(ctx, off):
    m = pd.DataFrame({s: ctx.mom(s, 231, 21) for s in ("SPY", "EFA")})
    me = month_ends(ctx.R.index)
    T = pd.DataFrame(0.0, index=me, columns=["SPY", "EFA", off])
    for d in me:
        row = m.loc[d]
        if row.isna().any(): continue
        best = row.idxmax()
        if row[best] > 0: T.loc[d, best] = 1
        else: T.loc[d, off] = 1
    return to_W(ctx, T)


def registry(ctx):
    V = {}
    for u, rule, off in itertools.product(["SPY", "QQQ"], ["sma100", "sma200", "mom12_1"], OFF):
        V[f"A|{u}|{rule}|{off}"] = ("A", lambda u=u, rule=rule, off=off: timing(ctx, u, u, rule, off))
    for uni, lb, k, af in itertools.product(["sector", "asset"], [63, 126, 231], [1, 2, 3], [0, 1]):
        V[f"B|{uni}|lb{lb}|k{k}|abs{af}"] = ("B", lambda a=(uni, lb, k, af): xsmom(ctx, *a))
    for lb, k, mk in itertools.product([5, 10], [1, 2, 3], [0, 1]):
        V[f"C|lb{lb}|k{k}|mkt{mk}"] = ("C", lambda a=(lb, k, mk): reversal(ctx, *a))
    rules = ["sma100", "sma200", "sma200_rv25", "sma200_ts", "sma200_vix30"]
    for u, L, rule, off in itertools.product(["SPY", "QQQ"], [2, 3], rules, ["CASH", "IEF"]):
        V[f"D|{u}x{L}|{rule}|{off}"] = ("D", lambda u=u, L=L, rule=rule, off=off: timing(ctx, f"{u}x{L}", u, rule, off))
    for u, win, tgt, cap in itertools.product(["SPY", "QQQ"], [20, 60], [0.10, 0.15, 0.20], [1.0, 2.0]):
        V[f"E|{u}|w{win}|t{int(tgt*100)}|cap{int(cap)}"] = ("E", lambda a=(u, win, tgt, cap): volman(ctx, *a))
    for off in ["CASH", "IEF"]:
        V[f"F|gem|{off}"] = ("F", lambda off=off: gem(ctx, off))
    return V
