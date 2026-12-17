"""Black-Scholes long-option model: pricing, IV proxy, strike-by-delta, costs, exit logic, portfolio sim.

Everything here is a MODEL. No real option quotes are used anywhere.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

LIQUID = ("SPY", "QQQ", "IWM")
K_MAX = 10  # longest horizon simulated (trading days)


@dataclass
class Costs:
    commission: float = 0.65          # $/contract/side (placeholder; Alpaca = $0 + reg fees)
    min_half_spread: float = 0.02     # $/share
    hs_liquid: float = 0.03           # fraction of premium (SPY/QQQ/IWM)
    hs_other: float = 0.05
    share_slip: float = 0.0001        # per side, liquid ETFs (1bp)
    share_slip_other: float = 0.0002


# ---------------------------------------------------------------- pricing
def _d1d2(S, K, T, r, sig, q=0.0):
    sq = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sig ** 2) * T) / sq
    return d1, d1 - sq


def bs_price(S, K, T, r, sig, cp, q=0.0):
    """cp=+1 call, -1 put. T in years. T<=0 -> intrinsic. Vectorised."""
    S, K, T, r, sig, cp = np.broadcast_arrays(*(np.asarray(x, float) for x in (S, K, T, r, sig, cp)))
    Tc = np.where(T > 0, T, 1.0)
    d1, d2 = _d1d2(S, K, Tc, r, sig, q)
    call = S * np.exp(-q * Tc) * ndtr(d1) - K * np.exp(-r * Tc) * ndtr(d2)
    put = K * np.exp(-r * Tc) * ndtr(-d2) - S * np.exp(-q * Tc) * ndtr(-d1)
    px = np.where(cp > 0, call, put)
    intr = np.maximum(cp * (S - K), 0)
    return np.where(T > 0, px, intr)


def bs_delta(S, K, T, r, sig, cp, q=0.0):
    S, K, T, r, sig, cp = np.broadcast_arrays(*(np.asarray(x, float) for x in (S, K, T, r, sig, cp)))
    d1, _ = _d1d2(S, K, np.where(T > 0, T, 1.0), r, sig, q)
    return np.where(cp > 0, np.exp(-q * T) * ndtr(d1), -np.exp(-q * T) * ndtr(-d1))


def strike_for_delta(S, T, r, sig, abs_delta, cp, q=0.0):
    """Strike giving |delta| = abs_delta (closed form, BS)."""
    z = ndtri(np.minimum(abs_delta * np.exp(q * T), 1 - 1e-12))
    d1 = np.where(np.asarray(cp) > 0, z, -z)
    return S * np.exp(-d1 * sig * np.sqrt(T) + (r - q + 0.5 * sig ** 2) * T)


def skew_adj(abs_delta, cp):
    """+2 vol points per 0.1 delta below 0.5, puts only (calls: none)."""
    return np.where(np.asarray(cp) < 0, 0.2 * np.clip(0.5 - np.asarray(abs_delta), 0, None), 0.0)


# ---------------------------------------------------------------- IV proxy
def add_iv(panel: pd.DataFrame, floor_mult: float = 1.1, cap_ratio: float = 3.0) -> pd.DataFrame:
    """iv: SPY -> VIX/100. Others -> rv20 * clip(VIX/100 / SPY_rv20, floor_mult, cap_ratio).
    (cap_ratio is my addition: stops the ratio exploding when SPY rv20 is tiny.)"""
    p = panel.copy()
    spy = p[p["sym"] == "SPY"].set_index("date")["rv20"]
    p["spy_rv20"] = p["date"].map(spy)
    ratio = ((p["vix"] / 100) / p["spy_rv20"]).clip(lower=floor_mult, upper=cap_ratio)
    p["iv"] = np.where(p["sym"] == "SPY", p["vix"] / 100, p["rv20"] * ratio)
    return p


def add_rate(p: pd.DataFrame, irx: pd.Series | None) -> pd.DataFrame:
    p = p.copy()
    if irx is None:
        p["r"] = 0.04
    else:
        r = (irx.reindex(p["date"].unique()).sort_index().ffill() / 100)
        p["r"] = p["date"].map(r).fillna(0.04).clip(lower=0).to_numpy()
    return p


def half_spread(prem, is_liquid, c: Costs):
    pct = np.where(is_liquid, c.hs_liquid, c.hs_other)
    return np.maximum(c.min_half_spread, pct * prem)


# ---------------------------------------------------------------- paths
@dataclass
class Paths:
    ev: pd.DataFrame            # event rows (sym, date, ...)
    S: np.ndarray               # [E, K+1] closes
    iv: np.ndarray
    r: np.ndarray
    days: np.ndarray            # calendar days elapsed since entry [E, K+1]
    rsi: np.ndarray
    dates: np.ndarray           # datetime64 [E, K+1]
    liquid: np.ndarray          # [E] bool


def build_paths(panel: pd.DataFrame, idx: np.ndarray, K: int = K_MAX) -> Paths:
    """panel must be sorted by (sym, date) with a default RangeIndex. idx = row positions of events."""
    sym = panel["sym"].to_numpy()
    n = len(panel)
    ks = np.arange(K + 1)
    pos = idx[:, None] + ks[None, :]
    ok = (pos < n) & (sym[np.minimum(pos, n - 1)] == sym[idx][:, None])
    keep = ok.all(axis=1)
    idx, pos = idx[keep], pos[keep]
    g = lambda c: panel[c].to_numpy()[pos]
    dates = g("date").astype("datetime64[D]")
    days = (dates - dates[:, :1]).astype(int)
    ev = panel.iloc[idx].reset_index(drop=True)
    return Paths(ev, g("close"), g("iv"), g("r"), days, g("rsi2"), dates, np.isin(ev["sym"], LIQUID))


def option_paths(P: Paths, cp: int, dte: int, delta: float, c: Costs):
    """Returns ask0 [E], bid [E,K+1] (nan where unavailable), allowed [E,K+1] (>=1 calendar day left)."""
    S0, iv0, r0 = P.S[:, 0], P.iv[:, 0], P.r[:, 0]
    T0 = dte / 365.0
    sig_e = iv0 + skew_adj(delta, cp)
    K = strike_for_delta(S0, T0, r0, sig_e, delta, cp)
    ask_mid = bs_price(S0, K, T0, r0, sig_e, cp)
    ask0 = ask_mid + half_spread(ask_mid, P.liquid, c)
    Tk = (dte - P.days) / 365.0
    allowed = (dte - P.days) >= 1
    Tk_eff = np.where(allowed, Tk, 1e-6)
    d_base = np.abs(bs_delta(P.S, K[:, None], Tk_eff, P.r, P.iv, cp))
    sig = P.iv + skew_adj(d_base, cp)
    mid = bs_price(P.S, K[:, None], Tk_eff, P.r, sig, cp)
    bid = np.maximum(mid - half_spread(mid, P.liquid[:, None], c), 0.0)
    bid = np.where(allowed, bid, np.nan)
    return ask0, bid, allowed


# ---------------------------------------------------------------- exits
def _first_true(cond: np.ndarray, default: np.ndarray) -> np.ndarray:
    """Per row: first column index (>=1) where cond is True, else default."""
    cond = cond.copy()
    cond[:, 0] = False
    has = cond.any(axis=1)
    return np.where(has, cond.argmax(axis=1), default)


def exit_index(spec: tuple, gross: np.ndarray, allowed: np.ndarray, rsi: np.ndarray, direction: int) -> np.ndarray:
    """gross[E,K+1] = value ratio - 1 (nan if unavailable). Returns exit column per event."""
    last = allowed.sum(axis=1) - 1  # last allowed k (allowed is a prefix of True)
    kind = spec[0]
    if kind == "hold":
        return np.minimum(spec[1], last)
    if kind == "signal":
        cap = np.minimum(5, last)
        cond = (rsi >= 55) if direction > 0 else (rsi <= 45)
        cond = cond & allowed
        k = _first_true(cond, cap)
        return np.minimum(k, cap)
    if kind == "tpsl":  # ('tpsl', tp, sl, maxhold)
        _, tp, sl, mh = spec
        cap = np.minimum(mh, last)
        g = np.nan_to_num(gross, nan=0.0)
        cond = ((g >= tp) | (g <= -sl)) & allowed
        k = _first_true(cond, cap)
        return np.minimum(k, cap)
    if kind == "stop":  # shares: ('stop', pct, base_spec)
        _, pct, base = spec
        kb = exit_index(base, gross, allowed, rsi, direction)
        cond = (np.nan_to_num(gross, nan=0.0) <= -pct) & allowed
        ks = _first_true(cond, kb)
        return np.minimum(ks, kb)
    raise ValueError(spec)


def option_returns(ask0, bid, allowed, rsi, spec, direction, c: Costs):
    """Net return on premium paid (incl. commissions) and exit column."""
    gross = bid / ask0[:, None] - 1
    k = exit_index(spec, gross, allowed, rsi, direction)
    b = bid[np.arange(len(k)), k]
    cost = 100 * ask0 + c.commission
    ret = (100 * b - c.commission) / cost - 1
    return ret, k, cost


def share_returns(P: Paths, spec, direction: int, c: Costs, stop=0.05):
    gross = direction * (P.S / P.S[:, :1] - 1)
    allowed = np.ones_like(gross, dtype=bool)
    k = exit_index(("stop", stop, spec), gross, allowed, P.rsi, direction)
    slip = np.where(P.liquid, c.share_slip, c.share_slip_other)
    g = gross[np.arange(len(k)), k]
    ret = g - 2 * slip
    return ret, k


# ---------------------------------------------------------------- portfolio
SYM_PRIORITY = {s: i for i, s in enumerate(["SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "XLV", "GLD", "TLT"])}


def run_portfolio(tr: pd.DataFrame, start_equity=5000.0, risk=0.05, kind="options", max_pos=3,
                  share_stop=0.05, window: tuple | None = None):
    """tr columns: sym, date (entry), exit_date, ret (net on premium, or on notional for shares), cost (options: $/contract).
    Equity is realised equity (cash + cost basis of open positions). Returns dict of metrics + per-trade equity fractions."""
    t = tr.copy()
    if window:
        t = t[(t["date"] >= window[0]) & (t["date"] < window[1])]
    t["prio"] = t["sym"].map(SYM_PRIORITY)
    t = t.sort_values(["date", "prio"]).reset_index(drop=True)
    eq = start_equity
    open_pos: list[tuple] = []  # (exit_date, sym, cost_basis, pnl)
    taken, skipped_afford, skipped_slots = [], 0, 0
    curve = [(t["date"].min() if len(t) else pd.Timestamp("2016-01-01"), eq)]
    for row in t.itertuples():
        # close positions that exit on/before this entry date
        still = []
        for p in sorted(open_pos):
            if p[0] <= row.date:
                eq += p[3]
                curve.append((p[0], eq))
            else:
                still.append(p)
        open_pos = still
        if len(open_pos) >= max_pos or any(p[1] == row.sym for p in open_pos):
            skipped_slots += 1
            continue
        invested = sum(p[2] for p in open_pos)
        if kind in ("options", "options_frac"):
            # options_frac: fractional contracts (scale-free; isolates edge from contract granularity)
            n = (risk * eq) // row.cost if kind == "options" else (risk * eq) / row.cost
            if n < (1 if kind == "options" else 1e-9) or n * row.cost > eq - invested:
                skipped_afford += 1
                continue
            basis = n * row.cost
        else:
            frac = min(risk / share_stop, 1.0 / max_pos)
            basis = min(frac * eq, eq - invested)
            if basis <= 0:
                skipped_afford += 1
                continue
        pnl = basis * row.ret
        taken.append((row.date, row.exit_date, row.sym, basis, pnl, pnl / eq, row.ret))
        open_pos.append((row.exit_date, row.sym, basis, pnl))
    for p in sorted(open_pos):
        eq += p[3]
        curve.append((p[0], eq))
    T = pd.DataFrame(taken, columns=["date", "exit_date", "sym", "basis", "pnl", "eq_frac", "ret"])
    return summarize_portfolio(T, curve, start_equity, eq, window, len(t), skipped_afford, skipped_slots)


def max_drawdown(vals) -> float:
    v = np.asarray(vals, float)
    return float((1 - v / np.maximum.accumulate(v)).max()) if len(v) else 0.0


def summarize_portfolio(T, curve, start, final, window, n_events, sk_aff, sk_slot):
    c = pd.DataFrame(curve, columns=["d", "eq"]).sort_values("d")
    if window:
        years = (window[1] - window[0]).days / 365.25
    else:
        years = max((c["d"].max() - c["d"].min()).days / 365.25, 1e-9)
    cagr = (final / start) ** (1 / years) - 1 if final > 0 else -1.0
    wins, losses = T[T["pnl"] > 0], T[T["pnl"] <= 0]
    streak = cur = 0
    for x in T["pnl"]:
        cur = cur + 1 if x <= 0 else 0
        streak = max(streak, cur)
    return dict(events=n_events, trades=len(T), skip_afford=sk_aff, skip_slots=sk_slot,
                expectancy=float(T["ret"].mean()) if len(T) else np.nan,
                win_rate=float((T["pnl"] > 0).mean()) if len(T) else np.nan,
                avg_win=float(wins["ret"].mean()) if len(wins) else np.nan,
                avg_loss=float(losses["ret"].mean()) if len(losses) else np.nan,
                final=float(final), cagr=float(cagr), max_dd=max_drawdown(c["eq"]), worst_streak=int(streak),
                eq_frac=T["eq_frac"].to_numpy() if len(T) else np.array([]), trades_df=T, curve=c)


def monte_carlo(eq_frac: np.ndarray, start=5000.0, n=5000, ruin=500.0, dd=0.5, seed=0):
    """Reshuffle realised per-trade equity fractions; P(max DD>=dd), P(equity < ruin), median final."""
    if len(eq_frac) < 5:
        return dict(p_dd50=np.nan, p_ruin=np.nan, med_final=np.nan, p5_final=np.nan)
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n, len(eq_frac))), axis=1)
    path = start * np.cumprod(1 + eq_frac[idx], axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.full((n, 1), start), path], axis=1), axis=1)[:, 1:]
    mdd = (1 - path / peak).max(axis=1)
    return dict(p_dd50=float((mdd >= dd).mean()), p_ruin=float((path.min(axis=1) < ruin).mean()),
                med_final=float(np.median(path[:, -1])), p5_final=float(np.percentile(path[:, -1], 5)))
