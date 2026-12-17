"""Variant generators for the 5 hypotheses. Each variant -> dict(family,name,days,e,dir,x). Signals use only data
through the signal bar (index e-1); entry at OPEN of bar e."""
import numpy as np, pandas as pd
from lib import N

def features(d):
    O, H, L, C, V, prev, sig = d["O"], d["H"], d["L"], d["C"], d["V"], d["prev"], d["sig"]
    f = {}
    f["gap"] = C[:, 0] / prev - 1
    f["f30"] = C[:, 29] / O[:, 0] - 1
    f["gapf30"] = C[:, 29] / prev - 1
    f["r12"] = C[:, 359] / O[:, 330] - 1                    # 15:00-15:30
    v30 = V[:, :30].sum(1)
    med = pd.Series(v30).shift(1).rolling(20, min_periods=15).median().values
    f["vr"] = v30 / med
    s = pd.Series(sig); f["hv"] = (s > s.shift(1).rolling(120, min_periods=60).median()).values
    f["sig"] = sig
    return f

def sgn(x): return np.sign(np.nan_to_num(x))

def h1(d, f):
    out = []; ND = len(f["sig"]); allidx = np.arange(ND); sig = f["sig"]
    preds = {"gap+f30": f["gapf30"], "f30": f["f30"], "gap": f["gap"], "r12": f["r12"],
             "f30&r12": np.where(sgn(f["gapf30"]) == sgn(f["r12"]), f["gapf30"], 0.0)}
    conds = {"none": lambda p: np.ones(ND, bool), "z>0.5": lambda p: np.abs(p) / sig > 0.5, "z>1": lambda p: np.abs(p) / sig > 1.0,
             "hiVol": lambda p: f["hv"].astype(bool), "hiVolume": lambda p: f["vr"] > 1.2}
    for pn, p in preds.items():
        for cn, c in conds.items():
            for e in (360, 330):
                if pn in ("r12", "f30&r12") and e == 330: continue
                dr = np.where(c(p) & np.isfinite(sig), sgn(p), 0)
                out.append(dict(family="H1_intraday_mom", name=f"{pn}|{cn}|e{e}", e=e, dir=dr, x=390))
    return out

def h2(d, f):
    out = []; C, prev, sig = d["C"], d["prev"], f["sig"]
    for m, e in ((329, 330), (359, 360), (374, 375)):
        z = (C[:, m] / prev - 1) / sig
        for k in (0, 0.5, 1, 1.5, 2):
            dr = np.where(np.isfinite(z) & (np.abs(z) > k), sgn(z), 0)
            out.append(dict(family="H2_letf_flow", name=f"dayz>{k}|e{e}", e=e, dir=dr, x=390))
    return out

def h3(d, f):
    out = []; C, O, prev, sig = d["C"], d["O"], d["prev"], f["sig"]
    sigs = {"dayret": C[:, 379] / prev - 1, "lasthr": C[:, 379] / O[:, 320] - 1, "last30": C[:, 379] / O[:, 350] - 1}
    for sn, r in sigs.items():
        z = r / sig
        for k in (0.5, 1, 1.5):
            for sign, lab in ((1, "cont"), (-1, "rev")):
                dr = np.where(np.isfinite(z) & (np.abs(z) > k), sign * sgn(z), 0)
                out.append(dict(family="H3_close_imbalance", name=f"{sn}z>{k}|{lab}|e380", e=380, dir=dr, x=390))
    return out

def h4(d, f):
    out = []; z = f["gap"] / f["sig"]
    for k in (0.5, 0.75, 1, 1.5):
        for side in ("both", "longonly"):
            for x in (30, 60, 120):
                dr = np.where(np.isfinite(z) & (np.abs(z) > k), -sgn(z), 0)
                if side == "longonly": dr = np.where(dr > 0, dr, 0)
                out.append(dict(family="H4_gap_fade", name=f"gapz>{k}|{side}|x{x}", e=1, dir=dr, x=x))
    return out

def h5(d, f):
    """Lunch (11:30-13:30) range compression -> first close beyond lunch range in 13:30..wend; enter next bar open."""
    out = []; H, L, C = d["H"], d["L"], d["C"]; ND = len(C)
    rng = H[:, 120:240].max(1) - L[:, 120:240].min(1)
    ratio = rng / pd.Series(rng).shift(1).rolling(20, min_periods=15).mean().values
    hi = H[:, 120:240].max(1); lo = L[:, 120:240].min(1)
    for thr in (0.6, 0.8, 99):
        for wend in (270, 300):
            for x in (360, 390):
                e_arr = np.zeros(ND, int); dr = np.zeros(ND)
                for i in range(ND):
                    if not (ratio[i] < thr): continue
                    seg = C[i, 240:wend]
                    up = np.where(seg > hi[i])[0]; dn = np.where(seg < lo[i])[0]
                    a = up[0] if len(up) else 10**9; b = dn[0] if len(dn) else 10**9
                    if a == b == 10**9: continue
                    j = min(a, b); dr[i] = 1 if a < b else -1; e_arr[i] = 240 + j + 1
                out.append(dict(family="H5_lunch_breakout", name=f"ratio<{thr}|w{wend}|x{x}", e=e_arr, dir=dr, x=x))
    return out

ALL = [h1, h2, h3, h4, h5]
