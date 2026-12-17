"""turtle.py - 2026-11-24, YouTube H_w4c63UF2c ("turtle" rules, long only, day-trading version). PRE-REGISTERED as stated in the video,
adapted to our data (RTH 1m bars only, so RTH-flat version: flat 15:55 ET, re-enter at the next 09:31 open if it is above the active stop):
entry = first touch of the highest RTH high of the prior 20 days (fill at that level + 1 tick); stops: fixed 2 x ATR(20, daily RTH) below the
first entry (never moves) and trailing = lowest RTH low of the prior 10 days; exit at whichever is higher when touched; trade ends at the stop.
R = $ result of the whole trade (all daily legs, costs MES 1.8 / MNQ 3 ticks per leg) / initial risk. Verdict like batch1 (2 tests, BH)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); days = [d for d in sorted(A) if len(A[d]["c"]) >= 390]
    H = np.array([max(A[d]["h"]) for d in days], float); L = np.array([min(A[d]["l"]) for d in days], float)
    C = np.array([A[d]["c"][-1] for d in days], float)
    tr = np.maximum(H - L, np.maximum(np.abs(H - np.r_[C[0], C[:-1]]), np.abs(L - np.r_[C[0], C[:-1]])))
    atr = pd.Series(tr).rolling(20).mean().shift(1).to_numpy()
    pos = None
    for i in range(21, len(days)):
        a = A[days[i]]; o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); cost = COST[inst]
        hh20 = H[i - 20:i].max(); ll10 = L[i - 10:i].min()
        if pos is not None:                                       # re-enter at the open if above the active stop
            stop = max(pos["fixed"], ll10)
            if o[1] <= stop:
                rows.append(dict(inst=inst, date=pd.Timestamp(pos["d0"]), R=pos["pnl"] / pos["risk"])); pos = None
            else:
                e = o[1]; k0 = 1
        if pos is None:
            if np.isnan(atr[i]): continue
            hit = np.nonzero(h[1:376] >= hh20)[0]
            if not len(hit): continue
            k0 = int(hit[0]) + 1; e = max(hh20, o[k0]) + 1
            pos = dict(d0=days[i], fixed=e - 2 * atr[i], risk=2 * atr[i], pnl=0.0)
            stop = max(pos["fixed"], ll10)
            if e <= stop: pos = None; continue
        # intraday until 15:55: stop touch ends the trade, else flat at 15:55 (leg)
        seg = l[k0:385]; sh = np.nonzero(seg <= stop)[0]
        if len(sh):
            pos["pnl"] += (stop - e) - cost; rows.append(dict(inst=inst, date=pd.Timestamp(pos["d0"]), R=pos["pnl"] / pos["risk"])); pos = None
        else:
            pos["pnl"] += (c[384] - e) - cost
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
for inst, g in X.groupby("inst"):
    ho = g[~g.ins].R; t = ho.mean() / (ho.std(ddof=1) / math.sqrt(len(ho)))
    yrs = g.groupby(g.date.dt.year).R.sum()
    print(f"{inst}: n {len(g)} | 2022-24 {g[g.ins].R.mean():+.3f} R | 2025-26 {ho.mean():+.3f} R (t {t:.2f}, p {1 - cdf(t):.3f}) | "
          f"nyerő {100 * (g.R > 0).mean():.0f}% | R/év: " + " ".join(f"{y}:{v:+.1f}" for y, v in yrs.items()))
