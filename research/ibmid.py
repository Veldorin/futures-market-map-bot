"""ibmid.py - 2026-11-24, YouTube LfSeAMzKjwM (prop trader, NQ: initial balance setups). PRE-REGISTERED, batch1/3 engine and verdict.
IB = 09:30-10:30 ET. Trend IB: |close(10:29) - open(09:30)| >= 0.5 x IB range, direction = its sign.
 1 IB MID CONT.       trend IB; first touch of the IB mid between 10:30 and 14:00 -> with the IB direction at the next 1m open;
                      stop = mid -/+ 0.25 x IB range; exits: IB extreme (high for long) | 2R
 2 IB MID CONT.+VWAP  same, only if the session VWAP is within 0.1 x IB range of the mid at the touch (his "A+" confluence)
 3 FAILED AUCTION     = batch1 "IB FADE" (close outside the IB, back inside within 10 bars -> fade; stop beyond the extreme;
                      exits IB mid | 2R) - re-read from batch1_trades.pkl, no new parameters."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
from batch3 import COST, END, SC, sim  # shared engine: costs, session end bar, bar-by-bar trade simulation
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb"))
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390: continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); v = np.asarray(a["v"], float); cost = COST[inst]
        H, L = h[:60].max(), l[:60].min(); rg = H - L; mid = (H + L) / 2; mv = c[59] - o[0]
        for k in range(60, 330):                                   # 3 failed auction = batch1 IB FADE, same code
            if c[k] > H or c[k] < L:
                d0 = 1 if c[k] > H else -1
                for j in range(k + 1, min(k + 11, 380)):
                    if L <= c[j] <= H:
                        ext = h[k:j + 1].max() + 1 if d0 > 0 else l[k:j + 1].min() - 1; e2 = o[j + 1]
                        r1 = sim(o, h, l, c, j + 1, -d0, ext, mid, END, cost); r2 = sim(o, h, l, c, j + 1, -d0, ext, e2 - d0 * 2 * abs(e2 - ext), END, cost)
                        if r1 is not None and r2 is not None:
                            rows.append(dict(inst=inst, date=pd.Timestamp(D), strat="FAILED AUCTION", e1=r1, e2=r2))
                        break
                break
        if rg < 16 or abs(mv) < 0.5 * rg: continue
        d = int(np.sign(mv)); tp = (h + l + c) / 3; vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        for k in range(60, 270):
            if (l[k] <= mid) if d > 0 else (h[k] >= mid):
                st = mid - d * 0.25 * rg; e = o[k + 1]; tgt = H if d > 0 else L
                if d * (e - st) <= 0: break
                r1 = sim(o, h, l, c, k + 1, d, st, tgt, END, cost); r2 = sim(o, h, l, c, k + 1, d, st, e + d * 2 * abs(e - st), END, cost)
                if r1 is not None and r2 is not None:
                    rows.append(dict(inst=inst, date=pd.Timestamp(D), strat="IB MID CONT.", e1=r1, e2=r2))
                    if abs(vw[k] - mid) <= 0.1 * rg:
                        rows.append(dict(inst=inst, date=pd.Timestamp(D), strat="IB MID CONT.+VWAP", e1=r1, e2=r2))
                break
X = pd.DataFrame(rows)
X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2))); res = []
for (inst, s), g in X.groupby(["inst", "strat"]):
    col = "e1" if g[g.ins].e1.mean() >= g[g.ins].e2.mean() else "e2"; ho = g[~g.ins][col]
    t = ho.mean() / (ho.std(ddof=1) / math.sqrt(len(ho))); yrs = g.groupby(g.date.dt.year)[col].mean()
    res.append(dict(inst=inst, strat=s, exit=col, n=len(g), win=(g[col] > 0).mean(), R_2224=g[g.ins][col].mean(), R_2526=ho.mean(), t=t, p=1 - cdf(t), pos_years=f"{(yrs > 0).sum()}/{len(yrs)}"))
Rr = pd.DataFrame(res).sort_values("p").reset_index(drop=True); m = len(Rr)
kk = max([i for i in range(m) if Rr.p[i] <= 0.05 * (i + 1) / m], default=-1); Rr["BH"] = [i <= kk for i in range(m)]
Rr["ÁTMENT"] = Rr.BH & (Rr.R_2224 > 0)
pd.set_option("display.width", 250); print(Rr.round(3).to_string(index=False))
