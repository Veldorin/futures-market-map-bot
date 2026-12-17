"""nyopen.py - 2026-11-23: is the NY open price a usable level? Level = the 09:30 ET RTH open price. PRE-REGISTERED, batch1 engine
(entry at the open of the next bar, stop before target, costs MES 1.8 / MNQ 3 ticks, R = net/stop, two exits, pick on 2022-24, BH q 0.05
one-sided on 2025-26 over all 8 tests, PASS = BH significant AND 2022-24 > 0). Fixed stop 80 ticks MES / 240 ticks MNQ (= the 17's).
Signals only 10:00-14:30 ET, first event of each type per day.
 1 OPEN 17-RULE  first 1m close through the open price, a close back on the other side within 5 bars -> enter WITH the close-through
                 direction at bar k+6 (the live 17 mechanic); exits 3R | 30 bars
 2 OPEN REJECT   same trigger -> enter AGAINST the close-through (fade the failed break) at bar j+1 (j = the close back); exits 3R | 30 bars
 3 OPEN HOLD     first close through the open and the next 5 closes stay on that side -> with it at bar k+6; exits 3R | 15:55
 4 OPEN RETEST   price first moved >= 0.5 x the 09:30-10:00 range away from the open, then the first touch of the open -> bounce in the
                 direction of that earlier move; exits 2R | 15:55"""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
from batch3 import COST, END, SC, sim  # shared engine: costs, session end bar, bar-by-bar trade simulation
STOP = {"MES": 80, "MNQ": 240}


def day(a, inst):
    o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); cost = COST[inst]; S = STOP[inst]; L = o[0]; out = []
    def add(n, x1, x2):
        if x1 is not None and x2 is not None: out.append((n, x1, x2))
    side = np.sign(c - L)
    k = next((i for i in range(30, 300) if side[i] != 0 and side[i - 1] != 0 and side[i] != side[i - 1]), None)
    if k is not None:
        d = int(side[k]); back = next((j for j in range(k + 1, k + 6) if side[j] == -d), None)
        if back is not None:
            e = o[k + 6]; add("OPEN 17-RULE", sim(o, h, l, c, k + 6, d, e - d * S, e + d * 3 * S, END, cost), sim(o, h, l, c, k + 6, d, e - d * S, None, k + 36, cost))
            e = o[back + 1]; add("OPEN REJECT", sim(o, h, l, c, back + 1, -d, e + d * S, e - d * 3 * S, END, cost), sim(o, h, l, c, back + 1, -d, e + d * S, None, back + 31, cost))
        elif all(side[k + 1:k + 6] == d):
            e = o[k + 6]; add("OPEN HOLD", sim(o, h, l, c, k + 6, d, e - d * S, e + d * 3 * S, END, cost), sim(o, h, l, c, k + 6, d, e - d * S, None, END, cost))
    r30 = h[:30].max() - l[:30].min(); away = None
    for i in range(1, 300):
        if away is None:
            if h[i] - L >= 0.5 * r30 and r30 > 0: away = 1
            elif L - l[i] >= 0.5 * r30 and r30 > 0: away = -1
        elif i >= 30 and ((l[i] <= L) if away > 0 else (h[i] >= L)):
            e = o[i + 1]; add("OPEN RETEST", sim(o, h, l, c, i + 1, away, e - away * S, e + away * 2 * S, END, cost), sim(o, h, l, c, i + 1, away, e - away * S, None, END, cost))
            break
    return out


rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb"))
    for D in sorted(A):
        if len(A[D]["c"]) >= 390:
            for n, r1, r2 in day(A[D], inst):
                rows.append(dict(inst=inst, date=pd.Timestamp(D), strat=n, e1=r1, e2=r2))
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2))); res = []
for (inst, s), g in X.groupby(["inst", "strat"]):
    col = "e1" if g[g.ins].e1.mean() >= g[g.ins].e2.mean() else "e2"
    ho = g[~g.ins][col]; t = ho.mean() / (ho.std(ddof=1) / np.sqrt(len(ho))); yrs = g.groupby(g.date.dt.year)[col].mean()
    res.append(dict(inst=inst, strat=s, exit=col, n=len(g), R_2224=g[g.ins][col].mean(), R_2526=ho.mean(), t=t, p=1 - cdf(t), pos_years=f"{(yrs > 0).sum()}/{len(yrs)}"))
Rr = pd.DataFrame(res).sort_values("p").reset_index(drop=True); m = len(Rr)
kk = max([i for i in range(m) if Rr.p[i] <= 0.05 * (i + 1) / m], default=-1); Rr["BH"] = [i <= kk for i in range(m)]
Rr["ÁTMENT"] = Rr.BH & (Rr.R_2224 > 0)
pd.set_option("display.width", 250); print(Rr.round(3).to_string(index=False))
