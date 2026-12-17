"""batch4.py - 2026-11-23, new strategy search continued. Batch 4, families not tested before. PRE-REGISTERED (written before any result), batch1/3
engine (entry open of the next bar, stop before target, costs MES 1.8 / MNQ 3 ticks, R = net/stop, two exits, pick on 2022-24, BH q 0.05
one-sided on 2025-26 over all 10 tests, PASS = BH significant AND 2022-24 > 0).
 1 LEAD-LAG      at 10:00 ET: r = 09:30-10:00 % return of THIS instrument minus the other's; if |r| >= 0.25 % -> trade this instrument
                 toward the other (catch-up); stop 80 ticks MES / 240 MNQ; exits 15:55 | 11:30
 2 3-DAY STREAK  3 consecutive RTH closes down (up) -> long (short) at 09:31; stop 1 %; exits 15:55 | 12:00
 3 BIG GAP GO    open gap vs prior RTH close > 0.6 % -> WITH the gap at 09:31; stop = prior close; exits 15:55 | 12:00
 4 MONDAY REV.   Monday: prior Friday RTH return (open->close) beyond +/-0.5 % -> against it at 09:31; stop 1 %; exits 15:55 | 12:00
 5 POST WIDE DAY yesterday's RTH range > 1.8 x its 20-day mean -> against yesterday's open->close direction at 09:31; stop 1 %;
                 exits 15:55 | 12:00"""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
from batch3 import COST, END, SC, sim  # shared engine: costs, session end bar, bar-by-bar trade simulation
STOP = {"MES": 80, "MNQ": 240}
B = {i: pickle.load(open(SC + rf"\bars1m_{i}.pkl", "rb")) for i in ("MES", "MNQ")}
rows = []
for inst, oth in (("MES", "MNQ"), ("MNQ", "MES")):
    A = B[inst]; days = [d for d in sorted(A) if len(A[d]["c"]) >= 390]; hist = []
    for idx, D in enumerate(days):
        a = A[D]; o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); cost = COST[inst]; Dt = pd.Timestamp(D)
        def add(n, x1, x2):
            if x1 is not None and x2 is not None: rows.append(dict(inst=inst, date=Dt, strat=n, e1=x1, e2=x2))
        e = o[1]; one = 0.01 * e
        # 1 lead-lag
        b = B[oth].get(D)
        if b is not None and len(b["c"]) >= 390:
            r = (c[29] / o[0] - 1) - (b["c"][29] / b["o"][0] - 1)
            if abs(r) >= 0.0025:
                d = -int(np.sign(r)); e3 = o[30]; st = e3 - d * STOP[inst]
                add("LEAD-LAG", sim(o, h, l, c, 30, d, st, None, END, cost), sim(o, h, l, c, 30, d, st, None, 119, cost))
        if len(hist) >= 20:
            cl = [x["c"] for x in hist]
            # 2 streak
            if cl[-1] < cl[-2] < cl[-3] < cl[-4] or cl[-1] > cl[-2] > cl[-3] > cl[-4]:
                d = 1 if cl[-1] < cl[-2] else -1; st = e - d * one
                add("3-DAY STREAK", sim(o, h, l, c, 1, d, st, None, END, cost), sim(o, h, l, c, 1, d, st, None, 149, cost))
            # 3 big gap go
            pc = cl[-1]; g = o[0] - pc
            if abs(g) > 0.006 * pc:
                d = int(np.sign(g))
                add("BIG GAP GO", sim(o, h, l, c, 1, d, pc, None, END, cost), sim(o, h, l, c, 1, d, pc, None, 149, cost))
            # 4 monday reversal
            if Dt.weekday() == 0 and pd.Timestamp(hist[-1]["D"]).weekday() == 4:
                fr = hist[-1]["c"] / hist[-1]["o"] - 1
                if abs(fr) > 0.005:
                    d = -int(np.sign(fr)); st = e - d * one
                    add("MONDAY REV.", sim(o, h, l, c, 1, d, st, None, END, cost), sim(o, h, l, c, 1, d, st, None, 149, cost))
            # 5 post wide day
            rg = [x["r"] for x in hist]
            if rg[-1] > 1.8 * np.mean(rg[-21:-1]) and hist[-1]["c"] != hist[-1]["o"]:
                d = -int(np.sign(hist[-1]["c"] - hist[-1]["o"])); st = e - d * one
                add("POST WIDE DAY", sim(o, h, l, c, 1, d, st, None, END, cost), sim(o, h, l, c, 1, d, st, None, 149, cost))
        hist.append(dict(D=D, o=o[0], c=c[-1], r=h.max() - l.min()))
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
