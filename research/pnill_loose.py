"""pnill.py - 2026-11-24, YouTube kJyooWDFXyk (Patrick Nill "P/B" ranges). His exact range rules are NOT public, so this is a
PRE-REGISTERED mechanical version (written before any result), intraday RTH 15m bars from 1m data, batch1/3 engine and verdict
(entry at the open of the next 1m bar, stop before target, costs MES 1.8 / MNQ 3 ticks, two exits, pick on 2022-24, BH over all tests).
Range at 15m bar b: bars b-8..b-1 (2 h); size = high - low >= 8 ticks; impulse = bars b-12..b-9 moved >= 1.5 x size in one direction
(P = up impulse, B = down); valid if >= 3 bars touch the top 15 % of the range AND >= 3 touch the bottom 15 %. First qualifying signal per
day per type, signals 11:30-15:00 ET.
 1 FAKE BREAK LONG  15m bar b closes below the range low, bar b+1 closes back inside -> long at the next 1m open; stop = lowest low of
                    b, b+1 - 1 tick; exits: range high | hold to 15:55            (his favourite)
 2 FAKE BREAK SHORT mirror (fake break above the range)
 3 BREAKOUT CONF.   bar b closes outside the range; within the next 3 bars price tests the edge (low <= range high for a long) and a later
                    bar closes beyond the breakout bar's extreme -> with it; stop = opposite side of the range... capped at range mid;
                    exits: 3R | 15:55"""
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
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); cost = COST[inst]
        k = 26; O = o[::15][:k]; Cc = c[14::15][:k]; Hh = np.array([h[i * 15:i * 15 + 15].max() for i in range(k)]); Ll = np.array([l[i * 15:i * 15 + 15].min() for i in range(k)])
        done = set()
        def add(n, x1, x2):
            if x1 is not None and x2 is not None: rows.append(dict(inst=inst, date=pd.Timestamp(D), strat=n, e1=x1, e2=x2)); done.add(n)
        for b in range(12, 22):                                  # bar 8 = 11:30 ET ... bar 21 = 14:45
            Rh, Rl = Hh[b - 8:b].max(), Ll[b - 8:b].min(); sz = Rh - Rl
            if sz < 8: continue
            imp = Cc[b - 9] - O[b - 12]
            if abs(imp) < 1.0 * sz: continue
            top = (Hh[b - 8:b] >= Rh - 0.15 * sz).sum(); bot = (Ll[b - 8:b] <= Rl + 0.15 * sz).sum()
            if top < 2 or bot < 2: continue
            # 1/2 fake breaks
            for nm, d in (("FAKE BREAK LONG", 1), ("FAKE BREAK SHORT", -1)):
                if nm in done or b + 1 >= k: continue
                out = Cc[b] < Rl if d > 0 else Cc[b] > Rh
                back = Rl <= Cc[b + 1] <= Rh
                if out and back:
                    i = (b + 2) * 15; e = o[i] if i < len(o) else None
                    if e is None: continue
                    st = (min(Ll[b], Ll[b + 1]) - 1) if d > 0 else (max(Hh[b], Hh[b + 1]) + 1); tgt = Rh if d > 0 else Rl
                    add(nm, sim(o, h, l, c, i, d, st, tgt, END, cost), sim(o, h, l, c, i, d, st, None, END, cost))
            # 3 breakout with confirmation
            if "BREAKOUT CONF." not in done and (Cc[b] > Rh or Cc[b] < Rl):
                d = 1 if Cc[b] > Rh else -1; ext = Hh[b] if d > 0 else Ll[b]; tested = False
                for j in range(b + 1, min(b + 4, k)):
                    if (Ll[j] <= Rh) if d > 0 else (Hh[j] >= Rl): tested = True
                    if tested and ((Cc[j] > ext) if d > 0 else (Cc[j] < ext)):
                        i = (j + 1) * 15
                        if i >= 380: break
                        e = o[i]; st = (Rl + Rh) / 2; R = abs(e - st)
                        add("BREAKOUT CONF.", sim(o, h, l, c, i, d, st, e + d * 3 * R, END, cost), sim(o, h, l, c, i, d, st, None, END, cost))
                        break
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2))); res = []
for (inst, s), g in X.groupby(["inst", "strat"]):
    col = "e1" if g[g.ins].e1.mean() >= g[g.ins].e2.mean() else "e2"; ho = g[~g.ins][col]
    t = ho.mean() / (ho.std(ddof=1) / math.sqrt(len(ho))) if len(ho) > 2 else float("nan"); yrs = g.groupby(g.date.dt.year)[col].mean()
    res.append(dict(inst=inst, strat=s, exit=col, n=len(g), R_2224=g[g.ins][col].mean(), R_2526=ho.mean(), t=t, p=1 - cdf(t), pos_years=f"{(yrs > 0).sum()}/{len(yrs)}"))
Rr = pd.DataFrame(res).sort_values("p").reset_index(drop=True); m = len(Rr)
kk = max([i for i in range(m) if Rr.p[i] <= 0.05 * (i + 1) / m], default=-1); Rr["BH"] = [i <= kk for i in range(m)]
Rr["ÁTMENT"] = Rr.BH & (Rr.R_2224 > 0)
pd.set_option("display.width", 250); print(Rr.round(3).to_string(index=False))

