"""orb_stop.py - the ORB stop (inherited: other OR side) vs alternatives. PRE-REGISTERED. Engine = orb_mnq.py trade() on MES 1m bars
(entry rebuilt; sanity there: +0.16/+0.04 vs tick +0.25/+0.16, so compare variants relative to each other on the SAME engine).
Stop variants: OPP = other OR side (live) | MID = OR midpoint | EDGE = broken OR edge -/+ 25% of the OR range.
Target 4R of each variant's own risk, X4 rule (15 min, negative -> out), 15:55. Choose on 2022-24; ADOPT only if better than OPP in both
periods and the paired 2025-26 difference has t >= 2. Results in R of each variant AND in $ per $1 of the live (OPP) risk, so a tighter
stop that just trades bigger is visible."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST, END = 1.8, 384


def trade(a, var):
    o, h, l, c, dl = (np.asarray(a[x], float) for x in ("o", "h", "l", "c", "d"))
    H, L = h[:15].max(), l[:15].min(); d = None
    for j in range(3, 76):
        cl = c[j * 5 + 4]
        if cl > H or cl < L:
            d = 1 if cl > H else -1; start = j * 5 + 5; break
    if d is None: return None
    edge, opp = (H, L) if d > 0 else (L, H)
    r = next((i for i in range(start, END) if (l[i] <= edge if d > 0 else h[i] >= edge)), None)
    if r is None: return None
    e_i = None
    for i in range(r, END):
        if (l[i] <= opp if d > 0 else h[i] >= opp): return None
        if (l[i] <= edge if d > 0 else h[i] >= edge) and d * (c[i] - edge) > 0 and d * dl[i] > 0:
            e_i = i + 1; break
    if e_i is None or e_i >= END: return None
    e = o[e_i]
    stop = {"OPP": opp, "MID": (H + L) / 2, "EDGE": edge - d * 0.25 * (H - L)}[var]
    risk = abs(e - stop); live_risk = abs(e - opp)
    if risk < 8 or d * (e - stop) <= 0: return None
    tgt = e + d * 4 * risk
    for j in range(e_i, END + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop): R = (-risk - COST) / risk; break
        if (h[j] >= tgt) if d > 0 else (l[j] <= tgt): R = (4 * risk - COST) / risk; break
        if j == e_i + 14 and d * (c[j] - e) < 0: R = (d * (c[j] - e) - COST) / risk; break
    else:
        R = (d * (c[END] - e) - COST) / risk
    return R, R * 1.0                                               # same $ risk per trade -> R is the $ outcome per $ risked


A = pickle.load(open(SC + r"\bars1m_MES.pkl", "rb")); rows = []
for D in sorted(A):
    if len(A[D]["c"]) < 390: continue
    rr = {v: trade(A[D], v) for v in ("OPP", "MID", "EDGE")}
    if all(x is not None for x in rr.values()):
        rows.append(dict(date=pd.Timestamp(D), **{v: x[0] for v, x in rr.items()}))
Y = pd.DataFrame(rows); Y = Y[(Y.date >= "2022-06-01") & (Y.date <= "2026-09-30")]; ins = Y.date < "2025-01-01"
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")
for v in ("OPP", "MID", "EDGE"):
    dd = Y[~ins][v] - Y[~ins].OPP
    print(f"{v:4s} 2022-24 {Y[ins][v].mean():+.3f}R | 2025-26 {Y[~ins][v].mean():+.3f}R | diff vs OPP 25-26 {dd.mean():+.3f} (t {t(dd):+.2f}) | n {len(Y)}")
best = max(("OPP", "MID", "EDGE"), key=lambda v: Y[ins][v].mean())
dd = Y[~ins][best] - Y[~ins].OPP
print("-> választott:", best, "| ÁTMENT:", best != "OPP" and Y[ins][best].mean() > Y[ins].OPP.mean() and dd.mean() > 0 and t(dd) >= 2)
