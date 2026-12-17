"""orb_mnq.py - 2026-11-17: the live ORB (OR15, 5m breakout close, 1m retest + delta, stop = other OR side, 4R target,
X4 = exit after 15 minutes if the trade is negative, else to target/stop/15:55) on MNQ. PRE-REGISTERED, no parameter choice:
the rule is the live MES rule unchanged. Rebuilt from 1m bars with delta (bars1m_*.pkl). Sanity check: the same code on MES must give
a mean R close to the tick-based live list (orb_tick.csv m 4 X4: +0.25 / +0.16). CPI/NFP days are NOT removed (same for both).
PASS (MNQ) = mean R > 0 in 2022-24 AND 2025-26 and 2025-26 t >= 2. Costs MES 1.8 / MNQ 3 ticks."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; END = 384


def trade(a, cost):
    o, h, l, c, dl = (np.asarray(a[x], float) for x in ("o", "h", "l", "c", "d"))
    H, L = h[:15].max(), l[:15].min(); d = None
    for j in range(3, 76):
        cl = c[j * 5 + 4]
        if cl > H or cl < L:
            d = 1 if cl > H else -1; start = j * 5 + 5; break
    if d is None:
        return None
    edge, opp = (H, L) if d > 0 else (L, H)
    r = next((i for i in range(start, END) if (l[i] <= edge if d > 0 else h[i] >= edge)), None)
    if r is None:
        return None
    e_i = None
    for i in range(r, END):
        if (l[i] <= opp if d > 0 else h[i] >= opp):
            return None
        if (l[i] <= edge if d > 0 else h[i] >= edge) and d * (c[i] - edge) > 0 and d * dl[i] > 0:
            e_i = i + 1; break
    if e_i is None or e_i >= END:
        return None
    e = o[e_i]; risk = abs(e - opp)
    if risk < 8 or d * (e - opp) <= 0:
        return None
    tgt = e + d * 4 * risk
    for j in range(e_i, END + 1):
        if (l[j] <= opp) if d > 0 else (h[j] >= opp):
            return (-risk - cost) / risk
        if (h[j] >= tgt) if d > 0 else (l[j] <= tgt):
            return (4 * risk - cost) / risk
        if j == e_i + 14 and d * (c[j] - e) < 0:                 # X4: 15 minutes after entry, still negative -> out
            return (d * (c[j] - e) - cost) / risk
    return (d * (c[END] - e) - cost) / risk


rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb"))
    for D in sorted(A):
        if len(A[D]["c"]) < 390:
            continue
        r = trade(A[D], COST[inst])
        if r is not None:
            rows.append(dict(inst=inst, date=pd.Timestamp(D), R=r))
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]
X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for inst, g in X.groupby("inst"):
    a_, b_ = g[g.per == "2022-24"].R, g[g.per == "2025-26"].R
    print(f"{inst}: 2022-24 n {len(a_)} R {a_.mean():+.3f} (t {t(a_):+.2f}) | 2025-26 n {len(b_)} R {b_.mean():+.3f} (t {t(b_):+.2f}) | "
          f"évek {g.groupby(g.date.dt.year).R.mean().round(2).to_dict()} | ÁTMENT: {a_.mean() > 0 and b_.mean() > 0 and t(b_) >= 2}")
m = X[X.inst == "MES"].set_index("date").R; q = X[X.inst == "MNQ"].set_index("date").R
both = m.index.intersection(q.index); print(f"MES-MNQ ORB napi korreláció (közös napok {len(both)}): {np.corrcoef(m[both], q[both])[0,1]:+.2f}")
