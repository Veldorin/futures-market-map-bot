"""crt.py - 2026-11-25 TikTok @chronoscrt "Candle Range Theory". PRE-REGISTERED mechanical version, RTH only, batch3 engine/costs.
Candles of 30m and 60m (RTH-aligned). CRT long: candle 2 trades below candle 1's low AND closes back inside candle 1's range -> long at the
open of candle 3; stop = candle 2 low - 1 tick; target = candle 1 high (his 'distribution to the opposing end'); flat 15:55. Short mirror.
Variant 'KEY LEVEL': only if candle 1's range contains or is within 0.25 x its range of the prior day's RTH high (shorts) / low (longs).
First signal per day per variant. PASS = both periods > 0 and 2025-26 t >= 2."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
from batch3 import COST, END, SC, sim  # shared engine: costs, session end bar, bar-by-bar trade simulation
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); prev = None
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390: prev = None; continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); cost = COST[inst]
        for m in (30, 60):
            k = 390 // m; O = o[::m][:k]; C_ = np.array([c[i * m + m - 1] for i in range(k)]); H = np.array([h[i * m:(i + 1) * m].max() for i in range(k)]); L = np.array([l[i * m:(i + 1) * m].min() for i in range(k)])
            done = set()
            for i in range(1, k - 1):
                for d in (1, -1):
                    sweep = (L[i] < L[i - 1] and L[i - 1] <= C_[i] <= H[i - 1]) if d > 0 else (H[i] > H[i - 1] and L[i - 1] <= C_[i] <= H[i - 1])
                    if not sweep: continue
                    j = (i + 1) * m; st = (L[i] - 1) if d > 0 else (H[i] + 1); tgt = H[i - 1] if d > 0 else L[i - 1]
                    key = False
                    if prev is not None:
                        lvl = prev["l"] if d > 0 else prev["h"]; r1 = H[i - 1] - L[i - 1]
                        key = (L[i - 1] - 0.25 * r1) <= lvl <= (H[i - 1] + 0.25 * r1)
                    for var, ok in ((f"CRT {m}m", True), (f"CRT {m}m KEY LEVEL", key)):
                        if ok and var not in done:
                            r = sim(o, h, l, c, j, d, st, tgt, END, cost)
                            if r is not None: rows.append(dict(inst=inst, date=pd.Timestamp(D), strat=var, R=r)); done.add(var)
        prev = dict(h=h.max(), l=l.min())
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
for (inst, s), g in X.groupby(["inst", "strat"]):
    a, b = g[g.ins].R, g[~g.ins].R; t = b.mean() / (b.std(ddof=1) / math.sqrt(len(b)))
    print(f"{inst} {s:20s} n {len(a)}/{len(b)} | 2022-24 {a.mean():+.3f} R | 2025-26 {b.mean():+.3f} R (t {t:+.2f}) | nyerő {100 * (g.R > 0).mean():.0f}%")
