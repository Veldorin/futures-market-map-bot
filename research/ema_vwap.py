"""ema_vwap.py - 2026-11-21: LuxAlgo video (dPfo7ihwbvo) 'EMA 9 x VWAP on 3 minutes'. PRE-REGISTERED before results.
MES + MNQ 1m RTH bars -> 3m bars from 09:30. EMA(9) of the 3m close; VWAP anchored at 09:30 with OHLC4 price.
Entry: the 3m bar where EMA9 crosses above (long) / below (short) the VWAP; entry at the next 3m bar's open.
Exit: the first 3m close back on the other side of the EMA9 (long: close < EMA9), at that close; flat 15:55.
Variants: ALL = signals 09:39-15:30 | AM = signals 09:39-11:30 (the 'first two hours'). Result in points per trade after costs
(MES 1.8 / MNQ 3 ticks) and $ per 1 contract. PASS = mean > 0 in 2022-24 AND 2025-26 and 2025-26 t >= 2 (variant chosen on 2022-24)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle, numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; USD = {"MES": 1.25, "MNQ": 0.5}
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb"))
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390: continue
        o, h, l, c, v = (np.asarray(a[x], float) for x in ("o", "h", "l", "c", "v"))
        n = 130; O = o[::3]; C = c[2::3]; H = np.array([h[i:i + 3].max() for i in range(0, 390, 3)]); L = np.array([l[i:i + 3].min() for i in range(0, 390, 3)])
        V = np.array([v[i:i + 3].sum() for i in range(0, 390, 3)]); P = (O + H + L + C) / 4
        vw = np.cumsum(P * V) / np.maximum(np.cumsum(V), 1)
        ema = pd.Series(C).ewm(span=9, adjust=False).mean().to_numpy()
        s = np.sign(ema - vw); pos = 0
        for var, last in (("ALL", 120), ("AM", 40)):
            i = 3
            while i < min(last, n - 2):
                if s[i] != 0 and s[i] != s[i - 1] and s[i - 1] != 0:
                    d = int(s[i]); e = O[i + 1]; x = None
                    for j in range(i + 1, n):
                        if j >= 128 or d * (C[j] - ema[j]) < 0: x = C[j]; break
                    if x is None: x = C[-1]
                    rows.append(dict(inst=inst, date=pd.Timestamp(D), var=var, pts=d * (x - e) - COST[inst]))
                    i = j + 1
                else:
                    i += 1
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for inst, g in X.groupby("inst"):
    print(inst); best, bv = None, -1e9
    for vname, gg in g.groupby("var"):
        a_, b_ = gg[gg.per == "2022-24"].pts, gg[gg.per == "2025-26"].pts
        print(f"  {vname:3s} 2022-24 n {len(a_):5d} {a_.mean() * USD[inst]:+6.2f} $/trade (t {t(a_):+.2f}) | 2025-26 n {len(b_):5d} {b_.mean() * USD[inst]:+6.2f} $/trade (t {t(b_):+.2f}) | win {np.mean(gg.pts > 0):.0%}")
        if a_.mean() > bv: best, bv = vname, a_.mean()
    gg = g[g["var"] == best]; a_, b_ = gg[gg.per == "2022-24"].pts, gg[gg.per == "2025-26"].pts
    print(f"  -> {best}: ÁTMENT {a_.mean() > 0 and b_.mean() > 0 and t(b_) >= 2}")
