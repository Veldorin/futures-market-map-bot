"""fvg_cont.py - 2026-11-17: the 'continuation model' from PB Blake Trades (YouTube 116-BNSWL6M) made mechanical.
PRE-REGISTERED (written before any result). Data: MES + MNQ 1m RTH bars 2022-06..2026-09 (bars1m_*.pkl), 5m bars built from 09:30.
FVG on 5m bars (a, b, c = three consecutive bars): bullish if low(c) > high(a): zone [high(a), low(c)]; bearish mirror.
Formation: bar c closes between 09:45 and 11:30 ET. Only the FIRST FVG of the day in the allowed direction is used.
Entry: limit at the zone edge nearest price (bull: low(c), bear: high(c)), filled when a later 1m bar trades THROUGH it by >= 1 tick,
within 60 minutes after c closes, else no trade. If the fill bar also reaches the stop, it is a full loss (conservative).
Direction filter (2 variants):  T20 = only with the 20-day trend (previous RTH close vs mean of the last 20 RTH closes)  |  ANY = both.
Stop (2 variants):  GAP = 1 tick beyond the far edge of the zone  |  DISP = 1 tick beyond the middle (displacement) bar b.
Min stop 8 ticks (else skipped). Target 2R, else flat 15:55. Costs MES 1.8 / MNQ 3 ticks.
The variant (4 = 2 x 2) is chosen per instrument by the highest 2022-24 mean R. PASS = chosen variant mean R > 0 in 2022-24 AND
2025-26, and 2025-26 t >= 2. All 4 variants are printed (so the multiple-choice is visible)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd

SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; END = 384


def run(o, h, l, c, d, entry, stop, k0, cost):
    risk = abs(entry - stop)
    if risk < 8:
        return None
    tgt = entry + d * 2 * risk
    fill = None
    for j in range(k0, min(k0 + 60, END)):
        if (l[j] < entry) if d > 0 else (h[j] > entry):
            fill = j; break
    if fill is None:
        return None
    for j in range(fill, END + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop):
            return (-risk - cost) / risk
        if j > fill and ((h[j] >= tgt) if d > 0 else (l[j] <= tgt)):
            return (2 * risk - cost) / risk
    return (d * (c[END] - entry) - cost) / risk


rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); closes = []
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390:
            continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
        trend = int(np.sign(closes[-1] - np.mean(closes[-20:]))) if len(closes) >= 20 else 0
        closes.append(c[-1])
        n5 = 78; H5 = [h[i * 5:i * 5 + 5].max() for i in range(n5)]; L5 = [l[i * 5:i * 5 + 5].min() for i in range(n5)]
        first = {}
        for ci in range(2, n5):
            end_min = (ci + 1) * 5                                   # minutes after 09:30 when bar c closes
            if end_min < 15 or end_min > 120:
                continue
            ai, bi = ci - 2, ci - 1
            for d in (1, -1):
                if d in first:
                    continue
                if d > 0 and L5[ci] > H5[ai]:
                    first[d] = (end_min, L5[ci], H5[ai] - 1, L5[bi] - 1)
                if d < 0 and H5[ci] < L5[ai]:
                    first[d] = (end_min, H5[ci], L5[ai] + 1, H5[bi] + 1)
        for d, (k0, entry, st_gap, st_disp) in first.items():
            for tf in ("T20", "ANY"):
                if tf == "T20" and d != trend:
                    continue
                for sv, st in (("GAP", st_gap), ("DISP", st_disp)):
                    r = run(o, h, l, c, d, entry, st, k0, COST[inst])
                    if r is not None:
                        rows.append(dict(inst=inst, date=pd.Timestamp(D), var=f"{tf}/{sv}", d=d, R=r))
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]
X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for inst, g in X.groupby("inst"):
    print(inst)
    best, bv = None, -9
    for v, gg in g.groupby("var"):
        a_, b_ = gg[gg.per == "2022-24"].R, gg[gg.per == "2025-26"].R
        yrs = gg.groupby(gg.date.dt.year).R.mean().round(2).to_dict()
        print(f"  {v:9s} 2022-24 n {len(a_):4d} R {a_.mean():+.3f} (t {t(a_):+.2f}) | 2025-26 n {len(b_):4d} R {b_.mean():+.3f} (t {t(b_):+.2f}) | {yrs}")
        if a_.mean() > bv:
            best, bv = v, a_.mean()
    gg = g[g["var"] == best]; a_, b_ = gg[gg.per == "2022-24"].R, gg[gg.per == "2025-26"].R
    ok = a_.mean() > 0 and b_.mean() > 0 and t(b_) >= 2
    print(f"  -> választott: {best} | ÁTMENT: {ok}")
