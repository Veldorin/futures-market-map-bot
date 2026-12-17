"""daily_sweep.py - 2026-11-19: 'the daily sweep' (Max Options Trading short quoting Kyle, YouTube lbHiMnlBo4M) made mechanical.
PRE-REGISTERED before results. MES + MNQ 1m RTH bars 2022-06..2026-09, 5m bars from 09:30.
Bias (2 variants): HHHL = yesterday's RTH high > the day before's AND yesterday's low > the day before's -> long only (mirror short);
                   T20 = previous close vs mean of the last 20 closes.
Fakeout (2 variants): OR = after 09:45 price trades beyond the 09:30-09:45 range AGAINST the bias (long bias: below the OR low);
                      PD = price trades beyond yesterday's RTH extreme against the bias (long bias: below yesterday's low).
Fakeout must happen 09:45-11:30. Then the first 5m FVG in the bias direction that forms after the fakeout (bull: low(c) > high(a)) and
before 12:00; limit entry at the FVG edge (bull: low(c)) within 60 min of the FVG; stop = fakeout extreme -/+ 1 tick; target =
yesterday's high (long) / low (short); skipped if the target is not at least 1R away or the stop < 8 ticks; else flat 15:55.
Costs MES 1.8 / MNQ 3 ticks. Variant chosen per instrument on the 2022-24 mean R; PASS = > 0 in both periods and 2025-26 t >= 2."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle, numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; END = 384
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); days = [D for D in sorted(A) if len(A[D]["c"]) >= 390]
    hist = []
    for D in days:
        a = A[D]; o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
        if len(hist) >= 20:
            (h1, l1, c1), (h2, l2, _) = hist[-1], hist[-2]
            bias = {"HHHL": 1 if (h1 > h2 and l1 > l2) else -1 if (h1 < h2 and l1 < l2) else 0,
                    "T20": int(np.sign(c1 - np.mean([x[2] for x in hist[-20:]])))}
            ORH, ORL = h[:15].max(), l[:15].min()
            H5 = np.array([h[i * 5:i * 5 + 5].max() for i in range(78)]); L5 = np.array([l[i * 5:i * 5 + 5].min() for i in range(78)])
            for bv, d in bias.items():
                if d == 0: continue
                tgt = h1 if d > 0 else l1
                for fv, lvl in (("OR", ORL if d > 0 else ORH), ("PD", l1 if d > 0 else h1)):
                    k = next((i for i in range(15, 120) if (l[i] < lvl if d > 0 else h[i] > lvl)), None)
                    if k is None: continue
                    ext = l[k:].copy()
                    fvg = None
                    for ci in range((k // 5) + 2, 30):
                        ai = ci - 2
                        sweep = l[k:(ci + 1) * 5].min() if d > 0 else h[k:(ci + 1) * 5].max()
                        if d > 0 and L5[ci] > H5[ai]: fvg = (ci, L5[ci], sweep - 1); break
                        if d < 0 and H5[ci] < L5[ai]: fvg = (ci, H5[ci], sweep + 1); break
                    if fvg is None: continue
                    ci, entry, stop = fvg; risk = abs(entry - stop)
                    if risk < 8 or d * (tgt - entry) < risk: continue
                    k0 = (ci + 1) * 5; fill = next((j for j in range(k0, min(k0 + 60, END)) if (l[j] < entry if d > 0 else h[j] > entry)), None)
                    if fill is None: continue
                    R = None
                    for j in range(fill, END + 1):
                        if (l[j] <= stop) if d > 0 else (h[j] >= stop): R = (-risk - COST[inst]) / risk; break
                        if j > fill and ((h[j] >= tgt) if d > 0 else (l[j] <= tgt)): R = (abs(tgt - entry) - COST[inst]) / risk; break
                    if R is None: R = (d * (c[END] - entry) - COST[inst]) / risk
                    rows.append(dict(inst=inst, date=pd.Timestamp(D), var=f"{bv}/{fv}", R=R))
        hist.append((h.max(), l.min(), c[389]))
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for inst, g in X.groupby("inst"):
    print(inst); best, bv = None, -9
    for v, gg in g.groupby("var"):
        a_, b_ = gg[gg.per == "2022-24"].R, gg[gg.per == "2025-26"].R
        print(f"  {v:8s} 2022-24 n {len(a_):3d} {a_.mean():+.3f}R (t {t(a_):+.2f}) | 2025-26 n {len(b_):3d} {b_.mean():+.3f}R (t {t(b_):+.2f})")
        if a_.mean() > bv: best, bv = v, a_.mean()
    gg = g[g["var"] == best]; a_, b_ = gg[gg.per == "2022-24"].R, gg[gg.per == "2025-26"].R
    print(f"  -> {best}: PASS {a_.mean() > 0 and b_.mean() > 0 and t(b_) >= 2}")
