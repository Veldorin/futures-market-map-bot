"""wil_exits.py - 2026-11-27: better stop / exit for Williams. PRE-REGISTERED grid, live entry rule unchanged:
up/dn = today's 09:30 open +/- 0.5 x previous RTH range, first touch 09:31-14:00 ET -> with it, fill at the level +/- 1 tick.
Stops: S0 today's open (LIVE) | S1 entry -/+ 0.25 x prev range | S2 entry -/+ 0.5 x prev range | S3 half way between entry and the open.
Exits: X0 15:55 (LIVE) | X1 target 1R | X2 target 2R | X3 stop to break-even after +1R, else 15:55 | X4 trailing stop at the initial
stop distance from the best price. R = net / that variant's own initial risk (fixed-$ sizing makes R comparable). Costs MES 1.8 / MNQ 3 ticks.
SELECTION on 2022-24 per instrument (highest mean R). PASS only if the chosen variant beats the LIVE S0/X0 in 2025-26 too, with paired
t >= 2 on the same days (otherwise keep the live rule)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}


def run(h, l, c, j, d, e, st, ex, cost):
    risk = abs(e - st)
    if risk < 4: return None
    stop = st; best = e; tgt = {1: e + d * risk, 2: e + d * 2 * risk}.get(ex)
    for k in range(j, 385):
        hi, lo = h[k], l[k]
        if (lo <= stop) if d > 0 else (hi >= stop): return (d * (stop - e) - cost) / risk
        if tgt is not None and ((hi >= tgt) if d > 0 else (lo <= tgt)): return (abs(tgt - e) - cost) / risk
        best = max(best, hi) if d > 0 else min(best, lo)
        if ex == 3 and d * (best - e) >= risk: stop = e if d > 0 and stop < e or d < 0 and stop > e else stop
        if ex == 4: stop = max(stop, best - risk) if d > 0 else min(stop, best + risk)
    return (d * (c[384] - e) - cost) / risk


rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); prev = None
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390: prev = None; continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
        if prev is not None:
            rg = prev; up, dn = o[0] + 0.5 * rg, o[0] - 0.5 * rg
            for k in range(1, 271):
                if h[k] >= up or l[k] <= dn:
                    d = 1 if h[k] >= up else -1; lvl = up if d > 0 else dn; e = max(lvl, o[k]) + 1 if d > 0 else min(lvl, o[k]) - 1
                    stops = {0: o[0], 1: e - d * 0.25 * rg, 2: e - d * 0.5 * rg, 3: (e + o[0]) / 2}
                    for s, st in stops.items():
                        if d * (e - st) <= 0: continue
                        for x in range(5):
                            r = run(h, l, c, k + 1, d, e, st, x, COST[inst])     # entry bar itself not used for exits (conservative)
                            if r is not None: rows.append(dict(inst=inst, date=pd.Timestamp(D), v=f"S{s}X{x}", R=r))
                    break
        prev = h.max() - l.min()
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
for inst in ("MES", "MNQ"):
    Y = X[X.inst == inst]; T = Y.pivot_table(index="date", columns="v", values="R")
    I, H = T[T.index < "2025-01-01"], T[T.index >= "2025-01-01"]
    tab = pd.DataFrame({"2022-24": I.mean(), "2025-26": H.mean()}).sort_values("2022-24", ascending=False)
    print(f"\n{inst} (élő = S0X0: 2022-24 {I['S0X0'].mean():+.3f}, 2025-26 {H['S0X0'].mean():+.3f}) — top 6 a 2022-24-en:")
    print(tab.head(6).round(3).to_string())
    best = tab.index[0]
    if best != "S0X0":
        dd = (H[best] - H["S0X0"]).dropna(); t = dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd)))
        print(f"  választott {best}: 2025-26 különbség az élőhöz {dd.mean():+.3f} R (páros t {t:+.2f}) => {'ÁTMENT' if dd.mean() > 0 and t >= 2 else 'MARAD AZ ÉLŐ'}")
