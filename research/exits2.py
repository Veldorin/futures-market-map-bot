"""exits2.py - 2026-11-27: trades often reach a good open profit and give it back - check every time / level exit.
PRE-REGISTERED exit grid for WILLIAMS (entry + stop unchanged: today's open) on MES and MNQ, 1m RTH bars, costs MES 1.8 / MNQ 3 ticks.
Exits:  LIVE 15:55 | time 11:00 / 12:00 / 13:00 / 14:00 | break-even after +0.5R / +1R / +1.5R | lock +0.5R after +1R |
        trail 1R after +1R | trail 0.5R after +1R | half off at +1R (rest live) | half off at +2R | VWAP: exit on a 1m close back
        through the session VWAP | prior-day extreme: target = yesterday's RTH high (long) / low (short), else 15:55.
Also measured: share of trades that reached +1R and then closed <= 0 under the LIVE rule ('give-back').
SELECTION on 2022-24 (mean R), CHECK on 2025-26: a new exit replaces LIVE only if it is better in 2025-26 too with paired t >= 2."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}
T = {"11:00": 90, "12:00": 150, "13:00": 210, "14:00": 270}


def path_exit(o, h, l, c, vw, j, d, e, st, rule, cost, pdx):
    risk = abs(e - st); stop = st; best = e; half = None; last = 384
    if rule in T: last = T[rule] - 1
    for k in range(j, last + 1):
        if (l[k] <= stop) if d > 0 else (h[k] >= stop):
            r = d * (stop - e) / risk
            return ((0.5 * half + 0.5 * r) if half is not None else r) - cost / risk
        best = max(best, h[k]) if d > 0 else min(best, l[k]); mfe = d * (best - e) / risk
        if rule.startswith("BE") and mfe >= float(rule[2:]): stop = e if (stop < e if d > 0 else stop > e) else stop
        if rule == "LOCK" and mfe >= 1: stop = max(stop, e + 0.5 * risk) if d > 0 else min(stop, e - 0.5 * risk)
        if rule.startswith("TRAIL") and mfe >= 1:
            dist = float(rule[5:]) * risk; stop = max(stop, best - dist) if d > 0 else min(stop, best + dist)
        if rule.startswith("HALF") and half is None and mfe >= float(rule[4:]): half = float(rule[4:])
        if rule == "PDX" and pdx is not None and ((h[k] >= pdx) if d > 0 else (l[k] <= pdx)) and d * (pdx - e) > 0:
            return d * (pdx - e) / risk - cost / risk
        if rule == "VWAP" and k > j and ((c[k] < vw[k]) if d > 0 else (c[k] > vw[k])):
            return d * (c[k] - e) / risk - cost / risk
    r = d * (c[last] - e) / risk
    return ((0.5 * half + 0.5 * r) if half is not None else r) - cost / risk


RULES = ["LIVE", "11:00", "12:00", "13:00", "14:00", "BE0.5", "BE1", "BE1.5", "LOCK", "TRAIL1", "TRAIL0.5", "HALF1", "HALF2", "VWAP", "PDX"]
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); prev = None
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390: prev = None; continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); v = np.asarray(a["v"], float)
        tp = (h + l + c) / 3; vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        if prev is not None:
            rg = prev["h"] - prev["l"]; up, dn = o[0] + 0.5 * rg, o[0] - 0.5 * rg
            for k in range(1, 271):
                if h[k] >= up or l[k] <= dn:
                    d = 1 if h[k] >= up else -1; lvl = up if d > 0 else dn
                    e = max(lvl, o[k]) + 1 if d > 0 else min(lvl, o[k]) - 1; st = o[0]
                    if d * (e - st) < 4: break
                    pdx = prev["h"] if d > 0 else prev["l"]
                    for rule in RULES:
                        if rule in T and T[rule] <= k + 1: continue
                        r = path_exit(o, h, l, c, vw, k + 1, d, e, st, "X" if rule == "LIVE" else rule, COST[inst], pdx)
                        rows.append(dict(inst=inst, date=pd.Timestamp(D), rule=rule, R=r))
                    seg_h, seg_l = h[k + 1:385], l[k + 1:385]
                    mfe = (seg_h.max() - e) / abs(e - st) if d > 0 else (e - seg_l.min()) / abs(e - st)
                    rows.append(dict(inst=inst, date=pd.Timestamp(D), rule="_MFE", R=mfe))
                    break
        prev = dict(h=h.max(), l=l.min())
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]
for inst in ("MES", "MNQ"):
    P = X[X.inst == inst].pivot_table(index="date", columns="rule", values="R")
    I, H = P[P.index < "2025-01-01"], P[P.index >= "2025-01-01"]
    gb = ((P["_MFE"] >= 1) & (P["LIVE"] <= 0)).mean(); r1 = (P["_MFE"] >= 1).mean()
    print(f"\nWILLIAMS {inst}: n {len(P)} | +1R-t elérte {r1:.0%}, ebből nullára/mínuszba visszament (élő szabállyal) {gb / r1:.0%} | átlagos MFE {P['_MFE'].mean():.2f} R")
    tab = pd.DataFrame({"2022-24": I[RULES].mean(), "2025-26": H[RULES].mean()}).round(3)
    for rr in RULES:
        dd = (H[rr] - H["LIVE"]).dropna(); t = dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd))) if rr != "LIVE" and dd.std() > 0 else float("nan")
        tab.loc[rr, "t_vs_élő_2526"] = round(t, 2)
    print(tab.sort_values("2022-24", ascending=False).to_string())
