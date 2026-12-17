"""orb_exits2.py - same question for ORB MES (entry = live rule as in orb_mnq.py: OR15, 5m close breakout, 1m retest + delta; stop = other
OR side). PRE-REGISTERED exits; all keep the X4 15-minute rule. LIVE = 4R target, else 15:55.
Variants: target 2R / 3R | BE after +1R / +1.5R / +2R (4R target kept) | lock +1R after +2R | trail 1R after +2R | half off at +2R |
time 12:00 / 14:00 | VWAP close-through. Also: give-back share (reached +1R, closed <= 0 under LIVE). Select on 2022-24, check 2025-26."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
END = 384; COST = 1.8
RULES = ["LIVE", "T2", "T3", "BE1", "BE1.5", "BE2", "LOCK", "TRAIL", "HALF2", "12:00", "14:00", "VWAP"]


def entry(a):
    o, h, l, c, dl = (np.asarray(a[x], float) for x in ("o", "h", "l", "c", "d"))
    H, L = h[:15].max(), l[:15].min(); d = None
    for j in range(3, 76):
        cl = c[j * 5 + 4]
        if cl > H or cl < L: d = 1 if cl > H else -1; start = j * 5 + 5; break
    if d is None: return None
    edge, opp = (H, L) if d > 0 else (L, H)
    r = next((i for i in range(start, END) if (l[i] <= edge if d > 0 else h[i] >= edge)), None)
    if r is None: return None
    for i in range(r, END):
        if (l[i] <= opp if d > 0 else h[i] >= opp): return None
        if (l[i] <= edge if d > 0 else h[i] >= edge) and d * (c[i] - edge) > 0 and d * dl[i] > 0:
            e_i = i + 1; e = o[e_i]
            if e_i >= END or abs(e - opp) < 8 or d * (e - opp) <= 0: return None
            return e_i, d, e, opp
    return None


def run(a, e_i, d, e, opp, rule):
    o, h, l, c, v = (np.asarray(a[x], float) for x in ("o", "h", "l", "c", "v"))
    vw = np.cumsum((h + l + c) / 3 * v) / np.maximum(np.cumsum(v), 1)
    risk = abs(e - opp); stop = opp; best = e; half = None
    tm = {"T2": 2, "T3": 3}.get(rule, 4); tgt = e + d * tm * risk
    last = {"12:00": 149, "14:00": 269}.get(rule, END)
    fin = lambda r: ((0.5 * half + 0.5 * r) if half is not None else r) - COST / risk
    for j in range(e_i, last + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop): return fin(d * (stop - e) / risk)
        if (h[j] >= tgt) if d > 0 else (l[j] <= tgt): return fin(tm)
        best = max(best, h[j]) if d > 0 else min(best, l[j]); mfe = d * (best - e) / risk
        if rule.startswith("BE") and mfe >= float(rule[2:]): stop = max(stop, e) if d > 0 else min(stop, e)
        if rule == "LOCK" and mfe >= 2: stop = max(stop, e + risk) if d > 0 else min(stop, e - risk)
        if rule == "TRAIL" and mfe >= 2: stop = max(stop, best - risk) if d > 0 else min(stop, best + risk)
        if rule == "HALF2" and half is None and mfe >= 2: half = 2.0
        if rule == "VWAP" and j > e_i and ((c[j] < vw[j]) if d > 0 else (c[j] > vw[j])): return fin(d * (c[j] - e) / risk)
        if j == e_i + 14 and d * (c[j] - e) < 0: return fin(d * (c[j] - e) / risk)
    return fin(d * (c[last] - e) / risk)


if __name__ == "__main__":
    A = pickle.load(open(SC + r"\bars1m_MES.pkl", "rb")); rows = []
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390 or not ("2022-06-01" <= str(D) <= "2026-09-30"): continue
        en = entry(a)
        if en is None: continue
        e_i, d, e, opp = en; h, l = np.asarray(a["h"], float), np.asarray(a["l"], float)
        mfe = ((h[e_i:END + 1].max() - e) if d > 0 else (e - l[e_i:END + 1].min())) / abs(e - opp)
        row = dict(date=pd.Timestamp(D), _MFE=mfe)
        for rule in RULES: row[rule] = run(a, e_i, d, e, opp, rule)
        rows.append(row)
    P = pd.DataFrame(rows).set_index("date"); I, H = P[P.index < "2025-01-01"], P[P.index >= "2025-01-01"]
    r1 = (P._MFE >= 1).mean(); gb = ((P._MFE >= 1) & (P.LIVE <= 0)).mean()
    print(f"ORB MES: n {len(P)} | +1R-t elérte {r1:.0%}, ebből nullára/mínuszba visszament (élő) {gb / r1:.0%} | +2R-t elérte {(P._MFE >= 2).mean():.0%}")
    tab = pd.DataFrame({"2022-24": I[RULES].mean(), "2025-26": H[RULES].mean()}).round(3)
    for rr in RULES[1:]:
        dd = H[rr] - H.LIVE; tab.loc[rr, "t_vs_élő_2526"] = round(dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd))), 2)
    print(tab.sort_values("2022-24", ascending=False).to_string())
