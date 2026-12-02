"""level_exits.py - the owner 2026-11-27: "aren't there levels like the 17's where we could close or take partials?". PRE-REGISTERED:
Levels known before the open (from RTH 1m bars): YH, YL, Y close, YVAH, YVAL, YPOC (prior day 70 % value area), PWH, PWL (prior week).
'Next level' = the nearest of these in the trade direction that is >= 0.5R beyond the entry. Exits (stop/entry unchanged):
 LIVE | LVL1 full exit at the next level | LVL1-HALF half at the next level, rest LIVE | LVL1-HALF-BE half at the next level, then the
 rest's stop to break-even | LVL2-HALF half at the 2nd level in the direction, rest LIVE.
For WILLIAMS MES/MNQ (live exit 15:55) and ORB MES (live 4R + X4 + 15:55). Pick on 2022-24, check 2025-26 vs LIVE (paired t)."""
import math, pickle
import numpy as np, pandas as pd
SC = r"DATA_DIR"
exec(open(r"DATA_DIR",
          encoding="utf-8").read().split("def run(")[0].split('RULES = [')[0])
exec("def entry" + open(r"DATA_DIR",
                        encoding="utf-8").read().split("def entry")[1].split("def run(")[0])


def va(h, l, v):
    lo, hi = int(l.min()), int(h.max()); prof = np.zeros(hi - lo + 1)
    for a, b, w in zip(h, l, v): prof[int(b) - lo:int(a) - lo + 1] += w / (a - b + 1)
    p = int(prof.argmax()); i = j = p; tot = prof[p]
    while tot < 0.7 * prof.sum():
        up = prof[j + 1] if j + 1 < len(prof) else -1; dn = prof[i - 1] if i > 0 else -1
        if up >= dn: j += 1; tot += up
        else: i -= 1; tot += dn
    return lo + j, lo + i, lo + p


def sim(h, l, c, j0, last, d, e, st, tm, x4, lv, rule, cost):
    risk = abs(e - st); stop = st; half = None; tgt = e + d * tm * risk if tm else None
    ahead = sorted([x for x in lv if d * (x - e) >= 0.5 * risk], key=lambda x: d * (x - e))
    L1 = ahead[0] if ahead else None; L2 = ahead[1] if len(ahead) > 1 else None
    lvl = L2 if rule == "LVL2-HALF" else L1
    fin = lambda r: ((0.5 * half + 0.5 * r) if half is not None else r) - cost / risk
    for k in range(j0, last + 1):
        if (l[k] <= stop) if d > 0 else (h[k] >= stop): return fin(d * (stop - e) / risk)
        if tgt is not None and ((h[k] >= tgt) if d > 0 else (l[k] <= tgt)): return fin(tm)
        if rule != "LIVE" and lvl is not None and half is None and ((h[k] >= lvl) if d > 0 else (l[k] <= lvl)):
            if rule == "LVL1": return d * (lvl - e) / risk - cost / risk
            half = d * (lvl - e) / risk
            if rule == "LVL1-HALF-BE": stop = e
        if x4 and k == j0 + 14 and d * (c[k] - e) < 0: return fin(d * (c[k] - e) / risk)
    return fin(d * (c[last] - e) / risk)


RULES = ["LIVE", "LVL1", "LVL1-HALF", "LVL1-HALF-BE", "LVL2-HALF"]
rows = []
for inst, cost in (("MES", 1.8), ("MNQ", 3.0)):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); days = [d for d in sorted(A) if len(A[d]["c"]) >= 390]; hist = []
    for D in days:
        a = A[D]; o, h, l, c, v = (np.asarray(a[x], float) for x in ("o", "h", "l", "c", "v"))
        if len(hist) >= 5 and "2022-06-01" <= str(D) <= "2026-09-30":
            y = hist[-1]; wk = hist[-5:]
            lv = [y["h"], y["l"], y["c"], *y["va"], max(x["h"] for x in wk), min(x["l"] for x in wk)]
            # WILLIAMS
            rg = y["h"] - y["l"]; up, dn = o[0] + 0.5 * rg, o[0] - 0.5 * rg
            for k in range(1, 271):
                if h[k] >= up or l[k] <= dn:
                    d = 1 if h[k] >= up else -1; e = (max(up, o[k]) + 1) if d > 0 else (min(dn, o[k]) - 1); st = o[0]
                    if d * (e - st) >= 4:
                        for r in RULES: rows.append(dict(s=f"WILLIAMS {inst}", date=pd.Timestamp(D), rule=r, R=sim(h, l, c, k + 1, 384, d, e, st, None, False, lv, r, cost)))
                    break
            if inst == "MES":
                en = entry(a)
                if en:
                    e_i, d, e, opp = en
                    for r in RULES: rows.append(dict(s="ORB MES", date=pd.Timestamp(D), rule=r, R=sim(h, l, c, e_i, 384, d, e, opp, 4, True, lv, r, cost)))
        hist.append(dict(h=h.max(), l=l.min(), c=c[-1], va=va(h, l, v)))
X = pd.DataFrame(rows)
for s, g in X.groupby("s"):
    P = g.pivot_table(index="date", columns="rule", values="R"); I, H = P[P.index < "2025-01-01"], P[P.index >= "2025-01-01"]
    tab = pd.DataFrame({"2022-24": I[RULES].mean(), "2025-26": H[RULES].mean()}).round(3)
    for r in RULES[1:]:
        dd = H[r] - H.LIVE; tab.loc[r, "t_vs_élő"] = round(dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd))), 2)
    print(f"\n{s} (n {len(P)})"); print(tab.to_string())
