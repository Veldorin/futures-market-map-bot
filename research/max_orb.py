"""max_orb.py - 2026-11-15: test three ideas from the Max Options Trading ORB video (YouTube jFwe_MVxqd8).
PRE-REGISTERED (written before any result). Data: MES + MNQ 1m RTH bars 2022-06..2026-09 (bars1m_*.pkl, 390 bars/day).
OR = 09:30-09:45 (bars 0-14), H, L, MID. Entry at the OPEN of the bar after the signal bar; stop checked before target inside a bar.
Costs MES 1.8 / MNQ 3 ticks. R = net ticks / stop ticks (min stop 8 ticks). Exit variant chosen on 2022-24 (higher mean R), judged on
2025-26. PASS = mean R > 0 in 2022-24 AND 2025-26, and 2025-26 t >= 2 (our usual yardstick).

TEST 1  ES/NQ RELATIVE STRENGTH FILTER on the LIVE MES ORB (orb_tick.csv, m = 4, X4 variant, CPI/NFP days removed = the live rule).
        Two pre-set filters (keep the trade only if ...):
          F_NQ  MNQ close of the 09:44 bar is on the trade's side of the MNQ OR mid
          F_BOTH  F_NQ AND the MES 09:44 close is on the trade's side of the MES OR mid
        Filter chosen on 2022-24 (higher kept-mean R). ADOPT only if the removed trades are negative in BOTH periods and the kept
        2025-26 mean R is higher than all-trades 2025-26 mean R.
TEST 2  BREAK BACK INTO THE OR (fade). After 09:45 the first 1m close outside the OR (direction d, latest 12:00); then the first close
        back inside the OR within 60 bars -> trade -d at the next open; stop = extreme since the break +/- 1 tick.
        Exits: A target OR MID | B target the opposite OR side; otherwise flat 15:55.
TEST 3  09:45 AT THE EDGE -> REVERSAL. p = (close of the 09:44 bar - L) / (H - L). p >= 0.8 -> short, p <= 0.2 -> long at the 09:45
        open; stop = OR extreme on the trade's far side +/- 1 tick. Exits: A target OR MID (else 15:55) | B 2R (else 15:55)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd

SC = P.DATA_DIR
ORB = P.join(P.DATA_DIR, "orb_tick.csv")
COST = {"MES": 1.8, "MNQ": 3.0}; END = 384


def sim(o, h, l, c, i, d, stop, tgt, cost):
    if i >= len(c) or i > END:
        return None
    e = o[i]; risk = abs(e - stop)
    if risk < 8 or d * (e - stop) <= 0 or (tgt is not None and d * (tgt - e) <= 0):
        return None
    for j in range(i, END + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop):
            return (-risk - cost) / risk
        if tgt is not None and ((h[j] >= tgt) if d > 0 else (l[j] <= tgt)):
            return (abs(tgt - e) - cost) / risk
    return (d * (c[END] - e) - cost) / risk


def tstat(x):
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")


A = {i: pickle.load(open(SC + rf"\bars1m_{i}.pkl", "rb")) for i in ("MES", "MNQ")}
rows = []
for inst in ("MES", "MNQ"):
    for D in sorted(A[inst]):
        a = A[inst][D]
        if len(a["c"]) < 390:
            continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); cost = COST[inst]
        H, L = h[:15].max(), l[:15].min(); M = (H + L) / 2
        if H - L < 8:
            continue
        # test 2
        for k in range(15, 151):
            if c[k] > H or c[k] < L:
                d = 1 if c[k] > H else -1
                for j in range(k + 1, min(k + 61, 380)):
                    if L <= c[j] <= H:
                        ext = h[k:j + 1].max() + 1 if d > 0 else l[k:j + 1].min() - 1
                        rA = sim(o, h, l, c, j + 1, -d, ext, M, cost); rB = sim(o, h, l, c, j + 1, -d, ext, L if d > 0 else H, cost)
                        if rA is not None and rB is not None:
                            rows.append(dict(test="2 VISSZATÖRÉS", inst=inst, date=pd.Timestamp(D), A=rA, B=rB))
                        break
                break
        # test 3
        p = (c[14] - L) / (H - L)
        if p >= 0.8 or p <= 0.2:
            d = -1 if p >= 0.8 else 1; st = H + 1 if d < 0 else L - 1; e = o[15]
            rA = sim(o, h, l, c, 15, d, st, M, cost); rB = sim(o, h, l, c, 15, d, st, e + d * 2 * abs(e - st), cost)
            if rA is not None and rB is not None:
                rows.append(dict(test="3 SZÉLEN 9:45", inst=inst, date=pd.Timestamp(D), A=rA, B=rB))
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
pd.set_option("display.width", 250)
res = []
for (tst, inst), g in X.groupby(["test", "inst"]):
    col = "A" if g[g.ins].A.mean() >= g[g.ins].B.mean() else "B"; ho = g[~g.ins][col]; ins = g[g.ins][col]
    yrs = g.groupby(g.date.dt.year)[col].mean().round(2).to_dict()
    res.append(dict(test=tst, inst=inst, exit=col, n=len(g), R_2224=ins.mean(), R_2526=ho.mean(), t_2526=tstat(ho),
                    PASS=bool(ins.mean() > 0 and ho.mean() > 0 and tstat(ho) >= 2), years=yrs))
print(pd.DataFrame(res).round(3).to_string(index=False))

# test 1
T = pd.read_csv(ORB); T = T[(T.m == 4.0) & (T["var"] == "X4") & (T.news.isna())].copy(); T["date"] = pd.to_datetime(T.date)
def side(inst, D):
    a = A[inst].get(D.date()) or A[inst].get(D) or A[inst].get(str(D.date()))
    if a is None or len(a["c"]) < 390:
        return None
    H, L = max(a["h"][:15]), min(a["l"][:15]); return float(np.sign(a["c"][14] - (H + L) / 2))
keys = list(A["MES"].keys())[:1]
T["nq"] = [side("MNQ", D) for D in T.date]; T["es"] = [side("MES", D) for D in T.date]
T = T.dropna(subset=["nq", "es"]); T["ins"] = T.date < "2025-01-01"
T["F_NQ"] = T.nq == T.d; T["F_BOTH"] = T.F_NQ & (T.es == T.d)
print("\nTEST 1 élő ORB (m4 X4, hír nélkül), kulcs-típus:", type(keys[0]).__name__, " n =", len(T))
print(f"  minden trade: 2022-24 {T[T.ins].R.mean():+.3f} (n {T.ins.sum()})  2025-26 {T[~T.ins].R.mean():+.3f} (n {(~T.ins).sum()})")
for f in ("F_NQ", "F_BOTH"):
    k, r = T[T[f]], T[~T[f]]
    print(f"  {f:7s} megtartott 22-24 {k[k.ins].R.mean():+.3f} (n {k.ins.sum()})  25-26 {k[~k.ins].R.mean():+.3f} (n {(~k.ins).sum()}) | "
          f"kiszűrt 22-24 {r[r.ins].R.mean():+.3f} (n {r.ins.sum()})  25-26 {r[~r.ins].R.mean():+.3f} (n {(~r.ins).sum()})")
