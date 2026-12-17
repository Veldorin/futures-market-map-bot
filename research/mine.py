"""mine.py - 2026-11-24: systematic search on 2022-24, tested on 2025-26. Rules fixed BEFORE looking:
Unit = one 30-min RTH slot (13 slots, 09:30-16:00). Trade at the slot's first 1m open, exit at its last 1m close (no stop, 30-min hold),
costs MES 1.8 / MNQ 3 ticks, R = net ticks / 80 (MES) or / 240 (MNQ).
Signals known at the slot start (sign only): F1 open->slot start return, F2 previous 30-min slot return, F3 overnight gap (open vs prior
RTH close), F4 prior day's RTH return, F5 price vs session VWAP, F6 GEX ratio (gex / trailing 252-day median, prior day) >= 1, F7 none
(always long). Direction = +sign (follow) or -sign (fade). 13 slots x 7 x 2 x 2 instruments = 364 candidates.
SELECTION on 2022-06..2024-12 ONLY: keep candidates with in-sample t >= 3.0, then at most the 5 best by t. HOLDOUT 2025-01..2026-09 is
looked at ONCE for those 5: PASS = holdout mean R > 0 AND Benjamini-Hochberg significant (q 0.05, one-sided) over the selected ones.
(For F6 the direction means: + = long on high-GEX days / short on low; F7 'fade' = always short.)"""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; UNIT = {"MES": 80.0, "MNQ": 240.0}
G = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index().gex
ratio = (G / G.shift(1).rolling(252).median()).shift(1)
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); prev = None
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390: prev = None; continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); v = np.asarray(a["v"], float); Dt = pd.Timestamp(D)
        tp = (h + l + c) / 3; vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        gr = ratio.asof(Dt) if len(ratio.dropna()) else np.nan
        for s in range(13):
            i, j = s * 30, s * 30 + 29
            ret = c[j] - o[i]
            f = {"F1": np.sign(o[i] - o[0]) if s > 0 else 0.0, "F2": np.sign(c[i - 1] - o[i - 30]) if s > 0 else 0.0,
                 "F3": np.sign(o[0] - prev["c"]) if prev else 0.0, "F4": np.sign(prev["c"] - prev["o"]) if prev else 0.0,
                 "F5": np.sign(o[i] - vw[i - 1]) if s > 0 else 0.0, "F6": (1.0 if gr >= 1 else -1.0) if gr == gr else 0.0, "F7": 1.0}
            rows.append(dict(inst=inst, date=Dt, slot=s, ret=ret, **f))
        prev = dict(o=o[0], c=c[389])
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
cand = []
for inst in ("MES", "MNQ"):
    for s in range(13):
        Y = X[(X.inst == inst) & (X.slot == s)]
        for F in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
            for dirn in (1, -1):
                d = dirn * Y[F]; m = d != 0
                R = (d[m] * Y.ret[m] - COST[inst]) / UNIT[inst]; ins = Y.ins[m]
                a = R[ins]
                if len(a) < 100: continue
                t = a.mean() / (a.std(ddof=1) / math.sqrt(len(a)))
                cand.append(dict(inst=inst, slot=f"{9 + (30 + 30 * s) // 60 - (1 if s % 2 == 0 else 0):02d}:{'30' if s % 2 == 0 else '00'}", s=s, F=F,
                                 dir="követ" if dirn > 0 else "fade", n_is=len(a), R_is=a.mean(), t_is=t, _R=R, _ins=ins))
C = pd.DataFrame(cand)
print("jelöltek:", len(C), "| t >= 3 a 2022-24-en:", int((C.t_is >= 3).sum()))
print(C.sort_values("t_is", ascending=False).head(10)[["inst", "slot", "F", "dir", "n_is", "R_is", "t_is"]].round(3).to_string(index=False))
S = C[C.t_is >= 3].sort_values("t_is", ascending=False).head(5).copy()
cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
out = []
for _, r in S.iterrows():
    b = r._R[~r._ins]; t = b.mean() / (b.std(ddof=1) / math.sqrt(len(b)))
    out.append(dict(inst=r.inst, slot=r.slot, F=r.F, dir=r.dir, R_is=r.R_is, t_is=r.t_is, n_ho=len(b), R_ho=b.mean(), t_ho=t, p=1 - cdf(t)))
if out:
    O = pd.DataFrame(out).sort_values("p").reset_index(drop=True); m = len(O)
    kk = max([i for i in range(m) if O.p[i] <= 0.05 * (i + 1) / m], default=-1); O["ÁTMENT"] = [(i <= kk) and O.R_ho[i] > 0 for i in range(m)]
    print("\nHOLDOUT 2025-26 (egyszer nézve):"); print(O.round(3).to_string(index=False))
else:
    print("nincs t >= 3 jelölt")
