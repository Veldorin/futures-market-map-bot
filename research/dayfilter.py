"""dayfilter.py - 2026-11-25: can losing days be filtered out? Chosen on 2022-24, tested on 2025-26. PRE-REGISTERED:
Trades = audit lists of the live strategies: 17 MES (30m 3R, GEX<1.5, deduped), ORB MES (R0, no news, not late), PMR MNQ (ADX>=25).
Day features known BEFORE 09:30 ET (from RTH 1m bars of the instrument + DIX.csv):
  GAP   |open - prior close| / ATR20      RNG1  prior day range / ATR20        RET1  prior day open->close / ATR20 (signed)
  TRND  close(-1) vs SMA20 (signed dist / ATR20)   WDAY weekday (Mon..Fri)     GEXR  gex / trailing 252d median (prior day)
For each strategy x feature (numeric features cut into terciles with 2022-24 cutpoints; WDAY by day): the WORST bucket on 2022-24 becomes a
'skip' filter only if its 2022-24 mean R is < 0 AND its t <= -2.0 (bucket vs. rest Welch t). HOLDOUT 2025-26 looked at once:
filter KEEPS if mean R without the bucket > mean R of all trades AND the skipped bucket's 2025-26 mean R < 0."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
A_ = P.join(P.DATA_DIR, "audit")


def daily(inst):
    B = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb"))
    d = pd.DataFrame({pd.Timestamp(D): dict(o=B[D]["o"][0], h=max(B[D]["h"]), l=min(B[D]["l"]), c=B[D]["c"][-1]) for D in sorted(B) if len(B[D]["c"]) >= 390}).T.astype(float)
    pc = d.c.shift(1); tr = np.maximum(d.h - d.l, np.maximum((d.h - pc).abs(), (d.l - pc).abs())); atr = tr.rolling(20).mean().shift(1)
    f = pd.DataFrame(index=d.index)
    f["GAP"] = (d.o - pc).abs() / atr
    f["RNG1"] = (d.h - d.l).shift(1) / atr
    f["RET1"] = (d.c - d.o).shift(1) / atr
    f["TRND"] = (pc - d.c.rolling(20).mean().shift(1)) / atr
    f["WDAY"] = d.index.weekday
    return f


G = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index().gex
gexr = (G / G.shift(1).rolling(252).median()).shift(1)
F = {"MES": daily("MES"), "MNQ": daily("MNQ")}
for k in F: F[k]["GEXR"] = gexr.reindex(F[k].index, method="ffill").values
C = pd.read_csv(A_ + r"\c17_audit_rows_plus.csv", parse_dates=["date"]); C["gr"] = gexr.reindex(C.date.values, method="ffill").values
C = C[C.gr < 1.5].drop_duplicates(["date", "k", "d"])
O = pd.read_csv(A_ + r"\orb_audit_rows.csv", parse_dates=["date"]); O = O[O.news.isna() & (O.late == False)]
P = pd.read_csv(A_ + r"\pmr_rows.csv", parse_dates=["date"]); P = P[P.adx >= 25]
S = {"17 MES": (pd.DataFrame({"date": C.date, "R": (C.g_tk0_h30_t3 - 1.8) / 80}), "MES"),
     "ORB MES": (pd.DataFrame({"date": O.date, "R": O.R0}), "MES"), "PMR MNQ": (pd.DataFrame({"date": P.date, "R": P.R_next}), "MNQ")}
wt = lambda a, b: (a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
for name, (X, inst) in S.items():
    X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")].copy(); X["ins"] = X.date < "2025-01-01"
    f = F[inst].reindex(X.date.values); X = pd.concat([X.reset_index(drop=True), f.reset_index(drop=True)], axis=1)
    I, H = X[X.ins], X[~X.ins]
    print(f"\n{name}: 2022-24 n {len(I)} átlag {I.R.mean():+.3f} R | 2025-26 n {len(H)} átlag {H.R.mean():+.3f} R")
    for feat in ("GAP", "RNG1", "RET1", "TRND", "WDAY", "GEXR"):
        if feat == "WDAY":
            bi, bh = I[feat], H[feat]; labels = sorted(bi.dropna().unique())
        else:
            q = I[feat].quantile([1 / 3, 2 / 3]).values; cut = lambda s: pd.cut(s, [-np.inf, q[0], q[1], np.inf], labels=[0, 1, 2]).astype(float)
            bi, bh = cut(I[feat]), cut(H[feat]); labels = [0, 1, 2]
        worst = min(labels, key=lambda b: I.R[bi == b].mean() if (bi == b).sum() > 10 else 9)
        a, r = I.R[bi == worst], I.R[(bi != worst) & bi.notna()]
        t = wt(a, r)
        if a.mean() < 0 and t <= -2.0:
            keep = H.R[(bh != worst) & bh.notna()]; skip = H.R[bh == worst]
            ok = keep.mean() > H.R.mean() and skip.mean() < 0
            print(f"  {feat:5s} kihagyandó csoport {worst}: 2022-24 {a.mean():+.3f} R (n {len(a)}, t {t:+.2f}) -> 2025-26: kihagyott {skip.mean():+.3f} "
                  f"(n {len(skip)}), maradék {keep.mean():+.3f} vs mind {H.R.mean():+.3f} => {'MEGTARTVA' if ok else 'ELBUKOTT'}")
        else:
            print(f"  {feat:5s} nincs jelölt (legrosszabb csoport {worst}: {a.mean():+.3f} R, t {t:+.2f})")
