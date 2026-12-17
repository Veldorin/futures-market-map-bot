"""trend_filters.py - 2026-11-21: do daily trend indicators raise the odds of the live trades in one direction?
PRE-REGISTERED. Trades = audit lists (17 MES 30m 3R GEX<1.5 deduped; ORB R0 no news; PMR R_next). Daily RTH closes from bars1m
(previous days only, no look-ahead). Indicators -> direction +1/-1 known before the session:
  SMA50: prev close vs SMA50 | SMA200: prev close vs SMA200 | SLOPE20: SMA20 today-1 vs SMA20 five days earlier | MACD: MACD(12,26) vs signal(9)
  | MOM10: prev close vs close 10 days before.  (The 20-day trend vs mean is already live for ORB sizing.)
For each strategy x indicator: mean R WITH vs AGAINST the indicator, per period. USEFUL = with > against in BOTH periods and the
2025-26 Welch t >= 2 (with 5 x 3 = 15 tests, a lone t ~2 can be luck)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle, numpy as np, pandas as pd
SC = P.DATA_DIR
A = P.join(P.DATA_DIR, "audit")
def daily(inst):
    B = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb"))
    s = pd.Series({pd.Timestamp(D): float(B[D]["c"][-1]) for D in sorted(B) if len(B[D]["c"]) >= 390}).sort_index()
    p = s.shift(1)                                                   # yesterday's close: known before today's session
    f = pd.DataFrame(index=s.index)
    f["SMA50"] = np.sign(p - p.rolling(50).mean()); f["SMA200"] = np.sign(p - p.rolling(200).mean())
    sm = p.rolling(20).mean(); f["SLOPE20"] = np.sign(sm - sm.shift(5))
    m = p.ewm(span=12).mean() - p.ewm(span=26).mean(); f["MACD"] = np.sign(m - m.ewm(span=9).mean())
    f["MOM10"] = np.sign(p - p.shift(10))
    return f
F = {"MES": daily("MES"), "MNQ": daily("MNQ")}
g = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index()
ratio = (g.gex / g.gex.shift(1).rolling(252).median()).shift(1)
C = pd.read_csv(A + r"\c17_audit_rows_plus.csv", parse_dates=["date"]); C["ratio"] = ratio.reindex(C.date.values, method="ffill").values
C = C[C.ratio < 1.5].drop_duplicates(["date", "k", "d"])
O = pd.read_csv(A + r"\orb_audit_rows.csv", parse_dates=["date"]); O = O[O.news.isna() & (O.late == False)]
P = pd.read_csv(A + r"\pmr_rows.csv", parse_dates=["date"]); P = P[P.adx >= 25]
S = {"17 MES": (pd.DataFrame({"date": C.date, "d": C.d, "R": (C.g_tk0_h30_t3 - 1.8) / 80}), "MES"),
     "ORB MES": (pd.DataFrame({"date": O.date, "d": O.d, "R": O.R0}), "MES"), "PMR MNQ": (pd.DataFrame({"date": P.date, "d": P.d, "R": P.R_next}), "MNQ")}
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for name, (X, inst) in S.items():
    X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")].copy(); X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
    print(name)
    for ind in F[inst].columns:
        X["dir"] = F[inst][ind].reindex(X.date.values).values; X["w"] = X.dir == X.d
        out = []; ok = True
        for p in ("2022-24", "2025-26"):
            s = X[X.per == p]; w, a = s[s.w].R, s[~s.w & s.dir.notna()].R
            out.append(f"{p}: WITH {w.mean():+.3f} (n {len(w)}) AGAINST {a.mean():+.3f} (n {len(a)})"); ok &= w.mean() > a.mean()
            if p == "2025-26": wt = (w.mean() - a.mean()) / math.sqrt(w.var(ddof=1) / len(w) + a.var(ddof=1) / len(a))
        print(f"  {ind:8s} " + " | ".join(out) + f" | t {wt:+.2f} | HASZNOS: {ok and wt >= 2}")
