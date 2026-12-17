"""long_short.py - 2026-11-21: long vs short per strategy. PRE-REGISTERED yardstick: a different size for one side is only worth
testing if that side is better in BOTH 2022-24 and 2025-26 AND the 2025-26 difference (Welch t) >= 2. Lists: independent audit
(live-achievable entries) for 17 MES (30 min, 3R, GEX<1.5, deduped), ORB (R0, no news, not late), PMR (R_next); Williams MES/MNQ
(williams_*.pkl); OD MNQ rebuilt as in od_gate.py. Reports n, win rate, mean R per side and period."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, numpy as np, pandas as pd
A = P.join(P.DATA_DIR, "audit")
S2 = P.DATA_DIR
g = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index()
ratio = (g.gex / g.gex.shift(1).rolling(252).median()).shift(1)
L = {}
C = pd.read_csv(A + r"\c17_audit_rows_plus.csv", parse_dates=["date"]); C["ratio"] = ratio.reindex(C.date.values, method="ffill").values
C = C[C.ratio < 1.5].drop_duplicates(["date", "k", "d"]); L["17 MES"] = pd.DataFrame({"date": C.date, "d": C.d, "R": (C.g_tk0_h30_t3 - 1.8) / 80})
O = pd.read_csv(A + r"\orb_audit_rows.csv", parse_dates=["date"]); O = O[O.news.isna() & (O.late == False)]
L["ORB MES"] = pd.DataFrame({"date": O.date, "d": O.d, "R": O.R0})
P = pd.read_csv(A + r"\pmr_rows.csv", parse_dates=["date"]); P = P[P.adx >= 25] if "adx" in P else P
L["PMR MNQ"] = pd.DataFrame({"date": P.date, "d": P.d, "R": P.R_next})
for i in ("MES", "MNQ"):
    w = pd.read_pickle(S2 + rf"\williams_{i}.pkl"); L[f"Williams {i}"] = pd.DataFrame({"date": pd.to_datetime(w.date), "d": w.d, "R": w.R})
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for name, X in L.items():
    X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")].copy(); X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
    print(name)
    better = {}
    for p, s in X.groupby("per"):
        lo, sh = s[s.d > 0].R, s[s.d < 0].R
        print(f"  {p}: LONG n {len(lo):3d} win {np.mean(lo > 0):.0%} {lo.mean():+.3f}R (t {t(lo):+.2f}) | SHORT n {len(sh):3d} win {np.mean(sh > 0):.0%} {sh.mean():+.3f}R (t {t(sh):+.2f})")
        better[p] = "LONG" if lo.mean() > sh.mean() else "SHORT"
        if p == "2025-26":
            se = math.sqrt(lo.var(ddof=1) / len(lo) + sh.var(ddof=1) / len(sh)); welch = (lo.mean() - sh.mean()) / se
    same = better["2022-24"] == better["2025-26"]
    print(f"  -> jobb oldal: {better} | mindkét időszakban ugyanaz: {same} | 2025-26 különbség t {welch:+.2f} | ÉRDEMES: {same and abs(welch) >= 2}")
