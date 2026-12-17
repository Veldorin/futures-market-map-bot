"""c17_grid2.py - c17_grid.py redone with the LIVE-ACHIEVABLE entry found by the independent audit: the signal exists when bar kct+5
closes, entry = open of bar kct+6 (the audit's 'next 1m-bar open' variant). Stop 80 ticks checked from bar kct+6.
Trades: audit c17_audit_rows_plus.csv, GEX ratio < 1.5, same-minute duplicates removed. Pre-registered as c17_grid: pick on 2022-24;
ADOPT vs the live 3R/30 only if better in both periods and the paired 2025-26 difference t >= 2."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle, numpy as np, pandas as pd
A = P.join(P.DATA_DIR, "audit")
B = pickle.load(open(P.join(P.DATA_DIR, "bars1m_MES.pkl"), "rb"))
X = pd.read_csv(A + r"\c17_audit_rows_plus.csv", parse_dates=["date"])
g = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index()
ratio = (g.gex / g.gex.shift(1).rolling(252).median()).shift(1)
X["ratio"] = ratio.reindex(X.date.values, method="ffill").values
X = X[(X.ratio < 1.5) & (X.date >= "2022-06-01") & (X.date <= "2026-09-30")].drop_duplicates(["date", "k", "d"])
SL, C, END = 80, 1.8, 384
TPS = [1, 1.5, 2, 3, 4, None]; HOLD = [5, 10, 15, 20, 30, 45, 60, 90, 120, None]


def run(o, h, l, c, i, d, tp, hold):
    e = o[i]; stop = e - d * SL; tgt = None if tp is None else e + d * tp * SL
    last = END if hold is None else min(END, i + hold - 1)
    for j in range(i, last + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop): return (-SL - C) / SL
        if tgt is not None and ((h[j] >= tgt) if d > 0 else (l[j] <= tgt)): return (tp * SL - C) / SL
    return (d * (c[last] - e) - C) / SL


rows = []
for r in X.itertuples():
    a = B.get(str(r.date.date())) or B.get(r.date.date()); i = int(r.kct) + 6
    if a is None or len(a["c"]) < 390 or i > 370: continue
    o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
    row = {(tp, hd): run(o, h, l, c, i, int(r.d), tp, hd) for tp in TPS for hd in HOLD}; row["date"] = r.date; rows.append(row)
Y = pd.DataFrame(rows); ins = Y.date < "2025-01-01"
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")
live = (3, 30); res = []
for tp in TPS:
    for hd in HOLD:
        a_, b_ = Y[ins][(tp, hd)], Y[~ins][(tp, hd)]; dd = b_ - Y[~ins][live]
        res.append(dict(TP="none" if tp is None else f"{tp}R", hold="EOD" if hd is None else f"{hd}m", R_2224=a_.mean(), R_2526=b_.mean(),
                        t_2526=t(b_), diff_vs_live=dd.mean(), t_diff=t(dd), key=(tp, hd)))
R = pd.DataFrame(res).sort_values("R_2224", ascending=False); pd.set_option("display.width", 220)
print(f"n {len(Y)} | LIVE (3R, 30m):", R[R.key == live].drop(columns="key").round(3).to_string(index=False, header=False))
print("TOP 8 (2022-24):"); print(R.head(8).drop(columns="key").round(3).to_string(index=False))
best = R.iloc[0]; L = R[R.key == live].iloc[0]
print("-> chosen:", best.TP, best.hold, "| PASS:", best.key != live and best.R_2224 > L.R_2224 and best.diff_vs_live > 0 and best.t_diff >= 2)
for nm, m in (("2022-24", ins), ("2025-26", ~ins)):
    print(nm, "mean R by hold (avg over TPs):", {("EOD" if hd is None else hd): round(np.mean([Y[m][(tp, hd)].mean() for tp in TPS]), 3) for hd in HOLD})
