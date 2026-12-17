"""c17_exits.py - 2026-11-17: is the 17's trade management optimal? PRE-REGISTERED (written before results).
Trades: c17_tick.csv (80-tick stop rows: date, k = signal minute, d), GEX ratio < 1.5, same-minute duplicates removed (= live).
Path: MES 1m RTH bars (bars1m_MES.pkl). Entry = open of bar k (diagnostic 11-17: matches the tick list; k+1 does not). Stop 80 ticks (checked first in a bar). Costs 1.8 ticks. R = ticks / 80.
Exit variants:
  BASE   live rule: 3R target (OCO), else exit at the close of bar k+15 (15 minutes)
  T30 / T60      same with 30 / 60 minutes
  X15    at k+15 exit ONLY if the trade is negative, else hold to 3R / 15:55
  X15T   at k+15 exit if negative, else trail the stop 80 ticks behind the best close, 3R target, 15:55
  BE     no time exit: stop to breakeven after +1R (close), 3R target, 15:55
  EOD    no time exit: 3R target or 15:55
Sanity: BASE on bars vs the tick R (correlation and means printed).
Choice: the variant with the highest 2022-24 mean R. ADOPT only if it beats BASE in BOTH periods, 2025-26 mean R > 0, and the paired
difference vs BASE on 2025-26 has t >= 2."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
S = P.DATA_DIR
B = pickle.load(open(P.join(P.DATA_DIR, "bars1m_MES.pkl"), "rb"))
X = pd.read_csv(S + r"\c17_tick.csv", parse_dates=["date"]); X = X[(X.stop == 80) & (X.date >= "2022-06-01") & (X.date <= "2026-09-30")]
g = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index()
ratio = (g.gex / g.gex.shift(1).rolling(252).median()).shift(1)
X["ratio"] = ratio.reindex(X.date.values, method="ffill").values; X = X[X.ratio < 1.5].drop_duplicates(["date", "k", "d"])
SL, C, END = 80, 1.8, 384


def run(o, h, l, c, i, d, var):
    e = o[i]; stop = e - d * SL; tgt = e + d * 3 * SL; best = e
    tlim = {"BASE": i + 14, "T30": i + 29, "T60": i + 59}.get(var, END)
    for j in range(i, END + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop):
            return (d * (stop - e) - C) / SL
        if (h[j] >= tgt) if d > 0 else (l[j] <= tgt):
            return (3 * SL - C) / SL
        if j >= tlim:
            return (d * (c[j] - e) - C) / SL
        if var in ("X15", "X15T") and j == i + 14 and d * (c[j] - e) < 0:
            return (d * (c[j] - e) - C) / SL
        if var == "X15T" and j >= i + 14:
            best = max(best, c[j]) if d > 0 else min(best, c[j]); stop = (max(stop, best - SL) if d > 0 else min(stop, best + SL))
        if var == "BE" and d * (c[j] - e) >= SL:
            stop = (max(stop, e) if d > 0 else min(stop, e))
    return (d * (c[END] - e) - C) / SL


VARS = ["BASE", "T30", "T60", "X15", "X15T", "BE", "EOD"]
rows = []
for r in X.itertuples():
    a = B.get(str(r.date.date())) or B.get(r.date.date())
    if a is None or len(a["c"]) < 390 or r.k + 1 > 370:
        continue
    o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
    rows.append(dict(date=r.date, tickR=r.R, **{v: run(o, h, l, c, int(r.k), int(r.d), v) for v in VARS}))
Y = pd.DataFrame(rows); Y["per"] = np.where(Y.date < "2025-01-01", "2022-24", "2025-26")
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
print(f"sanity: BASE(bar) vs tick R corr {np.corrcoef(Y.BASE, Y.tickR)[0,1]:+.2f} | means bar {Y.BASE.mean():+.3f} tick {Y.tickR.mean():+.3f} | n {len(Y)}")
for v in VARS:
    a_, b_ = Y[Y.per == "2022-24"][v], Y[Y.per == "2025-26"][v]
    dd = (Y[Y.per == "2025-26"][v] - Y[Y.per == "2025-26"].BASE)
    print(f"  {v:5s} 2022-24 {a_.mean():+.3f} (t {t(a_):+.2f}) | 2025-26 {b_.mean():+.3f} (t {t(b_):+.2f}) | diff vs BASE 25-26 {dd.mean():+.3f} (t {t(dd):+.2f})"
          f" | Ă©vek {Y.groupby(Y.date.dt.year)[v].mean().round(2).to_dict()}")
best = max(VARS, key=lambda v: Y[Y.per == "2022-24"][v].mean())
a_, b_ = Y[Y.per == "2022-24"], Y[Y.per == "2025-26"]
dd = b_[best] - b_.BASE
ok = best != "BASE" and a_[best].mean() > a_.BASE.mean() and b_[best].mean() > b_.BASE.mean() and b_[best].mean() > 0 and t(dd) >= 2
print(f"-> 2022-24 alapjĂˇn vĂˇlasztott: {best} | ĂTMENT (Ă©lesĂ­thetĹ‘): {ok}")

