"""c17_grid.py - 2026-11-17: full TP x holding-time grid for the 17 MES. PRE-REGISTERED before results.
Same trades and engine as c17_exits.py (entry at o[k], which reproduces the tick-list mean; 80-tick stop checked first; 1.8 ticks cost).
Grid: TP in {1, 1.5, 2, 3, 4 R, none} x time exit in {5, 10, 15, 20, 30, 45, 60, 90, 120 minutes, 15:55}. 60 combinations.
Choice: highest 2022-24 mean R. ADOPT only if it beats the live rule (3R, 15 min) in BOTH periods and the paired 2025-26 difference
vs the live rule has t >= 2 (with 60 combinations a lucky pick is likely; the paired test on untouched data guards against that)."""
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
TPS = [1, 1.5, 2, 3, 4, None]; HOLD = [5, 10, 15, 20, 30, 45, 60, 90, 120, None]


def run(o, h, l, c, i, d, tp, hold):
    e = o[i]; stop = e - d * SL; tgt = None if tp is None else e + d * tp * SL
    last = END if hold is None else min(END, i + hold - 1)
    for j in range(i, last + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop):
            return (-SL - C) / SL
        if tgt is not None and ((h[j] >= tgt) if d > 0 else (l[j] <= tgt)):
            return (tp * SL - C) / SL
    return (d * (c[last] - e) - C) / SL


if __name__ == "__main__":
    rows = []
    for r in X.itertuples():
        a = B.get(str(r.date.date())) or B.get(r.date.date())
        if a is None or len(a["c"]) < 390 or r.k > 370:
            continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
        row = dict(date=r.date)
        for tp in TPS:
            for hd in HOLD:
                row[(tp, hd)] = run(o, h, l, c, int(r.k), int(r.d), tp, hd)
        rows.append(row)
    Y = pd.DataFrame(rows); ins = Y.date < "2025-01-01"
    t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")
    base = (3, 15)
    res = []
    for tp in TPS:
        for hd in HOLD:
            a_, b_ = Y[ins][(tp, hd)], Y[~ins][(tp, hd)]; dd = b_ - Y[~ins][base]
            res.append(dict(TP="nincs" if tp is None else f"{tp}R", tartás="napvég" if hd is None else f"{hd} perc",
                            R_2224=a_.mean(), R_2526=b_.mean(), t_2526=t(b_), diff_vs_élő_2526=dd.mean(), t_diff=t(dd), key=(tp, hd)))
    R = pd.DataFrame(res).sort_values("R_2224", ascending=False)
    pd.set_option("display.width", 220)
    print(f"n {len(Y)} (2022-24 {ins.sum()}, 2025-26 {(~ins).sum()})")
    print("ÉLŐ szabály (3R, 15 perc):", R[R.key == base].drop(columns="key").round(3).to_string(index=False, header=False))
    print("\nTOP 10 a 2022-24 átlag szerint:")
    print(R.head(10).drop(columns="key").round(3).to_string(index=False))
    best = R.iloc[0]
    ok = best.key != base and best.R_2224 > R[R.key == base].R_2224.iloc[0] and best.diff_vs_élő_2526 > 0 and best.t_diff >= 2
    print(f"\n-> választott: TP {best.TP}, {best.tartás} | ÁTMENT: {ok}")
    piv = R.pivot_table(index="TP", columns="tartás", values="R_2526").round(2)
    print("\n2025-26 átlag R minden kombinációra (sor: TP, oszlop: tartás):"); print(piv.to_string())
