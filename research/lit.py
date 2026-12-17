"""lit.py - 2026-11-24: Two DOCUMENTED effects with a mechanism, PRE-REGISTERED from the papers:
 A MARKET INTRADAY MOMENTUM (Baltussen, Da, Lammers, Martens, JFE 2021): sign of the return prior RTH close -> 15:30 ET predicts
   15:30 -> close; stronger / only when dealer gamma is negative. Trade: at 15:30 (bar 360 open) in that direction, exit 15:59 close;
   stop 80 ticks MES / 240 MNQ. Subsets fixed in advance: ALL days, GEX < 0 (prior-day SqueezeMetrics GEX), lowest GEX tercile.
 B PRE-FOMC DRIFT (Lucca & Moench, JF 2015): equities rise into the 2 pm statement. Trade: long 09:31 -> 13:55 ET on FOMC statement days
   (federalreserve.gov calendar); stop 1 %.
Costs MES 1.8 / MNQ 3 ticks. Report R per trade 2022-24 / 2025-26 and t (2025-26)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; STOP = {"MES": 80, "MNQ": 240}
FOMC = pd.to_datetime(["2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
                       "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
                       "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
                       "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
                       "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16"])
g = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index().gex.shift(1)


def leg(o, h, l, c, i, j, d, stop_t, cost):
    e = o[i]; st = e - d * stop_t
    for k in range(i, j + 1):
        if (l[k] <= st) if d > 0 else (h[k] >= st): return (-stop_t - cost) / stop_t
    return (d * (c[j] - e) - cost) / stop_t


rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); prev = None
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390: prev = None; continue
        o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); Dt = pd.Timestamp(D)
        if prev is not None:
            r = c[359] - prev
            if r != 0:
                rows.append(dict(inst=inst, date=Dt, s="MIM", R=leg(o, h, l, c, 360, 389, int(np.sign(r)), STOP[inst], COST[inst])))
        if Dt in FOMC:
            e = o[1]; rows.append(dict(inst=inst, date=Dt, s="PRE-FOMC", R=leg(o, h, l, c, 1, 264, 1, 0.01 * e, COST[inst])))
        prev = c[389]
X = pd.DataFrame(rows); X = X[(X.date >= "2022-01-01") & (X.date <= "2026-09-30")]
X["gex"] = g.reindex(X.date.values, method="ffill").values; X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
q1 = X.gex.quantile(1 / 3)
for inst in ("MES", "MNQ"):
    for nm, m in (("MIM minden nap", (X.s == "MIM")), ("MIM GEX < 0", (X.s == "MIM") & (X.gex < 0)),
                  ("MIM alsó GEX-harmad", (X.s == "MIM") & (X.gex < q1)), ("MIM felső 2/3 (kontroll)", (X.s == "MIM") & (X.gex >= q1)),
                  ("PRE-FOMC long", X.s == "PRE-FOMC")):
        s = X[m & (X.inst == inst)]; a, b = s[s.per == "2022-24"].R, s[s.per == "2025-26"].R
        t = b.mean() / (b.std(ddof=1) / math.sqrt(len(b))) if len(b) > 2 else float("nan")
        print(f"{inst} {nm:26s} n {len(a):4d}/{len(b):4d} | 2022-24 {a.mean():+.3f} R | 2025-26 {b.mean():+.3f} R (t {t:+.2f}) | nyerő {100 * (s.R > 0).mean():.0f}%")
