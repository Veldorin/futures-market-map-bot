"""fib_engulf.py - 2026-11-19: 'Le QG du Trading' trend-following (YouTube n22VAa1rZN0) made mechanical, intraday version.
PRE-REGISTERED before results. MES + MNQ 1m RTH bars 2022-06..2026-09; daily = RTH highs/lows/closes.
Trend (daily): 20-day trend = previous close vs mean of the last 20 closes (up/down).
Impulse (up trend): L = lowest low of the last 20 days, H = highest high AFTER that low (up to yesterday); zone = H - 0.382..0.618 x (H-L).
(mirror for down trend). Signal: a 15m candle (09:45-15:00 ET) that is a strong engulfing in the trend direction (bull: previous 15m
red, current green, close > previous open, open <= previous close) and whose low (bull) touched the zone; entry at the open of the next
15m candle; stop = engulfing low - 1 tick (bull); target 2R (variant A) or 3R (variant B); else flat 15:55. One trade per day.
Costs MES 1.8 / MNQ 3 ticks. Variant chosen on 2022-24; PASS = > 0 in both periods and 2025-26 t >= 2."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle, numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; END = 384
rows = []
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); days = [D for D in sorted(A) if len(A[D]["c"]) >= 390]; hist = []
    for D in days:
        a = A[D]; o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
        if len(hist) >= 21:
            H20 = np.array([x[0] for x in hist[-20:]]); L20 = np.array([x[1] for x in hist[-20:]]); C20 = np.array([x[2] for x in hist[-20:]])
            d = int(np.sign(C20[-1] - C20.mean()))
            if d > 0:
                i0 = int(L20.argmin()); lo = L20[i0]; hi = H20[i0:].max(); z1, z2 = hi - 0.618 * (hi - lo), hi - 0.382 * (hi - lo)
            elif d < 0:
                i0 = int(H20.argmax()); hi = H20[i0]; lo = L20[i0:].min(); z1, z2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
            if d != 0 and hi - lo > 40:
                O15 = o[::15]; C15 = c[14::15]; H15 = np.array([h[i:i + 15].max() for i in range(0, 390, 15)]); L15 = np.array([l[i:i + 15].min() for i in range(0, 390, 15)])
                for j in range(1, 22):                                   # candle j covers minutes 15j..15j+14; 09:45-15:00 entries
                    po, pc, co, cc = O15[j - 1], C15[j - 1], O15[j], C15[j]
                    bull = d > 0 and pc < po and cc > co and cc > po and co <= pc and z1 <= L15[j] <= z2
                    bear = d < 0 and pc > po and cc < co and cc < po and co >= pc and z1 <= H15[j] <= z2
                    if bull or bear:
                        i = (j + 1) * 15; e = o[i]; stop = (L15[j] - 1) if d > 0 else (H15[j] + 1); risk = abs(e - stop)
                        if risk < 8 or d * (e - stop) <= 0: break
                        res = {}
                        for nm, m in (("2R", 2), ("3R", 3)):
                            tgt = e + d * m * risk; R = None
                            for k in range(i, END + 1):
                                if (l[k] <= stop) if d > 0 else (h[k] >= stop): R = (-risk - COST[inst]) / risk; break
                                if (h[k] >= tgt) if d > 0 else (l[k] <= tgt): R = (m * risk - COST[inst]) / risk; break
                            res[nm] = R if R is not None else (d * (c[END] - e) - COST[inst]) / risk
                        rows.append(dict(inst=inst, date=pd.Timestamp(D), **res)); break
        hist.append((h.max(), l.min(), c[389]))
X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for inst, g in X.groupby("inst"):
    col = "2R" if g[g.per == "2022-24"]["2R"].mean() >= g[g.per == "2022-24"]["3R"].mean() else "3R"
    a_, b_ = g[g.per == "2022-24"][col], g[g.per == "2025-26"][col]
    print(f"{inst} ({col}): 2022-24 n {len(a_)} {a_.mean():+.3f}R (t {t(a_):+.2f}) | 2025-26 n {len(b_)} {b_.mean():+.3f}R (t {t(b_):+.2f}) | "
          f"évek {g.groupby(g.date.dt.year)[col].mean().round(2).to_dict()} | ÁTMENT {a_.mean() > 0 and b_.mean() > 0 and t(b_) >= 2}")
