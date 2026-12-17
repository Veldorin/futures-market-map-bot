"""batch3.py - 2026-11-23, new strategy search. Batch 3: families NOT in batch1 (IB, OD, lunch fade, RSI2, BB squeeze,
Donchian, NR7, VA 80%, close momentum), not Williams (batch2), not fib/engulf, EMA/VWAP cross, overnight, FVG, daily sweep, ORB, 17.
PRE-REGISTERED (written before any result). Same engine and verdict as batch1: entry at the OPEN of the bar after the signal, stop
checked before target, costs MES 1.8 / MNQ 3 ticks, R = net ticks / stop ticks (min stop 8 ticks), two pre-set exits per strategy, the
exit with the higher 2022-24 mean R is used; PASS = Benjamini-Hochberg significant (q 0.05, one-sided, 2025-26 mean R) AND 2022-24 > 0.
 1 GAP FILL      RTH open gap vs prior RTH close, 0.15%-0.6% of price -> fade at 09:31; stop = open + 1 x gap away from the fill;
                 exits: prior close | 11:00
 2 VWAP 2SD      10:30-14:30 a 1m close beyond session VWAP +/- 2 SD (volume-weighted) -> fade; stop 1 SD beyond the close;
                 exits: VWAP | 30 bars          (max 2 per day)
 3 VWAP PULLBACK every 1m close 09:45-10:30 on one side of VWAP (trend morning) -> first touch of VWAP after 10:30 (until 14:00) -> with
                 the morning side; stop 0.5 x the 09:30-10:30 range; exits 2R | 15:55
 4 LATE TREND    at 14:00 if |close - open| >= 60% of the 09:30-14:00 range -> with it; stop 40% of that range; exits 15:55 | 2R
 5 OR15 FAIL     first 1m close outside the 09:30-09:45 range (until 11:00), then a close back inside within 3 bars -> fade; stop beyond
                 the breakout extreme + 1 tick; exits: other OR side | 2R
 6 TURN OF MONTH last trading day of the month and first 3 trading days -> long at 09:31; stop 1% of price; exits 15:55 | 12:00"""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np
import pandas as pd

SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}
END = 384


def sim(o, h, l, c, i, d, stop, tgt, last, cost):
    if i >= len(c) or i > last:
        return None
    e = o[i]; risk = abs(e - stop)
    if risk < 8 or d * (e - stop) <= 0:
        return None
    if tgt is not None and d * (tgt - e) <= 0:
        return None
    for j in range(i, min(last, len(c) - 1) + 1):
        if (l[j] <= stop) if d > 0 else (h[j] >= stop):
            return (-risk - cost) / risk
        if tgt is not None and ((h[j] >= tgt) if d > 0 else (l[j] <= tgt)):
            return (abs(tgt - e) - cost) / risk
    return (d * (c[min(last, len(c) - 1)] - e) - cost) / risk


def day_trades(D, a, prev, tom, inst):
    o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c")); v = np.asarray(a["v"], float); cost = COST[inst]; out = []
    def add(name, x1, x2):
        if x1 is not None and x2 is not None:
            out.append((name, x1, x2))
    # 1 gap fill
    if prev is not None:
        pc = float(prev["c"][-1]); g = o[0] - pc
        if 0.0015 * pc <= abs(g) <= 0.006 * pc:
            d = -int(np.sign(g)); e = o[1]; st = e - d * abs(g)
            add("GAP FILL", sim(o, h, l, c, 1, d, st, pc, END, cost), sim(o, h, l, c, 1, d, st, None, 89, cost))
    # VWAP + volume-weighted SD
    tp = (h + l + c) / 3; cv = np.cumsum(v); vw = np.cumsum(tp * v) / np.maximum(cv, 1)
    var = np.cumsum(v * tp * tp) / np.maximum(cv, 1) - vw * vw; sd = np.sqrt(np.maximum(var, 0))
    # 2 VWAP 2SD fade
    n = 0
    for k in range(60, 300):
        if n >= 2: break
        for d, cond in ((-1, c[k] > vw[k] + 2 * sd[k]), (1, c[k] < vw[k] - 2 * sd[k])):
            if cond and sd[k] > 0:
                st = c[k] - d * sd[k]
                add("VWAP 2SD", sim(o, h, l, c, k + 1, d, st, vw[k], END, cost), sim(o, h, l, c, k + 1, d, st, None, min(k + 30, END), cost))
                n += 1
                break
    # 3 VWAP pullback on a trend morning
    side = np.sign(c[15:60] - vw[15:60])
    if len(set(side)) == 1 and side[0] != 0:
        d = int(side[0]); rng = h[:60].max() - l[:60].min()
        for k in range(60, 270):
            if (l[k] <= vw[k]) if d > 0 else (h[k] >= vw[k]):
                e = o[k + 1]; st = e - d * 0.5 * rng
                add("VWAP PULLBACK", sim(o, h, l, c, k + 1, d, st, e + d * 2 * abs(e - st), END, cost), sim(o, h, l, c, k + 1, d, st, None, END, cost))
                break
    # 4 late trend
    H, L = h[:270].max(), l[:270].min(); mv = c[269] - o[0]
    if H > L and abs(mv) >= 0.6 * (H - L):
        d = int(np.sign(mv)); e = o[270]; st = e - d * 0.4 * (H - L)
        add("LATE TREND", sim(o, h, l, c, 270, d, st, None, END, cost), sim(o, h, l, c, 270, d, st, e + d * 2 * abs(e - st), END, cost))
    # 5 OR15 failed break
    H15, L15 = h[:15].max(), l[:15].min()
    for k in range(15, 90):
        if c[k] > H15 or c[k] < L15:
            d0 = 1 if c[k] > H15 else -1
            for j in range(k + 1, k + 4):
                if L15 <= c[j] <= H15:
                    ext = h[k:j + 1].max() + 1 if d0 > 0 else l[k:j + 1].min() - 1; e = o[j + 1]; tgt = L15 if d0 > 0 else H15
                    add("OR15 FAIL", sim(o, h, l, c, j + 1, -d0, ext, tgt, END, cost), sim(o, h, l, c, j + 1, -d0, ext, e - d0 * 2 * abs(e - ext), END, cost))
                    break
            break
    # 6 turn of month
    if tom:
        e = o[1]; st = e - 0.01 * e
        add("TURN OF MONTH", sim(o, h, l, c, 1, 1, st, None, END, cost), sim(o, h, l, c, 1, 1, st, None, 149, cost))
    return out


if __name__ == "__main__":
    rows = []
    for inst in ("MES", "MNQ"):
        A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); days = [d for d in sorted(A) if len(A[d]["c"]) >= 390]
        ds = pd.DatetimeIndex([pd.Timestamp(d) for d in days]); per = ds.to_period("M")
        first3 = set(); last1 = set()
        for p in sorted(set(per)):
            m = ds[per == p]; first3 |= set(m[:3]); last1.add(m[-1])
        prev = None
        for D, Dt in zip(days, ds):
            for name, r1, r2 in day_trades(D, A[D], prev, Dt in first3 or Dt in last1, inst):
                rows.append(dict(inst=inst, date=Dt, strat=name, e1=r1, e2=r2))
            prev = A[D]
    X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["ins"] = X.date < "2025-01-01"
    cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    res = []
    for (inst, s), g in X.groupby(["inst", "strat"]):
        col = "e1" if g[g.ins].e1.mean() >= g[g.ins].e2.mean() else "e2"
        ho = g[~g.ins][col]; t = ho.mean() / (ho.std(ddof=1) / np.sqrt(len(ho))); p = 1 - cdf(t)
        yrs = g.groupby(g.date.dt.year)[col].mean()
        res.append(dict(inst=inst, strat=s, exit=col, n=len(g), R_2224=g[g.ins][col].mean(), R_2526=ho.mean(), t=t, p=p,
                        pos_years=f"{(yrs > 0).sum()}/{len(yrs)}"))
    Rr = pd.DataFrame(res).sort_values("p").reset_index(drop=True); m = len(Rr)
    Rr["bh"] = [p <= 0.05 * (i + 1) / m for i, p in enumerate(Rr.p)]
    k = max([i for i in range(m) if Rr.bh[i]], default=-1); Rr["BH_szign"] = [i <= k for i in range(m)]
    Rr["ÁTMENT"] = Rr.BH_szign & (Rr.R_2224 > 0)
    pd.set_option("display.width", 250); print(Rr.drop(columns="bh").round(3).to_string(index=False))
    X.to_pickle(P.join(P.DATA_DIR, "batch3_trades.pkl"))
