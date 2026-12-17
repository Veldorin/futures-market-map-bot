"""INDEPENDENT TEST 2019-06 .. 2022-05 (data nobody has looked at, downloaded 2026-12-01). FROZEN RULES, no tuning, one run. MES ticks.
ORB = live code retest_trades m=4 X4 (entry at the signal close as in the backtest), entry <= 12:30 ET, cost 1.8 ticks. CPI/NFP days CANNOT be removed
(calendar starts 2022); reported with and without first Fridays (NFP proxy).
17 = live alert logic (first close cross of YH YL ONH ONL LWH LWL PMH PML, rejection within 5 bars, through direction), 80 tick stop, 30 min,
3R target, GEX ratio < 1.5, max 3 a day, no opposite overlap, max 2 at once, same minute = one, entry = first tick after the signal close, cost 1.8 t.
Judged by: mean R (cost incl.) and t per strategy; sign expected > 0. No 2R/other variants."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, P.BOT_DIR)
import numpy as np, pandas as pd, market_map as mm, forward_strategies as f, live_bot as L
OUT = sys.argv[1]; C = 1.8; lo, hi = sys.argv[2], sys.argv[3]
gx = pd.read_csv(P.join(P.BOT_DIR, "state", "DIX.csv"), parse_dates=["date"]).set_index("date").sort_index(); rows = []; bad = 0; cache = {}
for D in pd.bdate_range(lo, hi):
    try:
        c = mm.front_contract("MES", D); T = cache.setdefault(c, mm.Ticks(c)); o = mm.et(D, "09:30"); w = T.window(o, mm.et(D, "16:00"))
        if len(w) < 2000 or mm.us(mm.et(D, "15:50")) > w.t.iloc[-1]: bad += 1; continue
        u0 = mm.us(o); t, p = w.t.to_numpy(), w.p.to_numpy()
        for tr in f.retest_trades(w, D, mm.et(D, "16:00"), True, m=4.0)[1:2]:
            k = int((tr["entry_us"] - u0) // 60_000_000)
            if k <= 180 and tr["R"] == tr["R"]: rows.append((D, "ORB", tr["d"], k, tr["R"] - C / tr["risk"]))
        x = gx[gx.index < D]
        if x.gex.iloc[-1] / x.gex.iloc[-253:-1].median() >= 1.5: continue
        lv = {k: v[0] for k, v in mm.build("MES", D, "09:30")["levels"].items() if k in L.FWD_LEVELS}
        b = pd.Series(p).groupby((t - u0) // 60_000_000).last(); cl = b.reindex(range(int(b.index.max()) + 1)).ffill().to_numpy(); sig = set()
        for P in lv.values():
            sg = np.sign(cl - P); z = np.nonzero(sg[1:] * sg[:-1] == -1)[0]
            if not len(z): continue
            k = int(z[0]) + 1
            if k + 6 > len(cl): continue
            a = int(sg[k - 1])
            if not (sg[k:k + 6] == -a).all() and (sg[k + 1:k + 6] == a).any(): sig.add((k + 5, -a))
        op = []; n = 0
        for k, d in sorted(sig):
            op = [q for q in op if q[0] > k]
            if n >= 3 or len(op) >= 2 or any(q[1] != d for q in op): continue
            j = int(np.searchsorted(t, u0 + (k + 1) * 60_000_000))
            if j >= len(p): continue
            e = int(p[j]); te = u0 + (k + 31) * 60_000_000; r = None; i = j
            for i in range(j, len(p)):
                g = d * (int(p[i]) - e)
                if g <= -80: r = -80; break
                if g >= 240: r = 240; break
                if t[i] >= te: r = g; break
            if r is None: r = d * (int(p[-1]) - e)
            op.append((k + int((t[i] - t[j]) // 60_000_000) + 1, d)); n += 1; rows.append((D, "17", d, k, (r - C) / 80))
        if D.day==1 or D.weekday()==0 and D.day<=7: print(D.date(),len(rows),flush=True)
    except Exception as ex:
        bad += 1; print(D.date(), type(ex).__name__, str(ex)[:90], flush=True)
X = pd.DataFrame(rows, columns="date s d k R".split()); X.to_pickle(OUT)
t_ = lambda x: x.mean() / (x.std(ddof=1) / len(x) ** .5) if len(x) > 2 else float("nan")
print("napok kihagyva", bad, "| napok", X.date.nunique())
for s, g in X.groupby("s"):
    print(s, "n", len(g), "R", round(g.R.mean(), 3), "t", round(t_(g.R), 2), "sum", round(g.R.sum(), 1), "nyero %", round(100 * (g.R > 0).mean()),
          {y: (len(v), round(v.R.mean(), 3)) for y, v in g.groupby(g.date.dt.year)})
    ff = g[~((g.date.dt.weekday == 4) & (g.date.dt.day <= 7))]; print("   elso pentekek (NFP-kozelites) nelkul n", len(ff), "R", round(ff.R.mean(), 3), "t", round(t_(ff.R), 2))
