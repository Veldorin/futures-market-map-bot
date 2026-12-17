"""ALL OUR STRATEGIES on MES 2019-09..2022-05 (unseen data), frozen live rules, one run, cost 1.8 ticks, R = 1 initial risk.
WILLIAMS: up/dn = 09:30 open +- 0.5 x previous RTH range; first touch 09:31-14:00; entry at the level (or the bar open if it gaps through) + 1 tick
  slippage; stop = 09:30 open; flat 15:55.
OD: OR 09:30-09:45; |C-O| >= 0.6 x (H-L) -> direction sign(C-O), entry at the 09:45 price, stop = other OR side, 2R, else 15:55.
PMR: premarket range 08:00-09:30 (5m bars); first RTH 5m candle closing outside; entry at that close; stop = 2 x (entry to the candle's far end);
  4R, 15:55; ADX(14) of 5m bars (from 04:00) >= 25 at the signal candle (approximation of the live filter). Live runs it on MNQ; here MES.
SOM: first 5m RTH candle close vs EMA(12) of 5m closes (RTH 5m bars, carried across days); entry next candle open; stop 8 x ATR(14) Wilder (5m);
  3R; 15:55. Live: MNQ paper.
TOM: last trading day of the month + first 3: long at the 09:31 open, stop -1 %, 15:55.
"""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, P.BOT_DIR)
import numpy as np, pandas as pd, market_map as mm
OUT, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3]; C = 1.8 * 0.25; cache = {}; rows = []; prev = None
som_c, som_tr = [], []                      # 5m RTH closes / true ranges carried across days (warm-up starts 40 days early)
def bars(T, D, a, b):
    w = T.window(mm.et(D, a), mm.et(D, b))
    if not len(w): return None
    u0 = mm.us(mm.et(D, a)); k = (w.t.to_numpy() - u0) // 60_000_000; p = w.p.to_numpy() * 0.25
    g = pd.DataFrame(dict(k=k, p=p)).groupby("k").p; return pd.DataFrame(dict(o=g.first(), h=g.max(), l=g.min(), c=g.last()))
def run(o, h, l, c, j, d, e, st, tgt, last):
    r = abs(e - st)
    for i in range(j, last + 1):
        if (l[i] <= st) if d > 0 else (h[i] >= st): return -1 - C / r
        if tgt and ((h[i] >= e + d * tgt * r) if d > 0 else (l[i] <= e - tgt * r)): return tgt - C / r
    return d * (c[last] - e) / r - C / r
days = pd.bdate_range(pd.Timestamp(lo) - pd.Timedelta(days=60), hi)
for D in days:
    try:
        cn = mm.front_contract("MES", D); T = cache.setdefault(cn, mm.Ticks(cn))
        R = bars(T, D, "09:30", "16:00")
        if R is None or len(R) < 380 or R.index.max() < 384: prev = None; continue
        R = R.reindex(range(390)).ffill(); o, h, l, c = (R[x].to_numpy() for x in "ohlc"); live = D >= pd.Timestamp(lo); last = 384
        # SOM state update needs 5m bars every day
        r5 = R.groupby(R.index // 5).agg(dict(o="first", h="max", l="min", c="last"))
        if live and len(som_c) > 60:
            ema = pd.Series(som_c + [r5.c.iloc[0]]).ewm(span=12, adjust=False).mean().iloc[-1]
            atr = pd.Series(som_tr).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
            d = 1 if r5.c.iloc[0] > ema else -1; e = o[5]; st = e - d * 8 * atr
            rows.append((D, "SOM", run(o, h, l, c, 5, d, e, st, 3, last)))
        pc = som_c[-1] if som_c else r5.c.iloc[0]
        for _, b in r5.iterrows():
            som_tr.append(max(b.h - b.l, abs(b.h - pc), abs(b.l - pc))); som_c.append(b.c); pc = b.c
        if not live: prev = (h.max(), l.min()); continue
        # WILLIAMS
        if prev:
            rg = prev[0] - prev[1]; up, dn = o[0] + .5 * rg, o[0] - .5 * rg
            for k in range(1, 271):
                if h[k] >= up or l[k] <= dn:
                    d = 1 if h[k] >= up else -1; e = (max(up, o[k]) + .25) if d > 0 else (min(dn, o[k]) - .25)
                    if d * (e - o[0]) >= 1: rows.append((D, "WILLIAMS", run(o, h, l, c, k + 1 if False else k, d, e, o[0], 0, last) if False else run(o, h, l, c, k + 1, d, e, o[0], 0, last)))
                    break
        # OD
        H, L = h[:15].max(), l[:15].min(); O, Cc = o[0], c[14]
        if H > L and abs(Cc - O) >= .6 * (H - L):
            d = 1 if Cc > O else -1; e = Cc; st = L if d > 0 else H
            if d * (e - st) >= 2: rows.append((D, "OD", run(o, h, l, c, 15, d, e, st, 2, last)))
        # TOM
        md = pd.bdate_range(D.replace(day=1), D + pd.offsets.MonthEnd(0)); md = [x for x in md if x in set(days) or x > days[-1]]
        if D in md[:3] or D == md[-1]:
            e = o[1]; rows.append((D, "TOM", run(o, h, l, c, 1, 1, e, e * .99, 0, last)))
        # PMR
        P = bars(T, D, "04:00", "09:30")
        if P is not None and len(P) > 200:
            P5 = P.groupby(P.index // 5).agg(dict(o="first", h="max", l="min", c="last")); pre = P5.iloc[48:]   # 08:00-09:25
            if len(pre) >= 15:
                ph, pl = pre.h.max(), pre.l.min(); A5 = pd.concat([P5, r5], ignore_index=True)
                tr = np.maximum(A5.h - A5.l, np.maximum((A5.h - A5.c.shift()).abs(), (A5.l - A5.c.shift()).abs()))
                up_ = A5.h.diff(); dn_ = -A5.l.diff(); pdm = np.where((up_ > dn_) & (up_ > 0), up_, 0); mdm = np.where((dn_ > up_) & (dn_ > 0), dn_, 0)
                sm = lambda x: pd.Series(x).ewm(alpha=1 / 14, adjust=False).mean()
                atr_ = sm(tr); pdi = 100 * sm(pdm) / atr_; mdi = 100 * sm(mdm) / atr_; adx = sm(100 * (pdi - mdi).abs() / (pdi + mdi)).to_numpy()
                for j in range(0, 70):
                    cl = r5.c.iloc[j]
                    if cl > ph or cl < pl:
                        d = 1 if cl > ph else -1; e = cl; far = r5.l.iloc[j] if d > 0 else r5.h.iloc[j]; st = e - d * 2 * abs(e - far)
                        if adx[len(P5) + j] >= 25 and abs(e - st) >= 1: rows.append((D, "PMR", run(o, h, l, c, (j + 1) * 5, d, e, st, 4, last)))
                        break
        prev = (h.max(), l.min())
    except Exception as ex:
        print(D.date(), type(ex).__name__, str(ex)[:80], flush=True); prev = None
    if D.day <= 3 and D >= pd.Timestamp(lo): print(D.date(), len(rows), flush=True)
pd.DataFrame(rows, columns="date s R".split()).to_pickle(OUT)
