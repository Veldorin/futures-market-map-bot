"""new_ideas.py - 2026-12-02, new strategy ideas. PRE-REGISTERED 8 ideas, MES 1m RTH bars (ticks), cost 1.8 ticks/trade, R = initial risk.
Era A = 2019-09..2022-05, era B = 2022-06..2024-12. 2025-26 CLOSED. PASS = mean R > 0 with t >= 2 in BOTH eras (then one 2025-26 run).
1 GAPFADE: |open - prev close| between 0.3 % and 1 % -> fade toward prev close; stop = 1 x gap beyond the open; target = prev close; exit 11:00.
2 GAPGO: same gaps, trade WITH the gap if the first 15-min candle closes in the gap direction; stop = other side of that candle; 2R; exit 15:55.
3 LATEMOM: sign of the 09:30->15:00 return; enter 15:00 in that direction; stop = 0.25 % ; exit 15:55.
4 IB60: initial balance 09:30-10:30; first 5m close outside (until 13:00) -> go; stop = IB midpoint; 2R; exit 15:55.
5 NR7ORB: only on days whose previous RTH range is the narrowest of 7 -> first 5m close beyond the OR15 (until 12:00); stop = other OR side; 3R; 15:55.
6 DROP2: after two RTH down days whose total close-to-close drop > 1 % -> long at 09:31, stop 0.75 %, exit 15:55 (short-term reversal).
7 VWAPTREND: if all of 09:30-10:30 closes are on one side of VWAP -> first touch of VWAP after 10:30 (until 14:00) enters in the trend direction; stop = 0.15 % beyond VWAP; 2R; 15:55.
8 BIGOPEN: first 5 min range > 2 x its 20-day average -> trade the direction of the first 5 min close vs open at 09:35; stop = other side of the first 5 min; 2R; 15:55.
"""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle, numpy as np, pandas as pd
SC = P.DATA_DIR
A = pickle.load(open("bars1m_MES_old.pkl", "rb")); B0 = pickle.load(open(SC + r"\bars1m_MES.pkl", "rb"))
B = {d: v for d, v in B0.items() if "2022-06-01" <= str(d)[:10] < "2025-01-01" and len(v["c"]) >= 390}
C = 1.8
def sim(h, l, c, j, d, e, st, tgt, last):
    r = abs(e - st)
    if r < 2: return None
    for i in range(j, last + 1):
        if (l[i] <= st) if d > 0 else (h[i] >= st): return -1 - C / r
        if tgt is not None and ((h[i] >= tgt) if d > 0 else (l[i] <= tgt)): return abs(tgt - e) / r - C / r
    return d * (c[last] - e) / r - C / r
def run(R):
    out = {k: [] for k in ("GAPFADE", "GAPGO", "LATEMOM", "IB60", "NR7ORB", "DROP2", "VWAPTREND", "BIGOPEN")}; H = []
    for D in sorted(R):
        a = R[D]; o, h, l, c, v = (np.asarray(a[x], float)[:390] for x in "ohlcv"); E = 384
        if H:
            pc = H[-1]["c"]; g = o[0] - pc; gp = abs(g) / pc
            if .003 <= gp <= .01:
                d = -np.sign(g); x = sim(h, l, c, 0, d, o[0], o[0] - d * abs(g), pc, 89); out["GAPFADE"].append(x)
                cl15 = c[14]
                if np.sign(cl15 - o[0]) == np.sign(g):
                    d = np.sign(g); st = l[:15].min() if d > 0 else h[:15].max(); e = o[15]; out["GAPGO"].append(sim(h, l, c, 15, d, e, st, e + d * 2 * abs(e - st), E))
            if len(H) >= 7 and (H[-1]["h"] - H[-1]["l"]) <= min(x["h"] - x["l"] for x in H[-7:]):
                Hh, Ll = h[:15].max(), l[:15].min()
                for k in range(19, 150, 5):
                    if c[k] > Hh or c[k] < Ll:
                        d = 1 if c[k] > Hh else -1; e = c[k]; st = Ll if d > 0 else Hh; out["NR7ORB"].append(sim(h, l, c, k + 1, d, e, st, e + d * 3 * abs(e - st), E)); break
            if len(H) >= 3 and H[-1]["c"] < H[-2]["c"] < H[-3]["c"] and (H[-3]["c"] - H[-1]["c"]) / H[-3]["c"] > .01:
                e = o[1]; out["DROP2"].append(sim(h, l, c, 1, 1, e, e * (1 - .0075), None, E))
            if len(H) >= 20:
                r5 = h[:5].max() - l[:5].min()
                if r5 > 2 * np.mean([x["r5"] for x in H[-20:]]):
                    d = 1 if c[4] > o[0] else -1; st = l[:5].min() if d > 0 else h[:5].max(); e = o[5]; out["BIGOPEN"].append(sim(h, l, c, 5, d, e, st, e + d * 2 * abs(e - st), E))
        d = np.sign(c[329] - o[0])
        if d: e = c[329]; out["LATEMOM"].append(sim(h, l, c, 330, d, e, e - d * e * .0025, None, E))
        IH, IL = h[:60].max(), l[:60].min(); mid = (IH + IL) / 2
        for k in range(64, 210, 5):
            if c[k] > IH or c[k] < IL:
                d = 1 if c[k] > IH else -1; e = c[k]; out["IB60"].append(sim(h, l, c, k + 1, d, e, mid, e + d * 2 * abs(e - mid), E)); break
        tp = (h + l + c) / 3; vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        if (c[:60] > vw[:60]).all() or (c[:60] < vw[:60]).all():
            d = 1 if c[59] > vw[59] else -1
            for k in range(60, 270):
                if (l[k] <= vw[k]) if d > 0 else (h[k] >= vw[k]):
                    e = vw[k]; st = e - d * e * .0015; out["VWAPTREND"].append(sim(h, l, c, k + 1, d, e, st, e + d * 2 * abs(e - st), E)); break
        H.append(dict(c=c[389], h=h.max(), l=l.min(), r5=h[:5].max() - l[:5].min()))
    return {k: np.array([x for x in v if x is not None]) for k, v in out.items()}
RA, RB = run(A), run(B); t = lambda x: x.mean() / (x.std(ddof=1) / len(x) ** .5) if len(x) > 2 else np.nan
print(f"{'otlet':10s} | 2019-22: n, R, t | 2022-24: n, R, t | ATMENT")
for k in RA:
    a, b = RA[k], RB[k]; ok = len(a) > 20 and len(b) > 20 and a.mean() > 0 and b.mean() > 0 and t(a) >= 2 and t(b) >= 2
    print(f"{k:10s} | {len(a):4d} {a.mean():+.3f} {t(a):+.2f} | {len(b):4d} {b.mean():+.3f} {t(b):+.2f} | {ok}")
    for nm, x in (("long", None),): pass
