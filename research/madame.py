"""madame.py - 2026-11-30 TikTok @madame.trend. Fixed before the run, 2022-06..2024-12 ONLY (2025-26 opened only if t >= 3).
First 5m close (09:35-10:00) on the other side of the session VWAP than the 09:30 bar's first-minute typical price, or the 09:35 close itself
clearly beyond VWAP -> trade with it at the next 1m open (short below, long above). Stop = extreme of that 5m bar + 1 tick (she gives none).
Exits reported separately, both fixed: 5 minutes (her example) and 15:55. Costs MES 1.8 / MNQ 3 ticks."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8")
SC = P.DATA_DIR
for inst, cost in (("MES", 1.8), ("MNQ", 3.0)):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); out = {("short", 5): [], ("long", 5): [], ("short", 0): [], ("long", 0): []}
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390 or not "2022-06-01" <= str(D)[:10] <= "2024-12-31": continue
        o, h, l, c, v = (np.asarray(a[x], float)[:390] for x in "ohlcv"); tp = (h + l + c) / 3; vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        for b in range(6):
            e = b * 5 + 4; side = np.sign(c[e] - vw[e])
            if side == 0: continue
            if b == 0 or np.sign(c[e - 5] - vw[e - 5]) != side:
                i = e + 1; x = o[i]; s = h[b * 5:e + 1].max() + 1 if side < 0 else l[b * 5:e + 1].min() - 1; r = abs(x - s)
                if r >= 8 and side * (x - s) > 0:
                    for last, key in ((i + 4, 5), (384, 0)):
                        res = None
                        for k in range(i, last + 1):
                            if (h[k] >= s if side < 0 else l[k] <= s): res = side * (s - x); break
                        if res is None: res = side * (c[last] - x)
                        out[("short" if side < 0 else "long", key)].append((res - cost) / r)
                break
    for key in (5, 0):
        for sd in ("short", "long"):
            R = np.array(out[(sd, key)]); print(f"{inst} {sd:5s} kilépés {'5 perc' if key else '15:55'}: n {len(R)} átlag {R.mean():+.3f} R t {R.mean()/(R.std(ddof=1)/len(R)**.5):+.2f} nyerő {100*np.mean(R>0):.0f}%")
