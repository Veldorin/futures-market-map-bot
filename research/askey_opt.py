"""askey.py - 2026-11-30 TikTok @iliaaskey. ONE definition, fixed before the run; looks ONLY at 2022-06..2024-12 (the 2025-26 check data is
worn out; it is opened only if t >= 3 here). RTH 15m bars. Level = body pivot: bar i's body top (bottom) higher (lower) than both neighbours'.
Break: a later 15m close beyond the newest unbroken level. Retest: within the next 8 bars a bar touches the level and closes back on the
break side. Entry: stop order 1 tick beyond that bar's extreme, valid for the next 2 bars; stop 1 tick beyond its other extreme; target 1R;
flat 15:55. First trade per direction per day. Stop checked before target in the same 1m bar. Costs MES 1.8 / MNQ 3 ticks (entry slip 1 tick)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8")
SC = P.DATA_DIR
for inst, cost in (("MES", 1.8), ("MNQ", 3.0)):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); R = []; W = []; rk = []
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390 or not "2022-06-01" <= str(D)[:10] <= "2024-12-31": continue
        o, h, l, c = (np.asarray(a[x], float)[:390] for x in "ohlc")
        O, C = o[::15], c[14::15]; H, L = h.reshape(26, 15).max(1), l.reshape(26, 15).min(1); T, B = np.maximum(O, C), np.minimum(O, C)
        for d in (1, -1):
            X = T if d > 0 else -B; done = False; lev = None; i = 2
            while i < 24 and not done:
                if X[i - 1] > X[i - 2] and X[i - 1] > X[i]: lev = X[i - 1]
                elif lev is not None and d * C[i] > lev:
                    p = d * lev
                    for j in range(i + 1, min(i + 9, 24)):
                        if (L[j] <= p if d > 0 else H[j] >= p):
                            if d * (C[j] - p) > 0:
                                e = H[j] + 1 if d > 0 else L[j] - 1; s = L[j] - 1 if d > 0 else H[j] + 1; r = abs(e - s)
                                if r < 8: break
                                for k in range((j + 1) * 15, min((j + 3) * 15, 385)):
                                    if (h[k] >= e if d > 0 else l[k] <= e):
                                        f = (max(e, o[k]) if d > 0 else min(e, o[k])) + d; t = f + d * r; res = None
                                        for m in range(k, 385):
                                            if m > k and (l[m] <= s if d > 0 else h[m] >= s): res = d * (s - f); break
                                            if m > k and (h[m] >= t if d > 0 else l[m] <= t): res = r; break
                                        if res is None: res = d * (c[384] - f)
                                        R.append((res - cost) / r); W.append(res > 0); rk.append(r); done = True; break
                            break
                    lev = None
                i += 1
    R = np.array(R); print(f"{inst}: 2022-24 n {len(R)} | átlag {R.mean():+.3f} R | t {R.mean()/(R.std(ddof=1)/len(R)**.5):+.2f} | nyerő {100*np.mean(W):.0f}% | medián stop {np.median(rk)*.25:.1f} pont, költség {cost/np.median(rk):.3f} R")

