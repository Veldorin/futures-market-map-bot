"""orb_plain.py - 2026-11-30 TikTok @tradex_labs: plain OR15 break (stop order 1 tick beyond the range, first break 09:45-12:30), stop = other
side (not stated in the captions), exits fixed: 2R else 15:55 | 15:55. 2022-06..2024-12 ONLY. Costs MES 1.8 / MNQ 3 ticks + 1 tick slip."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8")
SC = P.DATA_DIR
for inst, cost in (("MES", 1.8), ("MNQ", 3.0)):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); out = {2: [], 0: []}
    for D in sorted(A):
        a = A[D]
        if len(a["c"]) < 390 or not "2022-06-01" <= str(D)[:10] <= "2024-12-31": continue
        o, h, l, c = (np.asarray(a[x], float)[:390] for x in "ohlc"); H, L = h[:15].max(), l[:15].min()
        for k in range(15, 180):
            up, dn = h[k] > H, l[k] < L
            if up and dn: break
            if up or dn:
                d = 1 if up else -1; e = (max(H + 1, o[k]) + 1) if up else (min(L - 1, o[k]) - 1); s = L if up else H; r = abs(e - s)
                for tm in out:
                    res = None
                    for j in range(k, 385):
                        if (l[j] <= s if up else h[j] >= s): res = -r; break
                        if tm and j > k and (h[j] >= e + tm * r if up else l[j] <= e - tm * r): res = tm * r; break
                    out[tm].append(((d * (c[384] - e) if res is None else res) - cost) / r)
                break
    for tm in out: R = np.array(out[tm]); print(f"{inst} {'2R' if tm else '15:55'}: n {len(R)} átlag {R.mean():+.3f} R t {R.mean()/(R.std(ddof=1)/len(R)**.5):+.2f} nyerő {100*np.mean(R>0):.0f}%")
