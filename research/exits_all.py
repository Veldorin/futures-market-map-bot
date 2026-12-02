"""exits_all.py - 2026-11-30: every exit idea of the owner on every strategy, one engine, 1m bars, audited entries (17: 5 s late fill, ORB: 5 s late,
PMR: audit). Any stop change takes effect on the NEXT bar; stop before target inside a bar; entry bar counts for the stop only. Costs incl.
Report: paired difference to the LIVE rule (R/trade) in 2022-23 / 2024 / 2025 / 2026 and overall t; family-wise p by sign-flip max-t over ALL rules
and strategies (the honest correction for trying many)."""
import sys, io, contextlib; HD = r"DATA_DIR"
src = open(HD + r"\indep.py", encoding="utf-8-sig").read().split("if __name__")[0].replace('sys.stdout.reconfigure(encoding="utf-8")', "pass")
with contextlib.redirect_stdout(io.StringIO()): exec(src, globals())
sys.stdout.reconfigure(encoding="utf-8")
LV, hist = {}, {}
for inst in B:
    h = []; 
    for D in sorted(B[inst]):
        a = B[inst][D]
        if len(a["c"]) < 390: continue
        if len(h) >= 5: LV[(inst, pd.Timestamp(D))] = [h[-1][0], h[-1][1], h[-1][2], *h[-1][3], max(x[0] for x in h[-5:]), min(x[1] for x in h[-5:])]
        h.append((max(a["h"]), min(a["l"]), a["c"][-1], va(a)))
E = []; bad = collections.Counter()
def add(s, inst, D, k, d, e, st, tm, last, x4, cost):
    if D not in key or (inst, D) not in LV or not pd.Timestamp("2022-06-01") <= D <= pd.Timestamp("2026-09-30"): return
    a = B[inst][key[D]]
    if len(a["c"]) < 390 or k >= last: return
    if not (a["l"][k] - 8 <= e <= a["h"][k] + 8): bad[s] += 1; return
    E.append((s, inst, D, k, d, float(e), float(st), tm, last, x4, cost))
for r in c.itertuples():
    if r.e_tk5 == r.e_tk5: add("17", "MES", r.date, r.k + 1, r.d, r.e_tk5, r.e_tk5 - r.d * 80, 3, min(r.k + 30, 388), False, 1.8)
for r in o.itertuples():
    if r.f5 == r.f5:
        s = int(r.entry_et[:2]) * 60 + int(r.entry_et[3:5]) - 570; add("ORB", "MES", r.date, s, r.d, r.f5, r.e_sig - r.d * r.risk, 4, 388, True, 1.8)
for r in p[p.adx >= 25].itertuples(): add("PMR", "MNQ", r.date, int(r.em), r.d, r.e, r.e - r.d * r.sd, 4, 384, False, 3.0)
for inst, cost in (("MES", 1.8), ("MNQ", 3.0)):
    pr = None
    for x in sorted(B[inst]):
        a = B[inst][x]
        if len(a["c"]) < 390: pr = None; continue
        O, H, L, C = (np.asarray(a[q], float) for q in "ohlc"); D = pd.Timestamp(x)
        if pr:
            u, n = O[0] + .5 * pr, O[0] - .5 * pr
            for k in range(1, 270):
                if H[k] >= u or L[k] <= n:
                    d = 1 if H[k] >= u else -1; e = max(u, O[k]) + 1 if d > 0 else min(n, O[k]) - 1
                    if d * (e - O[0]) >= 8: add("Williams " + inst, inst, D, k, d, e, O[0], None, 384, False, cost)
                    break
        if inst == "MNQ":
            hi, lo, mv = H[:15].max(), L[:15].min(), C[14] - O[0]
            if hi > lo and abs(mv) >= 0.6 * (hi - lo): d = int(np.sign(mv)); add("OD", "MNQ", D, 15, d, O[15], lo if d > 0 else hi, 2, 384, False, cost)
        pr = H.max() - L.min()
def run(t, rule):
    s, inst, D, k, d, e, st, tm, last, x4, cost = t; a = B[inst][key[D]]; o_, h, l, c_ = (a[q] for q in "ohlc"); rk = d * (e - st)
    stop, best, half, tgt, lev = st, e, None, tm, None
    if rule.startswith("cél "): tgt = float(rule[4:-1])
    if rule.startswith("idő "): last = min(last, k + int(rule[4:-1]) - 1)
    if rule.startswith("szint"): 
        z = sorted(d * (x - e) / rk for x in LV[(inst, D)] if d * (x - e) >= 0.5 * rk); lev = z[0] if z else None
    f = lambda r: (r if half is None else 0.5 * half + 0.5 * r) - cost / rk
    for j in range(k, last + 1):
        if (l[j] <= stop if d > 0 else h[j] >= stop):
            x = (min(stop, o_[j]) if d > 0 else max(stop, o_[j])) if j > k else stop
            return f(d * (x - e) / rk)
        up = d * ((h[j] if d > 0 else l[j]) - e) / rk
        if j > k:
            if lev is not None and half is None and up >= lev:
                if rule == "szint: teljes": return f(lev)
                half = lev
            if rule.startswith("fél ") and half is None and up >= float(rule[4:-1]): half = float(rule[4:-1])
            if tgt and up >= tgt: return f(tgt)
            best = max(best, up * rk + e) if j > k else best
        if x4 and j == k + 14 and d * (c_[j] - e) < 0: return f(d * (c_[j] - e) / rk)
        m = (best - e) / rk
        new = None
        if rule.startswith("BE ") and m >= float(rule[3:-1]): new = 0.0
        if rule == "zár +0,5R 1R után" and m >= 1: new = 0.5
        if rule == "trail 1R (1R után)" and m >= 1: new = m - 1
        if rule == "trail 0,5R (1R után)" and m >= 1: new = m - 0.5
        if new is not None: w = e + d * new * rk; stop = max(stop, w) if d > 0 else min(stop, w)
    return f(d * (c_[last] - e) / rk)
RULES = ["BE 0.5R", "BE 1R", "BE 1.5R", "BE 2R", "zár +0,5R 1R után", "trail 1R (1R után)", "trail 0,5R (1R után)", "fél 1R", "fél 2R", "cél 1R", "cél 1.5R", "cél 2R", "cél 3R", "idő 30p", "idő 60p", "idő 120p", "szint: teljes", "szint: fél"]
if __name__ == "__main__":
    print("kihagyott (ár nem egyezik a gyertyával):", dict(bad)); rows = []
    for t in E: rows.append(dict(s=t[0], D=t[2], LIVE=run(t, "LIVE"), **{r: run(t, r) for r in RULES}))
    X = pd.DataFrame(rows); X.to_pickle(HD + r"\exits_all.pkl"); per = [("22-23", "2022-06", "2024"), ("24", "2024", "2025"), ("25", "2025", "2026"), ("26", "2026", "2027")]
    print("ÖNELLENŐRZÉS: LIVE a motorban vs. az auditált lista átlaga"); ref = {"17": "C17", "ORB": "ORB", "PMR": "PMR", "Williams MES": "WMES", "Williams MNQ": "WMNQ", "OD": "WOD"}
    for s, g in X.groupby("s"): print(f"  {s:13s} n {len(g)} motor {g.LIVE.mean():+.3f} | lista {df[df.s == ref[s]].R.mean():+.3f}")
    res = []; Zs = []
    for s, g in X.groupby("s"):
        for r in RULES:
            z = (g[r] - g.LIVE).to_numpy()
            if s == "17" and r in ("idő 30p", "idő 60p", "idő 120p"): continue
            if np.abs(z).sum() < 1e-9: continue
            res.append((s, r, g[r].mean(), z.mean(), z.mean() / (z.std(ddof=1) / len(z) ** .5), [z[(g.D >= a) & (g.D < b)].mean() for _, a, b in per])); Zs.append(z)
    rg = np.random.default_rng(5); mx = np.zeros(2000)
    by = {}
    for i, (s, *_ ) in enumerate(res): by.setdefault(s, []).append(i)
    for s, ii in by.items():
        M = np.array([Zs[i] for i in ii]); sd = M.std(1, ddof=1) * M.shape[1] ** .5
        for q in range(2000): mx[q] = max(mx[q], (M @ rg.choice((-1.0, 1.0), M.shape[1]) / sd).max())
    print(f"\nösszes próba: {len(res)} | 5%-os küszöb a legjobb t-re (véletlenre javítva): {np.quantile(mx, .95):.2f}")
    for s in by:
        print(f"\n{s}: élő {X[X.s == s].LIVE.mean():+.3f} R | változás az élőhöz: teljes (t) | 22-23 / 24 / 25 / 26")
        for i in sorted(by[s], key=lambda i: -res[i][3])[:6] + [None] + sorted(by[s], key=lambda i: res[i][3])[:2]:
            if i is None: print("   ...legrosszabbak:"); continue
            _, r, m, dz, tt, pp = res[i]; print(f"   {r:22s} {dz:+.3f} (t {tt:+.1f}, javított p {(mx >= tt).mean():.2f}) | " + " / ".join(f"{v:+.3f}" for v in pp))
