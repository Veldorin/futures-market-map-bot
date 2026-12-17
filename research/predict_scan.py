"""predict_scan.py - 2026-12-02: can the data predict short moves (20-30 small trades a day)? PRE-REGISTERED scan, MES 1m RTH bars.
Eras: A = 2019-09..2022-05 (new data), B = 2022-06..2024-12. 2025-26 stays CLOSED until one candidate passes A and B.
Signals at minute t (10:00..15:00, every H minutes, non-overlapping), forward move = c[t+H] - c[t] in ticks, H in 5/15/30.
Edge of a signal = mean of sign(signal) x forward move (ticks, before costs), only where |signal| is in its top 20 % (by era, decided on A only).
Signals: IMB5 delta/volume last 5 min | MOM5 return last 5 min | MOM30 return last 30 min | VWAPDEV close - session VWAP |
DAY return since 09:30 | GAP 09:30 open - previous close (only t = 09:30.. with H) | each tested as momentum (+) and reversal (-).
Plus two fixed calendar effects: FIRST30 -> LAST30 (09:30-10:00 return predicts 15:30-16:00) and LUNCH-REV.
PASS = |edge| > 2 ticks in BOTH eras, same sign, t >= 3 in both. Costs 1.8 ticks are then subtracted for the trade count."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle, numpy as np, pandas as pd
SC = P.DATA_DIR
A = pickle.load(open("bars1m_MES_old.pkl", "rb")); B = pickle.load(open(SC + r"\bars1m_MES.pkl", "rb"))
B = {d: v for d, v in B.items() if "2022-06-01" <= str(d)[:10] < "2025-01-01" and len(v["c"]) >= 390}
def feats(R):
    rows = []; prev = None
    for D in sorted(R):
        a = R[D]; o, h, l, c, v, dl = (np.asarray(a[x], float)[:390] for x in "ohlcvd")
        tp = (h + l + c) / 3; vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        for H in (5, 15, 30):
            for t in range(30, 330 - H + 1, H):
                fw = c[t + H] - c[t]
                rows.append(dict(D=D, H=H, t=t, fw=fw, IMB5=dl[t - 4:t + 1].sum() / max(v[t - 4:t + 1].sum(), 1), MOM5=c[t] - c[t - 5],
                                 MOM30=c[t] - c[t - 30], VWAPDEV=c[t] - vw[t], DAY=c[t] - o[0], GAP=(o[0] - prev) if prev is not None else np.nan))
        rows.append(dict(D=D, H=-1, t=360, fw=c[389] - c[359], FIRST30=c[29] - o[0]))           # FIRST30 -> LAST30
        rows.append(dict(D=D, H=-2, t=150, fw=c[269] - c[149], MORN=c[149] - o[0]))            # morning -> 12:00-14:00 (lunch)
        prev = c[389]
    return pd.DataFrame(rows)
FA, FB = feats(A), feats(B); t_ = lambda x: x.mean() / (x.std(ddof=1) / len(x) ** .5) if len(x) > 2 else np.nan
res = []
for H in (5, 15, 30):
    a, b = FA[FA.H == H], FB[FB.H == H]
    for f in ("IMB5", "MOM5", "MOM30", "VWAPDEV", "DAY", "GAP"):
        cut = a[f].abs().quantile(.8)
        for sgn, nm in ((1, "momentum"), (-1, "reversal")):
            ra = (sgn * np.sign(a[f]) * a.fw)[a[f].abs() >= cut].dropna() / 1; rb = (sgn * np.sign(b[f]) * b.fw)[b[f].abs() >= cut].dropna()
            res.append((f"{f} {nm} H{H}", len(ra) / len(A), ra.mean(), t_(ra), rb.mean(), t_(rb)))
for H, f in ((-1, "FIRST30"), (-2, "MORN")):
    a, b = FA[FA.H == H], FB[FB.H == H]
    for sgn, nm in ((1, "momentum"), (-1, "reversal")):
        ra = (sgn * np.sign(a[f]) * a.fw).dropna(); rb = (sgn * np.sign(b[f]) * b.fw).dropna(); res.append((f"{f} {nm}", len(ra) / len(A), ra.mean(), t_(ra), rb.mean(), t_(rb)))
X = pd.DataFrame(res, columns=["jel", "kotes/nap", "A tick", "A t", "B tick", "B t"]).round(2)
X["ATMENT"] = (X["A tick"].abs() > 2) & (X["B tick"].abs() > 2) & (np.sign(X["A tick"]) == np.sign(X["B tick"])) & (X["A t"].abs() >= 3) & (X["B t"].abs() >= 3) & (X["A tick"] > 0)
pd.set_option("display.width", 200); print(X.sort_values("A t", ascending=False).to_string(index=False))
