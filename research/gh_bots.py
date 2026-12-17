"""Strategies named in popular GitHub bot repos (jesse example-strategies: DUAL_THRUST, Donchian, RSI2/IFR2, SimpleBollinger, SMACrossover),
written from their textbook definitions (their code was NOT downloaded or run), intraday only (our account is flat every day), MES, cost 1.8 ticks.
DUALTHRUST: N=4 days, range = max(HH-LC, HC-LL); buy stop at open + 0.5 x range, sell stop at open - 0.5 x range; first trigger 09:31-14:00;
  stop = open, exit 15:55 (one trade). DONCH5: 5m bars, close above the highest high of the previous 20 bars -> long (below lowest low -> short),
  stop = 2 x ATR14(5m), exit when close crosses the 10-bar opposite channel or 15:55; max 3/day. RSI2_5: 5m RSI(2) < 10 above 5m SMA(200 bars,
  across days) -> long at next open, exit RSI(2) > 70 or 15:55, stop 3 x ATR; mirror for shorts. BOLL5: 5m close below the lower 20,2 band -> long,
  exit at the middle band, stop 1 x ATR beyond entry... mirror. SMAX5: 5m SMA10 crosses SMA30 -> position in that direction, flip on opposite cross,
  flat 15:55, stop 3 x ATR. Eras A 2019-09..2022-05, B 2022-06..2024-12, C 2025-01..2026-09 (C already opened earlier today)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle, numpy as np, pandas as pd
SC = P.DATA_DIR
R = {pd.Timestamp(str(k)[:10]): v for k, v in pickle.load(open(SC + r"\bars1m_MES.pkl", "rb")).items() if len(v["c"]) >= 390}
R.update({pd.Timestamp(str(k)): v for k, v in pickle.load(open("bars1m_MES_old.pkl", "rb")).items()})
C = 1.8; days = sorted(R); out = []
P5 = []                                                      # all 5m bars across days (for SMA200 / ATR)
for i, D in enumerate(days):
    a = R[D]; o, h, l, c = (np.asarray(a[x], float)[:390] for x in "ohlc")
    b5 = pd.DataFrame(dict(o=o.reshape(-1, 5)[:, 0], h=h.reshape(-1, 5).max(1), l=l.reshape(-1, 5).min(1), c=c.reshape(-1, 5)[:, -1]))
    if i >= 4:
        prev = [R[days[j]] for j in range(i - 4, i)]
        HH = max(np.max(p["h"][:390]) for p in prev); LL = min(np.min(p["l"][:390]) for p in prev)
        HC = max(p["c"][389] for p in prev); LC = min(p["c"][389] for p in prev); rg = max(HH - LC, HC - LL)
        up, dn = o[0] + .5 * rg, o[0] - .5 * rg
        for k in range(1, 270):
            if h[k] >= up or l[k] <= dn:
                d = 1 if h[k] >= up else -1; e = max(up, o[k]) if d > 0 else min(dn, o[k]); r = abs(e - o[0])
                if r >= 4:
                    x = None
                    for j in range(k + 1, 385):
                        if (l[j] <= o[0]) if d > 0 else (h[j] >= o[0]): x = -1 - C / r; break
                    if x is None: x = d * (c[384] - e) / r - C / r
                    out.append((D, "DUALTHRUST", x))
                break
    hist = pd.DataFrame(P5[-400:] + b5.to_dict("records")); n0 = len(hist) - len(b5)
    tr = np.maximum(hist.h - hist.l, np.maximum((hist.h - hist.c.shift()).abs(), (hist.l - hist.c.shift()).abs())); atr = tr.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    cc, hh_, ll_ = hist.c.to_numpy(), hist.h.to_numpy(), hist.l.to_numpy()
    dlt = np.diff(cc, prepend=cc[0]); up_ = pd.Series(np.maximum(dlt, 0)).ewm(alpha=.5, adjust=False).mean(); dn_ = pd.Series(np.maximum(-dlt, 0)).ewm(alpha=.5, adjust=False).mean()
    rsi = (100 - 100 / (1 + up_ / dn_.replace(0, 1e-9))).to_numpy(); sma200 = hist.c.rolling(200).mean().to_numpy()
    mid = hist.c.rolling(20).mean().to_numpy(); sd = hist.c.rolling(20).std(ddof=0).to_numpy(); s10 = hist.c.rolling(10).mean().to_numpy(); s30 = hist.c.rolling(30).mean().to_numpy()
    def trade(name, j0, d, stop_mult, exitf, maxn=3):
        e = hist.o.iloc[j0]; st = e - d * stop_mult * atr[j0 - 1]; r = abs(e - st)
        if r < 2: return len(hist)
        for j in range(j0, len(hist)):
            if (ll_[j] <= st) if d > 0 else (hh_[j] >= st): out.append((D, name, -1 - C / r)); return j + 1
            if j == len(hist) - 2 or exitf(j, d): out.append((D, name, d * (cc[j] - e) / r - C / r)); return j + 1
        return len(hist)
    if len(P5) >= 400:
        for name in ("DONCH5", "RSI2_5", "BOLL5", "SMAX5"):
            j = n0 + 3; n = 0
            while j < len(hist) - 2 and n < 3:
                d = 0
                if name == "DONCH5":
                    if cc[j] > hh_[j - 20:j].max(): d = 1
                    elif cc[j] < ll_[j - 20:j].min(): d = -1
                    ex = lambda q, d: (cc[q] < ll_[q - 10:q].min()) if d > 0 else (cc[q] > hh_[q - 10:q].max()); sm = 2
                elif name == "RSI2_5":
                    if rsi[j] < 10 and cc[j] > sma200[j]: d = 1
                    elif rsi[j] > 90 and cc[j] < sma200[j]: d = -1
                    ex = lambda q, d: (rsi[q] > 70) if d > 0 else (rsi[q] < 30); sm = 3
                elif name == "BOLL5":
                    if cc[j] < mid[j] - 2 * sd[j]: d = 1
                    elif cc[j] > mid[j] + 2 * sd[j]: d = -1
                    ex = lambda q, d: (cc[q] >= mid[q]) if d > 0 else (cc[q] <= mid[q]); sm = 1
                else:
                    if s10[j] > s30[j] and s10[j - 1] <= s30[j - 1]: d = 1
                    elif s10[j] < s30[j] and s10[j - 1] >= s30[j - 1]: d = -1
                    ex = lambda q, d: (s10[q] < s30[q]) if d > 0 else (s10[q] > s30[q]); sm = 3
                if d: j = trade(name, j + 1, d, sm, ex); n += 1
                else: j += 1
    P5 += b5.to_dict("records"); P5 = P5[-400:]
X = pd.DataFrame(out, columns="date s R".split()); X.to_pickle("gh_bots.pkl")
t = lambda x: x.mean() / (x.std(ddof=1) / len(x) ** .5) if len(x) > 2 else np.nan
for s, g in X.groupby("s"):
    line = f"{s:11s}"
    for era, lo, hi in (("A 2019-22", "2019", "2022-06-01"), ("B 2022-24", "2022-06-01", "2025"), ("C 2025-26", "2025", "2027")):
        v = g[(g.date >= lo) & (g.date < hi)].R; line += f" | {era}: n {len(v):4d} R {v.mean():+.3f} t {t(v):+.2f}"
    print(line)
