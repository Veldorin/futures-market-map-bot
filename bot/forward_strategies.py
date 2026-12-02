"""forward_strategies.py - live (paper) versions of the ORB5 x VWAP system (EXP-017/019) and the noise-area momentum (EXP-028),
rebuilt from raw ticks with the research rules, so they can be forward-tested in live_bot.py.

All functions are pure: they take the ticks of the session so far and return the trades as they stand at `now`
(recomputed from scratch each time, so a restart of the bot loses nothing). No stops/targets are ever sent to a broker.

ORB5 x VWAP (rules identical to s01.signals / c24.compute / s10.simulate):
  5-minute candles from 09:30 ET; ORB = candle 0 high/low. First candle j in 1..76 with a full body beyond the ORB (open and close
  beyond it) and the close beyond the session VWAP (at the candle end) -> entry at that candle's close, stop = the candle's wick on the
  other side, risk = |entry - stop|. Target m x R (0.5R and 1R), first tick that touches decides (tick order); otherwise exit at the
  last tick before 16:00. T2: after T1 exits (TP/SL), the first tick back inside the ORB, then the first later candle that is a valid
  breakout in the OPPOSITE direction (same conditions) -> entry at its close, stop = its wick, same target logic. Max two trades.
Noise-area momentum (rules identical to c38): see noise_trades().
"""
import numpy as np
import pandas as pd

import market_map as mm

TICK = mm.TICK
NC = 78
MIN_US = 60_000_000


def day_ticks(T, D, upto):
    """Ticks of session D between 09:30 ET and min(upto, 16:00 ET): DataFrame t (us since 1899), p (ticks int), v."""
    end = min(upto, mm.et(D, "16:00"))
    w = T.window(mm.et(D, "09:30"), end)
    return w[["t", "p", "v"]].reset_index(drop=True)


def _first(mask, start=0):
    m = mask[start:]
    return start + int(np.argmax(m)) if m.any() else len(mask)


def _sim(t, p, d, entry, sl, risk, m, final):
    """Return (status, exit_idx, R) with the research rule: first tick touching decides, tick order."""
    n = len(p)
    if n == 0:
        return "OPEN", -1, 0.0
    fav = d * (p - entry)
    i_sl, i_tp = _first(fav <= -risk), _first(fav >= m * risk)
    if i_tp < i_sl:
        return "TP", i_tp, m
    if i_sl < n:
        return "SL", i_sl, -1.0
    if final:
        return "SESSION_EXIT", n - 1, float(fav[-1] / risk)
    return "OPEN", -1, float(fav[-1] / risk)


def orb5_trades(w, D, now, final, targets=(0.5, 1.0)):
    """All ORB5 x VWAP paper trades (T1 and T2, each target) as of `now` (ET Timestamp). w = day_ticks()."""
    out = []
    if not len(w):
        return out
    t0 = mm.us(mm.et(D, "09:30")); now_us = mm.us(now)
    t, p, v = w.t.to_numpy(), w.p.to_numpy(), w.v.to_numpy().astype(float)
    ncomp = int(min(NC, max(0, (now_us - t0) // (5 * MIN_US))))
    if ncomp < 2:
        return out
    cb = (t - t0) // (5 * MIN_US)
    cpv, cv = np.cumsum(p * v), np.cumsum(v)
    O = np.full(ncomp, np.nan); H = O.copy(); L = O.copy(); C = O.copy(); VW = O.copy()
    last_c = np.nan
    for j in range(ncomp):
        idx = np.nonzero(cb == j)[0]
        if len(idx):
            O[j], H[j], L[j], C[j] = p[idx[0]], p[idx].max(), p[idx].min(), p[idx[-1]]
            VW[j] = cpv[idx[-1]] / max(cv[idx[-1]], 1)
        else:                                            # no trade in the candle: forward fill like the research
            O[j] = H[j] = L[j] = C[j] = last_c
            VW[j] = VW[j - 1] if j else np.nan
        last_c = C[j]
    orh, orl = H[0], L[0]
    lg = (O > orh) & (C > orh) & (C > VW); sh = (O < orl) & (C < orl) & (C < VW)
    lg[0] = sh[0] = False
    lg[NC - 1:] = sh[NC - 1:] = False                     # candle 77 (closes 16:00) cannot open a trade
    hit = lg | sh
    if not hit.any():
        return out
    j1 = int(np.argmax(hit)); d1 = 1 if lg[j1] else -1
    cand_end = t0 + (5 * np.arange(NC) + 5) * MIN_US
    e1 = int(C[j1]); sl1 = int(L[j1] if d1 > 0 else H[j1]); r1 = (e1 - sl1) * d1
    if r1 <= 0:
        return out
    k1 = int(np.searchsorted(t, cand_end[j1])); t1_t, t1_p = t[k1:], p[k1:]
    for m in targets:
        st, ix, R = _sim(t1_t, t1_p, d1, e1, sl1, r1, m, final)
        tr1 = dict(strategy=f"ORB5_T1_{m:g}R", variant=f"{m:g}R", trade_no=1, d=d1, entry_us=int(cand_end[j1]), entry=e1, stop=sl1,
                   risk=r1, target=e1 + d1 * m * r1, status=st, exit_us=int(t1_t[ix]) if ix >= 0 else None,
                   exit=int(t1_p[ix]) if ix >= 0 else None, R=R, orb_high=int(orh), orb_low=int(orl))
        out.append(tr1)
        if st not in ("TP", "SL"):
            continue
        # ---- Trade #2: return into the ORB after T1 exits, then first valid opposite breakout candle
        inside = (t1_p[ix:] >= orl) & (t1_p[ix:] <= orh)
        if not inside.any():
            continue
        ri = ix + int(np.argmax(inside)); tr_us = t1_t[ri]
        valid = sh if d1 > 0 else lg
        j2 = next((jj for jj in range(1, min(ncomp, NC - 1)) if cand_end[jj] > tr_us and valid[jj]), None)
        if j2 is None:
            continue
        d2 = -d1; e2 = int(C[j2]); sl2 = int(L[j2] if d2 > 0 else H[j2]); r2 = (e2 - sl2) * d2
        if r2 <= 0:
            continue
        k2 = int(np.searchsorted(t, cand_end[j2])); t2_t, t2_p = t[k2:], p[k2:]
        st2, ix2, R2 = _sim(t2_t, t2_p, d2, e2, sl2, r2, m, final)
        out.append(dict(strategy=f"ORB5_T2_{m:g}R", variant=f"{m:g}R", trade_no=2, d=d2, entry_us=int(cand_end[j2]), entry=e2, stop=sl2,
                        risk=r2, target=e2 + d2 * m * r2, status=st2, exit_us=int(t2_t[ix2]) if ix2 >= 0 else None,
                        exit=int(t2_p[ix2]) if ix2 >= 0 else None, R=R2, orb_high=int(orh), orb_low=int(orl)))
    return out


# --------------------------------------------------------------------------------------------- OR15 retest + delta (EXP-047)
RETEST_PREFIX = "RETEST_OR15_5m_1m_delta"
BOT_TARGET_R = 4.0                     # the owner 2026-10-24 (c96): 4R beat 3R in 2022-24 and 2025-26 with the same max DD (was 3R, EXP-053)
BOT_RISK_USD = 600.0                   # the owner 2026-10-19: ORB only, live at 600 $ risk (500 $ from 2026-10-13; rule 17 off live)                     # EXP-053: the bot rule uses 3R (with the 15-minute exit); 2R is logged alongside


def retest_name(m, x4=False):
    return f"{RETEST_PREFIX}_{m:g}R" + ("_X4" if x4 else "")
EARLY_EXIT_MIN = 15


def retest_trades(w, D, now, final, risk_usd=None, m=2.0):
    """EXP-047 best variant, paper forward test (NOT validated). w = Ticks.window(09:30, min(now, 16:00)) with t, p, v, bv, av.
    OR = 09:30-09:45 trade-price high/low. Breakout: first completed 5-minute candle (09:30 grid, ending after 09:45, before 16:00)
    whose close is beyond the OR -> direction d. Retest: first tick after that close back at/through the broken OR edge.
    Rejection: from the 1-minute candle containing the retest, the first completed 1-minute candle that traded at/through the edge
    (after the retest) and closed back beyond it; the trade is taken ONLY if that candle's delta (ask - bid volume) points in d.
    Invalid if the opposite OR side trades before the entry, or no entry before 15:55. Stop = opposite OR side, target m x R,
    first touching tick decides, else exit at the last tick before 16:00. Size = floor(risk_usd / (risk x $1.25)) MES.
    Every step uses only ticks before `now` and candles that have closed by `now`."""
    if not len(w):
        return []
    t0 = mm.us(mm.et(D, "09:30")); now_us = min(mm.us(now), t0 + 390 * MIN_US)
    keep = w.t.to_numpy() < now_us
    t, p = w.t.to_numpy()[keep], w.p.to_numpy()[keep]
    # 2026-10-13: the Rithmic feed lags a few seconds; a candle counts as closed only once a tick at/after its end has arrived,
    # otherwise its close and delta can still change (the signal said 7846.00, the full candle closed at 7846.75).
    seen_us = int(w.t.to_numpy().max())
    dl = (w.av - w.bv).to_numpy()[keep]
    orend = t0 + 15 * MIN_US
    if now_us < orend or not (t < orend).any():
        return []
    orh, orl = p[t < orend].max(), p[t < orend].min()
    # 5-minute breakout close
    d = eu = None; last_c = np.nan
    for j in range(78):
        cs, ce = t0 + j * 5 * MIN_US, t0 + (j + 1) * 5 * MIN_US
        if ce > now_us or ce > seen_us or ce >= t0 + 390 * MIN_US:
            return []                                        # breakout not (yet) confirmed
        a, b = np.searchsorted(t, cs), np.searchsorted(t, ce)
        cl = p[b - 1] if b > a else last_c
        last_c = cl
        if ce <= orend or cl != cl:
            continue
        if cl > orh or cl < orl:
            d, eu = (1 if cl > orh else -1), ce
            break
    edge, opp = (orh, orl) if d > 0 else (orl, orh)
    k0 = int(np.searchsorted(t, eu))
    idx = np.nonzero(d * (p[k0:] - edge) <= 0)[0]
    if not len(idx):
        return []
    kt = k0 + int(idx[0])
    jj = int((t[kt] - t0) // MIN_US)
    while True:
        cs, ce = t0 + jj * MIN_US, t0 + (jj + 1) * MIN_US
        if ce >= t0 + 385 * MIN_US or ce > now_us or ce > seen_us:
            return []                                        # no entry (yet / anymore)
        a, b = int(np.searchsorted(t, max(cs, t[kt]))), int(np.searchsorted(t, ce))
        if b > a:
            if (d * (p[kt:b] - opp) <= 0).any():
                return []                                    # stop level traded before any entry: setup invalid
            pc = p[a:b]
            if (d * (pc - edge) <= 0).any() and d * (pc[-1] - edge) > 0:
                full = slice(int(np.searchsorted(t, cs)), b)
                if d * dl[full].sum() <= 0:
                    return []                                # delta filter failed: no trade today
                e = int(pc[-1]); r = int(d * (e - opp))
                if r <= 0:
                    return []
                n = int((BOT_RISK_USD if risk_usd is None else risk_usd) // (r * TICK * 5.0))
                st, ix, R = _sim(t[b:], p[b:], d, e, opp, r, m, final)
                base = dict(strategy=retest_name(m), variant=f"{m:g}R", trade_no=1, d=d, entry_us=int(ce), entry=e, stop=int(opp), risk=r,
                            target=e + d * m * r, status=st, exit_us=int(t[b + ix]) if ix >= 0 else None,
                            exit=int(p[b + ix]) if ix >= 0 else None, R=R, contracts=n, orb_high=int(orh), orb_low=int(orl),
                            retest_us=int(t[kt]), breakout_us=int(eu))
                # EXP-052 X4: if the trade is still open 15 minutes after the entry and below the entry (above for a short),
                # exit at the last trade price before entry + 15 min.
                x4 = dict(base, strategy=retest_name(m, True))
                cut = int(ce) + EARLY_EXIT_MIN * MIN_US
                x4["early_exit_us"] = cut
                if now_us >= cut:
                    jc = int(np.searchsorted(t, cut))               # ticks before the cut: t[b:jc]
                    s1, i1, _ = _sim(t[b:jc], p[b:jc], d, e, opp, r, m, False)
                    if s1 not in ("TP", "SL") and jc > b and d * (p[jc - 1] - e) < 0:
                        x4.update(status="EARLY_EXIT", exit_us=int(t[jc - 1]), exit=int(p[jc - 1]), R=float(d * (p[jc - 1] - e) / r))
                return [base, x4]
        jj += 1


# --------------------------------------------------------------------------------------------- noise-area momentum
CHECKS = list(range(29, 360, 30))        # minute index whose CLOSE is the price at 10:00, 10:30, ..., 15:30


def minute_closes(w, D):
    """Per-minute last price (ticks) of the RTH session, forward filled; NaN before the first trade. Index 0..389."""
    t0 = mm.us(mm.et(D, "09:30"))
    k = ((w.t - t0) // MIN_US).to_numpy().astype(int)
    s = pd.Series(w.p.to_numpy()).groupby(k).last()
    return s.reindex(range(390)).ffill()


def noise_sigma(inst, D, ndays=14, min_minutes=385):
    """sigma_k for the check minutes: mean over the previous `ndays` complete sessions of |close_k / open - 1|.
    Complete = trades in >= min_minutes distinct RTH minutes. Previous weekdays are scanned backwards (holidays skipped)."""
    rows, d, scanned = [], pd.Timestamp(D), 0
    while len(rows) < ndays and scanned < 40:
        d = mm.prev_weekday(d); scanned += 1
        try:
            c = mm.front_contract(inst, d)
            w = mm.Ticks(c).window(mm.et(d, "09:30"), mm.et(d, "16:00"))
        except Exception:
            continue
        if not len(w):
            continue
        t0 = mm.us(mm.et(d, "09:30"))
        if len(np.unique(((w.t - t0) // MIN_US).to_numpy())) < min_minutes:
            continue
        mc = minute_closes(w.assign(p=w.p), d)
        rows.append(np.abs(mc.to_numpy() / float(w.p.iloc[0]) - 1.0)[CHECKS])
    if len(rows) < ndays:
        return None
    return np.mean(rows, axis=0)


def noise_trades(w, D, now, final, sig, settle_ticks):
    """Noise-area momentum paper trades as of `now` (rules of c38: bands from max/min(open, previous settlement) +-sigma,
    checks at HH:00/HH:30 bar closes, exit on the opposite band / VWAP, flat at 16:00). 1 contract per signal."""
    if sig is None or not len(w):
        return []
    t0 = mm.us(mm.et(D, "09:30")); now_us = mm.us(now)
    nmin = int(min(390, max(0, (now_us - t0) // MIN_US)))           # completed minutes
    if nmin < 30:
        return []
    mc = minute_closes(w, D)
    O = float(w.p.iloc[0])
    t, p, v = w.t.to_numpy(), w.p.to_numpy(), w.v.to_numpy().astype(float)
    kk = (t - t0) // MIN_US
    cpv, cv = np.cumsum(p * v), np.cumsum(v)
    ub = max(O, settle_ticks) * (1 + sig); lb = min(O, settle_ticks) * (1 - sig)
    pos, entry, entry_us, trades = 0, 0.0, 0, []

    def close_pos(price, us_, why):
        nonlocal pos
        trades.append(dict(strategy="NOISE_MOM", variant="", trade_no=len(trades) + 1, d=pos, entry_us=entry_us, entry=entry,
                           stop=None, target=None, risk=None, status=why, exit_us=us_, exit=price, R=None))

    for ci, k in enumerate(CHECKS):
        if k + 1 > nmin:
            break
        P = float(mc.iloc[k])
        if np.isnan(P):
            continue
        idx = np.nonzero(kk <= k)[0]
        vw = cpv[idx[-1]] / max(cv[idx[-1]], 1)
        chk_us = t0 + (k + 1) * MIN_US
        new = pos
        if pos == 0:
            new = 1 if P > ub[ci] else (-1 if P < lb[ci] else 0)
        elif pos == 1:
            new = -1 if P < lb[ci] else (0 if P < max(ub[ci], vw) else 1)
        else:
            new = 1 if P > ub[ci] else (0 if P > min(lb[ci], vw) else -1)
        if new != pos:
            if pos != 0:
                close_pos(P, chk_us, "EXIT")
            if new != 0:
                entry, entry_us = P, chk_us
            pos = new
    if pos != 0:
        if final:
            close_pos(float(mc.iloc[389]), t0 + 390 * MIN_US, "SESSION_EXIT")
        else:
            trades.append(dict(strategy="NOISE_MOM", variant="", trade_no=len(trades) + 1, d=pos, entry_us=entry_us, entry=entry,
                               stop=None, target=None, risk=None, status="OPEN", exit_us=None, exit=None, R=None))
    return trades
