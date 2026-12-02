"""pmr_live.py - premarket range breakout on MNQ (EXP-071 / c90 best variant + c109/c110 filters), called from live_bot.run_live.
Rule: premarket range = high / low of 08:00-09:30 ET (5-minute bars 08:00..09:25); the first 5-minute RTH candle that CLOSES outside it
gives the direction, entry at its close. Taken only if (1) that candle ends by 09:45 ET and (2) the break goes in the direction of the
opening gap (09:30 open vs the previous RTH close). Stop = 2 x the candle (entry to its far end), target 4R, flat at 15:55 ET.
Size: 1 MNQ. Live only when an executor is passed (cushion gate decided by the caller); otherwise paper."""
import json
import os

import numpy as np
import pandas as pd

import market_map as mm

HERE = os.path.dirname(os.path.abspath(__file__))
TICK, TICK_USD, COST = 0.25, 0.50, (3.0, 8.0)
STOP_MULT, TGT_R = 2.0, 4.0


class PmrLive:
    def __init__(self, D, send, ex=None, n=1, risk_fn=None, adx_min=0, gap_filter=True, min1_tol=0.0):
        self.min1_tol = min1_tol
        # 2026-11-16 (the owner approved): gap_filter False = also take breakouts AGAINST the opening gap. The sim list behind the approved
        # set (EXP-071, 302 trades) had them; gap-with 179 trades +0.38/+0.45R, gap-against 123 trades +0.36/+0.34R (pmr_mismatch.py).
        self.gap_filter = gap_filter
        self.D, self.send, self.ex, self.n = pd.Timestamp(D), send, ex, n
        self.risk_fn = risk_fn                                      # the owner 2026-10-29: $ risk per trade (dynamic sizing); None -> n MNQ
        self.adx_min = adx_min                                      # the owner 2026-10-30: no trade below this 5m ADX(14) at the signal candle
        self.state_p = os.path.join(HERE, "state", f"PMR_{self.D.date()}.json")
        self.st = json.load(open(self.state_p, encoding="utf-8")) if os.path.exists(self.state_p) else {"status": "WAIT"}
        self.T = None
        self._hist = None                                          # 2026-11-09: cached 5m bars for the ADX (see warm_adx)
        if self.adx_min and self.st.get("status") == "WAIT":
            try:
                self.warm_adx()
            except Exception:
                self._hist = None

    def warm_adx(self, now=None):
        """2026-11-09 (the owner: enter faster): the ADX over 10 days of ticks took ~19 s at the signal and delayed the order.
        Build the 5-minute bars once, when the session is created (09:25 ET), up to the last completed 5-minute boundary;
        at the signal only the bars after it are added. Same bars, same result."""
        if self.T is None:
            self.T = mm.Ticks(mm.front_contract("MNQ", self.D.date()))
        self.T._reload()
        cut = (now if now is not None else pd.Timestamp.now(tz=mm.TZ)).floor("5min")
        w = self.T.window(cut - pd.Timedelta(days=10), cut)
        if not len(w):
            return
        ts = (mm.EPOCH + pd.to_timedelta(w.t.to_numpy(), unit="us")).tz_convert(mm.TZ)
        self._hist = (pd.Series(w.p.to_numpy().astype(float), index=ts).resample("5min", label="left", closed="left").ohlc().dropna(), cut)

    def _yahoo_range(self):
        """(H, L, previous RTH close) in ticks from Yahoo MNQ=F 1-minute bars: H/L of 08:00-09:30 ET today (>= 80 of 90 bars),
        previous close = last close before 16:00 ET of the previous weekday. None if Yahoo fails or is incomplete."""
        try:
            import urllib.request
            u = "https://query1.finance.yahoo.com/v8/finance/chart/MNQ=F?interval=1m&range=5d&includePrePost=true"
            r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=20))
            res = r["chart"]["result"][0]; q = res["indicators"]["quote"][0]
            y = pd.DataFrame(dict(h=q["high"], l=q["low"], c=q["close"]),
                             index=pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(mm.TZ)).dropna()
            w = y[(y.index >= mm.et(self.D, "08:00")) & (y.index < mm.et(self.D, "09:30"))]
            p = y[y.index < mm.et(mm.prev_weekday(self.D), "16:00")]
            if len(w) < 80 or not len(p):
                return None
            return round(w.h.max() / TICK), round(w.l.min() / TICK), round(p.c.iloc[-1] / TICK)
        except Exception:
            return None

    def save(self):
        json.dump(self.st, open(self.state_p, "w", encoding="utf-8"), indent=1)

    def _bars(self, a, b):
        w = self.T.window(a, b)
        if not len(w):
            return None
        ts = (mm.EPOCH + pd.to_timedelta(w.t.to_numpy(), unit="us")).tz_convert(mm.TZ)
        return pd.Series(w.p.to_numpy().astype(float), index=ts).resample("5min", label="left", closed="left").ohlc().dropna()

    def adx(self, end):
        """Wilder ADX(14) of the 5-minute bars (all hours, last 10 days) at the bar that ends at `end`; None without data."""
        if self._hist is not None and self._hist[1] <= end:          # fast path: cached bars + the few new ones
            hb, cut = self._hist
            nb = self._bars(cut, end)
            b = pd.concat([hb[hb.index >= end - pd.Timedelta(days=10)], nb]) if nb is not None else hb[hb.index >= end - pd.Timedelta(days=10)]
            b = b[~b.index.duplicated(keep="last")]
        else:
            w = self.T.window(end - pd.Timedelta(days=10), end)
            if not len(w):
                return None
            ts = (mm.EPOCH + pd.to_timedelta(w.t.to_numpy(), unit="us")).tz_convert(mm.TZ)
            b = pd.Series(w.p.to_numpy().astype(float), index=ts).resample("5min", label="left", closed="left").ohlc().dropna()
        if len(b) < 100:
            return None
        h, l, c = b.high, b.low, b.close
        up, dn = h.diff(), -l.diff()
        pdm, ndm = up.where((up > dn) & (up > 0), 0.0), dn.where((dn > up) & (dn > 0), 0.0)
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        a = 1 / 14
        pdi, ndi = pdm.ewm(alpha=a, adjust=False).mean(), ndm.ewm(alpha=a, adjust=False).mean()
        dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
        return float(dx.ewm(alpha=a, adjust=False).mean().iloc[-1])

    def step(self, now):
        st = self.st["status"]
        if st in ("DONE", "NODATA", "NOTRADE") or now < mm.et(self.D, "09:35") + pd.Timedelta(seconds=5):
            return
        if self.T is None:
            self.T = mm.Ticks(mm.front_contract("MNQ", self.D.date()))
        self.T._reload()
        t0 = mm.et(self.D, "09:30")
        if st == "WAIT":
            if now > mm.et(self.D, "09:50"):
                # 2026-11-12: the "no breakout by 09:45" message was never sent, because this late-start branch fired first.
                # If the step already ran inside the window today, it is a normal no-trade day -> say so; else a silent late start.
                if self.st.get("seen"):
                    self.send("📝 **Premarket range (MNQ):** ma nincs trade — 09:45-ig nem zárt gyertya a range-en kívül.")
                self.st["status"] = "NOTRADE"; self.save(); return
            if not self.st.get("seen"):
                self.st["seen"] = True; self.save()
            pre = self._bars(mm.et(self.D, "08:00"), t0)
            B = self._bars(t0, now)
            prev = self.T.last_before(mm.et(mm.prev_weekday(self.D), "16:00"))
            H = L = pc = None; src = ""
            # 2026-11-12 (the owner): if Sierra missed part of 08:00-09:30 (started late), take the range (and the previous close) from Yahoo
            if pre is None or len(pre) < 18 or pre.index.min() > mm.et(self.D, "08:05") or not prev:
                y = self._yahoo_range()
                if y is not None:
                    H, L, ypc = y
                    pc = float(prev[0]) if prev else ypc
                    src = " ⚠️ range Yahoo MNQ=F adatból (a Sierra-adat hiányos volt)"
                    if not self.st.get("yahoo_warned"):
                        self.st["yahoo_warned"] = True; self.save()
                        self.send(f"⚠️ **Premarket range (MNQ):** a Sierra 08:00–09:30 adata hiányos, a range-et a Yahoo-ból vettem: "
                                  f"{L * TICK:.2f}–{H * TICK:.2f}.")
            elif pre is not None:
                H, L, pc = float(pre.high.max()), float(pre.low.min()), float(prev[0])
            if H is None or B is None or pc is None:
                if now > mm.et(self.D, "09:45"):
                    self.st["status"] = "NODATA"; self.save()
                    self.send("⚠️ **Premarket range (MNQ):** hiányos MNQ-adat 08:00–09:45 ET között (Sierra és Yahoo is), ma kimarad.")
                return
            o930 = float(B.open.iloc[0])
            done = B[B.index + pd.Timedelta(minutes=5) <= now.floor("min")]          # completed candles only
            for ts, r in done.iterrows():
                if r.close > H or r.close < L:
                    d = 1 if r.close > H else -1
                    end = ts + pd.Timedelta(minutes=5)
                    gap = np.sign(o930 - pc) * d
                    if end > mm.et(self.D, "09:45") or (self.gap_filter and gap <= 0):
                        why = "a kitörés 09:45 után jött" if end > mm.et(self.D, "09:45") else "a kitörés a gap ellen ment"
                        self.st["status"] = "NOTRADE"; self.save()
                        self.send(f"📝 **Premarket range (MNQ):** ma nincs trade — {why} ({'LONG' if d > 0 else 'SHORT'} {end:%H:%M} ET).")
                        return
                    if self.adx_min:
                        adx = self.adx(end)
                        if adx is None or adx < self.adx_min:
                            self.st["status"] = "NOTRADE"; self.save()
                            self.send(f"📝 **Premarket range (MNQ):** ma nincs trade — ADX {'nincs adat' if adx is None else f'{adx:.1f}'} < {self.adx_min} "
                                      f"({'LONG' if d > 0 else 'SHORT'} {end:%H:%M} ET).")
                            return
                    e = float(r.close); cand = abs(e - (r.low if d > 0 else r.high)); sd = max(STOP_MULT * cand, 2.0)
                    stop, tgt = e - d * sd, e + d * TGT_R * sd
                    if self.risk_fn is not None:                    # size = risk / (stop distance in $ per MNQ); 0 -> paper only
                        self.n = int(float(self.risk_fn()) // (sd * TICK_USD))
                        # 2026-11-18 (the owner: "csinálj amit jónak látsz"; pmr_min1.py): 1 MNQ when the stop is at most min1_tol x the
                        # budget (tol 1.25: 0% bust from 2,241 and 1,000 cushion, pass 99%/99% vs 99%/98%; tol 1.5 lowered the pass rate)
                        if self.n == 0 and self.min1_tol and sd * TICK_USD <= self.min1_tol * float(self.risk_fn()):
                            self.n = 1
                    self.st.update(status="OPEN", d=d, entry=e, sd=sd, stop=stop, target=tgt, entry_us=mm.us(end), live=False, n=self.n)
                    txt = "PAPÍR"
                    if self.ex is not None and self.n <= 0:
                        txt = "PAPÍR — a stop túl széles a mai kockázathoz (0 MNQ)"; self.st["n"] = 1
                    elif self.ex is not None:
                        if now > end + pd.Timedelta(minutes=3):
                            txt = "PAPÍR — késői jel, élesben nem lépek be"
                        else:
                            ok, msg = self.ex.enter(self.D.date(), d, self.n, stop * TICK, tgt * TICK, f"PMR{self.D:%m%d}",
                                                    strat="PMR", max_entries=1, risk_usd_per_contract=sd * TICK_USD)
                            self.st["live"] = ok
                            txt = f"ÉLES ✅ {msg}" if ok else f"ÉLES ⛔ {msg}"
                    self.save()
                    self.send(f"{'📣' if self.st['live'] else '📝'} **PREMARKET RANGE — MNQ — {'LONG' if d > 0 else 'SHORT'}** ({txt}) {end:%H:%M} ET\n"
                              f"Range 08:00–09:30: {L * TICK:.2f}–{H * TICK:.2f} · gap {'fel' if o930 > pc else 'le'} · Belépő {e * TICK:.2f} · "
                              f"Stop (2× gyertya) {stop * TICK:.2f} · Cél 4R {tgt * TICK:.2f} · {self.n} MNQ ≈ {self.n * sd * TICK_USD:,.0f} $ kockázat · zárás 15:55 ET")
                    return
            if now > mm.et(self.D, "09:50"):
                self.st["status"] = "NOTRADE"; self.save()
                self.send("📝 **Premarket range (MNQ):** ma nincs trade — 09:45-ig nem zárt gyertya a range-en kívül.")
            return
        if st == "OPEN":
            s = self.st; d = s["d"]
            w = self.T.window(mm.EPOCH + pd.Timedelta(microseconds=s["entry_us"]), min(now, mm.et(self.D, "15:55")))
            if not len(w):
                return
            p = w.p.to_numpy().astype(float)
            hit_s = np.nonzero(d * (p - s["stop"]) <= 0)[0]; hit_t = np.nonzero(d * (p - s["target"]) >= 0)[0]
            i_s = hit_s[0] if len(hit_s) else 10**12; i_t = hit_t[0] if len(hit_t) else 10**12
            if i_s < 10**12 or i_t < 10**12:
                ex, why = (s["stop"], "STOP") if i_s <= i_t else (s["target"], "CÉL 4R")
            elif now >= mm.et(self.D, "15:55"):
                ex, why = float(p[-1]), "15:55 zárás"
            else:
                return
            gross = d * (ex - s["entry"]); mild = s["n"] * (gross - COST[0]) * TICK_USD
            if s.get("live") and self.ex is not None:
                tag = f"PMR{self.D:%m%d}"
                self.ex._day(self.D.date())["open"].setdefault(tag, dict(tag=tag, d=d, qty=s["n"]))
                if why == "15:55 zárás":
                    ok, msg = self.ex.flatten(self.D.date(), "Premarket range 15:55", tag)
                    self.send(f"🤖 **AUTOMATA PREMARKET RANGE {'✅' if ok else '⛔'}** {msg}")
                else:
                    self.ex.closed(self.D.date(), mild, tag)
            s.update(status="DONE", exit=ex, why=why, R=gross / s["sd"], mild=mild); self.save()
            path = os.path.join(HERE, "forward_pmr_log.csv"); new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("date,direction,entry,stop,target,exit,why,R,contracts,usd_mild,live\n")
                fh.write(f"{self.D.date()},{'LONG' if d > 0 else 'SHORT'},{s['entry'] * TICK:.2f},{s['stop'] * TICK:.2f},{s['target'] * TICK:.2f},"
                         f"{ex * TICK:.2f},{why},{gross / s['sd']:.3f},{s['n']},{mild:.2f},{int(bool(s.get('live')))}\n")
            self.send(f"{'✅' if mild > 0 else '❌'} **PREMARKET RANGE lezárva ({'éles' if s.get('live') else 'papír'})** — "
                      f"{'LONG' if d > 0 else 'SHORT'} {s['entry'] * TICK:.2f} → {ex * TICK:.2f} ({why}, {gross / s['sd']:+.2f} R) · "
                      f"{s['n']} MNQ ≈ ${mild:+,.2f} (enyhe költséggel)")
