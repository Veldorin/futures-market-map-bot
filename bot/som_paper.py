"""som_paper.py - paper forward test of QuantLab "Session Momentum" on MNQ (EXP-064/065), called from live_bot.run_live.
Rule: first M5 candle of the NY session (09:30-09:35 ET): close > EMA(12) -> long, below -> short; entry at the open of the next candle;
stop 8 x ATR(14) (M5, Wilder); fixed 3R target (EXP-065: better than the EMA(120) trail on MNQ and MES); flat at 15:55 ET.
Size: 250 $ / risk, at least 1 MNQ (MNQ tick 0.25 = 0.50 $). Paper only: no orders. Needs a live MNQ chart in Sierra (MNQZ6.CME)."""
import json
import os

import numpy as np
import pandas as pd

import market_map as mm

HERE = os.path.dirname(os.path.abspath(__file__))
TICK, TICK_USD, COST = 0.25, 0.50, (3.0, 8.0)
K_ATR, TGT_R, RISK = 8.0, 3.0, 250.0
MAX_RISK_1 = 800.0                                                  # largest $ risk accepted for the single live MNQ


class SomPaper:
    def __init__(self, D, send, ex=None):
        self.D, self.send, self.ex = pd.Timestamp(D), send, ex     # ex: executor.Executor for MNQ (live), or None (paper only)
        self.state_p = os.path.join(HERE, "state", f"SOM_{self.D.date()}.json")
        self.st = json.load(open(self.state_p, encoding="utf-8")) if os.path.exists(self.state_p) else {"status": "WAIT"}
        self.T = None

    def save(self):
        json.dump(self.st, open(self.state_p, "w", encoding="utf-8"), indent=1)

    def _bars(self, now):
        w = self.T.window(mm.et(self.D - pd.Timedelta(days=4), "00:00"), now)
        if not len(w):
            return None
        ts = (mm.EPOCH + pd.to_timedelta(w.t.to_numpy(), unit="us")).tz_convert(mm.TZ)
        return pd.Series(w.p.to_numpy().astype(float), index=ts).resample("5min", label="left", closed="left").ohlc().dropna()

    def step(self, now):
        st = self.st["status"]
        if st in ("DONE", "NODATA") or now < mm.et(self.D, "09:35") + pd.Timedelta(seconds=5):
            return
        if self.T is None:
            self.T = mm.Ticks(mm.front_contract("MNQ", self.D.date()))
        self.T._reload()
        if st == "WAIT":
            B = self._bars(now)
            t0 = mm.et(self.D, "09:30")
            if B is None or t0 not in B.index or B.index[-1] < t0 + pd.Timedelta(minutes=5):
                if now > mm.et(self.D, "09:45"):
                    self.st["status"] = "NODATA"; self.save()
                    self.send(f"⚠️ **Session Momentum (MNQ, papír):** nincs friss MNQ-adat 09:30–09:40 ET-re. Nyiss egy MESZ6 mellé MNQZ6.CME chartot "
                              f"a Sierrában, hogy a papírteszt fusson.")
                return
            c, h, l = B.close, B.high, B.low
            ema12 = c.ewm(span=12, adjust=False).mean()
            tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
            d = 1 if c[t0] > ema12[t0] else -1 if c[t0] < ema12[t0] else 0
            if not d:
                self.st["status"] = "DONE"; self.save(); return
            e = float(B.open[t0 + pd.Timedelta(minutes=5)]); sd = K_ATR * float(atr[t0])
            # 2026-10-26 (c101): live only once the account cushion is >= $4,000 (the executor exists only then), and then the
            # smallest size, 1 MNQ, as long as its risk stays under MAX_RISK_1 (wide-ATR days are skipped)
            n_live = 1 if sd * TICK_USD <= MAX_RISK_1 else 0
            n = max(1, n_live)                                      # paper size: at least 1 MNQ
            self.st.update(status="OPEN", d=d, entry=e, sd=sd, stop=e - d * sd, target=e + d * TGT_R * sd, n=n,
                           entry_us=mm.us(t0 + pd.Timedelta(minutes=5)), live=False)
            live_txt = "PAPÍR"
            if self.ex is not None:
                if n_live == 0:
                    live_txt = f"PAPÍR — élesben nem lépek be: 1 MNQ kockázata {sd * TICK_USD:,.0f} $ > {MAX_RISK_1:.0f} $"
                elif now > mm.et(self.D, "09:38"):
                    live_txt = "PAPÍR — késői jel (bot-újraindulás), élesben nem lépek be"
                else:
                    ok, msg = self.ex.enter(self.D.date(), d, n_live, (e - d * sd) * TICK, (e + d * TGT_R * sd) * TICK,
                                            f"SOM{self.D:%m%d}", strat="SOM", max_entries=1)
                    self.st["live"] = ok; self.st["n"] = n_live if ok else n
                    live_txt = f"ÉLES ✅ {msg}" if ok else f"ÉLES ⛔ {msg}"
            self.save()
            self.send(f"{'📣' if self.st['live'] else '📝'} **SESSION MOMENTUM — MNQ — {'LONG' if d > 0 else 'SHORT'}** ({live_txt}) 09:35 ET\n"
                      f"Belépő: {e * TICK:.2f} · Stop (8 ATR): {(e - d * sd) * TICK:.2f} · Cél 3R: {(e + d * TGT_R * sd) * TICK:.2f} · "
                      f"{self.st['n']} MNQ ≈ {self.st['n'] * sd * TICK_USD:,.0f} $ kockázat · zárás legkésőbb 15:55 ET")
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
                ex, why = (s["stop"], "STOP") if i_s <= i_t else (s["target"], "CÉL 3R")
            elif now >= mm.et(self.D, "15:55"):
                ex, why = float(p[-1]), "15:55 zárás"
            else:
                return
            gross = d * (ex - s["entry"]); mild = s["n"] * (gross - COST[0]) * TICK_USD; cons = s["n"] * (gross - COST[1]) * TICK_USD
            if s.get("live") and self.ex is not None:
                tag = f"SOM{self.D:%m%d}"
                self.ex._day(self.D.date())["open"].setdefault(tag, dict(tag=tag, d=d, qty=s["n"]))   # also after a restart
                if why == "15:55 zárás":
                    ok, msg = self.ex.flatten(self.D.date(), "Session Momentum 15:55", tag)
                    self.send(f"🤖 **AUTOMATA SESSION MOMENTUM {'✅' if ok else '⛔'}** {msg}")
                else:                                                # the OCO bracket at the broker closed it
                    self.ex.closed(self.D.date(), mild, tag)
            s.update(status="DONE", exit=ex, why=why, R=gross / s["sd"], mild=mild); self.save()
            path = os.path.join(HERE, "forward_som_log.csv"); new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("date,direction,entry,stop,target,exit,why,R,contracts,usd_mild,usd_cons\n")
                fh.write(f"{self.D.date()},{'LONG' if d > 0 else 'SHORT'},{s['entry'] * TICK:.2f},{s['stop'] * TICK:.2f},{s['target'] * TICK:.2f},"
                         f"{ex * TICK:.2f},{why},{gross / s['sd']:.3f},{s['n']},{mild:.2f},{cons:.2f}\n")
            self.send(f"{'✅' if mild > 0 else '❌'} **SESSION MOMENTUM lezárva ({'éles' if s.get('live') else 'papír'})** —{'LONG' if d > 0 else 'SHORT'} {s['entry'] * TICK:.2f} → {ex * TICK:.2f} "
                      f"({why}, {gross / s['sd']:+.2f} R) · {s['n']} MNQ ≈ ${mild:+,.2f} (enyhe költséggel)")
