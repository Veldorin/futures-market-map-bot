"""williams_live.py - Williams volatility breakout, MES and MNQ (the owner 2026-11-13: live with risk-managed sizing).
Research: batch2.py / williams_check.py (2022-06..2026-09, k=0.5: MES +0.165/+0.105R, MNQ +0.167/+0.095R, every year positive on both,
k 0.3-0.7 all positive, placebo random direction beaten 500/500). Sizing: williams_gate.py (150K eval sim 0% bust).
Rule: up = today's 09:30 open + 0.5 x previous RTH range, dn = open - 0.5 x range. The first touch between 09:31 and 14:00 ET gives the
direction; entry at market, stop = today's open, flat 15:55 ET. One trade per instrument per day.
Size: risk = bot risk x mult (0.5) / stop distance; LIVE only while the account cushion >= gate (4,000 $), else paper."""
import json
import os

import numpy as np
import pandas as pd

import market_map as mm

HERE = os.path.dirname(os.path.abspath(__file__))
PV = {"MES": 1.25, "MNQ": 0.50}                                     # $ per tick per contract
TICK = 0.25


class WilliamsLive:
    def __init__(self, inst, D, send, ex=None, risk_fn=None, cushion_fn=None, k=0.5, mult=0.5, gate=4000.0):
        self.inst, self.D, self.send, self.ex = inst, pd.Timestamp(D), send, ex
        self.risk_fn, self.cushion_fn, self.k, self.mult, self.gate = risk_fn, cushion_fn, k, mult, gate
        self.tag = f"WIL{inst[1]}{self.D:%m%d}"                      # WILE (MES) / WILN (MNQ): strat_of -> WILE / WILN
        self.strat = self.tag[:4]
        self.state_p = os.path.join(HERE, "state", f"WIL_{inst}_{self.D.date()}.json")
        self.st = json.load(open(self.state_p, encoding="utf-8")) if os.path.exists(self.state_p) else {"status": "WAIT"}
        self.T = None

    def save(self):
        json.dump(self.st, open(self.state_p, "w", encoding="utf-8"), indent=1)

    def _prev_range(self):
        P = self.D
        for _ in range(5):                                          # last weekday with RTH ticks (skips holidays)
            P = mm.prev_weekday(P)
            w = self.T.window(mm.et(P, "09:30"), mm.et(P, "16:00"))
            if len(w) > 1000:
                return float(w.p.max() - w.p.min())
        return None

    def step(self, now):
        st = self.st["status"]
        if st in ("DONE", "NODATA") or now < mm.et(self.D, "09:31"):
            return
        if self.T is None:
            self.T = mm.Ticks(mm.front_contract(self.inst, self.D.date()))
        self.T._reload()
        name = f"WILLIAMS {self.inst}"
        if st == "WAIT":
            if "up" not in self.st:
                rng = self._prev_range()
                w0 = self.T.window(mm.et(self.D, "09:30"), mm.et(self.D, "09:31"))
                if rng is None or not len(w0):
                    self.st["status"] = "NODATA"; self.save()
                    self.send(f"⚠️ **{name}:** hiányzik a tegnapi range vagy a mai nyitóár a Sierrából, ma kimarad."); return
                op = float(w0.p.iloc[0])
                self.st.update(open=op, rng=rng, up=op + self.k * rng, dn=op - self.k * rng); self.save()
            op, up, dn = self.st["open"], self.st["up"], self.st["dn"]
            w = self.T.window(mm.et(self.D, "09:31"), min(now, mm.et(self.D, "14:00")))
            if len(w):
                p = w.p.to_numpy().astype(float); hit = np.nonzero((p >= up) | (p <= dn))[0]
                if len(hit):
                    j = int(hit[0]); d = 1 if p[j] >= up else -1
                    t_hit = mm.EPOCH + pd.Timedelta(microseconds=int(w.t.iloc[j]))
                    px = float(p[-1]); risk_t = abs(px - op)
                    self.st.update(status="OPEN", d=d, entry=px, stop=op, live=False, n=0, t_hit=str(t_hit))
                    txt = "PAPÍR"
                    cush = self.cushion_fn() if self.cushion_fn else None
                    if (now - t_hit).total_seconds() > 180:
                        txt = "PAPÍR — késői jel (újraindítás után), élesben nem lépek be"
                    elif risk_t < 8 or d * (px - op) <= 0:
                        txt = "PAPÍR — a stop (nyitóár) túl közel van"
                    elif self.ex is None:
                        txt = "PAPÍR"
                    elif cush is None or cush < self.gate:
                        txt = f"PAPÍR — a párna ({0 if cush is None else cush:,.0f} $) a {self.gate:,.0f} $-os élesítési küszöb alatt"
                    else:
                        n = int(float(self.risk_fn()) * self.mult // (risk_t * PV[self.inst])) if self.risk_fn else 0
                        if n <= 0:
                            txt = "PAPÍR — a stop túl széles a mai kockázathoz (0 kontraktus)"
                        else:
                            tgt = px + d * 20 * risk_t                    # no target in the rule: a far OCO limit, the 15:55 close ends it
                            ok, msg = self.ex.enter(self.D.date(), d, n, op * TICK, tgt * TICK, self.tag, strat=self.strat, max_entries=1,
                                                    risk_usd_per_contract=risk_t * PV[self.inst])
                            self.st.update(live=ok, n=n); txt = f"ÉLES {'✅' if ok else '⛔'} {msg}"
                    self.save()
                    self.send(f"{'📣' if self.st['live'] else '📝'} **{name} — {'LONG' if d > 0 else 'SHORT'}** ({txt}) {t_hit.tz_convert(mm.TZ):%H:%M} ET\n"
                              f"Nyitó {op * TICK:.2f} ± 0,5 × tegnapi range ({self.st['rng'] * TICK:.2f} pont) → kitörés "
                              f"{(up if d > 0 else dn) * TICK:.2f} · Belépő ~{px * TICK:.2f} · Stop (mai nyitó) {op * TICK:.2f} · zárás 15:55 ET")
                    return
            if now >= mm.et(self.D, "14:00"):
                self.st["status"] = "DONE"; self.save()
                self.send(f"📝 **{name}:** ma nincs trade — 14:00 ET-ig nem érte el a ±0,5 × range szintet "
                          f"({self.st['dn'] * TICK:.2f} / {self.st['up'] * TICK:.2f}).")
            return
        if st == "OPEN":
            s = self.st; d = s["d"]
            t0 = pd.Timestamp(s["t_hit"])
            w = self.T.window(t0, min(now, mm.et(self.D, "15:55")))
            if not len(w):
                return
            p = w.p.to_numpy().astype(float)
            hit = np.nonzero(d * (p - s["stop"]) <= 0)[0]
            if len(hit):
                ex_px, why = s["stop"], "STOP (mai nyitó)"
            elif now >= mm.et(self.D, "15:55"):
                ex_px, why = float(p[-1]), "15:55 zárás"
            else:
                return
            if s.get("live") and self.ex is not None:
                self.ex._day(self.D.date())["open"].setdefault(self.tag, dict(tag=self.tag, d=d, qty=s["n"]))
                if why == "15:55 zárás":
                    ok, msg = self.ex.flatten(self.D.date(), f"{name} 15:55", self.tag)
                    self.send(f"🤖 **AUTOMATA {name} {'✅' if ok else '⛔'}** {msg}")
                else:
                    self.ex.closed(self.D.date(), 0.0, self.tag)
            risk_t = abs(s["entry"] - s["stop"]); R = d * (ex_px - s["entry"]) / risk_t if risk_t else 0.0
            s.update(status="DONE", exit=ex_px, why=why, R=R); self.save()
            path = os.path.join(HERE, "forward_williams_log.csv"); new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("date,inst,direction,entry,stop,exit,why,R,contracts,live\n")
                fh.write(f"{self.D.date()},{self.inst},{'LONG' if d > 0 else 'SHORT'},{s['entry'] * TICK:.2f},{s['stop'] * TICK:.2f},"
                         f"{ex_px * TICK:.2f},{why},{R:.3f},{s['n']},{int(bool(s.get('live')))}\n")
            self.send(f"{'✅' if R > 0 else '❌'} **{name} lezárva ({'éles' if s.get('live') else 'papír'})** — "
                      f"{'LONG' if d > 0 else 'SHORT'} {s['entry'] * TICK:.2f} → {ex_px * TICK:.2f} ({why}, {R:+.2f} R jel szerint)")
