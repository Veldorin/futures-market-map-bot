"""od_live.py - Opening Drive, MNQ (the owner 2026-11-17: built like Williams - paper below the cushion gate, half size live above it).
Research: batch1.py (2022-06..2026-09, MNQ 2R exit: +0.135 / +0.252 R, t 2.67; not BH-significant in the 20-test batch) and
od_gate.py (150K eval sim with the live set + open-risk cap: 0% bust with or without the gate).
Rule: OR = 09:30-09:45 ET high H / low L, open O = first trade, C = last trade before 09:45. If |C - O| >= 0.6 x (H - L): direction =
sign(C - O), entry at market at 09:45, stop = L (long) / H (short), target 2R, else flat 15:55 ET. One trade per day.
Size: risk = bot risk x mult (0.5) / stop distance; LIVE only while the account cushion >= gate (4,000 $), else paper."""
import json
import os

import numpy as np
import pandas as pd

import market_map as mm

HERE = os.path.dirname(os.path.abspath(__file__))
PV = {"MES": 1.25, "MNQ": 0.50}
TICK = 0.25


class OpeningDriveLive:
    def __init__(self, inst, D, send, ex=None, risk_fn=None, cushion_fn=None, frac=0.6, mult=0.5, gate=4000.0):
        self.inst, self.D, self.send, self.ex = inst, pd.Timestamp(D), send, ex
        self.risk_fn, self.cushion_fn, self.frac, self.mult, self.gate = risk_fn, cushion_fn, frac, mult, gate
        self.tag = f"ODN{self.D:%m%d}"; self.strat = "ODN"            # executor.strat_of -> ODN
        self.state_p = os.path.join(HERE, "state", f"OD_{inst}_{self.D.date()}.json")
        self.st = json.load(open(self.state_p, encoding="utf-8")) if os.path.exists(self.state_p) else {"status": "WAIT"}
        self.T = None

    def save(self):
        json.dump(self.st, open(self.state_p, "w", encoding="utf-8"), indent=1)

    def step(self, now):
        st = self.st["status"]
        if st in ("DONE", "NODATA") or now < mm.et(self.D, "09:45"):
            return
        if self.T is None:
            self.T = mm.Ticks(mm.front_contract(self.inst, self.D.date()))
        self.T._reload()
        name = f"OPENING DRIVE {self.inst}"
        if st == "WAIT":
            w = self.T.window(mm.et(self.D, "09:30"), mm.et(self.D, "09:45"))
            if len(w) < 100:
                self.st["status"] = "NODATA"; self.save()
                self.send(f"⚠️ **{name}:** hiányos adat 09:30–09:45 ET között, ma kimarad."); return
            p = w.p.to_numpy().astype(float); O, C, H, L = p[0], p[-1], p.max(), p.min()
            if H <= L or abs(C - O) < self.frac * (H - L):
                self.st.update(status="DONE", why="nincs drive"); self.save()
                self.send(f"📝 **{name}:** ma nincs trade — az első 15 perc mozgása {abs(C - O) * TICK:.2f} pont, "
                          f"a sáv {self.frac:.0%}-a ({self.frac * (H - L) * TICK:.2f} pont) alatt."); return
            d = 1 if C > O else -1; stop = L if d > 0 else H                 # as in batch1.py: stop = the opposite 15-minute extreme
            w2 = self.T.window(mm.et(self.D, "09:45"), now)
            px = float(w2.p.iloc[-1]) if len(w2) else C
            risk_t = abs(px - stop); tgt = px + d * 2 * risk_t
            self.st.update(status="OPEN", d=d, entry=px, stop=stop, target=tgt, live=False, n=0, t_in=str(now))
            cush = self.cushion_fn() if self.cushion_fn else None
            if now > mm.et(self.D, "09:48"):
                txt = "PAPÍR — késői jel (újraindítás után), élesben nem lépek be"
            elif risk_t < 8 or d * (px - stop) <= 0:
                txt = "PAPÍR — a stop túl közel van"
            elif self.ex is None:
                txt = "PAPÍR"
            elif cush is None or cush < self.gate:
                txt = f"PAPÍR — a párna ({0 if cush is None else cush:,.0f} $) a {self.gate:,.0f} $-os élesítési küszöb alatt"
            else:
                n = int(float(self.risk_fn()) * self.mult // (risk_t * PV[self.inst])) if self.risk_fn else 0
                if n <= 0:
                    txt = "PAPÍR — a stop túl széles a mai kockázathoz (0 kontraktus)"
                else:
                    ok, msg = self.ex.enter(self.D.date(), d, n, stop * TICK, tgt * TICK, self.tag, strat=self.strat, max_entries=1,
                                            risk_usd_per_contract=risk_t * PV[self.inst])
                    self.st.update(live=ok, n=n); txt = f"ÉLES {'✅' if ok else '⛔'} {msg}"
            self.save()
            self.send(f"{'📣' if self.st['live'] else '📝'} **{name} — {'LONG' if d > 0 else 'SHORT'}** ({txt}) 09:45 ET\n"
                      f"Első 15 perc: nyitó {O * TICK:.2f} → {C * TICK:.2f} (sáv {L * TICK:.2f}–{H * TICK:.2f}) · Belépő ~{px * TICK:.2f} · "
                      f"Stop {stop * TICK:.2f} · Cél 2R {tgt * TICK:.2f} · zárás legkésőbb 15:55 ET")
            return
        if st == "OPEN":
            s = self.st; d = s["d"]
            w = self.T.window(pd.Timestamp(s["t_in"]), min(now, mm.et(self.D, "15:55")))
            if not len(w):
                return
            p = w.p.to_numpy().astype(float)
            hs = np.nonzero(d * (p - s["stop"]) <= 0)[0]; ht = np.nonzero(d * (p - s["target"]) >= 0)[0]
            first_s = hs[0] if len(hs) else None; first_t = ht[0] if len(ht) else None
            if first_s is not None and (first_t is None or first_s <= first_t):
                ex_px, why = s["stop"], "STOP"
            elif first_t is not None:
                ex_px, why = s["target"], "CÉL 2R"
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
            path = os.path.join(HERE, "forward_od_log.csv"); new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("date,inst,direction,entry,stop,target,exit,why,R,contracts,live\n")
                fh.write(f"{self.D.date()},{self.inst},{'LONG' if d > 0 else 'SHORT'},{s['entry'] * TICK:.2f},{s['stop'] * TICK:.2f},"
                         f"{s['target'] * TICK:.2f},{ex_px * TICK:.2f},{why},{R:.3f},{s['n']},{int(bool(s.get('live')))}\n")
            self.send(f"{'✅' if R > 0 else '❌'} **{name} lezárva ({'éles' if s.get('live') else 'papír'})** — "
                      f"{'LONG' if d > 0 else 'SHORT'} {s['entry'] * TICK:.2f} → {ex_px * TICK:.2f} ({why}, {R:+.2f} R jel szerint)")
