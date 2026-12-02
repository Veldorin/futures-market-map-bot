"""tom_paper.py - Turn-of-month long, PAPER ONLY (the owner 2026-11-23: "berakhatod").
Research: batch3.py (pre-registered, 2022-06..2026-09): MES +0.071 / +0.160 R (t 2.08, 4/5 years +), MNQ +0.128 / +0.175 R (t 1.75, 5/5),
long-every-day baseline only +0.01..+0.05 R. Did NOT pass the 12-test BH threshold -> paper forward test, no orders.
Rule: on the last trading day of the month and the first 3 trading days -> long at the first price from 09:31 ET, stop = entry - 1 %,
flat 15:55 ET. One paper trade per instrument per day. Log: forward_tom_log.csv."""
import json
import os

import numpy as np
import pandas as pd

import market_map as mm

HERE = os.path.dirname(os.path.abspath(__file__))
TICK = 0.25
PV = {"MES": 1.25, "MNQ": 0.50}
NYSE_HOLIDAYS = {"2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
                 "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"}


def trading_days(month):
    d = pd.date_range(month.to_timestamp(), month.to_timestamp(how="end").normalize(), freq="B")
    return [x for x in d if str(x.date()) not in NYSE_HOLIDAYS]


def is_tom(D):
    D = pd.Timestamp(pd.Timestamp(D).date())
    days = trading_days(D.to_period("M"))
    return bool(days) and (D in days[:3] or D == days[-1])


class TurnOfMonthPaper:
    def __init__(self, inst, D, send):
        self.inst, self.D, self.send = inst, pd.Timestamp(D), send
        self.state_p = os.path.join(HERE, "state", f"TOM_{inst}_{self.D.date()}.json")
        self.st = json.load(open(self.state_p, encoding="utf-8")) if os.path.exists(self.state_p) else {
            "status": "WAIT" if is_tom(self.D) else "OFF"}
        self.T = None

    def save(self):
        json.dump(self.st, open(self.state_p, "w", encoding="utf-8"), indent=1)

    def step(self, now):
        st = self.st["status"]
        if st in ("OFF", "DONE", "NODATA") or now < mm.et(self.D, "09:31"):
            return
        if self.T is None:
            self.T = mm.Ticks(mm.front_contract(self.inst, self.D.date()))
        self.T._reload()
        name = f"HÓNAPFORDULÓ {self.inst}"
        if st == "WAIT":
            w = self.T.window(mm.et(self.D, "09:31"), min(now, mm.et(self.D, "09:40")))
            if not len(w):
                if now >= mm.et(self.D, "09:40"):
                    self.st["status"] = "NODATA"; self.save()
                return
            e = float(w.p.iloc[0]); stop = round((e - 0.01 * e * 1.0))           # in ticks
            self.st.update(status="OPEN", entry=e, stop=stop); self.save()
            self.send(f"📝 **{name} — LONG (PAPÍR, nem kereskedünk rá)** 09:31 ET · Belépő ~{e * TICK:.2f} · Stop (−1%) {stop * TICK:.2f}"
                      f" · zárás 15:55 ET\nA hónap utolsó / első 3 kereskedési napja (batch3: +0,16 R holdout, még nem bizonyított élőben).")
            return
        if st == "OPEN":
            s = self.st
            w = self.T.window(mm.et(self.D, "09:31"), min(now, mm.et(self.D, "15:55")))
            if not len(w):
                return
            p = w.p.to_numpy().astype(float)
            if (p <= s["stop"]).any():
                ex_px, why = s["stop"], "STOP (−1%)"
            elif now >= mm.et(self.D, "15:55"):
                ex_px, why = float(p[-1]), "15:55 zárás"
            else:
                return
            risk = s["entry"] - s["stop"]; R = (ex_px - s["entry"]) / risk if risk else 0.0
            s.update(status="DONE", exit=ex_px, why=why, R=R); self.save()
            path = os.path.join(HERE, "forward_tom_log.csv"); new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("date,inst,entry,stop,exit,why,R\n")
                fh.write(f"{self.D.date()},{self.inst},{s['entry'] * TICK:.2f},{s['stop'] * TICK:.2f},{ex_px * TICK:.2f},{why},{R:.3f}\n")
            self.send(f"{'✅' if R > 0 else '❌'} **{name} lezárva (papír)** — LONG {s['entry'] * TICK:.2f} → {ex_px * TICK:.2f} "
                      f"({why}, {R:+.2f} R)")
