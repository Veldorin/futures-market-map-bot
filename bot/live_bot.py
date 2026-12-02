"""live_bot.py - Market Map live bot: watches the NY session on the live Sierra Chart feed and sends Discord alerts.

Data:   the live Sierra Chart .scid tick file of the front contract (same source and same level definitions as the research).
Events: the research event definitions (EXP-020/021/022): first touch, first 1-minute close-through, and the
        acceptance / rejection label 5 bars after a close-through.
Evidence gate: an alert becomes a TRADE SETUP (direction, entry, stop, targets, MODERATE/HIGH) ONLY if setups.json holds a
        setup validated by a completed, pre-registered experiment. Otherwise the alert is WATCH / NO EDGE with the tested
        result quoted from evidence_registry.json. The bot never invents a probability.

Usage:
  python live_bot.py                        live mode (Sierra Chart must be running; Ctrl+C to stop)
  python live_bot.py --replay 2026-09-29    replays a past session minute by minute (prints, sends nothing unless --send)
Config: bot_config.json (Discord webhook URL - the owner fills it in himself; empty = print only).
"""
import argparse
import json
import logging
import os
import time
import urllib.request

import numpy as np
import pandas as pd

import executor
import multi_account
import forward_strategies as fsx
import som_paper
import pmr_live
import williams_live
import od_live
import tom_paper
import market_map as mm

HERE = os.path.dirname(os.path.abspath(__file__))
TICK = mm.TICK
# Cost model = the research's (EXP-017 "mild"): $1 commission + 1 tick slippage per round turn on 1 MES (tick = $1.25)
# -> 0.8 + 1 = 1.8 ticks. "Conservative": $2 + 4 ticks = 5.6 ticks.
MILD_T, CONS_T, TICK_USD = 1.8, 5.6, 1.25
C17_STOP_T = 80                       # EXP-059 (post-hoc): 80-tick stop for the EXP-031/17 signal (not validated); was 40 (EXP-056)
C17_RISK_USD = 250.0                  # the owner 2026-10-09: 17 signals at 250 $ risk -> 2 MES with the 80-tick stop
SESSIONS = []                         # 2026-11-17: today's sessions (MES, MNQ), so a re-size after a closed trade reaches all of them
MAJOR = ["YH", "YL", "YVAH", "YVAL", "YPOC", "SETTLE", "LWH", "LWL", "PMH", "PML", "ONH", "ONL", "ASIAH", "ASIAL",
         "LONH", "LONL", "ORB15H", "ORB15L", "IB60H", "IB60L", "SMA50"]
FIRST_K = {"ORB15H": 15, "ORB15L": 15, "IB60H": 60, "IB60L": 60}       # never usable before the range is complete
FWD_LEVELS = {"YH", "YL", "ONH", "ONL", "LWH", "LWL", "PMH", "PML"}
NAMES = {"first_touch": "első érintés", "close_through": "1 perces átzárás", "acceptance": "ELFOGADÁS (5 percig kint maradt)",
         "rejection": "ELUTASÍTÁS (visszajött)"}


def load_json(name, default):
    p = os.path.join(HERE, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else default


LOG_DIR = os.path.join(HERE, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(filename=os.path.join(LOG_DIR, "live_bot.log"), level=logging.INFO, encoding="utf-8",
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("live_bot")


_NEWS = None


def news_events(D):
    """Set of scheduled events (FOMC / CPI / NFP) on date D from news_calendar.csv (Fed and BLS calendars)."""
    global _NEWS
    if _NEWS is None:
        p = os.path.join(HERE, "news_calendar.csv")
        _NEWS = pd.read_csv(p, encoding="utf-8-sig").groupby("date").event.apply(set).to_dict() if os.path.exists(p) else {}
    return _NEWS.get(str(pd.Timestamp(D).date()), set())


def prop_sizing(cfg, balance, eod_day=None):
    """the owner 2026-10-22 (c88): PropFirm 50K MLL tracking and dynamic size. MLL = peak EOD balance - 2000 (end-of-day trailing),
    locked at start + 100 once the peak EOD balance reaches start + 2100. Risk per trade = (balance - MLL) / k, clamped.
    eod_day: record today's closing balance (once per day) before computing. Returns dict(balance, peak, mll, locked, cushion, risk)."""
    p = os.path.join(HERE, "state", "prop_account.json")
    start = float(cfg.get("prop_start_balance", 50000)); dd = float(cfg.get("prop_mll_usd", 2000))
    s = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"peak": start, "days": {}}
    if eod_day is not None and balance is not None:
        s["days"][str(eod_day)] = balance
        s["peak"] = max(s["peak"], balance)
        json.dump(s, open(p, "w", encoding="utf-8"), indent=1)
    # 2026-11-05: today's entry is overwritten after every closed trade, so the MLL uses only the days before today (PropFirm's MLL is EOD)
    today = str(pd.Timestamp.now(tz="America/New_York").date())
    peak = max([start] + [v for k, v in s["days"].items() if k < today])
    locked = peak >= start + dd + 100
    mll = start + 100 if locked else peak - dd
    cushion = (balance if balance is not None else s["peak"]) - mll
    k, lo, hi = cfg.get("dyn_k", 8), cfg.get("dyn_min_usd", 100), cfg.get("dyn_max_usd", 600)
    # 2026-11-13 (the owner approved, protect.py): emergency brake - below brake_cushion_usd the risk is cushion / brake_k (8 instead of 5);
    # sim from an $800 cushion: busts 9% -> 0%, no effect above $1,000.
    if cfg.get("brake_cushion_usd") and cushion < float(cfg["brake_cushion_usd"]):
        k = cfg.get("brake_k", 8)
    return dict(balance=balance, peak=peak, mll=mll, locked=locked, cushion=cushion, risk=float(np.clip(cushion / k, lo, hi)))


def same_acct(m, ex):
    """2026-11-24: Sierra's DTC sends order updates of EVERY trade account on every connection; the follower used the same tags, so a
    follower fill could be reported as the primary's (and vice versa). True if the message belongs to this executor's account."""
    ta = m.get("TradeAccount")
    return not ta or not getattr(ex, "account", "") or ta == ex.account


def closed_balance(ex, balance):
    """2026-11-30 (the owner approved): balance from CLOSED results only. Returns (balance without open profit, flat?). An open LOSS stays in
    (safer). No answer about the positions -> (None, False): nothing is re-sized or recorded."""
    if balance is None:
        return None, False
    r = ex.open_pl()
    if r is None:
        return None, False
    is_open, pl = r
    return balance - max(0.0, pl), not is_open


def real_risk(ex, day, tag, fallback):
    """2026-11-30: the $ risk the executor booked for this trade; stored in live_orders so a restart does not forget it."""
    op = ex._day(day)["open"].get(tag) or {}
    return float(op["risk"]) if op.get("risk") is not None else float(fallback)


def restore_module(mod, tag, pv, sd=None):
    """2026-11-30: after a restart the executor must also know the open Williams / OD / PMR positions and their risk."""
    ex, s = getattr(mod, "ex", None), getattr(mod, "st", {})
    if ex is None or s.get("status") != "OPEN" or not s.get("live") or not s.get("n"):
        return False
    risk_t = float(s[sd]) if sd else abs(float(s["entry"]) - float(s["stop"]))
    ex._day(mod.D.date())["open"].setdefault(tag, dict(tag=tag, d=int(s["d"]), qty=int(s["n"]), risk=int(s["n"]) * risk_t * pv))
    return True


def early_flat(sess, now, cfg, really):
    """2026-11-30: early-close day -> flat 15 min before the halt. Retried every 20 s until the account shows nothing open for this
    instrument and no bot order works; runs before the stale-data check (a dead feed must not leave a position open)."""
    ec = executor.early_close_times(now.date()); ex = getattr(sess, "ex", None)
    if not ec or ex is None or now < mm.et(now, ec[1]) or now >= mm.et(now, "16:00") or "early_flat" in sess.st["sent"]:
        return
    if time.time() - getattr(sess, "_ef_t", 0) < 20:
        return
    sess._ef_t = time.time(); sess._ef_n = getattr(sess, "_ef_n", 0) + 1; why = f"{ec[1]} ET — rövidített nap, zárás a piac leállása előtt"; bad = []
    try:
        ex._ensure()
        if sess.st.get("live_orders"):
            sess.live_flatten(why)
        for t in list(ex._day(now.date())["open"]):
            if t.startswith(("PMR", "ODN", "NQ17", "WILN", "SOM")) != (sess.inst == "MNQ"):
                continue                                              # MES and MNQ executors share one state: own instrument only
            ok, msg = ex.flatten(now.date(), why, t)
            if not ok:
                bad.append(f"{t}: {msg}")
            if ok or sess._ef_n == 1:
                send(cfg, f"🤖 **AUTOMATA {'✅' if ok else '⛔'}** rövidített nap, zárás ({t}): {msg}", really)
        bad += [f"függő megbízás: {c}" for pre in ("ORB", "C17", "NQ17", "SOM", "PMR", "WIL", "ODN") for c in ex.cancel_working(pre)]
        if sess.st.get("live_orders"):
            bad.append("nyitva: " + ", ".join(sess.st["live_orders"]))
        pos = ex.position()
        if pos is None or pos != 0:
            bad.append("a pozíció nem kérdezhető le" if pos is None else f"a számlán még {pos:+d} {sess.inst} van nyitva")
    except Exception as e:
        log.exception("early-close flatten failed"); bad.append(f"{type(e).__name__}: {e}")
    if not bad:
        sess.st["sent"].append("early_flat"); sess.save()
        send(cfg, f"✅ **Rövidített nap:** {sess.inst} lezárva, nincs nyitott pozíció.", really)
    elif sess._ef_n in (1, 3) or sess._ef_n % 9 == 0:
        send(cfg, f"🚨 **Rövidített nap: a {sess.inst} zárása még nem sikerült** ({'; '.join(bad)[:300]}). Újrapróbálom 20 mp-enként. "
                  f"**Zárd kézzel a Sierrában, a piac {executor.EARLY_CLOSE[str(now.date())]} ET-kor leáll!**", really)


def real_qty(ex, day, tag, fallback):
    """2026-11-21: the quantity the executor really sent (the open-risk cap can cut it). live_orders used to store the planned size;
    after a restart with stacked positions, flatten could then close more than this trade held. Falls back to the planned size."""
    try:
        op = ex._day(day)["open"].get(tag)
        return int(op["qty"]) if op and op.get("qty") else int(fallback)
    except Exception:
        return int(fallback)


def send(cfg, text, really):
    print(text, "\n" + "-" * 60, flush=True)
    log.info("MESSAGE %s", text.replace("\n", " | ")[:300])
    head = text.lstrip()[:120].lower()
    if not cfg.get("discord_paper", True) and (head.startswith("📝") or "papír" in head):
        return                                                   # the owner 2026-10-29: paper results only in the log, not on Discord
    url = cfg.get("discord_webhook_url", "")
    if not really or not url:
        return
    for chunk in [text[i:i + 1900] for i in range(0, len(text), 1900)]:
        req = urllib.request.Request(url, data=json.dumps({"content": chunk}).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": "MarketMap/1.0"})
        try:
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as e:                                   # never crash the bot because Discord is down
            print("[discord error]", e, flush=True)
            log.error("discord error: %s", e)


def data_age_min(T):
    """Minutes since the last tick in the contract's .scid file (None if the file has no ticks)."""
    T._reload()
    if not len(T.mm):
        return None
    last = mm.EPOCH + pd.Timedelta(microseconds=int(T.mm[-1]["dt"]))
    return (pd.Timestamp.now(tz="UTC") - last).total_seconds() / 60


def minute_bars(T, D, upto):
    """Completed RTH 1-minute bars of session D strictly before `upto` (ET timestamp)."""
    w = T.window(mm.et(D, "09:30"), upto)
    if not len(w):
        return pd.DataFrame(columns=["k", "o", "h", "l", "c", "v", "delta"])
    k = (w.t - mm.us(mm.et(D, "09:30"))) // 60_000_000
    g = w.assign(k=k, d=w.av - w.bv, pv=w.p * w.v).groupby("k")
    b = pd.DataFrame({"o": g.p.first(), "h": g.p.max(), "l": g.p.min(), "c": g.p.last(), "v": g.v.sum(), "pv": g.pv.sum(), "delta": g.d.sum()})
    b = b.reindex(range(int(b.index.max()) + 1))
    b["c"] = b.c.ffill(); b[["o", "h", "l"]] = b[["o", "h", "l"]].apply(lambda s: s.fillna(b.c))
    return b.fillna(0).rename_axis("k").reset_index()


class Session:
    def __init__(self, inst, D, cfg, registry, setups, really):
        self.inst, self.D, self.cfg, self.reg, self.setups, self.really = inst, pd.Timestamp(D), cfg, registry, setups, really
        self.state_p = os.path.join(HERE, "state", f"{inst}_{self.D.date()}.json")
        os.makedirs(os.path.dirname(self.state_p), exist_ok=True)
        self.st = load_json(os.path.relpath(self.state_p, HERE), {"sent": [], "pending": {}})
        self.levels = None
        # 2026-10-26: a second session runs rule 17 on MNQ (c97/c99: 320-tick stop, 15 minutes); the ORB stays on MES only
        mes = inst == "MES"
        self.orb_on = mes
        self.tick_usd = TICK_USD if mes else 0.50
        self.c17_stop = C17_STOP_T if mes else int(cfg.get("c17_mnq_stop_ticks", 320))
        self.tag17, self.strat17 = ("C17", "C17") if mes else ("NQ17", "C17Q")
        self.c17_live_key = "c17_live" if mes else "c17_mnq_live"
        # 2026-11-17 (the owner approved, c17_grid.py): the 17 MES time exit was never tested (inherited 15 min); grid 2022-24 picked
        # 3R + 30 min (+0.057 / +0.106 R vs +0.028 / +0.083 at 15 min; paired t 0.9, not significant); eval sim 0% bust.
        self.c17_hold = int(cfg.get("c17_hold_min", 15)) if mes else 15
        if not mes:
            self.log_path = os.path.join(HERE, f"forward_log_{inst}.csv")

    def save(self):
        json.dump(self.st, open(self.state_p, "w", encoding="utf-8"), indent=1)

    def once(self, key, text):
        if key in self.st["sent"]:
            return
        send(self.cfg, text, self.really)
        self.st["sent"].append(key); self.save()

    # ---- pre-open map (static levels known at 09:30)
    def apply_sizing(self):
        """Dynamic size from the live account balance (config dynamic_sizing): sets the ORB and 17 $ risk for today."""
        global C17_RISK_USD
        if not self.cfg.get("dynamic_sizing") or getattr(self, "ex", None) is None:
            return ""
        try:
            bal, flat = closed_balance(self.ex, self.ex.account_summary(self.D.date()).get("balance"))   # 2026-11-30: closed results only
            z = prop_sizing(self.cfg, bal)
        except Exception:
            log.exception("dynamic sizing failed"); return "\n⚠️ Számlaegyenleg nem jött le: **amíg nincs, a bot nem lép be** (percenként újrapróbálja)."
        if z["balance"] is None:
            return "\n⚠️ Számlaegyenleg nem jött le: **amíg nincs, a bot nem lép be** (percenként újrapróbálja)."
        if self.cfg.get("eval_fixed_risk_usd"):                 # the owner 2026-10-26 (c104): fixed size while on the eval, faster pass
            z["risk"] = float(self.cfg["eval_fixed_risk_usd"])
        fsx.BOT_RISK_USD = C17_RISK_USD = z["risk"]
        self.cushion = float(z["cushion"])                       # 2026-11-07: used by the 17's value-area sizing (min_cushion guard)
        executor.Executor.SIZED[self.ex.account] = str(self.D.date())   # 2026-11-30: entries need a successful sizing today
        executor.Executor.CUSHION[self.ex.account] = self.cushion   # 2026-11-13: account-wide open-risk cap (open_risk_cap x cushion)
        fol = ""
        if hasattr(self.ex, "size_followers"):                   # 2026-11-10: follower accounts size from their own cushion
            try:
                fol = self.ex.size_followers(self.D.date())
            except Exception:
                log.exception("follower sizing failed"); fol = "\n⚠️ Követő számlák méretezése nem sikerült."
        return (f"\nSzámla: ${z['balance']:,.0f} · MLL ${z['mll']:,.0f}{' (lezárva)' if z['locked'] else ''} · puffer "
                f"${z['cushion']:,.0f} → ma **{z['risk']:.0f} $/trade**" + fol)

    def premarket(self, asof="09:30"):
        acct = "" if getattr(self, "_sized", False) else self.apply_sizing()
        self._sized = True
        m = mm.build(self.inst, self.D, asof)
        self.contract = m["contract"]; self.T = mm.Ticks(self.contract)
        self.levels = {k: v for k, (v, _) in m["levels"].items() if k in MAJOR}
        self.yva = (self.levels.get("YVAH"), self.levels.get("YVAL"))   # 2026-11-07: yesterday's RTH value area for the 17 sizing
        if self.orb_on:
            self.orb_mult(1)                                      # 2026-12-01: the 20-day trend takes ~15 s to read; before the open, not at the entry
        self._lvq = None                                          # 2026-12-01: every (re)build re-checks the data; a kept "ok" from a Yahoo patch
                                                                  # let the 09:30 rebuild use the incomplete Sierra ONL (7363.75, real 7342.50)
        patched = self.patch_levels_from_yahoo()
        gl = self.gamma_levels(m)                                   # EXP-069 paper: free SPX gamma levels as extra MES levels
        p = m["price"]; L = sorted(self.levels.items(), key=lambda kv: kv[1])
        above = [x for x in L if x[1] > p][:3]; below = [x for x in L if x[1] < p][-3:][::-1]
        f = lambda kv: f"{kv[0]} {kv[1] * TICK:.2f} ({kv[1] - p:+d} t)"
        if not self.orb_on:                                         # MNQ session: only rule 17, short note
            self.levels = {k: v for k, v in self.levels.items() if k in FWD_LEVELS}
            txt = (f"**{self.inst} {self.contract} — 17-es ({'ÉLES' if self.cfg.get(self.c17_live_key) else 'papír'}, "
                   f"stop {self.c17_stop} tick = {self.c17_stop // 4} pont, "
                   f"{'trailing a csúcstól, zárásig' if self.cfg.get('c17_mnq_trail') == 'plain' else '1 perces trailing, max 60 perc' if self.cfg.get('c17_mnq_trail') else '15 perc'})** · Ár: {p * TICK:.2f} · Szintek: "
                   + ", ".join(f"{k} {v * TICK:.2f}" for k, v in sorted(self.levels.items(), key=lambda kv: kv[1]))
                   + (" · GEX alacsony → kereshet jelet" if self.gex_state()[0] else " · GEX magas → ma kimarad" if self.gex_state()[0] is False else "")
                   + (f"\n⚠️ Adatrés: {', '.join(patched)} Yahoo {self.inst}=F adatból pótolva." if patched else ""))
            self.once("premarket", txt)
            return
        txt = (f"**MARKET MAP — {self.inst} {self.contract} — {self.D.date()} (NY nyitás előtt)**\n"
               f"Ár: {p * TICK:.2f}\nFölötte: " + ", ".join(map(f, above)) + "\nAlatta: " + ", ".join(map(f, below)) +
               f"\nÉles: **OR15 reteszt** ({fsx.BOT_RISK_USD:.0f} $) — "
               + ("🤖 AUTOMATA kereskedés BE" if self.cfg.get("auto_trade") else "csak jelzés (auto_trade ki)")
               + (f" · 17-es ({C17_RISK_USD:.0f} $) élesben" if self.cfg.get("c17_live") else " · Papíron: 17-es")
               + (f" · premarket range MNQ ({fsx.BOT_RISK_USD:.0f} $, ADX ≥ {self.cfg.get('pmr_adx_min', 0)}) élesben, döntés 09:45 ET-ig"
                  if self.cfg.get("pmr_on") and self.cfg.get("pmr_live") else "")
               + (f"\nGamma-szintek (SPX → MES, papír): {gl}" if gl else "")
               + (f"\nGamma (GEX): {self.gex_state()[1]}" + (" → a 17-es ma kereshet jelet" if self.gex_state()[0] else
                                                         " → a 17-es ma kimarad" if self.gex_state()[0] is False else "")
                  if self.cfg.get("c17_gex_filter", True) else "")
               + "." + acct
               + (f"\n⚠️ Sierra-adatrés: {', '.join(patched)} a Yahoo MES=F 1 perces adatából pótolva." if patched else ""))
        sl = m["levels"].get("SETTLE")
        self.settle_ticks = sl[0] if sl else None
        if getattr(self, "noise_sig", None) is None:
            try:
                self.noise_sig = fsx.noise_sigma(self.inst, self.D)
            except Exception:
                log.exception("noise sigma failed"); self.noise_sig = None
        self.once("premarket", txt)

    # ---- event detection on completed bars
    def step(self, now):
        b = minute_bars(self.T, self.D, now)
        if len(b) < 2:
            return
        c, h, l = b.c.to_numpy(), b.h.to_numpy(), b.l.to_numpy()
        lv = dict(self.levels)
        if len(b) >= 15:
            lv["ORB15H"], lv["ORB15L"] = int(h[:15].max()), int(l[:15].min())
        if len(b) >= 60:
            lv["IB60H"], lv["IB60L"] = int(h[:60].max()), int(l[:60].min())
        cumv = np.cumsum(b.v.to_numpy()); vwap = np.cumsum(b.pv.to_numpy()) / np.maximum(cumv, 1)   # tick-exact VWAP
        # 2026-11-12 (the owner: no missed trades): close the 17 trades whose 15 minutes are over BEFORE looking for new signals, as the
        # backtest does. On 11-11 a 09:52 SHORT was blocked ("opposite position open") by the LONG that closed 9 s later.
        self.resolve_forward(c, h, l)
        for lid, P in lv.items():
            k0 = FIRST_K.get(lid, 1)
            hit = np.nonzero((l <= P) & (h >= P) & (np.arange(len(b)) >= k0))[0]
            if len(hit):
                k = int(hit[0]); s = int(np.sign(P - c[k - 1]))
                self.alert(lid, P, "first_touch", k, s, c, vwap, lv)
            sg = np.sign(c - P)
            ct = np.nonzero((sg[1:] * sg[:-1] == -1) & (np.arange(1, len(b)) >= k0))[0]
            if len(ct):
                k = int(ct[0]) + 1; a = int(sg[k - 1])
                self.alert(lid, P, "close_through", k, -a, c, vwap, lv)
                if len(b) > k + 5:
                    win = sg[k:k + 6]
                    lab = "acceptance" if (win == -a).all() else ("rejection" if (sg[k + 1:k + 6] == a).any() else None)
                    if lab:
                        self.alert(lid, P, lab, k + 5, -a, c, vwap, lv)
        self.resolve_forward(c, h, l)
        if not self.orb_on:
            return
        try:
            self.forward_update(now)
        except Exception:
            log.exception("forward_update failed")

    # ---- paper forward tests of the ORB5 x VWAP system (EXP-017/019) and the noise-area momentum (EXP-028)
    def _et_str(self, us_):
        return (mm.EPOCH + pd.Timedelta(microseconds=int(us_))).tz_convert(mm.TZ).strftime("%H:%M:%S")

    def forward_update(self, now, final=False):
        w = fsx.day_ticks(self.T, self.D, now)
        if not len(w):
            return
        extras = self.cfg.get("paper_extras", False)              # the owner 2026-10-11: only the OR15 and 17 strategies, no other paper tests
        trades = fsx.orb5_trades(w, self.D, now, final) if extras else []
        if extras and getattr(self, "noise_sig", None) is not None and getattr(self, "settle_ticks", None) is not None:
            trades += fsx.noise_trades(w, self.D, now, final, self.noise_sig, self.settle_ticks)
        sent = self.st.setdefault("fwd2_sent", [])
        note = "FORWARD TEST (papír, NEM validált)"
        try:
            # 2026-12-01: read past `now` (the closed minute): retest_trades needs one tick AFTER the candle to know it is closed, and the
            # window used to end exactly at the candle's end, so every live ORB entry came 61-80 s late. It still only USES ticks < now.
            wf = self.T.window(mm.et(self.D, "09:30"), min(now + pd.Timedelta(minutes=1), mm.et(self.D, "16:00")))
            for m in ((fsx.BOT_TARGET_R, 2.0) if extras else (fsx.BOT_TARGET_R,)):   # 3R = bot rule; 2R only as a paper extra
                for tr in fsx.retest_trades(wf, self.D, now, final, m=m):
                    self.retest_update(tr, sent, note)
        except Exception:
            log.exception("retest forward test failed")
        for tr in trades:
            base = f"{tr['strategy']}:{tr['trade_no']}:{tr['entry_us']}"
            side = "LONG" if tr["d"] > 0 else "SHORT"
            if tr["strategy"] == "ORB5_T1_0.5R" or tr["strategy"].startswith("ORB5_T2") or tr["strategy"] == "NOISE_MOM":
                if f"{base}:enter" not in sent:                  # T1: one alert covers both targets (0.5R and 1R)
                    if tr["strategy"].startswith("ORB5_T1"):
                        pair = next((x for x in trades if x["strategy"] == "ORB5_T1_1R"), None)
                        ahead = [(v - tr["entry"]) * tr["d"] for k, v in self.levels.items() if (v - tr["entry"]) * tr["d"] > 1]
                        room = min(ahead) if ahead else None
                        flag = "ROOM" if room is None or room >= 2 * tr["risk"] else "BLOCKED"
                        txt = (f"📝 **{note} — ORB5×VWAP T1 — {side}** {self._et_str(tr['entry_us'])} ET\n"
                               f"Belépő: {tr['entry'] * TICK:.2f} · Stop: {tr['stop'] * TICK:.2f} (kockázat {tr['risk'] * TICK:.2f} pont) · "
                               f"Cél 0,5R: {tr['target'] * TICK:.2f}" + (f" · Cél 1R: {pair['target'] * TICK:.2f}" if pair else "") +
                               f"\nORB: {tr['orb_low'] * TICK:.2f}–{tr['orb_high'] * TICK:.2f} · szintig lévő hely: "
                               f"{'nincs szint' if room is None else f'{room * TICK:.2f} pont'} → {flag} (EXP-026 jelölés)\n"
                               f"Háttér: EXP-017/019: nem bizonyított előny, költséggel negatív. Ez adatgyűjtés, nem belépő jelzés.")
                        self.st.setdefault("room_flag", {})[str(tr["entry_us"])] = flag
                    elif tr["strategy"].startswith("ORB5_T2"):
                        txt = (f"📝 **{note} — ORB5×VWAP T2 ({tr['variant']}) — {side}** {self._et_str(tr['entry_us'])} ET\n"
                               f"Belépő: {tr['entry'] * TICK:.2f} · Stop: {tr['stop'] * TICK:.2f} · Cél: {tr['target'] * TICK:.2f}\n"
                               f"Az első kereskedés lezárása és az ORB-be való visszatérés után, ellentétes irányú kitörés (EXP-017). Nem validált.")
                    else:
                        txt = (f"📝 **{note} — NOISE-AREA MOMENTUM — {side}** {self._et_str(tr['entry_us'])} ET @ {tr['entry'] * TICK:.2f}\n"
                               f"Kilépés: ellenkező sáv vagy VWAP a következő félórás ellenőrzésnél, legkésőbb 16:00. (EXP-028: 2022–24-ben "
                               f"működött, 2025–26-ban ≈ 0.) Nem validált.")
                    send(self.cfg, txt, self.really); sent.append(f"{base}:enter"); self.save()
            if tr["status"] != "OPEN" and f"{base}:exit" not in sent:
                gross = tr["d"] * (tr["exit"] - tr["entry"])
                net_m, net_c = gross - MILD_T, gross - CONS_T
                R = tr["R"]
                rnet = (R - MILD_T / tr["risk"]) if (R is not None and tr["risk"]) else None
                path = getattr(self, "orb_log_path", os.path.join(HERE, "forward_orb_log.csv"))
                new = not os.path.exists(path)
                flag = self.st.get("room_flag", {}).get(str(tr["entry_us"]), "") if tr["strategy"].startswith("ORB5_T1") else ""
                with open(path, "a", encoding="utf-8") as fh:
                    if new:
                        fh.write("date,inst,strategy,trade_no,direction,entry_time_et,entry,stop,target,exit_time_et,exit,status,"
                                 "R,gross_ticks,net_mild_ticks,net_cons_ticks,net_mild_R,room_flag\n")
                    fh.write(",".join(str(x) for x in [
                        self.D.date(), self.inst, tr["strategy"], tr["trade_no"], side, self._et_str(tr["entry_us"]),
                        f"{tr['entry'] * TICK:.2f}", "" if tr["stop"] is None else f"{tr['stop'] * TICK:.2f}",
                        "" if tr["target"] is None else f"{tr['target'] * TICK:.2f}", self._et_str(tr["exit_us"]),
                        f"{tr['exit'] * TICK:.2f}", tr["status"], "" if R is None else f"{R:.3f}", f"{gross:.0f}", f"{net_m:.1f}",
                        f"{net_c:.1f}", "" if rnet is None else f"{rnet:.3f}", flag]) + "\n")
                sent.append(f"{base}:exit"); self.save()
                send(self.cfg, f"📝 FORWARD TEST lezárva — {tr['strategy']} {side}: {tr['entry'] * TICK:.2f} → {tr['exit'] * TICK:.2f} "
                               f"({tr['status']}) = {gross:+.0f} tick bruttó, {net_m:+.1f} nettó (${net_m * TICK_USD:+.2f}/kontraktus)"
                               + (f", {R:+.2f} R" if R is not None else "") + " (papír).", self.really)

    def retest_update(self, tr, sent, note):
        """EXP-047 paper forward test: OR15 x 5m breakout, 1-minute retest rejection with delta, stop = other OR side, 2R, 500 $ risk."""
        base = f"{tr['strategy']}:{tr['entry_us']}"
        side = "LONG" if tr["d"] > 0 else "SHORT"
        om, otxt = self.orb_mult(int(tr["d"]))                       # 2026-11-08: ORB sized by the 20-day trend (bias_sim.py)
        nc = int(fsx.BOT_RISK_USD * om // (tr["risk"] * TICK * 5.0)) if om != 1.0 else tr["contracts"]
        n = max(nc, 1) if self.cfg.get("min_one_mes") else nc   # 2026-10-30: never stuck, see qty17
        loud = tr["strategy"] == fsx.retest_name(fsx.BOT_TARGET_R, True)   # only the bot rule (3R + 15-minute exit) talks; the others only log
        news = news_events(self.D)                                    # EXP-054: no trade on CPI / NFP days (logged, flagged)
        skip = bool(news & {"CPI", "NFP"})
        # 2026-11-13 (the owner approved, orb_time.py): no ORB entry after orb_last_entry_et (12:30 ET); 2022-24 chose 180 minutes, the
        # removed late trades were -0.54R on 2025-26 (t -2.6, n 5). Logged as a no-trade like the news days.
        cut = self.cfg.get("orb_last_entry_et")
        if (loud and cut and not skip and f"{base}:enter" not in sent
                and mm.EPOCH + pd.Timedelta(microseconds=int(tr["entry_us"])) > mm.et(self.D, cut) + pd.Timedelta(seconds=59)):
            send(self.cfg, f"📝 **OR15 jel {cut} ET után** ({self._et_str(tr['entry_us'])} ET, {side} {tr['entry'] * TICK:.2f}) — a szabály "
                           f"szerint ilyenkor már nem lépünk be (a késői ORB-ok a tesztben gyengék voltak). Csak naplózom.", self.really)
            sent.append(f"{base}:enter"); sent.append(f"{base}:early"); self.save()
        if loud and skip and f"{base}:enter" not in sent:
            send(self.cfg, f"📅 **HÍRNAP ({", ".join(sorted(news))})** — OR15 RETESZT jel {self._et_str(tr['entry_us'])} ET ({side} "
                           f"{tr['entry'] * TICK:.2f}), de a szabály szerint CPI/NFP-napon **nem kereskedünk** (EXP-054). Csak naplózom.", self.really)
            sent.append(f"{base}:enter"); sent.append(f"{base}:early"); self.save()
        if loud and f"{base}:enter" not in sent:
            txt = (f"📣 **OR15 JEL — {side} most** ({self._et_str(tr['entry_us'])} ET) — 5m kitörés → 1m reteszt + delta\n"
                   f"Belépő: ~{tr['entry'] * TICK:.2f} · Méret: **{n} MES** · Stop (OR másik oldala): **{tr['stop'] * TICK:.2f}** · "
                   f"Cél {tr['variant']}: **{tr['target'] * TICK:.2f}**\n"
                   f"Kockázat: {tr['risk'] * TICK:.2f} pont → {n} MES ≈ ${n * tr['risk'] * TICK_USD:,.0f} (cél: {fsx.BOT_RISK_USD * om:.0f} ${otxt})\n"
                   f"⏱️ 15 perces szabály: ha {self._et_str(tr['early_exit_us'])} ET-kor a trade mínuszban van, KILÉPÉS (jelzem). "
                   f"Különben a stop vagy a cél zár, legkésőbb 16:00 ET.\n"
                   f"OR15: {tr['orb_low'] * TICK:.2f}–{tr['orb_high'] * TICK:.2f} · kitörés zárva {self._et_str(tr['breakout_us'])}, "
                   f"reteszt {self._et_str(tr['retest_us'])}"
                   + ("" if n > 0 else f"\n⚠️ A kockázat > {fsx.BOT_RISK_USD:.0f} $ 1 MES-re is: méret 0, csak naplózom."))
            send(self.cfg, txt, self.really); sent.append(f"{base}:enter"); self.save()
            ex = getattr(self, "ex", None)                             # live order execution (run_live only, auto_trade = true)
            age_s = (pd.Timestamp.now(tz=mm.TZ) - (mm.EPOCH + pd.Timedelta(microseconds=int(tr["entry_us"])))).total_seconds()
            if ex is not None and n > 0 and age_s > 180:                 # signal older than 3 minutes (e.g. after a restart)
                send(self.cfg, f"🤖 **AUTOMATA OR15 ⛔** késői jel ({self._et_str(tr['entry_us'])} ET), nem lépek be.", self.really)
            elif ex is not None and n > 0:
                tag = f"ORB{self.D:%m%d}"
                ok, msg = ex.enter(self.D.date(), tr["d"], n, tr["stop"] * TICK, tr["target"] * TICK, tag, strat="ORB", max_entries=1,
                                   risk_usd_per_contract=tr["risk"] * TICK_USD)
                note = ""
                if ok:
                    q = real_qty(ex, self.D.date(), tag, int(min(n, ex.max_contracts)))
                    self.st.setdefault("live_orders", {})[tag] = dict(tag=tag, d=int(tr["d"]), qty=q, risk=real_risk(ex, self.D.date(), tag, q * tr["risk"] * TICK_USD))
                    self.save()
                    if q < n:
                        note = f"\n⚠️ A jelben {n} MES szerepelt, de a számlaszintű kockázatplafon miatt **{q} MES** ment ki."
                send(self.cfg, f"🤖 **AUTOMATA OR15 {'✅' if ok else '⛔'}** {msg}{note}", self.really)
        otag = f"ORB{self.D:%m%d}"
        if (self.cfg.get("orb_real_entry", False) and loud and tr["status"] == "EARLY_EXIT" and f"{base}:early" not in sent
                and otag in self.st.get("live_orders", {})):
            # the owner 2026-10-30: the 15-minute rule looks at the real entry, not the signal price. On 10-30 the signal was 7649.50, the
            # fill 7652.00, and a winning short was closed. In profit: keep it, the broker's stop/target or the 15:58 close ends it.
            real = self.real_entry(otag)
            if real is not None and tr["d"] * (tr["exit"] * TICK - real) > 0:
                self.st["orb_kept"] = True; sent.append(f"{base}:early"); self.save()
                send(self.cfg, f"⏱️ **OR15 {side}: 15 perc után a valós belépőhöz képest pluszban** ({real:.2f} → {tr['exit'] * TICK:.2f}), "
                               f"nyitva marad a stopig, a célig vagy a 15:58-as zárásig.", self.really)
        if loud and tr["status"] == "EARLY_EXIT" and f"{base}:early" not in sent:
            send(self.cfg, f"🚪 **KILÉPÉS — OR15 RETESZT {side}** {self._et_str(tr['early_exit_us'])} ET: 15 perc után mínuszban "
                           f"({tr['entry'] * TICK:.2f} → {tr['exit'] * TICK:.2f}, {tr['R']:+.2f} R). A szabály szerint zárd a pozíciót.",
                 self.really)
            sent.append(f"{base}:early"); self.save()
            self.live_flatten("OR15 15 perces szabály", tag=f"ORB{self.D:%m%d}")
        if tr["status"] != "OPEN" and f"{base}:exit" not in sent:
            gross = tr["R"] * tr["risk"]                                  # ticks per contract (TP/SL at the level, else last tick)
            usd_m = n * (gross - MILD_T) * TICK_USD; usd_c = n * (gross - CONS_T) * TICK_USD
            path = getattr(self, "retest_log_path", os.path.join(HERE, "forward_retest_log.csv"))
            new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("date,inst,strategy,direction,entry_time_et,entry,stop,target,exit_time_et,exit,status,R,contracts,"
                             "gross_ticks,usd_net_mild,usd_net_cons,news_day\n")
                fh.write(",".join(str(x) for x in [
                    self.D.date(), self.inst, tr["strategy"], side, self._et_str(tr["entry_us"]), f"{tr['entry'] * TICK:.2f}",
                    f"{tr['stop'] * TICK:.2f}", f"{tr['target'] * TICK:.2f}", self._et_str(tr["exit_us"]), f"{tr['exit'] * TICK:.2f}",
                    tr["status"], f"{tr['R']:.3f}", n, f"{gross:.1f}", f"{usd_m:.2f}", f"{usd_c:.2f}", "+".join(sorted(news)) or "-"]) + "\n")
            sent.append(f"{base}:exit"); self.save()
            kept = bool(self.st.get("orb_kept")) and tr["status"] == "EARLY_EXIT"   # still open at the broker: nothing to close or report
            was_live = bool(loud and not skip and not kept and getattr(self, "ex", None) is not None and otag in self.st.get("live_orders", {}))
            if was_live:
                if tr["status"] in ("TP", "SL"):                      # the OCO bracket at the broker closed it
                    self.ex.closed(self.D.date(), usd_m, otag); self.st["live_orders"].pop(otag, None); self.save()
                elif tr["status"] == "SESSION_EXIT":
                    self.live_flatten("16:00 — napvégi zárás", tag=otag)
            if loud and not skip and not kept:
                # 2026-11-03: an early exit is flattened (and dropped from live_orders) before this point, so look for fills either way
                sig = (f"jel szerint {tr['entry'] * TICK:.2f} → {tr['exit'] * TICK:.2f} ({tr['R']:+.2f} R) · {n} MES ≈ ${usd_m:+,.2f} "
                       f"(becslés, enyhe költséggel)")
                head = f"**OR15 lezárva — {side}** ({tr['status']})"
                msg = self.close_msg(head, otag, sig)
                send(self.cfg, msg if msg.startswith(("✅", "❌")) else f"{'✅' if usd_m > 0 else '❌'} {msg}", self.really)

    def live_flatten(self, reason, tag=None):
        """Close the bot's live position(s) (cancel OCO children + market order): the one with this tag, or all.
        No-op without auto trading or an open bot order."""
        ex, opn = getattr(self, "ex", None), self.st.get("live_orders", {})
        if ex is None or not opn:
            return
        for t in ([tag] if tag else list(opn)):
            op = opn.get(t)
            if not op:
                continue
            ex._day(self.D.date())["open"][t] = op                  # also works after a bot restart
            ok, msg = ex.flatten(self.D.date(), reason, t)
            if ok:
                opn.pop(t, None)
            else:                                                     # 2026-10-12: keep it and retry every loop until it is closed
                n_try = op.get("tries", 0) + 1; op["tries"] = n_try; op["pending"] = reason
                if n_try > 1 and n_try % 20:
                    self.save(); continue                             # report the 1st failure and then every 20th retry
                msg += " — újrapróbálom, amíg sikerül. Ha sürgős, zárd kézzel a Sierrában."
            self.save()
            send(self.cfg, f"🤖 **AUTOMATA {'✅' if ok else '⛔'}** {msg}", self.really)

    def qty17(self):
        """Contracts for rule 17. the owner 2026-10-30 (min_one_mes): ORB and 17 MES always trade at least 1 MES, so a small cushion cannot
        leave the account stuck with 0 contracts. 92 simulated 25K starts: all passed; without it 24% got stuck. MNQ stays whole-risk only."""
        n = int(C17_RISK_USD * self.va_mult17()[0] // (self.c17_stop * self.tick_usd))
        return max(n, 1) if self.cfg.get("min_one_mes") and self.inst == "MES" else n

    def orb_mult(self, d):
        """the owner 2026-11-08 (bias.py / bias_sim.py): ORB breakout WITH the 20-day trend (previous settle vs the mean of the last 20
        settles, roll-adjusted) -> risk x with (1.5), AGAINST -> x against (0.5); x>1 only with cushion >= min_cushion.
        2022-24 / 2025-26: +1.82 / +1.17 R per month -> +2.12 / +1.58, average size ~0.97x. Returns (multiplier, text)."""
        z = self.cfg.get("orb_trend_size")
        if not z:
            return 1.0, ""
        try:
            if not hasattr(self, "_trend20"):
                dd = mm.daily_rows(self.inst, self.contract, self.D)
                s = dd[dd.date < pd.Timestamp(self.D.date())].a_settle.dropna().tail(20)
                self._trend20 = int(np.sign(s.iloc[-1] - s.mean())) if len(s) == 20 else 0
            t = self._trend20
            if t == 0:
                return 1.0, " · trend: nincs adat, 1×"
            m = float(z.get("with", 1.5)) if t == d else float(z.get("against", 0.5))
            if m > 1.0 and getattr(self, "cushion", 0.0) < float(z.get("min_cushion", 2500)):
                m = 1.0
            return m, f" · 20 napos trend {'irányába' if t == d else 'ellen'} → {m:g}×"
        except Exception:
            log.exception("orb_mult failed")
            return 1.0, ""

    def va_mult17(self):
        """the owner 2026-11-07 (c17_va_size.py): the 17 MES is sized by the value-area context. Today's RTH open OUTSIDE yesterday's RTH
        value area -> risk x out (2.0), inside -> x in (0.5). The bigger size only with cushion >= min_cushion (2500 $), else at most 1x.
        150K eval sim: 0% bust, 17 total R +27 / +57 vs +13 / +31 (2022-24 / 2025-26). Returns (multiplier, text)."""
        z = self.cfg.get("c17_va_size")
        if not z or self.inst != "MES":
            return 1.0, ""
        try:
            H, L = getattr(self, "yva", (None, None))
            if not hasattr(self, "_nyo"):
                w = self.T.window(mm.et(self.D, "09:30"), mm.et(self.D, "09:31"))
                self._nyo = int(w.p.iloc[0]) if len(w) else None
            O = self._nyo
            if H is None or L is None or O is None:
                return 1.0, " (VA-méretezés: adat hiányzik, 1×)"
            out = not (L <= O <= H)
            m = float(z.get("out", 2.0)) if out else float(z.get("in", 0.5))
            if m > 1.0 and getattr(self, "cushion", 0.0) < float(z.get("min_cushion", 2500)):
                m = 1.0
            return m, f" · VA-n {'kívül' if out else 'belül'} nyitott → {m:g}× méret"
        except Exception:
            log.exception("va_mult17 failed")
            return 1.0, ""

    def real_entry(self, tag):
        """Price of the broker's entry fill of a bot trade in points, or None if not found (e.g. after a bot restart)."""
        ex = getattr(self, "ex", None)
        if ex is None or ex.dtc is None:
            return None
        for m in ex.dtc.msgs:
            if m.get("Type") == 301 and m.get("OrderStatus") == 7 and m.get("ClientOrderID") == f"{tag}-P" and m.get("AverageFillPrice") and same_acct(m, ex):
                return float(m["AverageFillPrice"]) / (getattr(ex, "px_mult", None) or 1)
        return None

    def real_fill(self, tag):
        """The broker's real fills of a bot trade (entry -P, exit -X/-S/-T): (entry, exit, points, qty, usd gross) or None."""
        ex = getattr(self, "ex", None)
        if not tag or ex is None or ex.dtc is None:
            return None
        mult = getattr(ex, "px_mult", None) or 1
        fills = {}
        for m in ex.dtc.msgs:
            cid = str(m.get("ClientOrderID") or "")
            if m.get("Type") == 301 and m.get("OrderStatus") == 7 and cid.startswith(tag + "-") and same_acct(m, ex):
                fills[cid[len(tag) + 1:]] = (float(m.get("AverageFillPrice") or 0) / mult, int(m.get("FilledQuantity") or 0),
                                             m.get("BuySell"))
        ent = fills.get("P"); out = next((fills[k] for k in ("X", "S", "T") if k in fills), None)
        if not ent or not out or not ent[0] or not out[0]:
            return None
        d = 1 if ent[2] == 1 else -1
        pts = d * (out[0] - ent[0]); qty = out[1] or ent[1]
        return ent[0], out[0], pts, qty, pts * qty * self.tick_usd * 4

    def day_pnl(self):
        """Today's P&L on the account from the broker (DTC 600 DailyProfitLoss, commissions included), or None.
        the owner 2026-11-05: also records the new balance as today's entry in prop_account.json after every closed trade,
        so a missed evening summary (lost connection, stale data) no longer leaves the MLL tracking behind."""
        ex = getattr(self, "ex", None)
        if ex is None or ex.dtc is None:
            return None
        try:
            n0 = len(ex.dtc.msgs)
            ex.dtc.send({"Type": 601, "RequestID": 41, **ex._acct()}); ex.dtc.wait(2)
            bal = next((m for m in ex.dtc.msgs[n0:] if m.get("Type") == 600), None)
            if bal is None or bal.get("DailyProfitLoss") is None:
                return None
            if bal.get("CashBalance") is not None and self.cfg.get("dynamic_sizing", True):
                now_bal = float(bal["CashBalance"]) + float(bal["DailyProfitLoss"])
                bal_c, flat = closed_balance(ex, now_bal)            # 2026-11-30: never size on, or record, open profit
                if bal_c is not None:
                    if flat:
                        prop_sizing(self.cfg, bal_c, eod_day=self.D.date())
                    self.resize_intraday(bal_c, flat)
            return float(bal["DailyProfitLoss"])
        except Exception:
            return None

    def resize_intraday(self, balance, flat=True):
        """the owner 2026-11-17: re-size after EVERY closed trade (was once a day, at the open). Same rule as apply_sizing (cushion / k,
        brake, clamps); the new cushion also switches the 2x / 1.5x multipliers (2,500 guard), the Williams / OD gate and the
        open-risk cap. MLL stays EOD-based (prop_sizing uses only the days before today)."""
        global C17_RISK_USD
        if not self.cfg.get("dynamic_sizing") or self.cfg.get("eval_fixed_risk_usd") or getattr(self, "ex", None) is None:
            return
        z = prop_sizing(self.cfg, balance)
        old = fsx.BOT_RISK_USD
        if not flat:                                                  # 2026-11-30: while something is open the size may only shrink
            prev = executor.Executor.CUSHION.get(self.ex.account)
            z["cushion"] = min(z["cushion"], prev) if prev is not None else z["cushion"]; z["risk"] = min(z["risk"], old)
        fsx.BOT_RISK_USD = C17_RISK_USD = z["risk"]
        executor.Executor.CUSHION[self.ex.account] = float(z["cushion"])
        for s in (SESSIONS or [self]):
            s.cushion = float(z["cushion"])
        log.info("intraday re-size: balance %.2f cushion %.2f risk %.0f -> %.0f", balance, z["cushion"], old, z["risk"])
        if abs(z["risk"] - old) >= 1:
            send(self.cfg, f"🔄 **Újraméretezés trade után:** egyenleg ${balance:,.0f} · puffer ${z['cushion']:,.0f} → "
                           f"**{z['risk']:.0f} $/trade** (eddig {old:.0f} $)"
                           + (" · a 2× / 1,5× méret kikapcsolva (puffer < 2 500 $)" if z["cushion"] < 2500 else ""), self.really)

    def close_msg(self, head, tag, signal_text):
        """the owner 2026-11-03: close messages lead with the broker's real numbers, not the signal-based estimate.
        The signal-based text is only used when no broker fill is found (paper trade, or fills lost after a restart)."""
        r = self.real_fill(tag)
        if r is None:
            return f"{head} · {signal_text}"
        e, x, pts, qty, usd = r
        dp = self.day_pnl()
        return (f"{'✅' if usd > 0 else '❌'} {head} · **Valós (bróker): {e:.2f} → {x:.2f} = {pts:+.2f} pont · {qty} {self.inst} = "
                f"${usd:+,.2f}** (jutalék nélkül)" + ("" if dp is None else f"\n📊 **Mai nap a brókernél (jutalékkal): ${dp:+,.2f}**"))

    def real_result(self, tag):
        """the owner 2026-10-29: the broker's real fills of a bot trade (entry -P, exit -X/-S/-T) as a text, or "" if not found."""
        ex = getattr(self, "ex", None)
        if not tag or ex is None or ex.dtc is None:
            return ""
        mult = getattr(ex, "px_mult", None) or 1
        fills = {}
        for m in ex.dtc.msgs:
            cid = str(m.get("ClientOrderID") or "")
            if m.get("Type") == 301 and m.get("OrderStatus") == 7 and cid.startswith(tag + "-") and same_acct(m, ex):
                fills[cid[len(tag) + 1:]] = (float(m.get("AverageFillPrice") or 0) / mult, int(m.get("FilledQuantity") or 0),
                                             m.get("BuySell"))
        ent = fills.get("P"); out = next((fills[k] for k in ("X", "S", "T") if k in fills), None)
        if not ent or not out or not ent[0] or not out[0]:
            return ""
        d = 1 if ent[2] == 1 else -1
        pts = d * (out[0] - ent[0]); qty = out[1] or ent[1]
        usd = pts * qty * self.tick_usd * 4
        return (f"\n**Valós (bróker):** {ent[0]:.2f} → {out[0]:.2f} = {pts:+.2f} pont · {qty} {self.inst} = **${usd:+,.2f}** "
                f"(jutalék nélkül)")

    def report_fills(self):
        """the owner 2026-10-28: report the broker's stop/target fills from the DTC order updates, not only from the tick data.
        On 10-28 the Sierra feed stopped at 19:43 and the MNQ stop filled at 19:45 without any Discord message."""
        ex = getattr(self, "ex", None)
        if ex is None or ex.dtc is None:
            return
        ex.keepalive()                                                # also polls the socket while the tick data is stale
        if ex.dtc is None:
            return
        msgs = ex.dtc.msgs
        i0 = getattr(self, "_fill_i", 0)
        if i0 > len(msgs):                                            # a new connection starts a new message list
            i0 = 0
        self._fill_i = len(msgs)
        seen = self.st.setdefault("fills_reported", [])
        for m in msgs[i0:]:
            cid = str(m.get("ClientOrderID") or "")
            if (m.get("Type") != 301 or m.get("OrderStatus") != 7 or m.get("Symbol") != ex.symbol or not same_acct(m, ex)
                    or not cid.endswith(("-S", "-T")) or cid in seen):
                continue
            seen.append(cid); self.save()
            px = (m.get("AverageFillPrice") or m.get("LastFillPrice") or 0) / (getattr(ex, "px_mult", None) or 1)
            what = "🛑 **STOP teljesült a brókernél**" if cid.endswith("-S") else "🎯 **CÉL teljesült a brókernél**"
            lab = (f"🆕 **{ex.label()}** · " if hasattr(ex, "label") else "")
            send(self.cfg, f"{lab}{what} ({self.inst}, {cid[:-2]}): {'SELL' if m.get('BuySell') == 2 else 'BUY'} "
                           f"{m.get('FilledQuantity')} {ex.symbol} @ {px:.2f}. A pozíció zárva." + self.real_result(cid[:-2]), self.really)
            # 2026-11-23: re-size right when the broker stop/target fills (the 17's close message only comes at its time exit, so
            # until then new trades were still sized on the old cushion; 11-23: a -1,571 $ stop at 09:42 ET, next re-size at 10:11)
            try:
                self.day_pnl()
            except Exception:
                log.exception("re-size after fill failed")
        if hasattr(ex, "follower_fills"):                             # 2026-11-23: follower accounts' closes, one line per account
            try:
                fl = ex.follower_fills()
                if fl:
                    send(self.cfg, "👥 **Követő számlák — ZÁRÁS** (" + self.inst + ")\n" + "\n".join(fl), self.really)
            except Exception:
                log.exception("follower fill report failed")

    def retry_pending(self):
        """Retry closes that failed (connection lost etc.)."""
        for t, op in list(self.st.get("live_orders", {}).items()):
            if op.get("pending"):
                self.live_flatten(op["pending"], tag=t)

    def gamma_levels(self, m):
        """Download today's SPX gamma levels (github.com/dhawalc/spx-gamma-levels, CC BY 4.0), convert them to MES with the basis
        (MES close of the previous day - SPX close 'spot'), add them to self.levels as GZF/GVT/GCW/GPW. Returns a short text."""
        if self.inst != "MES":                                     # SPX levels only make sense on MES
            return ""
        try:
            path = os.path.join(HERE, "state", "spx-gamma-levels.csv")
            fresh = os.path.exists(path) and pd.Timestamp(os.path.getmtime(path), unit="s").date() == pd.Timestamp.now().date()
            if not fresh:
                u = "https://raw.githubusercontent.com/dhawalc/spx-gamma-levels/main/data/spx-gamma-levels.csv"
                open(path, "wb").write(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read())
            x = pd.read_csv(path, parse_dates=["date"])
            r = x[x.date == pd.Timestamp(self.D.date())]
            if not len(r):
                return ""
            r = r.iloc[-1]
            pc = self.T.last_before(mm.et(mm.prev_weekday(self.D), "16:00"))
            if not pc:
                return ""
            basis = pc[0] * TICK - r.spot
            names = {"GZF": "zero_gamma_flip", "GVT": "vol_trigger", "GCW": "call_wall", "GPW": "put_wall"}
            out = []
            for k, c in names.items():
                v = int(round((r[c] + basis) / TICK)); self.levels[k] = v; out.append(f"{k} {v * TICK:.2f}")
            return f"{r.gamma_regime} gamma · " + ", ".join(out) + f" (bázis {basis:+.2f})"
        except Exception:
            log.exception("gamma levels failed")
            return ""

    def gex_state(self):
        """EXP-068 filter for the 17: (True = low gamma, trade / False = high gamma, skip / None = unknown, text).
        Previous trading day's SqueezeMetrics GEX vs the median of the 252 days before it (downloaded once per day)."""
        g = getattr(self, "_gex", None)
        if g is not None:
            return g
        try:
            path = os.path.join(HERE, "state", "DIX.csv")
            fresh = os.path.exists(path) and pd.Timestamp(os.path.getmtime(path), unit="s").date() == pd.Timestamp.now().date()
            if not fresh:
                req = urllib.request.Request("https://squeezemetrics.com/monitor/static/DIX.csv", headers={"User-Agent": "Mozilla/5.0"})
                open(path, "wb").write(urllib.request.urlopen(req, timeout=30).read())
            x = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
            x = x[x.index < pd.Timestamp(self.D.date())]
            med = x.gex.iloc[-253:-1].median(); last = x.gex.iloc[-1]
            # 2026-11-13 (the owner approved, gex_band.py): skip only when GEX >= c17_gex_max_ratio x the median (1.5); the 1.0-1.5 band is
            # neutral (17 R/trade +0.01 / +0.04, eval sim 100% pass 0% bust vs 99% / 1%). Default 1.0 = the old rule.
            mx = float(self.cfg.get("c17_gex_max_ratio", 1.0)); ratio = last / med
            low = bool(ratio < mx)
            zone = "ALACSONY" if ratio < 1.0 else ("SEMLEGES" if low else "MAGAS")
            g = (low, f"{x.index[-1]:%m-%d} GEX {last / 1e9:.1f} Mrd vs 1 éves medián {med / 1e9:.1f} Mrd (arány {ratio:.2f}, határ {mx:g}) → {zone}")
        except Exception as e:
            log.exception("gex download failed")
            g = (None, f"nem elérhető ({type(e).__name__}), a szűrő ma nem működik")
        self._gex = g
        return g

    def patch_levels_from_yahoo(self):
        """If the Sierra file has a gap in yesterday's ETH or the overnight window (PC off / outage), take YH/YL and ONH/ONL from
        Yahoo Finance MES=F 1-minute bars (same front contract). Only used when Yahoo itself covers the window without big gaps."""
        self.level_ok("ONH")                                       # fills self._lvq from the Sierra data
        need = [k for k in ("Y", "ON", "LW") if not self._lvq[{"Y": "YH", "ON": "ONH", "LW": "LWH"}[k]]]
        if not need:
            return []
        try:
            u = f"https://query1.finance.yahoo.com/v8/finance/chart/{self.inst}=F?interval=1m&range=7d&includePrePost=true"
            r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=20))
            res = r["chart"]["result"][0]; q = res["indicators"]["quote"][0]
            y = pd.DataFrame(dict(t=pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(mm.TZ), h=q["high"], l=q["low"])).dropna()
        except Exception:
            log.exception("yahoo fallback failed"); return []
        P = mm.prev_weekday(self.D); done = []
        wins = {"Y": (mm.et(mm.prev_weekday(P), "18:00"), mm.et(P, "17:00"), ("YH", "YL")),
                "ON": (mm.et(P, "18:00"), mm.et(self.D, "09:30"), ("ONH", "ONL")),
                "LW": (*self._last_week(), ("LWH", "LWL"))}
        for k in need:
            a, b, (kh, kl) = wins[k]
            x = y[(y.t >= a) & (y.t < b)]
            gaps = x.t.diff().dt.total_seconds().fillna(0)
            if k == "LW":
                if len(x) < 3000 or (gaps > 75 * 60).sum() > 0:         # daily 60-minute halts are fine
                    continue
            elif len(x) < 600 or (gaps > 75 * 60).sum() > 1:            # the 17:00-18:00 halt is one allowed gap
                continue
            self.levels[kh] = int(round(x.h.max() / TICK)); self.levels[kl] = int(round(x.l.min() / TICK))
            self._lvq[kh] = self._lvq[kl] = True; done += [kh, kl]
            log.info("levels from yahoo: %s %s / %s %s", kh, self.levels[kh] * TICK, kl, self.levels[kl] * TICK)
        return done

    def _last_week(self):
        """Previous ETH week: Sunday 18:00 ET before last week's Monday -> last week's Friday 17:00 ET."""
        mon = self.D.normalize() - pd.Timedelta(days=self.D.weekday() + 7)
        return mm.et(mon - pd.Timedelta(days=1), "18:00"), mm.et(mon + pd.Timedelta(days=4), "17:00")

    def level_ok(self, lid):
        """Data check for the 17 levels: yesterday's ETH and the overnight window must have no gap > 60 min (Sierra/Rithmic outages)."""
        q = getattr(self, "_lvq", None)
        if q is None:
            def full(a, b):
                w = self.T.window(a, b)
                if len(w) < 100:
                    return False
                t = np.concatenate([[mm.us(a)], w.t.to_numpy(), [mm.us(b)]])
                return bool(np.diff(t).max() < 60 * 60_000_000)
            # 2026-11-30: use the same previous session as market_map.build (skip closed days); an early close is not a data gap: the file
            # must reach the last trade of that day (13:00 / 13:15 ET closes), and weekend / holiday closures are allowed only from a
            # 17:00, 13:00 or 13:15 close until an 18:00 reopening.
            def sched(t0, t1):
                a = (mm.EPOCH + pd.Timedelta(microseconds=int(t0))).tz_convert(mm.TZ); b = (mm.EPOCH + pd.Timedelta(microseconds=int(t1))).tz_convert(mm.TZ)
                m0, m1 = a.hour * 60 + a.minute, b.hour * 60 + b.minute
                early = 775 <= m0 <= 781 or 790 <= m0 <= 796                          # last trade 12:55-13:01 / 13:10-13:16
                late = 1014 <= m0 <= 1021                                             # last trade 16:54-17:01
                if early and not executor.EARLY_CLOSE.get(str(a.date())):
                    early = False
                return (early or late) and 1079 <= m1 <= 1085 and b - a < pd.Timedelta(hours=100)
            def ok(a, b, lim):
                w = self.T.window(a, b)
                if len(w) < 100:
                    return False
                t = np.concatenate([[mm.us(a)], w.t.to_numpy(), [mm.us(b)]]); g = np.diff(t)
                return all(sched(t[i], t[i + 1]) for i in np.nonzero(g >= lim * 60_000_000)[0])
            P = mm.prev_weekday(self.D)
            while not len(self.T.window(mm.et(P, "09:30"), mm.et(P, "16:00"))):
                P = mm.prev_weekday(P)
            ya = mm.et(mm.prev_weekday(P), "18:00") if P.weekday() else mm.et(P - pd.Timedelta(days=1), "18:00")
            ec = executor.EARLY_CLOSE.get(str(P.date()))
            y = full(ya + pd.Timedelta(minutes=70), mm.et(P, ec or "16:15"))
            on = ok(mm.et(P, "18:00") if self.D.weekday() and P == mm.prev_weekday(self.D) else mm.et(self.D - pd.Timedelta(days=1), "18:00"),
                    mm.et(self.D, "09:30"), 60)
            # last week too (LWH/LWL); daily 60-minute halts and scheduled early closes allowed
            a, b = self._last_week(); F = b.normalize()
            e = executor.EARLY_CLOSE.get(str(F.date())); b = mm.et(F, e) if e else b
            lw = len(self.T.window(a, b)) > 1000 and ok(a, b, 75)
            q = self._lvq = {"YH": y, "YL": y, "ONH": on, "ONL": on, "LWH": lw, "LWL": lw}
        return q.get(lid, True)

    def daily_summary(self):
        """End-of-day paper forward-test results (today + cumulative from the logs), once per day."""
        if "summary" in self.st["sent"]:
            return
        rf_p = getattr(self, "log_path", os.path.join(HERE, "forward_log.csv"))
        lines = [f"**NAPI ÖSSZESÍTŐ — {self.D.date()}**"]
        ex = getattr(self, "ex", None)
        if ex is not None:                                            # the real account: today's fills and balance from Sierra/Rithmic
            try:
                a = ex.account_summary(self.D.date(), point_usd=5.0 if self.orb_on else 2.0)
                lines[0] += f" — {self.inst}"
                lines.append(f"{'🆕 ' + ex.label() + ' — ' if hasattr(ex, 'label') else ''}**Éles számla (PropFirm, valós töltések, {self.inst}):**")
                if a["fills"]:
                    for tm, sd, q, px in a["fills"]:
                        lines.append(f"- {tm} ET · {sd} {q} {self.inst} @ {px:.2f}")
                    if a["realized_usd"] is not None:
                        lines.append(f"- Napi eredmény (bruttó, jutalék nélkül): **${a['realized_usd']:+,.2f}**")
                    else:
                        lines.append(f"- ⚠️ Nyitott pozíció maradt: {a['open_qty']:+d} {self.inst} — nézd meg a Sierrában!")
                else:
                    lines.append("- Ma nem volt éles trade.")
                if a.get("balance") is not None and self.orb_on:           # the balance block once (MES summary)
                    lines.append(f"- Számla egyenleg: ${a['balance']:,.2f}")
                    if self.cfg.get("dynamic_sizing"):
                        z = prop_sizing(self.cfg, a["balance"], eod_day=self.D.date())
                        start = float(self.cfg.get("prop_start_balance", 50000))
                        lines.append(f"- Profit összesen: ${a['balance'] - start:+,.2f} · csúcs EOD ${z['peak']:,.2f}")
                        lines.append(f"- MLL: ${z['mll']:,.2f}" + (" (lezárva, nem követ tovább)" if z["locked"] else
                                     f" (követ; ${start + 2100 - z['peak']:,.0f} hiányzik a lezárásig)"))
                        lines.append(f"- Puffer az MLL fölött: **${z['cushion']:,.2f}** → holnap **{z['risk']:.0f} $/trade**"
                                     f" (ORB és 17-es)")
                if hasattr(self.ex, "follower_day_summary") and self.orb_on:   # 2026-11-10: follower accounts (multi_account.py)
                    lines.append(self.ex.follower_day_summary(self.D.date()).strip())
            except Exception as e:
                log.exception("account summary failed")
                lines.append(f"**Éles számla:** nem sikerült lekérdezni ({type(e).__name__}).")
        lines.append("**Szabály szerinti eredmények** (költség: $1 + 1 tick / kontraktus):")
        lines.append(f"**17-es {self.inst} ({C17_RISK_USD:.0f} $ kockázat/trade):**")
        if os.path.exists(rf_p):
            r = pd.read_csv(rf_p); r["date"] = r["date"].astype(str)
            usd = r["usd_c17_mild"] if "usd_c17_mild" in r else r.iloc[:, -1]
            td = r[r.date == str(self.D.date())]
            lines.append(f"- ma: {len(td)} trade, ${usd[td.index].sum():+,.2f}" if len(td) else "- ma: nem volt trade.")
            lines.append(f"  eddig: {len(r)} trade · nyerő {100 * (usd > 0).mean():.0f}% · összesen ${usd.sum():+,.2f}"
                         + (" · **kevés adat (n < 30)**" if len(r) < 30 else ""))
        else:
            lines.append("- Még nem volt lezárt trade.")
        rt_p = getattr(self, "retest_log_path", os.path.join(HERE, "forward_retest_log.csv"))
        if self.orb_on:
            lines.append(f"**OR15 RETESZT + delta ({fsx.BOT_RISK_USD:.0f} $ kockázat/trade):**")
        if not self.orb_on:
            pass
        elif os.path.exists(rt_p):
            R_all = pd.read_csv(rt_p); R_all["date"] = R_all["date"].astype(str)
            for label, sname in ((f"{fsx.BOT_TARGET_R:g}R + 15 perces kilépés, CPI/NFP-nap nélkül (a bot szabálya)",
                                  fsx.retest_name(fsx.BOT_TARGET_R, True)),):
                r = R_all[R_all.strategy == sname]
                if sname == fsx.retest_name(fsx.BOT_TARGET_R, True) and "news_day" in r:      # bot rule: CPI / NFP days excluded
                    r = r[~r.news_day.astype(str).str.contains("CPI|NFP")]
                    if not len(r):
                        lines.append(f"- {label}: még nincs lezárt trade (CPI/NFP-napok kihagyva)."); continue
                if not len(r):
                    continue
                td = r[r.date == str(self.D.date())]
                lines.append(f"- {label} — ma: " + (f"{td.status.iloc[0]}, {td.R.iloc[0]:+.2f} R, ${td.usd_net_mild.sum():+,.2f} nettó"
                                                  if len(td) else "nem volt trade."))
                lines.append(f"  eddig: {len(r)} trade · nyerő {100 * (r.usd_net_mild > 0).mean():.0f}% · összesen ${r.usd_net_mild.sum():+,.2f} "
                             f"(enyhe), ${r.usd_net_cons.sum():+,.2f} (konz.) · átlag ${r.usd_net_mild.mean():+,.2f}/trade"
                             + (" · **kevés adat (n < 30)**" if len(r) < 30 else ""))
        else:
            lines.append("- Még nem volt lezárt trade.")
        send(self.cfg, "\n".join(lines), self.really)
        self.st["sent"].append("summary"); self.save()

    def _trail_exit(self, p, c, h, l):
        """MNQ 17 (c100, the owner 2026-10-26): broker stop S ticks; once the best price reached +S/2, exit when a completed 1-minute
        bar trades through the previous bar's low (long) / high (short); at most 60 minutes. Checked on completed bars, so a
        trailing exit is detected at the close of the breaching minute. Returns (exit_px, stop_hit, why) or None while open."""
        d, e, S = p["d"], p["entry"], self.c17_stop
        ei = p["k"] + 1
        plain = self.cfg.get("c17_mnq_trail") == "plain"
        for j in range(ei, len(c)):
            adverse = l[j] if d > 0 else h[j]
            if d * (adverse - e) <= -S:
                return e - d * S, True, "STOP"
            if plain:
                # 2026-10-26 walk-forward (c100, chosen on 2022-24 only): trailing stop S ticks behind the best price so far,
                # from the entry, held until the close (15:58 flatten); the broker stop stays at the entry - S
                if j > ei:
                    best = h[ei:j].max() if d > 0 else l[ei:j].min()
                    trail = best - d * S
                    if d * (trail - e) > -S and d * (adverse - trail) <= 0:
                        return int(trail), False, f"trailing ({S // 4} pont a csúcstól)"
                continue
            if j > ei:
                fav = (h[ei:j].max() - e) if d > 0 else (e - l[ei:j].min())
                trail = l[j - 1] if d > 0 else h[j - 1]
                if fav >= S / 2 and d * (adverse - trail) <= 0:
                    return int(c[j]), False, "trailing (előző 1 perces gyertya)"
            if j >= ei + 59:
                return int(c[j]), False, "60 perc"
        return None

    def resolve_forward(self, c, h=None, l=None):
        """Close paper forward-test trades whose 15-minute exit bar has completed; log to forward_log.csv.
        MNQ (cfg c17_mnq_trail): 1-minute candle trailing, max 60 minutes, instead of the 15-minute exit."""
        trail = not self.orb_on and self.cfg.get("c17_mnq_trail", False) and h is not None
        for p in self.st.get("fwd", []):
            if p["done"]:
                continue
            if trail:
                r = self._trail_exit(p, c, h, l)
                if r is None:
                    continue
                exit_px, hit, why = r
                stop = p["entry"] - p["d"] * self.c17_stop
                gross = p["d"] * (exit_px - p["entry"]); net = gross - 3.0
                g40 = -self.c17_stop if hit else gross
            else:
                hold = self.c17_hold
                if len(c) <= p["k"] + hold:
                    continue
                exit_px = int(c[p["k"] + hold]); gross = p["d"] * (exit_px - p["entry"])
                net = gross - MILD_T
                # EXP-056 variant: stop 40 ticks from the entry, 500 $ risk -> 10 MES, same 15-minute exit (tick-level stop check)
                t_in = mm.et(self.D, "09:30") + pd.Timedelta(minutes=p["k"] + 1)
                wv = self.T.window(t_in, t_in + pd.Timedelta(minutes=hold))
                stop = p["entry"] - p["d"] * self.c17_stop
                hit = bool((p["d"] * (wv.p.to_numpy() - stop) <= 0).any()) if len(wv) else False
                g40 = -self.c17_stop if hit else gross
                why = "STOP" if hit else f"{hold} perc"
            cost_t = MILD_T if self.orb_on else 3.0                     # MNQ: $1 + 1 tick = 3 ticks of $0.50
            n40 = self.qty17()
            usd40 = n40 * (g40 - cost_t) * self.tick_usd
            log = getattr(self, "log_path", os.path.join(HERE, "forward_log.csv"))   # replay uses its own file
            new = not os.path.exists(log)
            with open(log, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("date,inst,level,direction,entry,exit,gross_ticks,net_mild_ticks,test,stop_hit,usd_c17_mild\n")
                fh.write(f"{self.D.date()},{self.inst},{p['lid']},{'LONG' if p['d'] > 0 else 'SHORT'},{p['entry'] * TICK:.2f},"
                         f"{exit_px * TICK:.2f},{gross:.0f},{net:.1f},EXP-031 reject_follow,{int(hit)},{usd40:.2f}\n")
            p["done"] = True; self.save()
            side = "LONG" if p["d"] > 0 else "SHORT"
            tag = p.get("tag")
            was_live = bool(tag and tag in self.st.get("live_orders", {}) and getattr(self, "ex", None) is not None)
            if was_live:
                if hit:                                                  # the broker stop closed it
                    self.ex.closed(self.D.date(), usd40, tag); self.st["live_orders"].pop(tag, None); self.save()
                else:
                    self.live_flatten(f"17-es {self.inst}: {why}", tag=tag)
            I = self.inst
            if not self.cfg.get(self.c17_live_key, False) or not was_live:   # 2026-10-29: a blocked live signal is paper too
                send(self.cfg, f"📝 **17-es {I} lezárva (papír)** — {p['lid']} {side} {p['entry'] * TICK:.2f} → "
                               f"{(stop if hit else exit_px) * TICK:.2f} ({why}) · {n40} {I} ≈ ${usd40:+,.2f}", self.really)
            elif hit:
                send(self.cfg, self.close_msg(f"🛑 **17-es {I}: a STOP ütött** ({p['lid']} {side}). Ha a stop nem töltött volna, zárd most", tag,
                                              f"jel szerint {n40} {I} ≈ ${usd40:+,.2f} (becslés)"), self.really)
            else:
                send(self.cfg, self.close_msg(f"🚪 **17-es {I}: lezárva** — {p['lid']} {side}, {why}", tag,
                                              f"jel szerint {p['entry'] * TICK:.2f} → {exit_px * TICK:.2f} · {n40} {I} ≈ ${usd40:+,.2f} "
                                              f"(becslés, enyhe költséggel)"), self.really)

    def alert(self, lid, P, event, k, d, c, vwap, lv):
        key = f"{lid}:{event}"
        if key in self.st["sent"]:
            return
        if lid in ("GZF", "GVT", "GCW", "GPW"):                     # EXP-069 paper: log gamma-level events, no Discord message
            if key not in self.st.setdefault("gamma_logged", []):
                pth = os.path.join(HERE, "forward_gamma_log.csv"); new = not os.path.exists(pth)
                with open(pth, "a", encoding="utf-8") as fh:
                    if new:
                        fh.write("date,level,event,minute,price,level_price,direction\n")
                    fh.write(f"{self.D.date()},{lid},{event},{k},{c[k] * TICK:.2f},{P * TICK:.2f},{d}\n")
                self.st["gamma_logged"].append(key); self.save()
            return
        t = (mm.et(self.D, "09:30") + pd.Timedelta(minutes=k + 1)).strftime("%H:%M")
        px = c[k]
        c17_live = False
        others = {o: v for o, v in lv.items() if o != lid}
        up = sorted((v - px, o) for o, v in others.items() if v > px)[:2]
        dn = sorted((px - v, o) for o, v in others.items() if v < px)[:2]
        near = sum(abs(v - P) <= 10 for v in others.values())
        ctx = (f"VWAP: {'fölötte' if px > vwap[k] else 'alatta'} ({px - vwap[k]:+.0f} t) · szintek ±10 tickre: {near} · "
               f"következő fent: {', '.join(f'{o} +{x} t' for x, o in up) or '-'} · lent: {', '.join(f'{o} -{x} t' for x, o in dn) or '-'}")
        setup = next((s for s in self.setups if lid in s["level_ids"] and s["event"] == event), None)
        if setup:
            txt = self.trade_setup(setup, lid, P, event, k, d, px, up, dn, t, ctx)
        elif event == "rejection" and lid in FWD_LEVELS and not self.level_ok(lid):
            live17 = self.cfg.get(self.c17_live_key, False)           # 2026-11-30: say which instrument and whether it would have been live
            txt = (f"{'⚠️' if live17 else '📝'} **17-es {self.inst} jel KIHAGYVA{'' if live17 else ' (PAPÍR, éles trade nem maradt ki)'}** — {lid} elutasítás {t} ET: a szinthez szükséges adat hiányos (Sierra/Rithmic-kiesés), "
                   f"a {lid} értéke nem megbízható. Nem kereskedünk rá.")
        elif event == "rejection" and lid in FWD_LEVELS and self.cfg.get("c17_gex_filter", True) and self.gex_state()[0] is False:
            txt = (f"📝 **17-es {self.inst} jel KIHAGYVA (magas GEX)** — {lid} elutasítás {t} ET: {self.gex_state()[1]}. "
                   f"EXP-068: a 17-es csak alacsony gamma mellett működött.")
        elif event == "rejection" and lid in FWD_LEVELS:
            # EXP-031/17: after a rejection at a pre-open extreme level, take the through direction for 15 minutes
            # (80-tick stop, EXP-059). Not validated (failed the family-wise gate; regime-dependent).
            self.st.setdefault("fwd", []).append({"key": key, "lid": lid, "k": int(k), "d": int(d), "entry": int(px), "done": False,
                                                  "tag": f"{self.tag17}{self.D:%m%d}-{int(k)}"})
            c17_live = True
            n17 = self.qty17()
            t_out = (mm.et(self.D, "09:30") + pd.Timedelta(minutes=k + self.c17_hold + 1)).strftime("%H:%M")
            paper17 = "" if self.cfg.get(self.c17_live_key, False) else " (PAPÍR, nem kereskedünk rá)"
            txt = (f"{'📣' if not paper17 else '📝'} **17-es {self.inst} JEL — {'LONG' if d > 0 else 'SHORT'}{paper17}** ({t} ET) — {lid} elutasítás után\n"
                   f"Belépő: ~{px * TICK:.2f} · Méret: **{n17} {self.inst}** ({C17_RISK_USD * self.va_mult17()[0]:.0f} $ kockázat{self.va_mult17()[1]}) · "
                   f"Stop: **{(px - d * self.c17_stop) * TICK:.2f}** ({self.c17_stop // 4} pont) · Kilépés: "
                   + (f"trailing stop {self.c17_stop // 4} ponttal a legjobb ár mögött, legkésőbb zárásig, "
                      if not self.orb_on and self.cfg.get("c17_mnq_trail") == "plain" else
                      "1 perces gyertya-trailing (+" + f"{self.c17_stop // 8} pont után), legkésőbb 60 perc, "
                      if not self.orb_on and self.cfg.get("c17_mnq_trail") else f"**{t_out} ET-kor** ({self.c17_hold} perc), ")
                   +
                   f"ha addig nem üt a stop. Szólok, amikor zárni kell.\n{ctx}\n"
                   f"17-es: tickadaton validált (2026-11-07: 2022–24-en választva, 2025–26 holdout +0,11R t=2,3 a 80 tickes stoppal, GEX-szűrővel); rezsimfüggő, nyugodt években (2023) ~0.")
        else:
            if event == "close_through" and not self.cfg.get("alert_close_through", False):
                return                                           # the label 5 bars later is the informative event
            if not self.cfg.get("alert_watch", False):           # the owner 2026-10-11: no 👀 WATCH messages, only OR15 and 17
                return
            rules = self.reg.get("bot_rules", {}).get(self.inst, [])
            tested = next((r["text"] for r in rules if lid in r["levels"] and event in r["events"]), None)
            txt = (f"👀 **WATCH — {lid} {NAMES[event]}** {t} ET @ {px * TICK:.2f} (szint {P * TICK:.2f})\n{ctx}\n"
                   f"Teszt: {tested or 'erre a helyzetre nincs lezárt teszt'}\n"
                   f"Státusz: **NO EDGE / WATCH**. Nem belépő jelzés.")
        self.once(key, txt)
        ex = getattr(self, "ex", None)
        if not self.cfg.get(self.c17_live_key, False):                  # the owner 2026-10-11: the 17 runs on paper only
            c17_live = False
        if c17_live and ex is not None and k < len(c) - 3:              # signal is older than ~3 minutes (e.g. after a restart)
            send(self.cfg, f"🤖 **AUTOMATA 17-es {self.inst} ⛔** késői jel ({t} ET), nem lépek be.", self.really); c17_live = False
        # 2026-11-16 (the owner approved): two levels signalling in the SAME minute are one trade, not a stack (c17_tick.csv 80 ticks,
        # GEX<1.5: same-minute doubles -0.005 / -0.058 R per case vs singles +0.026 / +0.087). The tag is per minute, so a second
        # signal in the same minute also reused the tag and its stop fill was never reported (11-16, 2 x 2 MES at 09:39 ET).
        tag_k = f"{self.tag17}{self.D:%m%d}-{int(k)}"
        if c17_live and ex is not None and tag_k in self.st.setdefault("c17_live_tags", []):
            send(self.cfg, f"🤖 **AUTOMATA 17-es {self.inst} ⏭️** ugyanebben a percben ({t} ET) már beléptem ({tag_k}); "
                           f"az azonos percű második jel nem nyit új pozíciót.", self.really)
            c17_live = False
        if c17_live and ex is not None:                # live order execution for the 17 (auto_trade = true)
            n17 = self.qty17(); tag = tag_k
            self.st["c17_live_tags"].append(tag); self.save()
            tmul = 10 if (not self.orb_on and self.cfg.get("c17_mnq_trail") == "plain") else 3   # plain trailing: no real target
            ok, msg = ex.enter(self.D.date(), int(d), n17, (px - d * self.c17_stop) * TICK, (px + d * tmul * self.c17_stop) * TICK, tag,
                               strat=self.strat17, max_entries=int(self.cfg.get("c17_max_per_day", 3)),
                               risk_usd_per_contract=self.c17_stop * self.tick_usd)
            note = ""
            if ok:
                q = real_qty(ex, self.D.date(), tag, int(min(n17, ex.max_contracts)))
                self.st.setdefault("live_orders", {})[tag] = dict(tag=tag, d=int(d), qty=q, risk=real_risk(ex, self.D.date(), tag, q * self.c17_stop * self.tick_usd))
                self.save()
                if q < n17:
                    note = f"\n⚠️ A jelben {n17} {self.inst} szerepelt, de a számlaszintű kockázatplafon miatt **{q} {self.inst}** ment ki."
            send(self.cfg, f"🤖 **AUTOMATA 17-es {self.inst} {'✅' if ok else '⛔'}** {msg}{note}", self.really)

    def trade_setup(self, s, lid, P, event, k, d, px, up, dn, t, ctx):
        """Only reached for a validated setup from setups.json. All numbers come from the setup's experiment record."""
        side = d if s["direction"] == "continuation" else -d
        stop = P - side * s["stop_ticks_beyond_level"]
        tgts = [px + side * x for x, _ in (up if side > 0 else dn)][: s.get("n_targets", 2)]
        lo = s["stats"]["ci_low_R"]
        grade = "HIGH" if lo >= s["grade_rule"]["high_if_ci_low_R_at_least"] else "MODERATE"
        return (f"🚨 **TRADE SETUP — {'LONG' if side > 0 else 'SHORT'} — {grade}** ({s['id']}, {s['experiment']})\n"
                f"{lid} {NAMES[event]} {t} ET\nBelépő: {px * TICK:.2f} · Stop: {stop * TICK:.2f} · "
                f"TP: {', '.join(f'{x * TICK:.2f}' for x in tgts) or 'nincs következő szint'}\n{ctx}\n"
                f"Történeti minta: n = {s['stats']['n']}, várható érték {s['stats']['mean_R']:+.2f} R "
                f"[{lo:+.2f}, {s['stats']['ci_high_R']:+.2f}] költséggel. Invalidáció: {s['invalidation']}")


def run_live(cfg, really=True):
    """Live loop. Never crashes on a bad poll; refuses to send maps or events from stale data (e.g. Sierra Chart not running)."""
    inst = cfg.get("inst", "MES")
    max_age = cfg.get("max_data_age_min", 20)
    reg, setups = load_json("evidence_registry.json", {}), load_json("setups.json", [])
    sess, ticks, errors_today = None, None, 0
    sessions = []
    log.info("bot started (inst %s, max data age %s min)", inst, max_age)
    while True:
        try:
            now = pd.Timestamp.now(tz=mm.TZ)
            if now.weekday() < 5 and mm.et(now, "09:25") <= now < mm.et(now, "16:10"):
                if sess is None or sess.D.date() != now.date():
                    sessions = []
                    for ins in [inst] + (["MNQ"] if cfg.get("c17_mnq", False) else []):   # 2026-10-26: rule 17 also on MNQ
                        s_ = Session(ins, now.date(), cfg, reg, setups, really)
                        s_.contract = mm.front_contract(ins, now.date()); s_.T = mm.Ticks(s_.contract)
                        if really and cfg.get("auto_trade", False):             # live order execution through Sierra DTC
                            ecfg = dict(cfg, dtc_symbol=f"{s_.contract[:-2]}{s_.contract[-1]}.CME")
                            if cfg.get("followers"):                            # 2026-11-10: one signal -> several accounts
                                s_.ex = multi_account.MultiExecutor(ecfg, cfg["followers"], primary_risk_fn=lambda: fsx.BOT_RISK_USD,
                                                                    notify=lambda txt: send(cfg, txt, really))
                            else:
                                s_.ex = executor.Executor(ecfg)
                            if sessions and getattr(sessions[0], "ex", None) is not None:
                                multi_account.share_state(s_.ex, sessions[0].ex)  # one account: shared open positions, entries, daily loss
                            for t, op in s_.st.get("live_orders", {}).items():  # after a restart: the executor knows what is open
                                s_.ex._day(now.date())["open"][t] = dict(op)
                        s_.som = None
                        sessions.append(s_)
                    sess = sessions[0]
                    SESSIONS[:] = sessions
                    som_ex = None
                    gate = float(cfg.get("som_live_gate_usd", 4000))          # the owner 2026-10-26: SOM live only with a big enough cushion
                    z = prop_sizing(cfg, None) if cfg.get("dynamic_sizing") else None
                    lb = (load_json(os.path.join("state", "prop_account.json"), {}).get("days") or {})
                    cushion = (list(lb.values())[-1] - z["mll"]) if (z and lb) else 0.0
                    if really and cfg.get("auto_trade", False) and cfg.get("som_live", False) and cushion >= gate:
                        mc = mm.front_contract("MNQ", now.date())
                        som_ex = executor.Executor(dict(cfg, dtc_symbol=f"{mc[:-2]}{mc[-1]}.CME"))
                        if getattr(sess, "ex", None) is not None:
                            som_ex.state = sess.ex.state
                    sess.som = (som_paper.SomPaper(now.date(), lambda txt: send(cfg, txt, really), som_ex)
                                if cfg.get("som_paper", True) else None)
                    # 2026-10-27: premarket range MNQ (c90/c110), 1 MNQ; live when pmr_live and the cushion >= pmr_gate_usd
                    # (0 while on the eval, 2,000 on a funded account); uses the MNQ session's executor (shared account state)
                    pmr_ex = None
                    mnq = next((s for s in sessions if s.inst == "MNQ"), None)
                    if (really and cfg.get("auto_trade", False) and cfg.get("pmr_live", False)
                            and cushion >= float(cfg.get("pmr_gate_usd", 2000)) and mnq is not None):
                        pmr_ex = getattr(mnq, "ex", None)
                    sess.pmr = (pmr_live.PmrLive(now.date(), lambda txt: send(cfg, txt, really), pmr_ex,
                                                 risk_fn=(lambda: fsx.BOT_RISK_USD) if cfg.get("pmr_dynamic", False) else None,
                                                 adx_min=cfg.get("pmr_adx_min", 0),
                                                 gap_filter=cfg.get("pmr_gap_filter", True),
                                                 min1_tol=float(cfg.get("pmr_min1_tol", 0.0)))
                                if cfg.get("pmr_on", False) else None)
                    # 2026-11-13 (the owner approved): Williams volatility breakout on MES and MNQ (williams_live.py); live only with
                    # williams_live true AND cushion >= williams_gate_usd, 0.5x risk; otherwise paper
                    for s_ in sessions:
                        s_.wil = None
                        if cfg.get("williams_on", False):
                            wex = s_.ex if (really and cfg.get("auto_trade", False) and cfg.get("williams_live", False)) else None
                            s_.wil = williams_live.WilliamsLive(
                                s_.inst, now.date(), lambda txt: send(cfg, txt, really), wex, risk_fn=lambda: fsx.BOT_RISK_USD,
                                cushion_fn=lambda: executor.Executor.CUSHION.get(cfg.get("trade_account", "")),
                                k=float(cfg.get("williams_k", 0.5)), mult=float(cfg.get("williams_mult", 0.5)),
                                gate=float(cfg.get("williams_gate_usd", 4000)))
                    # 2026-11-17 (the owner approved): Opening Drive on MNQ (od_live.py), built like Williams: paper below the cushion gate,
                    # 0.5x risk live above it (od_gate.py: 0% bust in the 150K eval sim with the open-risk cap)
                    for s_ in sessions:
                        s_.od = None
                        if cfg.get("od_on", False) and s_.inst == "MNQ":
                            oex = s_.ex if (really and cfg.get("auto_trade", False) and cfg.get("od_live", False)) else None
                            s_.od = od_live.OpeningDriveLive(
                                s_.inst, now.date(), lambda txt: send(cfg, txt, really), oex, risk_fn=lambda: fsx.BOT_RISK_USD,
                                cushion_fn=lambda: executor.Executor.CUSHION.get(cfg.get("trade_account", "")),
                                frac=float(cfg.get("od_frac", 0.6)), mult=float(cfg.get("od_mult", 0.5)),
                                gate=float(cfg.get("od_gate_usd", 4000)))
                    for s_ in sessions:                                   # 2026-11-23: turn-of-month long, PAPER only (tom_paper.py)
                        s_.tom = tom_paper.TurnOfMonthPaper(s_.inst, now.date(), lambda txt: send(cfg, txt, really)) \
                            if cfg.get("tom_paper", True) else None
                    for s_ in sessions:                                   # 2026-11-30: open module positions and their risk after a restart
                        if s_.wil is not None:
                            restore_module(s_.wil, s_.wil.tag, williams_live.PV[s_.inst])
                        if s_.od is not None:
                            restore_module(s_.od, s_.od.tag, od_live.PV[s_.inst])
                    if sess.pmr is not None:
                        restore_module(sess.pmr, f"PMR{now:%m%d}", pmr_live.TICK_USD, "sd")
                    errors_today = 0
                for sess in sessions:
                    tick_session(sess, now, cfg, really, max_age)
                sess = sessions[0]
        except Exception as e:
            errors_today += 1
            log.exception("poll failed")
            if errors_today == 1:
                send(cfg, f"⚠️ A bot hibát észlelt, de fut tovább: {type(e).__name__}: {e}", really)
        time.sleep(cfg.get("poll_seconds", 15))


def tick_session(sess, now, cfg, really, max_age):
    """One poll of one instrument session (MES: ORB + 17 + SOM paper; MNQ: rule 17 only). 2026-10-26: split out of run_live."""
    try:
        sess.report_fills()                                           # first, so fills are reported even without tick data
    except Exception:
        log.exception("report fills failed")
    early_flat(sess, now, cfg, really)                                # 2026-11-30: before the stale-data return
    if (sess.orb_on and getattr(sess, "ex", None) is not None and cfg.get("dynamic_sizing") and "premarket" in sess.st["sent"]
            and executor.Executor.SIZED.get(sess.ex.account) != str(now.date()) and time.time() - getattr(sess, "_size_t", 0) >= 60):
        sess._size_t = time.time(); txt = sess.apply_sizing()         # 2026-11-30: retry until the balance arrives
        if executor.Executor.SIZED.get(sess.ex.account) == str(now.date()):
            send(cfg, "✅ **A méretezés elkészült, a bot újra beléphet.**" + txt, really)
    age = data_age_min(sess.T)
    if age is None or age > max_age:
        if not sess.st.get("stale_warned"):
            send(cfg, f"⚠️ **Nincs friss adat** ({sess.contract}): az utolsó tick "
                      f"{'nincs' if age is None else f'{age / 60:.1f} órája volt'}. Valószínűleg nem fut a Sierra Chart "
                      f"nyitott {sess.inst} charttal. Amíg nem jön adat, a bot nem küld térképet és jelzést.", really)
            sess.st["stale_warned"] = True; sess.save()
        log.warning("stale data %s: age %s min", sess.inst, age)
        return
    if sess.st.get("stale_warned"):                                   # 2026-10-28: re-arm, so every new outage is reported (was once a day)
        send(cfg, f"✅ Az adat újra friss ({sess.inst}), a bot folytatja.", really)
        sess.st["stale_warned"] = False; sess.st["recovered"] = True; sess.save()
    # 2026-11-17 (independent audit, the owner approved): the research built ONH/ONL and the other pre-open levels as of 09:30; live built
    # them at the first poll after 09:25 (ONH/ONL missed 09:25-09:30 on ~7% of days) and after a mid-session restart at the restart
    # time. Now: asof is never later than 09:30, and a 09:25 build is rebuilt once at 09:30 (the map message is not resent).
    t930 = mm.et(now, "09:30")
    if "premarket" not in sess.st["sent"] or sess.levels is None:   # also after a restart mid-session (once() will not resend)
        sess._asof = min(now, t930)
        sess.premarket(asof=sess._asof.strftime("%H:%M"))
    elif now >= t930 and getattr(sess, "_asof", t930) < t930:
        old = dict(sess.levels or {})
        sess._asof = t930
        sess.premarket(asof="09:30")
        diff = {k: (old.get(k), v) for k, v in (sess.levels or {}).items() if old.get(k) != v}
        log.info("levels rebuilt as of 09:30 (%s): %s", sess.inst, diff or "no change")
    if mm.et(now, "09:31") <= now < mm.et(now, "16:00"):
        # 2026-10-13: the Rithmic feed lags a few seconds; evaluate the just-closed minute only once a tick of the new
        # minute has arrived, so its close and delta are final.
        if len(sess.T.window(now.floor("min"), now)):
            sess.step(now.floor("min"))
        if getattr(sess, "ex", None) is not None:
            sess.ex.keepalive()
            sess.retry_pending()
        # 2026-11-09 (the owner): live strategies first. PMR (live) runs before SOM (paper); on 11-09 the SOM step ran first and the
        # PMR order went out 27 s after the candle close (~35 pts later). SOM is only moved after PMR, its logic is unchanged.
        if getattr(sess, "pmr", None) is not None:
            try:
                sess.pmr.step(now)
            except Exception:
                log.exception("premarket range failed")
        if getattr(sess, "od", None) is not None:
            try:
                sess.od.step(now)
            except Exception:
                log.exception("opening drive failed")
        if getattr(sess, "tom", None) is not None:
            try:
                sess.tom.step(now)
            except Exception:
                log.exception("turn of month failed")
        if getattr(sess, "wil", None) is not None:
            try:
                sess.wil.step(now)
            except Exception:
                log.exception("williams failed")
        if getattr(sess, "som", None) is not None:
            try:
                sess.som.step(now)
            except Exception:
                log.exception("session momentum paper failed")
        if now >= mm.et(now, "15:58") and sess.st.get("live_orders"):
            sess.live_flatten("15:58 — napvégi zárás")
        if (now >= mm.et(now, "15:59") and getattr(sess, "ex", None) is not None and sess.ex.dtc is not None
                and "eod_sweep" not in sess.st["sent"]):     # 2026-10-21: no bot order may stay working overnight
            try:
                left = [c for pre in ("ORB", "C17", "NQ17", "SOM", "PMR", "WIL", "ODN") for c in sess.ex.cancel_working(pre)]
                if left:
                    send(cfg, f"⚠️ **Nem sikerült törölni** a bot függő megbízásait: {', '.join(left)}. Töröld kézzel a Sierrában!", really)
            except Exception:
                log.exception("eod sweep failed")
            sess.st["sent"].append("eod_sweep"); sess.save()
    elif now >= mm.et(now, "16:01") and "premarket" in sess.st["sent"]:
        if "fwd_final" not in sess.st["sent"]:               # close any open paper trade at the 16:00 session exit
            if sess.orb_on:
                sess.forward_update(mm.et(now, "16:00"), final=True)
            sess.st["sent"].append("fwd_final"); sess.save()
        sess.daily_summary()


def run_replay(D, cfg, really):
    reg, setups = load_json("evidence_registry.json", {}), load_json("setups.json", [])
    s = Session(cfg.get("inst", "MES"), D, cfg, reg, setups, really)
    s.log_path = os.path.join(HERE, "state", f"replay_forward_log_{D}.csv")
    s.orb_log_path = os.path.join(HERE, "state", f"replay_forward_orb_log_{D}.csv")
    s.retest_log_path = os.path.join(HERE, "state", f"replay_forward_retest_log_{D}.csv")
    for pth in (s.log_path, s.orb_log_path, s.retest_log_path):                       # a replay starts from an empty log
        if os.path.exists(pth):
            os.remove(pth)
    s.st = {"sent": [], "pending": {}}; s.state_p = os.path.join(HERE, "state", f"replay_{D}.json")
    s.premarket("09:30")
    for m in range(1, 391):
        s.step(mm.et(D, "09:30") + pd.Timedelta(minutes=m))
    s.forward_update(mm.et(D, "16:00"), final=True)
    s.daily_summary()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", help="YYYY-MM-DD")
    ap.add_argument("--send", action="store_true", help="in replay mode, also post to Discord")
    a = ap.parse_args()
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_json("bot_config.json", {})
    if a.replay:
        run_replay(a.replay, cfg, a.send)
    else:
        import socket
        _lock = socket.socket()                                   # single instance: a second copy cannot bind the port and exits
        try:
            _lock.bind(("127.0.0.1", 47123))
        except OSError:
            print("A bot már fut egy másik ablakban — ez a példány kilép."); time.sleep(10); raise SystemExit(1)
        run_live(cfg)
