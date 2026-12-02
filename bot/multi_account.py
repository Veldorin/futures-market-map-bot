"""multi_account.py - the owner 2026-11-10: one signal -> several PropFirm accounts, each sized from its OWN cushion.

The primary account works exactly as before (executor.Executor, state\\prop_account.json, all messages). Follower accounts
(bot_config.json "followers": [...]) mirror every entry / close / cancel of the primary at the same moment, with their own
quantity:  qty_follower = floor(qty_primary x risk_follower / risk_primary)  (so the VA / trend / PMR multipliers carry over),
at least 1 contract for ORB and 17 MES if the primary trades, capped by the follower's own contract limit (optionally tiered by
profit, e.g. the PropFirm live / funded scaling plans). A follower error never blocks or changes the primary.

Follower config keys (all optional except trade_account):
  trade_account, enabled (true), prop_start_balance, prop_mll_usd, dyn_k, dyn_min_usd, dyn_max_usd (null = no $ cap),
  brake_cushion_usd, brake_k (2026-11-23), max_total_contracts, contract_tiers [[profit_below, max_micros], ...] (last tier applies above), lock_at_profit (default = mll),
  label (short name for messages)
Each follower keeps its balance history in state\\prop_account_<trade_account>.json (same format as the primary)."""
import json
import logging
import os

import numpy as np
import pandas as pd

import executor

HERE = os.path.dirname(os.path.abspath(__file__))
log = logging.getLogger("live_bot")


def follower_sizing(fc, balance, eod_day=None):
    """Same rules as live_bot.prop_sizing, for one follower config. EOD trailing MLL from the highest close of the days BEFORE today,
    locked at start + 100 once the peak reaches start + lock_at_profit (+100 for the eval/funded rule). Returns dict incl. risk, cap."""
    acct = fc["trade_account"]
    p = os.path.join(HERE, "state", f"prop_account_{acct}.json")
    start = float(fc.get("prop_start_balance", 150000)); dd = float(fc.get("prop_mll_usd", 4500))
    s = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"peak": start, "days": {}}
    if eod_day is not None and balance is not None:
        s["days"][str(eod_day)] = balance
        s["peak"] = max(s["peak"], balance)
        json.dump(s, open(p, "w", encoding="utf-8"), indent=1)
    today = str(pd.Timestamp.now(tz="America/New_York").date())
    peak = max([start] + [v for k, v in s["days"].items() if k < today])
    lock_at = float(fc.get("lock_at_profit", dd + 100))
    locked = peak >= start + lock_at
    mll = start + 100 if locked else peak - dd
    bal = balance if balance is not None else s["peak"]
    cushion = bal - mll
    k, lo = float(fc.get("dyn_k", 5)), float(fc.get("dyn_min_usd", 50))
    if fc.get("brake_cushion_usd") and cushion < float(fc["brake_cushion_usd"]):   # 2026-11-23: same emergency brake as the primary
        k = float(fc.get("brake_k", 8))
    hi = fc.get("dyn_max_usd", 800)
    risk = max(lo, cushion / k) if hi is None else float(np.clip(cushion / k, lo, float(hi)))
    cap = int(fc.get("max_total_contracts", 100))
    tiers = fc.get("contract_tiers")
    if tiers:
        prof = bal - start
        cap = next((int(c) for below, c in tiers if prof < float(below)), int(tiers[-1][1]))
    return dict(balance=balance, peak=peak, mll=mll, locked=locked, cushion=cushion, risk=float(risk), cap=cap)


class Follower:
    def __init__(self, fc, base_cfg, symbol):
        self.fc = fc
        self.label = fc.get("label") or fc["trade_account"][-6:]
        cfg = dict(base_cfg, trade_account=fc["trade_account"], dtc_symbol=symbol,
                   max_total_contracts=int(fc.get("max_total_contracts", base_cfg.get("max_total_contracts", 100))),
                   prop_dll_usd=fc.get("prop_dll_usd"))
        self.ex = executor.Executor(cfg)
        self.risk = None                                             # $ risk per trade today (set by size())
        self.z = None
        self.open_p = os.path.join(HERE, "state", f"follower_open_{fc['trade_account']}.json")
        try:                                                         # open bot positions survive a bot restart
            self.ex.state = json.load(open(self.open_p, encoding="utf-8")) if os.path.exists(self.open_p) else {}
        except Exception:
            self.ex.state = {}

    def save(self):
        try:
            json.dump(self.ex.state, open(self.open_p, "w", encoding="utf-8"), indent=1)
        except Exception:
            log.exception("follower %s state save failed", self.label)

    def size(self, day=None):
        """Today's risk from the follower's own balance (DTC 600). Keeps the last value if the broker does not answer."""
        try:
            bal = self.ex.account_summary(day or pd.Timestamp.now(tz="America/New_York").date()).get("balance")
        except Exception:
            log.exception("follower %s balance failed", self.label); bal = None
        if bal is None and self.z is not None:
            return self.z
        if bal is None:                                              # 2026-11-30: no balance -> no size, no entry (fail closed)
            return dict(cushion=0.0, risk=0.0, cap=0, mll=0.0, locked=False, balance=None, peak=0.0)
        z = follower_sizing(self.fc, bal)
        executor.Executor.SIZED[self.fc["trade_account"]] = str(day or pd.Timestamp.now(tz="America/New_York").date())
        self.z, self.risk = z, z["risk"]
        self.ex.cfg["max_total_contracts"] = z["cap"]
        executor.Executor.CUSHION[self.fc["trade_account"]] = z["cushion"]      # 2026-11-13: open-risk cap per account
        return z


PRIMARY_ICON, FOLLOWER_ICON = "🆕", "🕰️"


def strat_name(s):
    return {"ORB": "ORB", "C17": "17-es", "PMR": "PMR", "ODN": "Opening Drive"}.get(s, "Williams" if str(s).startswith("W") else str(s))


class MultiExecutor(executor.Executor):
    """The primary account's Executor plus followers. Every public action of the primary is mirrored to the followers."""

    def __init__(self, cfg, followers_cfg=(), primary_risk_fn=None, notify=None):
        super().__init__(cfg)
        self.followers = [Follower(fc, cfg, self.symbol) for fc in followers_cfg if fc.get("enabled", True) and fc.get("trade_account")]
        self.primary_risk_fn = primary_risk_fn or (lambda: None)
        self.notify = notify or (lambda txt: None)

    # ---- sizing
    def size_followers(self, day=None):
        """Call once a day (premarket). Returns a short text for the premarket message."""
        out = []
        for f in self.followers:
            z = f.size(day)
            out.append(f"{f.label}: puffer ${z['cushion']:,.0f} → {z['risk']:.0f} $/trade, max {z['cap']} micro")
        return ("\nKövető számlák: " + " · ".join(out)) if out else ""

    def _fqty(self, f, qty, strat, rpc=None):
        pr = self.primary_risk_fn()
        if not pr or f.risk is None:
            return 0
        cush = (f.z or {}).get("cushion")
        # 2026-11-23: the follower follows the SAME rules as a primary of its own size: Williams / OD only above their cushion gate,
        # PMR takes 1 contract when its stop <= pmr_min1_tol x the follower's risk (sim from a $530 cushion: median 9.1 -> 6.6 months)
        if str(strat).startswith("W") and cush is not None and cush < float(self.cfg.get("williams_gate_usd", 4000)):
            return 0
        if strat == "ODN" and cush is not None and cush < float(self.cfg.get("od_gate_usd", 4000)):
            return 0
        q = int(qty * f.risk / pr)
        if q == 0 and qty > 0 and strat in ("ORB", "C17") and self.cfg.get("min_one_mes"):
            q = 1
        tol = float(self.cfg.get("pmr_min1_tol", 0) or 0)
        if q == 0 and qty > 0 and strat == "PMR" and tol and rpc and rpc <= tol * f.risk:
            q = 1
        return q

    # ---- mirrored actions
    def enter(self, day, d, qty, stop_px, target_px, tag, strat="ORB", max_entries=1, risk_usd_per_contract=None):
        ok, msg = super().enter(day, d, qty, stop_px, target_px, tag, strat, max_entries, risk_usd_per_contract)
        if not ok:
            return ok, msg                                           # the primary did not enter: followers do not either
        def one(f):                                                  # followers in parallel: each has its own DTC socket
            try:
                fq = self._fqty(f, qty, strat, risk_usd_per_contract)
                if fq <= 0:
                    return f"{f.label}: ⏸️ a puffere alapján 0 kontraktus, kimarad"
                fok, fmsg = f.ex.enter(day, d, fq, stop_px, target_px, tag, strat, max_entries, risk_usd_per_contract)
                f.save()
                if fok:
                    rq = int(f.ex._day(day)["open"].get(tag, {}).get("qty") or fq)
                    inst = "MNQ" if "MNQ" in f.ex.symbol else "MES"
                    return (f"{f.label}: ✅ {rq} {inst}"
                            + (f" · kockázat ≈ ${rq * risk_usd_per_contract:,.0f}" if risk_usd_per_contract else ""))
                return f"{f.label}: ⛔ {fmsg}"
            except Exception as e:
                log.exception("follower %s enter failed", f.label)
                return f"{f.label}: ⛔ hiba: {e}"
        lines = []
        if self.followers:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(self.followers)) as pool:
                lines = list(pool.map(one, self.followers))
        if lines:                                                    # 2026-11-23 (the owner): one clear block, every account on its own line
            try:
                pq = int(self._day(day)["open"].get(tag, {}).get("qty") or qty)
            except Exception:
                pq = qty
            inst = "MNQ" if "MNQ" in self.symbol else "MES"
            head = (f"👥 **Számlák — BELÉPÉS** · {strat_name(strat)} {'LONG 📈' if d > 0 else 'SHORT 📉'} · stop {stop_px:.2f}"
                    + (f" · cél {target_px:.2f}" if target_px else ""))
            body = [f"{PRIMARY_ICON} **{self.label()}:** ✅ {pq} {inst}"
                    + (f" · kockázat ≈ ${pq * risk_usd_per_contract:,.0f}" if risk_usd_per_contract else "")]
            for f, ln in zip(self.followers, lines):
                body.append(f"{FOLLOWER_ICON} **{f.label}:** " + ln.split(": ", 1)[-1])
            self.notify(head + "\n" + "\n".join(body))
        return ok, msg

    def label(self):
        return self.cfg.get("label") or ("Fő " + self.account.split("-")[1][-4:] if "-" in self.account else "Fő számla")

    def follower_fills(self):
        """2026-11-23 (the owner): the followers' stop / target / time-exit fills as nice lines with the real $ result. Each fill once
        (remembered in the follower state, so a restart does not repeat it)."""
        out = []
        for f in self.followers:
            ex = f.ex
            if ex.dtc is None:
                continue
            try:
                seen = ex.state.setdefault("fills_reported", [])
                mult = getattr(ex, "px_mult", None) or 1
                pv = 2.0 if "MNQ" in ex.symbol else 5.0
                inst = "MNQ" if "MNQ" in ex.symbol else "MES"
                done = {}
                for m in ex.dtc.msgs:
                    cid = str(m.get("ClientOrderID") or "")
                    if (m.get("Type") == 301 and m.get("OrderStatus") == 7 and m.get("Symbol") == ex.symbol and "-" in cid
                            and (not m.get("TradeAccount") or m.get("TradeAccount") == ex.account)):   # 2026-11-24: DTC sends all accounts
                        done[cid] = m
                for cid, m in done.items():
                    if not cid.endswith(("-S", "-T", "-X")) or cid in seen:
                        continue
                    seen.append(cid)
                    tag = cid[:-2]; ent = done.get(tag + "-P")
                    px = float(m.get("AverageFillPrice") or m.get("LastFillPrice") or 0) / mult
                    q = int(m.get("FilledQuantity") or 0)
                    kind = {"S": "🛑 STOP", "T": "🎯 CÉL", "X": "⏱️ időzárás"}[cid[-1]]
                    if ent:
                        e = float(ent.get("AverageFillPrice") or 0) / mult
                        dd = 1 if ent.get("BuySell") == 1 else -1
                        usd = dd * (px - e) * q * pv
                        out.append(f"{FOLLOWER_ICON} **{f.label}:** {kind} · {q} {inst} {e:.2f} → {px:.2f} = "
                                   f"**{'+' if usd >= 0 else '−'}${abs(usd):,.2f}** {'✅' if usd > 0 else '❌'}")
                    else:
                        out.append(f"{FOLLOWER_ICON} **{f.label}:** {kind} · {q} {inst} @ {px:.2f}")
                f.save()
            except Exception:
                log.exception("follower %s fill report failed", f.label)
        return out

    def flatten(self, day, reason, tag=None):
        res = super().flatten(day, reason, tag)
        for f in self.followers:
            try:
                if tag is not None and tag not in f.ex._day(day)["open"]:
                    continue
                fok, fmsg = f.ex.flatten(day, reason, tag)
                f.save()
                if not fok and "nincs nyitott" not in fmsg:
                    self.notify(f"🤖 **Követő {f.label} ⛔** {fmsg}")
            except Exception as e:
                log.exception("follower %s flatten failed", f.label); self.notify(f"🤖 **Követő {f.label} ⛔** zárási hiba: {e}")
        return res

    def closed(self, day, usd, tag=None):
        super().closed(day, usd, tag)
        for f in self.followers:
            try:
                f.ex.closed(day, 0.0, tag)                           # follower $ result comes from its own broker balance
                f.save()
            except Exception:
                log.exception("follower %s closed failed", f.label)

    def cancel_working(self, tag, tries=3):
        left = super().cancel_working(tag, tries)
        for f in self.followers:
            try:
                if f.ex.dtc is None:
                    continue
                fl = f.ex.cancel_working(tag, tries)
                left += [f"{f.label}:{c}" for c in fl]
            except Exception:
                log.exception("follower %s cancel failed", f.label)
        return left

    def keepalive(self):
        super().keepalive()
        for f in self.followers:
            f.ex.keepalive()

    def follower_day_summary(self, day):
        """Evening text: each follower's broker balance and today's P&L (DTC 600) and its new EOD record."""
        out = []
        for f in self.followers:
            try:
                f.ex._ensure()
                n0 = len(f.ex.dtc.msgs)
                f.ex.dtc.send({"Type": 601, "RequestID": 41, **f.ex._acct()}); f.ex.dtc.wait(2)
                bal = next((m for m in f.ex.dtc.msgs[n0:] if m.get("Type") == 600), None)
                if bal is None or bal.get("CashBalance") is None:
                    out.append(f"{f.label}: nincs egyenleg-válasz"); continue
                dp = float(bal.get("DailyProfitLoss") or 0)
                b = float(bal["CashBalance"]) + dp
                z = follower_sizing(f.fc, b, eod_day=day)
                start = float(f.fc.get("prop_start_balance", 150000))
                left = start + float(f.fc.get("prop_target_usd", 9000)) - b
                out.append(f"{FOLLOWER_ICON} **{f.label}** {'🟢' if dp > 0 else '🔴' if dp < 0 else '⚪'}\n"
                           f"  ma **{'+' if dp >= 0 else '−'}${abs(dp):,.2f}** · egyenleg ${b:,.0f} · profit ${b - start:+,.0f}\n"
                           f"  puffer ${z['cushion']:,.0f} → holnap {z['risk']:.0f} $/trade · célig még ${max(left, 0):,.0f}")
            except Exception as e:
                log.exception("follower %s summary failed", f.label); out.append(f"{f.label}: hiba ({e})")
        return ("\n👥 **Követő számlák (bróker, jutalékkal):**\n" + "\n".join(out)) if out else ""


def share_state(a, b):
    """MES and MNQ executors of the same accounts share open positions / entries / daily loss (one account = one state)."""
    a.state = b.state
    for fa, fb in zip(getattr(a, "followers", []), getattr(b, "followers", [])):
        fa.ex.state = fb.ex.state
