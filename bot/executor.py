"""executor.py - sends the bot's MES orders to Sierra Chart through Sierra's local DTC Protocol Server (JSON encoding).
Sierra routes them to the connected trade service (PropFirm via Rithmic). In Sierra's Trade Simulation Mode the orders are only simulated.
Added 2026-10-08: the bot places the trades itself.

Message types / fields are from C:\\SierraChart\\DTC\\DTCProtocol.h (protocol version 8):
  LOGON_REQUEST 1, LOGON_RESPONSE 2, HEARTBEAT 3, LOGOFF 5, SUBMIT_NEW_SINGLE_ORDER 208, SUBMIT_NEW_OCO_ORDER 201, CANCEL_ORDER 203,
  ORDER_UPDATE 301, CURRENT_POSITIONS_REQUEST 305, POSITION_UPDATE 306. OrderType: 1 market, 2 limit, 3 stop. BuySell: 1 buy, 2 sell.
  TimeInForce: 1 day. OrderStatus 9 = rejected. JSON messages are terminated by a null byte.
Sierra setting needed: Global Settings >> Sierra Chart Server Settings >> DTC Protocol Server: Enable DTC Protocol Server, Listening
Port (11099), Allow Trading, Encoding = JSON, Allowed Incoming IPs = Local Computer Only.

Safety: nothing is sent unless bot_config.json has "auto_trade": true; a STOP_TRADING file next to this module blocks new entries;
max 1 entry per day, max contracts and a daily loss limit are enforced; every action is logged to logs/executor.log.
"""
import json
import logging
import os
import socket
import threading
import time

# 2026-11-26: the research caches kept only full 09:30-16:00 RTH days, so NYSE holidays (futures still trade)
# and early-close days were never tested -> no live entries on them. Source: NYSE holiday / early-close calendar; extend each year.
SKIP_DAYS = set()
# 2026-11-27 (holiday_replay.py on 43 days: ORB +0.20 R n20, 17 +0.18 R n7): trade holiday / early-close days,
# but the CME equity session halts early (12:00 CT on NYSE holidays, 12:15 CT on early-close days) -> no new entries in the last 45 min
# and everything is flattened 15 min before the halt (live_bot). Times ET. Full closures (no data) need no entry.
EARLY_CLOSE = {"2026-11-26": "13:00", "2026-11-27": "13:15", "2026-12-24": "13:15", "2027-01-18": "13:00", "2027-02-15": "13:00", "2027-05-31": "13:00",
               "2027-06-18": "13:00", "2027-07-05": "13:00", "2027-09-06": "13:00", "2027-11-25": "13:00", "2027-11-26": "13:15"}


def early_close_times(day):
    """(last entry, flatten) as ET 'HH:MM' strings for an early-close day, else None."""
    c = EARLY_CLOSE.get(str(day))
    if not c:
        return None
    h, m = map(int, c.split(":")); t = h * 60 + m
    f = lambda x: f"{x // 60:02d}:{x % 60:02d}"
    return f(t - 45), f(t - 15)

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
log = logging.getLogger("executor")
if not log.handlers:
    _fh = logging.FileHandler(os.path.join(HERE, "logs", "executor.log"), encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_fh); log.setLevel(logging.INFO)

MARKET, LIMIT, STOP = 1, 2, 3
BUY, SELL = 1, 2
TIF_DAY = 1
REJECTED = 9


class DTC:
    def __init__(self, host="127.0.0.1", port=11099, client="MarketMapBot"):
        self.host, self.port, self.client = host, port, client
        self.sock, self.buf, self.lock = None, b"", threading.Lock()
        self.msgs = []
        self.logon = None

    def connect(self, timeout=10):
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout)
        self.sock.settimeout(0.2)
        self.send({"Type": 1, "ProtocolVersion": 8, "HeartbeatIntervalInSeconds": 60, "ClientName": self.client})
        t0 = time.time()
        while time.time() - t0 < timeout:
            for m in self.poll():
                if m.get("Type") == 2:
                    self.logon = m
                    return m
        raise TimeoutError("no LOGON_RESPONSE from the Sierra DTC server")

    def heartbeat(self, force=False):
        """2026-11-05: Sierra writes every received heartbeat into its Message Log; one per loop (~every 10 s, per connection)
        flooded it. Send at most one per 25 s (logon asks for 60 s) unless forced (before an order, to find a dead socket)."""
        if force or time.time() - getattr(self, "last_hb", 0) >= 25:
            self.send({"Type": 3}); self.last_hb = time.time()

    def send(self, msg):
        data = json.dumps(msg).encode() + b"\x00"
        with self.lock:
            self.sock.sendall(data)
        if msg.get("Type") != 3:
            log.info("SEND %s", msg)

    def poll(self):
        out = []
        try:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("DTC socket closed by Sierra")
            self.buf += chunk
        except socket.timeout:
            pass
        while b"\x00" in self.buf:
            raw, self.buf = self.buf.split(b"\x00", 1)
            if not raw.strip():
                continue
            try:
                m = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                log.warning("bad json %r", raw[:200]); continue
            out.append(m); self.msgs.append(m)
            # 2026-10-26: no trimming. Callers read replies as msgs[len_before_request:]; the old msgs[-500:] cut kept the
            # length at 500, so after 500 messages every order/position query saw nothing ("nincs mit zárni" with a live
            # position). A new connection is made every day, so the list stays small.
            if m.get("Type") == 3:
                self.heartbeat()
            elif m.get("Type") in (2, 301, 306, 5):
                log.info("RECV %s", m)
        return out

    def wait(self, seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.poll()

    def close(self):
        try:
            self.send({"Type": 5, "Reason": "bye"}); self.sock.close()
        except (OSError, AttributeError):                           # socket already closed / never opened
            pass


def strat_of(tag):
    """Strategy of a bot order tag: ORBmmdd -> ORB, C17mmdd-k -> C17."""
    return ("C17" if tag.startswith("C17") else "C17Q" if tag.startswith("NQ17") else "SOM" if tag.startswith("SOM")
            else "PMR" if tag.startswith("PMR") else tag[:4] if tag.startswith("WIL") else "ODN" if tag.startswith("ODN") else "ORB")


class Executor:
    """Bracket entry for the retest rule: market parent + OCO children (3R limit target, stop at the other OR side)."""

    ALL = []                                                        # every Executor of this process (account-wide size limit)
    SIZED = {}                                                      # 2026-11-30: account -> day its sizing succeeded (no sizing = no entry)
    DLL_HIT = set()                                                 # 2026-11-30: (account, day) once the broker showed the daily loss limit hit
    CUSHION = {}                                                    # 2026-11-13: account -> today's cushion over the MLL (set by apply_sizing)

    def __init__(self, cfg):
        Executor.ALL.append(self)
        self.cfg = cfg
        self.enabled = bool(cfg.get("auto_trade", False))
        self.symbol = cfg.get("dtc_symbol", "MESZ6.CME")
        self.account = cfg.get("trade_account", "")
        self.max_contracts = int(cfg.get("max_contracts", 5))
        self.daily_loss_limit = float(cfg.get("daily_loss_limit_usd", 750))
        self.dtc = None
        self.state = {}

    def _acct(self):
        return {"TradeAccount": self.account} if self.account else {}

    def _ensure(self, force=True):
        if self.dtc is not None:                                    # 2026-10-12: an idle socket was dropped (WinError 10053) -> reconnect
            try:
                self.dtc.poll()
                self.dtc.heartbeat(force)                           # orders/queries force it; the idle keepalive loop does not
                return
            except (OSError, AttributeError):                       # AttributeError: socket None after a failed connect
                log.warning("DTC socket lost, reconnecting")
                try:
                    self.dtc.sock.close()
                except (OSError, AttributeError):                   # the dropped socket may already be closed
                    pass
                self._old_msgs = self.dtc.msgs                      # 2026-10-30: keep the order updates, real_result needs the entry fill
                self.dtc = None
        if self.dtc is None:
            dtc = DTC(port=int(self.cfg.get("dtc_port", 11099)))
            dtc.connect()                                           # 2026-10-26: a refused connect left a socket-less object behind,
            dtc.msgs = getattr(self, "_old_msgs", []) + dtc.msgs
            self.dtc = dtc                                          # so every later call failed until a restart
            # Rithmic symbols in Sierra use scaled prices (DisplayPriceMultiplier 0.01 -> server price = points x 100).
            # 2026-10-09: unscaled prices made Rithmic reject the OCO stop/target while the market entry filled.
            self.dtc.send({"Type": 506, "RequestID": 9, "Symbol": self.symbol, "Exchange": ""})
            t0 = time.time(); self.px_mult = None
            while time.time() - t0 < 5 and self.px_mult is None:
                for m in self.dtc.poll():
                    if m.get("Type") == 507 and m.get("DisplayPriceMultiplier"):
                        self.px_mult = round(1.0 / float(m["DisplayPriceMultiplier"]))
            if not self.px_mult:
                self.dtc = None
                raise RuntimeError("nincs security definition (árszorzó) a Sierrától")
            log.info("price multiplier %s", self.px_mult)

    def keepalive(self):
        """Called from the bot loop: answers heartbeats and reconnects a dropped socket while a position is open."""
        if self.dtc is None:
            return
        try:
            self._ensure(force=False)
        except Exception:
            log.exception("keepalive failed")

    def _px(self, points):
        return round(round(points * 4) / 4 * self.px_mult)

    def _day(self, day):
        st = self.state.setdefault(str(day), {"entries": {}, "loss_usd": 0.0, "open": {}})
        return st

    def open_all(self, day):
        """2026-11-30: every open bot position of this ACCOUNT, each once. MES and MNQ executors share one state dict (share_state), so
        summing over Executor.ALL counted every position twice (open-risk cap and 100-contract limit, since 2026-11-13)."""
        states = {id(x.state): x.state for x in Executor.ALL if x.account == self.account}
        return [o for s in states.values() for o in (s.get(str(day)) or {}).get("open", {}).values()]

    def open_pl(self, timeout=2.0):
        """2026-11-30: (any position open?, open profit/loss) of the whole account from the broker (DTC 305/306, every symbol).
        None = no answer. The broker's balance includes the open P&L; sizing must only use closed results."""
        n0 = len(self.dtc.msgs); rid = 44
        self.dtc.send({"Type": 305, "RequestID": rid, **self._acct()})
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.dtc.poll()
            ans = [m for m in self.dtc.msgs[n0:] if m.get("Type") == 306 and m.get("RequestID") == rid]
            if ans and ans[-1].get("MessageNumber") == ans[-1].get("TotalNumberMessages"):
                pos = [m for m in ans if m.get("Quantity") and (not m.get("TradeAccount") or m.get("TradeAccount") == self.account)]
                return bool(pos), sum(float(m.get("OpenProfitLoss") or 0.0) for m in pos)
        return None

    def day_pl(self, timeout=2.0):
        """2026-11-30: today's P&L of the whole account from the broker (DTC 600 DailyProfitLoss: all instruments, manual trades too).
        Returns as soon as the answer is there (the old check waited a fixed 4 s before every entry). None = no answer."""
        n0 = len(self.dtc.msgs)
        self.dtc.send({"Type": 601, "RequestID": 43, **self._acct()})
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.dtc.poll()
            for m in self.dtc.msgs[n0:]:
                if (m.get("Type") == 600 and m.get("DailyProfitLoss") is not None
                        and (not m.get("TradeAccount") or m.get("TradeAccount") == self.account)):
                    return float(m["DailyProfitLoss"])
        return None

    def blocked(self, day, strat="ORB", max_entries=1, d=0, qty=0):
        if not self.enabled:
            return "auto_trade ki van kapcsolva (bot_config.json)"
        if os.path.exists(os.path.join(HERE, "STOP_TRADING")):
            return "STOP_TRADING fájl létezik (vészkapcsoló)"
        if str(day) in SKIP_DAYS:                                   # 2026-11-26: research data had full days only
            return "ünnepnap / rövidített nap: a stratégiák ilyen napon nincsenek tesztelve, nem lépek be"
        ec = early_close_times(day)                                 # 2026-11-27: early-close day -> no entries in the last 45 min
        if ec:
            import pandas as _pd
            now_et = _pd.Timestamp.now(tz="America/New_York").strftime("%H:%M")
            if now_et >= ec[0]:
                return f"rövidített nap: {ec[0]} ET után már nem lépek be (a piac korán zár)"
        st = self._day(day)
        if st["open"]:
            if not self.cfg.get("parallel_same_direction", False):  # one account, one contract: positions would net, so one at a time
                return "már van nyitott bot-pozíció (" + ", ".join(st["open"]) + ")"
            # 2026-10-24: ORB and 17 may run in parallel, but only in the same direction (PropFirm forbids long + short in one
            # contract as hedging) and one position per strategy.
            # 2026-11-05: a strategy may stack up to max_stack positions in the same direction (two 17 levels at one price;
            # 150K sim 2022-26: 0 busts, p75 pass 6.5 -> 5.1 months, extra trades +0.25 / +0.45 R)
            n_same = sum(strat_of(t) == strat for t in st["open"])
            if n_same >= int(self.cfg.get("max_stack", {}).get(strat, 1)):
                return f"már van nyitott {strat}-pozíció"
            if any(o["d"] != d for o in st["open"].values()):
                return "ellentétes irányú bot-pozíció van nyitva (PropFirm: long + short egyszerre tilos)"
        # 2026-11-05: PropFirm's 100-micro limit is per account, so count the open bot positions of every instrument (MES + MNQ
        # executors run in one process), not only this one. Checked even when this instrument has nothing open.
        tot = int(qty) + sum(int(o["qty"]) for o in self.open_all(day))
        if tot > int(self.cfg.get("max_total_contracts", 40)):
            return f"az összes nyitott méret (MES + MNQ) túllépné a limitet ({tot} > {self.cfg.get('max_total_contracts', 40)})"
        if st["entries"].get(strat, 0) >= max_entries:
            return f"ma már volt {max_entries} {strat}-belépés (napi max)"
        if st["loss_usd"] <= -self.daily_loss_limit:
            return "napi veszteség-limit elérve"
        return None

    def enter(self, day, d, qty, stop_px, target_px, tag, strat="ORB", max_entries=1, risk_usd_per_contract=None):
        """d = +1 long / -1 short; prices in index points. Returns (ok, text)."""
        qty = int(min(qty, self.max_contracts))
        if self.cfg.get("dynamic_sizing") and Executor.SIZED.get(self.account) != str(day):   # 2026-11-30: fail closed
            return False, "nincs mai egyenleg / méretezés, ezért nem lépek be (a bot percenként újrapróbálja)"
        if self.cfg.get("open_risk_cap") and not risk_usd_per_contract:
            return False, "a trade kockázata ismeretlen, ezért nem lépek be"
        if any(o.get("risk") is None for o in self.open_all(day)):
            return False, "van nyitott bot-pozíció ismeretlen kockázattal, ezért nem lépek be"
        opened = sum(int(o["qty"]) for o in self.open_all(day))
        qty = max(0, min(qty, int(self.cfg.get("max_total_contracts", 40)) - opened))   # shrink to the account limit rather than skip
        # 2026-11-13 (risk-managed sizing; williams_gate.py 0% bust): the $ risk of all open bot trades on the account may not
        # exceed open_risk_cap x today's cushion; a new trade shrinks to fit, or is skipped.
        cap = self.cfg.get("open_risk_cap"); cush = Executor.CUSHION.get(self.account)
        if cap and cush is not None and risk_usd_per_contract:
            open_risk = sum(float(o["risk"]) for o in self.open_all(day))
            room = float(cap) * float(cush) - open_risk
            fit = int(max(0.0, room) // float(risk_usd_per_contract))
            if fit < qty:
                log.info("open-risk cap: %s %s -> %s (open %.0f $, cap %.0f $)", tag, qty, fit, open_risk, float(cap) * float(cush))
                qty = fit
                if qty <= 0:
                    return False, (f"kockázati plafon: már 1 kontraktus is {float(risk_usd_per_contract or 0):,.0f} $ kockázat lenne, "
                                   f"a plafon {float(cap) * float(cush):,.0f} $ (a puffer fele)"
                                   + (f", ebből már {open_risk:,.0f} $ nyitott trade-ekben" if open_risk > 0 else ""))
        why = self.blocked(day, strat, max_entries, d, qty)
        if why:
            return False, why
        if qty <= 0:
            return False, "méret 0"
        try:
            self._ensure()
        except Exception as e:
            log.exception("DTC connect failed")
            return False, f"nincs kapcsolat a Sierra DTC-szerverrel: {e}"
        lim = self.cfg.get("prop_dll_usd")                         # 2026-11-30: PropFirm daily loss limit, whole account, every entry
        if lim:
            k = (self.account, str(day))
            if k not in Executor.DLL_HIT:
                try:
                    pl = self.day_pl()
                except Exception as e:
                    log.exception("daily P&L query failed"); return False, f"a napi eredmény nem kérdezhető le, ezért nem lépek be: {e}"
                if pl is None:
                    return False, "a bróker nem küldte a napi eredményt, ezért nem lépek be"
                if pl <= -float(lim):
                    Executor.DLL_HIT.add(k)
            if k in Executor.DLL_HIT:
                return False, f"napi veszteség-limit ({float(lim):,.0f} $) elérve ezen a számlán"
        pid = f"{tag}-P"
        side, exit_side = (BUY, SELL) if d > 0 else (SELL, BUY)
        n0 = len(self.dtc.msgs)
        self.dtc.send({"Type": 208, "Symbol": self.symbol, "Exchange": "", "ClientOrderID": pid, "OrderType": MARKET, "BuySell": side,
                       "Quantity": qty, "TimeInForce": TIF_DAY, "IsAutomatedOrder": 1, "IsParentOrder": 1, **self._acct()})
        self.dtc.send({"Type": 201, "Symbol": self.symbol, "Exchange": "", "ParentTriggerClientOrderID": pid,
                       "ClientOrderID_1": f"{tag}-T", "OrderType_1": LIMIT, "BuySell_1": exit_side, "Price1_1": self._px(target_px),
                       "Quantity_1": qty,
                       "ClientOrderID_2": f"{tag}-S", "OrderType_2": STOP, "BuySell_2": exit_side, "Price1_2": self._px(stop_px), "Quantity_2": qty,
                       "TimeInForce": TIF_DAY, "IsAutomatedOrder": 1, **self._acct()})
        st = self._day(day)
        st["entries"][strat] = st["entries"].get(strat, 0) + 1
        st["open"][tag] = dict(tag=tag, d=d, qty=qty, risk=float(qty * (risk_usd_per_contract or 0.0)))
        self.dtc.wait(2)
        rej = [m for m in self.dtc.msgs[n0:] if m.get("Type") == 301 and m.get("OrderStatus") == REJECTED]
        if rej:
            why = str(rej[-1].get("InfoText", rej[-1]))
            if any(m.get("ClientOrderID") == pid for m in rej):          # the entry itself was rejected: nothing is open
                st["open"].pop(tag, None)
                return False, "belépés elutasítva: " + why
            # entry filled but the protective stop/target was rejected -> never leave a naked position: close it at market
            ok, msg = self.flatten(day, "a stop/cél elutasítva", tag)
            return False, f"stop/cél elutasítva ({why}) → pozíció azonnal zárva: {msg}"
        return True, f"elküldve: {'BUY' if d > 0 else 'SELL'} {qty} {self.symbol} market + OCO (cél {round(target_px * 4) / 4:.2f}, stop {round(stop_px * 4) / 4:.2f})"

    def flatten(self, day, reason, tag=None):
        """Cancel the bracket children and close the bot's position (the one with this tag, or the only open one) at market."""
        opn = self._day(day)["open"]
        if tag is None and len(opn) == 1:
            tag = next(iter(opn))
        op = opn.get(tag) if tag else None
        if not op or not self.enabled:
            return False, "nincs nyitott bot-pozíció"
        try:
            self._ensure()
        except Exception as e:
            log.exception("DTC connect failed")
            return False, f"nincs kapcsolat a Sierra DTC-szerverrel: {e}"
        try:
            # 2026-10-21: cancelling by ClientOrderID is rejected by Sierra ("Order with ServerOrderID does not exist"), so the
            # protective stop stayed working after the close and later opened a new position. Cancel by ServerOrderID and verify.
            others = [t for t in opn if t != tag]
            had = self.working_orders(f"{op['tag']}-") if others else None
            if others and not had:                                  # ask twice before concluding the bracket is gone
                self.dtc.wait(1); had = self.working_orders(f"{op['tag']}-")
            left = self.cancel_working(f"{op['tag']}-")
            if left:
                return False, f"a stop/cél törlése nem sikerült ({', '.join(left)}), ezért nem zárok — nézd meg a Sierrában!"
            pos = self.position()                                   # never send a closing order larger than the real position
            if others and not had:
                # 2026-10-24 parallel trades: the net position also holds the other strategy's contracts, so it cannot tell whether
                # this one is still open. No working stop/target of this trade = its bracket already closed it -> close nothing.
                qty = 0
            elif pos is None:                                       # no answer: assume the bot's position is still open
                log.warning("position unknown, closing the bot's quantity %s", op["qty"]); qty = op["qty"]
            else:
                qty = min(op["qty"], abs(pos)) if pos * op["d"] > 0 else 0
            if qty == 0:
                opn.pop(tag, None)
                return True, f"nincs mit zárni ({reason}): a számlán nincs ilyen irányú pozíció (stop/cél vagy kézi zárás már zárta)"
            self.dtc.send({"Type": 208, "Symbol": self.symbol, "Exchange": "", "ClientOrderID": f"{op['tag']}-X", "OrderType": MARKET,
                           "BuySell": SELL if op["d"] > 0 else BUY, "Quantity": qty, "TimeInForce": TIF_DAY, "IsAutomatedOrder": 1,
                           **self._acct()})
            self.dtc.wait(2)
        except OSError as e:                                        # connection dropped in the middle: keep the position, retry later
            log.exception("flatten failed"); self.dtc = None
            return False, f"zárás nem ment ki, megszakadt a kapcsolat: {e}"
        opn.pop(tag, None)
        return True, f"zárás ({reason}): {qty} kontraktus market"

    WORKING = {1, 2, 3, 4, 5, 6, 10}                                # DTC OrderStatus: sent, pending open/child, open, pending
                                                                    # cancel-replace / cancel, partially filled

    def working_orders(self, prefix=""):
        """Working orders on self.symbol whose ClientOrderID starts with prefix: list of (ClientOrderID, ServerOrderID)."""
        n0 = len(self.dtc.msgs)
        self.dtc.send({"Type": 300, "RequestID": 12, **self._acct()})
        t0 = time.time()                                            # 2026-11-30: until the answer is complete (was a fixed 2 s: exits 6 s late)
        while time.time() - t0 < 2:
            self.dtc.poll()
            ans = [m for m in self.dtc.msgs[n0:] if m.get("Type") == 301 and m.get("RequestID") == 12]
            if ans and (ans[-1].get("NoOrders") or ans[-1].get("MessageNumber") == ans[-1].get("TotalNumMessages")):
                break
        last = {}
        for m in self.dtc.msgs[n0:]:
            if m.get("Type") == 301 and m.get("ServerOrderID"):
                last[m["ServerOrderID"]] = m                        # newest status per order
        return [(m.get("ClientOrderID", ""), sid) for sid, m in last.items()
                if m.get("OrderStatus") in self.WORKING and m.get("Symbol") == self.symbol and m.get("ClientOrderID", "").startswith(prefix)]

    def cancel_working(self, tag, tries=3):
        """Cancel every working order of this bot trade (ClientOrderID tag-...) by ServerOrderID; returns what is still working."""
        left = self.working_orders(tag)
        for _ in range(tries):
            if not left:
                return []
            n1 = len(self.dtc.msgs)
            for cid, sid in left:
                self.dtc.send({"Type": 203, "ServerOrderID": sid, "ClientOrderID": cid, **self._acct()})
            t0 = time.time(); ids = {sid for _, sid in left}          # 2026-11-30: until every order is final (filled / canceled), at most 2 s
            while time.time() - t0 < 2:
                self.dtc.poll()
                if ids <= {m.get("ServerOrderID") for m in self.dtc.msgs[n1:] if m.get("Type") == 301 and m.get("OrderStatus") in (7, 8)}:
                    break
            left = self.working_orders(tag)
        log.error("could not cancel %s", left)
        return [c for c, _ in left]

    def account_summary(self, day, point_usd=5.0):
        """Today's real fills on the account (DTC 303/304) and the balance (601/600) for the evening summary.
        Returns dict(fills=[(time_et, side, qty, price_pts)], realized_usd (gross, closed round turns), balance)."""
        import datetime as _dt
        from zoneinfo import ZoneInfo
        self._ensure()
        n0 = len(self.dtc.msgs)
        self.dtc.send({"Type": 601, "RequestID": 31, **self._acct()})
        self.dtc.send({"Type": 303, "RequestID": 32, "NumberOfDays": 2, **self._acct()})
        self.dtc.wait(4)
        msgs = self.dtc.msgs[n0:]
        bal = next((m for m in msgs if m.get("Type") == 600), {})
        ny = ZoneInfo("America/New_York")
        fills = []
        for m in msgs:
            if m.get("Type") != 304 or not m.get("Quantity") or m.get("Symbol") != self.symbol:
                continue
            t = _dt.datetime.fromtimestamp(m["DateTime"], ny)
            if t.date() == day:
                fills.append((t.strftime("%H:%M:%S"), "BUY" if m["BuySell"] == BUY else "SELL", int(m["Quantity"]), m["Price"] / self.px_mult))
        cash = sum((p if s == "SELL" else -p) * q for _, s, q, p in fills) * point_usd
        net_q = sum((q if s == "BUY" else -q) for _, s, q, _ in fills)
        # 2026-10-29: Rithmic's CashBalance is the start-of-day balance until the overnight settlement (10-28: 50,259 at 16:01 ET
        # after a -1,094.75 day), so the end-of-day record and the MLL lagged a day. Add today's P&L.
        cb = bal.get("CashBalance")
        balance = None if cb is None else float(cb) + float(bal.get("DailyProfitLoss") or 0)
        return dict(fills=fills, realized_usd=cash if net_q == 0 else None, open_qty=net_q, balance=balance)

    def position(self):
        """Current net position in self.symbol on the trade account (None if no answer)."""
        n0 = len(self.dtc.msgs)
        self.dtc.send({"Type": 305, "RequestID": 11, **self._acct()})
        t0 = time.time()
        while time.time() - t0 < 3:
            self.dtc.poll()
            ans = [m for m in self.dtc.msgs[n0:] if m.get("Type") == 306 and m.get("RequestID") == 11]
            if ans and ans[-1].get("MessageNumber") == ans[-1].get("TotalNumberMessages"):
                q = sum(int(m.get("Quantity") or 0) for m in ans if m.get("Symbol") == self.symbol)
                return q
        return None

    def closed(self, day, usd, tag=None):
        st = self._day(day)
        if tag:
            st["open"].pop(tag, None)
        else:
            st["open"].clear()
        st["loss_usd"] += min(0.0, usd)


def self_test(port=11099):
    """Connects, logs on, asks for positions; sends NO order. For the first check after enabling the Sierra DTC server."""
    c = DTC(port=port)
    r = c.connect()
    c.send({"Type": 305, "RequestID": 1})
    c.wait(3)
    c.close()
    return r, [m for m in c.msgs if m.get("Type") == 306]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    r, pos = self_test()
    print("LOGON:", {k: r.get(k) for k in ("Result", "ResultText", "ServerName", "TradingIsSupported", "OCOOrdersSupported",
                                             "BracketOrdersSupported", "SymbolExchangeDelimiter")})
    print("POSITIONS:", pos)
