"""market_map.py - Market Map v1 engine: the TopstepX-style-style level map for one NY session, straight from Sierra Chart files.

Usage:  python market_map.py [--inst MES|ES] [--date YYYY-MM-DD] [--asof HH:MM]
        defaults: MES, today (ET), now (ET). Writes market_map/output/<INST>_<date>_<HHMM>.md and prints it.

What it does: reads the front contract's .scid ticks (read-only memmap) and the .dly daily bars, builds every level that
EXP-020 audited as buildable, with the same definitions as the research dataset (c30_exp020_level_dataset.py):
  YH/YL (ETH), YH_RTH/YL_RTH, YVAH/YVAL/YPOC (RTH profile), SETTLE, LWH/LWL, PMH/PML, developing month H/L,
  SMA50 (futures proxy), ONH/ONL, Asia H/L (18:00-03:00 ET), London H/L (03:00-09:30 ET), NYO, ORB5, ORB15, IB60,
  VWAP and +-1/2 sd (anchored 09:30), session running H/L, 25/50-point round levels.
Only values known at `asof` are used (ORB5 after 09:35, etc.). No signal, no probability: the evidence section is read
from evidence_registry.json, which only holds results of completed, pre-registered experiments.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Claude\Claude Brain\10 Projektek\Trading Research\Code")
import c00_common as c00                                   # noqa: E402  expiry(), is_front_month()
import c01_build_cache as c01                              # noqa: E402  DT record layout
from c02_sessions import value_area                        # noqa: E402  same VA algorithm as the research

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"C:\SierraChart\Data"
TZ = "America/New_York"
EPOCH = pd.Timestamp("1899-12-30", tz="UTC")
TICK = 0.25


def us(ts):
    return int((ts.tz_convert("UTC") - EPOCH) / pd.Timedelta(microseconds=1))


class Ticks:
    """Read-only view of one contract's tick data; slices by ET time window.
    Two sources: the Denali file (e.g. MESZ26-CME.scid, history until 2026-10-01) and, since 2026-10-08, the PropFirm Rithmic feed file
    (e.g. MESZ6.CME.scid, one-digit year). The Rithmic file is used only AFTER the last Denali record, so the research history stays
    exactly as it was. Sierra stores the Rithmic prices x100 (7804.75 -> 780475); they are scaled back here."""
    def __init__(self, contract):
        self.p_old = os.path.join(DATA, f"{contract}-CME.scid")
        self.p_new = os.path.join(DATA, f"{contract[:-2]}{contract[-1]}.CME.scid")
        self._sizes = None
        self._reload()

    @staticmethod
    def _map(p):
        n = (os.path.getsize(p) - 56) // 40 if os.path.exists(p) else 0
        return np.memmap(p, dtype=c01.DT, mode="r", offset=56, shape=(n,)) if n > 0 else None

    def _reload(self):
        """Re-map the files when they have grown (a live bot keeps one Ticks object for the whole session)."""
        sizes = tuple(os.path.getsize(p) if os.path.exists(p) else -1 for p in (self.p_old, self.p_new))
        if sizes == self._sizes:
            return
        self._sizes = sizes
        self.old = self._map(self.p_old)
        if self.old is None:
            self.old = np.empty(0, dtype=c01.DT)
        self.new = self._map(self.p_new)
        self.cut = int(self.old[-1]["dt"]) + 1 if len(self.old) else (int(self.new[0]["dt"]) if self.new is not None else 0)
        if self.new is not None and self.new[-1]["dt"] < self.cut:
            self.new = None                                             # nothing newer than the Denali history
        self.div = 1.0
        if self.new is not None:
            self.div = 100.0 if float(np.median(np.asarray(self.new["c"][-1000:]))) > 50000 else 1.0
        self.mm = self.new if self.new is not None else self.old        # the most recent file (used for data age / last tick)

    def _new_part(self, i0, i1):
        x = np.array(self.new[i0:i1])
        if self.div != 1.0:
            for f in ("o", "h", "l", "c"):
                x[f] = x[f] / self.div
        return x

    def _slice(self, a_us, b_us):
        self._reload()
        parts = []
        if a_us < self.cut and len(self.old):
            dt = self.old["dt"]
            parts.append(np.array(self.old[np.searchsorted(dt, a_us):np.searchsorted(dt, min(b_us, self.cut))]))
        if self.new is not None and b_us > self.cut:
            dt = self.new["dt"]
            parts.append(self._new_part(np.searchsorted(dt, max(a_us, self.cut)), np.searchsorted(dt, b_us)))
        x = np.concatenate(parts) if parts else np.empty(0, dtype=c01.DT)
        # 2026-11-05: the Rithmic file holds a few zero-price records (last week: 1 MES, 2 MNQ), which set LWL = 0.00
        return x[x["c"] > 0]

    def window(self, a, b):
        x = self._slice(us(a), us(b))
        return pd.DataFrame({"t": x["dt"], "p": np.rint(x["c"] / TICK).astype(np.int64), "v": x["v"].astype(np.int64),
                             "bv": x["bv"].astype(np.int64), "av": x["av"].astype(np.int64)})

    def last_before(self, b):
        self._reload()
        bu = us(b)
        if self.new is not None and bu > self.cut:
            i = np.searchsorted(self.new["dt"], bu) - 1
            if i >= 0 and self.new[i]["dt"] >= self.cut:
                return int(np.rint(self.new[i]["c"] / self.div / TICK)), self.new[i]["dt"]
        i = np.searchsorted(self.old["dt"], min(bu, self.cut)) - 1
        return None if i < 0 else (int(np.rint(self.old[i]["c"] / TICK)), self.old[i]["dt"])


def et(d, hhmm):
    return pd.Timestamp(f"{pd.Timestamp(d).date()} {hhmm}").tz_localize(TZ)


def prev_weekday(d):
    d = pd.Timestamp(d) - pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d


def quarter_contracts(inst, d):
    out = []
    for y in range(d.year - 1, d.year + 2):
        for q in "HMUZ":
            out.append(f"{inst}{q}{str(y)[-2:]}")
    return sorted(out, key=c00.expiry)


def front_contract(inst, d):
    """Same rule as the research: candidates allowed by is_front_month(); among them the one with the larger RTH volume
    on the previous trading day (known before the open)."""
    cands = [c for c in quarter_contracts(inst, d) if c00.is_front_month(d, c) and os.path.exists(os.path.join(DATA, f"{c}-CME.scid"))]
    if len(cands) == 1:
        return cands[0]
    pd_ = prev_weekday(d)
    vols = {c: Ticks(c).window(et(pd_, "09:30"), et(pd_, "16:00")).v.sum() for c in cands}
    return max(vols, key=vols.get)


def read_dly(c):
    p = os.path.join(DATA, f"{c}-CME.dly")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p, skipinitialspace=True)
    d.columns = [x.strip() for x in d.columns]
    d["Date"] = pd.to_datetime(d["Date"], format="%Y/%m/%d")
    return d.set_index("Date")


def settlement(inst, contract, d):
    """dly Close (= CME settlement, EXP-020 C3) -> ES 30 s VWAP 15:59:30-16:00 (98.5% exact) -> own 30 s VWAP (approx)."""
    dl = read_dly(contract)
    if dl is not None and d in dl.index and dl.loc[d, "Volume"] > 0:
        return dl.loc[d, "Close"], "dly settlement"
    for src in (["ES" + contract[len(inst):]] if inst != "ES" else []) + [contract]:
        if not os.path.exists(os.path.join(DATA, f"{src}-CME.scid")):
            continue
        w = Ticks(src).window(et(d, "15:59:30"), et(d, "16:00:00"))
        if w.v.sum():
            return round((w.p * w.v).sum() / w.v.sum()) * TICK, f"30 s VWAP of {src} (settlement rule)"
    return np.nan, "missing"


def daily_rows(inst, contract, D, ndays=80):
    """Front-month daily ETH High/Low/settlement for ~ndays weekdays before D, in `contract` terms.
    Source per day: dly of the day's front contract; days missing from the dly are rebuilt from ticks.
    Older contracts are shifted by settle(contract) - settle(old) on the last common day before D (no lookahead)."""
    rows, d = [], pd.Timestamp(D)
    cache = {}
    for _ in range(ndays):
        d = prev_weekday(d)
        cands = [c for c in quarter_contracts(inst, d) if c00.is_front_month(d, c) and os.path.exists(os.path.join(DATA, f"{c}-CME.scid"))]
        if not cands:
            continue
        best = None
        for c in cands:
            dl = cache.setdefault(c, read_dly(c))
            if dl is not None and d in dl.index and dl.loc[d, "Volume"] > 0:
                if best is None or dl.loc[d, "Volume"] > best[1]:
                    best = (c, dl.loc[d, "Volume"], dl.loc[d, "High"], dl.loc[d, "Low"], dl.loc[d, "Close"], "dly")
        if best is None:                      # not in dly (stale file or ES): rebuild from ticks of the closest contract
            c = cands[0] if contract not in cands else contract
            w = Ticks(c).window(et(prev_weekday(d), "18:00"), et(d, "17:00"))
            if not len(w):
                continue                      # holiday
            s, _ = settlement(inst, c, d)
            # 2026-11-30: an early-close Friday (last trade 13:14) is in the daily file the backtest used, with the holiday session before it;
            # the tick fallback dropped it (LWH 7313.50 instead of 7342.75 on 11-30). A 13:00 holiday session stays out.
            last = w.t.iloc[-1]
            if s != s and us(et(d, "13:05")) < last < us(et(d, "13:30")):
                a0 = prev_weekday(d)
                if not len(Ticks(c).window(et(a0, "15:00"), et(a0, "16:00"))):
                    a0 = prev_weekday(a0)
                w = Ticks(c).window(et(a0, "18:00"), et(d, "17:00")); s = w.p.iloc[-1] * TICK
            if s != s:
                continue                      # holiday / early close: no settlement, same as the dly convention
            best = (c, int(w.v.sum()), w.p.max() * TICK, w.p.min() * TICK, s, "ticks")
        rows.append(dict(zip(["date", "contract", "vol", "high", "low", "settle", "src"], (d,) + best)))
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    off = {contract: 0.0}
    for c in df.contract.unique():
        if c in off:
            continue
        common = df[df.contract == c].date
        sc, so = None, None
        for dd in sorted(common, reverse=True):
            a, _ = settlement(inst, contract, dd); b = df.loc[df.date == dd, "settle"].iloc[0]
            if a == a and b == b:
                sc, so = a, b; break
        off[c] = (sc - so) if sc is not None else np.nan
    df["off"] = df.contract.map(off)
    for k in ("high", "low", "settle"):
        df["a_" + k] = df[k] + df["off"]
    return df


def build(inst, D, asof):
    D = pd.Timestamp(D)
    c = front_contract(inst, D)
    T = Ticks(c)
    P = prev_weekday(D)
    while not len(T.window(et(P, "09:30"), et(P, "16:00"))):      # skip exchange holidays
        P = prev_weekday(P)
    now = et(D, asof)
    L, notes = {}, []

    def add(k, price_ticks, known, src):
        if price_ticks is not None and price_ticks == price_ticks and known <= now:
            L[k] = (int(round(price_ticks)), src)

    # previous day
    eth = T.window(et(prev_weekday(P), "18:00"), et(P, "17:00"))
    rth = T.window(et(P, "09:30"), et(P, "16:00"))
    add("YH", eth.p.max(), et(P, "17:00"), "prev ETH"); add("YL", eth.p.min(), et(P, "17:00"), "prev ETH")
    add("YH_RTH", rth.p.max(), et(P, "16:00"), "prev RTH"); add("YL_RTH", rth.p.min(), et(P, "16:00"), "prev RTH")
    prof = rth.groupby("p").v.sum()
    t = np.arange(prof.index.min(), prof.index.max() + 1)
    poc, vah, val = value_area(t, prof.reindex(t, fill_value=0).to_numpy())
    add("YVAH", vah, et(P, "16:00"), "prev RTH profile"); add("YVAL", val, et(P, "16:00"), "prev RTH profile")
    add("YPOC", poc, et(P, "16:00"), "prev RTH profile")
    st, ssrc = settlement(inst, c, P)
    add("SETTLE", st / TICK if st == st else None, et(P, "16:00"), ssrc)
    # multi-day (front path, adjusted to the current contract)
    dd = daily_rows(inst, c, D)
    wk0 = D - pd.Timedelta(days=D.weekday()); ms = D.replace(day=1)
    lw = dd[(dd.date >= wk0 - pd.Timedelta(days=7)) & (dd.date < wk0)]
    pm = dd[(dd.date >= (ms - pd.Timedelta(days=1)).replace(day=1)) & (dd.date < ms)]
    md = dd[(dd.date >= ms) & (dd.date < D)]
    if len(lw) >= 3:
        add("LWH", lw.a_high.max() / TICK, et(wk0, "00:00"), "prev week ETH"); add("LWL", lw.a_low.min() / TICK, et(wk0, "00:00"), "prev week ETH")
    if len(pm) >= 15:
        add("PMH", pm.a_high.max() / TICK, et(ms, "00:00"), "prev month ETH"); add("PML", pm.a_low.min() / TICK, et(ms, "00:00"), "prev month ETH")
    sm = dd.tail(50)
    if len(sm) == 50 and sm.a_settle.notna().all():
        add("SMA50", sm.a_settle.mean() / TICK, et(P, "16:00"), "50 settlements, futures proxy (not SPX)")
    if (dd.off.isna()).any():
        notes.append("Some multi-day rows could not be roll-adjusted; those levels may be missing.")
    # overnight
    on = T.window(et(P, "18:00"), min(now, et(D, "09:30")))
    asia = on[on.t < us(et(D, "03:00"))]; lon = on[on.t >= us(et(D, "03:00"))]
    if len(asia):
        add("ASIAH", asia.p.max(), min(now, et(D, "03:00")), "Asia 18:00-03:00" + ("" if now >= et(D, "03:00") else " (developing)"))
        add("ASIAL", asia.p.min(), min(now, et(D, "03:00")), "Asia 18:00-03:00" + ("" if now >= et(D, "03:00") else " (developing)"))
    if len(lon):
        add("LONH", lon.p.max(), min(now, et(D, "09:30")), "London 03:00-09:30" + ("" if now >= et(D, "09:30") else " (developing)"))
        add("LONL", lon.p.min(), min(now, et(D, "09:30")), "London 03:00-09:30" + ("" if now >= et(D, "09:30") else " (developing)"))
    if len(on):
        dev = "" if now >= et(D, "09:30") else " (developing)"
        add("ONH", on.p.max(), min(now, et(D, "09:30")), "overnight" + dev); add("ONL", on.p.min(), min(now, et(D, "09:30")), "overnight" + dev)
    mh = max([md.a_high.max() if len(md) else -np.inf]) / TICK
    ml = min([md.a_low.min() if len(md) else np.inf]) / TICK
    # NY session
    state = {}
    day = T.window(et(D, "09:30"), min(now, et(D, "16:00")))
    if len(day):
        k = (day.t - us(et(D, "09:30"))) // 60_000_000
        add("NYO", day.p.iloc[0], et(D, "09:30"), "first RTH trade")
        for name, m in (("ORB5", 5), ("ORB15", 15), ("IB60", 60)):
            w = day[k < m]
            add(name + "H", w.p.max(), et(D, "09:30") + pd.Timedelta(minutes=m), f"first {m} min")
            add(name + "L", w.p.min(), et(D, "09:30") + pd.Timedelta(minutes=m), f"first {m} min")
        vw = (day.p * day.v).sum() / day.v.sum()
        sd = np.sqrt(max((day.p ** 2 * day.v).sum() / day.v.sum() - vw ** 2, 0))
        for nm, z in (("VWAP", 0), ("VWAP+1sd", 1), ("VWAP-1sd", -1), ("VWAP+2sd", 2), ("VWAP-2sd", -2)):
            L[nm] = (int(round(vw + z * sd)), "anchored 09:30, as of now")
        state["session_high"] = day.p.max(); state["session_low"] = day.p.min()
        state["cum_delta"] = int((day.av - day.bv).sum())
    mh = max(mh, on.p.max() if len(on) else -np.inf, day.p.max() if len(day) else -np.inf)
    ml = min(ml, on.p.min() if len(on) else np.inf, day.p.min() if len(day) else np.inf)
    if np.isfinite(mh):
        L["DMH"] = (int(mh), "developing month high (as of now)"); L["DML"] = (int(ml), "developing month low (as of now)")
    last = T.last_before(now)
    price = last[0] if last else None
    return {"inst": inst, "contract": c, "date": D.date(), "prev": P.date(), "asof": asof, "price": price,
            "levels": L, "state": state, "notes": notes, "on_ready": now >= et(D, "09:30")}


def render(m, registry):
    p = m["price"]; L = m["levels"]
    fmt = lambda x: f"{x * TICK:,.2f}"
    lines = [f"# MARKET MAP — {m['inst']} ({m['contract']}) — {m['date']} as of {m['asof']} ET", "",
             f"**Price:** {fmt(p)}  ·  previous session {m['prev']}", ""]
    lad = sorted(L.items(), key=lambda kv: -kv[1][0])
    lines += ["## Level ladder", "", "| Level | Price | Distance (ticks) | Distance (pts) | Source |", "|---|---|---|---|---|"]
    placed = False
    for k, (v, src) in lad:
        if not placed and v < p:
            lines.append(f"| **► PRICE** | **{fmt(p)}** | | | |"); placed = True
        lines.append(f"| {k} | {fmt(v)} | {v - p:+d} | {(v - p) * TICK:+.2f} | {src} |")
    if not placed:
        lines.append(f"| **► PRICE** | **{fmt(p)}** | | | |")
    above = [(k, v) for k, (v, _) in L.items() if v > p]; below = [(k, v) for k, (v, _) in L.items() if v < p]
    na = min(above, key=lambda x: x[1]) if above else None; nb = max(below, key=lambda x: x[1]) if below else None
    lines += ["", "## Structure", ""]
    if na: lines.append(f"- Nearest above: **{na[0]}** {fmt(na[1])} ({na[1] - p:+d} ticks)")
    if nb: lines.append(f"- Nearest below: **{nb[0]}** {fmt(nb[1])} ({nb[1] - p:+d} ticks)")
    for w in (5, 10, 20):
        lines.append(f"- Levels within ±{w} ticks of price: {sum(abs(v - p) <= w for v, _ in L.values())}")
    r25 = round(p / 100) * 100; r50 = round(p / 200) * 200
    lines.append(f"- Nearest 25-pt round: {fmt(r25)} ({r25 - p:+d} ticks) · nearest 50-pt round: {fmt(r50)} ({r50 - p:+d} ticks)")
    # confluence clusters: levels within 5 ticks of each other
    vals = sorted(((v, k) for k, (v, _) in L.items() if not k.startswith("VWAP") or k == "VWAP"))
    clusters, cur = [], [vals[0]] if vals else []
    for v in vals[1:]:
        if v[0] - cur[-1][0] <= 5:
            cur.append(v)
        else:
            if len(cur) > 1: clusters.append(cur)
            cur = [v]
    if len(cur) > 1: clusters.append(cur)
    lines += ["", "## Confluence (levels ≤ 5 ticks apart)", ""]
    lines += [f"- {' + '.join(k for _, k in cl)}: {fmt(cl[0][0])}–{fmt(cl[-1][0])} ({cl[-1][0] - cl[0][0]} ticks wide)" for cl in clusters] or ["- none"]
    lines += ["", "## Session state", ""]
    def rel(a, b, nm):
        return f"- Price vs {nm}: {'above' if p > a else ('below' if p < b else 'inside')}"
    if "ONH" in L: lines.append(rel(L["ONH"][0], L["ONL"][0], "overnight range"))
    if "YVAH" in L: lines.append(rel(L["YVAH"][0], L["YVAL"][0], "previous value area"))
    if "ORB5H" in L: lines.append(rel(L["ORB5H"][0], L["ORB5L"][0], "ORB5"))
    if "ORB15H" in L: lines.append(rel(L["ORB15H"][0], L["ORB15L"][0], "ORB15"))
    if "VWAP" in L: lines.append(f"- Price vs VWAP: {'above' if p > L['VWAP'][0] else 'below'} ({p - L['VWAP'][0]:+d} ticks)")
    if "NYO" in L and "YVAH" in L:
        o = L["NYO"][0]
        lines.append(f"- NY open vs previous value area: {'above' if o > L['YVAH'][0] else ('below' if o < L['YVAL'][0] else 'inside')}")
    if m["state"].get("cum_delta") is not None: lines.append(f"- RTH cumulative delta: {m['state']['cum_delta']:+,}")
    if not m["on_ready"]: lines.append("- NY session not open yet: overnight levels are still developing.")
    lines += ["", "## Historical evidence (statistical engine)", ""]
    ev = registry.get(m["inst"], {})
    if not ev:
        lines.append(f"- No completed, pre-registered experiment covers these levels for {m['inst']} yet. **Status: NO VALIDATED EVIDENCE — map only, not a trade signal.**")
    for k, e in ev.items():
        lines.append(f"- {k}: {e}")
    if m["notes"]:
        lines += ["", "## Data notes", ""] + [f"- {n}" for n in m["notes"]]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default="MES", choices=["MES", "ES", "MNQ"])
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default: today ET)")
    ap.add_argument("--asof", default=None, help="HH:MM ET (default: now)")
    ap.add_argument("--export", action="store_true", help="also write levels_<INST>.csv for the Sierra Chart study")
    ap.add_argument("--loop", type=int, default=0, help="repeat every N seconds (live mode for the Sierra study)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    while True:
        nowt = pd.Timestamp.now(tz=TZ)
        date = a.date or str(nowt.date()); asof = a.asof or nowt.strftime("%H:%M")
        reg_p = os.path.join(HERE, "evidence_registry.json")
        registry = json.load(open(reg_p, encoding="utf-8")) if os.path.exists(reg_p) else {}
        m = build(a.inst, date, asof)
        out = render(m, registry)
        os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
        fn = os.path.join(HERE, "output", f"{a.inst}_{date}_{asof.replace(':', '')}.md")
        open(fn, "w", encoding="utf-8").write(out)
        if a.export:
            export_csv(m)
        if not a.loop:
            print(out); print(f"[saved] {fn}")
            break
        print(f"[{asof} ET] map updated: {len(m['levels'])} levels, price {m['price'] * TICK:.2f}", flush=True)
        time.sleep(a.loop)


COLORS = {"Y": "FFD700", "SETTLE": "C0C0C0", "LW": "1E90FF", "PM": "9370DB", "DM": "9370DB", "SMA50": "FF69B4",
          "ON": "00CED1", "ASIA": "20B2AA", "LON": "4682B4", "NYO": "FFFFFF", "ORB": "FF8C00", "IB": "DA70D6", "VWAP": "32CD32"}


def export_csv(m):
    """levels_<INST>.csv for MarketMap.cpp. Written atomically (tmp + replace) so Sierra never reads half a file."""
    rows = ["name,price,color"]
    for k, (v, _) in sorted(m["levels"].items(), key=lambda kv: -kv[1][0]):
        col = next((c for p, c in COLORS.items() if k.startswith(p)), "C8C8C8")
        rows.append(f"{k},{v * TICK:.2f},{col}")
    p = os.path.join(HERE, f"levels_{m['inst']}.csv")
    open(p + ".tmp", "w", encoding="ascii").write("\n".join(rows) + "\n")
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()

