"""preflight.py - read-only check before the open (the owner 2026-11-30). Never connects to the broker, never sends orders or messages.
Run after 14:50 CET:  python -X utf8 preflight.py [YYYY-MM-DD]
Prints every level the 17 would refuse, with a comparison to the raw ticks, and the other things that can block an entry today."""
import json, os, sys, types
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import market_map as mm, live_bot as L, executor as E

D = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.now(tz=mm.TZ).tz_localize(None).normalize()
cfg = json.load(open("bot_config.json", encoding="utf-8")); warn = []
print(f"PREFLIGHT {D.date()} ({D.day_name()})")
for inst, live in (("MES", cfg.get("c17_live")), ("MNQ", cfg.get("c17_mnq_live"))):
    T = mm.Ticks(mm.front_contract(inst, D)); S = types.SimpleNamespace(D=D, inst=inst, T=T)
    S._last_week = lambda: L.Session._last_week(S); L.Session.level_ok(S, "YH")
    lv = mm.build(inst, D, "09:30")["levels"]; tag = "ÉLES" if live else "papír"
    for k, v in S._lvq.items():
        print(f"  {inst} {tag} {k} {lv[k][0] * mm.TICK if k in lv else '-'} {'ok' if v else 'TILTVA'}")
    bad = [k for k, v in S._lvq.items() if not v]
    if bad and live:
        warn.append(f"{inst} 17 ELES: tiltott szintek {bad}")
    a, b = S._last_week(); w = T.window(a, b)
    if len(w) and "LWH" in lv and abs(w.p.max() - lv["LWH"][0]) > 1:
        warn.append(f"{inst} LWH {lv['LWH'][0] * mm.TICK} nem egyezik a tickekkel ({w.p.max() * mm.TICK})")
print("config", {k: cfg.get(k) for k in ("auto_trade", "dyn_k", "dyn_max_usd", "open_risk_cap", "brake_cushion_usd", "prop_dll_usd", "trade_account")})
day = str(D.date()); print("naptár:", "rövidített nap " + E.EARLY_CLOSE[day] if day in E.EARLY_CLOSE else "teljes nap", "| hír:", sorted(L.news_events(D)) or "-")
if os.path.exists("STOP_TRADING"):
    warn.append("STOP_TRADING fájl létezik")
if day in E.SKIP_DAYS:
    warn.append("SKIP_DAYS: ma nincs belépés")
if D > pd.Timestamp("2027-11-01") and not any(k[:4] == str(D.year + 1) for k in E.EARLY_CLOSE):
    warn.append("az EARLY_CLOSE naptár hamarosan lejár")
st = json.load(open(os.path.join("state", "prop_account.json"), encoding="utf-8")); last = max(st["days"]); print("utolsó EOD egyenleg", last, st["days"][last])
for f in (mm.front_contract("MES", D), mm.front_contract("MNQ", D)):
    n = os.path.join(mm.DATA, f"{f[:-2]}{f[-1]}.CME.scid")            # the live Rithmic file
    print("adat", os.path.basename(n), pd.Timestamp(os.path.getmtime(n), unit="s", tz="UTC").tz_convert(mm.TZ) if os.path.exists(n) else "HIÁNYZIK")
print("\nFIGYELMEZTETÉS:" if warn else "\nNincs blokkoló eltérés.")
for x in warn:
    print(" -", x)
