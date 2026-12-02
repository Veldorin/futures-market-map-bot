"""watchdog.py - Discord alert when the live bot stops or the Sierra data goes stale (the owner 2026-10-30).
Separate process, started by start_live_bot.bat. Read-only: it never sends orders and never restarts anything.
Checks every 60 s on weekdays 09:00-16:05 ET: is a live_bot.py process running, did the MES/MNQ .scid files change in the last 5 minutes.
One alert per outage, one message when it is over. A sleeping PC cannot alert: the first check after waking reports the outage."""
import datetime as dt
import json
import os
import socket
import subprocess
import time
import urllib.request
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"C:\SierraChart\Data"
FILES = ["MESZ6.CME.scid", "MNQZ6.CME.scid"]
ET = ZoneInfo("America/New_York")
MAX_AGE_S, POLL_S, LOCK_PORT = 300, 60, 11197


def send(text):
    url = json.load(open(os.path.join(HERE, "bot_config.json"), encoding="utf-8")).get("discord_webhook_url", "")
    if not url:
        return False
    req = urllib.request.Request(url, data=json.dumps({"content": text}).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "MarketMap/1.0"})
    try:
        urllib.request.urlopen(req, timeout=10).read()
        return True
    except Exception as e:                                     # 2026-11-02: no internet -> not sent, the caller retries next minute
        print("[discord error]", e, flush=True)
        return False


def bot_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? CommandLine -match 'live_bot').Count"],
                         capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)
    return out.stdout.strip() not in ("", "0")


def stale_files():
    now = time.time()
    return [f for f in FILES if not os.path.exists(os.path.join(DATA, f)) or now - os.path.getmtime(os.path.join(DATA, f)) > MAX_AGE_S]


def main():
    lock = socket.socket()                                     # single instance: a second watchdog exits here
    try:
        lock.bind(("127.0.0.1", LOCK_PORT))
    except OSError:
        return
    down = {"bot": False, "data": False}
    while True:
        try:
            n = dt.datetime.now(ET)
            if n.weekday() < 5 and dt.time(9, 0) <= n.time() <= dt.time(16, 5):
                ok = bot_running()                           # the state flips only once the Discord message went out
                if not ok and not down["bot"]:
                    down["bot"] = send("🚨 **A BOT NEM FUT!** Indítsd el a start_live_bot.bat fájlt. Nyitott pozíciót nézd meg a Sierrában: a stop/cél a brókernél él, de a 15 perces zárás nem fut le.")
                elif ok and down["bot"]:
                    down["bot"] = not send("✅ A bot újra fut.")
                bad = stale_files()
                if bad and not down["data"]:
                    down["data"] = send(f"🚨 **Nincs friss Sierra-adat** ({', '.join(bad)}): 5 perce nem frissül. Nézd meg, csatlakozik-e a Sierra (File → Connect to Data Feed), és nyitva van-e a chart.")
                elif not bad and down["data"]:
                    down["data"] = not send("✅ A Sierra-adat újra friss.")
        except Exception as e:
            print("[watchdog error]", e, flush=True)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
