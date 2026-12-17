"""holiday_replay.py - 2026-11-27: run the live bot's own replay (live_bot.py --replay) on every NYSE holiday / early-close
day 2022-06..2026-09 (futures trade a short session on most of them) and collect ORB and 17 MES paper results. Days without data are
skipped. 17 R = (exit - entry) x dir / 20 points (80-tick stop)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import re, subprocess, sys, os
import pandas as pd
DAYS = ["2022-06-20", "2022-07-04", "2022-09-05", "2022-11-24", "2022-11-25", "2022-12-26",
        "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19", "2023-07-03", "2023-07-04", "2023-09-04",
        "2023-11-23", "2023-11-24", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-03", "2024-07-04",
        "2024-09-02", "2024-11-28", "2024-11-29", "2024-12-24", "2025-01-09", "2025-01-20", "2025-02-17", "2025-05-26",
        "2025-06-19", "2025-07-03", "2025-07-04", "2025-09-01", "2025-11-27", "2025-11-28", "2025-12-24", "2026-01-19",
        "2026-02-16", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07"]
rows = []
env = dict(os.environ, PYTHONIOENCODING="utf-8")
for D in DAYS:
    out = subprocess.run([sys.executable, "live_bot.py", "--replay", D], capture_output=True, text=True, encoding="utf-8", env=env,
                         cwd=P.BOT_DIR, timeout=600).stdout
    m = re.search(r"OR15 lezárva — (LONG|SHORT)\*\* \((\w+)\) · jel szerint ([\d.]+) → ([\d.]+) \(([+-][\d.]+) R\)", out)
    if m: rows.append(dict(date=D, s="ORB", R=float(m.group(5)), how=m.group(2)))
    for m in re.finditer(r"17-es MES lezárva \(papír\)\*\* — (\w+) (LONG|SHORT) ([\d.]+) → ([\d.]+) \((\w+)", out):
        d = 1 if m.group(2) == "LONG" else -1
        rows.append(dict(date=D, s="17 MES", R=d * (float(m.group(4)) - float(m.group(3))) / 20 - 1.8 / 80, how=m.group(5)))
    print(D, "ORB" in [r["s"] for r in rows if r["date"] == D], sum(r["s"] == "17 MES" for r in rows if r["date"] == D), flush=True)
X = pd.DataFrame(rows)
print(X.to_string())
for s, g in X.groupby("s"):
    print(f"{s}: n {len(g)} | átlag {g.R.mean():+.3f} R | nyerő {100 * (g.R > 0).mean():.0f}% | összesen {g.R.sum():+.2f} R")
