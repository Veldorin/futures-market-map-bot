"""overnight.py - 2026-11-17: overnight drift. PRE-REGISTERED: long at the RTH close (15:59 bar close) -> exit at the next RTH open
(09:30 bar open), every day (incl. Friday -> Monday). Compared with the intraday leg (open -> close). Roll days: a |overnight move| > 4%
is treated as a contract roll and dropped. Costs MES 1.8 / MNQ 3 ticks per round turn. Result in $ per 1 MES / 1 MNQ and in ticks.
PASS = mean > 0 after costs in 2022-24 AND 2025-26 and 2025-26 t >= 2. (Whether PropFirm allows holding overnight is a separate question.)"""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, pickle
import numpy as np, pandas as pd
SC = P.DATA_DIR
COST = {"MES": 1.8, "MNQ": 3.0}; USD = {"MES": 1.25, "MNQ": 0.5}
t = lambda x: x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 else float("nan")
for inst in ("MES", "MNQ"):
    A = pickle.load(open(SC + rf"\bars1m_{inst}.pkl", "rb")); ks = [D for D in sorted(A) if len(A[D]["c"]) >= 390]
    rows = []
    for D0, D1 in zip(ks[:-1], ks[1:]):
        c0 = float(A[D0]["c"][389]); o1 = float(A[D1]["o"][0]); c1 = float(A[D1]["c"][389])
        if abs(o1 - c0) / c0 > 0.04:
            continue
        rows.append(dict(date=pd.Timestamp(D1), on=o1 - c0 - COST[inst], intra=c1 - o1 - COST[inst]))
    X = pd.DataFrame(rows); X = X[(X.date >= "2022-06-01") & (X.date <= "2026-09-30")]; X["per"] = np.where(X.date < "2025-01-01", "2022-24", "2025-26")
    print(inst)
    for col, name in (("on", "ÉJSZAKA (zárás->nyitás)"), ("intra", "NAPKÖZBEN (nyitás->zárás)")):
        out = []
        for p in ("2022-24", "2025-26"):
            s = X[X.per == p][col]
            out.append(f"{p}: {s.mean() * USD[inst]:+6.2f} $/kontraktus (t {t(s):+.2f}, n {len(s)})")
        yrs = (X.groupby(X.date.dt.year)[col].mean() * USD[inst]).round(1).to_dict()
        print(f"  {name:26s} " + " | ".join(out) + f" | évek $ {yrs}")
