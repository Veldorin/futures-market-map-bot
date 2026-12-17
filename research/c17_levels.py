"""c17_levels.py - per-level check of the 17 MES (inherited level list). PRE-REGISTERED: a level is a DROP candidate only if its mean R
is < 0 in BOTH 2022-24 and 2025-26 with n >= 30 in each period. Measured with the new live exit (3R / 30 min, bar engine) and, for
reference, the tick-list R (15 min). Trades: GEX < 1.5, same-minute duplicates removed."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import math, numpy as np, pandas as pd
from c17_grid import B, X, run  # 17 MES trade list, 1m bars and the TP x holding-time simulator
rows = []
for r in X.itertuples():
    a = B.get(str(r.date.date())) or B.get(r.date.date())
    if a is None or len(a["c"]) < 390 or r.k > 370: continue
    o, h, l, c = (np.asarray(a[x], float) for x in ("o", "h", "l", "c"))
    rows.append(dict(date=r.date, lid=r.lid, R30=run(o, h, l, c, int(r.k), int(r.d), 3, 30), R15tick=r.R))
Y = pd.DataFrame(rows); Y["per"] = np.where(Y.date < "2025-01-01", "2022-24", "2025-26")
out = Y.groupby(["lid", "per"]).agg(n=("R30", "size"), R30=("R30", "mean"), R15tick=("R15tick", "mean")).round(3).unstack("per")
print(out.to_string())
drop = [lid for lid in out.index if all(out.loc[lid, ("R30", p)] < 0 and out.loc[lid, ("n", p)] >= 30 for p in ("2022-24", "2025-26"))]
print("\nkiesési jelölt (mindkét időszakban negatív, n >= 30):", drop or "nincs")
