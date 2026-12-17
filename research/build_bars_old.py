"""1-minute RTH bars with delta (ask - bid volume) for MES 2019-09..2022-05 from the tick files, same format as bars1m_MES.pkl:
{date: dict(o,h,l,c,v,d arrays of 390)} in TICKS (price/0.25)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import sys, pickle, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, P.BOT_DIR)
import numpy as np, pandas as pd, market_map as mm
out, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3]; R = {}; cache = {}
for D in pd.bdate_range(lo, hi):
    try:
        c = mm.front_contract("MES", D); T = cache.setdefault(c, mm.Ticks(c)); o = mm.et(D, "09:30"); w = T.window(o, mm.et(D, "16:00"))
        if len(w) < 2000: continue
        k = (w.t.to_numpy() - mm.us(o)) // 60_000_000; df = pd.DataFrame(dict(k=k, p=w.p.to_numpy(), v=w.v.to_numpy(), d=(w.av - w.bv).to_numpy()))
        g = df.groupby("k"); b = pd.DataFrame(dict(o=g.p.first(), h=g.p.max(), l=g.p.min(), c=g.p.last(), v=g.v.sum(), d=g.d.sum())).reindex(range(390))
        if b.c.isna().sum() > 10: continue
        b[["c"]] = b[["c"]].ffill(); b["o"] = b.o.fillna(b.c); b["h"] = b.h.fillna(b.c); b["l"] = b.l.fillna(b.c); b[["v", "d"]] = b[["v", "d"]].fillna(0)
        R[D.date()] = {x: b[x].to_numpy(float) for x in "ohlcvd"}
    except Exception as ex:
        print(D.date(), ex, flush=True)
pickle.dump(R, open(out, "wb")); print("napok", len(R))
