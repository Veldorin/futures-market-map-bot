"""c02_sessions.py - Stage 2: NY RTH sessions, front-contract selection, previous-session volume profile.

Session definition (documented in 02_DATA_DICTIONARY.md):
  NY session = 09:30:00 <= ET time < 16:00:00, America/New_York (DST-aware), trading date = ET date.
  Previous session = the previous NY session in the calendar of available sessions of the SAME contract,
  and it must be the previous CME trading day (gap <= 4 calendar days), otherwise prev_* is missing.
Front contract for date D = contract with the largest NY-session volume on the previous session date
  (known before D opens -> no look-ahead). Ties/absence -> next best contract that has data on D.
Volume profile: 1 tick (0.25) rows, RTH trades only.
  POC = row with max volume; ties -> row closest to the profile midpoint, then the lower row.
  Value area = 70% of volume, traditional dual-row expansion from the POC (compare the sum of the next two
  rows above vs the next two below, add the larger pair; tie -> add the upper pair). ASSUMPTION: this is a
  standard method, not verified to be identical to Sierra Chart's VbP study.

Outputs (per instrument, in the cache):
  <INST>_sessions.csv   one row per NY session on the front contract
  <INST>_rth_bars.npz   RTH 1-minute bars of the front contract for each session (session_idx column)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from paths import CACHE_DIR as CACHE  # noqa: E402
TICK = 0.25
RTH_START, RTH_END = 9 * 60 + 30, 16 * 60     # minutes after ET midnight
VA_SHARE = 0.70


def load_bars(contract):
    z = np.load(os.path.join(CACHE, f"{contract}_bars.npz"))
    df = pd.DataFrame({k: z[k] for k in z.files})
    et = pd.to_datetime(df.minute * 60, unit="s", utc=True).dt.tz_convert("America/New_York")
    df["et_date"] = et.dt.date
    df["et_min"] = et.dt.hour * 60 + et.dt.minute
    df["contract"] = contract
    return df


def value_area(ticks, vols):
    """ticks: sorted contiguous int array, vols: volume per tick. Returns (poc, vah, val) in ticks."""
    total = vols.sum()
    mx = vols.max()
    cand = np.nonzero(vols == mx)[0]
    mid = (len(vols) - 1) / 2
    p = cand[np.lexsort((cand, np.abs(cand - mid)))[0]]
    lo = hi = p
    acc = vols[p]
    target = VA_SHARE * total
    n = len(vols)
    while acc < target and (lo > 0 or hi < n - 1):
        up = vols[hi + 1:hi + 3].sum() if hi < n - 1 else -1
        dn = vols[max(lo - 2, 0):lo].sum() if lo > 0 else -1
        if up >= dn:
            k = min(2, n - 1 - hi)
            acc += vols[hi + 1:hi + 1 + k].sum(); hi += k
        else:
            k = min(2, lo)
            acc += vols[lo - k:lo].sum(); lo -= k
    return ticks[p], ticks[hi], ticks[lo]


def build(inst):
    contracts = sorted(os.path.basename(f).replace("_bars.npz", "")
                       for f in glob.glob(os.path.join(CACHE, f"{inst}*_bars.npz")))
    bars = pd.concat([load_bars(c) for c in contracts], ignore_index=True)
    rth = bars[(bars.et_min >= RTH_START) & (bars.et_min < RTH_END)].copy()
    vol = rth.groupby(["et_date", "contract"]).vol.sum().unstack(fill_value=0)
    dates = list(vol.index)
    rows = []
    for i in range(1, len(dates)):
        d, dp = dates[i], dates[i - 1]
        gap = (pd.Timestamp(d) - pd.Timestamp(dp)).days
        order = vol.loc[dp].sort_values(ascending=False)
        front = next((c for c in order.index if vol.loc[d, c] > 0 and order[c] > 0), None)
        if front is None:
            continue
        rows.append({"date": d, "contract": front, "prev_date": dp if gap <= 4 else None, "gap_days": gap})
    sess = pd.DataFrame(rows)
    # footprints only for needed contracts
    fps = {}
    for c in contracts:
        z = np.load(os.path.join(CACHE, f"{c}_fp.npz"))
        f = pd.DataFrame({k: z[k] for k in z.files})
        et = pd.to_datetime(f.minute * 60, unit="s", utc=True).dt.tz_convert("America/New_York")
        f["et_date"] = et.dt.date
        f["et_min"] = et.dt.hour * 60 + et.dt.minute
        f = f[(f.et_min >= RTH_START) & (f.et_min < RTH_END)]
        fps[c] = f.groupby(["et_date", "tick"]).vol.sum()

    def profile(c, d):
        try:
            s = fps[c].loc[d]
        except KeyError:
            return None
        t = np.arange(s.index.min(), s.index.max() + 1)
        v = s.reindex(t, fill_value=0).to_numpy()
        poc, vah, val = value_area(t, v)
        return dict(poc=poc, vah=vah, val=val, hi=t[-1], lo=t[0], vol=int(v.sum()))

    out, bar_list = [], []
    for k, r in sess.iterrows():
        b = rth[(rth.contract == r.contract) & (rth.et_date == r.date)].sort_values("minute")
        cur = profile(r.contract, r.date)
        prev = profile(r.contract, r.prev_date) if r.prev_date is not None else None
        pb = rth[(rth.contract == r.contract) & (rth.et_date == r.prev_date)] if prev else None
        row = {"date": r.date, "contract": r.contract, "prev_date": r.prev_date, "gap_days": r.gap_days,
               "n_minutes": len(b), "first_et_min": int(b.et_min.min()), "last_et_min": int(b.et_min.max()),
               "open": int(b.o.iloc[0]), "high": int(b.h.max()), "low": int(b.l.min()), "close": int(b.c.iloc[-1]),
               "vol": int(b.vol.sum()), "delta": int((b.avol - b.bvol).sum()),
               "poc": cur["poc"], "vah": cur["vah"], "val": cur["val"]}
        if prev:
            row.update({"prev_" + kk: vv for kk, vv in prev.items()})
            row["prev_n_minutes"] = len(pb)
            row["prev_last_et_min"] = int(pb.et_min.max())
        out.append(row)
        bb = b[["minute", "et_min", "o", "h", "l", "c", "vol", "bvol", "avol", "nrec"]].copy()
        bb["session_idx"] = len(out) - 1
        bar_list.append(bb)
    s = pd.DataFrame(out)
    s["complete"] = (s.first_et_min == RTH_START) & (s.last_et_min == RTH_END - 1) & (s.n_minutes >= 385)
    s["prev_complete"] = s.prev_date.notna() & (s.get("prev_last_et_min", pd.Series(dtype=float)) == RTH_END - 1) \
        & (s.get("prev_n_minutes", pd.Series(dtype=float)) >= 385)
    s.to_csv(os.path.join(CACHE, f"{inst}_sessions.csv"), index=False)
    allb = pd.concat(bar_list, ignore_index=True)
    np.savez_compressed(os.path.join(CACHE, f"{inst}_rth_bars.npz"), **{c: allb[c].to_numpy() for c in allb.columns})
    print(inst, len(s), "sessions;", int(s.complete.sum()), "complete;", int((s.complete & s.prev_complete).sum()),
          "complete with complete previous session")


if __name__ == "__main__":
    for inst in (sys.argv[1:] or ["MES", "MNQ"]):
        build(inst)
