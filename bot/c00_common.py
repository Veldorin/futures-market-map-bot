"""c00_common.py - shared loaders and statistics (deterministic; fixed RNG seed)."""
import os

import numpy as np
import pandas as pd

from paths import CACHE_DIR as CACHE  # noqa: E402
TICK = 0.25
NMIN = 390            # 09:30 .. 15:59 ET
SEED = 20260929


MONTH = {"H": 3, "M": 6, "U": 9, "Z": 12}


def expiry(contract):
    """Third Friday of the contract month (CME quarterly equity index futures), e.g. MESU22 -> 2022-09-16."""
    m = MONTH[contract[-3]]; y = 2000 + int(contract[-2:])
    first = pd.Timestamp(y, m, 1)
    return (first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)).date()


def is_front_month(date, contract):
    """True if `contract` is the nearest unexpired quarterly contract on `date`, or the next one when the
    nearest expires within 10 calendar days (roll window). Used to drop sessions where the data only
    contains a back-month contract (e.g. the front-month file is missing or empty)."""
    d = pd.Timestamp(date).date()
    quarters = []
    for y in range(d.year, d.year + 2):
        for code in "HMUZ":
            quarters.append(f"{contract[:-3]}{code}{str(y)[-2:]}")
    quarters = sorted(quarters, key=expiry)
    nxt = [q for q in quarters if expiry(q) >= d]
    ok = {nxt[0]}
    if (expiry(nxt[0]) - d).days <= 10:
        ok.add(nxt[1])
    return contract in ok


def load(inst, require_prev=True):
    """Sessions table + aligned minute matrices (sessions x 390), in ticks. Missing minutes are forward-filled
    from the previous close (h = l = c = previous close, volume 0)."""
    s = pd.read_csv(os.path.join(CACHE, f"{inst}_sessions.csv"), parse_dates=["date"])
    z = np.load(os.path.join(CACHE, f"{inst}_rth_bars.npz"))
    b = pd.DataFrame({k: z[k] for k in z.files})
    n = len(s)
    M = {k: np.full((n, NMIN), np.nan) for k in ["o", "h", "l", "c", "vol", "bvol", "avol"]}
    col = b.et_min.to_numpy() - 570
    row = b.session_idx.to_numpy()
    for k in M:
        M[k][row, col] = b[k].to_numpy()
    for k in ["vol", "bvol", "avol"]:
        M[k] = np.nan_to_num(M[k])
    c = pd.DataFrame(M["c"]).ffill(axis=1).to_numpy()
    for k in ["o", "h", "l"]:
        M[k] = np.where(np.isnan(M[k]), c, M[k])
    M["c"] = c
    s["front_month"] = [is_front_month(d, c) for d, c in zip(s.date, s.contract)]
    keep = (s.complete & s.front_month).to_numpy().copy()
    if require_prev:
        keep &= s.prev_complete.to_numpy()
    idx = np.nonzero(keep)[0]
    s = s.iloc[idx].reset_index(drop=True)
    M = {k: v[idx] for k, v in M.items()}
    return s, M


def rng():
    return np.random.default_rng(SEED)


def boot_ci(x, stat=np.mean, n=5000, alpha=0.05):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    r = rng()
    bs = np.array([stat(x[r.integers(0, len(x), len(x))]) for _ in range(n)])
    return tuple(np.quantile(bs, [alpha / 2, 1 - alpha / 2]))


def t_p(x):
    """Two-sided p-value of mean(x)==0 using a normal approximation to the t statistic (n>=30 advisable)."""
    from math import erfc, sqrt
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return np.nan
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    return erfc(abs(t) / sqrt(2))


def prop_p(k, n, p0):
    """Two-sided normal-approximation test of a proportion k/n against p0."""
    from math import erfc, sqrt
    if n == 0 or p0 <= 0 or p0 >= 1:
        return np.nan
    z = (k / n - p0) / np.sqrt(p0 * (1 - p0) / n)
    return erfc(abs(z) / sqrt(2))


def bh(pvals):
    """Benjamini-Hochberg adjusted p-values (NaN kept)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    if len(q) == 0:
        return out
    o = np.argsort(q)
    adj = q[o] * len(q) / np.arange(1, len(q) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty_like(q); res[o] = np.minimum(adj, 1)
    out[ok] = res
    return out


def describe(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"n": 0}
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": len(x), "mean": x.mean(), "sd": x.std(ddof=1) if len(x) > 1 else np.nan,
            "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4]}


def first_touch(H, L, level, start=0):
    """Per session: first minute index >= start whose [low, high] contains level (ticks); -1 if none."""
    hit = (L <= level[:, None]) & (H >= level[:, None])
    hit[:, :start] = False
    any_ = hit.any(axis=1)
    return np.where(any_, hit.argmax(axis=1), -1)
