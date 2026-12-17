"""c01_build_cache.py - Stage 1: Sierra Chart .scid tick files -> per-contract cache.

Reads each MES/MNQ .scid file (READ-ONLY, via memmap) in chunks and writes:
  <cache>/<contract>_bars.npz  1-minute bars (UTC minute, o,h,l,c in ticks, volume, bid vol, ask vol, records)
  <cache>/<contract>_fp.npz    1-minute footprint: (UTC minute, price tick) -> volume, bid vol, ask vol
  <cache>/<contract>_audit.json record-level data-quality counters

SCID record layout (40 bytes, little endian), verified against the files 2026-09-29:
  int64 DateTime  (microseconds since 1899-12-30 00:00 UTC)
  float32 Open    (0 or a split-trade marker -1.999001e37 / -1.999002e37 for tick files)
  float32 High    (= best ask at the trade), float32 Low (= best bid), float32 Close (= trade price)
  uint32 NumTrades, TotalVolume, BidVolume (sell aggressor), AskVolume (buy aggressor)

Deterministic: no randomness. Usage: python c01_build_cache.py [contract ...]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from paths import CACHE_DIR as CACHE, SC_DATA as DATA_DIR  # noqa: E402
TICK = 0.25                      # MES and MNQ minimum tick (CME contract specs)
CHUNK = 8_000_000                # records per chunk (~320 MB)
EPOCH_SHIFT_US = 25569 * 86400 * 1_000_000   # 1899-12-30 -> 1970-01-01
KEY_SHIFT = 1 << 20              # footprint key = minute * 2^20 + tick

DT = np.dtype([("dt", "<i8"), ("o", "<f4"), ("h", "<f4"), ("l", "<f4"), ("c", "<f4"),
               ("n", "<u4"), ("v", "<u4"), ("bv", "<u4"), ("av", "<u4")])


def process(path):
    name = os.path.basename(path).replace("-CME.scid", "")
    size = os.path.getsize(path)
    nrec = (size - 56) // 40
    audit = {"contract": name, "file": path, "file_bytes": size, "records": int(nrec),
             "trailing_bytes": int((size - 56) % 40)}
    if nrec == 0:
        audit["empty"] = True
        return audit
    mm = np.memmap(path, dtype=DT, mode="r", offset=56, shape=(nrec,))
    cnt = dict(non_monotonic=0, exact_duplicate_prev=0, nonpositive_price=0, off_tick_grid=0,
               zero_volume=0, bid_plus_ask_ne_total=0, both_bid_and_ask=0, numtrades_ne_1=0,
               price_outside_bid_ask=0, crossed_or_zero_quote=0, jump_gt_40_ticks=0)
    biggest_jumps = []
    bar_parts, fp_keys, fp_v, fp_bv, fp_av = [], [], [], [], []
    prev_last = None
    for s in range(0, nrec, CHUNK):
        a = np.array(mm[s:s + CHUNK])
        t = a["dt"] - EPOCH_SHIFT_US
        c = a["c"].astype(np.float64)
        v = a["v"].astype(np.int64); bv = a["bv"].astype(np.int64); av = a["av"].astype(np.int64)
        tk = np.rint(c / TICK).astype(np.int64)
        # ---- audit counters
        tt = t if prev_last is None else np.concatenate([[prev_last["t"]], t])
        cnt["non_monotonic"] += int((np.diff(tt) < 0).sum())
        same = (np.diff(t) == 0) & (np.diff(c) == 0) & (np.diff(v) == 0) & (np.diff(bv) == 0)
        cnt["exact_duplicate_prev"] += int(same.sum())
        cnt["nonpositive_price"] += int((c <= 0).sum())
        cnt["off_tick_grid"] += int((np.abs(c / TICK - tk) > 1e-3).sum())
        cnt["zero_volume"] += int((v == 0).sum())
        cnt["bid_plus_ask_ne_total"] += int((bv + av != v).sum())
        cnt["both_bid_and_ask"] += int(((bv > 0) & (av > 0)).sum())
        cnt["numtrades_ne_1"] += int((a["n"] != 1).sum())
        ask = a["h"].astype(np.float64); bid = a["l"].astype(np.float64)
        okq = (bid > 0) & (ask >= bid)
        cnt["crossed_or_zero_quote"] += int((~okq).sum())
        cnt["price_outside_bid_ask"] += int((okq & ((c < bid - 1e-9) | (c > ask + 1e-9))).sum())
        tkk = tk if prev_last is None else np.concatenate([[prev_last["tk"]], tk])
        tkt = t if prev_last is None else np.concatenate([[prev_last["t"]], t])
        d = np.abs(np.diff(tkk))
        big = np.nonzero(d > 40)[0]
        cnt["jump_gt_40_ticks"] += int(big.size)
        for i in big[np.argsort(-d[big])][:5]:
            biggest_jumps.append((int(d[i]), int(tkt[i + 1])))
        prev_last = {"t": int(t[-1]), "tk": int(tk[-1])}
        # ---- 1-minute bars (records are time ordered; checked by non_monotonic)
        m = t // 60_000_000
        st = np.concatenate([[0], np.nonzero(np.diff(m))[0] + 1])
        bar_parts.append(pd.DataFrame({
            "minute": m[st], "o": tk[st], "h": np.maximum.reduceat(tk, st), "l": np.minimum.reduceat(tk, st),
            "c": tk[np.concatenate([st[1:] - 1, [len(tk) - 1]])],
            "vol": np.add.reduceat(v, st), "bvol": np.add.reduceat(bv, st), "avol": np.add.reduceat(av, st),
            "nrec": np.diff(np.concatenate([st, [len(tk)]]))}))
        # ---- footprint
        key = m * KEY_SHIFT + tk
        u, inv = np.unique(key, return_inverse=True)
        fp_keys.append(u)
        fp_v.append(np.bincount(inv, weights=v).astype(np.int64))
        fp_bv.append(np.bincount(inv, weights=bv).astype(np.int64))
        fp_av.append(np.bincount(inv, weights=av).astype(np.int64))
        print(f"  {name}: {min(s + CHUNK, nrec):,}/{nrec:,}", flush=True)
    bars = pd.concat(bar_parts, ignore_index=True)
    bars = bars.groupby("minute", sort=True).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"),
                                                 c=("c", "last"), vol=("vol", "sum"), bvol=("bvol", "sum"),
                                                 avol=("avol", "sum"), nrec=("nrec", "sum")).reset_index()
    k = np.concatenate(fp_keys)
    u, inv = np.unique(k, return_inverse=True)
    fp = {"minute": u // KEY_SHIFT, "tick": u % KEY_SHIFT,
          "vol": np.bincount(inv, weights=np.concatenate(fp_v)).astype(np.int64),
          "bvol": np.bincount(inv, weights=np.concatenate(fp_bv)).astype(np.int64),
          "avol": np.bincount(inv, weights=np.concatenate(fp_av)).astype(np.int64)}
    np.savez_compressed(os.path.join(CACHE, f"{name}_bars.npz"), **{c: bars[c].to_numpy() for c in bars.columns})
    np.savez_compressed(os.path.join(CACHE, f"{name}_fp.npz"), **fp)
    biggest_jumps.sort(reverse=True)
    audit.update(cnt)
    audit.update({"first_utc": str(pd.to_datetime(bars.minute.iloc[0] * 60, unit="s")),
                  "last_utc": str(pd.to_datetime(bars.minute.iloc[-1] * 60, unit="s")),
                  "minutes_with_trades": int(len(bars)), "total_volume": int(bars.vol.sum()),
                  "total_bid_volume": int(bars.bvol.sum()), "total_ask_volume": int(bars.avol.sum()),
                  "footprint_rows": int(len(u)),
                  "biggest_jumps_ticks_utc": [(j, str(pd.to_datetime(ts, unit="us"))) for j, ts in biggest_jumps[:10]]})
    return audit


def main():
    os.makedirs(CACHE, exist_ok=True)
    wanted = set(sys.argv[1:])
    files = sorted(glob.glob(os.path.join(DATA_DIR, "MES*-CME.scid")) + glob.glob(os.path.join(DATA_DIR, "MNQ*-CME.scid")))
    for f in files:
        name = os.path.basename(f).replace("-CME.scid", "")
        if wanted and name not in wanted:
            continue
        print(f"processing {name}", flush=True)
        audit = process(f)
        with open(os.path.join(CACHE, f"{name}_audit.json"), "w") as fh:
            json.dump(audit, fh, indent=1)


if __name__ == "__main__":
    main()
