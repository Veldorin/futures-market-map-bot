"""Contract roll, session calendar and order-tag logic: a mistake here trades the wrong contract or on the wrong day."""
import datetime as dt

import pandas as pd

import c00_common as c00
import executor
import market_map as mm


def test_expiry_is_third_friday():
    assert c00.expiry("MESU22") == dt.date(2022, 9, 16)
    assert c00.expiry("MESZ26") == dt.date(2026, 12, 18)
    assert c00.expiry("MNQH27") == dt.date(2027, 3, 19)
    for c in ("MESH25", "MESM25", "MESU25", "MESZ25"):
        d = c00.expiry(c)
        assert d.weekday() == 4 and 15 <= d.day <= 21


def test_front_month_and_roll_window():
    assert c00.is_front_month("2026-11-20", "MESZ26")
    assert not c00.is_front_month("2026-11-20", "MESH27")
    # within 10 calendar days of expiry both the expiring and the next contract are allowed
    assert c00.is_front_month("2026-12-10", "MESZ26") and c00.is_front_month("2026-12-10", "MESH27")
    # after expiry only the next one
    assert not c00.is_front_month("2026-12-21", "MESZ26") and c00.is_front_month("2026-12-21", "MESH27")


def test_quarter_contracts_sorted_by_expiry():
    q = mm.quarter_contracts("MES", pd.Timestamp("2026-06-01"))
    assert len(q) == 12 and q[0] == "MESH25" and q[-1] == "MESZ27"
    assert [c00.expiry(c) for c in q] == sorted(c00.expiry(c) for c in q)


def test_prev_weekday_skips_weekend():
    assert mm.prev_weekday("2026-12-14") == pd.Timestamp("2026-12-11")   # Monday -> Friday
    assert mm.prev_weekday("2026-12-16") == pd.Timestamp("2026-12-15")


def test_et_is_new_york_time():
    t = mm.et("2026-07-01", "09:30")
    assert str(t.tz) == "America/New_York" and t.tz_convert("UTC").hour == 13   # EDT = UTC-4


def test_early_close_times():
    assert executor.early_close_times("2026-11-27") == ("12:30", "13:00")    # halt 13:15 ET
    assert executor.early_close_times("2026-11-26") == ("12:15", "12:45")
    assert executor.early_close_times("2026-12-01") is None


def test_strategy_from_order_tag():
    assert executor.strat_of("ORB1201") == "ORB"
    assert executor.strat_of("C171201-2") == "C17"
    assert executor.strat_of("NQ171201-1") == "C17Q"
    assert executor.strat_of("PMR1201") == "PMR"
    assert executor.strat_of("WILM1201") == "WILM"
