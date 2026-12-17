"""Backtest building blocks: the trade simulator, value area, level touches and the multiple-testing correction."""
import numpy as np
import pytest

import c00_common as c00
from batch3 import sim
from c02_sessions import VA_SHARE, value_area

COST = 2.0


def bars(path):
    """Flat 1-point bars along a price path: o = h = l = c except the given (low, high) excursions."""
    c = np.asarray(path, float)
    return c.copy(), c + 1, c - 1, c.copy()


def test_long_hits_target():
    o, h, l, c = bars([100, 105, 112, 121, 125])
    assert sim(o, h, l, c, 0, 1, stop=90, tgt=120, last=4, cost=COST) == pytest.approx((20 - COST) / 10)


def test_long_hits_stop():
    o, h, l, c = bars([100, 96, 91, 85, 80])
    assert sim(o, h, l, c, 0, 1, stop=90, tgt=120, last=4, cost=COST) == pytest.approx((-10 - COST) / 10)


def test_short_exits_at_time_limit():
    o, h, l, c = bars([100, 98, 97, 95, 94])
    # no stop / target hit by bar 3 -> exit at the bar-3 close: 100 - 95 = 5 points on 10 risk
    assert sim(o, h, l, c, 0, -1, stop=110, tgt=70, last=3, cost=COST) == pytest.approx((5 - COST) / 10)


def test_stop_checked_before_target_in_same_bar():
    o, h, l = np.array([100.0, 100]), np.array([101.0, 125]), np.array([99.0, 85])
    assert sim(o, h, l, o.copy(), 0, 1, stop=90, tgt=120, last=1, cost=0) == -1.0   # conservative fill


def test_trade_rejected_when_risk_too_small_or_wrong_side():
    o, h, l, c = bars([100, 101, 102])
    assert sim(o, h, l, c, 0, 1, stop=95, tgt=None, last=2, cost=COST) is None      # 5-tick risk < 8
    assert sim(o, h, l, c, 0, 1, stop=110, tgt=None, last=2, cost=COST) is None     # stop above a long entry


def test_value_area_contains_poc_and_share():
    ticks = np.arange(100, 121)
    vols = np.exp(-0.5 * ((ticks - 108) / 3.0) ** 2) * 1000
    poc, vah, val = value_area(ticks, vols)
    assert poc == 108 and val <= poc <= vah
    inside = vols[(ticks >= val) & (ticks <= vah)].sum()
    assert inside >= VA_SHARE * vols.sum()


def test_first_touch():
    H = np.array([[10, 12, 15, 11], [5, 6, 7, 8]])
    L = np.array([[8, 9, 13, 9], [4, 5, 6, 7]])
    assert list(c00.first_touch(H, L, np.array([14, 20]))) == [2, -1]
    assert list(c00.first_touch(H, L, np.array([9, 6]), start=2)) == [3, 2]


def test_benjamini_hochberg():
    adj = c00.bh([0.01, 0.04, 0.03, np.nan, 0.5])
    assert np.isnan(adj[3])
    assert adj[0] == pytest.approx(0.04) and adj[1] == pytest.approx(0.16 / 3) and adj[2] == pytest.approx(0.16 / 3)
    assert adj[4] == pytest.approx(0.5)


def test_t_p_edge_cases():
    assert np.isnan(c00.t_p([1, 1, 1, 1]))
    assert c00.t_p(np.r_[np.ones(50), -np.ones(50)]) == pytest.approx(1.0)
