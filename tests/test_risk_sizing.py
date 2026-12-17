"""Position sizing against the trailing drawdown limit: the part of the bot that decides how much money is at risk."""
import json

import pytest

import live_bot

CFG = {"prop_start_balance": 50000, "prop_mll_usd": 2000, "dyn_k": 8, "dyn_min_usd": 100, "dyn_max_usd": 600}


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir()
    monkeypatch.setattr(live_bot, "HERE", str(tmp_path))
    return tmp_path / "state"


def write_days(state_dir, days):
    json.dump({"peak": max([50000] + list(days.values())), "days": days}, open(state_dir / "prop_account.json", "w"))


def test_fresh_account(state_dir):
    z = live_bot.prop_sizing(CFG, 51000)
    assert z["mll"] == 48000 and not z["locked"]
    assert z["cushion"] == 3000 and z["risk"] == pytest.approx(375)          # 3000 / 8


def test_trailing_limit_follows_past_peak(state_dir):
    write_days(state_dir, {"2020-01-02": 51500})
    z = live_bot.prop_sizing(CFG, 51000)
    assert z["peak"] == 51500 and z["mll"] == 49500 and z["cushion"] == 1500


def test_limit_locks_after_enough_profit(state_dir):
    write_days(state_dir, {"2020-01-02": 52200})                            # peak >= start + 2000 + 100
    z = live_bot.prop_sizing(CFG, 52000)
    assert z["locked"] and z["mll"] == 50100


def test_risk_is_clamped(state_dir):
    assert live_bot.prop_sizing(CFG, 48400)["risk"] == 100                  # 400 / 8 = 50 -> min 100
    assert live_bot.prop_sizing(CFG, 56000)["risk"] == 600                  # 8000 / 8 = 1000 -> max 600


def test_emergency_brake_lowers_risk(state_dir):
    cfg = dict(CFG, dyn_k=5, brake_cushion_usd=1000, brake_k=8)
    assert live_bot.prop_sizing(cfg, 49600)["risk"] == pytest.approx(320)   # cushion 1600 > 1000: 1600 / 5
    assert live_bot.prop_sizing(cfg, 48960)["risk"] == pytest.approx(120)   # cushion 960 < 1000: 960 / 8, not / 5


def test_eod_balance_is_recorded(state_dir):
    live_bot.prop_sizing(CFG, 50800, eod_day="2020-01-03")
    s = json.load(open(state_dir / "prop_account.json"))
    assert s["days"]["2020-01-03"] == 50800 and s["peak"] == 50800
