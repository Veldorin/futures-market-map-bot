# Futures Market Map Bot

[![tests](https://github.com/Veldorin/futures-market-map-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/Veldorin/futures-market-map-bot/actions/workflows/tests.yml)

An automated intraday trading bot for CME micro index futures (MES, MNQ) running through Sierra Chart's DTC protocol,
plus the backtests behind it — **including what did not work**.

> Research and engineering documentation, **not trading advice**. The strategies below did **not** show a reliable
> edge on unseen data. Do not trade money with this code.

## Contents

| Folder | What it is |
|---|---|
| `bot/` | The live bot: daily level map, signal rules, order execution (market entry + OCO stop/target over DTC), risk sizing against a trailing drawdown limit, safety checks, watchdog, pre-open check. `bot_config.example.json` lists every setting. |
| `research/` | One script per experiment: strategy backtests on 1-minute and tick data, exit and filter studies, an independent test on unseen years, regime and sizing studies, re-tests of popular public ideas. |

## Setup

```
pip install -r requirements.txt
```

Python 3.10+ on Windows (Sierra Chart runs on Windows). All machine-specific locations live in
[`bot/paths.py`](bot/paths.py) and can be overridden with environment variables:

| Variable | Default | What it holds |
|---|---|---|
| `SC_DATA` | `C:\SierraChart\Data` | Sierra Chart `.scid` tick and `.dly` daily files (read-only) |
| `CACHE_DIR` | `./cache` | per-contract 1-minute bars + footprint built by `bot/c01_build_cache.py` |
| `DATA_DIR` | `./data` | research inputs/outputs (`bars1m_MES.pkl`, trade lists, ...) |

Market data is not included (licensed exchange data). The GEX filter reads `bot/state/DIX.csv`
(daily DIX/GEX history, not redistributed here).

```
python bot/c01_build_cache.py           # .scid -> cache/ (once, then after new data)
python bot/c02_sessions.py              # cache/ -> session table + RTH bars
python bot/market_map.py --inst MES     # today's level map
python bot/live_bot.py --replay 2026-09-29   # replay a past session, sends nothing
```

Tests (no market data needed: contract roll, calendar, risk sizing, trade simulator, value area, BH correction):

```
pip install pytest
python -m pytest -q
```

For live trading copy `bot/bot_config.example.json` to `bot/bot_config.json` and fill it in
(Discord webhook, account); `auto_trade` is off by default.

## Strategies in the bot

* **ORB retest** – 15-minute opening range, 5-minute close outside it, then a 1-minute retest of the broken edge that closes back outside with order-flow delta in the breakout direction; stop at the other side, 4R target, exit after 15 minutes if negative.
* **Level rejection (“17”)** – first close through a pre-open level (prior day / overnight / last week / last month high or low) that is rejected within five minutes; trade the through direction for 30 minutes, 80-tick stop, gamma (GEX) filter, value-area based size.
* **Premarket range breakout (MNQ)**, **Williams volatility breakout**, **opening drive**, plus paper-only tests.

## Results (mean R per trade after costs, MES)

| Strategy | 2022–24 (rules chosen here) | 2025–26 | **Unseen 2019-09 – 2022-05** |
|---|---|---|---|
| ORB retest | +0.27 | +0.10 | **+0.03** (t 0.4) |
| Level rejection | +0.05 | +0.10 | **−0.06** (t −2.0) |
| Williams breakout | +0.11 | — | +0.04 |
| Opening drive (on MES) | −0.01 | — | +0.19, did not hold in 2022–24 |

* The test harness reproduces the known 2022–24 values (ORB +0.269 vs +0.272, level rejection +0.051 vs +0.046).
* Live fills were about 5 ticks per trade worse than the backtest on the same signals before execution fixes.
* About 50 public ideas (ICT models, VWAP, RSI(2), Bollinger, Dual Thrust, pairs trading, trading without stops, regime filters) were tested with fixed rules; none worked in both periods. Mean-reversion rules lost in every period.
* “Only trade a strategy after N good days” did not help reliably; good runs last a median of 2–23 trading days.

## Lessons

1. Data used to choose the rules is not evidence; only data that was never looked at is.
2. Many live losses came from engineering details (missed signals after half-days, a 60–80 s entry delay, slow exits). Compare live with backtest every day.
3. Re-run every new test on a period with a known answer before trusting it.

## License

MIT, no warranty.
