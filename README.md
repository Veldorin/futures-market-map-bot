# Futures Market Map Bot

An automated intraday trading bot for CME micro index futures (MES, MNQ) running through Sierra Chart's DTC protocol,
plus the backtests behind it — **including what did not work**.

> Research and engineering documentation, **not trading advice**. The strategies below did **not** show a reliable
> edge on unseen data. Do not trade money with this code.

## Contents

| Folder | What it is |
|---|---|
| `bot/` | The live bot: daily level map, signal rules, order execution (market entry + OCO stop/target over DTC), risk sizing against a trailing drawdown limit, safety checks, watchdog, pre-open check. `bot_config.example.json` lists every setting. |
| `research/` | One script per experiment: strategy backtests on 1-minute and tick data, exit and filter studies, an independent test on unseen years, regime and sizing studies, re-tests of popular public ideas. |

Market data (Sierra Chart `.scid` tick files) is not included. Scripts expect it under `DATA_DIR`.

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
