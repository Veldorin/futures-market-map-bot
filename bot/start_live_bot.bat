@echo off
rem Market Map live bot: watches the NY session on the live Sierra Chart feed and posts to Discord.
rem Sierra Chart must be running with the MES chart open. Close this window to stop.
rem 2026-11-15: if live_bot.py exits for any reason, the exit is written to logs\bot_exits.log and the bot
rem restarts after 15 s (restart is safe: open trades and sent signals are restored from state\).
rem If another bot already runs (port 47123 busy), this window does not start a second one.
title MarketMapBot - elo bot (ne zard be)
cd /d C:\Claude\trading\market_map
start "" pythonw watchdog.py
:loop
python -c "import socket; socket.socket().bind(('127.0.0.1', 47123))" 2>nul
if errorlevel 1 (
    echo.
    echo Egy masik bot mar fut ^(47123-as port foglalt^). Ez az ablak nem indit masodikat.
    echo %date% %time% start skipped: another bot is running >> logs\bot_exits.log
    pause
    exit /b 1
)
echo %date% %time% bot start >> logs\bot_exits.log
echo [%time%] A bot elindult. Ez az ablak maradjon nyitva.
python -X faulthandler live_bot.py
set RC=%errorlevel%
echo %date% %time% bot exited, code %RC% >> logs\bot_exits.log
echo.
echo [%time%] A bot leallt ^(kod %RC%^). 15 mp mulva ujraindul. Leallitas: zard be az ablakot.
timeout /t 15 /nobreak >nul
goto loop
