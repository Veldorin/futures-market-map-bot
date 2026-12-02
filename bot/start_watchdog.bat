@echo off
rem Watchdog: Discord alert when the bot stops or the Sierra data goes stale. Read-only, no window. A second copy exits by itself.
cd /d C:\Claude\trading\market_map
start "" pythonw watchdog.py
