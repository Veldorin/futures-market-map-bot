@echo off
rem Watchdog: Discord alert when the bot stops or the Sierra data goes stale. Read-only, no window. A second copy exits by itself.
cd /d "%~dp0"
start "" pythonw watchdog.py
