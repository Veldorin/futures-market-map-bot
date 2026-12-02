@echo off
rem Live Market Map for the Sierra Chart study: rewrites levels_MES.csv every 30 seconds. Close the window to stop.
cd /d C:\Claude\trading\market_map
python market_map.py --inst MES --export --loop 30
