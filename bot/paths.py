"""paths.py - every machine-specific location in one place. Override any of them with an environment variable
of the same name (e.g. `set SC_DATA=D:\\SierraChart\\Data`); nothing else in the code hard-codes a path."""
import os

BOT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BOT_DIR)
RESEARCH_DIR = os.path.join(REPO_DIR, "research")

# Sierra Chart market data (.scid tick files, .dly daily bars). Read-only.
SC_DATA = os.environ.get("SC_DATA", r"C:\SierraChart\Data")
# Per-session cache built by c01_build_cache.py from the .scid files.
CACHE_DIR = os.environ.get("CACHE_DIR", os.path.join(REPO_DIR, "cache"))
# Research inputs/outputs: 1-minute bar pickles (bars1m_MES.pkl, ...), tick-level trade lists, etc.
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(REPO_DIR, "data"))
