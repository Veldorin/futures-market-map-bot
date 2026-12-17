"""_paths.py - lets every research script use the bot's central path settings with `import _paths as P`.
Also puts bot/ on sys.path, so `import market_map`, `import live_bot` etc. work from here."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bot"))
from paths import BOT_DIR, CACHE_DIR, DATA_DIR, REPO_DIR, RESEARCH_DIR, SC_DATA  # noqa: E402,F401

join = os.path.join
