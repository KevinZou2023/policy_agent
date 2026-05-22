"""Smoke test that get_indicators actually works for an A-share ticker."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Make sure dotenv runs (loads .env with TUSHARE_TOKEN, NO_PROXY, ...)
import tradingagents  # noqa: F401

from tradingagents.dataflows.china.tushare_stock import get_indicators as ts_get
from tradingagents.dataflows.interface import route_to_vendor

# Direct vendor call
print("=== Tushare direct ===")
result = ts_get("600030", "macd", "2026-05-12", look_back_days=10)
print(result[:600])
print()

# Through router (cache off so we hit Tushare freshly)
print("=== Router (cache disabled) ===")
from tradingagents.dataflows.config import set_config
set_config({"cache_enabled": False})
result2 = route_to_vendor("get_indicators", "600030", "rsi", "2026-05-12", 5)
print(result2[:600])
print()

print("PASS")
