"""Smoke test for the ETF sync module.

Offline by default: monkey-patches the Tushare/AKShare providers so the
test runs without network access or API tokens, and uses the file storage
backend in a temp dir.
"""

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["POLICY_AGENT_STORAGE_DIR"] = tempfile.mkdtemp(prefix="etf_smoke_")
print(f"storage root: {os.environ['POLICY_AGENT_STORAGE_DIR']}")

from tradingagents import storage  # noqa: E402
from tradingagents.dataflows.china import akshare_etf, tushare_etf  # noqa: E402
from tradingagents.dataflows.china._tushare_common import TushareQuotaError  # noqa: E402
from tradingagents.etf import sync  # noqa: E402

storage.reset()


def _stub_basic():
    return pd.DataFrame(
        [
            {"ts_code": "510300.SH", "name": "华泰柏瑞沪深300ETF", "list_date": "20120528"},
            {"ts_code": "510500.SH", "name": "南方中证500ETF", "list_date": "20131015"},
        ]
    )


def _stub_daily(ts_code, start, end):
    return pd.DataFrame(
        [
            {"ts_code": ts_code, "trade_date": "20260303", "open": 4.0, "high": 4.05, "low": 3.98, "close": 4.02, "pre_close": 4.0, "vol": 1e6, "amount": 4e6},
            {"ts_code": ts_code, "trade_date": "20260304", "open": 4.02, "high": 4.08, "low": 4.00, "close": 4.06, "pre_close": 4.02, "vol": 1.1e6, "amount": 4.4e6},
        ]
    )


def _stub_nav(ts_code, start, end):
    return pd.DataFrame(
        [
            {"ts_code": ts_code, "nav_date": "20260303", "unit_nav": 1.234, "accum_nav": 2.345},
            {"ts_code": ts_code, "nav_date": "20260304", "unit_nav": 1.240, "accum_nav": 2.351},
        ]
    )


def _quota_error(*a, **kw):
    raise TushareQuotaError("stub: 2000 积分 required")


# --- patch ---
tushare_etf.list_etf_basic = _stub_basic
tushare_etf.get_fund_daily = _stub_daily
tushare_etf.get_fund_nav = _stub_nav
# Force the gated endpoints to quota-error so we exercise the AKShare fallback path.
tushare_etf.get_index_weight = _quota_error
tushare_etf.get_fund_portfolio = _quota_error
# Stub AKShare too — we don't want a real network call from the smoke test.
akshare_etf.get_index_weight = lambda idx, td=None: pd.DataFrame(
    [{"index_code": idx, "con_code": "600519.SH", "trade_date": "20260331", "weight": 5.12}]
)
akshare_etf.get_fund_portfolio = lambda ts_code, year=None: pd.DataFrame(
    [{"ts_code": ts_code, "end_date": "20260331", "symbol": "600519.SH", "mkv": 1e8, "amount": 1e6, "stk_mkv_ratio": 5.12}]
)

# --- sync_basic ---
r = sync.sync_basic(ts_codes=["510300.SH"])
assert r["written"] == 1, r
assert r["source"] == "tushare", r
basic = storage.docs().get("etf_basic", "510300.SH")
assert basic is not None
assert basic["name"].endswith("沪深300ETF")
print(f"PASS sync_basic: source={r['source']}, written={r['written']}")

# --- sync_daily ---
r = sync.sync_daily("510300.SH", "2026-03-01", "2026-03-05")
assert r["written"] == 2, r
day1 = storage.docs().get("etf_daily", "510300.SH|20260303")
assert day1 is not None and day1["close"] == 4.02
print(f"PASS sync_daily: source={r['source']}, written={r['written']}")

# --- sync_nav ---
r = sync.sync_nav("510300.SH", "2026-03-01", "2026-03-05")
assert r["written"] == 2, r
print(f"PASS sync_nav: source={r['source']}, written={r['written']}")

# --- sync_constituents (Tushare quota -> AKShare fallback) ---
r = sync.sync_constituents("000300.SH", "2026-03-31")
assert r["written"] == 1, r
assert r["source"] == "akshare", r
con = storage.docs().get("etf_constituents", "000300.SH|20260331|600519.SH")
assert con is not None
assert con["source"] == "akshare"
print(f"PASS sync_constituents: source={r['source']}, written={r['written']}")

# --- sync_holdings (Tushare quota -> AKShare fallback) ---
r = sync.sync_holdings("510300.SH", period="20260331")
assert r["written"] == 1, r
assert r["source"] == "akshare", r
print(f"PASS sync_holdings: source={r['source']}, written={r['written']}")

# --- re-run is idempotent (upsert, not duplicate insert) ---
sync.sync_daily("510300.SH", "2026-03-01", "2026-03-05")
assert storage.docs().count("etf_daily") == 2, storage.docs().count("etf_daily")
print("PASS idempotent re-sync (no duplicates)")

print()
print("ALL PASS")
