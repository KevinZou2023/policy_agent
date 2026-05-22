"""ETF + index data via AKShare (free fallback for Tushare's gated endpoints).

AKShare scrapes public web endpoints, so column names drift between
versions. We rename Chinese columns to a stable English schema here so the
sync layer doesn't care which provider produced a frame.

Endpoint mapping:
    list_etf_basic        ←  ak.fund_etf_category_sina (Sina ETF catalogue)
    get_index_weight      ←  ak.index_stock_cons_weight_csindex (CSI publisher)
    get_fund_portfolio    ←  ak.fund_portfolio_hold_em (东方财富 季度持仓)
    get_fund_daily        ←  ak.fund_etf_hist_em (东方财富 ETF 历史行情)
    get_fund_nav          ←  ak.fund_open_fund_info_em (东方财富 净值)
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import pandas as pd

from ._akshare_common import ak_retry, get_akshare

logger = logging.getLogger(__name__)

__all__ = [
    "list_etf_basic",
    "get_index_weight",
    "get_fund_portfolio",
    "get_fund_daily",
    "get_fund_nav",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _bare_code(ts_code: str) -> str:
    """``510300.SH`` → ``510300``. AKShare endpoints take bare 6-digit codes."""
    return ts_code.split(".")[0]


def _exchange_suffix(code6: str) -> str:
    """Best-effort exchange suffix from a 6-digit code for round-tripping to Tushare format."""
    if code6.startswith(("5", "6", "9")):
        return "SH"
    if code6.startswith(("0", "1", "2", "3")):
        return "SZ"
    if code6.startswith(("4", "8")):
        return "BJ"
    return "SH"


def _to_ts_code(code6: str) -> str:
    return f"{code6}.{_exchange_suffix(code6)}"


# ---------------------------------------------------------------------------
# endpoints
# ---------------------------------------------------------------------------


def list_etf_basic() -> pd.DataFrame:
    """ETF master list (best-effort schema match with Tushare ``fund_basic``).

    Columns produced: ``ts_code, name``. Missing fields are left absent so
    the sync layer can merge with Tushare data when both are available.
    """
    ak = get_akshare()
    df = ak_retry(lambda: ak.fund_etf_category_sina(symbol="ETF基金"))
    if df is None or df.empty:
        return pd.DataFrame()

    # Sina returns columns like 代码, 名称, 最新价, ... The 代码 here is
    # like ``sh510300``; convert to Tushare-style ``510300.SH``.
    if "代码" not in df.columns:
        return pd.DataFrame()

    def _to_ts(raw: str) -> Optional[str]:
        s = str(raw).strip().lower()
        m = re.match(r"^(sh|sz|bj)(\d{6})$", s)
        if not m:
            return None
        return f"{m.group(2)}.{m.group(1).upper()}"

    out = pd.DataFrame()
    out["ts_code"] = df["代码"].map(_to_ts)
    out["name"] = df.get("名称")
    out = out.dropna(subset=["ts_code"]).reset_index(drop=True)
    return out


def get_index_weight(index_code: str, trade_date: Optional[str] = None) -> pd.DataFrame:
    """Index constituents & weights from CSI Index Co (中证指数公司).

    Args:
        index_code: ``000300.SH`` style or bare ``000300``.
        trade_date: ignored — CSI's free endpoint only exposes the latest
            month-end snapshot. Returned rows are tagged with the date
            CSI publishes alongside the file.

    Returns columns matching Tushare ``index_weight``: ``index_code,
    con_code, trade_date, weight``.
    """
    ak = get_akshare()
    bare = _bare_code(index_code)
    # CSI takes 6-digit code without suffix
    df = ak_retry(lambda: ak.index_stock_cons_weight_csindex(symbol=bare))
    if df is None or df.empty:
        return pd.DataFrame()

    rename = {
        "成分券代码": "con_code_bare",
        "日期": "trade_date",
        "权重": "weight",
        "指数代码": "index_code_bare",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    if "con_code_bare" not in df.columns:
        logger.warning("akshare index_stock_cons_weight_csindex schema changed: %s", list(df.columns))
        return pd.DataFrame()

    out = pd.DataFrame()
    out["index_code"] = [index_code] * len(df)
    out["con_code"] = df["con_code_bare"].astype(str).map(_to_ts_code)
    out["trade_date"] = pd.to_datetime(df.get("trade_date")).dt.strftime("%Y%m%d") if "trade_date" in df else None
    out["weight"] = pd.to_numeric(df.get("weight"), errors="coerce")
    return out


def get_fund_portfolio(ts_code: str, year: Optional[str] = None) -> pd.DataFrame:
    """Quarterly fund holdings from 东方财富.

    Args:
        ts_code: ``510300.SH``-style or bare 6-digit.
        year: e.g. ``2025``; ``None`` lets AKShare pick its default.

    Returns columns matching the Tushare ``fund_portfolio`` shape we care about:
    ``ts_code, end_date, symbol, mkv, amount, stk_mkv_ratio``.
    """
    ak = get_akshare()
    bare = _bare_code(ts_code)
    fn = lambda: ak.fund_portfolio_hold_em(symbol=bare, date=year) if year else ak.fund_portfolio_hold_em(symbol=bare)
    df = ak_retry(fn)
    if df is None or df.empty:
        return pd.DataFrame()

    rename = {
        "股票代码": "symbol_bare",
        "股票名称": "symbol_name",
        "占净值比例": "stk_mkv_ratio",
        "持股数": "amount",
        "持仓市值": "mkv",
        "季度": "end_date_label",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    out = pd.DataFrame()
    out["ts_code"] = [ts_code if "." in ts_code else _to_ts_code(bare)] * len(df)
    # 东方财富 returns labels like "2025年3季度股票投资明细" — convert to a YYYYMMDD
    # quarter-end. Best-effort parse; leave NaT if format drifts.
    out["end_date"] = df.get("end_date_label", pd.Series(dtype=str)).map(_parse_quarter_label)
    out["symbol"] = df.get("symbol_bare", pd.Series(dtype=str)).astype(str).map(_to_ts_code)
    out["mkv"] = pd.to_numeric(df.get("mkv"), errors="coerce")
    out["amount"] = pd.to_numeric(df.get("amount"), errors="coerce")
    out["stk_mkv_ratio"] = pd.to_numeric(df.get("stk_mkv_ratio"), errors="coerce")
    return out


def _parse_quarter_label(label) -> Optional[str]:
    if not isinstance(label, str):
        return None
    m = re.search(r"(\d{4}).*?([1234])\s*季度", label)
    if not m:
        return None
    year, q = m.group(1), int(m.group(2))
    # Quarter-end months in tushare's YYYYMMDD format.
    quarter_end = {1: "0331", 2: "0630", 3: "0930", 4: "1231"}[q]
    return f"{year}{quarter_end}"


def get_fund_daily(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """ETF daily OHLCV from 东方财富.

    Returned schema mirrors Tushare ``fund_daily``: ``ts_code, trade_date,
    open, high, low, close, pre_close, change, pct_chg, vol, amount``.
    """
    ak = get_akshare()
    bare = _bare_code(ts_code)
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")
    df = ak_retry(
        lambda: ak.fund_etf_hist_em(
            symbol=bare, period="daily", start_date=start, end_date=end, adjust=""
        )
    )
    if df is None or df.empty:
        return pd.DataFrame()

    rename = {
        "日期": "trade_date_iso",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "vol",
        "成交额": "amount",
        "涨跌幅": "pct_chg",
        "涨跌额": "change",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    out = pd.DataFrame()
    out["ts_code"] = [ts_code if "." in ts_code else _to_ts_code(bare)] * len(df)
    out["trade_date"] = pd.to_datetime(df["trade_date_iso"]).dt.strftime("%Y%m%d")
    for col in ("open", "high", "low", "close", "vol", "amount", "pct_chg", "change"):
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    # pre_close: derive from close shifted by one day (AKShare doesn't provide).
    if "close" in out:
        out["pre_close"] = out["close"].shift(1)
    return out.reset_index(drop=True)


def get_fund_nav(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Open-fund NAV history from 东方财富.

    Returns ``ts_code, nav_date, unit_nav, accum_nav`` filtered to the
    requested window.
    """
    ak = get_akshare()
    bare = _bare_code(ts_code)
    df = ak_retry(lambda: ak.fund_open_fund_info_em(symbol=bare, indicator="单位净值走势"))
    if df is None or df.empty:
        return pd.DataFrame()

    rename = {
        "净值日期": "nav_date_iso",
        "单位净值": "unit_nav",
        "日增长率": "pct_chg",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    accum = ak_retry(lambda: ak.fund_open_fund_info_em(symbol=bare, indicator="累计净值走势"))
    accum_map: dict = {}
    if accum is not None and not accum.empty:
        accum = accum.rename(columns={"净值日期": "nav_date_iso", "累计净值": "accum_nav"})
        accum_map = dict(zip(accum["nav_date_iso"].astype(str), pd.to_numeric(accum["accum_nav"], errors="coerce")))

    out = pd.DataFrame()
    out["ts_code"] = [ts_code if "." in ts_code else _to_ts_code(bare)] * len(df)
    out["nav_date"] = pd.to_datetime(df["nav_date_iso"]).dt.strftime("%Y%m%d")
    out["unit_nav"] = pd.to_numeric(df.get("unit_nav"), errors="coerce")
    out["accum_nav"] = df["nav_date_iso"].astype(str).map(accum_map)

    # Window filter on the canonical YYYYMMDD strings.
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")
    mask = (out["nav_date"] >= start) & (out["nav_date"] <= end)
    return out.loc[mask].reset_index(drop=True)
