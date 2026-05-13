from typing import Annotated

# Import from vendor-specific modules
from .y_finance import (
    get_YFin_data_online,
    get_stock_stats_indicators_window,
    get_fundamentals as get_yfinance_fundamentals,
    get_balance_sheet as get_yfinance_balance_sheet,
    get_cashflow as get_yfinance_cashflow,
    get_income_statement as get_yfinance_income_statement,
    get_insider_transactions as get_yfinance_insider_transactions,
)
from .yfinance_news import get_news_yfinance, get_global_news_yfinance
from .alpha_vantage import (
    get_stock as get_alpha_vantage_stock,
    get_indicator as get_alpha_vantage_indicator,
    get_fundamentals as get_alpha_vantage_fundamentals,
    get_balance_sheet as get_alpha_vantage_balance_sheet,
    get_cashflow as get_alpha_vantage_cashflow,
    get_income_statement as get_alpha_vantage_income_statement,
    get_insider_transactions as get_alpha_vantage_insider_transactions,
    get_news as get_alpha_vantage_news,
    get_global_news as get_alpha_vantage_global_news,
)
from .alpha_vantage_common import AlphaVantageRateLimitError

# A-share / HK provider (AKShare)
from .china.akshare_stock import (
    get_stock_data as get_akshare_stock,
    get_indicators as get_akshare_indicators,
)
from .china.akshare_fundamentals import (
    get_fundamentals as get_akshare_fundamentals,
    get_balance_sheet as get_akshare_balance_sheet,
    get_cashflow as get_akshare_cashflow,
    get_income_statement as get_akshare_income_statement,
    get_insider_transactions as get_akshare_insider_transactions,
)
from .china.akshare_news import (
    get_news as get_akshare_news,
    get_global_news as get_akshare_global_news,
)
from .china.ticker_utils import Market, detect_market

# Configuration and routing logic
from .config import get_config

# Tools organized by category
TOOLS_CATEGORIES = {
    "core_stock_apis": {
        "description": "OHLCV stock price data",
        "tools": [
            "get_stock_data"
        ]
    },
    "technical_indicators": {
        "description": "Technical analysis indicators",
        "tools": [
            "get_indicators"
        ]
    },
    "fundamental_data": {
        "description": "Company fundamentals",
        "tools": [
            "get_fundamentals",
            "get_balance_sheet",
            "get_cashflow",
            "get_income_statement"
        ]
    },
    "news_data": {
        "description": "News and insider data",
        "tools": [
            "get_news",
            "get_global_news",
            "get_insider_transactions",
        ]
    }
}

VENDOR_LIST = [
    "yfinance",
    "alpha_vantage",
    "akshare",
]

# Mapping of methods to their vendor-specific implementations
VENDOR_METHODS = {
    # core_stock_apis
    "get_stock_data": {
        "alpha_vantage": get_alpha_vantage_stock,
        "yfinance": get_YFin_data_online,
        "akshare": get_akshare_stock,
    },
    # technical_indicators
    "get_indicators": {
        "alpha_vantage": get_alpha_vantage_indicator,
        "yfinance": get_stock_stats_indicators_window,
        "akshare": get_akshare_indicators,
    },
    # fundamental_data
    "get_fundamentals": {
        "alpha_vantage": get_alpha_vantage_fundamentals,
        "yfinance": get_yfinance_fundamentals,
        "akshare": get_akshare_fundamentals,
    },
    "get_balance_sheet": {
        "alpha_vantage": get_alpha_vantage_balance_sheet,
        "yfinance": get_yfinance_balance_sheet,
        "akshare": get_akshare_balance_sheet,
    },
    "get_cashflow": {
        "alpha_vantage": get_alpha_vantage_cashflow,
        "yfinance": get_yfinance_cashflow,
        "akshare": get_akshare_cashflow,
    },
    "get_income_statement": {
        "alpha_vantage": get_alpha_vantage_income_statement,
        "yfinance": get_yfinance_income_statement,
        "akshare": get_akshare_income_statement,
    },
    # news_data
    "get_news": {
        "alpha_vantage": get_alpha_vantage_news,
        "yfinance": get_news_yfinance,
        "akshare": get_akshare_news,
    },
    "get_global_news": {
        "yfinance": get_global_news_yfinance,
        "alpha_vantage": get_alpha_vantage_global_news,
        "akshare": get_akshare_global_news,
    },
    "get_insider_transactions": {
        "alpha_vantage": get_alpha_vantage_insider_transactions,
        "yfinance": get_yfinance_insider_transactions,
        "akshare": get_akshare_insider_transactions,
    },
}


# Default vendor preference per market. The router consults this map first
# (when a ticker is identifiable in the args), then falls back to the
# configured ``data_vendors`` / ``tool_vendors`` chain. This is what makes
# ``get_stock_data("000001", ...)`` automatically hit AKShare without the
# caller having to set vendor config.
MARKET_VENDOR_PREFERENCE = {
    Market.A_SHARE: ["akshare", "yfinance"],          # yfinance has .SS/.SZ as last resort
    Market.HONG_KONG: ["akshare", "yfinance"],
    Market.US: ["yfinance", "alpha_vantage"],
    Market.OTHER: ["yfinance", "alpha_vantage"],
}


def get_category_for_method(method: str) -> str:
    """Get the category that contains the specified method."""
    for category, info in TOOLS_CATEGORIES.items():
        if method in info["tools"]:
            return category
    raise ValueError(f"Method '{method}' not found in any category")


def get_vendor(category: str, method: str = None) -> str:
    """Get the configured vendor for a data category or specific tool method.
    Tool-level configuration takes precedence over category-level.
    """
    config = get_config()

    # Check tool-level configuration first (if method provided)
    if method:
        tool_vendors = config.get("tool_vendors", {})
        if method in tool_vendors:
            return tool_vendors[method]

    # Fall back to category-level configuration
    return config.get("data_vendors", {}).get(category, "default")


def _ticker_from_call(args, kwargs) -> str | None:
    """Best-effort extraction of the ticker from a vendor-method call.

    All upstream + AKShare provider methods take the ticker as the first
    positional arg or a ``symbol`` / ``ticker`` keyword. Anything else
    (``get_global_news``) returns None so the router falls through to the
    config-driven path.
    """
    if args:
        first = args[0]
        if isinstance(first, str):
            return first
    for k in ("symbol", "ticker"):
        v = kwargs.get(k)
        if isinstance(v, str):
            return v
    return None


def _build_vendor_chain(method: str, args, kwargs) -> list[str]:
    """Compose the ordered vendor chain for ``method`` given the call args.

    Order of preference:
        1. Tool-level config override (``tool_vendors[method]``)
        2. Market-aware default (when we can detect the ticker's market)
        3. Category-level config (``data_vendors[category]``)
        4. Any remaining vendors registered for this method
    """
    config = get_config()
    chain: list[str] = []
    seen: set[str] = set()

    def _add(vendor: str) -> None:
        if vendor and vendor not in seen and vendor in VENDOR_METHODS.get(method, {}):
            chain.append(vendor)
            seen.add(vendor)

    # 1. tool-level override
    tool_override = config.get("tool_vendors", {}).get(method)
    if tool_override:
        for v in str(tool_override).split(","):
            _add(v.strip())

    # 2. market-aware default
    ticker = _ticker_from_call(args, kwargs)
    if ticker:
        market = detect_market(ticker)
        for v in MARKET_VENDOR_PREFERENCE.get(market, []):
            _add(v)

    # 3. category-level config
    category = get_category_for_method(method)
    cat_vendor = config.get("data_vendors", {}).get(category)
    if cat_vendor:
        for v in str(cat_vendor).split(","):
            _add(v.strip())

    # 4. remaining vendors
    for v in VENDOR_METHODS.get(method, {}):
        _add(v)

    return chain


def route_to_vendor(method: str, *args, **kwargs):
    """Route a method call to the appropriate vendor with fallback.

    The vendor chain is composed by :func:`_build_vendor_chain`; we walk it
    in order and return the first non-failing call. Rate-limit errors and
    plain exceptions are both treated as "try the next vendor" because the
    A-share endpoints AKShare scrapes flap regularly and we want graceful
    degradation rather than a hard failure.
    """
    if method not in VENDOR_METHODS:
        raise ValueError(f"Method '{method}' not supported")

    chain = _build_vendor_chain(method, args, kwargs)
    if not chain:
        raise RuntimeError(f"No vendor registered for '{method}'")

    last_exc: Exception | None = None
    for vendor in chain:
        impl = VENDOR_METHODS[method][vendor]
        impl_func = impl[0] if isinstance(impl, list) else impl
        try:
            return impl_func(*args, **kwargs)
        except AlphaVantageRateLimitError as exc:
            last_exc = exc
            continue
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            # Only the AKShare path raises generic errors; for the other
            # vendors a non-rate-limit exception is real and we'd rather
            # keep walking the chain than hide it.
            continue

    raise RuntimeError(
        f"All vendors failed for '{method}' (chain={chain}): {last_exc}"
    )
