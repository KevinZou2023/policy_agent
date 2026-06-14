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

# A-share / HK provider (AKShare) — free, scrapes public endpoints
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
# A-share provider (Tushare Pro) — paid quota, primary when token configured
from .china.tushare_stock import (
    get_stock_data as get_tushare_stock,
    get_indicators as get_tushare_indicators,
)
from .china.tushare_fundamentals import (
    get_fundamentals as get_tushare_fundamentals,
    get_balance_sheet as get_tushare_balance_sheet,
    get_cashflow as get_tushare_cashflow,
    get_income_statement as get_tushare_income_statement,
    get_insider_transactions as get_tushare_insider_transactions,
)
from .china.tushare_news import (
    get_news as get_tushare_news,
    get_global_news as get_tushare_global_news,
)
from .china._tushare_common import TushareConfigError, TushareQuotaError
from .china.etf_market import (
    get_stock_data as get_etf_stock,
    get_indicators as get_etf_indicators,
    is_etf_symbol,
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
    "tushare",
    "akshare",
    "yfinance",
    "alpha_vantage",
]

# Mapping of methods to their vendor-specific implementations
VENDOR_METHODS = {
    # core_stock_apis
    "get_stock_data": {
        "tushare": get_tushare_stock,
        "alpha_vantage": get_alpha_vantage_stock,
        "yfinance": get_YFin_data_online,
        "akshare": get_akshare_stock,
    },
    # technical_indicators
    "get_indicators": {
        "tushare": get_tushare_indicators,
        "alpha_vantage": get_alpha_vantage_indicator,
        "yfinance": get_stock_stats_indicators_window,
        "akshare": get_akshare_indicators,
    },
    # fundamental_data
    "get_fundamentals": {
        "tushare": get_tushare_fundamentals,
        "alpha_vantage": get_alpha_vantage_fundamentals,
        "yfinance": get_yfinance_fundamentals,
        "akshare": get_akshare_fundamentals,
    },
    "get_balance_sheet": {
        "tushare": get_tushare_balance_sheet,
        "alpha_vantage": get_alpha_vantage_balance_sheet,
        "yfinance": get_yfinance_balance_sheet,
        "akshare": get_akshare_balance_sheet,
    },
    "get_cashflow": {
        "tushare": get_tushare_cashflow,
        "alpha_vantage": get_alpha_vantage_cashflow,
        "yfinance": get_yfinance_cashflow,
        "akshare": get_akshare_cashflow,
    },
    "get_income_statement": {
        "tushare": get_tushare_income_statement,
        "alpha_vantage": get_alpha_vantage_income_statement,
        "yfinance": get_yfinance_income_statement,
        "akshare": get_akshare_income_statement,
    },
    # news_data
    "get_news": {
        "tushare": get_tushare_news,
        "alpha_vantage": get_alpha_vantage_news,
        "yfinance": get_news_yfinance,
        "akshare": get_akshare_news,
    },
    "get_global_news": {
        "tushare": get_tushare_global_news,
        "yfinance": get_global_news_yfinance,
        "alpha_vantage": get_alpha_vantage_global_news,
        "akshare": get_akshare_global_news,
    },
    "get_insider_transactions": {
        "tushare": get_tushare_insider_transactions,
        "alpha_vantage": get_alpha_vantage_insider_transactions,
        "yfinance": get_yfinance_insider_transactions,
        "akshare": get_akshare_insider_transactions,
    },
}


# Default vendor preference per market. The router consults this map first
# (when a ticker is identifiable in the args), then falls back to the
# configured ``data_vendors`` / ``tool_vendors`` chain. This is what makes
# ``get_stock_data("000001", ...)`` automatically hit Tushare → AKShare
# → yfinance without the caller having to set vendor config.
#
# Tushare Pro leads for A-share when ``TUSHARE_TOKEN`` is configured;
# AKShare is the free fallback (and steps in automatically when Tushare
# is unconfigured / out of quota / rate-limited).
MARKET_VENDOR_PREFERENCE = {
    Market.A_SHARE:   ["tushare", "akshare", "yfinance"],
    Market.HONG_KONG: ["akshare", "yfinance"],
    Market.US:        ["yfinance", "alpha_vantage"],
    Market.OTHER:     ["yfinance", "alpha_vantage"],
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


def _normalize_args_for_vendor(vendor: str, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Translate the ticker arg into the format the chosen vendor expects.

    The Tushare and AKShare wrappers normalise tickers internally
    (``600030`` → ``600030.SH`` for Tushare, bare ``600030`` for AKShare),
    so they're no-ops here. Yfinance and Alpha Vantage on the other hand
    take whatever the caller passed verbatim — and a bare A-share code
    like ``600030`` is meaningless to them. When we fall through to those
    vendors for an A-share ticker, add the ``.SS`` / ``.SZ`` suffix so
    they at least have a chance of finding the symbol.
    """
    if vendor not in ("yfinance", "alpha_vantage"):
        return args, kwargs

    ticker = _ticker_from_call(args, kwargs)
    if not ticker:
        return args, kwargs

    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return args, kwargs

    from .china.ticker_utils import normalize_for_yfinance
    suffixed = normalize_for_yfinance(ticker)
    if suffixed == ticker:
        return args, kwargs

    new_args = list(args)
    if new_args and isinstance(new_args[0], str):
        new_args[0] = suffixed
        return tuple(new_args), kwargs

    new_kwargs = dict(kwargs)
    for k in ("symbol", "ticker"):
        if k in new_kwargs:
            new_kwargs[k] = suffixed
            break
    return args, new_kwargs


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
    """Route a method call to the appropriate vendor with cache + fallback.

    Lookup order:
        1. File cache (`dataflows.cache`) — keyed by (method, args, kwargs);
           skips the entire vendor chain on hit.
        2. Vendor chain composed by :func:`_build_vendor_chain` — try each
           vendor in priority order, treating these as "try the next":
             * ``TushareConfigError`` — user has no token; skip silently
             * ``TushareQuotaError``   — endpoint above the user's tier;
                                         warn once then skip
             * ``AlphaVantageRateLimitError`` — skip (upstream behaviour)
             * any other exception   — warn and skip
        3. Successful results are written back to the cache for the
           configured TTL (see ``cache_ttl_hours`` in DEFAULT_CONFIG).

    Graceful degradation matters here because A-share endpoints flap
    regularly and most users will have at least one healthy vendor in
    the chain.
    """
    import logging
    from . import cache as _cache
    log = logging.getLogger(__name__)

    if method not in VENDOR_METHODS:
        raise ValueError(f"Method '{method}' not supported")

    ticker = _ticker_from_call(args, kwargs)
    if ticker and is_etf_symbol(ticker) and method in {"get_stock_data", "get_indicators"}:
        impl = get_etf_stock if method == "get_stock_data" else get_etf_indicators
        result = impl(*args, **kwargs)
        _cache.store(method, args, kwargs, result)
        return result

    cached = _cache.load(method, args, kwargs)
    if cached is not None:
        log.debug("cache hit: %s", method)
        return cached

    chain = _build_vendor_chain(method, args, kwargs)
    if not chain:
        raise RuntimeError(f"No vendor registered for '{method}'")

    last_exc: Exception | None = None
    for vendor in chain:
        impl = VENDOR_METHODS[method][vendor]
        impl_func = impl[0] if isinstance(impl, list) else impl
        call_args, call_kwargs = _normalize_args_for_vendor(vendor, args, kwargs)
        try:
            result = impl_func(*call_args, **call_kwargs)
        except TushareConfigError as exc:
            # User hasn't set up Tushare — normal path, skip silently.
            last_exc = exc
            continue
        except TushareQuotaError as exc:
            log.warning(
                "Tushare quota exhausted for %s; falling through to next vendor: %s",
                method, exc,
            )
            last_exc = exc
            continue
        except AlphaVantageRateLimitError as exc:
            last_exc = exc
            continue
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Vendor %s failed for %s, trying next: %s", vendor, method, exc,
            )
            last_exc = exc
            continue
        else:
            _cache.store(method, args, kwargs, result)
            return result

    raise RuntimeError(
        f"All vendors failed for '{method}' (chain={chain}): {last_exc}"
    )
