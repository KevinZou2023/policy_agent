"""Shared helpers for the Tushare Pro provider.

Tushare Pro is a paid API with a credits-based quota model
(``积分``). The free tier (~120 points) covers the most common
endpoints (``daily``, ``daily_basic``, ``stock_basic``); fundamentals
and news endpoints typically require 2000+ points.

This module:
    * lazy-imports ``tushare`` and initialises ``pro_api()`` once;
    * surfaces a clear error when the ``TUSHARE_TOKEN`` env var is unset
      so the router can catch it and fall through to AKShare;
    * wraps each call with a small retry that *does not* retry on
      permission / quota errors (those won't fix themselves).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_pro = None
_init_lock = threading.Lock()


class TushareConfigError(RuntimeError):
    """Raised when Tushare can't be used due to missing token / install."""


class TushareQuotaError(RuntimeError):
    """Raised when Tushare returns a permission / 积分 error.

    Wrapped separately so the router knows not to retry — the call will
    keep failing until the user upgrades their tier.
    """


def get_tushare_pro():
    """Return a singleton ``tushare.pro_api()`` instance.

    Lazy: only imports / initialises on first use, so the rest of the
    framework keeps loading when Tushare is not installed or no token is
    configured.
    """
    global _pro
    if _pro is not None:
        return _pro

    with _init_lock:
        if _pro is not None:
            return _pro
        try:
            import tushare as ts  # type: ignore
        except ImportError as exc:
            raise TushareConfigError(
                "Tushare is not installed. Run `pip install tushare>=1.4` "
                "or remove tushare from MARKET_VENDOR_PREFERENCE."
            ) from exc

        token = os.getenv("TUSHARE_TOKEN")
        if not token:
            raise TushareConfigError(
                "TUSHARE_TOKEN env var is not set. Get a token at "
                "https://tushare.pro and add it to your .env file."
            )

        ts.set_token(token)
        _pro = ts.pro_api()
        return _pro


# Tushare returns various Chinese error messages for "this endpoint
# isn't available to your tier" — gather the markers we've seen so the
# router treats them as quota errors (skip + warn once) instead of
# retrying. None of these will fix themselves at runtime.
_PERMISSION_MARKERS = (
    "权限",          # 抱歉, 您没有访问该接口的权限
    "积分",          # 积分不足
    "接口",          # 请指定正确的接口名 (endpoint not enabled for tier)
    "permission",
    "membership",
)


def ts_call(fn: Callable[[], T], *, attempts: int = 2, backoff_seconds: float = 1.0) -> T:
    """Run a Tushare call with retries; raise :class:`TushareQuotaError` on
    permission/quota errors so the caller can short-circuit the retry chain.
    """
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if any(marker in msg for marker in _PERMISSION_MARKERS):
                raise TushareQuotaError(msg) from exc
            last_exc = exc
            if attempt == attempts:
                break
            sleep_for = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Tushare call failed (attempt %d/%d): %s — retrying in %.1fs",
                attempt, attempts, exc, sleep_for,
            )
            time.sleep(sleep_for)
    raise RuntimeError(f"Tushare call failed after {attempts} attempts: {last_exc}") from last_exc


def to_tushare_date(date_str: str) -> str:
    """``2026-05-12`` → ``20260512``."""
    return date_str.replace("-", "")
