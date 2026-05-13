"""Shared helpers for the AKShare provider.

AKShare exposes hundreds of endpoints and renames columns frequently between
versions, so we centralise the import + retry logic and the column mapping
here. Every provider module imports from this file rather than from
``akshare`` directly, so a future migration to ``efinance`` / ``baostock`` /
``mootdx`` is a one-file change.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_AKSHARE_MIN_VERSION = "1.10.0"


def get_akshare():
    """Lazy-import ``akshare`` so the rest of the framework keeps loading
    even when the optional dependency isn't installed.
    """
    try:
        import akshare as ak  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "AKShare is not installed. Install with `pip install akshare>="
            f"{_AKSHARE_MIN_VERSION}` to enable A-share data."
        ) from exc
    return ak


def ak_retry(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    backoff_seconds: float = 1.5,
) -> T:
    """Retry an AKShare call with exponential backoff.

    AKShare scrapes public web endpoints (东财、新浪、腾讯) which routinely
    flap with 5xx / connection-reset / empty-payload errors, so a small
    retry loop dramatically improves reliability without masking real bugs.
    """
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — network/parse errors vary
            last_exc = exc
            if attempt == attempts:
                break
            sleep_for = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "AKShare call failed (attempt %d/%d): %s — retrying in %.1fs",
                attempt, attempts, exc, sleep_for,
            )
            time.sleep(sleep_for)
    raise RuntimeError(f"AKShare call failed after {attempts} attempts: {last_exc}") from last_exc


def format_csv_with_header(df, *, title: str) -> str:
    """Render a DataFrame as ``# header\\n<csv>`` matching the upstream format."""
    from datetime import datetime as _dt

    header_lines = [
        f"# {title}",
        f"# Total records: {len(df)}",
        f"# Data retrieved on: {_dt.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    return "\n".join(header_lines) + "\n\n" + df.to_csv(index=False)


def empty_response(message: str) -> str:
    """Return a structured empty payload that the LLM can recognise."""
    return f"# No data available\n\n{message}"
