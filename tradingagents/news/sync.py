"""Sync Tushare news into ``storage.docs("news_articles")``.

Strategy:
    * Pull day-by-day for ``news`` / ``major_news`` (sources that return
      ≤ 1500 / 400 records per call respectively, so a window > 1 day
      risks silent truncation).
    * Pull ``cctv_news`` per-day (the endpoint itself takes a single date).
    * Sleep between calls to respect the documented rate limits
      (news: 1/min, major_news: 2/min). cctv_news has no observed limit
      but we still pace gently.

Each row is upserted by a deterministic ``_id = sha1(src|datetime|title)``
so re-running sync produces no duplicates.
"""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from tradingagents import storage

from .client import get_news_pro

logger = logging.getLogger(__name__)

COLLECTION = "news_articles"

# Documented rate limits (seconds between calls). We add a small safety
# margin since the server-side clock may differ from ours.
_RATE_LIMIT_SECONDS = {
    "news": 65,         # 1/min documented
    "major_news": 35,   # 2/min documented
    "cctv_news": 5,     # not enforced but be polite
}


def sync_window(
    start_date: str,
    end_date: str,
    *,
    news_sources: Optional[list[str]] = None,
    major_news_sources: Optional[list[str]] = None,
    include_cctv: bool = True,
    progress_cb=None,
) -> dict:
    """Pull every news article published in ``[start_date, end_date]`` into storage.

    Args:
        start_date / end_date: YYYY-MM-DD inclusive.
        news_sources: short-form news sources (e.g. ``["sina", "cls"]``).
            See Tushare doc for the full list. ``None`` skips short news.
        major_news_sources: long-form sources (e.g. ``["新浪财经"]``).
            ``None`` skips long news.
        include_cctv: pull CCTV evening news transcripts (1 call per day).
        progress_cb: optional callable ``(step, total, label)`` for UI updates.
    """
    pro = get_news_pro()

    dates = _date_range(start_date, end_date)
    news_sources = list(news_sources or [])
    major_news_sources = list(major_news_sources or [])

    total_steps = (
        len(dates) * len(news_sources)
        + len(dates) * len(major_news_sources)
        + (len(dates) if include_cctv else 0)
    )
    step = 0
    written = {"news": 0, "major_news": 0, "cctv_news": 0}

    def _tick(label: str) -> None:
        if progress_cb is not None:
            progress_cb(step, total_steps, label)

    for date_iso in dates:
        ts_date = date_iso.replace("-", "")
        # day window in Tushare's preferred datetime format
        start_dt = f"{date_iso} 00:00:00"
        end_dt = f"{date_iso} 23:59:59"

        for src in news_sources:
            step += 1
            _tick(f"news/{src}/{date_iso}")
            try:
                df = pro.news(src=src, start_date=start_dt, end_date=end_dt)
                n = _upsert_news(df, src_default=src)
                written["news"] += n
                logger.info("news %s %s: %d rows", src, date_iso, n)
            except Exception as exc:  # noqa: BLE001
                logger.warning("news %s %s failed: %s", src, date_iso, exc)
            time.sleep(_RATE_LIMIT_SECONDS["news"])

        for src in major_news_sources:
            step += 1
            _tick(f"major_news/{src}/{date_iso}")
            try:
                df = pro.major_news(
                    src=src, start_date=start_dt, end_date=end_dt,
                    fields="title,content,pub_time,src",
                )
                n = _upsert_major_news(df, src_default=src)
                written["major_news"] += n
                logger.info("major_news %s %s: %d rows", src, date_iso, n)
            except Exception as exc:  # noqa: BLE001
                logger.warning("major_news %s %s failed: %s", src, date_iso, exc)
            time.sleep(_RATE_LIMIT_SECONDS["major_news"])

        if include_cctv:
            step += 1
            _tick(f"cctv_news/{date_iso}")
            try:
                df = pro.cctv_news(date=ts_date)
                n = _upsert_cctv_news(df, date_iso=date_iso)
                written["cctv_news"] += n
                logger.info("cctv_news %s: %d rows", date_iso, n)
            except Exception as exc:  # noqa: BLE001
                logger.warning("cctv_news %s failed: %s", date_iso, exc)
            time.sleep(_RATE_LIMIT_SECONDS["cctv_news"])

    return {
        "window": [start_date, end_date],
        "written": written,
        "total_written": sum(written.values()),
    }


# ---------------------------------------------------------------------------
# Upsert helpers — one per Tushare endpoint because their schemas differ.
# ---------------------------------------------------------------------------


def _upsert_news(df: pd.DataFrame, *, src_default: str) -> int:
    if df is None or df.empty:
        return 0
    docs = storage.docs()
    written = 0
    for _, row in df.iterrows():
        content = _str(row.get("content"))
        if not content:
            continue
        dt = _str(row.get("datetime"))
        title = _str(row.get("title"))
        src = _str(row.get("channels")) or src_default
        _id = _make_id(src_default, dt, title or content[:80])
        body = {
            "_id": _id,
            "src": src_default,
            "channels": src,
            "datetime": dt,
            "title": title,
            "content": content,
            "endpoint": "news",
        }
        if docs.get(COLLECTION, _id) is None:
            docs.insert(COLLECTION, body)
            written += 1
        # else: same article already there, skip — content shouldn't change
    return written


def _upsert_major_news(df: pd.DataFrame, *, src_default: str) -> int:
    if df is None or df.empty:
        return 0
    docs = storage.docs()
    written = 0
    for _, row in df.iterrows():
        title = _str(row.get("title"))
        if not title:
            continue
        dt = _str(row.get("pub_time"))
        content = _str(row.get("content"))
        src = _str(row.get("src")) or src_default
        _id = _make_id(src_default, dt, title)
        body = {
            "_id": _id,
            "src": src,
            "datetime": dt,
            "title": title,
            "content": content,
            "endpoint": "major_news",
        }
        if docs.get(COLLECTION, _id) is None:
            docs.insert(COLLECTION, body)
            written += 1
    return written


def _upsert_cctv_news(df: pd.DataFrame, *, date_iso: str) -> int:
    if df is None or df.empty:
        return 0
    docs = storage.docs()
    written = 0
    # cctv_news returns date in YYYYMMDD, no time-of-day. Tag everything
    # at 19:00 (broadcast time) so PIT filters work consistently.
    dt = f"{date_iso} 19:00:00"
    for _, row in df.iterrows():
        title = _str(row.get("title"))
        content = _str(row.get("content"))
        if not (title or content):
            continue
        _id = _make_id("cctv", dt, title or content[:80])
        body = {
            "_id": _id,
            "src": "cctv",
            "datetime": dt,
            "title": title,
            "content": content,
            "endpoint": "cctv_news",
        }
        if docs.get(COLLECTION, _id) is None:
            docs.insert(COLLECTION, body)
            written += 1
    return written


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _date_range(start: str, end: str) -> list[str]:
    a = datetime.strptime(start, "%Y-%m-%d")
    b = datetime.strptime(end, "%Y-%m-%d")
    out = []
    while a <= b:
        out.append(a.strftime("%Y-%m-%d"))
        a += timedelta(days=1)
    return out


def _str(v) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v).strip()


def _make_id(src: str, datetime_str: str, title_or_content: str) -> str:
    """Deterministic _id so re-running sync upserts cleanly."""
    raw = f"{src}|{datetime_str}|{title_or_content[:120]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()
