# A-Share Integration Notes

How the AKShare provider plugs into the upstream framework, and what to
watch for when extending it.

## The Vendor System (upstream)

Upstream models data sources as a 2-D table:

```python
# tradingagents/dataflows/interface.py
VENDOR_METHODS = {
    "get_stock_data": {
        "yfinance":      <impl>,
        "alpha_vantage": <impl>,
        "akshare":       <impl>,   # ← we added this
    },
    "get_fundamentals": { ... },
    ...
}
```

Each agent calls the **abstract** method (`get_stock_data`, `get_news`,
etc.); the abstract method calls `route_to_vendor(method, *args, **kwargs)`,
which composes a vendor chain and walks it.

Adding a new vendor means:

1. Implementing each method with the upstream signature
2. Registering the implementation in `VENDOR_METHODS`
3. (Optionally) declaring market preference in `MARKET_VENDOR_PREFERENCE`

## What's in `tradingagents/dataflows/china/`

| File | Methods | Notes |
|------|---------|-------|
| `ticker_utils.py` | `detect_market`, `normalize_for_akshare`, `normalize_for_yfinance`, `normalize_for_hk` | Pure functions — no network |
| `_akshare_common.py` | `get_akshare`, `ak_retry`, `format_csv_with_header` | Lazy import + retry helper |
| `akshare_stock.py` | `get_stock_data`, `get_indicators` | Uses `stockstats` for indicators |
| `akshare_fundamentals.py` | `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement`, `get_insider_transactions` | Insider = 龙虎榜 (Dragon-Tiger list) |
| `akshare_news.py` | `get_news`, `get_global_news` | News = 个股新闻; Global = 财联社 + CCTV |

## Ticker Detection Rules

`detect_market(ticker)` runs a regex pipeline:

```
^\d{6}(?:\.(SS|SH|SZ|BJ))?$  → A_SHARE
  └─ then classify by leading digit:
       6/9       → Shanghai
       0/2/3     → Shenzhen
       4/8       → Beijing
       (else)    → OTHER

^\d{4,5}\.HK$                  → HONG_KONG

(anything else, including AAPL, BRK.B, TSM)
                              → US (yfinance handles non-US suffixes too)
```

Examples:

| Input          | Market       | AKShare-normalised | yfinance-normalised |
|----------------|--------------|--------------------|---------------------|
| `000001`       | A_SHARE      | `000001`           | `000001.SZ`         |
| `600519.SS`    | A_SHARE      | `600519`           | `600519.SS`         |
| `688981`       | A_SHARE      | `688981`           | `688981.SS`         |
| `0700.HK`      | HONG_KONG    | `00700`            | `0700.HK`           |
| `AAPL`         | US           | (raises)           | `AAPL`              |
| `BRK.B`        | US           | (raises)           | `BRK.B`             |

## Routing Table

```python
# tradingagents/dataflows/interface.py
MARKET_VENDOR_PREFERENCE = {
    Market.A_SHARE:   ["akshare", "yfinance"],
    Market.HONG_KONG: ["akshare", "yfinance"],
    Market.US:        ["yfinance", "alpha_vantage"],
    Market.OTHER:     ["yfinance", "alpha_vantage"],
}
```

`_build_vendor_chain` composes the actual chain:

1. Tool-level config override (`tool_vendors[method]`) — wins if set
2. Market preference (above) — only when ticker is identifiable
3. Category-level config (`data_vendors[category]`) — global default
4. Any remaining vendors registered for the method — backstop

This means a user explicitly setting `tool_vendors["get_news"] = "yfinance"`
will get yfinance even for A-share tickers, but the default behaviour is
"do the right thing automatically".

## Endpoints Used

### Stock OHLCV
- A-share: `ak.stock_zh_a_hist(symbol, period='daily', adjust='qfq')`
- HK:       `ak.stock_hk_hist(symbol, period='daily', adjust='qfq')`
- Forward-adjusted (前复权) by default — matches what most trading
  platforms display.

### Fundamentals overview
- `ak.stock_individual_info_em(symbol)` — basic listing info, sector, etc.
- `ak.stock_a_indicator_lg(symbol)` — daily PE/PB/PS/dividend yield series

### Financial statements
- `ak.stock_balance_sheet_by_report_em(symbol=PREFIXED)` — note the SH/SZ/BJ
  prefix that AKShare requires for the `_by_report_em` endpoints
- `ak.stock_cash_flow_sheet_by_report_em(...)`
- `ak.stock_profit_sheet_by_report_em(...)`

### News
- `ak.stock_news_em(symbol)` — 个股新闻 / 公告 (Eastmoney)
- `ak.stock_zh_a_alerts_cls()` — 财联社电报 (Cailianshe newswire)
- `ak.news_cctv(date=YYYYMMDD)` — 新闻联播财经摘要 (state media macro recap)

### Insider proxy
- `ak.stock_lhb_stock_detail_em(symbol)` — 龙虎榜 (Dragon-Tiger list).
  This is the closest A-share analogue to insider transactions: it captures
  the top 5 buying / selling brokerage seats whenever a stock triggers
  exchange abnormal-trading thresholds. Not a 1:1 substitute, but the most
  informative free signal we have without paid data.

## Error Handling Philosophy

AKShare scrapes public web endpoints. Failures fall into three buckets:

| Failure mode                     | What we do |
|----------------------------------|------------|
| Transient (5xx, conn reset)      | `ak_retry` — 3 attempts, exponential backoff |
| Endpoint returned empty payload  | `empty_response("...")` — informative message; LLM understands |
| Endpoint structure changed (AKShare update) | Caught at the `rename({...})` step; raise so we notice |
| `akshare` not installed          | `RuntimeError` from `get_akshare()` with install instructions |

The vendor router (`route_to_vendor`) treats any exception as "try the next
vendor" so an AKShare hiccup degrades to a yfinance attempt with the
suffixed ticker. yfinance's A-share data is sparse but better than nothing.

## Testing

```bash
# Pure function tests (no network)
python -c "
from tradingagents.dataflows.china.ticker_utils import detect_market, Market
assert detect_market('000001') == Market.A_SHARE
assert detect_market('AAPL') == Market.US
print('OK')
"

# Live network test (requires akshare installed + internet)
python -c "
from tradingagents.dataflows.china.akshare_stock import get_stock_data
out = get_stock_data('000001', '2026-04-01', '2026-04-30')
print(out[:600])
"

# End-to-end via the abstract interface
python -c "
from tradingagents.dataflows.interface import route_to_vendor
out = route_to_vendor('get_stock_data', '600519', '2026-04-01', '2026-04-30')
print(out[:400])
"
```

## Adding Tushare or BaoStock as a Backup

Pattern:

1. Create `tradingagents/dataflows/china/tushare_stock.py` with the same
   function signatures as `akshare_stock.py`
2. Append `"tushare"` to `VENDOR_LIST` and add the impl to `VENDOR_METHODS`
3. Update `MARKET_VENDOR_PREFERENCE`:
   ```python
   Market.A_SHARE: ["akshare", "tushare", "baostock", "yfinance"],
   ```
4. Tushare needs `TUSHARE_TOKEN` env var; document it in `.env.example`

That's it — the agent layer never knew about it.

## Things That Look Tempting But Don't Do

- **Don't fork the upstream agent files** to add Chinese prompts. Use
  `output_language: "Simplified Chinese"` (already the default in this
  fork). The `get_language_instruction()` helper in upstream's
  `agents/utils/agent_utils.py` injects the language directive into every
  agent's prompt without us having to maintain Chinese versions.

- **Don't add a "China-specific Sentiment Analyst"**. The upstream
  Sentiment Analyst already calls `get_news` which routes to AKShare for
  A-share tickers — same pipeline, no fork.

- **Don't normalise tickers at the agent layer**. Tickers stay opaque
  strings throughout the agent + graph layer; only the dataflows layer
  normalises (and only at the moment of calling AKShare).
