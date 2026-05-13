# Architecture

## High-level Topology

```
┌─────────────────────┐         HTTP + SSE          ┌────────────────────────┐
│  Vue 3 Frontend     │ ─────────────────────────►  │  FastAPI Backend       │
│  (frontend/)        │                              │  (backend/)            │
│                     │ ◄─────  events stream ───── │                        │
└─────────────────────┘                              └─────────┬──────────────┘
                                                               │
                                                               │  Python in-process
                                                               ▼
                                                     ┌────────────────────────┐
                                                     │  TradingAgentsGraph    │
                                                     │  (tradingagents/)      │
                                                     │  ┌──────────────────┐  │
                                                     │  │ LangGraph nodes  │  │
                                                     │  │ + Pydantic       │  │
                                                     │  │   structured     │  │
                                                     │  │   outputs        │  │
                                                     │  └────────┬─────────┘  │
                                                     │           │            │
                                                     │           ▼            │
                                                     │  ┌──────────────────┐  │
                                                     │  │ tool routing     │  │
                                                     │  │ (interface.py)   │  │
                                                     │  └──┬───────┬───────┘  │
                                                     │     │       │          │
                                                     │     ▼       ▼          │
                                                     │  AKShare  yfinance     │
                                                     │ (A-share)  (US)        │
                                                     └────────────────────────┘
```

## Layer Responsibilities

### `tradingagents/` — Agent core

Inherited from upstream **v0.2.5** with **two surgical changes**:

1. **`dataflows/interface.py`** — `route_to_vendor` is now ticker-aware. When
   a method receives a ticker as its first arg, the router consults
   `MARKET_VENDOR_PREFERENCE` to put the right vendor first in the chain.
   For A-share / HK tickers, AKShare leads; for US tickers, yfinance leads.
2. **`graph/trading_graph.py:_resolve_benchmark`** — recognises bare 6-digit
   A-share codes (which have no exchange suffix) and uses the configured
   `a_share_benchmark_ticker` (CSI 300 by default) as the alpha baseline.

Everything else — agent prompts, structured-output schemas
(`PortfolioDecision` / `TraderProposal` / `ResearchPlan`), the 5-tier
`PortfolioRating` enum, the `bind_structured` + free-text fallback helper,
the `TradingMemoryLog` decision log, the LangGraph `checkpointer` — is
pristine upstream code. **Do not fork those files unless absolutely
necessary**: the easier we keep upstream sync, the more upstream
improvements we get for free.

### `tradingagents/dataflows/china/` — A-share data

```
china/
├── ticker_utils.py          # Market enum + detect_market(ticker) + normalisers
├── _akshare_common.py       # Lazy import + retry-with-backoff helper
├── akshare_stock.py         # get_stock_data, get_indicators
├── akshare_fundamentals.py  # get_fundamentals, get_balance_sheet, get_cashflow,
│                            #   get_income_statement, get_insider_transactions
└── akshare_news.py          # get_news (个股), get_global_news (财联社/CCTV)
```

Each provider function matches the upstream signature (same args, same
return type — a `# header\n<csv>` string), so the agents never branch on
vendor.

### `backend/` — FastAPI application

```
backend/
├── main.py                  # FastAPI factory, lifespan, CORS, router include
├── api/routes.py            # All HTTP + SSE endpoints
├── services/
│   ├── analysis_runner.py   # Spawns a worker thread per analysis;
│   │                        #   bridges LangGraph stream → asyncio.Queue
│   └── task_store.py        # In-memory dict + JSON sidecar; atomic writes
└── models/schemas.py        # Pydantic wire models
```

**Key design choices**:

- **One thread per analysis**: LangGraph's `graph.stream(...)` is sync;
  running it in the FastAPI event loop would block all other requests for
  minutes. A daemon thread per task keeps things simple without dragging in
  Celery / RQ.
- **SSE over WebSocket**: progress events are server→client only, so SSE is
  a perfect fit and `EventSource` handles reconnection for free.
- **In-memory task store with JSON sidecars**: this is a single-tenant
  local research tool. A real database would be over-engineered; losing a
  task on process restart is acceptable because the JSON sidecars are
  re-loaded from disk on the next boot via `load_existing_reports`.

### `frontend/` — Vue 3 SPA

```
frontend/
├── src/
│   ├── main.ts              # Mount Vue + Pinia + Vue Router + Element Plus
│   ├── App.vue              # Top nav + <router-view>
│   ├── router/index.ts
│   ├── stores/analysis.ts   # Pinia store; owns SSE subscription lifecycle
│   ├── api/
│   │   ├── client.ts        # axios + EventSource wrapper
│   │   └── types.ts         # Mirrors backend/models/schemas.py
│   ├── views/
│   │   ├── AnalysisView.vue # Form + (after submit) live progress
│   │   ├── ReportView.vue   # Tabs: 决策概览 / 各分析师报告 / 风控终审
│   │   ├── HistoryView.vue  # Past tasks table
│   │   └── ConfigView.vue   # Edit runtime config
│   └── components/
│       ├── AnalysisForm.vue
│       ├── ProgressTimeline.vue
│       ├── DecisionCard.vue
│       └── MarkdownReport.vue
└── vite.config.ts           # Proxies /api → http://127.0.0.1:8000 in dev
```

## Data Flow: One Analysis

```
User clicks "开始分析"
  │
  ▼
AnalysisForm.vue emits payload
  │
  ▼
useAnalysisStore.startAnalysis(req)
  │
  ├── POST /api/analysis/run             ──►  FastAPI: TaskStore.create()
  │                                            ──► AnalysisRunner.submit()
  │                                                  ──► spawns daemon thread
  │
  └── new EventSource('/api/analysis/{id}/stream')
            │
            ▼  (worker thread side, in parallel)
        for chunk in graph.stream(init_state, stream_mode='updates'):
            for node_name, delta in chunk.items():
                store.push_progress(...)  # → asyncio.Queue (thread-safe)
                final_state.update(delta)
            │
            ▼  (when graph finishes)
        store.mark_finished(report)
        SSE emits {'type': 'done', 'status': 'succeeded'}
            │
            ▼  (frontend side)
        ReportView.vue rerenders with full report
```

## Why `stream_mode='updates'` (and not the upstream default `'values'`)

Upstream's `Propagator.get_graph_args()` returns `{'stream_mode': 'values'}`.
In `values` mode each chunk is the **full state** after a node executes
(no node identity), which is fine if you only need the final state. For
**live UI progress** we need to know which node just produced output, so
the runner overrides to `'updates'` (delta-per-node), accumulating the
state ourselves into `final_state`.

This is a backend-only override; the agent layer never sees it.

## Data Storage Layout

Storage is abstracted into two narrow interfaces — `KVStore` and
`DocStore` — each backed by a pluggable backend chosen at boot:

| Interface | Default backend | Optional backend | Used by |
|-----------|-----------------|------------------|---------|
| `KVStore` (TTL-aware key/value) | File (`~/.policy_agent/kv/`) | Redis (when `REDIS_URL` set) | Vendor cache (short-lived OHLCV / news / fundamentals lookups) |
| `DocStore` (queryable JSON docs) | File (`~/.policy_agent/docs/`) | MongoDB (when `MONGODB_URL` set) | Analysis tasks/reports today; backtest runs + ETF holdings going forward |

Layout in pure-file mode:

```
~/.policy_agent/
├── kv/                                 # KV store
│   └── vendor_cache/                   # namespace
│       └── <sha1-of-key>.json          # {value, stored_at, expires_at}
└── docs/                               # Doc store
    ├── analysis_tasks/
    │   └── <sha1-of-_id>.json          # one file per task
    ├── analysis_reports/
    │   └── <sha1-of-_id>.json
    ├── backtest_runs/                  # (future)
    └── etf_holdings/                   # (future)
```

Layout when MongoDB+Redis are running (via `docker compose up -d`):

```
Redis (db 0)            MongoDB (database "policy_agent")
└── vendor_cache:*      ├── analysis_tasks
                        ├── analysis_reports
                        ├── backtest_runs    (future)
                        └── etf_holdings     (future)

~/.policy_agent/        # nothing here — both interfaces routed elsewhere
```

The agent + backend layers call `storage.kv()` / `storage.docs()`; the
factory picks the right backend on first use and caches it. Switching
between modes is a config change, not a code change.

### Why two backends (and why optional)

The original TradingAgents-CN shipped a hard dependency on MongoDB+Redis
even though most of its code paths worked without them. We invert that:
file backends are the default (zero install friction), and the optional
backends activate when you opt in by adding `MONGODB_URL` / `REDIS_URL`
to `.env`. This matters because:

* **Backtest** loops will need to query "all runs for ticker X with
  Sharpe > Y over date range Z" — MongoDB indices make that O(log n);
  scanning JSON files would be O(n).
* **ETF features** need point-in-time constituent / weight history —
  thousands of small docs per ETF — also a query workload.
* **Vendor cache during a backtest** can be hit hundreds of times for
  the same OHLCV blob — Redis at 100k req/s shrugs, the file backend
  starts to look slow.
* **For LLM-driven single-stock analysis** (the v0.1 use case), the file
  backend is plenty fast and avoids any infra setup.

### Bringing up MongoDB + Redis

```bash
docker compose up -d mongodb redis
# Add to .env:
#   MONGODB_URL=mongodb://policyagent:changeme@127.0.0.1:27017/?authSource=admin
#   REDIS_URL=redis://:changeme@127.0.0.1:6379/0
# Restart the backend.
```

The backend logs `Storage backends: kv=RedisKVStore, docs=MongoDocStore`
at startup so you can verify the swap took.

### What's cached vs. what isn't

| Layer | Cached | Why |
|-------|--------|-----|
| Vendor calls (`get_stock_data`, etc.) | Yes — file cache | Saves Tushare 积分 + AKShare round-trips on repeated analyses |
| LLM responses | **No** | Each LLM call is part of the agent's reasoning; cache-hits would defeat the multi-step debate |
| Final reports | Yes — JSON sidecar | The task store both serves the UI and replays history on backend restart |
| Memory log (decision history) | Yes — markdown append-only | Upstream's `TradingMemoryLog` — enables deferred reflection on actual returns |

### Cache key strategy

`dataflows/cache.py` keys by `sha1(method + sorted-args + sorted-kwargs)`.
This sits *above* `route_to_vendor`, so:

- A successful Tushare call for `get_stock_data("600519", "2026-04-01", "2026-04-30")`
  produces a cache entry that the **next call with the same args reads
  directly**, regardless of whether Tushare or AKShare would serve it now.
- Different args (different ticker, different date range) bypass the
  cache entirely — no false hits.

### Cache TTL philosophy

| Category | TTL | Rationale |
|----------|-----|-----------|
| `core_stock_apis` | 24h | Past-date OHLCV is immutable; today's data updates intraday but EOD is fine |
| `technical_indicators` | 24h | Derived from OHLCV |
| `fundamental_data` | 24h | Quarterly updates; daily turnover for things like PE/PB ratios |
| `news_data` | 1h | Most volatile signal — agents care about the latest |

Configurable in `DEFAULT_CONFIG["cache_ttl_hours"]` or per-call by
bypassing the cache with `cache_enabled: False`.

### Inspecting / clearing the cache

```bash
# Per-namespace stats (file backend)
python -c "from tradingagents import storage; print(storage.kv().stats())"

# Vendor cache only
python -c "from tradingagents.dataflows import cache as c; print(c.stats())"

# Wipe the vendor cache
python -c "from tradingagents.dataflows import cache as c; c.clear()"

# Which backend is active right now?
python -c "from tradingagents import storage; print(storage.describe())"
# {'kv': 'FileKVStore', 'docs': 'FileDocStore'}
```

## Known Gotchas

1. **AKShare endpoints flap**: 财经 web endpoints (东财, 新浪, 腾讯) are
   the underlying data source — they 5xx, return empty payloads, and rate
   limit unpredictably. `_akshare_common.ak_retry` wraps each call with 3
   attempts + exponential backoff. If you see "All vendors failed" in
   production, investigate whether the AKShare upstream itself is healthy
   first (`pip install -U akshare`) before debugging code.

2. **A-share leading-zero codes (`000001`)**: Python's `int("000001") == 1`
   strips the zero. Throughout the dataflows layer we treat tickers as
   **strings exclusively**; never `int(ticker)`. `safe_ticker_component()`
   in `dataflows/utils.py` enforces the format.

3. **Reflection layer is yfinance-only**: `_fetch_returns` in
   `trading_graph.py` calls `yf.Ticker(ticker).history(...)` to compute
   raw + alpha returns for the memory log. For A-share tickers this will
   silently fail (yfinance has poor / no data for `.SS` / `.SZ`). The
   Roadmap entry to switch this to AKShare is filed in [README.md](../README.md).

4. **5-tier rating in the frontend is mapped to colour, not collapsed to
   3 tiers**: A-share investors are accustomed to "买入/持有/卖出"
   trichotomy. We keep the upstream's 5-tier `Buy / Overweight / Hold /
   Underweight / Sell` because it carries genuine information for position
   sizing — `DecisionCard.vue` translates each tier into a Chinese label
   (买入/增持/持有/减持/卖出) and a colour band.
