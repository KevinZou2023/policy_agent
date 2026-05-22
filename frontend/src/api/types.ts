// Mirrors backend/models/schemas.py. Keep in sync by hand for now; if the
// surface grows we should switch to OpenAPI codegen.

export type Market = 'a_share' | 'hong_kong' | 'us' | 'other'

export type AnalystKey = 'market' | 'social' | 'news' | 'fundamentals'

export type AnalysisStatus = 'pending' | 'running' | 'succeeded' | 'failed'

export interface AnalysisRequest {
  ticker: string
  trade_date: string
  selected_analysts: AnalystKey[]
  llm_provider?: string | null
  deep_think_llm?: string | null
  quick_think_llm?: string | null
  max_debate_rounds?: number | null
  max_risk_discuss_rounds?: number | null
  output_language?: string | null
}

export interface AnalysisTask {
  task_id: string
  ticker: string
  trade_date: string
  market: Market
  status: AnalysisStatus
  created_at: string
  started_at?: string | null
  finished_at?: string | null
  error?: string | null
  current_node?: string | null
  progress_messages: string[]
}

export interface FinalDecision {
  rating?: string | null
  raw_text: string
  price_target?: number | null
  time_horizon?: string | null
}

export interface AnalysisReport {
  task_id: string
  ticker: string
  trade_date: string
  market: Market
  status: AnalysisStatus
  market_report?: string | null
  sentiment_report?: string | null
  news_report?: string | null
  fundamentals_report?: string | null
  investment_plan?: string | null
  trader_investment_plan?: string | null
  final_trade_decision?: string | null
  decision?: FinalDecision | null
  error?: string | null
}

export interface ConfigPayload {
  llm_provider: string
  deep_think_llm: string
  quick_think_llm: string
  backend_url?: string | null
  output_language: string
  max_debate_rounds: number
  max_risk_discuss_rounds: number
  google_thinking_level?: string | null
  openai_reasoning_effort?: string | null
  anthropic_effort?: string | null
}

export interface ProvidersMeta {
  providers: string[]
  models: Record<string, Record<string, { label: string; value: string }[]>>
}

export type SSEEvent =
  | { type: 'progress'; node: string | null; message: string; ts?: string }
  | { type: 'done'; status: AnalysisStatus }
  | { type: 'error'; message: string }

// ---------------------------------------------------------------------------
// ETF
// ---------------------------------------------------------------------------

export interface EtfSyncRequest {
  ts_code: string
  basic?: boolean
  daily?: boolean
  nav?: boolean
  constituents?: boolean
  holdings?: boolean
  start_date?: string | null
  end_date?: string | null
  trade_date?: string | null
  period?: string | null
}

export interface EtfSyncResult {
  collection: string
  source?: string | null
  written: number
}

export interface EtfSyncResponse {
  ts_code: string
  results: EtfSyncResult[]
}

export interface EtfBasic {
  ts_code: string
  name?: string | null
  list_date?: string | null
  fund_type?: string | null
  benchmark?: string | null
  source?: string | null
}

export interface EtfDailyBar {
  trade_date: string
  open?: number | null
  high?: number | null
  low?: number | null
  close?: number | null
  pre_close?: number | null
  vol?: number | null
  amount?: number | null
  pct_chg?: number | null
}

export interface EtfNavPoint {
  nav_date: string
  unit_nav?: number | null
  accum_nav?: number | null
}

// ---------------------------------------------------------------------------
// Backtest
// ---------------------------------------------------------------------------

export type CostPreset = 'etf' | 'etf_t0' | 'stock'

export interface BacktestRunRequest {
  strategy: 'buy_and_hold'
  ticker: string
  start_date: string
  end_date: string
  starting_cash: number
  costs: CostPreset
  slippage_bps?: number
  liquidate_at_end?: boolean
  forbid_limit_up_down?: boolean
}

export interface BacktestMetrics {
  total_return: number
  cagr: number
  sharpe: number
  sortino: number
  max_drawdown: number
  win_rate: number
  trade_count: number
  days: number
  total_fees: number
  turnover: number
  average_exposure: number
  max_exposure: number
  calmar: number
  drawdown_days: number
  alpha: number
  benchmark_return: number
  info_ratio: number
  beta: number
}

export interface BacktestTrade {
  seq: number
  date: string
  ts_code: string
  side: string
  shares: number
  price: number
  commission: number
  stamp_duty: number
  realized_pnl: number
  reason: string
}

export interface BacktestEquityPoint {
  date: string
  equity: number
  cash: number
}

export interface BacktestRunSummary {
  run_id: string
  ticker: string
  strategy: string
  start_date: string
  end_date: string
  starting_cash: number
  status: string
  created_at?: string | null
  metrics: BacktestMetrics
  trades_count: number
  equity_points: number
  error?: string | null
  params?: Record<string, any>
  demo_only?: boolean
}

export interface BacktestRunDetail {
  summary: BacktestRunSummary
  trades: BacktestTrade[]
  equity_curve: BacktestEquityPoint[]
}

export interface BacktestFromAnalysisRequest {
  task_id: string
  hold_days: number
  starting_cash?: number
  costs?: CostPreset
}

// ---- Research / rolling decisions --------------------------------------

export type Rating = 'Buy' | 'Overweight' | 'Hold' | 'Underweight' | 'Sell'

export interface DailyDecision {
  ticker: string
  trade_date: string
  rating: Rating
  source?: string
  task_id?: string | null
  decision_run_id?: string | null
  confidence?: number | null
  horizon_days?: number | null
  raw_decision?: string | null
  note?: string | null
  demo_only?: boolean
}

export interface DecisionRun {
  run_id: string
  ticker: string
  start_date: string
  end_date: string
  frequency: string
  analysts: string[]
  strict: boolean
  demo_only: boolean
  status: string
  created_at?: string | null
  finished_at?: string | null
  llm_provider?: string | null
  deep_think_llm?: string | null
  quick_think_llm?: string | null
  decision_count: number
  error_count: number
  warnings: string[]
}

export interface DecisionsIngestRequest {
  decisions: DailyDecision[]
  replace?: boolean
}

export interface DecisionsIngestResponse {
  written: number
  tickers: string[]
  date_range?: { start: string; end: string } | null
}

export interface BacktestRollingRequest {
  decision_run_id?: string | null
  ticker?: string | null
  start_date?: string | null
  end_date?: string | null
  starting_cash?: number
  costs?: CostPreset
  rebalance_threshold?: number
  slippage_bps?: number
  liquidate_at_end?: boolean
  forbid_limit_up_down?: boolean
}

// ---- Batch run (auto AI replay) ----------------------------------------

export type BatchFrequency = 'daily' | 'weekly'

export interface BatchRunRequest {
  ticker: string
  start_date: string
  end_date: string
  frequency: BatchFrequency
  analysts?: AnalystKey[]
  strict?: boolean
  llm_provider?: string | null
  deep_think_llm?: string | null
  quick_think_llm?: string | null
}

export interface BatchRunStatus {
  job_id: string
  ticker: string
  start_date: string
  end_date: string
  frequency: BatchFrequency
  analysts: string[]
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  created_at?: string | null
  started_at?: string | null
  finished_at?: string | null
  current_date?: string | null
  completed: number
  total: number
  ratings: Record<string, string>
  errors: { date: string; error: string }[]
  warnings: string[]
  strict: boolean
  demo_only: boolean
}
