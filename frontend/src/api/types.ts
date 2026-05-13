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
