import axios from 'axios'
import type {
  AnalysisReport,
  AnalysisRequest,
  AnalysisTask,
  BacktestFromAnalysisRequest,
  BacktestRollingRequest,
  BacktestRunDetail,
  BacktestRunRequest,
  BacktestRunSummary,
  BatchRunRequest,
  BatchRunStatus,
  DailyDecision,
  DecisionRun,
  DecisionsIngestRequest,
  DecisionsIngestResponse,
  ConfigPayload,
  EtfBasic,
  EtfDailyBar,
  EtfNavPoint,
  EtfSyncRequest,
  EtfSyncResponse,
  ProvidersMeta,
  SSEEvent,
} from './types'

const http = axios.create({
  baseURL: '',
  timeout: 30_000,
})

export const api = {
  async runAnalysis(req: AnalysisRequest): Promise<AnalysisTask> {
    const { data } = await http.post<AnalysisTask>('/api/analysis/run', req)
    return data
  },

  async getTask(taskId: string): Promise<AnalysisTask> {
    const { data } = await http.get<AnalysisTask>(`/api/analysis/${taskId}`)
    return data
  },

  async getReport(taskId: string): Promise<AnalysisReport> {
    const { data } = await http.get<AnalysisReport>(`/api/analysis/${taskId}/report`)
    return data
  },

  async listAnalyses(limit = 50): Promise<AnalysisTask[]> {
    const { data } = await http.get<AnalysisTask[]>('/api/analysis', {
      params: { limit },
    })
    return data
  },

  async getConfig(): Promise<ConfigPayload> {
    const { data } = await http.get<ConfigPayload>('/api/config')
    return data
  },

  async updateConfig(payload: ConfigPayload): Promise<ConfigPayload> {
    const { data } = await http.post<ConfigPayload>('/api/config', payload)
    return data
  },

  async getProviders(): Promise<ProvidersMeta> {
    const { data } = await http.get<ProvidersMeta>('/api/meta/providers')
    return data
  },

  async detectMarket(ticker: string): Promise<{ ticker: string; market: string }> {
    const { data } = await http.get('/api/meta/market', { params: { ticker } })
    return data
  },

  // --- ETF ---------------------------------------------------------------

  async etfSync(req: EtfSyncRequest): Promise<EtfSyncResponse> {
    // Sync may take 30-90s when several endpoints are requested at once.
    const { data } = await http.post<EtfSyncResponse>('/api/etf/sync', req, {
      timeout: 180_000,
    })
    return data
  },

  async etfBasic(limit = 200): Promise<EtfBasic[]> {
    const { data } = await http.get<EtfBasic[]>('/api/etf/basic', { params: { limit } })
    return data
  },

  async etfDaily(tsCode: string, start?: string, end?: string): Promise<EtfDailyBar[]> {
    const { data } = await http.get<EtfDailyBar[]>(`/api/etf/${tsCode}/daily`, {
      params: { start, end },
    })
    return data
  },

  async etfNav(tsCode: string, start?: string, end?: string): Promise<EtfNavPoint[]> {
    const { data } = await http.get<EtfNavPoint[]>(`/api/etf/${tsCode}/nav`, {
      params: { start, end },
    })
    return data
  },

  // --- Backtest ----------------------------------------------------------

  async runBacktest(req: BacktestRunRequest): Promise<BacktestRunDetail> {
    const { data } = await http.post<BacktestRunDetail>('/api/backtest/run', req, {
      timeout: 120_000,
    })
    return data
  },

  async runBacktestFromAnalysis(req: BacktestFromAnalysisRequest): Promise<BacktestRunDetail> {
    const { data } = await http.post<BacktestRunDetail>('/api/backtest/from-analysis', req, {
      timeout: 120_000,
    })
    return data
  },

  async runRollingBacktest(req: BacktestRollingRequest): Promise<BacktestRunDetail> {
    const { data } = await http.post<BacktestRunDetail>('/api/backtest/rolling', req, {
      timeout: 120_000,
    })
    return data
  },

  // --- Research (decision timeline) -------------------------------------

  async ingestDecisions(req: DecisionsIngestRequest): Promise<DecisionsIngestResponse> {
    const { data } = await http.post<DecisionsIngestResponse>('/api/research/decisions', req)
    return data
  },

  async ingestDecisionsFromAnalyses(taskIds: string[]): Promise<DecisionsIngestResponse> {
    const { data } = await http.post<DecisionsIngestResponse>(
      '/api/research/decisions/from-analyses',
      taskIds,
    )
    return data
  },

  async listDecisions(ticker: string, start?: string, end?: string): Promise<DailyDecision[]> {
    const { data } = await http.get<DailyDecision[]>(`/api/research/decisions/${ticker}`, {
      params: { start, end },
    })
    return data
  },

  async deleteDecision(ticker: string, tradeDate: string): Promise<void> {
    await http.delete(`/api/research/decisions/${ticker}/${tradeDate}`)
  },

  // --- Batch AI run (historical replay) ---------------------------------

  async startBatchRun(req: BatchRunRequest): Promise<BatchRunStatus> {
    const { data } = await http.post<BatchRunStatus>('/api/research/batch-run', req)
    return data
  },

  async getBatchRun(jobId: string): Promise<BatchRunStatus> {
    const { data } = await http.get<BatchRunStatus>(`/api/research/batch-run/${jobId}`)
    return data
  },

  async cancelBatchRun(jobId: string): Promise<BatchRunStatus> {
    const { data } = await http.post<BatchRunStatus>(`/api/research/batch-run/${jobId}/cancel`)
    return data
  },

  async listBacktestRuns(ticker?: string, limit = 50): Promise<BacktestRunSummary[]> {
    const { data } = await http.get<BacktestRunSummary[]>('/api/backtest/runs', {
      params: { ticker, limit },
    })
    return data
  },

  async getBacktestRun(runId: string): Promise<BacktestRunDetail> {
    const { data } = await http.get<BacktestRunDetail>(`/api/backtest/runs/${runId}`)
    return data
  },

  // --- Decision runs (frozen sets, persisted) ---------------------------

  async listDecisionRuns(ticker?: string, limit = 50): Promise<DecisionRun[]> {
    const { data } = await http.get<DecisionRun[]>('/api/research/runs', {
      params: { ticker, limit },
    })
    return data
  },

  async getDecisionRun(runId: string): Promise<DecisionRun> {
    const { data } = await http.get<DecisionRun>(`/api/research/runs/${runId}`)
    return data
  },

  async getDecisionRunDecisions(runId: string): Promise<DailyDecision[]> {
    const { data } = await http.get<DailyDecision[]>(`/api/research/runs/${runId}/decisions`)
    return data
  },
}

/**
 * Subscribe to the SSE progress stream for a task. Returns a cleanup function
 * the caller invokes on unmount or when the analysis is done.
 *
 * EventSource is preferred over fetch+ReadableStream because the browser
 * handles reconnection, line-buffering, and ``data:``-prefix parsing for us.
 */
export function subscribeProgress(
  taskId: string,
  onEvent: (event: SSEEvent) => void,
): () => void {
  const url = `/api/analysis/${taskId}/stream`
  const source = new EventSource(url)

  source.onmessage = (e) => {
    if (!e.data) return
    try {
      const parsed = JSON.parse(e.data) as SSEEvent
      onEvent(parsed)
      if (parsed.type === 'done' || parsed.type === 'error') {
        source.close()
      }
    } catch (err) {
      console.error('Failed to parse SSE payload', err, e.data)
    }
  }

  source.onerror = () => {
    // EventSource auto-reconnects; only close on hard failure to avoid
    // re-running progress through the replay logic on every transient hiccup.
    if (source.readyState === EventSource.CLOSED) {
      onEvent({ type: 'error', message: 'SSE connection closed' })
    }
  }

  return () => source.close()
}
