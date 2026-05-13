import axios from 'axios'
import type {
  AnalysisReport,
  AnalysisRequest,
  AnalysisTask,
  ConfigPayload,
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
