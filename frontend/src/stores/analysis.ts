import { defineStore } from 'pinia'
import { ref } from 'vue'
import { api, subscribeProgress } from '@/api/client'
import type { AnalysisReport, AnalysisRequest, AnalysisTask, SSEEvent } from '@/api/types'

interface ProgressEntry {
  message: string
  node: string | null
  ts: string
}

export const useAnalysisStore = defineStore('analysis', () => {
  const currentTask = ref<AnalysisTask | null>(null)
  const currentReport = ref<AnalysisReport | null>(null)
  const progress = ref<ProgressEntry[]>([])
  const isStreaming = ref(false)
  const finalStatus = ref<'pending' | 'running' | 'succeeded' | 'failed' | null>(null)

  let unsub: (() => void) | null = null

  function reset() {
    if (unsub) {
      unsub()
      unsub = null
    }
    currentTask.value = null
    currentReport.value = null
    progress.value = []
    isStreaming.value = false
    finalStatus.value = null
  }

  async function startAnalysis(req: AnalysisRequest): Promise<AnalysisTask> {
    reset()
    const task = await api.runAnalysis(req)
    currentTask.value = task
    finalStatus.value = task.status
    attachStream(task.task_id)
    return task
  }

  function attachStream(taskId: string) {
    isStreaming.value = true
    unsub = subscribeProgress(taskId, async (event: SSEEvent) => {
      if (event.type === 'progress') {
        progress.value.push({
          message: event.message,
          node: event.node,
          ts: event.ts ?? new Date().toISOString(),
        })
      } else if (event.type === 'done') {
        finalStatus.value = event.status
        isStreaming.value = false
        // Pull the final report and refresh the task snapshot.
        try {
          const [task, report] = await Promise.all([
            api.getTask(taskId),
            api.getReport(taskId),
          ])
          currentTask.value = task
          currentReport.value = report
        } catch (err) {
          console.error('Failed to fetch report after done event', err)
        }
      } else if (event.type === 'error') {
        finalStatus.value = 'failed'
        isStreaming.value = false
      }
    })
  }

  /**
   * Resume monitoring an existing task (e.g. when a deep-link to a running
   * task is opened). Pulls the current snapshot then starts streaming new
   * events; the SSE subscriber on the backend replays accumulated progress
   * so we don't miss messages that fired before this client connected.
   */
  async function loadExisting(taskId: string) {
    reset()
    const task = await api.getTask(taskId)
    currentTask.value = task
    finalStatus.value = task.status
    progress.value = task.progress_messages.map((m) => ({
      message: m,
      node: null,
      ts: '',
    }))
    if (task.status === 'pending' || task.status === 'running') {
      attachStream(taskId)
    } else {
      try {
        currentReport.value = await api.getReport(taskId)
      } catch (err) {
        console.warn('No report yet for task', taskId, err)
      }
    }
  }

  return {
    currentTask,
    currentReport,
    progress,
    isStreaming,
    finalStatus,
    startAnalysis,
    loadExisting,
    reset,
  }
})
