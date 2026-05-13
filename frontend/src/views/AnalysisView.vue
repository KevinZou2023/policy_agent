<script setup lang="ts">
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import AnalysisForm from '@/components/AnalysisForm.vue'
import ProgressTimeline from '@/components/ProgressTimeline.vue'
import { useAnalysisStore } from '@/stores/analysis'
import type { AnalysisRequest } from '@/api/types'

const router = useRouter()
const store = useAnalysisStore()

async function handleSubmit(request: AnalysisRequest) {
  try {
    const task = await store.startAnalysis(request)
    ElMessage.success(`已提交任务 ${task.task_id}`)
    // Navigate to the report view; ReportView listens to the same store and
    // will keep showing live progress until the run finishes.
    router.push({ name: 'analysis-detail', params: { taskId: task.task_id } })
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '提交失败')
  }
}
</script>

<template>
  <div class="page">
    <h1 class="page-title">新建股票分析</h1>
    <p class="page-subtitle">
      多智能体协作（市场 / 基本面 / 新闻 / 情绪 → 多空辩论 → 风控 → 组合经理）。
      A 股 / 港股自动走 AKShare，美股走 yfinance。
    </p>

    <AnalysisForm @submit="handleSubmit" />

    <div v-if="store.progress.length" style="margin-top: 24px">
      <ProgressTimeline
        :entries="store.progress"
        :active="store.isStreaming"
        :final-status="store.finalStatus"
      />
    </div>
  </div>
</template>
