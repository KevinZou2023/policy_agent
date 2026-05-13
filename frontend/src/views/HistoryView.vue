<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import dayjs from 'dayjs'
import { api } from '@/api/client'
import type { AnalysisTask } from '@/api/types'

const router = useRouter()
const tasks = ref<AnalysisTask[]>([])
const loading = ref(false)

async function refresh() {
  loading.value = true
  try {
    tasks.value = await api.listAnalyses(100)
  } finally {
    loading.value = false
  }
}

onMounted(refresh)

function open(taskId: string) {
  router.push({ name: 'analysis-detail', params: { taskId } })
}

function statusType(status: string): 'success' | 'info' | 'warning' | 'danger' {
  if (status === 'succeeded') return 'success'
  if (status === 'running') return 'warning'
  if (status === 'failed') return 'danger'
  return 'info'
}

function statusLabel(status: string): string {
  return ({ pending: '排队', running: '运行中', succeeded: '完成', failed: '失败' } as Record<string, string>)[status] ?? status
}

const marketLabel: Record<string, string> = {
  a_share: 'A股',
  hong_kong: '港股',
  us: '美股',
  other: '未识别',
}

function formatTs(value: string | null | undefined): string {
  if (!value) return '—'
  const d = dayjs(value)
  return d.isValid() ? d.format('YYYY-MM-DD HH:mm:ss') : value
}
</script>

<template>
  <div class="page">
    <div class="header-row">
      <h1 class="page-title">历史记录</h1>
      <el-button @click="refresh" :loading="loading">
        <el-icon><Refresh /></el-icon>刷新
      </el-button>
    </div>

    <el-card shadow="never">
      <el-table
        :data="tasks"
        v-loading="loading"
        empty-text="暂无分析记录"
        @row-click="(row: AnalysisTask) => open(row.task_id)"
        style="cursor: pointer"
      >
        <el-table-column prop="ticker" label="标的" width="160" />
        <el-table-column label="市场" width="100">
          <template #default="{ row }: { row: AnalysisTask }">
            <el-tag :type="row.market === 'us' ? 'info' : 'success'" size="small">
              {{ marketLabel[row.market] }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="trade_date" label="日期" width="120" />
        <el-table-column label="状态" width="120">
          <template #default="{ row }: { row: AnalysisTask }">
            <el-tag :type="statusType(row.status)" size="small">
              {{ statusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="提交时间" width="180">
          <template #default="{ row }: { row: AnalysisTask }">
            {{ formatTs(row.created_at) }}
          </template>
        </el-table-column>
        <el-table-column label="完成时间" width="180">
          <template #default="{ row }: { row: AnalysisTask }">
            {{ formatTs(row.finished_at) }}
          </template>
        </el-table-column>
        <el-table-column label="任务 ID">
          <template #default="{ row }: { row: AnalysisTask }">
            <span style="font-family: monospace; color: #6b7280">{{ row.task_id }}</span>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<style scoped>
.header-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}
.page-title {
  margin: 0;
}
</style>
