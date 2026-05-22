<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import dayjs from 'dayjs'
import MarkdownReport from '@/components/MarkdownReport.vue'
import DecisionCard from '@/components/DecisionCard.vue'
import AnalysisBacktestCard from '@/components/AnalysisBacktestCard.vue'
import ProgressTimeline from '@/components/ProgressTimeline.vue'
import { useAnalysisStore } from '@/stores/analysis'

const route = useRoute()
const router = useRouter()
const store = useAnalysisStore()

const taskId = computed(() => route.params.taskId as string)
const activeTab = ref<'overview' | 'market' | 'fundamentals' | 'news' | 'sentiment' | 'debate'>('overview')

const isCurrentTask = computed(
  () => store.currentTask?.task_id === taskId.value,
)

async function loadIfNeeded() {
  if (isCurrentTask.value) return
  try {
    await store.loadExisting(taskId.value)
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '加载失败')
  }
}

onMounted(loadIfNeeded)
watch(taskId, loadIfNeeded)
onUnmounted(() => {
  // Keep the store populated so navigating back to history → report doesn't
  // re-fetch unnecessarily; we explicitly reset() when starting a new run.
})

function formatTs(value: string | null | undefined): string {
  if (!value) return '—'
  const d = dayjs(value)
  return d.isValid() ? d.format('YYYY-MM-DD HH:mm:ss') : value
}

const marketLabel: Record<string, string> = {
  a_share: 'A股',
  hong_kong: '港股',
  us: '美股',
  other: '未识别',
}
</script>

<template>
  <div class="page">
    <div class="report-header">
      <div>
        <h1 class="page-title" style="margin-bottom: 4px">
          {{ store.currentTask?.ticker ?? '加载中…' }}
        </h1>
        <div class="meta-row">
          <el-tag
            v-if="store.currentTask"
            size="small"
            :type="store.currentTask.market === 'us' ? 'info' : 'success'"
          >
            {{ marketLabel[store.currentTask.market] }}
          </el-tag>
          <span v-if="store.currentTask">分析日期 {{ store.currentTask.trade_date }}</span>
          <span v-if="store.currentTask">提交于 {{ formatTs(store.currentTask.created_at) }}</span>
        </div>
      </div>
      <el-button @click="router.push({ name: 'analysis' })">
        <el-icon><Plus /></el-icon>新建分析
      </el-button>
    </div>

    <el-row :gutter="16" style="margin-top: 16px">
      <el-col :span="14">
        <el-card shadow="never" class="content-card">
          <el-tabs v-model="activeTab">
            <el-tab-pane label="决策概览" name="overview">
              <DecisionCard :decision="store.currentReport?.decision" />
              <AnalysisBacktestCard
                :task="store.currentTask"
                :decision="store.currentReport?.decision"
              />
              <el-divider />
              <h3>研究经理投资计划</h3>
              <MarkdownReport
                :source="store.currentReport?.investment_plan"
                empty="尚未生成"
              />
              <el-divider />
              <h3>交易员提案</h3>
              <MarkdownReport
                :source="store.currentReport?.trader_investment_plan"
                empty="尚未生成"
              />
            </el-tab-pane>
            <el-tab-pane label="市场分析" name="market">
              <MarkdownReport :source="store.currentReport?.market_report" />
            </el-tab-pane>
            <el-tab-pane label="基本面" name="fundamentals">
              <MarkdownReport :source="store.currentReport?.fundamentals_report" />
            </el-tab-pane>
            <el-tab-pane label="新闻" name="news">
              <MarkdownReport :source="store.currentReport?.news_report" />
            </el-tab-pane>
            <el-tab-pane label="情绪" name="sentiment">
              <MarkdownReport :source="store.currentReport?.sentiment_report" />
            </el-tab-pane>
            <el-tab-pane label="风控终审" name="debate">
              <MarkdownReport
                :source="store.currentReport?.final_trade_decision"
                empty="风控辩论尚未结束"
              />
            </el-tab-pane>
          </el-tabs>
        </el-card>
      </el-col>

      <el-col :span="10">
        <ProgressTimeline
          :entries="store.progress"
          :active="store.isStreaming"
          :final-status="store.finalStatus"
        />
      </el-col>
    </el-row>

    <el-alert
      v-if="store.currentReport?.error"
      type="error"
      :closable="false"
      style="margin-top: 16px"
    >
      <template #title>分析失败</template>
      <pre style="white-space: pre-wrap; max-height: 240px; overflow: auto">{{
        store.currentReport.error
      }}</pre>
    </el-alert>
  </div>
</template>

<style scoped>
.report-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
}

.meta-row {
  color: #6b7280;
  font-size: 13px;
  display: flex;
  align-items: center;
  gap: 12px;
}

.content-card {
  border: 1px solid #e5e7eb;
  min-height: 480px;
}
</style>
