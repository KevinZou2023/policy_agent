<script setup lang="ts">
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import dayjs from 'dayjs'
import { api } from '@/api/client'
import type {
  AnalysisTask,
  AnalystKey,
  BacktestRunDetail,
  BacktestRunRequest,
  BacktestRunSummary,
  BatchFrequency,
  BatchRunStatus,
  CostPreset,
  DailyDecision,
  DecisionRun,
  Rating,
} from '@/api/types'
import EquityChart from '@/components/EquityChart.vue'

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

type Tab = 'rolling' | 'free'
const activeTab = ref<Tab>('rolling')

const costsOptions: { value: CostPreset; label: string }[] = [
  { value: 'etf', label: 'ETF (T+1, 万0.5, 无印花税)' },
  { value: 'etf_t0', label: '跨境/商品 ETF (T+0)' },
  { value: 'stock', label: '股票 (T+1, 万3 + 印花税)' },
]

const ratingOptions: { value: Rating; label: string; type: 'success' | 'info' | 'warning' | 'danger' }[] = [
  { value: 'Buy', label: '买入', type: 'success' },
  { value: 'Overweight', label: '增持', type: 'success' },
  { value: 'Hold', label: '持有', type: 'info' },
  { value: 'Underweight', label: '减持', type: 'warning' },
  { value: 'Sell', label: '卖出', type: 'danger' },
]

const RATING_PRESET: Record<Rating, { label: string; type: 'success' | 'info' | 'warning' | 'danger' }> = {
  Buy: { label: '买入', type: 'success' },
  Overweight: { label: '增持', type: 'success' },
  Hold: { label: '持有', type: 'info' },
  Underweight: { label: '减持', type: 'warning' },
  Sell: { label: '卖出', type: 'danger' },
}

// ---------------------------------------------------------------------------
// Rolling tab — decision timeline + run
// ---------------------------------------------------------------------------

const rolling = reactive({
  ticker: '510300.SH',
  start_date: '2026-03-01',
  end_date: '2026-04-30',
  starting_cash: 1_000_000,
  costs: 'etf' as CostPreset,
  rebalance_threshold: 0.02,
  slippage_bps: 0,
  liquidate_at_end: false,
  forbid_limit_up_down: true,
})

const decisions = ref<DailyDecision[]>([])
const decisionsLoading = ref(false)

const newRow = reactive<Partial<DailyDecision>>({
  trade_date: '',
  rating: 'Buy',
})

async function loadDecisions() {
  if (!rolling.ticker) return
  decisionsLoading.value = true
  try {
    decisions.value = await api.listDecisions(
      rolling.ticker,
      rolling.start_date,
      rolling.end_date,
    )
  } finally {
    decisionsLoading.value = false
  }
}

watch(() => rolling.ticker, loadDecisions)
onMounted(loadDecisions)

async function addRow() {
  if (!newRow.trade_date || !newRow.rating) {
    ElMessage.warning('日期 + 评级 都要填')
    return
  }
  try {
    const resp = await api.ingestDecisions({
      decisions: [
        {
          ticker: rolling.ticker,
          trade_date: newRow.trade_date as string,
          rating: newRow.rating as Rating,
          source: 'manual',
        },
      ],
      replace: false,
    })
    ElMessage.success(`已添加 (${resp.written} 条)`)
    newRow.trade_date = ''
    await loadDecisions()
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '添加失败')
  }
}

async function deleteRow(row: DailyDecision) {
  try {
    await ElMessageBox.confirm(
      `删除 ${row.ticker} ${row.trade_date} 的 ${row.rating} 决策？`,
      '确认',
      { type: 'warning' },
    )
  } catch {
    return
  }
  try {
    await api.deleteDecision(row.ticker, row.trade_date)
    await loadDecisions()
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '删除失败')
  }
}

const importTaskIds = ref('')
const importing = ref(false)

async function importFromAnalyses() {
  const ids = importTaskIds.value
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter(Boolean)
  if (!ids.length) {
    ElMessage.warning('粘贴一或多个 analysis task_id（空格/逗号分隔）')
    return
  }
  importing.value = true
  try {
    const resp = await api.ingestDecisionsFromAnalyses(ids)
    ElMessage.success(`从 ${ids.length} 份分析导入了 ${resp.written} 条决策`)
    importTaskIds.value = ''
    await loadDecisions()
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '导入失败')
  } finally {
    importing.value = false
  }
}

// Seed demo timeline (for new users to see something running before they
// have real analyses persisted).
// ---- AI batch run (replay history) ------------------------------------

const batchDialog = ref(false)
const batchForm = reactive({
  frequency: 'weekly' as BatchFrequency,
  // Default to market only — the other analysts use data sources without a
  // point-in-time cutoff (Tushare fundamentals, news, akshare valuation),
  // so including them in a historical replay leaks future information.
  analysts: ['market'] as AnalystKey[],
  strict: true,
})
const analystOptions: { value: AnalystKey; label: string }[] = [
  { value: 'market', label: '市场分析师' },
  { value: 'fundamentals', label: '基本面分析师' },
  { value: 'news', label: '新闻分析师' },
  { value: 'social', label: '情绪分析师' },
]
const batchJob = ref<BatchRunStatus | null>(null)
let batchTimer: number | null = null

async function openBatchDialog() {
  batchDialog.value = true
}

async function startBatch() {
  if (!rolling.ticker || !rolling.start_date || !rolling.end_date) {
    ElMessage.warning('先在上方表单填好 ticker 和区间')
    return
  }
  if (batchForm.analysts.length === 0) {
    ElMessage.warning('至少选一个分析师')
    return
  }
  try {
    const job = await api.startBatchRun({
      ticker: rolling.ticker,
      start_date: rolling.start_date,
      end_date: rolling.end_date,
      frequency: batchForm.frequency,
      analysts: batchForm.analysts,
      strict: batchForm.strict,
    })
    batchJob.value = job
    batchDialog.value = false
    startPolling(job.job_id)
    ElMessage.info(`已启动 AI 批跑 (${job.total} 个日期, ${batchForm.frequency})`)
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '启动失败')
  }
}

function startPolling(jobId: string) {
  stopPolling()
  const tick = async () => {
    try {
      const status = await api.getBatchRun(jobId)
      batchJob.value = status
      if (['completed', 'failed', 'cancelled'].includes(status.status)) {
        stopPolling()
        // Refresh both the frozen-run list (new run just landed) and the
        // by-window timeline view.
        await Promise.all([loadDecisions(), refreshDecisionRuns()])
        // Auto-select the just-finished run so the user can immediately backtest it.
        if (status.status === 'completed') {
          selectedDecisionRun.value = jobId
          await pickDecisionRun(jobId)
        }
        ElMessage.success(`AI 批跑结束: ${status.status} (${Object.keys(status.ratings).length} 条评级)`)
      }
    } catch (err) {
      console.warn('batch poll failed', err)
    }
  }
  tick()
  batchTimer = window.setInterval(tick, 3000)
}

function stopPolling() {
  if (batchTimer != null) {
    clearInterval(batchTimer)
    batchTimer = null
  }
}

async function cancelBatch() {
  if (!batchJob.value) return
  try {
    const updated = await api.cancelBatchRun(batchJob.value.job_id)
    batchJob.value = updated
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '取消失败')
  }
}

const batchProgressPct = computed(() => {
  if (!batchJob.value || !batchJob.value.total) return 0
  return Math.round((batchJob.value.completed / batchJob.value.total) * 100)
})

const batchActive = computed(() => {
  if (!batchJob.value) return false
  return ['pending', 'running'].includes(batchJob.value.status)
})

async function seedDemo() {
  const demo: DailyDecision[] = [
    { ticker: rolling.ticker, trade_date: '2026-03-02', rating: 'Buy', source: 'demo' },
    { ticker: rolling.ticker, trade_date: '2026-03-09', rating: 'Buy', source: 'demo' },
    { ticker: rolling.ticker, trade_date: '2026-03-16', rating: 'Overweight', source: 'demo' },
    { ticker: rolling.ticker, trade_date: '2026-03-23', rating: 'Hold', source: 'demo' },
    { ticker: rolling.ticker, trade_date: '2026-03-30', rating: 'Underweight', source: 'demo' },
    { ticker: rolling.ticker, trade_date: '2026-04-13', rating: 'Buy', source: 'demo' },
  ]
  try {
    await api.ingestDecisions({ decisions: demo, replace: false })
    ElMessage.success('已灌入 6 条示例决策')
    await loadDecisions()
  } catch (err: any) {
    ElMessage.error(err?.message ?? '示例灌入失败')
  }
}

const rollingRun = ref<BacktestRunDetail | null>(null)
const rollingBusy = ref(false)

async function runRolling() {
  // Two modes: consume a frozen decision_run (preferred, reproducible) or
  // pull every decision in the window (legacy).
  const usingFrozen = !!selectedDecisionRun.value
  if (!usingFrozen && decisions.value.length === 0) {
    ElMessage.warning('决策时间线为空 — 选一个 frozen run 或添加几条手工决策')
    return
  }
  rollingBusy.value = true
  try {
    rollingRun.value = await api.runRollingBacktest({
      decision_run_id: usingFrozen ? selectedDecisionRun.value : null,
      ticker: usingFrozen ? null : rolling.ticker,
      start_date: usingFrozen ? null : rolling.start_date,
      end_date: usingFrozen ? null : rolling.end_date,
      starting_cash: rolling.starting_cash,
      costs: rolling.costs,
      rebalance_threshold: rolling.rebalance_threshold,
      slippage_bps: rolling.slippage_bps,
      liquidate_at_end: rolling.liquidate_at_end,
      forbid_limit_up_down: rolling.forbid_limit_up_down,
    })
    await refreshHistory()
    ElMessage.success(`滚动回测完成: ${rollingRun.value.trades.length} 笔交易`)
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '回测失败')
  } finally {
    rollingBusy.value = false
  }
}

// ---- Frozen decision_run picker --------------------------------------

const decisionRuns = ref<DecisionRun[]>([])
const decisionRunsLoading = ref(false)
const selectedDecisionRun = ref<string | null>(null)

async function refreshDecisionRuns() {
  decisionRunsLoading.value = true
  try {
    decisionRuns.value = await api.listDecisionRuns(rolling.ticker, 50)
  } finally {
    decisionRunsLoading.value = false
  }
}

watch(() => rolling.ticker, refreshDecisionRuns)
onMounted(refreshDecisionRuns)

async function pickDecisionRun(runId: string) {
  selectedDecisionRun.value = runId
  // Load the decisions belonging to this run into the timeline view so the user
  // sees what will be replayed.
  try {
    decisions.value = await api.getDecisionRunDecisions(runId)
    // Sync the date window to the run for the visualisation header.
    const run = decisionRuns.value.find((r) => r.run_id === runId)
    if (run) {
      rolling.start_date = run.start_date
      rolling.end_date = run.end_date
    }
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '加载决策失败')
  }
}

function clearDecisionRunSelection() {
  selectedDecisionRun.value = null
  loadDecisions()  // fall back to window-based view
}

// Compare against buy-and-hold over the same window for context.
const benchmark = ref<BacktestRunDetail | null>(null)

async function runBenchmark() {
  try {
    benchmark.value = await api.runBacktest({
      strategy: 'buy_and_hold',
      ticker: rolling.ticker,
      start_date: rolling.start_date,
      end_date: rolling.end_date,
      starting_cash: rolling.starting_cash,
      costs: rolling.costs,
    })
    await refreshHistory()
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '基准计算失败')
  }
}

// ---------------------------------------------------------------------------
// Free tab — buy_and_hold (existing standalone tool)
// ---------------------------------------------------------------------------

const free = reactive<BacktestRunRequest>({
  strategy: 'buy_and_hold',
  ticker: '510300.SH',
  start_date: '2026-03-01',
  end_date: '2026-04-30',
  starting_cash: 1_000_000,
  costs: 'etf',
})
const freeRun = ref<BacktestRunDetail | null>(null)
const freeBusy = ref(false)

async function runFree() {
  freeBusy.value = true
  try {
    freeRun.value = await api.runBacktest({ ...free })
    await refreshHistory()
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '回测失败')
  } finally {
    freeBusy.value = false
  }
}

// ---------------------------------------------------------------------------
// History
// ---------------------------------------------------------------------------

const history = ref<BacktestRunSummary[]>([])
const historyLoading = ref(false)

async function refreshHistory() {
  historyLoading.value = true
  try {
    history.value = await api.listBacktestRuns(undefined, 50)
  } finally {
    historyLoading.value = false
  }
}

async function openRun(runId: string) {
  try {
    const detail = await api.getBacktestRun(runId)
    if (detail.summary.strategy.startsWith('rolling_decision')) {
      rollingRun.value = detail
      activeTab.value = 'rolling'
    } else {
      freeRun.value = detail
      activeTab.value = 'free'
    }
    window.scrollTo({ top: 0, behavior: 'smooth' })
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '加载失败')
  }
}

onMounted(refreshHistory)
onUnmounted(stopPolling)

// ---------------------------------------------------------------------------
// Derived: equity points for the chart
// ---------------------------------------------------------------------------

const rollingPoints = computed(() =>
  (rollingRun.value?.equity_curve ?? []).map((p) => ({ x: p.date, y: p.equity })),
)
const benchmarkPoints = computed(() =>
  (benchmark.value?.equity_curve ?? []).map((p) => ({ x: p.date, y: p.equity })),
)
const freePoints = computed(() =>
  (freeRun.value?.equity_curve ?? []).map((p) => ({ x: p.date, y: p.equity })),
)

// ---------------------------------------------------------------------------
// Formatters
// ---------------------------------------------------------------------------

function pct(v: number | null | undefined, digits = 2): string {
  if (v == null) return '—'
  return `${(v * 100).toFixed(digits)}%`
}
function num(v: number | null | undefined, digits = 4): string {
  if (v == null) return '—'
  return v.toFixed(digits)
}
function pnlClass(v: number | null | undefined): string {
  if (v == null || v === 0) return ''
  return v > 0 ? 'pnl-up' : 'pnl-down'
}
function statusType(s: string): 'success' | 'warning' | 'danger' | 'info' {
  if (s === 'completed') return 'success'
  if (s === 'failed') return 'danger'
  if (s === 'running') return 'warning'
  return 'info'
}
function formatTs(value: string | null | undefined): string {
  if (!value) return '—'
  const d = dayjs(value)
  return d.isValid() ? d.format('YYYY-MM-DD HH:mm:ss') : value
}
</script>

<template>
  <div class="page">
    <h1 class="page-title">回测</h1>
    <p class="page-subtitle">
      验证"AI 每天给出的决策"长期跑下来收益怎样。把决策时间线灌入 daily_decisions，
      引擎按每日 rating 调仓，再跟 buy-and-hold 对比看 alpha。
    </p>

    <el-tabs v-model="activeTab" class="bt-tabs">
      <!-- ============================================================ -->
      <!-- ROLLING TAB                                                  -->
      <!-- ============================================================ -->
      <el-tab-pane label="滚动决策回测（主流程）" name="rolling">
        <el-card shadow="never" class="form-card">
          <el-form :model="rolling" label-width="100px" inline>
            <el-form-item label="标的">
              <el-input v-model="rolling.ticker" placeholder="510300.SH" style="width: 140px" />
            </el-form-item>
            <el-form-item label="区间">
              <el-date-picker
                v-model="rolling.start_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="开始"
                style="width: 140px"
              />
              <span style="margin: 0 6px">~</span>
              <el-date-picker
                v-model="rolling.end_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="结束"
                style="width: 140px"
              />
            </el-form-item>
            <el-form-item label="初始资金">
              <el-input-number
                v-model="rolling.starting_cash"
                :min="10000"
                :step="100000"
                :controls-position="'right'"
                style="width: 160px"
              />
            </el-form-item>
            <el-form-item label="交易成本">
              <el-select v-model="rolling.costs" style="width: 220px">
                <el-option v-for="o in costsOptions" :key="o.value" :label="o.label" :value="o.value" />
              </el-select>
            </el-form-item>
            <el-form-item label="调仓阈值">
              <el-tooltip content="若当前仓位已经接近目标（差距 < 此值），跳过这次调仓避免无谓手续费" placement="top">
                <el-input-number
                  v-model="rolling.rebalance_threshold"
                  :min="0"
                  :max="0.5"
                  :step="0.01"
                  :precision="2"
                  style="width: 110px"
                />
              </el-tooltip>
            </el-form-item>
            <el-form-item label="滑点 (bps)">
              <el-tooltip content="1 bp = 0.01%。买入价加滑点，卖出价减。流动性好的标的 5-10 bp，差的 20-50 bp" placement="top">
                <el-input-number
                  v-model="rolling.slippage_bps"
                  :min="0"
                  :max="500"
                  :step="1"
                  :precision="1"
                  style="width: 110px"
                />
              </el-tooltip>
            </el-form-item>
            <el-form-item label="期末平仓">
              <el-tooltip content="开启后最后一根 bar 用 close 强制清仓，equity 就是真实现金" placement="top">
                <el-switch v-model="rolling.liquidate_at_end" />
              </el-tooltip>
            </el-form-item>
            <el-form-item label="涨跌停限制">
              <el-tooltip content="开启后涨停日不能买入、跌停日不能卖出（更接近现实）。主板 ±10%，创业板/科创板 ±20%" placement="top">
                <el-switch v-model="rolling.forbid_limit_up_down" />
              </el-tooltip>
            </el-form-item>
          </el-form>
        </el-card>

        <!-- Frozen decision_run picker ===================================== -->
        <el-card shadow="never" class="timeline-card" v-if="decisionRuns.length">
          <div class="card-header">
            <span>历史 AI 批跑 (frozen runs)</span>
            <el-button @click="refreshDecisionRuns" :loading="decisionRunsLoading" size="small">
              <el-icon><Refresh /></el-icon>
            </el-button>
          </div>
          <p class="card-hint">
            选一个 frozen run 进入"按 decision_run_id 回测"模式（可复现，推荐）。
            未选则按当前 ticker + 区间的所有决策回测（合并模式）。
          </p>
          <el-radio-group v-model="selectedDecisionRun" @change="(v: any) => v ? pickDecisionRun(v) : clearDecisionRunSelection()">
            <el-radio :value="null">（不指定，按 ticker + 区间合并所有决策）</el-radio>
            <el-radio
              v-for="run in decisionRuns"
              :key="run.run_id"
              :value="run.run_id"
              class="run-radio"
              :disabled="run.status !== 'completed'"
            >
              <span class="run-id-tag">{{ run.run_id.slice(0, 8) }}</span>
              <span>{{ run.ticker }} · {{ run.start_date }}~{{ run.end_date }} · {{ run.frequency }}</span>
              <el-tag size="small" :type="run.status === 'completed' ? 'success' : 'info'">
                {{ run.status }} ({{ run.decision_count }})
              </el-tag>
              <el-tag v-if="run.demo_only" size="small" type="warning" effect="plain">demo_only</el-tag>
            </el-radio>
          </el-radio-group>
        </el-card>

        <!-- Decision timeline ============================================ -->
        <el-card shadow="never" class="timeline-card">
          <div class="card-header">
            <span>{{ rolling.ticker }} 决策时间线</span>
            <span class="card-subtitle">
              {{ decisions.length }} 条决策
              <span v-if="selectedDecisionRun"> · 来自 frozen run {{ selectedDecisionRun.slice(0, 8) }}</span>
            </span>
          </div>

          <div class="timeline-tools">
            <div class="inline-add">
              <el-date-picker
                v-model="newRow.trade_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="决策日期"
                style="width: 160px"
                size="small"
              />
              <el-select v-model="newRow.rating" style="width: 120px" size="small">
                <el-option v-for="o in ratingOptions" :key="o.value" :label="o.label" :value="o.value" />
              </el-select>
              <el-button type="primary" size="small" @click="addRow">
                <el-icon><Plus /></el-icon>添加一行
              </el-button>
              <el-button size="small" @click="loadDecisions" :loading="decisionsLoading">
                <el-icon><Refresh /></el-icon>
              </el-button>
            </div>

            <div class="bulk-import">
              <el-input
                v-model="importTaskIds"
                size="small"
                placeholder="粘贴 analysis task_id (空格/逗号分隔) 批量转换"
                style="flex: 1; min-width: 240px"
              />
              <el-button size="small" @click="importFromAnalyses" :loading="importing">
                从分析导入
              </el-button>
              <el-button size="small" type="success" @click="openBatchDialog" :disabled="batchActive">
                <el-icon><MagicStick /></el-icon>让 AI 跑这个区间
              </el-button>
              <el-button size="small" @click="seedDemo" v-if="decisions.length === 0">
                灌入示例
              </el-button>
            </div>
          </div>

          <!-- Batch progress strip ============================== -->
          <el-card v-if="batchJob" shadow="never" class="batch-strip" :body-style="{ padding: '10px 14px' }">
            <div class="batch-row">
              <div class="batch-meta">
                <span class="batch-status" :class="`status-${batchJob.status}`">
                  AI 批跑 · {{ batchJob.status }}
                </span>
                <span>
                  {{ batchJob.completed }}/{{ batchJob.total }}
                  <span v-if="batchJob.current_date">· 正在处理 {{ batchJob.current_date }}</span>
                </span>
                <span v-if="Object.keys(batchJob.ratings).length">
                  已生成 {{ Object.keys(batchJob.ratings).length }} 条评级
                </span>
                <span v-if="batchJob.errors.length" class="batch-errors">
                  ⚠ {{ batchJob.errors.length }} 个错误
                </span>
              </div>
              <el-button
                v-if="batchActive"
                size="small"
                type="danger"
                plain
                @click="cancelBatch"
              >
                取消
              </el-button>
            </div>
            <el-progress
              :percentage="batchProgressPct"
              :status="batchJob.status === 'completed' ? 'success' : batchJob.status === 'failed' ? 'exception' : ''"
              :stroke-width="6"
            />
            <div v-if="batchJob.warnings.length" class="batch-warnings">
              <div v-for="(w, i) in batchJob.warnings" :key="i" class="batch-warning">
                ⚠ {{ w }}
              </div>
            </div>
          </el-card>

          <el-table
            :data="decisions"
            v-loading="decisionsLoading"
            empty-text="还没有决策，添加几条或点'灌入示例'"
            size="small"
            max-height="260"
          >
            <el-table-column prop="trade_date" label="日期" width="120" />
            <el-table-column label="评级" width="120">
              <template #default="{ row }: { row: DailyDecision }">
                <el-tag :type="RATING_PRESET[row.rating].type" size="small">
                  {{ row.rating }} · {{ RATING_PRESET[row.rating].label }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="source" label="来源" width="120" />
            <el-table-column prop="task_id" label="task_id" width="160">
              <template #default="{ row }">
                <span style="font-family: monospace; color: #6b7280">
                  {{ row.task_id ? row.task_id.slice(0, 12) : '—' }}
                </span>
              </template>
            </el-table-column>
            <el-table-column prop="note" label="备注" />
            <el-table-column label="" width="80">
              <template #default="{ row }: { row: DailyDecision }">
                <el-button size="small" link type="danger" @click="deleteRow(row)">
                  <el-icon><Delete /></el-icon>
                </el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-card>

        <!-- Run buttons ============================================ -->
        <el-card shadow="never" class="run-card">
          <div class="run-row">
            <el-button type="primary" @click="runRolling" :loading="rollingBusy" :disabled="!decisions.length">
              <el-icon><CaretRight /></el-icon>运行滚动决策回测
            </el-button>
            <el-button @click="runBenchmark">
              <el-icon><DataAnalysis /></el-icon>对照：买入持有基准
            </el-button>
            <span class="hint" v-if="!decisions.length">先添加决策再回测</span>
          </div>
        </el-card>

        <!-- Result vs benchmark ============================================ -->
        <div v-if="rollingRun || benchmark" class="result-block">
          <el-row :gutter="12" class="metrics-row">
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">滚动决策 · 总收益</div>
                <div class="metric-value" :class="pnlClass(rollingRun?.summary.metrics.total_return)">
                  {{ rollingRun ? pct(rollingRun.summary.metrics.total_return) : '—' }}
                </div>
              </el-card>
            </el-col>
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">买入持有 · 总收益</div>
                <div class="metric-value" :class="pnlClass(benchmark?.summary.metrics.total_return)">
                  {{ benchmark ? pct(benchmark.summary.metrics.total_return) : '—' }}
                </div>
              </el-card>
            </el-col>
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">超额收益 (alpha)</div>
                <div
                  class="metric-value"
                  :class="
                    rollingRun && benchmark
                      ? pnlClass(rollingRun.summary.metrics.total_return - benchmark.summary.metrics.total_return)
                      : ''
                  "
                >
                  <template v-if="rollingRun && benchmark">
                    {{ pct(rollingRun.summary.metrics.total_return - benchmark.summary.metrics.total_return) }}
                  </template>
                  <template v-else>—</template>
                </div>
              </el-card>
            </el-col>
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">滚动 · Sharpe / 最大回撤</div>
                <div class="metric-value">
                  {{ rollingRun ? num(rollingRun.summary.metrics.sharpe) : '—' }}
                  <span class="metric-secondary">
                    / {{ rollingRun ? pct(rollingRun.summary.metrics.max_drawdown) : '—' }}
                  </span>
                </div>
              </el-card>
            </el-col>
          </el-row>

          <el-card shadow="never" class="chart-card" v-if="rollingRun">
            <div class="card-header">
              <span>权益曲线</span>
              <span class="card-subtitle">
                滚动决策（红）{{ benchmarkPoints.length ? '与买入持有（蓝）' : '' }}
              </span>
            </div>
            <EquityChart
              :points="rollingPoints"
              :baseline="rollingRun.summary.starting_cash"
              color="#c0392b"
              fill="rgba(192, 57, 43, 0.06)"
              y-label="rolling"
            />
            <EquityChart
              v-if="benchmarkPoints.length"
              :points="benchmarkPoints"
              :baseline="benchmark?.summary.starting_cash ?? null"
              color="#3b82f6"
              fill="rgba(59, 130, 246, 0.06)"
              y-label="buy & hold"
              style="margin-top: 8px"
            />
          </el-card>

          <el-card shadow="never" class="chart-card" v-if="rollingRun?.trades.length">
            <div class="card-header">
              <span>调仓记录</span>
              <span class="card-subtitle">{{ rollingRun.trades.length }} 次调仓</span>
            </div>
            <el-table :data="rollingRun.trades" size="small">
              <el-table-column prop="date" label="日期" width="120" />
              <el-table-column label="方向" width="80">
                <template #default="{ row }">
                  <el-tag :type="row.side === 'buy' ? 'success' : 'danger'" size="small">
                    {{ row.side === 'buy' ? '买入' : '卖出' }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column prop="shares" label="股数" width="100" align="right" />
              <el-table-column prop="price" label="成交价" width="100" align="right">
                <template #default="{ row }">{{ num(row.price) }}</template>
              </el-table-column>
              <el-table-column prop="commission" label="佣金" width="90" align="right">
                <template #default="{ row }">{{ num(row.commission, 2) }}</template>
              </el-table-column>
              <el-table-column prop="reason" label="触发原因" />
            </el-table>
          </el-card>
        </div>
      </el-tab-pane>

      <!-- ============================================================ -->
      <!-- FREE TAB                                                     -->
      <!-- ============================================================ -->
      <el-tab-pane label="自由策略（基准 / 调试）" name="free">
        <el-card shadow="never" class="form-card">
          <el-form :model="free" label-width="100px" inline>
            <el-form-item label="策略">
              <el-select v-model="free.strategy" style="width: 160px">
                <el-option label="买入持有" value="buy_and_hold" />
              </el-select>
            </el-form-item>
            <el-form-item label="标的">
              <el-input v-model="free.ticker" style="width: 140px" />
            </el-form-item>
            <el-form-item label="区间">
              <el-date-picker v-model="free.start_date" type="date" value-format="YYYY-MM-DD" style="width: 140px" />
              <span style="margin: 0 6px">~</span>
              <el-date-picker v-model="free.end_date" type="date" value-format="YYYY-MM-DD" style="width: 140px" />
            </el-form-item>
            <el-form-item label="初始资金">
              <el-input-number v-model="free.starting_cash" :min="10000" :step="100000" :controls-position="'right'" style="width: 160px" />
            </el-form-item>
            <el-form-item label="交易成本">
              <el-select v-model="free.costs" style="width: 220px">
                <el-option v-for="o in costsOptions" :key="o.value" :label="o.label" :value="o.value" />
              </el-select>
            </el-form-item>
            <el-form-item>
              <el-button type="primary" @click="runFree" :loading="freeBusy">
                <el-icon><CaretRight /></el-icon>运行
              </el-button>
            </el-form-item>
          </el-form>
        </el-card>

        <div v-if="freeRun" class="result-block">
          <el-row :gutter="12" class="metrics-row">
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">总收益</div>
                <div class="metric-value" :class="pnlClass(freeRun.summary.metrics.total_return)">
                  {{ pct(freeRun.summary.metrics.total_return) }}
                </div>
              </el-card>
            </el-col>
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">年化</div>
                <div class="metric-value" :class="pnlClass(freeRun.summary.metrics.cagr)">
                  {{ pct(freeRun.summary.metrics.cagr) }}
                </div>
              </el-card>
            </el-col>
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">Sharpe</div>
                <div class="metric-value">{{ num(freeRun.summary.metrics.sharpe) }}</div>
              </el-card>
            </el-col>
            <el-col :span="6">
              <el-card shadow="never" class="metric-card">
                <div class="metric-label">最大回撤</div>
                <div class="metric-value pnl-down">{{ pct(freeRun.summary.metrics.max_drawdown) }}</div>
              </el-card>
            </el-col>
          </el-row>
          <el-card shadow="never" class="chart-card">
            <div class="card-header"><span>权益曲线</span></div>
            <EquityChart :points="freePoints" :baseline="freeRun.summary.starting_cash" y-label="equity" />
          </el-card>
        </div>
      </el-tab-pane>
    </el-tabs>

    <!-- AI batch run dialog ============================================ -->
    <el-dialog v-model="batchDialog" title="让 AI 跑这个区间" width="600px">
      <el-alert type="warning" :closable="false" show-icon style="margin-bottom: 12px">
        会按选定频率，在 {{ rolling.start_date }} ~ {{ rolling.end_date }} 之间每个日期都跑一次
        完整多 agent 流程。<b>这会调用 LLM 多次（每个日期一次），按 DeepSeek 价格约几分钱一次</b>。
        跑出的每条评级会自动写入决策时间线。
      </el-alert>
      <el-alert
        v-if="!batchForm.strict"
        type="error"
        :closable="false"
        show-icon
        style="margin-bottom: 16px"
      >
        <b>⚠ 非严格模式 — 结果只能当 demo 看</b><br />
        关闭 strict 后允许选 fundamentals / news / social，但这些数据源没有 point-in-time 切片，
        历史回放时模型会看到当时还没发布的数据。<b>跑出来的 daily_decisions 会被标 demo_only</b>，
        消费这些决策的回测也会被标 demo_only，UI 在历史列表里会变灰。
      </el-alert>
      <el-form label-width="100px">
        <el-form-item label="标的">
          <span class="dialog-value">{{ rolling.ticker }}</span>
        </el-form-item>
        <el-form-item label="区间">
          <span class="dialog-value">{{ rolling.start_date }} ~ {{ rolling.end_date }}</span>
        </el-form-item>
        <el-form-item label="严格模式">
          <el-switch
            v-model="batchForm.strict"
            active-text="strict"
            inactive-text="demo_only"
          />
          <span class="dialog-hint">
            strict 只允许 market（K 线，无泄漏）；关闭后才能选其他分析师
          </span>
        </el-form-item>
        <el-form-item label="频率">
          <el-radio-group v-model="batchForm.frequency">
            <el-radio value="weekly">每周一次（推荐，省钱）</el-radio>
            <el-radio value="daily">每个交易日</el-radio>
          </el-radio-group>
        </el-form-item>
        <el-form-item label="分析师">
          <el-checkbox-group v-model="batchForm.analysts">
            <el-checkbox
              v-for="o in analystOptions"
              :key="o.value"
              :value="o.value"
              :disabled="batchForm.strict && o.value !== 'market'"
            >
              {{ o.label }}
              <span v-if="o.value !== 'market'" class="leak-tag">⚠ 有未来数据泄漏</span>
            </el-checkbox>
          </el-checkbox-group>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="batchDialog = false">取消</el-button>
        <el-button type="primary" @click="startBatch">开跑</el-button>
      </template>
    </el-dialog>

    <!-- ============================================================ -->
    <!-- HISTORY (shared)                                             -->
    <!-- ============================================================ -->
    <el-card shadow="never" class="history-card">
      <div class="card-header">
        <span>历史回测</span>
        <el-button @click="refreshHistory" :loading="historyLoading" size="small">
          <el-icon><Refresh /></el-icon>
        </el-button>
      </div>
      <el-table
        :data="history"
        v-loading="historyLoading"
        empty-text="暂无历史回测"
        @row-click="(row: BacktestRunSummary) => openRun(row.run_id)"
        style="cursor: pointer"
        size="small"
      >
        <el-table-column label="run_id" width="120">
          <template #default="{ row }">
            <span style="font-family: monospace; color: #6b7280">{{ row.run_id.slice(0, 8) }}</span>
          </template>
        </el-table-column>
        <el-table-column prop="ticker" label="标的" width="110" />
        <el-table-column prop="strategy" label="策略">
          <template #default="{ row }: { row: BacktestRunSummary }">
            <span :class="{ 'demo-only-row': row.demo_only }">{{ row.strategy }}</span>
            <el-tag v-if="row.demo_only" size="small" type="warning" effect="plain" style="margin-left: 6px">
              demo_only
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="区间" width="200">
          <template #default="{ row }">{{ row.start_date }} ~ {{ row.end_date }}</template>
        </el-table-column>
        <el-table-column label="总收益" width="100" align="right">
          <template #default="{ row }">
            <span :class="pnlClass(row.metrics.total_return)">{{ pct(row.metrics.total_return) }}</span>
          </template>
        </el-table-column>
        <el-table-column label="Sharpe" width="90" align="right">
          <template #default="{ row }">{{ num(row.metrics.sharpe) }}</template>
        </el-table-column>
        <el-table-column label="提交时间" width="180">
          <template #default="{ row }">{{ formatTs(row.created_at) }}</template>
        </el-table-column>
        <el-table-column label="状态" width="110">
          <template #default="{ row }">
            <el-tag :type="statusType(row.status)" size="small">{{ row.status }}</el-tag>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<style scoped>
.page-title {
  margin: 0 0 4px;
}
.page-subtitle {
  color: #6b7280;
  margin: 0 0 16px;
  font-size: 13px;
}
.bt-tabs {
  margin-bottom: 16px;
}
.form-card,
.timeline-card,
.run-card,
.chart-card,
.history-card {
  margin-bottom: 12px;
}
.timeline-tools {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-bottom: 12px;
}
.inline-add,
.bulk-import {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.run-row {
  display: flex;
  align-items: center;
  gap: 12px;
}
.run-row .hint {
  color: #9ca3af;
  font-size: 13px;
}
.result-block {
  margin-top: 12px;
}
.metrics-row {
  margin-bottom: 12px;
}
.metric-card {
  text-align: center;
}
.metric-label {
  color: #6b7280;
  font-size: 12px;
  margin-bottom: 4px;
}
.metric-value {
  font-size: 20px;
  font-weight: 600;
  color: #111827;
}
.metric-secondary {
  font-size: 13px;
  color: #6b7280;
  font-weight: 400;
}
.pnl-up {
  color: #c0392b;
}
.pnl-down {
  color: #16a34a;
}
.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
  font-weight: 600;
}
.card-subtitle {
  font-size: 13px;
  color: #6b7280;
  font-weight: 400;
}
.batch-strip {
  margin-bottom: 12px;
  border: 1px solid #dbeafe;
  background: #f0f9ff;
}
.batch-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
  font-size: 13px;
}
.batch-meta {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
}
.batch-status {
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 4px;
  background: #dbeafe;
  color: #1e40af;
}
.batch-status.status-completed {
  background: #d1fae5;
  color: #065f46;
}
.batch-status.status-failed,
.batch-status.status-cancelled {
  background: #fee2e2;
  color: #991b1b;
}
.batch-errors {
  color: #b45309;
}
.dialog-value {
  font-family: ui-monospace, monospace;
  color: #374151;
}
.batch-warnings {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px dashed #fde68a;
}
.batch-warning {
  font-size: 12px;
  color: #92400e;
  line-height: 1.5;
}
.leak-tag {
  margin-left: 4px;
  color: #b91c1c;
  font-size: 11px;
  font-weight: 600;
}
.dialog-hint {
  margin-left: 12px;
  color: #6b7280;
  font-size: 12px;
}
.demo-only-row {
  color: #92400e;
  opacity: 0.75;
}
.card-hint {
  font-size: 12px;
  color: #6b7280;
  margin: 0 0 8px;
}
.run-radio {
  display: flex !important;
  align-items: center;
  gap: 8px;
  margin: 4px 0 !important;
  padding: 4px 0;
}
.run-id-tag {
  font-family: ui-monospace, monospace;
  font-size: 12px;
  color: #6b7280;
  background: #f3f4f6;
  padding: 2px 6px;
  border-radius: 4px;
}
</style>
