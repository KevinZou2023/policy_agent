<script setup lang="ts">
// "Did this analysis call it right?" — one-click backtest of the rating
// from a finished AnalysisReport. Lives at the bottom of the decision tab.

import { computed, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api } from '@/api/client'
import type {
  AnalysisTask,
  BacktestRunDetail,
  CostPreset,
  FinalDecision,
} from '@/api/types'
import EquityChart from './EquityChart.vue'

const props = defineProps<{
  task: AnalysisTask | null | undefined
  decision: FinalDecision | null | undefined
}>()

const holdDays = ref<number>(30)
const startingCash = ref<number>(1_000_000)
const costs = ref<CostPreset>('etf')
const running = ref(false)
const detail = ref<BacktestRunDetail | null>(null)

const costsOptions: { value: CostPreset; label: string }[] = [
  { value: 'etf', label: 'ETF (T+1, 万0.5)' },
  { value: 'etf_t0', label: '跨境/商品 ETF (T+0)' },
  { value: 'stock', label: '股票 (T+1, 万3 + 印花税)' },
]

// We only support A-share backtest right now (data feed is Tushare).
const supported = computed(() => {
  if (!props.task) return false
  return props.task.market === 'a_share'
})

const rating = computed(() => props.decision?.rating ?? null)

const canRun = computed(() => {
  return supported.value && !!rating.value && !!props.task && !running.value
})

async function run() {
  if (!props.task) return
  running.value = true
  try {
    detail.value = await api.runBacktestFromAnalysis({
      task_id: props.task.task_id,
      hold_days: holdDays.value,
      starting_cash: startingCash.value,
      costs: costs.value,
    })
    ElMessage.success('回测完成')
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '回测失败')
  } finally {
    running.value = false
  }
}

const equityPoints = computed(() =>
  (detail.value?.equity_curve ?? []).map((p) => ({ x: p.date, y: p.equity })),
)

const endEquity = computed(() => {
  const curve = detail.value?.equity_curve ?? []
  return curve.length ? curve[curve.length - 1].equity : null
})

function pct(v: number | null | undefined, digits = 2): string {
  if (v == null) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

function num(v: number | null | undefined, digits = 4): string {
  if (v == null) return '—'
  return v.toFixed(digits)
}

function money(v: number | null | undefined): string {
  if (v == null) return '—'
  return v.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
}

function pnlClass(v: number | null | undefined): string {
  if (v == null || v === 0) return ''
  return v > 0 ? 'pnl-up' : 'pnl-down'
}

// Map the rating to the weight the backtest will use (kept in sync with
// DEFAULT_WEIGHT_MAP in tradingagents/backtest/strategies/decision_following.py).
const weightHint: Record<string, string> = {
  Buy: '满仓 (100%)',
  Overweight: '加仓 (60%)',
  Hold: '不动 (0% 调整)',
  Underweight: '减仓 (30%)',
  Sell: '清仓 (0%)',
}
</script>

<template>
  <el-card shadow="never" class="bt-card">
    <template #header>
      <div class="bt-header">
        <span class="bt-title">决策回测</span>
        <span v-if="rating" class="bt-subtitle">
          按 <b>{{ rating }}</b> 信号执行 · {{ weightHint[rating] ?? '自定义权重' }}
        </span>
      </div>
    </template>

    <el-alert v-if="!rating" type="info" :closable="false" show-icon>
      尚未生成最终评级，回测暂不可用
    </el-alert>

    <el-alert
      v-else-if="!supported"
      type="warning"
      :closable="false"
      show-icon
    >
      回测目前仅支持 A 股 / ETF（数据走 Tushare）；当前标的 {{ task?.ticker }} 不在范围内
    </el-alert>

    <div v-else>
      <div class="controls">
        <span class="control">
          <span class="control-label">持有天数</span>
          <el-input-number v-model="holdDays" :min="1" :max="365" :step="5" size="small" />
        </span>
        <span class="control">
          <span class="control-label">初始资金</span>
          <el-input-number
            v-model="startingCash"
            :min="10000"
            :step="100000"
            size="small"
            :controls-position="'right'"
            style="width: 160px"
          />
        </span>
        <span class="control">
          <span class="control-label">交易成本</span>
          <el-select v-model="costs" size="small" style="width: 200px">
            <el-option
              v-for="o in costsOptions"
              :key="o.value"
              :label="o.label"
              :value="o.value"
            />
          </el-select>
        </span>
        <el-button type="primary" size="small" @click="run" :loading="running">
          <el-icon><CaretRight /></el-icon>运行回测
        </el-button>
      </div>

      <div v-if="detail" class="result">
        <div class="metrics">
          <div class="metric">
            <div class="metric-label">总收益</div>
            <div class="metric-value" :class="pnlClass(detail.summary.metrics.total_return)">
              {{ pct(detail.summary.metrics.total_return) }}
            </div>
          </div>
          <div class="metric">
            <div class="metric-label">年化</div>
            <div class="metric-value" :class="pnlClass(detail.summary.metrics.cagr)">
              {{ pct(detail.summary.metrics.cagr) }}
            </div>
          </div>
          <div class="metric">
            <div class="metric-label">Sharpe</div>
            <div class="metric-value">{{ num(detail.summary.metrics.sharpe) }}</div>
          </div>
          <div class="metric">
            <div class="metric-label">最大回撤</div>
            <div class="metric-value pnl-down">{{ pct(detail.summary.metrics.max_drawdown) }}</div>
          </div>
          <div class="metric">
            <div class="metric-label">交易日 / 笔数</div>
            <div class="metric-value">
              {{ detail.summary.metrics.days }}
              <span class="metric-secondary">/ {{ detail.summary.metrics.trade_count }}</span>
            </div>
          </div>
          <div class="metric">
            <div class="metric-label">终值</div>
            <div class="metric-value">{{ money(endEquity) }}</div>
          </div>
        </div>

        <EquityChart
          v-if="equityPoints.length"
          :points="equityPoints"
          :baseline="detail.summary.starting_cash"
          :height="200"
          y-label="equity"
        />

        <div class="conclusion" :class="pnlClass(detail.summary.metrics.total_return)">
          <template v-if="detail.summary.metrics.total_return > 0">
            ✓ 这次"{{ rating }}"建议在 {{ holdDays }} 天后赚 {{ pct(detail.summary.metrics.total_return) }}
          </template>
          <template v-else-if="detail.summary.metrics.total_return < 0">
            ✗ 这次"{{ rating }}"建议在 {{ holdDays }} 天后亏 {{ pct(Math.abs(detail.summary.metrics.total_return)) }}
          </template>
          <template v-else>
            — 这次"{{ rating }}"建议持平
          </template>
          <span class="run-id">run_id: {{ detail.summary.run_id.slice(0, 8) }}</span>
        </div>
      </div>
    </div>
  </el-card>
</template>

<style scoped>
.bt-card {
  border: 1px solid #e5e7eb;
  margin-top: 16px;
}
.bt-header {
  display: flex;
  align-items: baseline;
  gap: 12px;
}
.bt-title {
  font-size: 16px;
  font-weight: 600;
}
.bt-subtitle {
  font-size: 13px;
  color: #6b7280;
}
.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 16px;
  margin-bottom: 12px;
}
.control {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.control-label {
  font-size: 13px;
  color: #6b7280;
}
.result {
  margin-top: 12px;
}
.metrics {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 12px;
  margin-bottom: 12px;
}
.metric {
  background: #f9fafb;
  border: 1px solid #f0f1f3;
  border-radius: 6px;
  padding: 10px 12px;
  text-align: center;
}
.metric-label {
  font-size: 11px;
  color: #6b7280;
  margin-bottom: 4px;
}
.metric-value {
  font-size: 16px;
  font-weight: 600;
  color: #111827;
}
.metric-secondary {
  font-size: 12px;
  color: #6b7280;
  font-weight: 400;
}
.pnl-up {
  color: #c0392b;
}
.pnl-down {
  color: #16a34a;
}
.conclusion {
  margin-top: 10px;
  padding: 10px 12px;
  border-radius: 6px;
  background: #f9fafb;
  border-left: 3px solid #9ca3af;
  font-size: 14px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}
.conclusion.pnl-up {
  border-left-color: #c0392b;
  background: rgba(192, 57, 43, 0.04);
}
.conclusion.pnl-down {
  border-left-color: #16a34a;
  background: rgba(22, 163, 74, 0.04);
}
.run-id {
  color: #9ca3af;
  font-size: 12px;
  font-family: ui-monospace, monospace;
}
</style>
