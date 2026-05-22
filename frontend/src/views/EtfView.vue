<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api } from '@/api/client'
import type {
  EtfBasic,
  EtfDailyBar,
  EtfNavPoint,
  EtfSyncRequest,
  EtfSyncResult,
} from '@/api/types'
import EquityChart from '@/components/EquityChart.vue'

// ---- sync form ---------------------------------------------------------

const form = reactive<EtfSyncRequest>({
  ts_code: '510300.SH',
  basic: true,
  daily: true,
  nav: true,
  constituents: false,
  holdings: false,
  start_date: '2026-03-01',
  end_date: '2026-04-30',
  trade_date: null,
  period: null,
})

const syncing = ref(false)
const lastResults = ref<EtfSyncResult[]>([])

async function submitSync() {
  if (!form.ts_code) {
    ElMessage.warning('请填写 ts_code')
    return
  }
  if (!form.basic && !form.daily && !form.nav && !form.constituents && !form.holdings) {
    ElMessage.warning('请至少勾选一项')
    return
  }
  if ((form.daily || form.nav) && !(form.start_date && form.end_date)) {
    ElMessage.warning('daily / nav 需要填写日期区间')
    return
  }
  if (form.constituents && !form.trade_date) {
    ElMessage.warning('constituents 需要填写 trade_date')
    return
  }

  syncing.value = true
  try {
    const resp = await api.etfSync({ ...form })
    lastResults.value = resp.results
    const total = resp.results.reduce((s, r) => s + r.written, 0)
    ElMessage.success(`已写入 ${total} 条到 ${resp.results.length} 个 collection`)
    await refreshBasic()
    if (form.daily) await refreshDaily()
    if (form.nav) await refreshNav()
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '同步失败')
  } finally {
    syncing.value = false
  }
}

// ---- ETF basic list ----------------------------------------------------

const basics = ref<EtfBasic[]>([])
const basicLoading = ref(false)

async function refreshBasic() {
  basicLoading.value = true
  try {
    basics.value = await api.etfBasic(200)
  } finally {
    basicLoading.value = false
  }
}

// ---- preview daily / nav for the currently selected ts_code ------------

const dailyBars = ref<EtfDailyBar[]>([])
const navPoints = ref<EtfNavPoint[]>([])
const previewLoading = ref(false)

async function refreshDaily() {
  if (!form.ts_code) return
  previewLoading.value = true
  try {
    dailyBars.value = await api.etfDaily(form.ts_code, form.start_date ?? undefined, form.end_date ?? undefined)
  } finally {
    previewLoading.value = false
  }
}

async function refreshNav() {
  if (!form.ts_code) return
  try {
    navPoints.value = await api.etfNav(form.ts_code, form.start_date ?? undefined, form.end_date ?? undefined)
  } catch {
    navPoints.value = []
  }
}

async function pickBasic(row: EtfBasic) {
  form.ts_code = row.ts_code
  await Promise.all([refreshDaily(), refreshNav()])
}

const dailyPoints = computed(() =>
  dailyBars.value
    .filter((b) => b.close != null)
    .map((b) => ({ x: formatYmd(b.trade_date), y: b.close as number })),
)

const navChartPoints = computed(() =>
  navPoints.value
    .filter((p) => p.unit_nav != null)
    .map((p) => ({ x: formatYmd(p.nav_date), y: p.unit_nav as number })),
)

function formatYmd(s: string): string {
  if (!s || s.length !== 8) return s
  return `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}`
}

function num(v: number | null | undefined, digits = 4): string {
  if (v == null) return '—'
  return v.toFixed(digits)
}

function srcType(s: string | null | undefined): 'success' | 'warning' | 'info' {
  if (s === 'tushare') return 'success'
  if (s === 'akshare') return 'warning'
  return 'info'
}

onMounted(refreshBasic)
</script>

<template>
  <div class="page">
    <h1 class="page-title">ETF 数据同步</h1>
    <p class="page-subtitle">
      Tushare 主，AKShare 备选（积分不够的接口自动回退）。
      落到 etf_basic / etf_daily / etf_nav / etf_constituents / etf_holdings 五个 collection。
    </p>

    <el-card shadow="never" class="form-card">
      <el-form :model="form" label-width="100px">
        <el-row :gutter="12">
          <el-col :span="6">
            <el-form-item label="ts_code">
              <el-input v-model="form.ts_code" placeholder="510300.SH" />
            </el-form-item>
          </el-col>
          <el-col :span="6">
            <el-form-item label="区间">
              <el-date-picker
                v-model="form.start_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="开始"
                style="width: 100%"
              />
            </el-form-item>
          </el-col>
          <el-col :span="6">
            <el-form-item label=" " label-width="20px">
              <el-date-picker
                v-model="form.end_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="结束"
                style="width: 100%"
              />
            </el-form-item>
          </el-col>
        </el-row>

        <el-row :gutter="12">
          <el-col :span="12">
            <el-form-item label="拉取内容">
              <el-checkbox v-model="form.basic">主档 (basic)</el-checkbox>
              <el-checkbox v-model="form.daily">日线 (daily)</el-checkbox>
              <el-checkbox v-model="form.nav">净值 (nav)</el-checkbox>
              <el-checkbox v-model="form.constituents">成分股 (index_weight)</el-checkbox>
              <el-checkbox v-model="form.holdings">持仓 (portfolio)</el-checkbox>
            </el-form-item>
          </el-col>
          <el-col :span="6" v-if="form.constituents">
            <el-form-item label="trade_date">
              <el-date-picker
                v-model="form.trade_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="成分股快照日"
                style="width: 100%"
              />
            </el-form-item>
          </el-col>
          <el-col :span="6" v-if="form.holdings">
            <el-form-item label="period">
              <el-input v-model="form.period" placeholder="YYYYMMDD 季末，留空拉所有" />
            </el-form-item>
          </el-col>
        </el-row>

        <el-form-item>
          <el-button type="primary" @click="submitSync" :loading="syncing">
            <el-icon><Download /></el-icon>同步
          </el-button>
        </el-form-item>
      </el-form>

      <div v-if="lastResults.length" class="results-row">
        <div class="results-title">上次结果：</div>
        <el-tag
          v-for="r in lastResults"
          :key="r.collection"
          :type="srcType(r.source)"
          size="small"
          class="result-tag"
        >
          {{ r.collection }} ·
          <span class="src">{{ r.source ?? '<none>' }}</span> ·
          写入 {{ r.written }}
        </el-tag>
      </div>
    </el-card>

    <el-row :gutter="12">
      <el-col :span="10">
        <el-card shadow="never" class="list-card">
          <div class="card-header">
            <span>已同步 ETF</span>
            <el-button @click="refreshBasic" :loading="basicLoading" size="small">
              <el-icon><Refresh /></el-icon>
            </el-button>
          </div>
          <el-table
            :data="basics"
            v-loading="basicLoading"
            empty-text="还没有同步过任何 ETF"
            @row-click="pickBasic"
            style="cursor: pointer"
            size="small"
            max-height="520"
          >
            <el-table-column prop="ts_code" label="ts_code" width="120" />
            <el-table-column prop="name" label="名称" />
            <el-table-column label="数据源" width="90">
              <template #default="{ row }">
                <el-tag :type="srcType(row.source)" size="small" v-if="row.source">
                  {{ row.source }}
                </el-tag>
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-col>

      <el-col :span="14">
        <el-card shadow="never" class="chart-card">
          <div class="card-header">
            <span>{{ form.ts_code }} 收盘价</span>
            <span class="card-subtitle">{{ dailyBars.length }} 个交易日</span>
          </div>
          <EquityChart
            v-if="dailyPoints.length"
            :points="dailyPoints"
            color="#c0392b"
            fill="rgba(192, 57, 43, 0.08)"
            y-label="close"
            :height="200"
          />
          <el-empty v-else description="点击左侧 ETF 或同步日线" :image-size="80" />
        </el-card>

        <el-card shadow="never" class="chart-card">
          <div class="card-header">
            <span>{{ form.ts_code }} 单位净值</span>
            <span class="card-subtitle">{{ navPoints.length }} 个净值披露日</span>
          </div>
          <EquityChart
            v-if="navChartPoints.length"
            :points="navChartPoints"
            color="#7c3aed"
            fill="rgba(124, 58, 237, 0.08)"
            y-label="unit_nav"
            :height="200"
          />
          <el-empty v-else description="点击左侧 ETF 或同步净值" :image-size="80" />
        </el-card>
      </el-col>
    </el-row>

    <el-card v-if="dailyBars.length" shadow="never" class="bars-card">
      <div class="card-header">
        <span>{{ form.ts_code }} 日线明细</span>
        <span class="card-subtitle">最近 {{ dailyBars.length }} 个交易日</span>
      </div>
      <el-table :data="[...dailyBars].reverse()" v-loading="previewLoading" size="small" max-height="320">
        <el-table-column label="日期" width="120">
          <template #default="{ row }">{{ formatYmd(row.trade_date) }}</template>
        </el-table-column>
        <el-table-column label="开盘" align="right" width="100">
          <template #default="{ row }">{{ num(row.open) }}</template>
        </el-table-column>
        <el-table-column label="最高" align="right" width="100">
          <template #default="{ row }">{{ num(row.high) }}</template>
        </el-table-column>
        <el-table-column label="最低" align="right" width="100">
          <template #default="{ row }">{{ num(row.low) }}</template>
        </el-table-column>
        <el-table-column label="收盘" align="right" width="100">
          <template #default="{ row }">{{ num(row.close) }}</template>
        </el-table-column>
        <el-table-column label="涨跌幅" align="right" width="100">
          <template #default="{ row }">
            <span :class="row.pct_chg && row.pct_chg > 0 ? 'pnl-up' : row.pct_chg && row.pct_chg < 0 ? 'pnl-down' : ''">
              {{ row.pct_chg != null ? row.pct_chg.toFixed(2) + '%' : '—' }}
            </span>
          </template>
        </el-table-column>
        <el-table-column label="成交量" align="right">
          <template #default="{ row }">{{ row.vol != null ? row.vol.toLocaleString() : '—' }}</template>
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
.form-card,
.list-card,
.chart-card,
.bars-card {
  margin-bottom: 12px;
}
.results-row {
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px dashed #e5e7eb;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.results-title {
  color: #6b7280;
  font-size: 13px;
}
.result-tag {
  font-family: ui-monospace, monospace;
}
.result-tag .src {
  font-weight: 600;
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
.pnl-up {
  color: #c0392b;
}
.pnl-down {
  color: #16a34a;
}
</style>
