<script setup lang="ts">
import { reactive, ref, watch, computed, onMounted } from 'vue'
import dayjs from 'dayjs'
import { ElMessage } from 'element-plus'
import { api } from '@/api/client'
import type { AnalysisRequest, AnalystKey, ProvidersMeta } from '@/api/types'

const emit = defineEmits<{ submit: [request: AnalysisRequest] }>()

const ANALYST_OPTIONS: { label: string; value: AnalystKey }[] = [
  { label: '市场分析师 (技术指标)', value: 'market' },
  { label: '基本面分析师', value: 'fundamentals' },
  { label: '新闻分析师', value: 'news' },
  { label: '情绪分析师 (Sentiment)', value: 'social' },
]

const form = reactive<AnalysisRequest>({
  ticker: '',
  trade_date: dayjs().format('YYYY-MM-DD'),
  selected_analysts: ['market', 'fundamentals', 'news'],
  llm_provider: undefined,
  deep_think_llm: undefined,
  quick_think_llm: undefined,
  max_debate_rounds: 1,
  max_risk_discuss_rounds: 1,
  output_language: undefined,
})

const submitting = ref(false)
const detectedMarket = ref<string | null>(null)
const providersMeta = ref<ProvidersMeta | null>(null)

onMounted(async () => {
  try {
    providersMeta.value = await api.getProviders()
  } catch (err) {
    console.warn('Failed to load providers meta', err)
  }
})

watch(
  () => form.ticker,
  async (val) => {
    if (!val || val.length < 2) {
      detectedMarket.value = null
      return
    }
    try {
      const r = await api.detectMarket(val.trim())
      detectedMarket.value = r.market
    } catch {
      detectedMarket.value = null
    }
  },
)

const marketLabel = computed(() => {
  switch (detectedMarket.value) {
    case 'a_share':
      return { text: 'A股 (AKShare)', type: 'success' as const }
    case 'hong_kong':
      return { text: '港股 (AKShare)', type: 'success' as const }
    case 'us':
      return { text: '美股 (yfinance)', type: 'info' as const }
    case 'other':
      return { text: '未识别', type: 'warning' as const }
    default:
      return null
  }
})

const quickModelOptions = computed(() => {
  if (!form.llm_provider || !providersMeta.value) return []
  return providersMeta.value.models[form.llm_provider]?.quick ?? []
})

const deepModelOptions = computed(() => {
  if (!form.llm_provider || !providersMeta.value) return []
  return providersMeta.value.models[form.llm_provider]?.deep ?? []
})

watch(
  () => form.llm_provider,
  () => {
    // Reset model picks when provider changes so we never submit a model
    // belonging to the previous provider.
    form.deep_think_llm = undefined
    form.quick_think_llm = undefined
  },
)

async function onSubmit() {
  if (!form.ticker.trim()) {
    ElMessage.warning('请输入股票代码')
    return
  }
  if (!form.selected_analysts.length) {
    ElMessage.warning('请至少选择一个分析师')
    return
  }
  submitting.value = true
  try {
    const payload: AnalysisRequest = {
      ...form,
      ticker: form.ticker.trim(),
    }
    emit('submit', payload)
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <el-card shadow="never" class="form-card">
    <el-form :model="form" label-position="top" @submit.prevent="onSubmit">
      <el-row :gutter="16">
        <el-col :span="12">
          <el-form-item label="股票代码" required>
            <el-input
              v-model="form.ticker"
              placeholder="如 000001 / 600519.SS / 0700.HK / AAPL"
              clearable
            >
              <template #append>
                <el-tag v-if="marketLabel" :type="marketLabel.type" size="small">
                  {{ marketLabel.text }}
                </el-tag>
                <span v-else style="color: #9ca3af; font-size: 12px">自动识别</span>
              </template>
            </el-input>
          </el-form-item>
        </el-col>
        <el-col :span="12">
          <el-form-item label="参考日期" required>
            <el-date-picker
              v-model="form.trade_date"
              type="date"
              value-format="YYYY-MM-DD"
              placeholder="选择日期"
              style="width: 100%"
            />
          </el-form-item>
        </el-col>
      </el-row>

      <el-form-item label="启用分析师">
        <el-checkbox-group v-model="form.selected_analysts">
          <el-checkbox
            v-for="opt in ANALYST_OPTIONS"
            :key="opt.value"
            :label="opt.value"
            :value="opt.value"
          >
            {{ opt.label }}
          </el-checkbox>
        </el-checkbox-group>
      </el-form-item>

      <el-divider content-position="left">模型设置（可选，留空使用全局配置）</el-divider>

      <el-row :gutter="16">
        <el-col :span="8">
          <el-form-item label="LLM 提供商">
            <el-select
              v-model="form.llm_provider"
              placeholder="使用默认"
              clearable
              style="width: 100%"
            >
              <el-option
                v-for="p in providersMeta?.providers ?? []"
                :key="p"
                :value="p"
                :label="p"
              />
            </el-select>
          </el-form-item>
        </el-col>
        <el-col :span="8">
          <el-form-item label="快速模型 (quick)">
            <el-select
              v-model="form.quick_think_llm"
              placeholder="使用默认"
              clearable
              filterable
              allow-create
              style="width: 100%"
            >
              <el-option
                v-for="m in quickModelOptions"
                :key="m.value"
                :value="m.value"
                :label="m.label"
              />
            </el-select>
          </el-form-item>
        </el-col>
        <el-col :span="8">
          <el-form-item label="深度模型 (deep)">
            <el-select
              v-model="form.deep_think_llm"
              placeholder="使用默认"
              clearable
              filterable
              allow-create
              style="width: 100%"
            >
              <el-option
                v-for="m in deepModelOptions"
                :key="m.value"
                :value="m.value"
                :label="m.label"
              />
            </el-select>
          </el-form-item>
        </el-col>
      </el-row>

      <el-row :gutter="16">
        <el-col :span="8">
          <el-form-item label="多空辩论轮次">
            <el-input-number
              v-model="form.max_debate_rounds"
              :min="1"
              :max="5"
              style="width: 100%"
            />
          </el-form-item>
        </el-col>
        <el-col :span="8">
          <el-form-item label="风险讨论轮次">
            <el-input-number
              v-model="form.max_risk_discuss_rounds"
              :min="1"
              :max="5"
              style="width: 100%"
            />
          </el-form-item>
        </el-col>
        <el-col :span="8">
          <el-form-item label="输出语言">
            <el-select
              v-model="form.output_language"
              placeholder="使用默认 (简体中文)"
              clearable
              style="width: 100%"
            >
              <el-option label="Simplified Chinese" value="Simplified Chinese" />
              <el-option label="English" value="English" />
              <el-option label="Traditional Chinese" value="Traditional Chinese" />
            </el-select>
          </el-form-item>
        </el-col>
      </el-row>

      <el-form-item>
        <el-button
          type="primary"
          :loading="submitting"
          size="large"
          @click="onSubmit"
        >
          <el-icon><Promotion /></el-icon>
          开始分析
        </el-button>
      </el-form-item>
    </el-form>
  </el-card>
</template>

<style scoped>
.form-card {
  border: 1px solid #e5e7eb;
}
</style>
