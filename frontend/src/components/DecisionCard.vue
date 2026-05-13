<script setup lang="ts">
import { computed } from 'vue'
import type { FinalDecision } from '@/api/types'

const props = defineProps<{
  decision: FinalDecision | null | undefined
}>()

// Map upstream's 5-tier rating to colour + Chinese label.
const RATING_PRESET: Record<string, { label: string; color: string; type: 'success' | 'primary' | 'info' | 'warning' | 'danger' }> = {
  Buy:         { label: '买入',   color: '#16a34a', type: 'success' },
  Overweight:  { label: '增持',   color: '#22c55e', type: 'success' },
  Hold:        { label: '持有',   color: '#6b7280', type: 'info' },
  Underweight: { label: '减持',   color: '#f97316', type: 'warning' },
  Sell:        { label: '卖出',   color: '#dc2626', type: 'danger' },
}

const preset = computed(() => {
  if (!props.decision?.rating) return null
  return RATING_PRESET[props.decision.rating] ?? {
    label: props.decision.rating,
    color: '#6b7280',
    type: 'info' as const,
  }
})
</script>

<template>
  <el-card v-if="decision" shadow="never" class="decision-card">
    <template #header>
      <div class="decision-header">
        <span class="decision-title">最终决策</span>
        <el-tag
          v-if="preset"
          :type="preset.type"
          size="large"
          effect="dark"
          round
        >
          {{ preset.label }}
        </el-tag>
      </div>
    </template>

    <el-row :gutter="16" class="kpi-row">
      <el-col v-if="decision.price_target != null" :span="12">
        <div class="kpi-label">目标价</div>
        <div class="kpi-value">{{ decision.price_target }}</div>
      </el-col>
      <el-col v-if="decision.time_horizon" :span="12">
        <div class="kpi-label">时间窗口</div>
        <div class="kpi-value time-horizon">{{ decision.time_horizon }}</div>
      </el-col>
    </el-row>

    <el-divider v-if="decision.raw_text" />

    <details v-if="decision.raw_text" class="raw-decision">
      <summary>展开完整决策原文</summary>
      <pre>{{ decision.raw_text }}</pre>
    </details>
  </el-card>

  <el-empty v-else description="尚未生成最终决策" :image-size="80" />
</template>

<style scoped>
.decision-card {
  border: 1px solid #e5e7eb;
}

.decision-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.decision-title {
  font-size: 16px;
  font-weight: 600;
}

.kpi-row {
  margin-top: 4px;
}

.kpi-label {
  font-size: 12px;
  color: #6b7280;
  margin-bottom: 6px;
}

.kpi-value {
  font-size: 20px;
  font-weight: 600;
  color: #111827;
}

.kpi-value.time-horizon {
  font-size: 16px;
  font-weight: 500;
}

.raw-decision summary {
  cursor: pointer;
  color: #1677ff;
  font-size: 13px;
  margin-bottom: 8px;
}

.raw-decision pre {
  background: #f6f8fa;
  border-radius: 6px;
  padding: 12px;
  white-space: pre-wrap;
  font-size: 12px;
  color: #374151;
  max-height: 320px;
  overflow: auto;
}
</style>
