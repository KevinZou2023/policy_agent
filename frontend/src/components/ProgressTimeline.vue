<script setup lang="ts">
import { computed } from 'vue'
import dayjs from 'dayjs'

interface Entry {
  message: string
  node: string | null
  ts: string
}

const props = defineProps<{
  entries: Entry[]
  active?: boolean
  finalStatus?: 'pending' | 'running' | 'succeeded' | 'failed' | null
}>()

const items = computed(() => props.entries.slice().reverse())

function formatTs(ts: string): string {
  if (!ts) return ''
  const d = dayjs(ts)
  return d.isValid() ? d.format('HH:mm:ss') : ''
}

function entryType(message: string): 'primary' | 'success' | 'danger' | 'warning' {
  if (message.startsWith('✅')) return 'success'
  if (message.startsWith('❌')) return 'danger'
  if (message.startsWith('🚀') || message.startsWith('🧠')) return 'warning'
  return 'primary'
}
</script>

<template>
  <el-card shadow="never" class="timeline-card">
    <template #header>
      <div class="timeline-header">
        <span>执行进度</span>
        <el-tag
          v-if="active"
          type="warning"
          effect="plain"
          size="small"
        >
          <el-icon class="is-loading"><Loading /></el-icon>
          运行中
        </el-tag>
        <el-tag
          v-else-if="finalStatus === 'succeeded'"
          type="success"
          effect="plain"
          size="small"
        >完成</el-tag>
        <el-tag
          v-else-if="finalStatus === 'failed'"
          type="danger"
          effect="plain"
          size="small"
        >失败</el-tag>
      </div>
    </template>

    <el-empty v-if="!entries.length" description="等待第一条进度事件" :image-size="60" />
    <el-timeline v-else>
      <el-timeline-item
        v-for="(entry, idx) in items"
        :key="idx"
        :type="entryType(entry.message)"
        :timestamp="formatTs(entry.ts)"
        placement="top"
        size="large"
      >
        <span>{{ entry.message }}</span>
      </el-timeline-item>
    </el-timeline>
  </el-card>
</template>

<style scoped>
.timeline-card {
  border: 1px solid #e5e7eb;
  height: 100%;
}

.timeline-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-weight: 600;
  font-size: 15px;
}
</style>
