<script setup lang="ts">
import { computed } from 'vue'
import { marked } from 'marked'

const props = defineProps<{
  source: string | null | undefined
  empty?: string
}>()

// Render markdown synchronously to keep the component pure-presentational.
// We trust our own backend-emitted markdown; for a third-party feed we'd
// pipe through DOMPurify here.
const html = computed(() => {
  if (!props.source) return ''
  return marked.parse(props.source, { async: false }) as string
})
</script>

<template>
  <div v-if="source" class="markdown-body" v-html="html" />
  <el-empty v-else :description="empty ?? '暂无内容'" :image-size="80" />
</template>

<style scoped>
.markdown-body {
  font-size: 14px;
  line-height: 1.7;
  color: #1f2937;
  word-break: break-word;
}
</style>
