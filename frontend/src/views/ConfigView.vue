<script setup lang="ts">
import { onMounted, reactive, ref, computed } from 'vue'
import { ElMessage } from 'element-plus'
import { api } from '@/api/client'
import type { ConfigPayload, ProvidersMeta } from '@/api/types'

const config = reactive<ConfigPayload>({
  llm_provider: 'openai',
  deep_think_llm: '',
  quick_think_llm: '',
  backend_url: null,
  output_language: 'Simplified Chinese',
  max_debate_rounds: 1,
  max_risk_discuss_rounds: 1,
  google_thinking_level: null,
  openai_reasoning_effort: null,
  anthropic_effort: null,
})

const loading = ref(false)
const saving = ref(false)
const providers = ref<ProvidersMeta | null>(null)

async function load() {
  loading.value = true
  try {
    const [cfg, providersMeta] = await Promise.all([api.getConfig(), api.getProviders()])
    Object.assign(config, cfg)
    providers.value = providersMeta
  } catch (err: any) {
    ElMessage.error(err?.message ?? '加载配置失败')
  } finally {
    loading.value = false
  }
}

async function save() {
  saving.value = true
  try {
    const updated = await api.updateConfig(config)
    Object.assign(config, updated)
    ElMessage.success('已保存（仅影响后续分析）')
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail ?? err?.message ?? '保存失败')
  } finally {
    saving.value = false
  }
}

onMounted(load)

const quickModelOptions = computed(() => {
  if (!providers.value || !config.llm_provider) return []
  return providers.value.models[config.llm_provider]?.quick ?? []
})

const deepModelOptions = computed(() => {
  if (!providers.value || !config.llm_provider) return []
  return providers.value.models[config.llm_provider]?.deep ?? []
})

const showThinkingLevel = computed(() => config.llm_provider === 'google')
const showReasoningEffort = computed(() => config.llm_provider === 'openai')
const showAnthropicEffort = computed(() => config.llm_provider === 'anthropic')
</script>

<template>
  <div class="page">
    <h1 class="page-title">运行时配置</h1>
    <p class="page-subtitle">
      这些设置会写入 <code>tradingagents.dataflows.config</code> 的全局配置，
      只影响在这之后启动的分析任务。永久生效请改 <code>.env</code>。
    </p>

    <el-card shadow="never" v-loading="loading">
      <el-form :model="config" label-position="top">
        <el-divider content-position="left">LLM</el-divider>
        <el-row :gutter="16">
          <el-col :span="8">
            <el-form-item label="提供商">
              <el-select v-model="config.llm_provider" filterable style="width: 100%">
                <el-option
                  v-for="p in providers?.providers ?? []"
                  :key="p"
                  :value="p"
                  :label="p"
                />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="8">
            <el-form-item label="快速模型 (quick_think_llm)">
              <el-select
                v-model="config.quick_think_llm"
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
            <el-form-item label="深度模型 (deep_think_llm)">
              <el-select
                v-model="config.deep_think_llm"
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

        <el-form-item label="自定义 backend_url（留空使用提供商默认端点）">
          <el-input
            v-model="config.backend_url"
            placeholder="如 https://api.deepseek.com 或 https://dashscope.aliyuncs.com/compatible-mode/v1"
            clearable
          />
        </el-form-item>

        <el-row :gutter="16" v-if="showThinkingLevel || showReasoningEffort || showAnthropicEffort">
          <el-col :span="12" v-if="showThinkingLevel">
            <el-form-item label="Google thinking_level">
              <el-select v-model="config.google_thinking_level" clearable style="width: 100%">
                <el-option label="minimal" value="minimal" />
                <el-option label="low" value="low" />
                <el-option label="medium" value="medium" />
                <el-option label="high" value="high" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="12" v-if="showReasoningEffort">
            <el-form-item label="OpenAI reasoning_effort">
              <el-select v-model="config.openai_reasoning_effort" clearable style="width: 100%">
                <el-option label="low" value="low" />
                <el-option label="medium" value="medium" />
                <el-option label="high" value="high" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="12" v-if="showAnthropicEffort">
            <el-form-item label="Anthropic effort">
              <el-select v-model="config.anthropic_effort" clearable style="width: 100%">
                <el-option label="low" value="low" />
                <el-option label="medium" value="medium" />
                <el-option label="high" value="high" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>

        <el-divider content-position="left">流程参数</el-divider>
        <el-row :gutter="16">
          <el-col :span="8">
            <el-form-item label="多空辩论轮次">
              <el-input-number
                v-model="config.max_debate_rounds"
                :min="1"
                :max="5"
                style="width: 100%"
              />
            </el-form-item>
          </el-col>
          <el-col :span="8">
            <el-form-item label="风险讨论轮次">
              <el-input-number
                v-model="config.max_risk_discuss_rounds"
                :min="1"
                :max="5"
                style="width: 100%"
              />
            </el-form-item>
          </el-col>
          <el-col :span="8">
            <el-form-item label="输出语言">
              <el-select v-model="config.output_language" style="width: 100%">
                <el-option label="Simplified Chinese" value="Simplified Chinese" />
                <el-option label="Traditional Chinese" value="Traditional Chinese" />
                <el-option label="English" value="English" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>

        <el-form-item>
          <el-button type="primary" :loading="saving" @click="save">保存</el-button>
          <el-button @click="load">重置</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-alert type="info" :closable="false" style="margin-top: 16px">
      <template #title>API Key 在哪里配？</template>
      <p>
        API Key 通过环境变量读取（OPENAI_API_KEY / DEEPSEEK_API_KEY /
        DASHSCOPE_API_KEY / ZHIPUAI_API_KEY 等），不在前端暴露。请编辑
        <code>.env</code> 文件后重启后端进程。
      </p>
    </el-alert>
  </div>
</template>
