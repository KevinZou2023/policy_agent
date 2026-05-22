<script setup lang="ts">
import { useRoute } from 'vue-router'
import { computed } from 'vue'

const route = useRoute()
const activeMenu = computed(() => route.path.split('/')[1] || 'analysis')
</script>

<template>
  <el-container style="height: 100vh">
    <el-header class="app-header">
      <div class="brand">
        <el-icon :size="22"><DataAnalysis /></el-icon>
        <span class="brand-name">Policy Agent</span>
        <el-tag size="small" type="info" effect="plain" round>A-share · v0.1.0</el-tag>
      </div>
      <el-menu
        mode="horizontal"
        :default-active="activeMenu"
        router
        :ellipsis="false"
        class="app-menu"
      >
        <el-menu-item index="analysis" :route="{ name: 'analysis' }">
          <el-icon><Promotion /></el-icon>新建分析
        </el-menu-item>
        <el-menu-item index="history" :route="{ name: 'history' }">
          <el-icon><Files /></el-icon>历史记录
        </el-menu-item>
        <el-menu-item index="etf" :route="{ name: 'etf' }">
          <el-icon><Coin /></el-icon>ETF
        </el-menu-item>
        <el-menu-item index="backtest" :route="{ name: 'backtest' }">
          <el-icon><TrendCharts /></el-icon>回测
        </el-menu-item>
        <el-menu-item index="config" :route="{ name: 'config' }">
          <el-icon><Setting /></el-icon>配置
        </el-menu-item>
      </el-menu>
    </el-header>

    <el-main style="background: #f4f5f7">
      <router-view v-slot="{ Component }">
        <transition name="fade" mode="out-in">
          <component :is="Component" />
        </transition>
      </router-view>
    </el-main>
  </el-container>
</template>

<style scoped>
.app-header {
  background: #fff;
  border-bottom: 1px solid #e5e7eb;
  display: flex;
  align-items: center;
  gap: 32px;
  padding: 0 24px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 18px;
  font-weight: 600;
}

.brand-name {
  color: #111827;
}

.app-menu {
  flex: 1;
  border-bottom: none;
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.18s ease;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
</style>
