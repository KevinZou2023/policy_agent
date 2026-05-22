<script setup lang="ts">
// Lightweight SVG line chart — intentionally tiny so we don't have to add
// echarts/chart.js. Good enough for an equity / NAV / price series with a
// few hundred points; for thousands of points or interactivity, swap in
// a real chart library at the same prop shape.

import { computed, ref } from 'vue'

interface Props {
  points: { x: string; y: number }[]
  baseline?: number | null
  height?: number
  color?: string
  fill?: string
  yLabel?: string
}

const props = withDefaults(defineProps<Props>(), {
  baseline: null,
  height: 240,
  color: '#3b82f6',
  fill: 'rgba(59, 130, 246, 0.08)',
  yLabel: '',
})

const width = 800
const padding = { top: 12, right: 12, bottom: 28, left: 56 }
const innerWidth = width - padding.left - padding.right
const innerHeight = computed(() => props.height - padding.top - padding.bottom)

const validPoints = computed(() =>
  props.points.filter((p) => Number.isFinite(p.y)),
)

const yMin = computed(() => {
  if (!validPoints.value.length) return 0
  return Math.min(...validPoints.value.map((p) => p.y))
})

const yMax = computed(() => {
  if (!validPoints.value.length) return 1
  return Math.max(...validPoints.value.map((p) => p.y))
})

// Pad the y-axis range so the line doesn't touch the top/bottom edges.
const yRange = computed(() => {
  const min = yMin.value
  const max = yMax.value
  if (max === min) return [min - 1, max + 1]
  const pad = (max - min) * 0.08
  return [min - pad, max + pad]
})

function xCoord(i: number): number {
  const n = validPoints.value.length
  if (n <= 1) return padding.left + innerWidth / 2
  return padding.left + (innerWidth * i) / (n - 1)
}

function yCoord(value: number): number {
  const [lo, hi] = yRange.value
  if (hi === lo) return padding.top + innerHeight.value / 2
  const t = (value - lo) / (hi - lo)
  return padding.top + innerHeight.value * (1 - t)
}

const linePath = computed(() => {
  return validPoints.value
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xCoord(i).toFixed(2)} ${yCoord(p.y).toFixed(2)}`)
    .join(' ')
})

const areaPath = computed(() => {
  if (!validPoints.value.length) return ''
  const top = validPoints.value
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xCoord(i).toFixed(2)} ${yCoord(p.y).toFixed(2)}`)
    .join(' ')
  const lastX = xCoord(validPoints.value.length - 1)
  const baseY = padding.top + innerHeight.value
  return `${top} L ${lastX.toFixed(2)} ${baseY.toFixed(2)} L ${padding.left.toFixed(2)} ${baseY.toFixed(2)} Z`
})

const baselineY = computed(() => {
  if (props.baseline == null) return null
  return yCoord(props.baseline)
})

// Y-axis ticks — 5 evenly spaced values across the padded range.
const yTicks = computed(() => {
  const [lo, hi] = yRange.value
  const ticks: { value: number; y: number }[] = []
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4
    ticks.push({ value: v, y: yCoord(v) })
  }
  return ticks.reverse()
})

// X-axis ticks — first / last + 3 evenly spaced between.
const xTicks = computed(() => {
  const n = validPoints.value.length
  if (!n) return []
  if (n <= 5) {
    return validPoints.value.map((p, i) => ({ label: p.x, x: xCoord(i) }))
  }
  const idxs = [0, Math.floor(n / 4), Math.floor(n / 2), Math.floor((3 * n) / 4), n - 1]
  return idxs.map((i) => ({ label: validPoints.value[i].x, x: xCoord(i) }))
})

function fmtTick(v: number): string {
  if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(2)}M`
  if (Math.abs(v) >= 1e3) return `${(v / 1e3).toFixed(1)}k`
  if (Math.abs(v) < 1 && Math.abs(v) > 0) return v.toFixed(4)
  return v.toFixed(2)
}

// Hover tooltip
const hoverIdx = ref<number | null>(null)
const tipX = ref(0)
const tipY = ref(0)

function onMove(evt: MouseEvent) {
  const svg = (evt.currentTarget as SVGElement).getBoundingClientRect()
  // Translate clientX into our 0..width viewBox space.
  const xInVB = ((evt.clientX - svg.left) / svg.width) * width
  if (xInVB < padding.left || xInVB > padding.left + innerWidth) {
    hoverIdx.value = null
    return
  }
  const n = validPoints.value.length
  if (n <= 1) {
    hoverIdx.value = 0
  } else {
    const t = (xInVB - padding.left) / innerWidth
    hoverIdx.value = Math.max(0, Math.min(n - 1, Math.round(t * (n - 1))))
  }
  if (hoverIdx.value != null) {
    tipX.value = xCoord(hoverIdx.value)
    tipY.value = yCoord(validPoints.value[hoverIdx.value].y)
  }
}

function onLeave() {
  hoverIdx.value = null
}
</script>

<template>
  <div class="chart-wrap">
    <svg
      :viewBox="`0 0 ${width} ${height}`"
      preserveAspectRatio="none"
      @mousemove="onMove"
      @mouseleave="onLeave"
    >
      <!-- y grid -->
      <g class="grid">
        <line
          v-for="t in yTicks"
          :key="`grid-${t.value}`"
          :x1="padding.left"
          :x2="padding.left + innerWidth"
          :y1="t.y"
          :y2="t.y"
        />
      </g>

      <!-- area fill -->
      <path :d="areaPath" :fill="fill" stroke="none" />

      <!-- baseline (e.g. starting cash) -->
      <line
        v-if="baselineY != null"
        :x1="padding.left"
        :x2="padding.left + innerWidth"
        :y1="baselineY"
        :y2="baselineY"
        class="baseline"
      />

      <!-- line -->
      <path :d="linePath" :stroke="color" stroke-width="1.6" fill="none" />

      <!-- y labels -->
      <g class="tick-label">
        <text
          v-for="t in yTicks"
          :key="`y-${t.value}`"
          :x="padding.left - 6"
          :y="t.y"
          text-anchor="end"
          dominant-baseline="central"
        >
          {{ fmtTick(t.value) }}
        </text>
      </g>

      <!-- x labels -->
      <g class="tick-label">
        <text
          v-for="(t, i) in xTicks"
          :key="`x-${i}`"
          :x="t.x"
          :y="height - 8"
          text-anchor="middle"
        >
          {{ t.label }}
        </text>
      </g>

      <!-- hover cursor -->
      <g v-if="hoverIdx != null">
        <line
          :x1="tipX"
          :x2="tipX"
          :y1="padding.top"
          :y2="padding.top + innerHeight"
          class="cursor"
        />
        <circle :cx="tipX" :cy="tipY" r="3.5" :fill="color" stroke="#fff" stroke-width="1.5" />
      </g>

      <!-- y axis label -->
      <text
        v-if="yLabel"
        :x="6"
        :y="padding.top + 4"
        class="axis-label"
        dominant-baseline="hanging"
      >
        {{ yLabel }}
      </text>
    </svg>
    <div v-if="hoverIdx != null" class="tooltip">
      <div class="tip-date">{{ validPoints[hoverIdx].x }}</div>
      <div class="tip-val">{{ fmtTick(validPoints[hoverIdx].y) }}</div>
    </div>
  </div>
</template>

<style scoped>
.chart-wrap {
  position: relative;
  width: 100%;
}
svg {
  width: 100%;
  height: auto;
  display: block;
  background: #fff;
  border: 1px solid #e5e7eb;
  border-radius: 4px;
  user-select: none;
}
.grid line {
  stroke: #f0f1f3;
  stroke-width: 1;
}
.baseline {
  stroke: #9ca3af;
  stroke-width: 1;
  stroke-dasharray: 4 4;
}
.cursor {
  stroke: #9ca3af;
  stroke-width: 1;
  stroke-dasharray: 2 3;
}
.tick-label text {
  fill: #6b7280;
  font-size: 11px;
}
.axis-label {
  fill: #9ca3af;
  font-size: 11px;
}
.tooltip {
  position: absolute;
  top: 8px;
  right: 8px;
  background: rgba(17, 24, 39, 0.85);
  color: #fff;
  font-size: 12px;
  padding: 4px 8px;
  border-radius: 4px;
  pointer-events: none;
  font-family: ui-monospace, monospace;
}
.tip-date {
  font-size: 11px;
  opacity: 0.7;
}
.tip-val {
  font-weight: 600;
}
</style>
