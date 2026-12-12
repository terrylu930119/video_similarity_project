<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch, nextTick } from 'vue'
import { useVirtualizer } from '@tanstack/vue-virtual'
import { AlertTriangle, Download, Edit3, ChevronRight, Plus, RotateCcw, Search, Square } from 'lucide-vue-next'
import ComparisonBuilder from '@/components/ComparisonBuilder.vue'
import MediaThumb from '@/components/MediaThumb.vue'
import ResultInspector from '@/components/ResultInspector.vue'
import { useWorkspace } from '@/composables/useWorkspace'
import { api } from '@/services/api'
import type { ComparisonResult, ReviewStatus } from '@/types/api'
import {
  errorCodeLabel,
  formatDuration,
  jobModeLabel,
  jobStatusClass,
  jobStatusLabel,
  matchTypeClass,
  matchTypeLabel,
  reviewStatusClass,
  reviewStatusLabel,
  sourceTypeLabel,
} from '@/utils/format'

const ws = useWorkspace()

// Table filtering & sorting
const searchQ = ref('')
const verdictFilter = ref<'all' | 'matched' | 'different'>('all')
const reviewFilter = ref<'all' | ReviewStatus>('all')
const sortBy = ref<'overall' | 'visual' | 'audio' | 'text'>('overall')

const { activeJob: job, showBuilder, selectedResult, isRunning, workspaceError, reconnecting } = ws
const view = ws.resultView
const inspecting = computed(
  () =>
    !!selectedResult.value &&
    (view.value === 'inspect' || (!view.value && job.value?.status === 'completed' && job.value.total_pairs === 1))
)

watch(
  () => job.value?.id,
  () => {
    queuedIds.value = []
    resetFilters()
  }
)
watch([searchQ, verdictFilter, reviewFilter, sortBy], () => scrollParentRef.value?.scrollTo(0, 0))
function inspect(id: string) {
  if (!inspecting.value) queuedIds.value = filteredResults.value.map((r) => r.id)
  ws.selectedResultId.value = id
  view.value = 'inspect'
}
function move(delta: number) {
  const items = reviewQueue.value
  const pos = selectedPosition.value?.index ?? (delta > 0 ? -1 : items.length)
  const next = items[pos + delta]
  if (next) inspect(next.id)
}
async function back() {
  view.value = 'list'
  await nextTick()
  if (selectedPosition.value) rowVirtualizer.value.scrollToIndex(selectedPosition.value.index, { align: 'auto' })
}

const filteredResults = computed<ComparisonResult[]>(() => {
  const rows = [...(ws.activeJob.value?.results || [])]
  const q = searchQ.value.trim().toLowerCase()
  const filtered = rows.filter((r) => {
    if (verdictFilter.value === 'matched' && r.match_type === 'different') return false
    if (verdictFilter.value === 'different' && r.match_type !== 'different') return false
    if (reviewFilter.value !== 'all' && r.review_status !== reviewFilter.value) return false
    if (q) {
      const hay =
        `${r.ref_title || ''} ${r.target_title || ''} ${r.match_type} ${matchTypeLabel(r.match_type)}`.toLowerCase()
      if (!hay.includes(q)) return false
    }
    return true
  })
  filtered.sort((a, b) => {
    if (sortBy.value === 'visual') return b.visual_score - a.visual_score
    if (sortBy.value === 'audio') return b.audio_score - a.audio_score
    if (sortBy.value === 'text') return b.text_score - a.text_score
    return b.overall_score - a.overall_score
  })
  return filtered
})

// Keep the current review queue stable when a decision removes a row from the active filter.
const queuedIds = ref<string[]>([])
const reviewQueue = computed(() => {
  if (!inspecting.value || !queuedIds.value.length) return filteredResults.value
  const byId = new Map(job.value?.results?.map((row) => [row.id, row]))
  return queuedIds.value.map((id) => byId.get(id)).filter((r): r is ComparisonResult => !!r)
})
const selectedPosition = computed(() => {
  if (!ws.selectedResult.value) return undefined
  const idx = reviewQueue.value.findIndex((r) => r.id === ws.selectedResult.value?.id)
  if (idx < 0) return undefined
  return { index: idx, total: reviewQueue.value.length }
})

// Virtualizer for large result lists
const scrollParentRef = ref<HTMLElement | null>(null)
const rowVirtualizer = useVirtualizer(
  computed(() => ({
    count: filteredResults.value.length,
    getScrollElement: () => scrollParentRef.value,
    estimateSize: () => 88,
    overscan: 8,
  }))
)

const jobProgressPct = computed(() => {
  const j = ws.activeJob.value
  if (!j) return 0
  if (j.status === 'completed' || j.status === 'partial') return 100
  const items = j.items || []
  if (!items.length) return 0
  const sum = items.reduce((acc, it) => acc + (it.percent || 0), 0)
  return Math.min(
    99,
    Math.round((0.8 * sum) / items.length + (20 * j.completed_pairs) / Math.max(1, j.total_pairs))
  )
})

const failedItems = computed(() => (ws.activeJob.value?.items || []).filter((i) => i.status === 'failed'))
const failedCount = computed(() => failedItems.value.length)
const jobItems = computed(() => ws.activeJob.value?.items || [])
const totalResultsCount = computed(() => ws.activeJob.value?.results?.length || 0)
const matchCount = computed(
  () => (ws.activeJob.value?.results || []).filter((r) => r.match_type !== 'different').length
)

function resetFilters() {
  searchQ.value = ''
  verdictFilter.value = 'all'
  reviewFilter.value = 'all'
}

function onKeyDown(e: KeyboardEvent) {
  if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector('.theater')) return
  const tag = (e.target as HTMLElement)?.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
  const list = reviewQueue.value
  if (!list.length || showBuilder.value || !inspecting.value) return

  if (e.key === 'j' || e.key === 'ArrowDown') {
    e.preventDefault()
    move(1)
  } else if (e.key === 'k' || e.key === 'ArrowUp') {
    e.preventDefault()
    move(-1)
  } else if (e.key === 'Escape') back()
}

onMounted(() => window.addEventListener('keydown', onKeyDown))
onUnmounted(() => window.removeEventListener('keydown', onKeyDown))
</script>

<template>
  <ComparisonBuilder v-if="showBuilder" />
  <ResultInspector
    v-else-if="job && inspecting && selectedResult"
    :result="selectedResult"
    :items="job.items"
    :position="selectedPosition"
    :job="job"
    :error="workspaceError"
    @move="move"
    @close="back"
    @review="ws.submitReview"
  />
  <div v-else-if="job" class="page results">
    <header class="page-head">
      <div class="job-summary">
        <h1>比對工作台</h1>
        <div class="inline">
          <span class="pill" :class="jobStatusClass(job.status)">{{ jobStatusLabel(job.status) }}</span>
          <span>{{ jobModeLabel(job.mode) }}</span>
          <span>門檻 {{ job.config.match_threshold ?? 60 }}%</span>
          <span class="tabular">{{ job.completed_pairs }} / {{ job.total_pairs }} 組</span>
        </div>
      </div>
      <div class="actions">
        <button
          v-if="['partial', 'failed', 'canceled'].includes(job.status)"
          class="btn"
          :disabled="ws.submitting.value"
          @click="ws.retryFailedItems"
        >
          <RotateCcw :size="16" />{{ job.status === 'canceled' ? '繼續任務' : '重試失敗' }}
        </button>
        <button v-if="isRunning" class="btn btn-danger" @click="ws.cancelActiveJob">
          <Square :size="15" />停止任務
        </button>
        <template v-else>
          <a
            v-for="fmt in ['csv', 'json'] as const"
            :key="fmt"
            class="btn btn-ghost"
            :href="api.exportJobUrl(job.id, fmt)"
            ><Download :size="15" />{{ fmt.toUpperCase() }}</a
          >
          <button class="btn" @click="ws.openBuilder('edit')"><Edit3 :size="15" />編輯比對</button>
          <button class="btn btn-primary" @click="ws.openBuilder()"><Plus :size="16" />新增比對</button>
        </template>
      </div>
    </header>
    <div v-if="reconnecting || workspaceError" class="feedback" role="alert">
      {{ workspaceError || '連線中斷，正在重新取得任務進度…' }}
    </div>
    <section v-if="isRunning" class="live" role="status">
      <div class="section-head">
        <h2 class="inline">
          <i class="spinner" />{{
            jobItems.every((it) => it.status === 'completed') ? '正在對齊片段與計算分數' : '正在準備影片與特徵'
          }}
        </h2>
        <strong>{{ jobProgressPct }}%</strong>
      </div>
      <progress max="100" :value="jobProgressPct" />
    </section>
    <details v-if="failedCount" open class="failed-panel">
      <summary><AlertTriangle :size="16" /> {{ failedCount }} 支影片處理失敗</summary>
      <div v-for="it in failedItems" :key="it.id">
        <strong>{{ it.title || it.source_uri || it.media_id }}</strong> · {{ errorCodeLabel(it.error_code || '') }}
        <p>{{ it.error_detail || it.message }}</p>
      </div>
    </details>
    <div v-if="isRunning && !totalResultsCount" class="running">
      <div v-for="it in jobItems" :key="it.id" class="progress-item">
        <MediaThumb class="thumb" :media-id="it.media_id" />
        <div class="info">
          <strong class="truncate">{{ it.title || it.source_uri || it.media_id }}</strong>
          <p>{{ it.message || '等待處理' }}</p>
        </div>
        <progress max="100" :value="it.percent || 0" />
        <span>{{ Math.round(it.percent || 0) }}%</span>
      </div>
    </div>
    <template v-else-if="totalResultsCount">
      <div class="section-head result-title">
        <h2 class="truncate" :title="job.ref_title || undefined">{{ job.ref_title || '批次比對結果' }}</h2>
        <span>{{ matchCount }} 組疑似重複</span>
      </div>
      <div class="toolbar">
        <div class="search">
          <Search :size="13" />
          <input v-model="searchQ" class="input" type="search" placeholder="搜尋影片標題或判定類型..." />
        </div>
        <div class="actions">
          <select aria-label="判定" v-model="verdictFilter" class="select">
            <option value="all">全部判定 ({{ totalResultsCount }})</option>
            <option value="matched">疑似重複 ({{ matchCount }})</option>
            <option value="different">無關內容</option>
          </select>
          <select aria-label="審核狀態" v-model="reviewFilter" class="select">
            <option value="all">全部審核狀態</option>
            <option value="unreviewed">待審核</option>
            <option value="confirmed">已確認重複</option>
            <option value="false_positive">已標記誤判</option>
            <option value="flagged">待追蹤</option>
          </select>
          <select aria-label="排序" v-model="sortBy" class="select">
            <option value="overall">依綜合分數</option>
            <option value="visual">依視覺分數</option>
            <option value="audio">依音訊分數</option>
            <option value="text">依文本分數</option>
          </select>
        </div>
      </div>
      <div v-if="!filteredResults.length" class="empty-state">
        <h2>沒有符合條件的結果</h2>
        <button class="btn" @click="resetFilters">清除篩選</button>
      </div>
      <div v-else ref="scrollParentRef" class="results-scroll">
        <div class="virtual" :style="{ height: rowVirtualizer.getTotalSize() + 'px' }">
          <button
            v-for="{ index, start } in rowVirtualizer.getVirtualItems()"
            :key="filteredResults[index].id"
            class="result-row"
            :class="{ selected: filteredResults[index].id === ws.selectedResultId.value && view === 'list' }"
            :style="{ transform: 'translateY(' + start + 'px)' }"
            @click="inspect(filteredResults[index].id)"
          >
            <template v-for="r in [filteredResults[index]]" :key="r.id">
              <MediaThumb class="thumb" :media-id="r.target_media_id" />
              <span class="info">
                <strong class="truncate" :title="[r.ref_title, r.target_title].join(' ↔ ')"
                  >{{ job.mode === 'all_pairs' ? r.ref_title + ' ↔ ' : ''
                  }}{{ r.target_title || r.target_media_id }}</strong
                >
                <span class="muted"
                  >{{ sourceTypeLabel(r.target_source_type) }} · {{ formatDuration(r.target_duration) }} · 覆蓋
                  {{ Math.round(Math.max(r.coverage_ref, r.coverage_target) * 100) }}%</span
                >
              </span>
              <span class="breakdown tabular"
                >視覺 {{ r.visual_score.toFixed(0) }}%　音訊
                {{ r.audio_available ? r.audio_score.toFixed(0) + '%' : '—' }}　文本
                {{ r.text_meaningful ? r.text_score.toFixed(0) + '%' : '—' }}</span
              >
              <span class="verdict"
                ><b class="tabular">{{ r.overall_score.toFixed(1) }}%</b>
                <span class="pill" :class="matchTypeClass(r.match_type)">{{ matchTypeLabel(r.match_type) }}</span>
              </span>
              <span class="review pill" :class="reviewStatusClass(r.review_status)">{{
                reviewStatusLabel(r.review_status)
              }}</span>
              <ChevronRight class="arrow" :size="18" />
            </template>
          </button>
        </div>
      </div>
    </template>
    <div v-else class="empty-state">
      <h2>{{ job.status === 'canceled' ? '任務已取消' : '尚未產生比對結果' }}</h2>
      <p>{{ job.status === 'canceled' ? '繼續任務即可接續已完成的進度。' : '請檢查來源或編輯比對後重試。' }}</p>
    </div>
  </div>
</template>

<style scoped>
.results {
  display: flex;
  flex-direction: column;
}
.results > * {
  flex-shrink: 0;
}
.job-summary .inline {
  margin-top: 10px;
  color: var(--text-secondary);
  flex-wrap: wrap;
  gap: 14px;
}
.live {
  margin-bottom: 22px;
}
progress {
  appearance: none;
  border: none;
  height: 6px;
  width: 100%;
  border-radius: 6px;
  overflow: hidden;
  background: var(--border-subtle);
}
progress::-webkit-progress-bar {
  background: transparent;
}
progress::-webkit-progress-value {
  background: var(--accent);
  border-radius: 6px;
  transition: width var(--ease-ui);
}
progress::-moz-progress-bar {
  background: var(--accent);
}
.failed-panel {
  color: var(--status-danger);
  padding: 14px 18px;
  background: var(--status-danger-soft);
  border-radius: var(--radius-md);
  margin-bottom: 18px;
  max-height: 26vh;
  overflow: auto;
  overflow-wrap: anywhere;
}
summary {
  cursor: pointer;
  font-weight: 600;
}
summary svg {
  vertical-align: middle;
}
.failed-panel div {
  margin-top: 12px;
  font-size: var(--small);
}
.failed-panel p {
  color: var(--text-secondary);
}
.result-title {
  margin-bottom: 20px;
  color: var(--text-secondary);
  flex-wrap: nowrap;
}
.result-title h2 {
  color: var(--text-primary);
}
.result-title span {
  white-space: nowrap;
}
.results .results-scroll {
  position: relative;
  flex: 1 0 172px;
  overflow: auto;
}
.virtual {
  position: relative;
}
.result-row,
.progress-item {
  display: flex;
  align-items: center;
  gap: clamp(10px, 1.5vw, 24px);
  padding: 12px;
  border-bottom: 1px solid var(--border-subtle);
  text-align: left;
}
.result-row {
  position: absolute;
  top: 0;
  width: 100%;
  height: 88px;
}
.result-row:hover {
  background: var(--bg-hover);
}
.result-row.selected {
  background: var(--accent-soft);
}
.info {
  flex: 1;
  min-width: 0;
}
.info strong {
  display: block;
  font-size: 15px;
  margin-bottom: 6px;
}
.info p,
.info span,
.breakdown {
  color: var(--text-muted);
  font-size: var(--small);
  overflow-wrap: anywhere;
}
.progress-item > span {
  flex: 0 0 4em;
  text-align: right;
  font-variant-numeric: lining-nums tabular-nums;
}
.progress-item progress {
  flex: 0 0 20%;
  width: 20%;
}
.thumb {
  width: 94px;
  height: 56px;
  border-radius: var(--radius-sm);
}
.verdict {
  display: grid;
  justify-items: end;
  gap: 3px;
  min-width: 82px;
}
.verdict b {
  font-size: 17px;
}
.review {
  width: 84px;
  justify-content: center;
  background: none;
  box-shadow: none;
}
@media (max-width: 1140px) {
  .breakdown {
    display: none;
  }
}
@media (max-width: 720px) {
  .thumb {
    width: 64px;
    height: 46px;
  }
  .review,
  .arrow,
  .progress-item progress {
    display: none;
  }
  .result-row,
  .progress-item {
    padding-inline: 0;
  }
  .info span {
    font-size: 11px;
  }
  .info strong {
    font-size: 13px;
  }
  .toolbar .actions {
    width: 100%;
  }
  .toolbar select {
    flex: 1;
    font-size: 12px;
    padding-left: 6px;
  }
}
@media (max-width: 420px) {
  .thumb {
    display: none;
  }
}
</style>
