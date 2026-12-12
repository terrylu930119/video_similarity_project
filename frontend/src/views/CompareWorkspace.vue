<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useVirtualizer } from '@tanstack/vue-virtual'
import {
  AlertTriangle,
  Download,
  Edit3,
  Layers,
  Plus,
  RotateCcw,
  Search,
  Square,
} from 'lucide-vue-next'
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
  pipelineLabel,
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

const showBuilder = ws.showBuilder

const filteredResults = computed<ComparisonResult[]>(() => {
  const rows = [...(ws.activeJob.value?.results || [])]
  const q = searchQ.value.trim().toLowerCase()
  const filtered = rows.filter((r) => {
    if (verdictFilter.value === 'matched' && r.match_type === 'different') return false
    if (verdictFilter.value === 'different' && r.match_type !== 'different') return false
    if (reviewFilter.value !== 'all' && r.review_status !== reviewFilter.value) return false
    if (q) {
      const hay = `${r.ref_title || ''} ${r.target_title || ''} ${r.match_type}`.toLowerCase()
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

const selectedPosition = computed(() => {
  if (!ws.selectedResult.value) return undefined
  const idx = filteredResults.value.findIndex((r) => r.id === ws.selectedResult.value?.id)
  if (idx < 0) return undefined
  return { index: idx, total: filteredResults.value.length }
})

// Virtualizer for large result lists
const scrollParentRef = ref<HTMLElement | null>(null)
const rowVirtualizer = useVirtualizer(
  computed(() => ({
    count: filteredResults.value.length,
    getScrollElement: () => scrollParentRef.value,
    estimateSize: () => 62,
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
  return Math.min(99, Math.round(0.8 * sum / items.length + 20 * j.completed_pairs / Math.max(1, j.total_pairs)))
})

const failedItems = computed(() => (ws.activeJob.value?.items || []).filter((i) => i.status === 'failed'))
const failedCount = computed(() => failedItems.value.length)
const jobItems = computed(() => ws.activeJob.value?.items || [])
const totalResultsCount = computed(() => ws.activeJob.value?.results?.length || 0)
const matchCount = computed(() => (ws.activeJob.value?.results || []).filter((r) => r.match_type !== 'different').length)

function resetFilters() {
  searchQ.value = ''
  verdictFilter.value = 'all'
  reviewFilter.value = 'all'
}

function onKeyDown(e: KeyboardEvent) {
  if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector('.theater')) return
  const tag = (e.target as HTMLElement)?.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
  const list = filteredResults.value
  if (!list.length || showBuilder.value) return

  const curIdx = list.findIndex((r) => r.id === ws.selectedResultId.value)
  if (e.key === 'j' || e.key === 'ArrowDown') {
    e.preventDefault()
    const next = list[Math.min(list.length - 1, curIdx + 1)]
    if (next) { ws.selectedResultId.value = next.id; rowVirtualizer.value.scrollToIndex(list.indexOf(next)) }
  } else if (e.key === 'k' || e.key === 'ArrowUp') {
    e.preventDefault()
    const prev = list[Math.max(0, curIdx - 1)]
    if (prev) { ws.selectedResultId.value = prev.id; rowVirtualizer.value.scrollToIndex(list.indexOf(prev)) }
  } else if (ws.selectedResult.value) {
    if (e.key === '1') ws.submitReview(ws.selectedResult.value.id, 'confirmed')
    if (e.key === '2') ws.submitReview(ws.selectedResult.value.id, 'false_positive')
    if (e.key === '3') ws.submitReview(ws.selectedResult.value.id, 'flagged')
  }
}

onMounted(() => window.addEventListener('keydown', onKeyDown))
onUnmounted(() => window.removeEventListener('keydown', onKeyDown))
</script>

<template>
  <div class="workspace-shell">
    <!-- Mode 1: Focused Comparison Builder -->
    <ComparisonBuilder v-if="showBuilder" />

    <!-- Mode 2: Active Job Results + Dual Video Studio Inspector -->
    <template v-else-if="ws.activeJob.value">
      <div class="workspace-main">
        <!-- Compact 1-Line Job Summary Topbar -->
        <header class="job-topbar">
          <div class="job-summary">
            <span class="pill" :class="jobStatusClass(ws.activeJob.value.status)">
              {{ jobStatusLabel(ws.activeJob.value.status) }}
            </span>
            <span class="job-title">
              {{ ws.activeJob.value.mode === 'all_pairs' ? '批次去重 N×N' : (ws.activeJob.value.ref_title || '1 對多比對') }}
            </span>
            <span class="job-meta-tags">
              <span>門檻 {{ ws.activeJob.value.config.match_threshold ?? 60 }}%</span>
              <span>{{ jobModeLabel(ws.activeJob.value.mode) }}</span>
              <span>·</span>
              <span>{{ pipelineLabel(ws.activeJob.value.pipeline_mode) }}</span>
              <span>·</span>
              <span class="mono">{{ ws.activeJob.value.completed_pairs }} / {{ ws.activeJob.value.total_pairs }} 組</span>
              <span v-if="matchCount > 0" class="match-chip mono">{{ matchCount }} 疑似重複</span>
              <span v-if="failedCount > 0" class="failed-chip mono">{{ failedCount }} 失敗</span>
            </span>
          </div>

          <div class="job-actions">
            <button v-if="['failed', 'partial', 'canceled'].includes(ws.activeJob.value.status)" class="btn btn-sm" @click="ws.retryFailedItems()">
              <RotateCcw :size="12" /> {{ ws.activeJob.value.status === 'canceled' ? '繼續任務' : '重試失敗' }}
            </button>
            <button v-if="ws.isRunning.value" class="btn btn-danger btn-sm" @click="ws.cancelActiveJob()">
              <Square :size="12" /> 停止任務
            </button>
            <template v-else>
              <a :href="api.exportJobUrl(ws.activeJob.value.id, 'csv')" class="btn btn-ghost btn-sm">
                <Download :size="12" /> CSV
              </a>
              <a :href="api.exportJobUrl(ws.activeJob.value.id, 'json')" class="btn btn-ghost btn-sm">
                <Download :size="12" /> JSON
              </a>
            </template>
            <button class="btn btn-sm" @click="ws.openBuilder('edit')">
              <Edit3 :size="12" /> 編輯比對
            </button>
            <button class="btn btn-primary btn-sm" @click="ws.openBuilder('new')">
              <Plus :size="12" /> 新增比對
            </button>
          </div>
        </header>

        <!-- Live Progress Line -->
        <div v-if="ws.reconnecting.value" role="status" class="error-banner">連線中斷，正在重新取得任務進度…</div>
        <div v-if="ws.isRunning.value" role="status" class="live-status">
          {{ jobItems.every(it => it.status === 'completed') ? '正在對齊片段與計算分數' : '正在準備影片與特徵' }}
          · {{ jobProgressPct }}% · 已完成 {{ ws.activeJob.value.completed_pairs }} / {{ ws.activeJob.value.total_pairs }} 組
        </div>
        <div v-if="ws.isRunning.value" class="progress-track">
          <div class="progress-fill" :style="{ width: jobProgressPct + '%' }" />
        </div>

        <div v-if="ws.workspaceError.value" class="error-banner">{{ ws.workspaceError.value }}</div>

        <!-- Results Filter Bar -->
        <div class="filter-bar">
          <div class="search-wrap">
            <Search :size="13" />
            <input v-model="searchQ" class="search-input" type="text" placeholder="搜尋影片標題或判定類型..." />
          </div>
          <div class="filter-controls">
            <select v-model="verdictFilter" class="select select-sm">
              <option value="all">全部判定 ({{ ws.activeJob.value.results?.length || 0 }})</option>
              <option value="matched">疑似重複 ({{ matchCount }})</option>
              <option value="different">無關內容</option>
            </select>
            <select v-model="reviewFilter" class="select select-sm">
              <option value="all">全部審核狀態</option>
              <option value="unreviewed">待審核</option>
              <option value="confirmed">已確認重複</option>
              <option value="false_positive">已標記誤判</option>
              <option value="flagged">待追蹤</option>
            </select>
            <select v-model="sortBy" class="select select-sm">
              <option value="overall">依綜合分數</option>
              <option value="visual">依視覺分數</option>
              <option value="audio">依音訊分數</option>
              <option value="text">依文本分數</option>
            </select>
          </div>
        </div>

        <!-- Results & Failed Items -->
        <div ref="scrollParentRef" class="results-scroll">
          <!-- Failed Items Diagnostic Panel -->
          <div v-if="failedItems.length > 0" class="failed-panel">
            <div class="failed-panel-head">
              <div class="failed-panel-title">
                <AlertTriangle :size="14" />
                <span>{{ failedItems.length }} 個項目處理失敗</span>
              </div>
              <button v-if="!ws.isRunning.value" class="btn btn-sm" @click="ws.retryFailedItems()">
                <RotateCcw :size="12" /> 重試失敗
              </button>
            </div>
            <div class="failed-list">
              <div v-for="it in failedItems" :key="it.id" class="failed-row">
                <div class="failed-row-top">
                  <span class="pill">{{ it.role === 'ref' ? '參考' : '目標' }}</span>
                  <span class="failed-title">{{ it.title || it.source_uri || it.media_id }}</span>
                  <span v-if="it.error_code" class="pill pill-danger">{{ errorCodeLabel(it.error_code) }}</span>
                </div>
                <div class="failed-detail">{{ it.error_detail || it.message || '未知錯誤' }}</div>
              </div>
            </div>
          </div>

          <div v-if="!filteredResults.length && ws.isRunning.value" class="running-panel">
            <div class="running-head">
              <Layers :size="16" class="empty-icon" />
              <div>
                <div class="empty-title">正在取得影片與解析特徵...</div>
                <div class="empty-sub">完成下載與特徵抽取後，比對結果將即時顯示於此。</div>
              </div>
            </div>
            <div class="item-progress-list">
              <div v-for="it in jobItems" :key="it.id" class="item-prog-row">
                <div class="item-prog-top">
                  <span class="pill">{{ it.role === 'ref' ? '參考' : '目標' }}</span>
                  <span class="item-prog-title">{{ it.title || it.source_uri || it.media_id }}</span>
                  <span class="item-prog-msg">{{ it.message || it.phase }}</span>
                  <span class="mono item-prog-pct">{{ it.percent || 0 }}%</span>
                </div>
                <div class="item-prog-bar">
                  <div class="item-prog-fill" :style="{ width: `${it.percent || 0}%` }" />
                </div>
              </div>
            </div>
          </div>

          <div v-else-if="!filteredResults.length && totalResultsCount === 0 && failedItems.length > 0" class="empty-state-compact">
            <div class="empty-sub">尚無可比對的成功影片，請檢視上方失敗原因或點擊「重試失敗」。</div>
          </div>

          <div v-else-if="!filteredResults.length && totalResultsCount === 0 && ws.activeJob.value.status === 'canceled'" class="empty-state">
            <div class="empty-title">任務已取消，尚未產生比對結果</div>
          </div>

          <div v-else-if="!filteredResults.length" class="empty-state">
            <div class="empty-title">沒有符合篩選條件的比對結果</div>
            <button v-if="totalResultsCount > 0" class="btn btn-sm" @click="resetFilters">清除篩選</button>
          </div>

          <div v-else class="virt-container" :style="{ height: `${rowVirtualizer.getTotalSize()}px` }">
            <div
              v-for="vRow in rowVirtualizer.getVirtualItems()"
              :key="filteredResults[vRow.index].id"
              class="result-row" role="button" tabindex="0"
              @keydown.enter="ws.selectedResultId.value = filteredResults[vRow.index].id"
              :class="{ selected: ws.selectedResultId.value === filteredResults[vRow.index].id }"
              :style="{ transform: `translateY(${vRow.start}px)` }"
              @click="ws.selectedResultId.value = filteredResults[vRow.index].id"
            >
              <MediaThumb
                class="row-thumb"
                :media-id="filteredResults[vRow.index].target_media_id"
              />
              <div class="row-main">
                <div class="row-title">
                  <span v-if="ws.activeJob.value.mode === 'all_pairs'" class="ref-prefix">
                    {{ filteredResults[vRow.index].ref_title }} ↔
                  </span>
                  {{ filteredResults[vRow.index].target_title || filteredResults[vRow.index].target_media_id }}
                </div>
                <div class="row-sub">
                  <span>{{ sourceTypeLabel(filteredResults[vRow.index].target_source_type) }}</span>
                  <span class="mono">{{ formatDuration(filteredResults[vRow.index].target_duration) }}</span>
                  <span class="mono">覆蓋 {{ (Math.max(filteredResults[vRow.index].coverage_ref, filteredResults[vRow.index].coverage_target) * 100).toFixed(0) }}%</span>
                </div>
              </div>

              <span class="pill" :class="matchTypeClass(filteredResults[vRow.index].match_type)">
                {{ matchTypeLabel(filteredResults[vRow.index].match_type) }}
              </span>

              <div v-if="!ws.selectedResult.value" class="row-modalities mono">
                <span title="視覺">V {{ filteredResults[vRow.index].visual_score.toFixed(0) }}</span>
                <span title="音訊">A {{ filteredResults[vRow.index].audio_available ? filteredResults[vRow.index].audio_score.toFixed(0) : '--' }}</span>
                <span title="文本">T {{ filteredResults[vRow.index].text_meaningful ? filteredResults[vRow.index].text_score.toFixed(0) : '--' }}</span>
              </div>

              <div class="row-score mono">{{ filteredResults[vRow.index].overall_score.toFixed(1) }}%</div>

              <span class="pill" :class="reviewStatusClass(filteredResults[vRow.index].review_status)">
                {{ reviewStatusLabel(filteredResults[vRow.index].review_status) }}
              </span>
            </div>
          </div>
        </div>
      </div>

      <!-- Right Dual-Video Studio Inspector -->
      <ResultInspector
        v-if="ws.selectedResult.value"
        :result="ws.selectedResult.value"
        :items="ws.activeJob.value?.items"
        :position="selectedPosition"
        @close="ws.selectedResultId.value = null"
        @review="(id, st, note) => ws.submitReview(id, st, note)"
      />
    </template>
  </div>
</template>

<style scoped>
.workspace-shell {
  display: flex;
  width: 100%;
  height: 100%;
  overflow: hidden;
}

.workspace-main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.job-topbar {
  min-height: 48px;
  padding: 6px 14px;
  border-bottom: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-shrink: 0;
}

.job-summary {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 8px;
  min-width: 0;
  flex: 1;
  overflow: hidden;
}

.job-title {
  font-weight: 600;
  font-size: 13px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 200px;
}

.job-meta-tags {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-muted);
  white-space: nowrap;
}

.row-thumb {
  width: 64px;
  height: 36px;
  flex-shrink: 0;
}

.match-chip {
  color: var(--status-warning);
  font-weight: 500;
}

.failed-chip {
  color: var(--status-danger);
  font-weight: 500;
}

.job-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.progress-track {
  height: 3px;
  background: var(--bg-app);
  flex-shrink: 0;
}

.progress-fill {
  height: 100%;
  background: var(--accent);
  transition: width 220ms ease;
}

.error-banner {
  margin: 8px 14px 0;
  padding: 8px 12px;
  border-radius: var(--radius-sm);
  background: var(--status-danger-soft);
  color: var(--status-danger);
  font-size: 12.5px;
}

.filter-bar {
  padding: 8px 14px;
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-shrink: 0;
}

.search-wrap {
  display: flex;
  align-items: center;
  gap: 6px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 0 8px;
  height: 28px;
  flex: 1 1 180px;
  max-width: 280px;
  color: var(--text-muted);
}

.search-input {
  border: none;
  outline: none;
  background: transparent;
  width: 100%;
  color: var(--text-primary);
  font-size: 12px;
}

.filter-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.select-sm {
  height: 28px;
  padding: 2px 8px;
  font-size: 12px;
  width: auto;
}

.results-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 10px 14px;
}

.virt-container {
  position: relative;
  width: 100%;
}

.result-row {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 56px;
  padding: 0 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  display: flex;
  align-items: center;
  gap: 10px;
  cursor: pointer;
  transition: background var(--ease-ui), border-color var(--ease-ui);
}

.result-row:hover {
  background: var(--bg-hover);
}

.result-row.selected {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.row-main {
  flex: 1;
  min-width: 0;
}

.row-title {
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.ref-prefix {
  color: var(--text-muted);
  margin-right: 4px;
}

.row-sub {
  display: flex;
  gap: 8px;
  font-size: 11px;
  color: var(--text-muted);
}

.row-modalities {
  display: flex;
  gap: 10px;
  font-size: 11.5px;
  color: var(--text-secondary);
}

.row-score {
  width: 56px;
  text-align: right;
  font-weight: 600;
  font-size: 13.5px;
}

.empty-state {
  height: 100%;
  min-height: 220px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  gap: 8px;
  color: var(--text-secondary);
}

.empty-icon {
  color: var(--text-muted);
}

.empty-title {
  font-weight: 600;
  font-size: 14px;
  color: var(--text-primary);
}

.empty-sub {
  max-width: 440px;
  font-size: 12.5px;
  color: var(--text-muted);
}

.failed-panel {
  margin-bottom: 12px;
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--status-danger-soft);
  background: var(--bg-surface);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.failed-panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.failed-panel-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  font-size: 12.5px;
  color: var(--status-danger);
}

.failed-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.failed-row {
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  background: var(--bg-app);
  border: 1px solid var(--border-subtle);
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.failed-row-top {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.failed-title {
  flex: 1;
  min-width: 0;
  font-size: 12.5px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.failed-detail {
  font-size: 12px;
  color: var(--text-secondary);
  word-break: break-word;
}

.running-panel {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-surface);
}

.running-head {
  display: flex;
  align-items: center;
  gap: 10px;
}

.item-progress-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.item-prog-row {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  background: var(--bg-app);
  border: 1px solid var(--border-subtle);
}

.item-prog-top {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}

.item-prog-title {
  flex: 1;
  min-width: 0;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.item-prog-msg {
  color: var(--text-muted);
  font-size: 11.5px;
}

.item-prog-pct {
  width: 36px;
  text-align: right;
  font-size: 11.5px;
}

.item-prog-bar {
  height: 3px;
  border-radius: 2px;
  background: var(--border-subtle);
  overflow: hidden;
}

.item-prog-fill {
  height: 100%;
  background: var(--accent);
  transition: width 220ms ease;
}

.empty-state-compact {
  padding: 12px 4px;
  text-align: center;
}
.live-status { padding: 8px 16px; color: var(--accent-ink); background: var(--accent-soft); }
.job-actions, .job-summary, .filter-bar, .filter-controls { flex-wrap: wrap; }
@media(max-width: 1080px) {
  .workspace-shell:has(.inspector) .workspace-main { display: none; }
  .workspace-shell :deep(.inspector) { width: 100%; }
}
@media(max-width: 700px) {
  .job-meta-tags, .row-modalities, .result-row > .pill:last-child { display:none; }
  .job-topbar, .filter-bar { height:auto; padding:8px; }
  .job-actions { gap: 4px; }
  .row-thumb { display:none; }
  .filter-controls { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); width:100%; }
  .filter-controls select { min-width:0; }
}
</style>
