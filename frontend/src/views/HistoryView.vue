<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { Download, ExternalLink, RefreshCw, RotateCcw, Search, History, Plus } from 'lucide-vue-next'
import { useWorkspace } from '@/composables/useWorkspace'
import { api } from '@/services/api'
import type { JobRecord } from '@/types/api'
import { jobModeLabel, jobStatusClass, jobStatusLabel } from '@/utils/format'

const ws = useWorkspace()
const jobs = ref<JobRecord[]>([])
const loading = ref(false)
const opening = ref('')

const query = ref('')
const scope = ref('all')
const error = ref('')
const visible = computed(() =>
  jobs.value.filter((j) => {
    const text = [j.ref_title, j.id, jobModeLabel(j.mode)].join(' ').toLowerCase()
    if (!text.includes(query.value.trim().toLowerCase())) return false
    if (scope.value === 'attention') return ['failed', 'partial', 'canceled'].includes(j.status)
    if (scope.value === 'matches') return !!j.match_count
    return scope.value === 'all' || j.status === scope.value
  })
)

async function open(id: string, retry = false) {
  if (opening.value) return
  opening.value = id
  error.value = ''
  try {
    if (retry) await api.retryFailed(id)
    await ws.openJob(id)
  } catch (e: any) {
    error.value = e.response?.data?.detail || '無法開啟任務，請重新整理後再試。'
  } finally {
    opening.value = ''
  }
}

async function loadJobs() {
  loading.value = true
  try {
    error.value = ''
    jobs.value = await api.listJobs()
  } catch {
    error.value = '無法取得任務紀錄，請檢查後端連線。'
  } finally {
    loading.value = false
  }
}

onMounted(loadJobs)

function formatDate(ts: number) {
  return new Date(ts * 1000).toLocaleString('zh-TW', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function clearFilters() {
  scope.value = 'all'
  query.value = ''
}
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h1>任務紀錄</h1>
        <p>查看最近 50 筆任務、繼續中斷的比對，或匯出審核紀錄。</p>
      </div>
      <button class="btn btn-ghost" @click="loadJobs"><RefreshCw :size="13" /> 重新整理</button>
    </header>

    <div class="toolbar tools">
      <label class="search"
        ><Search :size="16" /><input
          type="search"
          v-model="query"
          class="input"
          placeholder="搜尋參考影片、模式或任務編號"
      /></label>
      <select class="select" v-model="scope" aria-label="篩選任務">
        <option value="all">全部任務</option>
        <option value="matches">有疑似重複</option>
        <option value="running">分析中</option>
        <option value="attention">失敗或中斷</option>
        <option value="completed">已完成</option>
      </select>
      <span class="muted">顯示 {{ visible.length }} / {{ jobs.length }} 筆</span>
    </div>
    <div v-if="error" class="feedback" role="alert">{{ error }}</div>
    <div v-if="loading && !jobs.length" class="empty-state" role="status"><i class="spinner" />載入任務中…</div>
    <div v-else-if="!jobs.length && !error" class="empty-state">
      <History :size="40" />
      <h2>尚無任務紀錄</h2>
      <button class="btn btn-primary" @click="ws.openBuilder()"><Plus :size="16" />建立比對任務</button>
    </div>
    <div v-else-if="!visible.length && !error" class="empty-state">
      <h2>沒有符合條件的任務</h2>
      <button
        class="btn"
        @click="clearFilters"
      >
        清除篩選
      </button>
    </div>
    <div v-else-if="visible.length" class="history">
      <div class="row labels">
        <span>任務 / 建立時間</span><span>狀態</span><span>配對進度</span><span>疑似重複</span><span>操作</span>
      </div>
      <div v-for="j in visible" :key="j.id" class="row">
        <button class="name" :title="j.ref_title || j.id" @click="open(j.id)">
          <strong class="truncate">{{ j.ref_title || (j.mode === 'all_pairs' ? '批次比對' : j.id) }}</strong>
          <small>{{ formatDate(j.created_at) }} · {{ jobModeLabel(j.mode) }} · {{ j.id }}</small>
        </button>
        <span class="pill" :class="jobStatusClass(j.status)">{{ jobStatusLabel(j.status) }}</span>
        <span class="tabular"><small>配對 </small>{{ j.completed_pairs }} / {{ j.total_pairs }}</span>
        <span class="tabular"><small>疑似重複 </small>{{ j.match_count ?? 0 }}</span>
        <div class="actions">
          <button
            v-if="['failed', 'partial', 'canceled'].includes(j.status)"
            class="btn btn-sm"
            :disabled="!!opening"
            @click="open(j.id, true)"
          >
            <RotateCcw :size="14" />重試
          </button>
          <a :href="api.exportJobUrl(j.id, 'csv')" class="btn btn-ghost btn-sm"><Download :size="15" /> CSV</a>
          <button class="btn btn-sm" :disabled="!!opening" @click="open(j.id)">
            <ExternalLink :size="14" />{{ opening === j.id ? '開啟中' : '開啟' }}
          </button>
        </div>
      </div>
    </div>
  </div>
</template>
<style scoped>
.tools .search {
  margin-right: auto;
}
.row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) repeat(3, minmax(90px, 11%)) 232px;
  justify-items: start;
  gap: 10px;
  padding: 18px 6px;
  align-items: center;
  border-bottom: 1px solid var(--border-subtle);
}
.row:not(.labels):hover {
  background: var(--bg-hover);
}
.name {
  min-width: 0;
  text-align: left;
  width: 100%;
}
.name strong {
  display: block;
  font-size: 15px;
  margin-bottom: 4px;
}
.name:hover strong {
  color: var(--accent-ink);
}
.row small,
.labels {
  font-size: var(--small);
  color: var(--text-muted);
}
.labels {
  padding-block: 12px;
}
.row > :last-child {
  justify-self: end;
}
.tabular small {
  display: none;
}
@media (max-width: 960px) {
  .row {
    grid-template-columns: 1fr auto;
    padding-block: 14px;
  }
  .labels {
    display: none;
  }
  .tabular small {
    display: inline;
  }
  .row > .actions {
    grid-column: 1/-1;
  }
  .row > span:nth-child(even) {
    justify-self: end;
  }
  .row small {
    font-size: 12px;
  }
}
</style>
