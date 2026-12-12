<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { Download, ExternalLink, RefreshCw, RotateCcw } from 'lucide-vue-next'
import { useWorkspace } from '@/composables/useWorkspace'
import { api } from '@/services/api'
import type { JobRecord } from '@/types/api'
import { jobModeLabel, jobStatusClass, jobStatusLabel, pipelineLabel } from '@/utils/format'

const ws = useWorkspace()
const jobs = ref<JobRecord[]>([])
const loading = ref(false)

const query = ref('')
const scope = ref('all')
const error = ref('')
const visible = computed(() => jobs.value.filter(j => {
  const text = [j.ref_title, j.id, jobModeLabel(j.mode)].join(' ').toLowerCase()
  if (!text.includes(query.value.trim().toLowerCase())) return false
  if (scope.value === 'attention') return ['failed', 'partial', 'canceled'].includes(j.status)
  if (scope.value === 'matches') return !!j.match_count
  return scope.value === 'all' || j.status === scope.value
}))

async function open(id: string, retry = false) {
  error.value = ''
  try {
    if (retry) await api.retryFailed(id)
    await ws.openJob(id)
  } catch (e: any) {
    error.value = e.response?.data?.detail || '無法開啟任務，請重新整理後再試。'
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

</script>

<template>
  <div class="view-page">
    <header class="view-header">
      <div>
        <h2>任務紀錄</h2>
        <p>查看最近 50 筆任務、繼續中斷的比對，或匯出審核紀錄。</p>
      </div>
      <button class="btn btn-ghost" @click="loadJobs"><RefreshCw :size="13" /> 重新整理</button>
    </header>

    <div class="tools">
      <input type="search" v-model="query" class="input" placeholder="搜尋參考影片、模式或任務編號" />
      <select class="select" v-model="scope" aria-label="篩選任務">
        <option value="all">全部任務</option>
        <option value="matches">有疑似重複</option>
        <option value="running">分析中</option>
        <option value="attention">失敗或中斷</option>
        <option value="completed">已完成</option>
      </select>
      <span>{{ visible.length }} / {{ jobs.length }}</span>
    </div>
    <div v-if="error" role="alert">{{ error }}</div>
    <div class="table-wrap">
      <div v-if="loading && !jobs.length" class="empty-msg">載入任務紀錄中...</div>
      <div v-else-if="!jobs.length" class="empty-msg">尚無比對任務紀錄。</div>

      <div v-else-if="!visible.length" class="empty-msg">沒有符合條件的任務</div>
      <table v-else class="hist-table">
        <thead>
          <tr>
            <th>時間</th>
            <th>模式</th>
            <th>參考影片</th>
            <th>狀態</th>
            <th>配對進度</th>
            <th>疑似重複</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="j in visible" :key="j.id">
            <td class="mono">{{ formatDate(j.created_at) }}</td>
            <td>{{ jobModeLabel(j.mode) }} · {{ pipelineLabel(j.pipeline_mode) }}</td>
            <td class="title-cell">{{ j.ref_title || (j.mode === 'all_pairs' ? '多影片去重' : j.id) }}</td>
            <td>
              <span class="pill" :class="jobStatusClass(j.status)">
                {{ jobStatusLabel(j.status) }}
              </span>
            </td>
            <td class="mono">{{ j.completed_pairs }} / {{ j.total_pairs }}</td>
            <td class="mono">{{ j.match_count ?? 0 }}</td>
            <td class="ops">
              <button class="btn btn-sm" @click="open(j.id)"><ExternalLink :size="12" /> 開啟</button>
              <button v-if="['failed','partial','canceled'].includes(j.status)" class="btn btn-sm" @click="open(j.id,true)"><RotateCcw :size="12" /> 重試</button>
              <a :href="api.exportJobUrl(j.id, 'csv')" class="btn btn-ghost btn-sm"><Download :size="12" /> CSV</a>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<style scoped>
.view-page {
  height: 100%;
  display: flex;
  flex-direction: column;
  padding: 16px 20px;
  gap: 14px;
  overflow: hidden;
}

.view-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
}

.view-header h2 {
  margin: 0;
  font-size: 16px;
}

.view-header p {
  margin: 2px 0 0;
  font-size: 12.5px;
  color: var(--text-muted);
}

.table-wrap {
  flex: 1;
  overflow-y: auto;
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  background: var(--bg-surface);
}

.empty-msg {
  padding: 48px;
  text-align: center;
  color: var(--text-muted);
}

.hist-table {
  width: 100%;
  border-collapse: collapse;
}

.hist-table th,
.hist-table td {
  padding: 10px 12px;
  border-bottom: 1px solid var(--border-subtle);
  text-align: left;
  font-size: 12.5px;
}

.hist-table th {
  font-size: 11.5px;
  color: var(--text-muted);
  font-weight: 600;
  background: var(--bg-elevated);
}

.title-cell {
  max-width: 280px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.ops {
  display: flex;
  gap: 6px;
}
.tools { display:flex; align-items:center; gap:12px; white-space:nowrap; }
.tools input { max-width:360px; min-width:0; }
.tools select { width:auto; }
.table-wrap { overflow:auto; }
.hist-table { min-width:780px; }
[role=alert] { color:var(--status-danger); }
</style>
