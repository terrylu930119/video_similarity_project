<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { Download, ExternalLink, RefreshCw, RotateCcw } from 'lucide-vue-next'
import { useWorkspace } from '@/composables/useWorkspace'
import { api } from '@/services/api'
import type { JobRecord } from '@/types/api'
import { jobModeLabel, jobStatusClass, jobStatusLabel, pipelineLabel } from '@/utils/format'

const ws = useWorkspace()
const jobs = ref<JobRecord[]>([])
const loading = ref(false)

async function loadJobs() {
  loading.value = true
  try {
    jobs.value = await api.listJobs()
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

async function retry(id: string) {
  await api.retryFailed(id)
  await ws.openJob(id)
}
</script>

<template>
  <div class="view-page">
    <header class="view-header">
      <div>
        <h2>任務紀錄</h2>
        <p>所有歷史比對任務、人工審核狀態與報表皆已持久化儲存於本機資料庫。</p>
      </div>
      <button class="btn btn-ghost" @click="loadJobs"><RefreshCw :size="13" /> 重新整理</button>
    </header>

    <div class="table-wrap">
      <div v-if="loading && !jobs.length" class="empty-msg">載入任務紀錄中...</div>
      <div v-else-if="!jobs.length" class="empty-msg">尚無比對任務紀錄。</div>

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
          <tr v-for="j in jobs" :key="j.id">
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
              <button class="btn btn-sm" @click="ws.openJob(j.id)"><ExternalLink :size="12" /> 開啟</button>
              <button v-if="j.failed_items > 0" class="btn btn-sm" @click="retry(j.id)"><RotateCcw :size="12" /> 重試</button>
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
</style>
