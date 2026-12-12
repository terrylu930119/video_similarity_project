<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { FileVideo, FolderOpen, Play, Plus, RefreshCw, Search, Trash2, Upload, X } from 'lucide-vue-next'
import { useWorkspace } from '@/composables/useWorkspace'
import { api } from '@/services/api'
import type { MediaItem } from '@/types/api'
import { formatDuration, sourceTypeLabel } from '@/utils/format'

const ws = useWorkspace()
const items = ref<MediaItem[]>([])
const loading = ref(false)
const sourceFilter = ref('all')
const sortBy = ref<'updated_at' | 'title' | 'duration'>('updated_at')
const searchQ = ref('')
const pathInput = ref('')
const urlInput = ref('')
const statusMsg = ref<string | null>(null)
const errorMsg = ref<string | null>(null)
const dragging = ref(false)
const previewItem = ref<MediaItem | null>(null)
const uploadEl = ref<HTMLInputElement | null>(null)

let request = 0
const selected = ref<MediaItem[]>([])
function compareSelected() {
  ws.openBuilder('new')
  ws.jobMode.value = 'all_pairs'
  selected.value.forEach(ws.addTargetMedia)
}

const more = ref(false)
async function loadMedia(append = false) {
  const id = ++request
  loading.value = true
  try {
    const page = await api.listMedia({
      source_type: sourceFilter.value,
      offset: append ? items.value.length : 0,
      q: searchQ.value.trim() || undefined,
      sort_by: sortBy.value,
    })
    if (id === request) {
      more.value = page.length === 200
      items.value = append ? [...items.value, ...page] : page
    }
  } catch (e: any) {
    if (id !== request) return
    errorMsg.value = e?.response?.data?.detail || '載入媒體庫失敗'
  } finally {
    if (id === request) loading.value = false
  }
}

watch([sourceFilter, sortBy, searchQ], (_, __, cleanup) => {
  const timer = window.setTimeout(() => loadMedia(), 200)
  cleanup(() => window.clearTimeout(timer))
})
onMounted(() => loadMedia())

async function importLocal() {
  const v = pathInput.value.trim()
  if (!v) return
  statusMsg.value = null
  errorMsg.value = null
  try {
    const isDir = !/\.[a-zA-Z0-9]{2,5}$/.test(v)
    const res = await api.importLocal(isDir ? { directory: v } : { paths: [v] })
    statusMsg.value = `已匯入 ${res.imported.length} 項${res.errors.length ? `，${res.errors.length} 項失敗` : ''}`
    if (res.errors.length) {
      errorMsg.value = res.errors.map((er) => `${er.source}: ${er.error}`).join('；')
    }
    pathInput.value = ''
    await loadMedia()
  } catch (e: any) {
    errorMsg.value = e?.response?.data?.detail || '本機匯入失敗'
  }
}

async function importUrls() {
  const urls = urlInput.value.split(/[\n,\s]+/g).map((s) => s.trim()).filter(Boolean)
  if (!urls.length) return
  statusMsg.value = null
  errorMsg.value = null
  try {
    const res = await api.importUrls(urls, true)
    statusMsg.value = `已匯入 ${res.imported.length} 個網址${res.errors.length ? `，${res.errors.length} 個失敗` : ''}`
    if (res.errors.length) {
      errorMsg.value = res.errors.map((er) => `${er.source}: ${er.error}`).join('；')
    }
    urlInput.value = ''
    await loadMedia()
  } catch (e: any) {
    errorMsg.value = e?.response?.data?.detail || '網址匯入失敗'
  }
}

async function handleUpload(files: FileList | null) {
  if (!files?.length) return
  statusMsg.value = null
  errorMsg.value = null
  let ok = 0
  const errs: string[] = []
  for (const f of Array.from(files)) {
    try {
      await api.uploadMedia(f)
      ok += 1
    } catch (e: any) {
      errs.push(`${f.name}: ${e?.response?.data?.detail || '上傳失敗或檔案損壞'}`)
    }
  }
  statusMsg.value = ok ? `已上傳 ${ok} 支影片` : null
  if (errs.length) errorMsg.value = errs.join('；')
  await loadMedia()
}

function onDropFiles(e: DragEvent) {
  dragging.value = false
  if (e.dataTransfer?.files?.length) {
    handleUpload(e.dataTransfer.files)
  }
}

async function removeItem(id: string) {
  if (!window.confirm('要從媒體庫移除嗎？原始檔會保留，過去的比對紀錄將無法播放這支影片。')) return
  try {
    await api.deleteMedia(id)
  } catch {
    errorMsg.value = '移除失敗，請稍後再試。'
    return
  }
  selected.value = selected.value.filter(m => m.id !== id)
  if (ws.refMedia.value?.id === id) ws.refMedia.value = null
  ws.removeTargetMedia(id)
  if (previewItem.value?.id === id) previewItem.value = null
  await loadMedia()
}

function setAsRef(m: MediaItem) {
  ws.jobMode.value = 'one_to_many'
  ws.builderOpen.value = true
  ws.setRefMedia(m)
  ws.activeTab.value = 'workspace'
}

function addAsTarget(m: MediaItem) {
  ws.builderOpen.value = true
  if (ws.refMedia.value?.id === m.id) {
    statusMsg.value = '此影片已是參考影片'
    return
  }
  ws.addTargetMedia(m)
  statusMsg.value = `已加入目標：${m.title}`
}
</script>

<template>
  <div
    class="view-page"
    :class="{ 'drag-active': dragging }"
    @dragover.prevent="dragging = true"
    @dragleave.prevent="dragging = false"
    @drop.prevent="onDropFiles"
  >
    <header class="view-header">
      <div>
        <h2>媒體庫</h2>
        <p>集中管理本機匯入、上傳與網站影片素材，可直接指派為比對參考或目標。</p>
      </div>
      <div class="header-actions">
        <input ref="uploadEl" type="file" accept="video/*" multiple hidden @change="(e) => handleUpload((e.target as HTMLInputElement).files)" />
        <button class="btn" @click="uploadEl?.click()"><Upload :size="13" /> 上傳影片</button>
        <button class="btn btn-ghost" @click="loadMedia()"><RefreshCw :size="13" /> 重新整理</button>
      </div>
    </header>

    <div class="import-bar">
      <div class="import-box">
        <FolderOpen :size="14" />
        <input v-model="pathInput" class="input" placeholder="本機影片或資料夾路徑..." @keydown.enter="importLocal" />
        <button class="btn btn-sm" @click="importLocal">匯入本機</button>
      </div>
      <div class="import-box">
        <Plus :size="14" />
        <input v-model="urlInput" class="input" placeholder="貼上 YouTube / Bilibili 網址..." @keydown.enter="importUrls" />
        <button class="btn btn-sm" @click="importUrls">加入網址</button>
      </div>
    </div>

    <div v-if="statusMsg" class="info-note">{{ statusMsg }}</div>
    <div v-if="errorMsg" class="error-note">{{ errorMsg }}</div>

    <div class="toolbar">
      <div class="search-wrap">
        <Search :size="13" />
        <input v-model="searchQ" class="search-input" placeholder="搜尋標題或來源..." />
      </div>
      <div class="tab-pills">
        <select v-model="sortBy" class="select select-sm">
          <option value="updated_at">最新匯入</option>
          <option value="title">依名稱排序</option>
          <option value="duration">依片長排序</option>
        </select>
        <button v-for="t in ['all', 'local', 'youtube', 'bilibili','generic']" :key="t" class="btn btn-sm" :class="{ 'btn-primary': sourceFilter === t }" @click="sourceFilter = t">
          {{ t === 'all' ? '全部' : sourceTypeLabel(t) }}
        </button>
      </div>
    </div>

    <div v-if="selected.length" class="batch-tools">
      已選 {{ selected.length }} 支
      <button class="btn btn-sm" @click="selected = []">取消選取</button>
      <button class="btn btn-primary" :disabled="selected.length < 2" @click="compareSelected">批次比對</button>
    </div>
    <div class="media-grid">
      <div v-if="loading && !items.length" class="empty-msg">載入媒體庫中...</div>
      <div v-else-if="!items.length" class="empty-msg">媒體庫尚無影片，請拖曳影片至此或從上方匯入本機資料夾／網址。</div>

      <div v-for="m in items" :key="m.id" class="media-card">
        <div class="thumb-wrap" @click="m.file_path && (previewItem = m)">
          <img v-if="m.thumbnail_path" :src="api.thumbnailUrl(m.id)" loading="lazy" alt="" />
          <div v-else class="thumb-placeholder"><FileVideo :size="24" /></div>
          <span class="src-badge">{{ sourceTypeLabel(m.source_type) }}</span>
          <span v-if="m.duration" class="dur-badge mono">{{ formatDuration(m.duration) }}</span>
          <button v-if="m.file_path" class="preview-play" title="預覽影片" @click.stop="previewItem = m"><Play :size="14" /></button>
        </div>
        <div class="card-body">
          <label class="media-check"><input type="checkbox" v-model="selected" :value="m" :aria-label="'選取 ' + m.title" />
            <span class="card-title" :title="m.title">{{ m.title }}</span></label>
          <div class="card-meta mono">
            {{ m.width ? `${m.width}×${m.height}` : '待下載' }}
          </div>
          <div class="card-actions">
            <button class="btn btn-sm" @click="setAsRef(m)">設為參考</button>
            <button class="btn btn-sm" @click="addAsTarget(m)">+ 目標</button>
            <button class="btn btn-ghost btn-sm" title="刪除" @click="removeItem(m.id)"><Trash2 :size="13" /></button>
          </div>
        </div>
      </div>
    </div>

    <button v-if="more" :disabled="loading" class="btn" @click="loadMedia(true)">載入更多影片</button>
    <div v-if="previewItem" class="preview-backdrop" @click.self="previewItem = null">
      <div class="preview-modal">
        <div class="preview-head">
          <span class="preview-title">{{ previewItem.title }}</span>
          <button class="icon-btn" @click="previewItem = null"><X :size="16" /></button>
        </div>
        <video class="preview-video" :src="api.streamUrl(previewItem.id)" controls autoplay />
      </div>
    </div>
  </div>
</template>

<style scoped>
.view-page {
  height: 100%;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  padding: 16px 20px;
  gap: 12px;
}

.view-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
}

.view-header h2 {
  margin: 0;
  font-size: 16px;
  font-weight: 600;
}

.view-header p {
  margin: 2px 0 0;
  font-size: 12.5px;
  color: var(--text-muted);
}

.header-actions {
  display: flex;
  gap: 8px;
}

.import-bar {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

.import-box {
  display: flex;
  align-items: center;
  gap: 8px;
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 6px 10px;
  color: var(--text-muted);
}

.info-note {
  font-size: 12px;
  color: var(--accent);
}

.error-note {
  font-size: 12px;
  color: var(--status-danger);
  background: var(--status-danger-soft);
  padding: 6px 10px;
  border-radius: var(--radius-sm);
}

.view-page.drag-active {
  outline: 2px dashed var(--accent);
  outline-offset: -6px;
}

.preview-play {
  position: absolute;
  top: 6px;
  right: 6px;
  width: 26px;
  height: 26px;
  border-radius: 999px;
  background: rgba(0, 0, 0, 0.65);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  opacity: 0;
  transition: opacity 140ms ease;
}

.thumb-wrap:hover .preview-play {
  opacity: 1;
}

.preview-backdrop {
  position: fixed;
  inset: 0;
  z-index: 60;
  background: rgba(0, 0, 0, 0.7);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
}

.preview-modal {
  width: min(840px, 95vw);
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.preview-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 14px;
  border-bottom: 1px solid var(--border-subtle);
}

.preview-title {
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.preview-video {
  width: 100%;
  max-height: 75vh;
  background: #000;
}

.toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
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
  width: 260px;
  color: var(--text-muted);
}

.search-input {
  border: none;
  outline: none;
  background: transparent;
  width: 100%;
  color: var(--text-primary);
}

.tab-pills {
  display: flex;
  gap: 6px;
}

.media-grid {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  grid-auto-rows: max-content;
  gap: 12px;
  align-content: start;
  padding-bottom: 12px;
}

.empty-msg {
  grid-column: 1 / -1;
  padding: 48px;
  text-align: center;
  color: var(--text-muted);
}

.media-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  flex-shrink: 0;
}

.thumb-wrap {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  flex-shrink: 0;
  background: var(--bg-app);
  overflow: hidden;
}

.thumb-wrap img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.thumb-placeholder {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--text-muted);
}

.src-badge,
.dur-badge {
  position: absolute;
  bottom: 6px;
  padding: 1px 6px;
  border-radius: 3px;
  font-size: 10.5px;
  background: rgba(0, 0, 0, 0.72);
  color: #fff;
}

.src-badge {
  left: 6px;
}

.dur-badge {
  right: 6px;
}

.card-body {
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.card-title {
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.card-meta {
  font-size: 11px;
  color: var(--text-muted);
}

.card-actions {
  display: flex;
  gap: 6px;
  margin-top: 2px;
}

.card-actions > button:last-child {
  margin-left: auto;
}
.batch-tools, .media-check { display:flex; align-items:center; gap:8px; }
.media-check { cursor:pointer; }
.media-check input { accent-color: var(--accent); width:16px; height:16px; flex:none; }
.media-card:has(:checked) { border-color: var(--track-ref); }
@media(max-width: 980px) {
  .view-header, .toolbar, .tab-pills, .header-actions { flex-wrap:wrap; gap:6px; }
  .import-bar { grid-template-columns:1fr; flex-direction:column; }
  .view-page { overflow-y:auto; }
  .media-grid { min-height:260px; }
}
</style>
