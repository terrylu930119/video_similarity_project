<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { FolderOpen, Play, Link2, RefreshCw, Search, Trash2, Upload, Film, Plus } from 'lucide-vue-next'
import { useWorkspace } from '@/composables/useWorkspace'
import StudioDialog from '@/components/StudioDialog.vue'
import ImportDialog from '@/components/ImportDialog.vue'
import MediaThumb from '@/components/MediaThumb.vue'
import { useIntake } from '@/composables/useIntake'
import { api } from '@/services/api'
import type { MediaItem } from '@/types/api'
import { formatDuration, sourceTypeLabel } from '@/utils/format'

const ws = useWorkspace()
const items = ref<MediaItem[]>([])
const loading = ref(false)
const sourceFilter = ref('all')
const sortBy = ref<'updated_at' | 'title' | 'duration'>('updated_at')
const searchQ = ref('')
const { busy, notice, error, kind, picker, reset, run, onChange, open, closeImport } = useIntake(() => loadMedia())
const removing = ref<MediaItem>()
const previewError = ref(false)
const loadError = ref('')
const dragging = ref(false)
const previewItem = ref<MediaItem | null>(null)
watch(previewItem, () => {
  previewError.value = false
})

let request = 0
const selected = ref<MediaItem[]>([])
function toggle(media: MediaItem) {
  if (selected.value.some((m) => m.id === media.id))
    selected.value = selected.value.filter((m) => m.id !== media.id)
  else selected.value.push(media)
}

function compareSelected() {
  ws.openBuilder('new')
  ws.jobMode.value = 'all_pairs'
  selected.value.forEach(ws.addTargetMedia)
}

const more = ref(false)
async function loadMedia(append = false) {
  const id = ++request
  loading.value = true
  loadError.value = ''
  try {
    const page = await api.listMedia({
      source_type: sourceFilter.value === 'all' ? undefined : sourceFilter.value,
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
    loadError.value = e?.response?.data?.detail || '載入媒體庫失敗'
  } finally {
    if (id === request) loading.value = false
  }
}

watch([sourceFilter, sortBy, searchQ], (_, __, cleanup) => {
  const timer = window.setTimeout(() => loadMedia(), 200)
  cleanup(() => window.clearTimeout(timer))
})
onMounted(() => loadMedia())

function onDropFiles(e: DragEvent) {
  dragging.value = false
  if (e.dataTransfer?.files.length) run(Array.from(e.dataTransfer.files))
}

async function removeItem(id: string) {
  removing.value = undefined
  reset()
  try {
    await api.deleteMedia(id)
  } catch {
    error.value = '移除失敗，請稍後再試。'
    return
  }
  selected.value = selected.value.filter((m) => m.id !== id)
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
  if (ws.refMedia.value?.id === m.id) {
    notice.value = '此影片已是參考影片'
    return
  }
  ws.builderOpen.value = true
  ws.jobMode.value = 'one_to_many'
  ws.addTargetMedia(m)
  notice.value = `已加入目標：${m.title}`
}

function clearFilters() {
  searchQ.value = ''
  sourceFilter.value = 'all'
}

</script>

<template>
  <div
    class="page library"
    :class="{ dragging }"
    @dragover.prevent="dragging = true"
    @dragleave.self="dragging = false"
    @drop.prevent="onDropFiles"
  >
    <header class="page-head">
      <div>
        <h1>媒體庫</h1>
        <p>預覽影片、指定比對角色，或勾選多支影片進行批次比對。</p>
      </div>
      <div class="actions">
        <input ref="picker" type="file" accept="video/*" multiple hidden @change="onChange" />
        <button class="btn btn-ghost" :disabled="!!busy" @click="open('local')">
          <FolderOpen :size="16" />本機路徑
        </button>
        <button class="btn btn-ghost" :disabled="!!busy" @click="open('url')"><Link2 :size="16" />貼上網址</button>
        <button class="btn btn-primary" :disabled="!!busy" @click="picker?.click()">
          <Upload :size="16" />上傳影片
        </button>
      </div>
    </header>
    <div class="toolbar">
      <label class="search"
        ><Search :size="16" /><input v-model="searchQ" type="search" class="input" placeholder="搜尋標題或來源"
      /></label>
      <div class="actions">
        <select class="select" v-model="sourceFilter" aria-label="來源">
          <option value="all">全部來源</option>
          <option v-for="source in ['local', 'youtube', 'bilibili', 'generic']" :key="source" :value="source">
            {{ sourceTypeLabel(source) }}
          </option>
        </select>
        <select class="select" v-model="sortBy" aria-label="排序">
          <option value="updated_at">最新匯入</option>
          <option value="title">依名稱排序</option>
          <option value="duration">依片長排序</option>
        </select>
        <button class="icon-btn" title="重新整理" @click="loadMedia()"><RefreshCw :size="17" /></button>
      </div>
    </div>
    <div
      v-if="loadError || (!kind && (busy || notice || error))"
      class="feedback"
      :role="error || loadError ? 'alert' : 'status'"
    >
      {{ loadError || busy || [notice, error].filter(Boolean).join(' · ') }}
      <button v-if="loadError" class="btn btn-sm" @click="loadMedia()">重試</button>
    </div>
    <div v-if="selected.length" class="section-head batch-tools">
      <strong>已選取 {{ selected.length }} 支</strong>
      <div class="actions">
        <button class="btn btn-ghost btn-sm" @click="selected = []">取消選取</button>
        <button class="btn btn-primary btn-sm" :disabled="selected.length < 2" @click="compareSelected">
          批次比對
        </button>
      </div>
    </div>
    <div v-if="loading && !items.length" class="empty-state" role="status"><i class="spinner" />載入媒體庫中…</div>
    <div v-else-if="!items.length && !loadError" class="empty-state">
      <Film :size="42" />
      <h2>{{ searchQ || sourceFilter !== 'all' ? '沒有符合條件的影片' : '還沒有影片' }}</h2>
      <button
        v-if="searchQ || sourceFilter !== 'all'"
        class="btn"
        @click="clearFilters"
      >
        清除篩選
      </button>
      <p v-else>拖入影片，或從本機資料夾及網址加入素材。</p>
    </div>
    <div v-else class="media-grid" :aria-busy="loading">
      <article v-for="m in items" :key="m.id">
        <button class="preview" :disabled="!m.file_path" :aria-label="'預覽 ' + m.title" @click="previewItem = m">
          <MediaThumb :media-id="m.id" :icon-size="32" />
          <Play class="play" :size="36" />
          <span>{{ m.duration ? formatDuration(m.duration) : '待下載' }}</span>
        </button>
        <label class="inline">
          <input
            type="checkbox"
            :checked="selected.some((i) => i.id === m.id)"
            :aria-label="'選取 ' + m.title"
            @change="toggle(m)"
          />
          <strong class="truncate" :title="m.title">{{ m.title }}</strong>
        </label>
        <p>
          {{ sourceTypeLabel(m.source_type) }}
          <template v-if="m.width">· {{ m.width }} × {{ m.height }}</template>
          <template v-if="m.fps">· {{ +m.fps.toFixed(2) }} fps</template>
        </p>
        <div class="inline">
          <button class="btn btn-sm" @click="setAsRef(m)">設為參考</button>
          <button
            class="btn btn-ghost btn-sm"
            :disabled="ws.showBuilder.value && ws.targetMedias.value.some((t) => t.id === m.id)"
            @click="addAsTarget(m)"
          >
            <Plus :size="14" />{{
              ws.showBuilder.value && ws.targetMedias.value.some((t) => t.id === m.id) ? '已加入' : '目標'
            }}
          </button>
          <button class="icon-btn" title="從媒體庫移除" @click="removing = m"><Trash2 :size="15" /></button>
        </div>
      </article>
    </div>
    <button v-if="more" class="btn more" :disabled="loading" @click="loadMedia(true)">
      {{ loading ? '載入中…' : '載入更多影片' }}
    </button>
    <ImportDialog
      v-if="kind"
      :kind="kind"
      destination="媒體庫"
      :error="error"
      :busy="busy"
      @submit="run"
      @close="closeImport"
    />
    <StudioDialog v-if="previewItem" wide :title="previewItem.title" @close="previewItem = null">
      <video
        v-if="!previewError"
        :src="api.streamUrl(previewItem.id)"
        controls
        autoplay
        playsinline
        @error="previewError = true"
      />
      <p v-else role="alert">此檔案無法預覽，請確認原始影片仍在或瀏覽器支援此格式。</p>
    </StudioDialog>
    <StudioDialog v-if="removing" title="從媒體庫移除影片？" @close="removing = undefined">
      <p class="warning">「{{ removing.title }}」的原始檔會保留，但過去的比對紀錄將無法播放這支影片。</p>
      <div class="actions">
        <button class="btn" @click="removing = undefined">取消</button>
        <button class="btn btn-danger" @click="removeItem(removing.id)">移除影片</button>
      </div>
    </StudioDialog>
  </div>
</template>

<style scoped>
.dragging {
  outline: 2px dashed var(--accent);
  outline-offset: -10px;
  background: var(--accent-soft);
}
.dragging > * {
  pointer-events: none;
}
.media-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(234px, 100%), 1fr));
  gap: 30px 22px;
  margin-top: 24px;
}
article {
  min-width: 0;
}
article label {
  cursor: pointer;
  margin-top: 12px;
  font-size: 15px;
}
article p {
  color: var(--text-muted);
  margin: 5px 0 10px 26px;
  font-size: var(--small);
}
article .icon-btn {
  margin-left: auto;
}
article:has(:checked) .preview {
  outline: 3px solid var(--accent);
  outline-offset: 2px;
}
.preview {
  width: 100%;
  aspect-ratio: 16/9;
  position: relative;
  display: block;
  border-radius: var(--radius-md);
}
.preview .mthumb {
  width: 100%;
  height: 100%;
  border-radius: inherit;
}
.preview span,
.play {
  color: white;
  position: absolute;
  background: #111a;
}
.preview span {
  bottom: 8px;
  right: 8px;
  padding: 2px 6px;
  border-radius: 5px;
  font-size: 12px;
}
.play {
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  border-radius: 50%;
  padding: 8px;
  opacity: 0;
  transition: opacity var(--ease-ui);
}
.preview:enabled:is(:hover, :focus-visible) .play {
  opacity: 1;
}
.batch-tools {
  position: sticky;
  top: 0;
  z-index: 1;
  background: var(--bg-surface);
  border-block: 1px solid var(--border-subtle);
  padding: 12px;
}
.more {
  display: flex;
  margin: 24px auto;
}
video {
  width: 100%;
  min-height: 0;
  max-height: 70dvh;
  border-radius: var(--radius-md);
}
.warning {
  overflow-wrap: anywhere;
}
@media (max-width: 760px) {
  .page-head .actions {
    gap: 2px;
  }
  .page-head .btn {
    padding-inline: 6px;
    font-size: 13px;
  }
  .media-grid {
    grid-template-columns: repeat(auto-fill, minmax(min(202px, 100%), 1fr));
  }
}
</style>
