<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Check, Search } from 'lucide-vue-next'
import StudioDialog from './StudioDialog.vue'
import MediaThumb from '@/components/MediaThumb.vue'
import { useWorkspace } from '@/composables/useWorkspace'
import { api } from '@/services/api'
import type { MediaItem } from '@/types/api'
import { formatDuration, sourceTypeLabel } from '@/utils/format'

const emit = defineEmits<{ close: [] }>()

const ws = useWorkspace()
const items = ref<MediaItem[]>([])
const loading = ref(false)
const loadError = ref<string | null>(null)
const q = ref('')
const source = ref<'all' | 'local' | 'youtube' | 'bilibili' | 'generic'>('all')
const searchEl = ref<HTMLInputElement | null>(null)

let debounce: number | undefined
const more = ref(false)
let request = 0
async function load(append = false) {
  const id = ++request
  loading.value = true
  loadError.value = null
  try {
    const page = await api.listMedia({
      offset: append ? items.value.length : 0,
      source_type: source.value === 'all' ? undefined : source.value,
      q: q.value.trim() || undefined,
    })
    if (id === request) {
      more.value = page.length === 200
      items.value = append ? [...items.value, ...page] : page
    }
  } catch (e: any) {
    if (id !== request) return
    loadError.value = e?.response?.data?.detail || e?.message || '無法載入媒體庫'
  } finally {
    if (id === request) loading.value = false
  }
}

watch(source, () => load())
watch(q, () => {
  window.clearTimeout(debounce)
  debounce = window.setTimeout(() => load(), 220)
})

const isOneToMany = computed(() => ws.jobMode.value === 'one_to_many')
const targetIds = computed(() => {
  const ids = new Set(ws.targetMedias.value.map((t) => t.id))
  if (!isOneToMany.value && ws.refMedia.value) ids.add(ws.refMedia.value.id)
  return ids
})

function isRef(m: MediaItem) {
  return ws.refMedia.value?.id === m.id
}

function toggleTarget(m: MediaItem) {
  if (targetIds.value.has(m.id)) {
    if (isRef(m)) ws.refMedia.value = null
    else ws.removeTargetMedia(m.id)
  } else {
    if (isRef(m)) ws.refMedia.value = null
    ws.addTargetMedia(m)
  }
}

function setRef(m: MediaItem) {
  if (isRef(m)) ws.refMedia.value = null
  else ws.setRefMedia(m)
}

onMounted(() => {
  load()
  searchEl.value?.focus()
})
onBeforeUnmount(() => {
  window.clearTimeout(debounce)
})
</script>

<template>
  <StudioDialog wide title="從媒體庫挑選" @close="emit('close')">
    <div class="pk-toolbar">
      <div class="pk-search">
        <Search :size="13" />
        <input ref="searchEl" v-model="q" type="text" placeholder="搜尋標題或來源…" />
      </div>
      <div class="seg-control">
        <button
          v-for="s in ['all', 'local', 'youtube', 'bilibili', 'generic'] as const"
          :key="s"
          :class="{ active: source === s }"
          @click="source = s"
        >
          {{ s === 'all' ? '全部' : sourceTypeLabel(s) }}
        </button>
      </div>
    </div>

    <div class="pk-list">
      <div v-if="loading && !items.length" class="pk-empty">載入媒體庫中…</div>
      <div v-else-if="loadError" class="pk-empty err">
        {{ loadError }}
        <button class="btn btn-sm" @click="load()">重試</button>
      </div>
      <div v-else-if="!items.length" class="pk-empty">
        {{ q || source !== 'all' ? '沒有符合條件的素材。' : '媒體庫目前是空的，請先上傳或匯入影片。' }}
      </div>

      <div v-for="m in items" :key="m.id" class="pk-row" :class="{ picked: isRef(m) || targetIds.has(m.id) }">
        <MediaThumb :media-id="m.id" class="pk-thumb" />
        <div class="pk-main">
          <div class="pk-name truncate" :title="m.title">{{ m.title }}</div>
          <div class="pk-meta">
            <span>{{ sourceTypeLabel(m.source_type) }}</span>
            <span class="mono">{{ formatDuration(m.duration) }}</span>
            <span v-if="m.width" class="mono">{{ m.width }}×{{ m.height }}</span>
          </div>
        </div>
        <div class="pk-actions">
          <button v-if="isOneToMany" class="pk-btn" :class="{ on: isRef(m), ref: true }" @click="setRef(m)">
            <Check v-if="isRef(m)" :size="12" /> 參考
          </button>
          <button class="pk-btn" :class="{ on: targetIds.has(m.id), tgt: true }" @click="toggleTarget(m)">
            <Check v-if="targetIds.has(m.id)" :size="12" /> {{ isOneToMany ? '目標' : '加入' }}
          </button>
        </div>
      </div>
      <button v-if="more" class="btn" :disabled="loading" @click="load(true)">載入更多</button>
    </div>

    <footer class="pk-foot">
      <span class="pk-count">
        <template v-if="isOneToMany">
          參考 <b class="mono">{{ ws.refMedia.value ? 1 : 0 }}</b> · 目標
          <b class="mono">{{ ws.targetMedias.value.length }}</b>
        </template>
        <template v-else>
          已選 <b class="mono">{{ ws.targetMedias.value.length + (ws.refMedia.value ? 1 : 0) }}</b> 支影片
        </template>
      </span>
      <button class="btn btn-primary" @click="emit('close')">完成</button>
    </footer>
  </StudioDialog>
</template>

<style scoped>
.pk-toolbar,
.pk-row {
  display: flex;
  align-items: center;
  gap: 12px;
}
.pk-search {
  display: flex;
  align-items: center;
  flex: 1;
  gap: 8px;
  padding: 9px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
}
.pk-search:focus-within {
  border-color: var(--accent);
}
.pk-search input {
  min-width: 0;
  width: 100%;
  border: none;
  outline: none;
  background: none;
}
.pk-empty {
  padding: 36px 10px;
  text-align: center;
  color: var(--text-secondary);
}
.pk-list {
  min-height: 100px;
  max-height: 55dvh;
  overflow: auto;
}
.pk-row {
  padding: 11px;
  border-radius: var(--radius-sm);
}
.pk-row:hover {
  background: var(--bg-hover);
}

.pk-row.picked {
  background: var(--accent-soft);
}

.pk-thumb {
  width: 64px;
  height: 36px;
}

.pk-main {
  flex: 1;
  min-width: 0;
}

.pk-name {
  font-size: 14px;
  font-weight: 500;
}

.pk-meta {
  display: flex;
  gap: 10px;
  font-size: 12px;
  color: var(--text-muted);
  margin-top: 1px;
}

.pk-actions {
  display: flex;
  gap: 4px;
}

.pk-btn {
  height: 32px;
  min-width: 56px;
  padding: 0 10px;
  border-radius: var(--radius-sm);
  font-size: 12px;
  font-weight: 500;
  color: var(--text-secondary);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  background: var(--bg-surface);
  transition:
    background var(--ease-ui),
    color var(--ease-ui),
    box-shadow var(--ease-ui);
}

.pk-btn:hover {
  color: var(--text-primary);
  box-shadow: inset 0 0 0 1px var(--border-strong);
}

.pk-btn.ref.on {
  color: var(--track-ref);
  box-shadow: inset 0 0 0 1px var(--track-ref);
  background: var(--track-ref-soft);
}

.pk-btn.tgt.on {
  color: var(--track-tgt);
  box-shadow: inset 0 0 0 1px var(--track-tgt);
  background: var(--track-tgt-soft);
}

.pk-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 0 0;
  border-top: 1px solid var(--border-subtle);
}

.pk-count {
  font-size: 12px;
  color: var(--text-secondary);
}

.pk-count b {
  color: var(--text-primary);
  font-weight: 600;
}

@media (max-width: 700px) {
  .pk-toolbar,
  .pk-meta {
    flex-wrap: wrap;
  }
  .pk-toolbar .seg-control button {
    padding-inline: 7px;
  }
  .pk-toolbar .pk-search {
    flex-basis: 100%;
  }
  .pk-row {
    padding: 8px 4px;
  }
  .pk-actions {
    flex-direction: column;
  }
  .pk-thumb {
    display: none;
  }
  .pk-toolbar .seg-control {
    overflow: auto;
  }
}
</style>
