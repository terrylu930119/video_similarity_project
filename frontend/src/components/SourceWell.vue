<script setup lang="ts">
import { computed, ref, useId } from 'vue'
import { ArrowLeftRight, FolderOpen, Library, Link2, Plus, X, Layers, Video } from 'lucide-vue-next'
import MediaThumb from './MediaThumb.vue'
import type { MediaItem } from '@/types/api'
import { formatDuration, sourceTypeLabel } from '@/utils/format'
import type { ImportKind } from '@/composables/useIntake'

const props = defineProps<{ reference?: boolean; batch?: boolean; items: MediaItem[]; busy: boolean }>()
const emit = defineEmits<{
  add: [type: ImportKind | 'upload' | 'library']
  drop: [files: File[]]
  remove: [media: MediaItem]
  swap: [media: MediaItem]
  clear: []
}>()
const over = ref(false)
const id = useId()
const title = computed(() => (props.batch ? '比對影片' : props.reference ? '參考影片' : '目標影片'))
function drop(event: DragEvent) {
  over.value = false
  if (!props.busy && event.dataTransfer?.files.length) emit('drop', Array.from(event.dataTransfer.files))
}
</script>

<template>
  <section
    :class="{ reference, over }"
    @dragover.stop.prevent="over = true"
    @dragleave.self="over = false"
    @drop.stop.prevent="drop"
  >
    <div class="section-head">
      <h2 class="inline">
        <Layers v-if="reference" :size="21" /><Video v-else :size="21" />{{ title }}
        <small>{{ reference ? '比對基準' : items.length ? items.length + ' 支' : '可多選' }}</small>
      </h2>
      <button v-if="items.length > 1" class="link" :disabled="busy" @click="emit('clear')">清空</button>
    </div>
    <button v-if="!items.length" class="dropzone" :disabled="busy" @click="emit('add', 'upload')">
      <svg viewBox="0 0 124 82" aria-hidden="true" fill="none">
        <defs>
          <linearGradient :id="id" x2="0" y2="1">
            <stop stop-color="currentColor" stop-opacity=".34" />
            <stop offset="1" stop-color="currentColor" stop-opacity=".04" />
          </linearGradient>
        </defs>
        <g :transform="reference ? 'rotate(-10 58 46)' : 'rotate(10 72 46)'">
          <rect :x="reference ? 23 : 31" y="12" width="70" height="49" rx="8" fill="currentColor" opacity=".16" />
          <rect
            :x="reference ? 23 : 31"
            y="12"
            width="70"
            height="49"
            rx="8"
            stroke="currentColor"
            opacity=".45"
          />
        </g>
        <rect x="26" y="22" width="72" height="49" rx="8" fill="var(--bg-surface)" />
        <rect
          x="26"
          y="22"
          width="72"
          height="49"
          rx="8"
          :fill="'url(#' + id + ')'"
          stroke="currentColor"
          stroke-opacity=".7"
        />
        <circle cx="79" cy="36" r="6" fill="currentColor" opacity=".38" />
        <path
          d="M27 57 46 40q4-3 8 0l21 17 8-6q4-3 7 0l7 5v7q0 7-7 7H34q-7 0-7-7Z"
          fill="currentColor"
          opacity=".22"
        />
        <path d="M27 64q17-19 37-7t33 1v5q0 7-7 7H34q-7 0-7-6Z" fill="currentColor" opacity=".32" />
        <path d="M56 37q0-2 2-1l15 9q2 1 0 2l-15 9q-2 1-2-1Z" fill="white" />
        <circle cx="96" cy="65" r="12" fill="currentColor" stroke="var(--bg-surface)" stroke-width="2.5" />
        <path d="M91 65h10m-5-5v10" stroke="var(--accent-text)" stroke-width="2" stroke-linecap="round" />
      </svg>
      <span>拖放影片至此，或 <b>選擇檔案</b></span>
      <small>{{ reference ? '多選時，第一支作為參考影片' : '支援 MP4、MOV、MKV、WebM 等格式' }}</small>
    </button>
    <div v-else class="loaded">
      <div class="clips">
        <div v-for="m in items" :key="m.id" class="clip" :class="reference ? 'ref-card' : 'tgt-row'">
          <MediaThumb :media-id="m.id" class="thumb" />
          <div class="info">
            <strong class="truncate" :title="m.title">{{ m.title }}</strong>
            <small
              >{{ sourceTypeLabel(m.source_type) }} · {{ m.duration ? formatDuration(m.duration) : '待下載' }}
              <template v-if="m.width">· {{ m.width }}×{{ m.height }}</template></small
            >
          </div>
          <button
            v-if="!batch && !reference"
            class="icon-btn"
            title="與參考影片交換"
            :disabled="busy"
            @click="emit('swap', m)"
          >
            <ArrowLeftRight :size="16" />
          </button>
          <button class="icon-btn" :title="'移除 ' + m.title" :disabled="busy" @click="emit('remove', m)">
            <X :size="16" />
          </button>
        </div>
      </div>
      <button class="more inline" :disabled="busy" @click="emit('add', 'upload')">
        <Plus :size="16" />{{ reference ? '更換參考影片' : '繼續加入影片' }}
      </button>
    </div>
    <div class="sources">
      <button :disabled="busy" @click="emit('add', 'local')"><FolderOpen />本機路徑</button>
      <button :disabled="busy" @click="emit('add', 'url')"><Link2 />貼上網址</button>
      <button :disabled="busy" @click="emit('add', 'library')"><Library />媒體庫</button>
    </div>
  </section>
</template>

<style scoped>
section {
  --tone: var(--track-tgt);
  --tint: var(--track-tgt-soft);
  --depth: clamp(188px, 25vh, 305px);
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}
.reference {
  --tone: var(--track-ref);
  --tint: var(--track-ref-soft);
}
h2 svg,
.more,
.link,
.dropzone b,
.dropzone svg {
  color: var(--tone);
}
small,
.link {
  font-size: var(--small);
  font-weight: 400;
  color: var(--text-muted);
}
.dropzone,
.loaded {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-direction: column;
  height: var(--depth);
  border: 1.5px dashed color-mix(in srgb, var(--tone) 48%, transparent);
  border-radius: var(--radius-lg);
  background: var(--tint);
  transition: background var(--ease-ui);
}
.dropzone {
  gap: 7px;
  padding: 10px;
  font-size: 15px;
}
.dropzone svg {
  height: clamp(64px, 9vh, 96px);
  margin-bottom: 7px;
}
.dropzone:hover,
.over :is(.dropzone, .loaded) {
  background: color-mix(in srgb, var(--tone) 13%, var(--bg-surface));
  border-color: var(--tone);
}
.over > * {
  pointer-events: none;
}
.loaded {
  border-style: solid;
  border-width: 1px;
  align-items: stretch;
  padding: 10px 14px;
  gap: 6px;
}
.clips {
  margin-block: auto;
  overflow: auto;
}
.clip,
.sources,
.sources button {
  display: flex;
  align-items: center;
}
.clip {
  padding: 9px 0;
  gap: 4px;
}
.clip + .clip {
  border-top: 1px solid var(--border-subtle);
}
.thumb {
  width: clamp(68px, 24%, 120px);
  aspect-ratio: 16/10;
  margin-right: 8px;
  border-radius: var(--radius-sm);
}
.ref-card .thumb {
  width: 35%;
}
.info {
  flex: 1;
  min-width: 0;
}
.info strong {
  display: block;
  margin-bottom: 5px;
}
.info small {
  display: block;
  font-size: 12px;
}
.more {
  min-height: 36px;
  justify-content: center;
  border-top: 1px solid var(--border-subtle);
  font-weight: 600;
}
.more:hover,
.sources button:hover,
.link:hover {
  color: var(--tone);
  background: var(--tint);
}
.sources {
  justify-content: space-evenly;
  gap: 4px;
}
.sources button {
  gap: 7px;
  justify-content: center;
  border-radius: var(--radius-sm);
  color: var(--text-secondary);
  flex: 1;
  height: 36px;
}
.sources svg {
  width: 17px;
}
@media (max-width: 1250px) {
  .sources button {
    font-size: 13px;
  }
}
@media (max-width: 760px) {
  section {
    gap: 8px;
    --depth: 158px;
  }
  .dropzone svg {
    height: 54px;
    margin: 0;
  }
  .sources button {
    padding: 0;
    gap: 4px;
    font-size: 12px;
  }
  .loaded {
    padding: 5px 8px;
  }
  .loaded:has(.clip + .clip) {
    height: 224px;
  }
}
</style>
