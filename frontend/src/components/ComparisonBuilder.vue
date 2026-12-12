<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  AlertCircle,
  ArrowLeft,
  ChevronDown,
  Film,
  FolderOpen,
  Globe,
  Library,
  Link2,
  Play,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-vue-next'
import MediaPickerDialog from '@/components/MediaPickerDialog.vue'
import MediaThumb from '@/components/MediaThumb.vue'
import { useWorkspace } from '@/composables/useWorkspace'
import { api } from '@/services/api'
import type { MediaItem } from '@/types/api'
import { formatDuration, jobModeLabel, pipelineLabel, sourceTypeLabel } from '@/utils/format'

type IntakeTab = 'upload' | 'local' | 'url' | 'library'
type AddAs = 'ref' | 'target'

const ws = useWorkspace()

const tab = ref<IntakeTab>('upload')
const addAs = ref<AddAs>(ws.refMedia.value ? 'target' : 'ref')
const showParams = ref(false)
const urlDraft = ref('')
const localPathDraft = ref('')
const recursive = ref(true)
const busy = ref<string | null>(null)
const notice = ref<{ kind: 'error' | 'info'; text: string } | null>(null)
const zoneOver = ref<'zone' | 'ref' | 'targets' | null>(null)
const pageDrag = ref(false)
const pickerOpen = ref(false)
const fileInputEl = ref<HTMLInputElement | null>(null)
let pendingFileAs: AddAs | null = null
let dragDepth = 0

const isOneToMany = computed(() => ws.jobMode.value === 'one_to_many')
const effectiveAs = computed<AddAs>(() => (isOneToMany.value ? addAs.value : 'target'))

watch(
  () => ws.refMedia.value?.id,
  (id) => {
    addAs.value = id ? 'target' : 'ref'
  }
)

/** All-pairs mode treats reference + targets as one collection. */
const collection = computed<{ media: MediaItem; isRef: boolean }[]>(() => {
  const list = ws.targetMedias.value.map((m) => ({ media: m, isRef: false }))
  if (!isOneToMany.value && ws.refMedia.value) list.unshift({ media: ws.refMedia.value, isRef: true })
  return list
})

const hasAnything = computed(() => !!ws.refMedia.value || ws.targetMedias.value.length > 0)

const blockingHint = computed(() => {
  if (busy.value) return busy.value
  if (!ws.validWeights.value) return '各項權重須大於 0 且不超過 1'
  if (ws.submitting.value) return '正在建立任務…'
  if (ws.isRunning.value) return '目前有任務正在分析中，請等待完成或先停止該任務'
  if (isOneToMany.value) {
    if (!ws.refMedia.value) return '請先指定一支參考影片'
    if (!ws.targetMedias.value.length) return '請至少加入一支比對目標'
  } else if (collection.value.length < 2) {
    return '批次模式至少需要兩支影片'
  }
  return ''
})

/* ---------- placement helpers ---------- */
function place(m: MediaItem, as: AddAs) {
  if (as === 'ref' && isOneToMany.value) ws.setRefMedia(m)
  else ws.addTargetMedia(m)
}

function placeMany(list: MediaItem[], as: AddAs) {
  list.forEach((m, i) => place(m, as === 'ref' && i === 0 ? 'ref' : 'target'))
}

function reportErrors(errors: { source: string; error: string }[], okCount: number) {
  if (errors.length) {
    notice.value = {
      kind: 'error',
      text: `${okCount ? `已加入 ${okCount} 項，` : ''}${errors.length} 項無法匯入：${errors[0].error}`,
    }
  } else if (okCount) {
    notice.value = { kind: 'info', text: `已加入 ${okCount} 項素材` }
  }
}

const VIDEO_EXT = /\.(mp4|mkv|webm|mov|avi|m4v|flv|wmv|ts|mpg|mpeg)$/i

async function uploadFiles(files: File[], as: AddAs) {
  if (busy.value) return
  const vids = files.filter((f) => f.type.startsWith('video/') || VIDEO_EXT.test(f.name))
  if (!vids.length) {
    notice.value = { kind: 'error', text: '未偵測到影片檔案，支援 MP4、MKV、WebM、MOV 等格式。' }
    return
  }
  notice.value = null
  const errors: { source: string; error: string }[] = []
  let ok = 0
  for (let i = 0; i < vids.length; i++) {
    const f = vids[i]
    busy.value = vids.length > 1 ? `上傳中 ${i + 1} / ${vids.length} · ${f.name}` : `上傳中 · ${f.name}`
    try {
      const m = await api.uploadMedia(f)
      if (ws.refMedia.value?.id === m.id || ws.targetMedias.value.some(t => t.id === m.id)) {
        errors.push({ source: f.name, error: f.name + ' 已在清單中' })
        continue
      }
      place(m, as === 'ref' && ok === 0 ? 'ref' : 'target')
      ok++
    } catch (e: any) {
      errors.push({ source: f.name, error: e?.response?.data?.detail || e?.message || '上傳失敗' })
    }
  }
  busy.value = null
  reportErrors(errors, ok)
}

async function importLocal() {
  const raw = localPathDraft.value.trim().replace(/^"(.*)"$/, '$1')
  if (!raw) return
  notice.value = null
  busy.value = '正在索引本機檔案…'
  try {
    const isFile = /\.[a-zA-Z0-9]{2,5}$/.test(raw)
    const res = await api.importLocal(isFile ? { paths: [raw] } : { directory: raw, recursive: recursive.value })
    placeMany(res.imported, effectiveAs.value)
    reportErrors(res.errors, res.imported.length)
    if (!res.imported.length && !res.errors.length) {
      notice.value = { kind: 'error', text: '此路徑下沒有找到可用的影片檔案。' }
    }
    if (res.imported.length) localPathDraft.value = ''
  } catch (e: any) {
    notice.value = { kind: 'error', text: e?.response?.data?.detail || e?.message || '本機匯入失敗' }
  } finally {
    busy.value = null
  }
}

async function importUrls() {
  const urls = urlDraft.value
    .split(/[\n,\s]+/g)
    .map((s) => s.trim())
    .filter(Boolean)
  if (!urls.length) return
  notice.value = null
  busy.value = urls.length > 1 ? `正在解析 ${urls.length} 個網址…` : '正在解析網址…'
  try {
    const res = await api.importUrls(urls, true)
    placeMany(res.imported, effectiveAs.value)
    reportErrors(res.errors, res.imported.length)
    if (res.imported.length) urlDraft.value = ''
  } catch (e: any) {
    notice.value = { kind: 'error', text: e?.response?.data?.detail || e?.message || '網址匯入失敗' }
  } finally {
    busy.value = null
  }
}

function browseFiles(as: AddAs) {
  pendingFileAs = as
  fileInputEl.value?.click()
}

function onFileInput(e: Event) {
  const input = e.target as HTMLInputElement
  const files = Array.from(input.files || [])
  input.value = ''
  if (files.length) uploadFiles(files, pendingFileAs ?? effectiveAs.value)
  pendingFileAs = null
}

/* ---------- drag & drop ---------- */
function hasFiles(e: DragEvent) {
  return !!e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')
}

function onPageDragEnter(e: DragEvent) {
  if (!hasFiles(e)) return
  dragDepth++
  pageDrag.value = true
}

function onPageDragLeave() {
  dragDepth = Math.max(0, dragDepth - 1)
  if (dragDepth === 0) pageDrag.value = false
}

function resetDrag() {
  dragDepth = 0
  pageDrag.value = false
  zoneOver.value = null
}

function onDrop(e: DragEvent, as: AddAs) {
  const files = Array.from(e.dataTransfer?.files || [])
  resetDrag()
  if (files.length) uploadFiles(files, as)
}

/* ---------- misc ---------- */
function removeFromCollection(item: { media: MediaItem; isRef: boolean }) {
  if (item.isRef) ws.refMedia.value = null
  else ws.removeTargetMedia(item.media.id)
}

function promoteToRef(m: MediaItem) {
  const old = ws.refMedia.value
  ws.setRefMedia(m)
  if (old) ws.addTargetMedia(old)
}

function clearAll() {
  ws.clearInputs()
  notice.value = null
}

function onKey(e: KeyboardEvent) {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && ws.canStart.value && !busy.value && !pickerOpen.value) {
    e.preventDefault()
    ws.startJob()
  }
}

onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))

const tabs: { id: IntakeTab; label: string }[] = [
  { id: 'upload', label: '上傳檔案' },
  { id: 'local', label: '本機路徑' },
  { id: 'url', label: '網址' },
  { id: 'library', label: '媒體庫' },
]
</script>

<template>
  <div
    class="builder"
    @dragenter="onPageDragEnter"
    @dragleave="onPageDragLeave"
    @dragover.prevent
    @drop.prevent="onDrop($event, effectiveAs)"
  >
    <input ref="fileInputEl" type="file" accept="video/*" multiple hidden @change="onFileInput" />

    <div class="b-scroll">
      <div class="b-inner">
        <header class="b-head">
          <div>
            <h1>新增比對</h1>
            <p>找出影片中重複的畫面、聲音與台詞，並定位重合片段。</p>
          </div>
          <button v-if="ws.activeJob.value" class="btn btn-ghost" @click="ws.closeBuilder()">
            <ArrowLeft :size="14" /> 返回目前結果
          </button>
        </header>

        <!-- Settings -->
        <section class="b-settings">
          <div class="set-item">
            <div class="seg-control">
              <button :class="{ active: ws.jobMode.value === 'one_to_many' }" @click="ws.jobMode.value = 'one_to_many'">1 對多</button>
              <button :class="{ active: ws.jobMode.value === 'all_pairs' }" @click="ws.jobMode.value = 'all_pairs'">批次 N×N</button>
            </div>
            <span class="set-hint">
              {{ isOneToMany ? '以一支參考影片比對多支目標' : '集合內所有影片兩兩互比，找出重複' }}
            </span>
          </div>
          <div class="set-item set-adv">
            <button class="adv-toggle" :class="{ open: showParams }" @click="showParams = !showParams">
              <SlidersHorizontal :size="13" />
              比對設定 <span class="mono">{{ ws.resolution.value }} · 門檻 {{ ws.matchThreshold.value }}%</span>
              <ChevronDown :size="13" class="chev" />
            </button>
          </div>
        </section>

        <section v-if="showParams" class="b-params">
          <label class="param">
            <span class="param-label">下載解析度</span>
            <select v-model="ws.resolution.value" class="select select-sm">
              <option value="360p">360p（極速）</option>
              <option value="480p">480p（建議）</option>
              <option value="720p">720p</option>
              <option value="1080p">1080p</option>
            </select>
          </label>
          <label class="param">
            <span class="param-label">判定門檻 <b class="mono">{{ ws.matchThreshold.value }}%</b></span>
            <input v-model.number="ws.matchThreshold.value" type="range" min="40" max="90" step="5" />
          </label>
          <label class="param">
            <span class="param-label">畫面取樣（最多 600 幀）</span>
            <select v-model="ws.sampleFps.value" class="select select-sm">
              <option :value="null">依片長自動調整</option>
              <option v-for="fps in [0.5, 1, 2, 4]" :key="fps" :value="fps">每秒 {{ fps }} 幀</option>
            </select>
          </label>
          <div class="param">
            <span class="param-label">相對權重（自動換算比例）</span>
            <div class="weights">
              <label><span>視覺</span><input v-model.number="ws.weights.value.visual" class="input mono" type="number" step="0.05" min="0.05" max="1" /></label>
              <label><span>音訊</span><input v-model.number="ws.weights.value.audio" class="input mono" type="number" step="0.05" min="0.05" max="1" /></label>
              <label><span>文本</span><input v-model.number="ws.weights.value.text" class="input mono" type="number" step="0.05" min="0.05" max="1" /></label>
            </div>
          </div>
        </section>

        <!-- Intake -->
        <section class="b-intake">
          <div class="intake-head">
            <div class="intake-tabs" role="tablist">
              <button
                v-for="t in tabs"
                :key="t.id"
                role="tab"
                :aria-selected="tab === t.id"
                :class="{ active: tab === t.id }"
                @click="tab = t.id"
              >
                <Upload v-if="t.id === 'upload'" :size="13" />
                <FolderOpen v-else-if="t.id === 'local'" :size="13" />
                <Globe v-else-if="t.id === 'url'" :size="13" />
                <Library v-else :size="13" />
                {{ t.label }}
              </button>
            </div>
            <div v-if="isOneToMany" class="add-as">
              <span>加入為</span>
              <div class="seg-control">
                <button :class="{ active: addAs === 'ref' }" @click="addAs = 'ref'"><i class="dot ref" />參考</button>
                <button :class="{ active: addAs === 'target' }" @click="addAs = 'target'"><i class="dot tgt" />目標</button>
              </div>
            </div>
          </div>

          <div class="intake-body">
            <div
              v-if="tab === 'upload'"
              class="dropzone" role="button" tabindex="0"
              @keydown.enter.prevent="browseFiles(effectiveAs)"
              @keydown.space.prevent="browseFiles(effectiveAs)"
              :class="{ over: zoneOver === 'zone' }"
              @click="browseFiles(effectiveAs)"
              @dragover.prevent.stop="zoneOver = 'zone'"
              @dragleave="zoneOver = null"
              @drop.prevent.stop="onDrop($event, effectiveAs)"
            >
              <Upload :size="28" class="dz-icon" />
              <div class="dz-text">
                <div class="dz-title">拖放影片到這裡，或 <span class="dz-link">瀏覽檔案</span></div>
                <div class="dz-sub">{{ effectiveAs === 'ref' ? '可一次選取多支，第一支作為參考影片' : '可多選 MP4、MKV、WebM 或 MOV' }}</div>
              </div>
            </div>

            <div v-else-if="tab === 'local'" class="form-block">
              <div class="form-row">
                <FolderOpen :size="14" class="row-icon" />
                <input
                  v-model="localPathDraft"
                  class="input"
                  type="text"
                  placeholder="例如 D:\Videos\campaign 或 D:\Videos\clip.mp4"
                  @keydown.enter="importLocal"
                />
                <button class="btn" :disabled="!!busy || !localPathDraft.trim()" @click="importLocal">匯入</button>
              </div>
              <div class="form-foot">
                <label class="check"><input v-model="recursive" type="checkbox" /> 包含子資料夾</label>
                <span class="hint">直接索引原始檔案，不會複製。輸入資料夾會匯入其中所有影片。</span>
              </div>
            </div>

            <div v-else-if="tab === 'url'" class="form-block">
              <div class="form-row top">
                <Link2 :size="14" class="row-icon" />
                <textarea
                  v-model="urlDraft"
                  class="textarea"
                  rows="3"
                  placeholder="貼上 YouTube / Bilibili / 影片直連網址，每行一筆"
                  @keydown.ctrl.enter.stop.prevent="importUrls"
                />
                <button class="btn" :disabled="!!busy || !urlDraft.trim()" @click="importUrls">匯入</button>
              </div>
              <div class="form-foot">
                <span class="hint">需登入的網站請先至「來源與設定」完成授權。按 Ctrl+Enter 快速匯入。</span>
              </div>
            </div>

            <div v-else class="library-block">
              <Library :size="18" class="dz-icon" />
              <div class="dz-text">
                <div class="dz-title">從已索引的媒體庫素材挑選</div>
                <div class="dz-sub">不需重新上傳或下載，可同時指定參考與多支目標。</div>
              </div>
              <button class="btn" @click="pickerOpen = true">開啟媒體庫</button>
            </div>
          </div>

          <div v-if="busy" role="status" class="intake-status"><span class="spinner" /> {{ busy }}</div>
          <div v-else-if="notice" role="status" class="intake-notice" :class="notice.kind">
            <AlertCircle v-if="notice.kind === 'error'" :size="13" />
            <span>{{ notice.text }}</span>
            <button class="icon-btn sm" title="關閉" @click="notice = null"><X :size="12" /></button>
          </div>
        </section>

        <!-- Composition -->
        <section class="b-compose" :class="{ single: !isOneToMany }">
          <div v-if="isOneToMany" class="ref-col">
            <div class="col-head">
              <span class="section-label"><i class="dot ref" />參考影片</span>
            </div>
            <div
              v-if="ws.refMedia.value"
              class="ref-card"
              :class="{ over: zoneOver === 'ref' }"
              @dragover.prevent.stop="zoneOver = 'ref'"
              @dragleave="zoneOver = null"
              @drop.prevent.stop="onDrop($event, 'ref')"
            >
              <MediaThumb :media-id="ws.refMedia.value.id" :icon-size="22" class="ref-thumb" />
              <div class="ref-info">
                <div class="ref-name" :title="ws.refMedia.value.title">{{ ws.refMedia.value.title }}</div>
                <div class="ref-meta">
                  <span>{{ sourceTypeLabel(ws.refMedia.value.source_type) }}</span>
                  <span class="mono">{{ formatDuration(ws.refMedia.value.duration) }}</span>
                  <span v-if="ws.refMedia.value.width" class="mono">{{ ws.refMedia.value.width }}×{{ ws.refMedia.value.height }}</span>
                </div>
              </div>
              <div class="ref-actions">
                <button class="btn btn-sm" @click="pickerOpen = true">更換</button>
                <button class="btn btn-ghost btn-sm" @click="ws.refMedia.value = null">移除</button>
              </div>
            </div>
            <div
              v-else
              class="ref-empty"
              :class="{ over: zoneOver === 'ref' }"
              @dragover.prevent.stop="zoneOver = 'ref'"
              @dragleave="zoneOver = null"
              @drop.prevent.stop="onDrop($event, 'ref')"
            >
              <Film :size="20" class="dz-icon" />
              <div class="dz-title">尚未指定參考影片</div>
              <div class="dz-sub">拖放一支影片到此處，或</div>
              <div class="ref-empty-actions">
                <button class="btn btn-sm" @click="browseFiles('ref')"><Upload :size="12" /> 上傳</button>
                <button class="btn btn-sm" @click="pickerOpen = true"><Library :size="12" /> 媒體庫</button>
              </div>
            </div>
          </div>

          <div class="tgt-col">
            <div class="col-head">
              <span class="section-label">
                <i v-if="isOneToMany" class="dot tgt" />{{ isOneToMany ? '比對目標' : '影片集合' }}
              </span>
              <span class="col-count mono">{{ collection.length }}</span>
              <span class="spacer" />
              <button v-if="collection.length" class="btn btn-ghost btn-sm" @click="ws.targetMedias.value = []; if (!isOneToMany) ws.refMedia.value = null">清空清單</button>
            </div>
            <div
              class="tgt-list"
              :class="{ over: zoneOver === 'targets', empty: !collection.length }"
              @dragover.prevent.stop="zoneOver = 'targets'"
              @dragleave="zoneOver = null"
              @drop.prevent.stop="onDrop($event, 'target')"
            >
              <div v-for="(item, idx) in collection" :key="item.media.id" class="tgt-row">
                <span class="tgt-idx mono">{{ idx + 1 }}</span>
                <MediaThumb :media-id="item.media.id" class="tgt-thumb" />
                <div class="tgt-main">
                  <div class="tgt-name truncate" :title="item.media.title">{{ item.media.title }}</div>
                  <div class="tgt-meta">
                    <span>{{ sourceTypeLabel(item.media.source_type) }}</span>
                    <span class="mono">{{ formatDuration(item.media.duration) }}</span>
                  </div>
                </div>
                <button
                  v-if="isOneToMany"
                  class="btn btn-ghost btn-sm row-action"
                  title="改設為參考影片"
                  @click="promoteToRef(item.media)"
                >
                  設為參考
                </button>
                <button class="icon-btn" title="移除" @click="removeFromCollection(item)"><X :size="14" /></button>
              </div>
              <div v-if="!collection.length" class="tgt-empty">
                <Film :size="20" />
                <div class="dz-title">{{ isOneToMany ? '加入比對目標' : '建立影片集合' }}</div>
                <div class="dz-sub">拖放多支影片，或從檔案加入</div>
                <button class="btn btn-sm" @click="browseFiles('target')"><Upload :size="12" /> 加入影片</button>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>

    <footer class="b-foot">
      <div class="foot-summary">
        <template v-if="ws.workspaceError.value">
          <span class="foot-err"><AlertCircle :size="14" /> {{ ws.workspaceError.value }}</span>
        </template>
        <template v-else-if="blockingHint">
          <span class="foot-hint">{{ blockingHint }}</span>
        </template>
        <template v-else>
          <span class="foot-ready">
            <b class="mono">{{ ws.pairCount.value }}</b> 組配對 · {{ jobModeLabel(ws.jobMode.value) }} ·
            {{ pipelineLabel(ws.pipelineMode.value) }}
          </span>
        </template>
      </div>
      <div class="foot-actions">
        <button class="btn btn-ghost" :disabled="!hasAnything" @click="clearAll">清空</button>
        <button class="btn btn-primary btn-lg" :disabled="!ws.canStart.value || !!busy" @click="ws.startJob()">
          <Play :size="14" /> {{ ws.submitting.value ? '建立中…' : '開始比對' }}
          <span class="kbd on-primary">Ctrl ↵</span>
        </button>
      </div>
    </footer>

    <div v-if="pageDrag" class="drop-veil">
      <span>放開以加入為{{ effectiveAs === 'ref' ? '參考影片' : isOneToMany ? '比對目標' : '影片集合' }}</span>
    </div>

    <MediaPickerDialog v-if="pickerOpen" @close="pickerOpen = false" />
  </div>
</template>

<style scoped>
.builder {
  flex: 1;
  position: relative;
  height: 100%;
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.b-scroll {
  flex: 1;
  overflow-y: auto;
}

.b-inner {
  max-width: 1040px;
  margin: 0 auto;
  padding: 32px 36px 28px;
  display: flex;
  flex-direction: column;
  gap: 22px;
}

.b-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
}

.b-head h1 {
  margin: 0;
  font-size: 19px;
  font-weight: 600;
  letter-spacing: -0.015em;
}

.b-head p {
  margin: 4px 0 0;
  color: var(--text-secondary);
  font-size: 12.5px;
}

.dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 2px;
  margin-right: 6px;
  vertical-align: 0;
}

.dot.ref {
  background: var(--track-ref);
}

.dot.tgt {
  background: var(--track-tgt);
}

/* settings */
.b-settings {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 28px;
  padding-bottom: 20px;
  border-bottom: 1px solid var(--border-subtle);
}

.set-item {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}

.set-item .seg-control {
  align-self: flex-start;
}

.set-hint {
  font-size: 11.5px;
  color: var(--text-muted);
}

.set-adv {
  align-items: flex-end;
}

.adv-toggle {
  height: 30px;
  padding: 0 10px;
  border-radius: var(--radius-sm);
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--text-secondary);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  transition: background var(--ease-ui), color var(--ease-ui);
}

.adv-toggle:hover {
  background: var(--bg-hover);
  color: var(--text-primary);
}

.adv-toggle .chev {
  transition: transform var(--ease-ui);
}

.adv-toggle.open .chev {
  transform: rotate(180deg);
}

.b-params {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr 1.6fr;
  gap: 24px;
  padding: 14px 16px;
  margin-top: -8px;
  border-radius: var(--radius-md);
  background: var(--bg-surface);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
}

.param {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.param .select {
  width: 100%;
}

.param-label {
  font-size: 11.5px;
  color: var(--text-secondary);
  display: flex;
  justify-content: space-between;
}

.param-label b {
  color: var(--text-primary);
  font-weight: 500;
}

.weights {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}

.weights label {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-muted);
}

.weights .input {
  height: 28px;
  padding: 0 8px;
}

/* intake */
.b-intake {
  display: flex;
  flex-direction: column;
  border-radius: var(--radius-md);
  background: var(--bg-surface);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
}

.intake-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 12px 0 6px;
  border-bottom: 1px solid var(--border-subtle);
}

.intake-tabs {
  display: flex;
  gap: 2px;
}

.intake-tabs button {
  position: relative;
  height: 40px;
  padding: 0 12px;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-muted);
  transition: color var(--ease-ui);
}

.intake-tabs button:hover {
  color: var(--text-primary);
}

.intake-tabs button.active {
  color: var(--text-primary);
}

.intake-tabs button.active::after {
  content: '';
  position: absolute;
  left: 10px;
  right: 10px;
  bottom: -1px;
  height: 2px;
  border-radius: 1px;
  background: var(--accent);
}

.add-as {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 11.5px;
  color: var(--text-muted);
}

.intake-body {
  padding: 14px;
}

.dropzone,
.library-block {
  display: flex;
  align-items: center;
  gap: 14px;
  min-height: 76px;
  padding: 14px 18px;
  border-radius: var(--radius-sm);
}

.dropzone {
  cursor: pointer;
  border: 1px dashed var(--border-strong);
  transition: border-color var(--ease-ui), background var(--ease-ui);
}

.dropzone:hover,
.dropzone.over {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.library-block {
  border: 1px solid var(--border-subtle);
}

.library-block .btn {
  margin-left: auto;
}

.dz-icon {
  color: var(--text-muted);
  flex-shrink: 0;
}

.dz-title {
  font-size: 13px;
  font-weight: 500;
}

.dz-sub {
  font-size: 11.5px;
  color: var(--text-muted);
  margin-top: 2px;
}

.dz-link {
  color: var(--accent-ink);
  text-decoration: underline;
  text-underline-offset: 2px;
  text-decoration-color: var(--border-strong);
}

.form-block {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.form-row {
  display: flex;
  align-items: center;
  gap: 8px;
}

.form-row.top {
  align-items: flex-start;
}

.form-row.top .row-icon {
  margin-top: 9px;
}

.form-row .input {
  height: 32px;
}

.form-row .btn {
  height: 32px;
}

.row-icon {
  color: var(--text-muted);
  flex-shrink: 0;
}

.form-foot {
  display: flex;
  align-items: center;
  gap: 16px;
  padding-left: 22px;
}

.check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-secondary);
  cursor: pointer;
  white-space: nowrap;
}

.check input {
  accent-color: var(--accent);
  margin: 0;
}

.hint {
  font-size: 11.5px;
  color: var(--text-muted);
}

.intake-status,
.intake-notice {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0 14px 12px;
  font-size: 12px;
}

.intake-status {
  color: var(--text-secondary);
}

.intake-notice {
  padding: 6px 6px 6px 10px;
  border-radius: var(--radius-sm);
}

.intake-notice.error {
  background: var(--status-danger-soft);
  color: var(--status-danger);
}

.intake-notice.info {
  background: var(--status-success-soft);
  color: var(--status-success);
}

.intake-notice span {
  flex: 1;
}

.icon-btn.sm {
  width: 22px;
  height: 22px;
  color: inherit;
}

.spinner {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  border: 1.5px solid var(--border-strong);
  border-top-color: var(--accent);
  animation: spin 0.8s linear infinite;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

/* composition */
.b-compose {
  display: grid;
  grid-template-columns: minmax(260px, 340px) minmax(0, 1fr);
  gap: 20px;
  align-items: start;
}

.b-compose.single {
  grid-template-columns: minmax(0, 1fr);
}

.col-head {
  height: 26px;
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}

.col-head .section-label {
  display: inline-flex;
  align-items: center;
}

.col-count {
  font-size: 11px;
  color: var(--text-muted);
  padding: 0 6px;
  height: 18px;
  line-height: 18px;
  border-radius: 9px;
  background: var(--bg-elevated);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
}

.spacer {
  flex: 1;
}

.ref-card {
  border-radius: var(--radius-md);
  background: var(--bg-surface);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  overflow: hidden;
  transition: box-shadow var(--ease-ui);
}

.ref-card.over {
  box-shadow: inset 0 0 0 1px var(--accent), 0 0 0 3px var(--accent-soft);
}

.ref-thumb {
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 0;
  box-shadow: none;
}

.ref-info {
  padding: 10px 12px 4px;
}

.ref-name {
  font-size: 13px;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.ref-meta,
.tgt-meta {
  display: flex;
  gap: 10px;
  font-size: 11px;
  color: var(--text-muted);
  margin-top: 2px;
}

.ref-actions {
  display: flex;
  gap: 4px;
  padding: 6px 8px 10px;
}

.ref-empty {
  aspect-ratio: auto;
  border-radius: var(--radius-md);
  border: 1px dashed var(--border-strong);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 16px;
  text-align: center;
  transition: border-color var(--ease-ui), background var(--ease-ui);
}

.ref-empty.over {
  border-color: var(--track-ref);
  background: var(--track-ref-soft);
}

.ref-empty-actions {
  display: flex;
  gap: 6px;
  margin-top: 8px;
}

.tgt-list {
  border-radius: var(--radius-md);
  background: var(--bg-surface);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  overflow: hidden;
  transition: box-shadow var(--ease-ui);
}

.tgt-list.over {
  box-shadow: inset 0 0 0 1px var(--accent), 0 0 0 3px var(--accent-soft);
}

.tgt-list.empty {
  box-shadow: none;
  border: 1px dashed var(--border-strong);
}

.tgt-row {
  display: flex;
  align-items: center;
  gap: 12px;
  height: 52px;
  padding: 0 8px 0 14px;
  border-bottom: 1px solid var(--border-subtle);
  transition: background var(--ease-ui);
}

.tgt-row:last-of-type {
  border-bottom: none;
}

.tgt-row:hover {
  background: var(--bg-hover);
}

.tgt-idx {
  width: 18px;
  font-size: 11px;
  color: var(--text-muted);
  text-align: right;
}

.tgt-thumb {
  width: 56px;
  height: 32px;
}

.tgt-main {
  flex: 1;
  min-width: 0;
}

.tgt-name {
  font-size: 12.5px;
  font-weight: 500;
}

.row-action {
  opacity: 0;
  transition: opacity var(--ease-ui);
}

.tgt-row:hover .row-action {
  opacity: 1;
}

.tgt-empty {
  padding: 34px 20px;
  text-align: center;
  font-size: 12px;
  color: var(--text-muted);
}

/* footer */
.b-foot {
  flex-shrink: 0;
  height: 60px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 0 max(36px, calc((100% - 1040px) / 2 + 36px));
  border-top: 1px solid var(--border-subtle);
  background: var(--bg-surface);
}

.foot-summary {
  min-width: 0;
  font-size: 12.5px;
  color: var(--text-secondary);
}

.foot-ready b {
  color: var(--text-primary);
  font-weight: 600;
}

.foot-hint {
  color: var(--text-muted);
}

.foot-err {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--status-danger);
}

.foot-actions {
  display: flex;
  gap: 8px;
  flex-shrink: 0;
}

.kbd.on-primary {
  color: rgba(255, 255, 255, 0.75);
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.35);
  margin-left: 2px;
}

.drop-veil {
  position: absolute;
  inset: 8px;
  border-radius: var(--radius-lg);
  border: 1.5px dashed var(--accent);
  background: var(--accent-soft);
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding-top: 18px;
  pointer-events: none;
  z-index: 10;
}

.drop-veil span {
  padding: 6px 12px;
  border-radius: var(--radius-sm);
  background: var(--accent);
  color: var(--accent-text);
  font-size: 12.5px;
  font-weight: 500;
}

.b-head h1 { font-size: 26px; }
.b-head p, .set-hint, .section-label, .dz-sub, .intake-tabs button { font-size: 13px; }
.b-settings { align-items: center; border: none; padding: 0; }
.set-item { flex-direction: row; align-items: center; gap: 16px; }
.dropzone { min-height: 124px; background: var(--accent-soft); border-color: var(--border-focus); }
.dropzone .dz-icon, .dz-link { color: var(--accent-ink); }
.dz-title { font-size: 15px; color: var(--text-primary); }
.b-compose { grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); gap: 20px; }
.ref-empty, .tgt-empty { display: flex; flex-direction: column; justify-content: center; align-items: center; min-height: 194px; gap: 8px; padding: 16px; }
.ref-empty, .tgt-list { background: var(--bg-surface); border-color: var(--border-strong); }
.b-foot { min-height: 72px; }
@media(max-width: 1120px) {
  .set-hint { display:none; }
  .b-inner { padding: 24px; }
  .b-params { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .intake-head { flex-wrap:wrap; }
}
@media(max-width: 700px) {
  .b-inner { padding: 16px; gap: 16px; }
  .b-head, .b-settings, .intake-head, .form-foot { display:flex; flex-wrap:wrap; gap:8px; }
  .b-compose, .b-params { grid-template-columns:minmax(0,1fr); }
  .intake-tabs { width:100%; justify-content:space-between; gap:0; }
  .intake-tabs button { padding:0; font-size:12px; }
  .intake-tabs svg, .kbd { display:none; }
  .b-foot { padding: 8px 16px; gap: 6px; height:auto; flex-wrap:wrap; }
  .foot-actions { margin-left:auto; }
  .ref-empty, .tgt-empty { min-height: 140px; }
  .library-block { flex-wrap:wrap; }
}
</style>
