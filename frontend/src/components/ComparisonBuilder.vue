<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  AudioLines,
  FileText,
  Film,
  GitCompare,
  Layers,
  Play,
  SlidersHorizontal,
  X,
  ScanLine,
  ChevronDown,
} from 'lucide-vue-next'
import type { MediaItem } from '@/types/api'
import { useIntake, type ImportKind, type Placement } from '@/composables/useIntake'
import { useWorkspace } from '@/composables/useWorkspace'
import ImportDialog from './ImportDialog.vue'
import MediaPickerDialog from './MediaPickerDialog.vue'
import SourceWell from './SourceWell.vue'

const ws = useWorkspace()
const {
  refMedia,
  targetMedias,
  jobMode,
  pairCount,
  canStart,
  weights,
  sampleFps,
  resolution,
  matchThreshold,
  submitting,
  workspaceError,
  validWeights,
  isRunning,
  startJob,
  clearInputs,
} = ws
const isSingle = computed(() => jobMode.value === 'one_to_many')
const placement = ref<Placement>('ref')
const showPicker = ref(false)
const editWeights = ref(false)
const tracks = [
  { key: 'visual', name: '視覺', detail: '畫面與場景', icon: ScanLine },
  { key: 'audio', name: '音訊', detail: '聲音與旋律', icon: AudioLines },
  { key: 'text', name: '文本', detail: '字幕與語音轉錄', icon: FileText },
] as const
const sum = computed(() => Object.values(weights.value).reduce((a, b) => a + Number(b), 0))
const wells = computed(() => {
  const base = refMedia.value ? [refMedia.value] : []
  return isSingle.value
    ? [
        { role: 'ref' as const, items: base },
        { role: 'target' as const, items: targetMedias.value },
      ]
    : [{ role: 'target' as const, items: base.concat(targetMedias.value) }]
})
function place(items: MediaItem[]) {
  const known = new Set(targetMedias.value.map((m) => m.id))
  if (refMedia.value) known.add(refMedia.value.id)
  const incoming = items.filter((m) => {
    if (known.has(m.id)) return false
    known.add(m.id)
    return true
  })
  if (incoming.length !== items.length) {
    notice.value =
      '已加入 ' + incoming.length + ' 支影片，略過 ' + (items.length - incoming.length) + ' 支重複影片'
  }
  if (placement.value === 'ref' && incoming.length) ws.setRefMedia(incoming.shift()!)
  targetMedias.value = targetMedias.value.concat(incoming)
}
const { busy, notice, error, kind, picker, reset, run, onChange, open, closeImport } = useIntake(place)
function add(role: Placement, type: ImportKind | 'upload' | 'library') {
  placement.value = role
  reset()
  if (type === 'library') showPicker.value = true
  else if (type === 'upload') picker.value?.click()
  else open(type)
}
function drop(role: Placement, files: File[]) {
  if (busy.value || !files.length || submitting.value) return
  placement.value = role
  run(files)
}
function swap(m: MediaItem) {
  const old = refMedia.value
  ws.setRefMedia(m)
  if (old) ws.addTargetMedia(old)
}
function remove(m: MediaItem) {
  reset()
  if (m.id === refMedia.value?.id) refMedia.value = null
  else ws.removeTargetMedia(m.id)
}
const hint = computed(() => {
  if (!validWeights.value) return '每項權重須大於 0 且不超過 1'
  if (isRunning.value) return '請等待目前任務完成，或前往工作台停止任務'
  if (pairCount.value) return '將比對 ' + pairCount.value + ' 組影片'
  if (!isSingle.value) return '加入至少兩支影片，即可開始批次比對'
  return !refMedia.value && !targetMedias.value.length
    ? '請加入參考影片與目標影片'
    : refMedia.value
      ? '請加入至少一支目標影片'
      : '請指定參考影片'
})
function shortcut(event: KeyboardEvent) {
  if (
    (event.ctrlKey || event.metaKey) &&
    event.key === 'Enter' &&
    !event.repeat &&
    !busy.value &&
    !showPicker.value &&
    !kind.value
  ) {
    event.preventDefault()
    startJob()
  }
}
onMounted(() => window.addEventListener('keydown', shortcut))
onBeforeUnmount(() => window.removeEventListener('keydown', shortcut))

function clearTargets() {
  targetMedias.value = []
  if (!isSingle.value) refMedia.value = null
  reset()
}

function clearDraft() {
  clearInputs()
  reset()
}

</script>

<template>
  <div
    class="builder"
    @dragover.prevent
    @drop.prevent="drop(isSingle && !refMedia ? 'ref' : 'target', Array.from($event.dataTransfer?.files || []))"
  >
    <input ref="picker" hidden type="file" accept="video/*" multiple @change="onChange" />
    <div class="b-scroll">
      <div class="page">
        <header class="page-head">
          <div>
            <h1>建立比對任務</h1>
            <p>
              {{
                isSingle
                  ? '以一支影片為基準，找出其他影片中重合的片段。'
                  : '將集合內的影片兩兩比對，找出重複或相似的內容。'
              }}
            </p>
          </div>
          <div class="seg-control" role="group" aria-label="比對方式">
            <button
              :disabled="!!busy"
              :aria-pressed="isSingle"
              :class="{ active: isSingle }"
              @click="jobMode = 'one_to_many'"
            >
              <GitCompare :size="16" />一對多
            </button>
            <button
              :disabled="!!busy"
              :aria-pressed="!isSingle"
              :class="{ active: !isSingle }"
              @click="jobMode = 'all_pairs'"
            >
              <Layers :size="16" />批次比對
            </button>
          </div>
        </header>
        <div class="wells">
          <SourceWell
            v-for="well in wells"
            :key="well.role"
            :reference="well.role === 'ref'"
            :batch="!isSingle"
            :busy="!!busy"
            :items="well.items"
            @add="add(well.role, $event)"
            @drop="drop(well.role, $event)"
            @remove="remove"
            @swap="swap"
            @clear="clearTargets"
          />
        </div>
        <div
          v-if="busy || (!kind && (notice || error))"
          :role="error ? 'alert' : 'status'"
          class="intake-notice feedback inline"
        >
          <i v-if="busy" class="spinner" />{{ busy || [notice, error].filter(Boolean).join(' · ') }}
          <button v-if="!busy" class="icon-btn" title="關閉" @click="reset"><X :size="16" /></button>
        </div>
        <div class="settings">
          <section class="b-params">
            <h2 class="inline"><SlidersHorizontal :size="19" />比對設定</h2>
            <label class="threshold">
              <span class="section-head"
                >相似度門檻 <strong>{{ matchThreshold }}%</strong></span
              >
              <input
                v-model.number="matchThreshold"
                type="range"
                min="40"
                max="90"
                step="5"
                :style="{ '--fill': (matchThreshold - 40) * 2 + '%' }"
              />
              <span class="section-head muted"><small>寬鬆</small><small>嚴格</small></span>
            </label>
            <div class="pair">
              <label
                >畫面取樣
                <select v-model="sampleFps" class="select" title="最多取樣 600 幀">
                  <option :value="null">依片長自動調整</option>
                  <option v-for="fps in [0.5, 1, 2, 4]" :key="fps" :value="fps">每秒 {{ fps }} 幀</option>
                </select>
              </label>
              <label
                >網站下載解析度
                <select v-model="resolution" class="select">
                  <option v-for="res in ['360p', '480p', '720p', '1080p']" :key="res">{{ res }}</option>
                </select>
              </label>
            </div>
          </section>
          <section class="modalities">
            <div class="section-head">
              <h2 class="inline"><Film :size="19" />分析權重</h2>
              <button class="adv-toggle inline" :aria-expanded="editWeights" @click="editWeights = !editWeights">
                {{ editWeights ? '收合' : '調整權重' }} <ChevronDown :size="15" />
              </button>
            </div>
            <div class="weight-list">
              <div v-for="t in tracks" :key="t.key" class="weight">
                <component :is="t.icon" :size="18" />
                <b>{{ t.name }}</b
                ><span>{{ t.detail }}</span>
                <div class="meter">
                  <i :style="{ width: validWeights ? (weights[t.key] / sum) * 100 + '%' : '0' }" />
                </div>
                <strong class="tabular">{{
                  validWeights ? Math.round((weights[t.key] / sum) * 100) + '%' : '—'
                }}</strong>
                <input
                  v-if="editWeights"
                  class="input"
                  type="number"
                  step=".05"
                  min=".05"
                  max="1"
                  v-model.number="weights[t.key]"
                  :aria-label="t.name + '相對權重'"
                />
              </div>
            </div>
            <p class="muted">
              {{
                editWeights ? '各項輸入 0.05 至 1，系統會自動換算比例。' : '三項皆會分析，實際權重依可用資料調整。'
              }}
            </p>
          </section>
        </div>
      </div>
    </div>
    <footer>
      <div class="section-head">
        <span v-if="workspaceError" role="alert">{{ workspaceError }}</span>
        <span v-else class="muted" :class="{ error: !validWeights }">{{ hint }}</span>
        <div class="actions">
          <button v-if="ws.activeJob.value" class="btn btn-ghost" @click="ws.closeBuilder()">返回工作台</button>
          <button
            v-if="refMedia || targetMedias.length"
            class="btn btn-ghost"
            :disabled="!!busy"
            @click="clearDraft"
          >
            清空
          </button>
          <button
            class="btn btn-primary btn-lg"
            :disabled="!canStart || !!busy"
            title="Ctrl + Enter"
            @click="startJob"
          >
            <Play :size="17" />{{ submitting ? '建立中…' : '開始比對' }}
          </button>
        </div>
      </div>
    </footer>
    <ImportDialog
      v-if="kind"
      :kind="kind"
      :busy="busy"
      :error="error"
      :destination="!isSingle ? '比對影片' : placement === 'ref' ? '參考影片' : '目標影片'"
      @submit="run"
      @close="closeImport"
    />
    <MediaPickerDialog v-if="showPicker" @close="showPicker = false" />
  </div>
</template>

<style scoped>
.builder {
  height: 100%;
  display: flex;
  flex-direction: column;
}
.b-scroll {
  flex: 1;
  overflow: auto;
}
.page {
  height: auto;
  overflow: visible;
}
.page-head {
  margin-bottom: clamp(32px, 5.4vh, 62px);
}
.seg-control {
  padding: 4px;
  border-radius: var(--radius-md);
}
.seg-control button {
  padding-inline: 16px;
  gap: 8px;
  font-size: 14px;
  border-radius: 7px;
}
.seg-control .active {
  color: var(--accent-ink);
  font-weight: 650;
  box-shadow: 0 1px 4px var(--border-subtle);
}
.wells,
.settings,
.pair {
  display: grid;
  grid-auto-columns: minmax(0, 1fr);
  grid-auto-flow: column;
  gap: clamp(24px, 3vw, 52px);
}
.intake-notice {
  padding-block: 4px;
  min-height: 40px;
}
.intake-notice button {
  margin-left: auto;
}
.settings {
  border-top: 1px solid var(--border-subtle);
  margin-top: var(--block-gap);
  padding-top: var(--block-gap);
}
h2 svg {
  color: var(--text-secondary);
}
.threshold {
  display: grid;
  gap: 8px;
  margin: 20px 0 16px;
}
.threshold strong {
  color: var(--accent-ink);
  font-size: 17px;
}
.threshold input {
  width: 100%;
  appearance: none;
  height: 16px;
  background: transparent;
}
.threshold input::-webkit-slider-runnable-track {
  background: linear-gradient(to right, var(--accent) var(--fill), var(--border-subtle) var(--fill));
  height: 5px;
  border-radius: 6px;
}
.threshold input::-webkit-slider-thumb {
  appearance: none;
  background: var(--accent);
  width: 16px;
  height: 16px;
  margin-top: -5px;
  border-radius: 50%;
  box-shadow:
    0 0 0 2px var(--bg-app),
    0 1px 6px var(--border-strong);
}
.pair {
  gap: 16px;
}
.pair label {
  min-width: 0;
}
.select {
  margin-top: 8px;
}
.adv-toggle {
  color: var(--accent-ink);
  font-size: var(--small);
  gap: 5px;
}
.adv-toggle[aria-expanded='true'] svg {
  transform: rotate(180deg);
}
.weight-list {
  margin: 12px 0;
}
.weight {
  display: flex;
  align-items: center;
  gap: 11px;
  min-height: 45px;
}
.weight span,
.modalities p {
  color: var(--text-muted);
  font-size: var(--small);
}
.weight span {
  min-width: 7em;
}
.weight svg {
  color: var(--text-secondary);
}
.meter {
  flex: 1;
  min-width: 0;
  height: 6px;
  background: var(--border-subtle);
  border-radius: 6px;
  overflow: hidden;
}
.meter i {
  height: 100%;
  display: block;
  background: color-mix(in srgb, var(--accent) 78%, var(--bg-app));
  border-radius: inherit;
}
.weight strong {
  width: 3em;
  text-align: right;
}
.weight input {
  width: 80px;
}
footer {
  border-top: 1px solid var(--border-subtle);
  background: var(--bg-surface);
}
footer .section-head {
  width: min(100%, var(--page-width));
  margin: auto;
  padding: 16px var(--gutter);
}
footer .actions {
  margin-left: auto;
}
footer .btn-lg {
  min-width: 156px;
}
footer span {
  font-size: var(--small);
}
@media (max-width: 1150px) {
  .weight span {
    display: none;
  }
}
@media (max-width: 760px) {
  .wells,
  .settings {
    grid-auto-flow: row;
  }
  .page-head {
    margin-bottom: 22px;
  }
  .seg-control {
    width: 100%;
  }
  .seg-control button {
    flex: 1;
    justify-content: center;
  }
  footer .section-head {
    gap: 6px;
    padding-block: 10px;
  }
  footer .actions {
    width: 100%;
  }
  footer .btn-lg {
    flex: 1;
    min-width: 0;
  }
  .pair {
    gap: 10px;
  }
  .select {
    font-size: 13px;
    padding-left: 7px;
  }
}
@media (max-height: 760px) and (min-width: 761px) {
  .page {
    padding-block: 20px;
  }
  .page-head {
    margin-bottom: 22px;
  }
  .settings {
    margin-top: 16px;
    padding-top: 18px;
  }
  footer .section-head {
    padding-block: 10px;
  }
}
</style>
