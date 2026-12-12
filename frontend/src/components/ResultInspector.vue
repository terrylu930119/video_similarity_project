<script setup lang="ts">
import { computed, nextTick, ref, watch, onMounted, onBeforeUnmount } from 'vue'
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Flag,
  X,
  List,
  ScanLine,
  AudioLines,
  FileText,
  ChartNoAxesColumn,
  Info,
  Download,
} from 'lucide-vue-next'
import TranscriptCompare from './TranscriptCompare.vue'
import { api } from '@/services/api'
import DualVideoStudio from '@/components/DualVideoStudio.vue'
import TheaterModal from '@/components/TheaterModal.vue'
import type { ComparisonResult, JobItem, JobRecord, MatchedSegment, ReviewStatus, StudioTimes } from '@/types/api'
import {
  formatTimecode,
  matchTypeClass,
  matchTypeLabel,
  modalityStatusLabel,
  reviewStatusClass,
  reviewStatusLabel,
  textStatusLabel,
} from '@/utils/format'

const props = defineProps<{
  result: ComparisonResult
  job: JobRecord
  error: string | null
  items?: JobItem[]
  position?: { index: number; total: number }
}>()

const emit = defineEmits<{
  close: []
  move: [delta: number]
  review: [resultId: string, status: ReviewStatus, note: string]
}>()

const studio = ref<InstanceType<typeof DualVideoStudio> | null>(null)
const theaterAt = ref<StudioTimes | null>(null)
const theaterOpen = ref(false)
const activeSeg = ref(-1)
const noteInput = ref('')
const player = ref<HTMLElement>()
const panel = ref<HTMLElement>()
const details = ref(false)
const icons = [ScanLine, AudioLines, FileText]
const segTrack = ref<'combined' | 'visual' | 'audio' | 'text'>('combined')

watch(
  () => props.result.id,
  () => {
    noteInput.value = props.result.review_note || ''
    if (player.value) player.value.scrollTop = 0
    if (panel.value) panel.value.scrollTop = 0
    details.value = false
    segTrack.value = 'combined'
  },
  { immediate: true }
)

const itemLogs = computed(() => {
  const list = props.items || []
  const tgtItem = list.find((i) => i.media_id === props.result.target_media_id)
  return tgtItem?.logs || []
})

const weightPct = (k: string) => {
  const w = props.result.weights_used?.[k]
  return typeof w === 'number' ? `${Math.round(w * 100)}%` : null
}

const modalities = computed(() => {
  const m = props.result.modalities
  const visAvail = m?.visual ? m.visual.available : true
  const audAvail = m?.audio ? m.audio.available && m.audio.score !== null : props.result.audio_available
  const txtAvail = m?.text ? m.text.available && m.text.score !== null : props.result.text_meaningful
  return [
    {
      key: 'visual',
      label: '視覺',
      value: visAvail ? (m?.visual?.score ?? props.result.visual_score) : null,
      available: visAvail,
      status: m?.visual?.status || 'matched',
      note: m?.visual ? modalityStatusLabel(m.visual.status, m.visual.detail) : '已比對',
      confidence: m?.visual?.confidence ?? props.result.visual_score / 100,
      covRef: m?.visual?.coverage_ref ?? props.result.coverage_ref,
      covTgt: m?.visual?.coverage_target ?? props.result.coverage_target,
      weight: weightPct('visual'),
    },
    {
      key: 'audio',
      label: '音訊',
      value: audAvail ? (m?.audio?.score ?? props.result.audio_score) : null,
      available: audAvail,
      status: m?.audio?.status || (audAvail ? 'matched' : 'unavailable'),
      note: m?.audio ? modalityStatusLabel(m.audio.status, m.audio.detail) : '無有效音軌',
      confidence: m?.audio?.confidence ?? (audAvail ? props.result.audio_score / 100 : 0),
      covRef: m?.audio?.coverage_ref ?? 0,
      covTgt: m?.audio?.coverage_target ?? 0,
      weight: weightPct('audio'),
    },
    {
      key: 'text',
      label: '文本',
      value: txtAvail ? (m?.text?.score ?? props.result.text_score) : null,
      available: txtAvail,
      status: m?.text?.status || (txtAvail ? 'matched' : 'insufficient_data'),
      note: m?.text
        ? modalityStatusLabel(m.text.status, m.text.detail)
        : textStatusLabel(props.result.text_status) === '—'
          ? '資料不足'
          : textStatusLabel(props.result.text_status),
      confidence: m?.text?.confidence ?? (txtAvail ? props.result.text_score / 100 : 0),
      covRef: m?.text?.coverage_ref ?? 0,
      covTgt: m?.text?.coverage_target ?? 0,
      weight: weightPct('text'),
    },
  ]
})

const segmentTabs = computed(() => {
  const m = props.result.modalities
  return [
    { key: 'combined' as const, label: '綜合', segs: props.result.matched_segments || [] },
    { key: 'visual' as const, label: '視覺', segs: m?.visual?.matched_segments || [] },
    { key: 'audio' as const, label: '音訊', segs: m?.audio?.matched_segments || [] },
    { key: 'text' as const, label: '文本', segs: m?.text?.matched_segments || [] },
  ]
})

const activeEvidence = computed(() => modalities.value.find((m) => m.key === segTrack.value))
const activeSegments = computed<MatchedSegment[]>(() => {
  return segmentTabs.value.find((t) => t.key === segTrack.value)?.segs || []
})

watch(segTrack, async (track) => {
  if (track === 'text') details.value = false
  await nextTick()
  if (activeSegments.value.length) seekSegment(0)
})

function openTheater(times: StudioTimes) {
  theaterAt.value = times
  theaterOpen.value = true
}

function closeTheater(times: StudioTimes | null) {
  theaterOpen.value = false
  if (times) nextTick(() => studio.value?.seekTo(times))
}

function seekSegment(i: number) {
  studio.value?.seekSegment(i)
}

function handleReview(status: ReviewStatus) {
  emit('review', props.result.id, status, noteInput.value)
}

function onShortcut(event: KeyboardEvent) {
  if (
    event.repeat ||
    event.metaKey ||
    event.ctrlKey ||
    event.altKey ||
    (event.target as HTMLElement)?.closest('input,textarea,select')
  )
    return
  if (!['1', '2', '3'].includes(event.key)) return
  const status = ({ '1': 'confirmed', '2': 'false_positive', '3': 'flagged' } as const)[
    event.key as '1' | '2' | '3'
  ]
  if (status) handleReview(status)
}
onMounted(() => window.addEventListener('keydown', onShortcut))
onBeforeUnmount(() => window.removeEventListener('keydown', onShortcut))

function jumpToFirstSegment() {
  seekSegment(0)
  player.value?.scrollIntoView({ block: 'nearest' })
}
</script>

<template>
  <div class="inspector">
    <header class="section-head">
      <div class="job-summary inline">
        <h1>比對工作台</h1>
        <span class="muted"
          >{{ job.completed_pairs }} / {{ job.total_pairs }} 組 · 門檻
          {{ job.config.match_threshold ?? 60 }}%</span
        >
      </div>
      <div class="inline">
        <a class="btn btn-ghost btn-sm" :href="api.exportJobUrl(job.id, 'csv')"><Download :size="15" /> CSV</a>
        <button class="btn" @click="emit('close')"><List :size="17" />返回結果列表</button>
      </div>
    </header>
    <div class="insp-body">
      <div ref="player" class="studio-main">
        <div class="pair-heading">
          <h2 class="truncate" :title="result.target_title">
            {{ result.target_title || result.target_media_id }}
          </h2>
          <div class="navigation inline">
            <button class="icon-btn" title="上一組 (K)" :disabled="!position?.index" @click="emit('move', -1)">
              <ChevronLeft :size="18" />
            </button>
            <span class="tabular"
              >{{ position ? position.index + 1 : '—' }} / {{ position?.total ?? job.total_pairs }}</span
            >
            <button
              class="icon-btn"
              title="下一組 (J)"
              :disabled="!position || position.index + 1 >= position.total"
              @click="emit('move', 1)"
            >
              <ChevronRight :size="18" />
            </button>
          </div>
        </div>
        <button class="mobile-score" @click="panel?.scrollIntoView({ block: 'start' })">
          <span>{{ matchTypeLabel(result.match_type) }} · {{ result.overall_score.toFixed(1) }}%</span>
          <span class="inline">查看證據與審核 <ChevronRight :size="15" /></span>
        </button>
        <DualVideoStudio
          :key="result.id"
          ref="studio"
          :result="result"
          :segments="activeSegments"
          variant="inline"
          :hotkeys="!theaterOpen"
          @expand="openTheater"
          @active-segment="(i) => (activeSeg = i)"
        />
        <!-- Matched segments -->
        <section class="insp-section">
          <div class="section-head">
            <span class="section-label">對齊片段</span>
            <div class="seg-tabs">
              <button
                v-for="tab in segmentTabs"
                :key="tab.key"
                class="seg-tab"
                :aria-pressed="segTrack === tab.key"
                :class="{ active: segTrack === tab.key }"
                @click="segTrack = tab.key"
              >
                {{ tab.label }} <span class="mono">{{ tab.segs.length }}</span>
              </button>
            </div>
          </div>
          <p v-if="segTrack === 'text' && activeSegments.length" class="timing-note">
            文本區間依語句時間估算。核對畫面與聲音時，請切回「綜合」。
          </p>
          <div v-if="activeSegments.length" class="seg-table">
            <div class="seg-thead">
              <span>#</span>
              <span>參考區間</span>
              <span>目標區間</span>
              <span class="r">長度</span>
              <span class="r">信心</span>
            </div>
            <button
              v-for="(seg, idx) in activeSegments"
              :key="idx"
              class="seg-tr tabular"
              :class="{ active: activeSeg === idx }"
              @click="seekSegment(idx)"
            >
              <span class="seg-idx">{{ idx + 1 }}</span>
              <span
                ><i class="dot ref" />{{ formatTimecode(seg.ref_start) }}–{{ formatTimecode(seg.ref_end) }}</span
              >
              <span
                ><i class="dot tgt" />{{ formatTimecode(seg.target_start) }}–{{
                  formatTimecode(seg.target_end)
                }}</span
              >
              <span class="r muted">{{ seg.duration.toFixed(1) }}s</span>
              <span class="r">{{ (seg.confidence * 100).toFixed(0) }}%</span>
            </button>
          </div>
          <div v-else class="empty-line">此模態沒有可對齊的時間片段。</div>
        </section>
      </div>
      <aside ref="panel">
        <div class="evidence-tabs">
          <button :aria-pressed="!details" @click="details = false">
            <ChartNoAxesColumn :size="17" />比對證據
          </button>
          <button :aria-pressed="details" @click="details = true"><Info :size="16" />詳細資訊</button>
        </div>
        <div :key="result.id" class="evidence">
          <template v-if="!details">
            <h3>綜合相似度</h3>
            <div class="section-head">
              <strong class="score tabular">{{ result.overall_score.toFixed(1) }}<small>%</small></strong>
              <span class="pill" :class="matchTypeClass(result.match_type)">{{
                matchTypeLabel(result.match_type)
              }}</span>
            </div>
            <div class="scores">
              <button
                v-for="(m, i) in modalities"
                :key="m.key"
                :title="'查看' + m.label + '對齊片段'"
                :aria-pressed="segTrack === m.key"
                @click="segTrack = segTrack === m.key ? 'combined' : (m.key as typeof segTrack)"
              >
                <span class="inline"><component :is="icons[i]" :size="17" />{{ m.label }}</span>
                <template v-if="m.value !== null">
                  <i><span :style="{ width: m.value + '%' }" /></i>
                  <b class="tabular">{{ m.value.toFixed(1) }}%</b>
                </template>
                <small v-else :class="{ error: m.status === 'error' }">{{
                  m.status === 'error' ? '分析失敗' : m.key === 'text' ? '資料不足' : '無有效音軌'
                }}</small>
                <ChevronRight :size="14" class="chevron" />
              </button>
            </div>
            <div v-if="activeEvidence" class="track-summary">
              <div class="section-head">
                <strong>{{ activeEvidence.label }} · {{ activeEvidence.note }}</strong>
                <button class="icon-btn" title="回到綜合時間軸" @click="segTrack = 'combined'">
                  <X :size="15" />
                </button>
              </div>
              <p v-if="activeEvidence.available">
                覆蓋率　參考 {{ Math.round(activeEvidence.covRef * 100) }}%　目標
                {{ Math.round(activeEvidence.covTgt * 100) }}%
              </p>
              <button
                v-if="activeSegments.length"
                class="btn btn-sm"
                @click="jumpToFirstSegment"
              >
                定位第一段 · {{ formatTimecode(activeSegments[0].ref_start) }}
              </button>
            </div>
            <TranscriptCompare :key="result.id" :result="result" :reading="segTrack === 'text'" />
          </template>
          <template v-else>
            <h3>時間對齊</h3>
            <p>倍速 {{ result.speed_ratio.toFixed(2) }}×　偏移 {{ result.lag_seconds.toFixed(1) }} 秒</p>
            <section v-for="m in modalities" :key="m.key" class="detail">
              <div class="section-head">
                <b>{{ m.label }}比對</b><span :class="{ error: m.status === 'error' }">{{ m.note }}</span>
              </div>
              <p v-if="m.available">權重 {{ m.weight || '—' }}　信心 {{ Math.round(m.confidence * 100) }}%</p>
              <p v-if="m.available">
                覆蓋率　參考 {{ Math.round(m.covRef * 100) }}%　目標 {{ Math.round(m.covTgt * 100) }}%
              </p>
            </section>
            <details v-if="itemLogs.length">
              <summary>目標影片處理日誌（{{ itemLogs.length }}）</summary>
              <p v-for="(line, i) in itemLogs" :key="i">{{ line }}</p>
            </details>
          </template>
        </div>
        <footer class="insp-footer">
          <div class="section-head">
            <h3>人工審核</h3>
            <span class="pill" :class="reviewStatusClass(result.review_status)">{{
              reviewStatusLabel(result.review_status)
            }}</span>
          </div>
          <div v-if="error" role="alert">{{ error }}</div>
          <div class="inline">
            <input
              v-model="noteInput"
              class="input"
              placeholder="審核備註（選填）"
              aria-label="審核備註"
              @keydown.enter="handleReview(result.review_status)"
            />
            <button
              v-if="noteInput !== (result.review_note || '')"
              class="btn btn-sm"
              @click="handleReview(result.review_status)"
            >
              儲存
            </button>
          </div>
          <div class="review-actions">
            <button
              class="btn rv-confirm"
              :class="{
                current: result.review_status === 'confirmed',
                'btn-primary': result.review_status === 'confirmed' || result.review_status === 'unreviewed',
              }"
              title="確認重複 (1)"
              @click="handleReview('confirmed')"
            >
              <Check />確認重複
            </button>
            <button
              class="btn"
              :class="{ 'btn-primary': result.review_status === 'false_positive' }"
              title="標記誤判 (2)"
              @click="handleReview('false_positive')"
            >
              <X />標記誤判
            </button>
            <button
              class="btn"
              :class="{ 'btn-primary': result.review_status === 'flagged' }"
              title="待追蹤 (3)"
              @click="handleReview('flagged')"
            >
              <Flag />待追蹤
            </button>
          </div>
        </footer>
      </aside>
    </div>
    <TheaterModal
      v-if="theaterOpen"
      :result="result"
      :segments="activeSegments"
      :start-at="theaterAt"
      @close="closeTheater"
    />
  </div>
</template>

<style scoped>
.inspector {
  --inset: clamp(18px, 2vw, 38px);
  padding: var(--inset);
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: var(--inset);
}
header {
  flex: none;
}
.mobile-score {
  display: none;
}
.job-summary {
  gap: 18px;
}
.job-summary span,
.navigation {
  font-size: var(--small);
}
.insp-body {
  display: grid;
  grid-template-columns: minmax(0, 1fr) clamp(344px, 27vw, 448px);
  gap: var(--inset);
  min-height: 0;
  flex: 1;
}
.studio-main,
.evidence {
  min-width: 0;
  overflow: auto;
}
.pair-heading {
  display: flex;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 14px;
}
.pair-heading h2 {
  font-size: 19px;
}
.navigation {
  flex: none;
  gap: 5px;
}
.insp-section {
  margin-top: 26px;
  padding-top: 20px;
  border-top: 1px solid var(--border-subtle);
}
.seg-tabs {
  display: flex;
  gap: 3px;
}
.seg-tab {
  border-radius: var(--radius-sm);
  padding: 7px 10px;
  color: var(--text-secondary);
  font-size: var(--small);
}
.seg-tab:hover,
.seg-tr:hover {
  background: var(--bg-hover);
}
.seg-tab.active,
.seg-tr.active {
  background: var(--accent-soft);
  color: var(--accent-ink);
}
.timing-note {
  margin-top: 10px;
  font-size: var(--small);
  color: var(--text-secondary);
}
.seg-table,
.empty-line {
  margin-top: 12px;
}
.seg-thead,
.seg-tr {
  display: grid;
  grid-template-columns: 24px repeat(2, minmax(0, 1fr)) 0.5fr 0.45fr;
  align-items: center;
  gap: 8px;
  padding: 12px;
  width: 100%;
  text-align: left;
  border-radius: var(--radius-sm);
  font-size: var(--small);
}
.seg-thead,
.empty-line {
  color: var(--text-muted);
}
.seg-tr .dot {
  margin-right: 6px;
}
.r {
  text-align: right;
}
aside {
  display: flex;
  min-height: 0;
  flex-direction: column;
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  overflow: hidden;
}
.evidence-tabs {
  display: flex;
  flex: none;
  padding-inline: 20px;
  gap: 24px;
  border-bottom: 1px solid var(--border-subtle);
}
.evidence-tabs button {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 54px;
  border-bottom: 2px solid transparent;
  color: var(--text-secondary);
}
.evidence-tabs [aria-pressed='true'] {
  border-color: var(--accent);
  color: var(--accent-ink);
  font-weight: 700;
}
.evidence {
  padding: 22px;
  flex: 1;
}
.score {
  color: var(--accent-ink);
  font-size: 38px;
  letter-spacing: -1px;
}
.score small {
  font-size: 0.72em;
  margin-left: 2px;
}
.track-summary {
  background: var(--bg-elevated);
  border-radius: var(--radius-sm);
  margin-bottom: 16px;
  padding: 6px 12px 12px;
  font-size: var(--small);
  overflow-wrap: anywhere;
}
.track-summary .btn {
  margin-top: 12px;
}
.scores {
  display: grid;
  margin: 8px 0 20px;
}
.scores button {
  display: flex;
  gap: 16px;
  min-height: 44px;
  align-items: center;
}
.scores button:hover,
.scores [aria-pressed='true'] {
  color: var(--accent-ink);
}
.scores i {
  height: 7px;
  flex: 1;
  background: var(--border-subtle);
  border-radius: 6px;
}
.scores i span {
  display: block;
  border-radius: inherit;
  height: 100%;
  background: color-mix(in srgb, var(--accent) 70%, var(--bg-app));
}
.chevron {
  color: var(--text-muted);
}
.scores [aria-pressed='true'] .chevron {
  transform: rotate(90deg);
}
.scores b {
  min-width: 54px;
  text-align: right;
}
.scores small {
  margin-left: auto;
  color: var(--text-muted);
  max-width: 62%;
  overflow-wrap: anywhere;
}
.scores small.error {
  color: var(--status-danger);
}
.detail,
details {
  border-top: 1px solid var(--border-subtle);
  padding-top: 16px;
  margin-top: 16px;
}
.evidence p,
.detail span {
  color: var(--text-secondary);
  font-size: var(--small);
  margin-top: 6px;
  overflow-wrap: anywhere;
}
summary {
  cursor: pointer;
}
.insp-footer {
  display: grid;
  gap: 12px;
  padding: 18px;
  border-top: 1px solid var(--border-subtle);
}
.review-actions {
  display: flex;
  gap: 6px;
}
.review-actions button {
  padding-inline: 5px;
  flex: auto;
  font-size: var(--small);
  gap: 3px;
}
.review-actions svg {
  width: 15px;
}
@media (max-width: 1200px) {
  .seg-tr .dot {
    display: none;
  }
  .seg-tr,
  .seg-thead {
    padding: 9px 5px;
    font-size: 12px;
  }
}
@media (max-width: 990px), (max-height: 590px) {
  .mobile-score {
    display: flex;
    justify-content: space-between;
    margin-bottom: 18px;
    width: 100%;
    font-size: var(--small);
    color: var(--accent-ink);
  }
  .inspector {
    overflow: auto;
    display: block;
    padding: var(--gutter);
  }
  header {
    margin-bottom: 24px;
  }
  .insp-body {
    display: flex;
    flex-direction: column;
  }
  .studio-main,
  .evidence {
    overflow: visible;
  }
  aside {
    margin-top: 10px;
  }
  .job-summary span {
    display: none;
  }
}
@media (max-width: 600px) {
  .inspector {
    padding: 14px;
  }
  header a {
    display: none;
  }
  .pair-heading h2 {
    font-size: 16px;
  }
  header .btn {
    font-size: 12px;
    padding-inline: 7px;
  }
  .seg-tr,
  .seg-thead {
    grid-template-columns: 1fr 1fr 0.5fr 0.45fr;
    gap: 4px;
  }
  .seg-tr span:first-child,
  .seg-thead span:first-child,
  .seg-tr .dot {
    display: none;
  }
  .seg-tr span {
    overflow-wrap: anywhere;
  }
  .seg-tab {
    padding-inline: 7px;
  }
  .insp-footer,
  .evidence {
    padding: 10px 14px;
  }
  .evidence-tabs button {
    height: 44px;
  }
  .scores {
    margin: 2px 0 10px;
  }
  .score {
    font-size: 32px;
  }
  .insp-footer {
    gap: 8px;
  }
  .review-actions svg {
    display: none;
  }
}
</style>
