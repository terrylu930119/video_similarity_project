<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { CheckCircle2, ChevronDown, ChevronRight, Flag, X, XCircle } from 'lucide-vue-next'
import DualVideoStudio from '@/components/DualVideoStudio.vue'
import TheaterModal from '@/components/TheaterModal.vue'
import type { ComparisonResult, JobItem, MatchedSegment, ReviewStatus, StudioTimes } from '@/types/api'
import {
  formatTimecode,
  matchTypeClass,
  matchTypeLabel,
  modalityStatusLabel,
  reviewStatusClass,
  reviewStatusLabel,
  textRelationLabel,
  textStatusLabel,
} from '@/utils/format'

const props = defineProps<{
  result: ComparisonResult
  items?: JobItem[]
  position?: { index: number; total: number }
}>()

const emit = defineEmits<{
  close: []
  review: [resultId: string, status: ReviewStatus, note: string]
}>()

const studio = ref<InstanceType<typeof DualVideoStudio> | null>(null)
const theaterAt = ref<StudioTimes | null>(null)
const theaterOpen = ref(false)
const activeSeg = ref(-1)
const noteInput = ref('')
const showLogs = ref(false)
const showTranscript = ref(false)
const expandTranscript = ref(false)
const segTrack = ref<'combined' | 'visual' | 'audio' | 'text'>('combined')

watch(
  () => props.result.id,
  () => {
    noteInput.value = props.result.review_note || ''
    showLogs.value = false
    expandTranscript.value = false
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
  const audAvail = m?.audio ? (m.audio.available && m.audio.score !== null) : props.result.audio_available
  const txtAvail = m?.text ? (m.text.available && m.text.score !== null) : props.result.text_meaningful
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
        : (textStatusLabel(props.result.text_status) === '—' ? '資料不足' : textStatusLabel(props.result.text_status)),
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

const activeSegments = computed<MatchedSegment[]>(() => {
  return segmentTabs.value.find((t) => t.key === segTrack.value)?.segs || []
})

watch(segTrack, async (track) => {
  if (track === 'text') showTranscript.value = true
  await nextTick()
  if (activeSegments.value.length) seekSegment(0)
})

const textMeta = computed(() => {
  const t = props.result.modalities?.text
  return {
    relation: t?.relation || null,
    semantic: t?.semantic_score,
    lexical: t?.lexical_score,
  }
})

function buildHighlightedTokens(sourceText: string, otherText: string): { text: string; hit: boolean }[] {
  const limit = expandTranscript.value ? sourceText.length : 500
  const sliced = sourceText.slice(0, limit)
  if (!sliced || !otherText || textMeta.value.relation !== 'verbatim_overlap') {
    return [{ text: sliced, hit: false }]
  }
  const otherWords = otherText.toLowerCase().match(/[a-z0-9']+/g) || []
  if (otherWords.length >= 3 && !/[\u3040-\u9fff\uac00-\ud7af]/.test(sliced)) {
    const shingles = new Set<string>()
    for (let i = 0; i <= otherWords.length - 3; i++) {
      shingles.add(`${otherWords[i]} ${otherWords[i + 1]} ${otherWords[i + 2]}`)
    }
    const tokens = sliced.split(/(\s+)/)
    const hitIdx = new Set<number>()
    const wordPositions: { idx: number; w: string }[] = []
    tokens.forEach((tok, idx) => {
      const clean = tok.toLowerCase().replace(/[^a-z0-9']/g, '')
      if (clean) wordPositions.push({ idx, w: clean })
    })
    for (let i = 0; i <= wordPositions.length - 3; i++) {
      const key = `${wordPositions[i].w} ${wordPositions[i + 1].w} ${wordPositions[i + 2].w}`
      if (shingles.has(key)) {
        hitIdx.add(wordPositions[i].idx)
        hitIdx.add(wordPositions[i + 1].idx)
        hitIdx.add(wordPositions[i + 2].idx)
      }
    }
    return tokens.map((tok, idx) => ({ text: tok, hit: hitIdx.has(idx) }))
  }
  // CJK fallback: mark 4-char sequences present in otherText
  const cleanOther = otherText.toLowerCase().replace(/\s+/g, '')
  const out: { text: string; hit: boolean }[] = []
  let i = 0
  while (i < sliced.length) {
    const sub = sliced.slice(i, i + 4).toLowerCase()
    const isHit = sub.length === 4 && !/\s/.test(sub) && cleanOther.includes(sub)
    if (isHit) {
      out.push({ text: sliced.slice(i, i + 4), hit: true })
      i += 4
    } else {
      out.push({ text: sliced[i], hit: false })
      i += 1
    }
  }
  return out
}

const refTranscriptTokens = computed(() =>
  buildHighlightedTokens(props.result.ref_transcript || '', props.result.target_transcript || '')
)
const tgtTranscriptTokens = computed(() =>
  buildHighlightedTokens(props.result.target_transcript || '', props.result.ref_transcript || '')
)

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
</script>

<template>
  <aside class="inspector">
    <header class="insp-header">
      <div class="insp-title">
        <span class="pill" :class="matchTypeClass(result.match_type)">{{ matchTypeLabel(result.match_type) }}</span>
        <span class="insp-score mono">{{ result.overall_score.toFixed(1) }}<small>%</small></span>
      </div>
      <div class="insp-head-right">
        <span v-if="position" class="insp-pos mono" title="使用 J / K 切換上下一筆">
          {{ position.index + 1 }} / {{ position.total }}
        </span>
        <span class="insp-keys"><span class="kbd">J</span><span class="kbd">K</span></span>
        <button class="icon-btn" title="關閉檢視器" @click="emit('close')"><X :size="15" /></button>
      </div>
    </header>

    <div class="insp-body">
      <section class="insp-section studio-section">
        <DualVideoStudio
          ref="studio"
          :result="result"
          :segments="activeSegments"
          variant="inline"
          :hotkeys="!theaterOpen"
          @expand="openTheater"
          @active-segment="(i) => (activeSeg = i)"
        />
      </section>

      <!-- Score breakdown -->
      <section class="insp-section">
        <div class="section-head">
          <span class="section-label">比對依據</span>
          <span class="head-meta mono">倍速 {{ result.speed_ratio.toFixed(2) }}× · 偏移 {{ result.lag_seconds.toFixed(1) }}s</span>
        </div>
        <div class="mod-list">
          <div v-for="m in modalities" :key="m.key" class="mod-item" :class="{ off: !m.available }">
            <div class="mod-row">
              <button class="mod-label" :title="'查看' + m.label + '片段'" @click="segTrack = m.key as typeof segTrack">{{ m.label }}</button>
              <div class="mod-bar">
                <div v-if="m.available && m.value !== null" class="mod-fill" :class="`fill-${m.key}`" :style="{ width: m.value + '%' }" />
              </div>
              <span class="mod-val mono">{{ m.available && m.value !== null ? m.value.toFixed(1) + '%' : '—' }}</span>
              <span class="mod-weight mono" title="綜合分數權重">{{ m.weight ? '×' + m.weight : '' }}</span>
            </div>
            <div class="mod-sub mono">
              <span class="mod-status-tag" :class="`st-${m.status}`">{{ m.note }}</span>
              <span v-if="m.available">參考 / 目標覆蓋率 {{ (m.covRef * 100).toFixed(0) }}% / {{ (m.covTgt * 100).toFixed(0) }}%</span>
            </div>
          </div>
        </div>
      </section>

      <!-- Matched segments -->
      <section class="insp-section">
        <div class="section-head">
          <span class="section-label">對齊片段</span>
          <div class="seg-tabs">
            <button
              v-for="tab in segmentTabs"
              :key="tab.key"
              class="seg-tab" :aria-pressed="segTrack === tab.key"
              :class="{ active: segTrack === tab.key }"
              @click="segTrack = tab.key"
            >
              {{ tab.label }} <span class="mono">{{ tab.segs.length }}</span>
            </button>
          </div>
        </div>
        <div v-if="activeSegments.length" class="seg-table">
          <div class="seg-thead">
            <span>#</span>
            <span>參考</span>
            <span>目標</span>
            <span class="r">長度</span>
            <span class="r">信心</span>
          </div>
          <button
            v-for="(seg, idx) in activeSegments"
            :key="idx"
            class="seg-tr mono"
            :class="{ active: activeSeg === idx }"
            @click="seekSegment(idx)"
          >
            <span class="seg-idx">{{ idx + 1 }}</span>
            <span><i class="dot ref" />{{ formatTimecode(seg.ref_start) }}–{{ formatTimecode(seg.ref_end) }}</span>
            <span><i class="dot tgt" />{{ formatTimecode(seg.target_start) }}–{{ formatTimecode(seg.target_end) }}</span>
            <span class="r muted">{{ seg.duration.toFixed(1) }}s</span>
            <span class="r">{{ (seg.confidence * 100).toFixed(0) }}%</span>
          </button>
        </div>
        <div v-else class="empty-line">此模態沒有可對齊的時間片段。</div>
      </section>

      <!-- Transcript -->
      <section v-if="result.ref_transcript || result.target_transcript || textMeta.relation" class="insp-section">
        <div class="section-head">
          <button class="disclosure" @click="showTranscript = !showTranscript">
            <ChevronDown v-if="showTranscript" :size="14" />
            <ChevronRight v-else :size="14" />
            <span class="section-label">文本關聯與轉錄</span>
          </button>
          <span v-if="textMeta.relation" class="pill mono">{{ textRelationLabel(textMeta.relation) }}</span>
        </div>
        <div v-if="textMeta.semantic !== undefined" class="text-submeta mono">
          <span>語意 {{ (textMeta.semantic * 100).toFixed(0) }}%</span>
          <span>詞組重合 {{ ((textMeta.lexical || 0) * 100).toFixed(0) }}%</span>
        </div>
        <div v-if="textMeta.relation === 'semantic_similar'" class="semantic-note">
          主題相近，缺少相同詞句，單憑此項不判定為重複。
        </div>
        <div v-if="showTranscript && (result.ref_transcript || result.target_transcript)" class="transcript">
          <div class="tr-block">
            <div class="tr-label"><i class="dot ref" />參考</div>
            <p>
              <template v-for="(tok, i) in refTranscriptTokens" :key="i">
                <mark v-if="tok.hit" class="tr-hit">{{ tok.text }}</mark>
                <template v-else>{{ tok.text }}</template>
              </template>
              <span v-if="!result.ref_transcript">—</span>
            </p>
          </div>
          <div class="tr-block">
            <div class="tr-label"><i class="dot tgt" />目標</div>
            <p>
              <template v-for="(tok, i) in tgtTranscriptTokens" :key="i">
                <mark v-if="tok.hit" class="tr-hit">{{ tok.text }}</mark>
                <template v-else>{{ tok.text }}</template>
              </template>
              <span v-if="!result.target_transcript">—</span>
            </p>
          </div>
          <button
            v-if="(result.ref_transcript?.length || 0) > 500 || (result.target_transcript?.length || 0) > 500"
            class="btn btn-ghost btn-sm tr-expand"
            @click="expandTranscript = !expandTranscript"
          >
            {{ expandTranscript ? '收合全文' : '展開更多轉錄內容' }}
          </button>
        </div>
      </section>

      <!-- Logs -->
      <section v-if="itemLogs.length" class="insp-section">
        <button class="disclosure" @click="showLogs = !showLogs">
          <ChevronDown v-if="showLogs" :size="14" />
          <ChevronRight v-else :size="14" />
          <span class="section-label">處理日誌</span>
          <span class="head-meta">{{ itemLogs.length }}</span>
        </button>
        <div v-if="showLogs" class="log-box mono">
          <div v-for="(l, i) in itemLogs" :key="i">{{ l }}</div>
        </div>
      </section>
    </div>

    <!-- Human review -->
    <footer class="insp-footer">
      <div class="review-line">
        <span class="section-label">人工審核</span>
        <span class="pill" :class="reviewStatusClass(result.review_status)">{{ reviewStatusLabel(result.review_status) }}</span>
      </div>
      <input
        v-model="noteInput"
        class="input"
        type="text"
        placeholder="審核備註（選填，Enter 儲存）"
        @keydown.enter="handleReview(result.review_status)"
      />
      <div class="review-actions">
        <button
          class="rv-btn rv-confirm"
          :class="{ current: result.review_status === 'confirmed' }"
          @click="handleReview('confirmed')"
        >
          <CheckCircle2 :size="13" /> 確認重複 <span class="kbd">1</span>
        </button>
        <button
          class="rv-btn rv-fp"
          :class="{ current: result.review_status === 'false_positive' }"
          @click="handleReview('false_positive')"
        >
          <XCircle :size="13" /> 標記誤判 <span class="kbd">2</span>
        </button>
        <button
          class="rv-btn rv-flag"
          :class="{ current: result.review_status === 'flagged' }"
          @click="handleReview('flagged')"
        >
          <Flag :size="13" /> 待追蹤 <span class="kbd">3</span>
        </button>
      </div>
    </footer>

    <TheaterModal v-if="theaterOpen" :result="result" :segments="activeSegments" :start-at="theaterAt" @close="closeTheater" />
  </aside>
</template>

<style scoped>
.inspector {
  width: var(--inspector-width);
  min-width: 0;
  flex-shrink: 0;
  height: 100%;
  border-left: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  display: flex;
  flex-direction: column;
}

.insp-header {
  height: 48px;
  flex-shrink: 0;
  padding: 0 10px 0 16px;
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.insp-title {
  display: flex;
  align-items: center;
  gap: 10px;
}

.insp-score {
  font-size: 17px;
  font-weight: 600;
  letter-spacing: -0.02em;
}

.insp-score small {
  font-size: 12px;
  color: var(--text-muted);
  margin-left: 1px;
}

.insp-head-right {
  display: flex;
  align-items: center;
  gap: 8px;
}

.insp-pos {
  font-size: 11.5px;
  color: var(--text-muted);
}

.insp-keys {
  display: inline-flex;
  gap: 2px;
}

.insp-body {
  flex: 1;
  overflow-y: auto;
  overscroll-behavior: contain;
}

.insp-section {
  padding: 14px 16px;
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.insp-section:last-child {
  border-bottom: none;
}

.studio-section {
  padding-top: 12px;
}

.section-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
}

.head-meta {
  font-size: 11px;
  color: var(--text-muted);
}

/* modality rows */
.mod-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.mod-row {
  display: grid;
  grid-template-columns: 34px minmax(0, 1fr) 76px 38px;
  align-items: center;
  gap: 10px;
  font-size: 12px;
}

.mod-label {
  color: var(--text-secondary);
}

.mod-bar {
  height: 4px;
  border-radius: 2px;
  background: var(--bg-hover);
  overflow: hidden;
}

.mod-fill {
  height: 100%;
  border-radius: 2px;
  transition: width 240ms cubic-bezier(0.2, 0, 0, 1);
}

.fill-visual {
  background: var(--track-ref);
}

.fill-audio {
  background: var(--status-success);
}

.fill-text {
  background: var(--track-tgt);
}

.mod-val {
  text-align: right;
  color: var(--text-primary);
  font-size: 12px;
}

.mod-row.off .mod-val {
  color: var(--text-muted);
  font-family: var(--font-sans);
  font-size: 11.5px;
}

.mod-weight {
  font-size: 10.5px;
  color: var(--text-muted);
  text-align: right;
}

.kv {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px 16px;
  margin: 2px 0 0;
}

.kv > div {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
}

.kv dt {
  color: var(--text-muted);
}

.kv dd {
  margin: 0;
  color: var(--text-primary);
  text-align: right;
}

/* segment table */
.seg-table {
  display: flex;
  flex-direction: column;
  border-radius: var(--radius-sm);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  overflow: hidden;
}

.seg-thead,
.seg-tr {
  display: grid;
  grid-template-columns: 24px minmax(0, 1fr) minmax(0, 1fr) 44px 40px;
  gap: 8px;
  align-items: center;
  padding: 0 10px;
}

.seg-thead {
  height: 26px;
  font-size: 10.5px;
  color: var(--text-muted);
  background: var(--bg-elevated);
  border-bottom: 1px solid var(--border-subtle);
}

.seg-tr {
  height: 30px;
  font-size: 11.5px;
  text-align: left;
  color: var(--text-primary);
  border-bottom: 1px solid var(--border-subtle);
  transition: background var(--ease-ui);
}

.seg-tr:last-child {
  border-bottom: none;
}

.seg-tr:hover {
  background: var(--bg-hover);
}

.seg-tr.active {
  background: var(--accent-soft);
}

.seg-tr > span {
  display: flex;
  align-items: center;
  gap: 6px;
  white-space: nowrap;
  overflow: hidden;
}

.seg-idx {
  color: var(--text-muted);
}

.r {
  justify-content: flex-end;
  text-align: right;
}

.dot {
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 2px;
  flex-shrink: 0;
}

.dot.ref {
  background: var(--track-ref);
}

.dot.tgt {
  background: var(--track-tgt);
}

.empty-line {
  font-size: 12px;
  color: var(--text-muted);
}

.disclosure {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--text-muted);
  align-self: flex-start;
}

.disclosure:hover {
  color: var(--text-primary);
}

.transcript {
  display: grid;
  grid-template-columns: repeat(2, minmax(0,1fr));
  gap: 12px;
}

.tr-label {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: var(--text-muted);
  margin-bottom: 4px;
}

.tr-block p {
  margin: 0;
  font-size: 12px;
  line-height: 1.6;
  color: var(--text-secondary);
}

.log-box {
  max-height: 180px;
  overflow: auto;
  font-size: 11px;
  line-height: 1.6;
  color: var(--text-secondary);
  background: var(--bg-input);
  border-radius: var(--radius-sm);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  padding: 8px 10px;
}

/* review footer */
.insp-footer {
  flex-shrink: 0;
  padding: 12px 16px 14px;
  border-top: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.review-line {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.review-actions {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 6px;
}

.rv-btn {
  height: 30px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  border-radius: var(--radius-sm);
  font-size: 12px;
  font-weight: 500;
  color: var(--text-primary);
  background: var(--bg-elevated);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  transition: background var(--ease-ui), color var(--ease-ui), box-shadow var(--ease-ui);
  white-space: nowrap;
}

.rv-btn:hover {
  background: var(--bg-hover);
  box-shadow: inset 0 0 0 1px var(--border-strong);
}

.rv-confirm.current {
  background: var(--status-danger-soft);
  color: var(--status-danger);
  box-shadow: inset 0 0 0 1px var(--status-danger);
}

.rv-fp.current {
  background: var(--status-success-soft);
  color: var(--status-success);
  box-shadow: inset 0 0 0 1px var(--status-success);
}

.rv-flag.current {
  background: var(--status-warning-soft);
  color: var(--status-warning);
  box-shadow: inset 0 0 0 1px var(--status-warning);
}

.mod-item {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.mod-sub {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding-left: 44px;
  font-size: 10.5px;
  color: var(--text-muted);
}

.mod-status-tag.st-matched { color: var(--status-success); }
.mod-status-tag.st-semantic_only { color: var(--status-warning); }
.mod-status-tag.st-error { color: var(--status-danger); }

.seg-tabs {
  display: inline-flex;
  gap: 4px;
}

.seg-tab {
  padding: 2px 7px;
  font-size: 11px;
  border-radius: var(--radius-sm);
  color: var(--text-muted);
  background: var(--bg-elevated);
}

.seg-tab.active {
  color: var(--text-primary);
  background: var(--accent-soft);
}

.text-submeta {
  display: flex;
  gap: 14px;
  font-size: 11px;
  color: var(--text-muted);
}

.semantic-note {
  font-size: 11.5px;
  color: var(--status-warning);
  background: var(--status-warning-soft);
  padding: 6px 8px;
  border-radius: var(--radius-sm);
}

.tr-hit {
  background: var(--accent-soft);
  color: var(--text-primary);
  border-radius: 2px;
  padding: 0 2px;
}

.tr-expand {
  grid-column: 1 / -1;
  justify-self: start;
}

.rv-btn.current .kbd {
  color: inherit;
  box-shadow: inset 0 0 0 1px currentColor;
}
.mod-label:hover { color: var(--accent-ink); text-decoration:underline; }
.tr-expand { grid-column:1/-1; }
.tr-block p { overflow-wrap:anywhere; white-space:pre-wrap; }
@media(max-width: 560px) {
  .section-head, .mod-sub, .review-actions { flex-wrap:wrap; }
  .seg-table { overflow-x:auto; }
  .seg-tr, .seg-thead { min-width:405px; }
  .review-actions .kbd { display:none; }
  .transcript { grid-template-columns:1fr; }
}
</style>
