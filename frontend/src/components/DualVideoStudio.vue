<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  Link2,
  Link2Off,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
} from 'lucide-vue-next'
import { api } from '@/services/api'
import type { ComparisonResult, MatchedSegment, StudioTimes } from '@/types/api'
import { formatTimecode } from '@/utils/format'

type Track = 'ref' | 'tgt'
type LoadState = 'loading' | 'ready' | 'error'

const props = withDefaults(
  defineProps<{
    result: ComparisonResult
    segments?: MatchedSegment[]
    variant?: 'inline' | 'theater'
    hotkeys?: boolean
    startAt?: StudioTimes | null
  }>(),
  { variant: 'inline', hotkeys: true, startAt: null }
)

const emit = defineEmits<{
  expand: [times: StudioTimes]
  'active-segment': [index: number]
}>()

const refEl = ref<HTMLVideoElement | null>(null)
const tgtEl = ref<HTMLVideoElement | null>(null)
const lanesEl = ref<HTMLElement | null>(null)

const refTime = ref(0)
const tgtTime = ref(0)
const refDur = ref(0)
const tgtDur = ref(0)
const refPlaying = ref(false)
const tgtPlaying = ref(false)
const refState = ref<LoadState>('loading')
const tgtState = ref<LoadState>('loading')
const muted = ref(true)
const audioFrom = ref<Track>('ref')
const syncLock = ref(true)

let playOffset = 0
const linkedRate = ref(1)
const playbackError = ref('')

function linkAt(refSeconds: number, targetSeconds: number) {
  const segment = segments.value.find(
    (s) =>
      refSeconds >= s.ref_start - 0.05 &&
      refSeconds <= s.ref_end + 0.05 &&
      targetSeconds >= s.target_start - 0.05 &&
      targetSeconds <= s.target_end + 0.05
  )
  const rate = segment
    ? (segment.target_end - segment.target_start) / Math.max(0.001, segment.ref_end - segment.ref_start)
    : 1
  linkedRate.value = syncLock.value && rate >= 0.25 && rate <= 4 ? rate : 1
  playOffset = targetSeconds - refSeconds * linkedRate.value
  if (tgtEl.value) tgtEl.value.playbackRate = linkedRate.value
}

watch(syncLock, () => linkAt(refTime.value, tgtTime.value))
const pendingStart: StudioTimes | null = props.startAt
const initialSeekDone: Record<Track, boolean> = { ref: false, tgt: false }

const segments = computed(() => props.segments ?? props.result.matched_segments ?? [])
const sortedSegIdx = computed(() =>
  segments.value.map((_, i) => i).sort((a, b) => segments.value[a].ref_start - segments.value[b].ref_start)
)
const refTotal = computed(() => refDur.value || props.result.ref_duration || 0)
const tgtTotal = computed(() => tgtDur.value || props.result.target_duration || 0)
const isPlaying = computed(() => refPlaying.value || tgtPlaying.value)
const isTheater = computed(() => props.variant === 'theater')

const refSegIdx = computed(() =>
  segments.value.findIndex((s) => refTime.value >= s.ref_start - 0.05 && refTime.value <= s.ref_end + 0.05)
)
const tgtSegIdx = computed(() =>
  segments.value.findIndex((s) => tgtTime.value >= s.target_start - 0.05 && tgtTime.value <= s.target_end + 0.05)
)
watch(refSegIdx, (i) => emit('active-segment', i), { immediate: true })

function el(tr: Track) {
  return tr === 'ref' ? refEl.value : tgtEl.value
}

function totalOf(tr: Track) {
  return tr === 'ref' ? refTotal.value : tgtTotal.value
}

function clampTime(tr: Track, v: number) {
  const d = el(tr)?.duration
  const max = d && Number.isFinite(d) ? d : totalOf(tr) || Number.POSITIVE_INFINITY
  return Math.min(Math.max(0, v), max)
}

function setTime(tr: Track, v: number) {
  const c = clampTime(tr, v)
  const e = el(tr)
  if (e) {
    try {
      e.currentTime = c
    } catch {
      /* media not seekable yet */
    }
  }
  if (tr === 'ref') refTime.value = c
  else tgtTime.value = c
}

/* ---------- rAF sampling loop (smooth playheads + drift correction) ---------- */
let raf = 0
function onEnded(tr: Track) {
  setPlaying(tr, false)
  if (syncLock.value) pauseBoth()
}
function sample() {
  const r = refEl.value
  const g = tgtEl.value
  if (r) refTime.value = r.currentTime
  if (g) tgtTime.value = g.currentTime
  if (syncLock.value && r && g && !r.paused && !g.paused && !r.seeking && !g.seeking) {
    const expected = r.currentTime * linkedRate.value + playOffset
    const gd = Number.isFinite(g.duration) ? g.duration : Number.POSITIVE_INFINITY
    if (expected >= 0 && expected < gd && Math.abs(g.currentTime - expected) > 0.12) {
      g.currentTime = expected
    }
  }
}
function tick() {
  raf = 0
  sample()
  if (isPlaying.value) raf = requestAnimationFrame(tick)
}
function ensureLoop() {
  if (!raf) raf = requestAnimationFrame(tick)
}

/* ---------- Transport ---------- */
function playTrack(tr: Track) {
  el(tr)
    ?.play()
    .catch((error) => {
      if (error.name === 'AbortError') return
      playbackError.value = '無法播放，請檢查影片格式或重新載入。'
      if (syncLock.value) pauseBoth()
    })
}
function pauseTrack(tr: Track) {
  el(tr)?.pause()
}
function playBoth() {
  playbackError.value = ''
  linkAt(refTime.value, tgtTime.value)
  playTrack('ref')
  playTrack('tgt')
}
function pauseBoth() {
  pauseTrack('ref')
  pauseTrack('tgt')
  sample()
}
function togglePlay() {
  if (isPlaying.value) pauseBoth()
  else playBoth()
}

function onStageClick(tr: Track) {
  if (syncLock.value) {
    togglePlay()
    return
  }
  const e = el(tr)
  if (!e) return
  if (e.paused) playTrack(tr)
  else pauseTrack(tr)
}

function step(delta: number) {
  if (syncLock.value) seekTrack('ref', refTime.value + delta)
  else {
    setTime('ref', refTime.value + delta)
    setTime('tgt', tgtTime.value + delta)
  }
}

function seekTrack(tr: Track, time: number) {
  if (!syncLock.value) return setTime(tr, time)
  const seg = segments.value.find((s) =>
    tr === 'ref' ? time >= s.ref_start && time <= s.ref_end : time >= s.target_start && time <= s.target_end
  )
  if (seg) linkAt(seg.ref_start, seg.target_start)
  else linkAt(refTime.value, tgtTime.value)
  const refSeconds = tr === 'ref' ? time : (time - playOffset) / linkedRate.value
  setTime('ref', refSeconds)
  setTime('tgt', refSeconds * linkedRate.value + playOffset)
}

function seekSegment(i: number) {
  const s = segments.value[i]
  if (!s) return
  setTime('ref', s.ref_start)
  setTime('tgt', s.target_start)
  linkAt(s.ref_start, s.target_start)
}

function jumpSegment(dir: 1 | -1) {
  const order = sortedSegIdx.value
  if (!order.length) return
  const cur = refTime.value
  if (dir === 1) {
    const next = order.find((i) => segments.value[i].ref_start > cur + 0.05)
    if (next !== undefined) seekSegment(next)
  } else {
    const prev = [...order].reverse().find((i) => segments.value[i].ref_start < cur - 0.3)
    seekSegment(prev !== undefined ? prev : order[0])
  }
}

function seekTo(times: StudioTimes) {
  linkAt(times.ref, times.tgt)
  setTime('ref', times.ref)
  setTime('tgt', times.tgt)
}

function getTimes(): StudioTimes {
  return { ref: refTime.value, tgt: tgtTime.value }
}

function expand() {
  pauseBoth()
  emit('expand', getTimes())
}

/* ---------- Media element events ---------- */
function onLoadedMeta(tr: Track) {
  const e = el(tr)
  if (!e) return
  if (e.readyState >= 2) setState(tr, 'ready')
  const d = Number.isFinite(e.duration) ? e.duration : 0
  if (tr === 'ref') refDur.value = d
  else tgtDur.value = d
  if (initialSeekDone[tr]) return
  initialSeekDone[tr] = true
  if (pendingStart) {
    setTime(tr, pendingStart[tr])
    linkAt(pendingStart.ref, pendingStart.tgt)
  } else if (sortedSegIdx.value.length) {
    // Land both viewers on the first matched segment so reviewers see the overlap immediately.
    const s = segments.value[sortedSegIdx.value[0]]
    setTime(tr, tr === 'ref' ? s.ref_start : s.target_start)
    linkAt(s.ref_start, s.target_start)
  }
}
function setState(tr: Track, st: LoadState) {
  if (tr === 'ref') refState.value = st
  else tgtState.value = st
}
function setPlaying(tr: Track, v: boolean) {
  if (tr === 'ref') refPlaying.value = v
  else tgtPlaying.value = v
  if (v) ensureLoop()
  else sample()
}
function onTimeUpdate(tr: Track) {
  if (isPlaying.value) return
  const e = el(tr)
  if (!e) return
  if (tr === 'ref') refTime.value = e.currentTime
  else tgtTime.value = e.currentTime
}
function retryLoad(tr: Track) {
  setState(tr, 'loading')
  initialSeekDone[tr] = false
  el(tr)?.load()
}

/* ---------- Timeline geometry + hover ---------- */
interface HoverInfo {
  track: Track
  ratio: number
  x: number
  time: number
  seg: number
}
const hover = ref<HoverInfo | null>(null)

function pct(time: number, total: number) {
  if (!total) return 0
  return Math.max(0, Math.min(100, (time / total) * 100))
}

function segBox(start: number, end: number, total: number) {
  const left = pct(start, total)
  const width = Math.max(0.8, Math.min(100 - left, pct(end, total) - left))
  return { left, width }
}

function segStyle(start: number, end: number, total: number) {
  const b = segBox(start, end, total)
  return { left: `${b.left}%`, width: `${b.width}%` }
}

const links = computed(() =>
  segments.value.map((s, i) => {
    const r = segBox(s.ref_start, s.ref_end, refTotal.value)
    const t = segBox(s.target_start, s.target_end, tgtTotal.value)
    return {
      i,
      points: `${r.left},0 ${r.left + r.width},0 ${t.left + t.width},10 ${t.left},10`,
    }
  })
)

function onLaneMove(tr: Track, e: MouseEvent) {
  const lane = e.currentTarget as HTMLElement
  const host = lanesEl.value
  if (!host) return
  const rect = lane.getBoundingClientRect()
  const hostRect = host.getBoundingClientRect()
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
  const time = ratio * totalOf(tr)
  const segAttr = (e.target as HTMLElement)?.closest?.('[data-seg]')?.getAttribute('data-seg')
  let seg = segAttr != null ? Number(segAttr) : -1
  if (seg < 0) {
    seg = segments.value.findIndex((s) =>
      tr === 'ref' ? time >= s.ref_start && time <= s.ref_end : time >= s.target_start && time <= s.target_end
    )
  }
  const x = Math.max(96, Math.min(hostRect.width - 96, e.clientX - hostRect.left))
  hover.value = { track: tr, ratio, x, time, seg }
}

let drag: { id: number; playing: Track[] } | null = null

function beginDrag(tr: Track, e: PointerEvent) {
  if (drag || e.button !== 0 || !e.isPrimary) return
  const lane = e.currentTarget as HTMLElement
  lane.setPointerCapture(e.pointerId)
  const tracks: Track[] = syncLock.value ? ['ref', 'tgt'] : [tr]
  const playing = tracks.filter((track) => el(track)?.paused === false)
  drag = { id: e.pointerId, playing }
  playing.forEach(pauseTrack)
  dragLane(tr, e)
}

function endDrag(e: PointerEvent) {
  if (drag?.id !== e.pointerId) return
  const { playing } = drag
  drag = null
  hover.value = null
  playing.forEach(playTrack)
}

function dragLane(tr: Track, e: PointerEvent) {
  onLaneMove(tr, e)
  if (drag?.id !== e.pointerId) return
  if (hover.value) hover.value.seg = -1
  const lane = e.currentTarget as HTMLElement
  const rect = lane.getBoundingClientRect()
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
  seekTrack(tr, ratio * totalOf(tr))
}

const hoverSeg = computed(() => (hover.value && hover.value.seg >= 0 ? segments.value[hover.value.seg] : null))

/* ---------- Hotkeys ---------- */
function onKey(e: KeyboardEvent) {
  if (!props.hotkeys || (e.key === ' ' && (e.target as HTMLElement)?.tagName === 'BUTTON')) return
  const target = e.target as HTMLElement | null
  const tag = target?.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) return
  if (e.ctrlKey || e.metaKey || e.altKey) return
  switch (e.key) {
    case ' ':
      e.preventDefault()
      if (tag === 'BUTTON') target?.blur()
      togglePlay()
      break
    case 'ArrowLeft':
      e.preventDefault()
      step(e.shiftKey ? -5 : -1)
      break
    case 'ArrowRight':
      e.preventDefault()
      step(e.shiftKey ? 5 : 1)
      break
    case '[':
      jumpSegment(-1)
      break
    case ']':
      jumpSegment(1)
      break
    case 'm':
    case 'M':
      muted.value = !muted.value
      break
    case 'f':
    case 'F':
      if (!isTheater.value) expand()
      break
  }
}

onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKey)
  if (raf) cancelAnimationFrame(raf)
  refEl.value?.pause()
  tgtEl.value?.pause()
})

defineExpose({ seekSegment, seekTo, getTimes, pause: pauseBoth, togglePlay })
</script>

<template>
  <div class="studio" :class="[`v-${variant}`]">
    <!-- Viewers -->
    <div class="stages">
      <div class="stage-col">
        <div class="stage-cap">
          <span class="cap-dot ref" />
          <span class="cap-role">參考影片</span>
          <span class="time tabular">{{ formatTimecode(refTime) }} / {{ formatTimecode(refTotal) }}</span>
        </div>
        <div class="caption">
          <span class="cap-title truncate" :title="result.ref_title || result.ref_media_id">
            {{ result.ref_title || result.ref_media_id }}
          </span>
        </div>
        <div
          class="stage"
          :class="{ playing: refPlaying, ready: refState === 'ready' }"
          @click="onStageClick('ref')"
        >
          <video
            ref="refEl"
            :src="api.streamUrl(result.ref_media_id)"
            :muted="muted || audioFrom !== 'ref'"
            preload="auto"
            playsinline
            disablepictureinpicture
            @loadedmetadata="onLoadedMeta('ref')"
            @loadeddata="setState('ref', 'ready')"
            @canplay="setState('ref', 'ready')"
            @error="setState('ref', 'error')"
            @play="setPlaying('ref', true)"
            @pause="setPlaying('ref', false)"
            @ended="onEnded('ref')"
            @timeupdate="onTimeUpdate('ref')"
            @seeked="onTimeUpdate('ref')"
          />
          <div v-if="refState === 'loading'" class="stage-msg">載入影片中…</div>
          <div v-else-if="refState === 'error'" class="stage-msg err" @click.stop>
            <span>無法載入參考影片串流</span>
            <button class="btn btn-sm" @click="retryLoad('ref')"><RotateCcw :size="12" /> 重新載入</button>
          </div>
          <input
            class="scrub"
            type="range"
            min="0"
            step="0.01"
            :aria-label="'參考影片進度'"
            :value="refTime"
            :max="refTotal || 1"
            @click.stop
            @input="seekTrack('ref', Number(($event.target as HTMLInputElement).value))"
          />
          <span v-if="refSegIdx >= 0" class="stage-chip ref">重合 #{{ refSegIdx + 1 }}</span>
          <span v-if="refState === 'ready' && !refPlaying" class="stage-glyph"
            ><Play :size="isTheater ? 22 : 16"
          /></span>
        </div>
      </div>

      <div class="stage-col">
        <div class="stage-cap">
          <span class="cap-dot tgt" />
          <span class="cap-role">目標影片</span>
          <span class="time tabular">{{ formatTimecode(tgtTime) }} / {{ formatTimecode(tgtTotal) }}</span>
        </div>
        <div class="caption">
          <span class="cap-title truncate" :title="result.target_title || result.target_media_id">
            {{ result.target_title || result.target_media_id }}
          </span>
        </div>
        <div
          class="stage"
          :class="{ playing: tgtPlaying, ready: tgtState === 'ready' }"
          @click="onStageClick('tgt')"
        >
          <video
            ref="tgtEl"
            :src="api.streamUrl(result.target_media_id)"
            :muted="muted || audioFrom !== 'tgt'"
            preload="auto"
            playsinline
            disablepictureinpicture
            @loadedmetadata="onLoadedMeta('tgt')"
            @loadeddata="setState('tgt', 'ready')"
            @canplay="setState('tgt', 'ready')"
            @error="setState('tgt', 'error')"
            @play="setPlaying('tgt', true)"
            @pause="setPlaying('tgt', false)"
            @ended="onEnded('tgt')"
            @timeupdate="onTimeUpdate('tgt')"
            @seeked="onTimeUpdate('tgt')"
          />
          <div v-if="tgtState === 'loading'" class="stage-msg">載入影片中…</div>
          <div v-else-if="tgtState === 'error'" class="stage-msg err" @click.stop>
            <span>無法載入目標影片串流</span>
            <button class="btn btn-sm" @click="retryLoad('tgt')"><RotateCcw :size="12" /> 重新載入</button>
          </div>
          <input
            class="scrub"
            type="range"
            min="0"
            step="0.01"
            :aria-label="'目標影片進度'"
            :value="tgtTime"
            :max="tgtTotal || 1"
            @click.stop
            @input="seekTrack('tgt', Number(($event.target as HTMLInputElement).value))"
          />
          <span v-if="tgtSegIdx >= 0" class="stage-chip tgt">重合 #{{ tgtSegIdx + 1 }}</span>
          <span v-if="tgtState === 'ready' && !tgtPlaying" class="stage-glyph"
            ><Play :size="isTheater ? 22 : 16"
          /></span>
        </div>
      </div>
    </div>

    <!-- Unified transport bar -->
    <div v-if="playbackError" role="alert">{{ playbackError }}</div>
    <div class="transport">
      <div class="tp-group">
        <button
          class="icon-btn"
          title="上一個重合片段 ( [ )"
          :disabled="!segments.length"
          @click="jumpSegment(-1)"
        >
          <SkipBack :size="14" />
        </button>
        <button class="icon-btn step-btn mono" title="後退 1 秒 (←，Shift 為 5 秒)" @click="step(-1)">−1s</button>
        <button class="play-btn" :title="isPlaying ? '暫停 (空白鍵)' : '同步播放 (空白鍵)'" @click="togglePlay">
          <Pause v-if="isPlaying" :size="15" />
          <Play v-else :size="15" />
        </button>
        <button class="icon-btn step-btn mono" title="前進 1 秒 (→，Shift 為 5 秒)" @click="step(1)">+1s</button>
        <button class="icon-btn" title="下一個重合片段 ( ] )" :disabled="!segments.length" @click="jumpSegment(1)">
          <SkipForward :size="14" />
        </button>
      </div>

      <div class="tp-group tp-right">
        <button
          v-if="!muted"
          class="audio-src"
          title="切換監聽聲道"
          @click="audioFrom = audioFrom === 'ref' ? 'tgt' : 'ref'"
        >
          <i class="tc-dot" :class="audioFrom" />{{ audioFrom === 'ref' ? '參考聲道' : '目標聲道' }}
        </button>
        <button
          class="icon-btn"
          :class="{ on: !muted }"
          :title="muted ? '取消靜音 (M)' : '靜音 (M)'"
          @click="muted = !muted"
        >
          <VolumeX v-if="muted" :size="15" />
          <Volume2 v-else :size="15" />
        </button>
        <button
          class="icon-btn sync-btn"
          :aria-pressed="syncLock"
          :class="{ on: syncLock }"
          :title="syncLock ? '同步鎖定中：兩軌保持相對位置' : '同步已解除：可各自點擊播放與跳轉'"
          @click="syncLock = !syncLock"
        >
          <Link2 v-if="syncLock" :size="15" />
          <Link2Off v-else :size="15" /> {{ syncLock ? '同步播放' : '獨立播放' }}
        </button>
        <button v-if="!isTheater" class="icon-btn" title="劇院模式並排檢視 (F)" @click="expand">
          <Maximize2 :size="14" />
        </button>
      </div>
    </div>

    <!-- Interactive matched timeline -->
    <div class="timeline">
      <div class="tl-head">
        <span class="section-label">重合時間軸</span>
        <span v-if="syncLock && linkedRate !== 1" class="mono">目標 {{ linkedRate.toFixed(2) }}×</span>
        <span class="tl-hint">
          <template v-if="segments.length">{{ segments.length }} 段重合 · 點擊或拖曳時間軸定位</template>
          <template v-else>未偵測到重合片段</template>
        </span>
      </div>

      <div class="tl-grid">
        <div class="tl-labels">
          <div class="tl-label">
            <span class="cap-dot ref" />參考
            <span class="tl-dur mono">{{ formatTimecode(refTotal) }}</span>
          </div>
          <div class="tl-gap" />
          <div class="tl-label">
            <span class="cap-dot tgt" />目標
            <span class="tl-dur mono">{{ formatTimecode(tgtTotal) }}</span>
          </div>
        </div>

        <div ref="lanesEl" class="tl-lanes" @mouseleave="hover = null">
          <div class="lane lane-ref"
            @pointerdown="beginDrag('ref', $event)"
            @pointermove="dragLane('ref', $event)"
            @lostpointercapture="endDrag"
          >
            <button
              v-for="(seg, i) in segments"
              :key="'r' + i"
              class="seg ref"
              :class="{ active: refSegIdx === i, hovered: hover?.seg === i }"
              :data-seg="i"
              :style="segStyle(seg.ref_start, seg.ref_end, refTotal)"
              :aria-label="`重合片段 ${i + 1}`"
              @click.stop="$event.detail === 0 && seekSegment(i)"
            >
              <span v-if="segBox(seg.ref_start, seg.ref_end, refTotal).width > 5" class="seg-num mono">{{
                i + 1
              }}</span>
            </button>
            <div v-if="hover?.track === 'ref'" class="hover-line" :style="{ left: hover.ratio * 100 + '%' }" />
            <div class="playhead" :style="{ left: pct(refTime, refTotal) + '%' }" />
          </div>

          <svg class="links" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
            <polygon
              v-for="l in links"
              :key="'l' + l.i"
              :points="l.points"
              :class="{ active: refSegIdx === l.i || hover?.seg === l.i }"
            />
            <line
              class="ph-link"
              :x1="pct(refTime, refTotal)"
              y1="0"
              :x2="pct(tgtTime, tgtTotal)"
              y2="10"
              vector-effect="non-scaling-stroke"
            />
          </svg>

          <div class="lane lane-tgt"
            @pointerdown="beginDrag('tgt', $event)"
            @pointermove="dragLane('tgt', $event)"
            @lostpointercapture="endDrag"
          >
            <button
              v-for="(seg, i) in segments"
              :key="'t' + i"
              class="seg tgt"
              :class="{ active: tgtSegIdx === i, hovered: hover?.seg === i }"
              :data-seg="i"
              :style="segStyle(seg.target_start, seg.target_end, tgtTotal)"
              :aria-label="`重合片段 ${i + 1}`"
              @click.stop="$event.detail === 0 && seekSegment(i)"
            >
              <span v-if="segBox(seg.target_start, seg.target_end, tgtTotal).width > 5" class="seg-num mono">{{
                i + 1
              }}</span>
            </button>
            <div v-if="hover?.track === 'tgt'" class="hover-line" :style="{ left: hover.ratio * 100 + '%' }" />
            <div class="playhead" :style="{ left: pct(tgtTime, tgtTotal) + '%' }" />
          </div>

          <div v-if="hover" class="tl-tip" :style="{ left: hover.x + 'px' }">
            <template v-if="hoverSeg">
              <div class="tip-head">
                <span>重合片段 #{{ hover.seg + 1 }}</span>
                <span class="mono">{{ (hoverSeg.confidence * 100).toFixed(0) }}%</span>
              </div>
              <div class="tip-row mono">
                <i class="tc-dot ref" />{{ formatTimecode(hoverSeg.ref_start) }} –
                {{ formatTimecode(hoverSeg.ref_end) }}
              </div>
              <div class="tip-row mono">
                <i class="tc-dot tgt" />{{ formatTimecode(hoverSeg.target_start) }} –
                {{ formatTimecode(hoverSeg.target_end) }}
              </div>
              <div class="tip-foot">
                長度 {{ hoverSeg.duration.toFixed(1) }}s · 倍速 {{ hoverSeg.speed_ratio.toFixed(2) }}×
              </div>
            </template>
            <template v-else>
              <div class="tip-row mono">
                <i class="tc-dot" :class="hover.track" />{{ formatTimecode(hover.time) }}
              </div>
              <div class="tip-foot">{{ syncLock ? '點擊跳轉（保持兩軌相對位置）' : '點擊跳轉此軌' }}</div>
            </template>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.studio {
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
  container-type: inline-size;
}

/* ---------- Viewers ---------- */
.stages {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
}

.stage-col {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}

.stage-cap {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  color: var(--text-secondary);
  min-width: 0;
  height: 24px;
}

.cap-role {
  font-weight: 600;
  font-size: 15px;
  color: var(--text-primary);
  flex-shrink: 0;
}

.time {
  margin-left: auto;
  font-size: 12px;
}
.caption {
  display: flex;
  min-width: 0;
  padding-bottom: 4px;
  font-size: var(--small);
}
.cap-title {
  color: var(--text-muted);
}

.cap-dot,
.tc-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 2px;
  flex-shrink: 0;
}

.cap-dot.ref,
.tc-dot.ref {
  background: var(--track-ref);
}

.cap-dot.tgt,
.tc-dot.tgt {
  background: var(--track-tgt);
}

.stage {
  position: relative;
  aspect-ratio: 16 / 9;
  background: var(--bg-stage);
  border-radius: var(--radius-sm);
  overflow: hidden;
  cursor: pointer;
  box-shadow: inset 0 0 0 1px var(--border-subtle);
}

.stage video {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}

.stage::after {
  content: '';
  position: absolute;
  inset: 0;
  border-radius: inherit;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.06);
  pointer-events: none;
  transition: box-shadow var(--ease-ui);
}

.stage:hover::after {
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.18);
}

.stage-msg {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  font-size: 13px;
  color: rgba(255, 255, 255, 0.55);
  cursor: default;
  text-align: center;
  padding: 8px;
}

.stage-msg.err {
  color: #f0a29c;
  background: rgba(0, 0, 0, 0.6);
}

.stage-chip {
  position: absolute;
  top: 6px;
  left: 6px;
  height: 18px;
  padding: 0 6px;
  border-radius: 3px;
  font-size: 10.5px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  color: #0b0b0c;
  pointer-events: none;
}

.stage-chip.ref,
.stage-chip.tgt {
  top: 10px;
  left: 10px;
  font-size: 11px;
  background: #111b;
  color: white;
  height: 22px;
  border-radius: 5px;
}
.scrub {
  position: absolute;
  bottom: 0;
  height: 28px;
  touch-action: none;
  left: 4%;
  width: 92%;
  opacity: 0;
  accent-color: var(--ref-bar);
}
.stage-col:last-child .scrub {
  accent-color: var(--target-bar);
}
.stage:hover .scrub,
.scrub:active,
.scrub:focus-visible {
  opacity: 1;
}
.sync-btn {
  width: auto;
  padding: 0 10px;
  gap: 6px;
  font-size: 13px;
}
.stage-glyph {
  position: absolute;
  right: 10px;
  bottom: 26px;
  width: 26px;
  height: 26px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  background: rgba(0, 0, 0, 0.55);
  opacity: 0;
  transition: opacity var(--ease-ui);
  pointer-events: none;
}

.stage:hover .stage-glyph {
  opacity: 1;
}

/* ---------- Transport ---------- */
.transport {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px;
  border-radius: var(--radius-sm);
  background: var(--bg-elevated);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
}

.tp-group {
  display: flex;
  align-items: center;
  gap: 2px;
}

.tp-right {
  justify-content: flex-end;
}

.step-btn {
  width: auto;
  padding: 0 6px;
  font-size: 12px;
}

.play-btn {
  width: 46px;
  height: 34px;
  margin: 0 3px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: var(--radius-sm);
  background: var(--accent);
  color: var(--accent-text);
  transition:
    opacity var(--ease-ui),
    transform var(--ease-ui);
}

.play-btn:hover {
  opacity: 0.88;
}

.play-btn:active {
  transform: scale(0.96);
}

.audio-src {
  height: 24px;
  padding: 0 8px;
  border-radius: var(--radius-xs);
  font-size: 12px;
  color: var(--text-secondary);
  display: inline-flex;
  align-items: center;
  gap: 6px;
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  transition:
    background var(--ease-ui),
    color var(--ease-ui);
  margin-right: 2px;
}

.audio-src:hover {
  background: var(--bg-hover);
  color: var(--text-primary);
}

/* ---------- Timeline ---------- */
.timeline {
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding-top: 10px;
}

.tl-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
}

.tl-hint {
  font-size: 12px;
  color: var(--text-muted);
}

.tl-grid {
  display: grid;
  grid-template-columns: 123px minmax(0, 1fr);
  gap: 8px;
}

.tl-labels {
  display: flex;
  flex-direction: column;
}

.tl-label {
  white-space: nowrap;
  height: 22px;
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 500;
  color: var(--text-secondary);
}

.tl-dur {
  margin-left: auto;
  font-size: 12px;
  color: var(--text-muted);
}

.tl-gap {
  height: 16px;
}

.tl-lanes {
  position: relative;
  display: flex;
  flex-direction: column;
}

.lane {
  position: relative;
  height: 22px;
  border-radius: var(--radius-xs);
  background: var(--bg-input);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  cursor: ew-resize;
  touch-action: none;
  user-select: none;
}

.links {
  display: block;
  width: 100%;
  height: 16px;
  overflow: visible;
}

.links polygon {
  fill: var(--track-ref-soft);
  transition: fill var(--ease-ui);
}

.links polygon.active {
  fill: var(--track-ref);
  fill-opacity: 0.3;
}

.ph-link {
  stroke: var(--playhead);
  stroke-width: 1;
  stroke-dasharray: 2 2;
  opacity: 0.45;
}

.seg {
  position: absolute;
  top: 3px;
  bottom: 3px;
  border-radius: 3px;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  transition:
    filter var(--ease-ui),
    box-shadow var(--ease-ui);
  cursor: pointer;
}

.seg.ref {
  background: var(--ref-bar);
}
.seg.tgt {
  background: var(--target-bar);
}

.seg:hover,
.seg.hovered {
  filter: brightness(1.12);
}

.seg.active {
  filter: saturate(1.3);
}
.seg-num {
  font-size: 11px;
  color: #1e1920;
  pointer-events: none;
}

.playhead {
  position: absolute;
  top: -3px;
  bottom: -3px;
  width: 2px;
  margin-left: -1px;
  background: var(--playhead);
  border-radius: 1px;
  pointer-events: none;
}

.hover-line {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 1px;
  background: var(--text-muted);
  opacity: 0.7;
  pointer-events: none;
}

.tl-tip {
  position: absolute;
  top: calc(100% + 8px);
  z-index: 20;
  transform: translateX(-50%);
  min-width: 168px;
  padding: 7px 9px;
  border-radius: var(--radius-sm);
  background: var(--bg-elevated);
  box-shadow: var(--shadow-popover);
  font-size: 12px;
  color: var(--text-secondary);
  pointer-events: none;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.tip-head {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  font-weight: 600;
  color: var(--text-primary);
}

.tip-row {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--text-primary);
}

.tip-foot {
  color: var(--text-muted);
  font-size: 10.5px;
}

/* ---------- Theater variant ---------- */
.v-theater {
  gap: 14px;
}

.v-theater .stages {
  gap: 12px;
}

.v-theater .stage-cap {
  font-size: 12.5px;
  height: 18px;
}

.v-theater .transport {
  padding: 6px 10px;
}

.v-theater .lane,
.v-theater .tl-label {
  white-space: nowrap;
  height: 28px;
}

.v-theater .seg {
  top: 4px;
  bottom: 4px;
}

.v-theater .tl-gap,
.v-theater .links {
  height: 22px;
}

.transport,
.tl-head {
  flex-wrap: wrap;
}
.tl-head .mono {
  font-size: 13px;
  color: var(--text-muted);
}
@container (max-width:610px) {
  .tl-grid {
    grid-template-columns: 50px minmax(0, 1fr);
  }
  .tl-hint,
  .tl-dur {
    display: none;
  }
  .time {
    font-size: 10px;
  }
  .tl-tip {
    max-width: 100%;
    min-width: 0;
    width: 198px;
  }
}
@container (max-width:460px) {
  .stage-cap,
  .v-theater .stage-cap {
    flex-wrap: wrap;
    height: auto;
  }
  .time {
    margin: 0;
    width: 100%;
    font-size: 11px;
  }
  .stage-chip.ref,
  .stage-chip.tgt {
    display: none;
  }
  .transport {
    justify-content: center;
    gap: 4px;
  }
  .stages {
    gap: 8px;
  }
  .stage-msg {
    font-size: 11px;
  }
}
@media (pointer: coarse) {
  .scrub {
    opacity: 1;
  }
}
</style>
