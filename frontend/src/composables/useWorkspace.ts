import { computed, ref, watch } from 'vue'
import { api } from '@/services/api'
import type {
  ComparisonResult,
  JobItem,
  JobMode,
  JobRecord,
  MediaItem,
  NavTab,
  PipelineMode,
  ReviewStatus,
} from '@/types/api'

const savedTab = (typeof sessionStorage !== 'undefined' ? sessionStorage.getItem('vss_active_tab') : null) as NavTab | null
const activeTab = ref<NavTab>(savedTab && ['workspace', 'library', 'history', 'settings'].includes(savedTab) ? savedTab : 'workspace')
watch(activeTab, (v) => {
  if (typeof sessionStorage !== 'undefined') sessionStorage.setItem('vss_active_tab', v)
})
const jobMode = ref<JobMode>('one_to_many')
const pipelineMode = ref<PipelineMode>('multimodal')
const resolution = ref('480p')
const matchThreshold = ref(60)
const weights = ref({ visual: 0.45, audio: 0.3, text: 0.25 })

const refMedia = ref<MediaItem | null>(null)
const targetMedias = ref<MediaItem[]>([])
const activeJob = ref<JobRecord | null>(null)
const selectedResultId = ref<string | null>(null)
const submitting = ref(false)
const workspaceError = ref<string | null>(null)
/** Comparison Builder visibility (always shown when there is no active job). */
const builderOpen = ref(false)

function stubFromItem(it: JobItem): MediaItem {
  return {
    id: it.media_id,
    source_type: ((it.source_type as MediaItem['source_type']) || 'local'),
    source_uri: it.source_uri || '',
    title: it.title || it.media_id,
    duration: it.duration || 0,
    width: 0,
    height: 0,
    fps: 0,
    thumbnail_path: null,
    status: 'ready',
    metadata: {},
    created_at: 0,
    updated_at: 0,
  }
}

let sse: EventSource | null = null
let restoredOnce = false

watch(
  () => activeJob.value?.id,
  (jid) => {
    if (typeof sessionStorage !== 'undefined') {
      if (jid) sessionStorage.setItem('vss_active_job_id', jid)
      else sessionStorage.removeItem('vss_active_job_id')
    }
  }
)

function closeSse() {
  if (sse) {
    sse.close()
    sse = null
  }
}

function connectJobSse(jobId: string) {
  closeSse()
  sse = new EventSource(`/api/jobs/${jobId}/events`)
  sse.onmessage = async (evt) => {
    if (!evt.data) return
    let data: Record<string, any>
    try {
      data = JSON.parse(evt.data)
    } catch {
      return
    }
    if (!activeJob.value || activeJob.value.id !== jobId) return

    if (data.type === 'snapshot' && data.job) {
      activeJob.value = data.job
      return
    }

    if (data.type === 'item_progress' && activeJob.value.items) {
      const it = activeJob.value.items.find((x) => x.id === data.item_id)
      if (it) {
        it.phase = data.phase
        it.percent = data.percent
        it.message = data.msg
        it.status = data.percent >= 100 ? 'completed' : 'running'
        if (data.msg) it.logs = [...(it.logs || []), data.msg]
      }
    } else if (data.type === 'item_error' && activeJob.value.items) {
      const it = activeJob.value.items.find((x) => x.id === data.item_id)
      if (it) {
        it.status = 'failed'
        it.phase = 'error'
        it.error_code = data.error_code
        it.error_detail = data.msg
        it.message = data.msg
      }
    } else if (data.type === 'result') {
      // Fetch full job once to get joined media titles/durations cleanly
      try {
        activeJob.value = await api.getJob(jobId)
        if (!selectedResultId.value && activeJob.value.results?.length) {
          selectedResultId.value = activeJob.value.results[0].id
        }
      } catch {
        // ignore
      }
    } else if (data.type === 'job_status') {
      try {
        activeJob.value = await api.getJob(jobId)
      } catch {
        activeJob.value.status = data.status
      }
      if (['completed', 'partial', 'failed', 'canceled'].includes(data.status)) {
        closeSse()
      }
    }
  }
  sse.onerror = () => {
    // EventSource will auto-reconnect unless closed
  }
}

export function useWorkspace() {
  const isRunning = computed(
    () => activeJob.value?.status === 'queued' || activeJob.value?.status === 'running'
  )

  const canStart = computed(() => {
    if (submitting.value || isRunning.value) return false
    if (jobMode.value === 'one_to_many') {
      return !!refMedia.value && targetMedias.value.length > 0
    }
    const count = (refMedia.value ? 1 : 0) + targetMedias.value.length
    return count >= 2
  })

  const pairCount = computed(() => {
    if (jobMode.value === 'one_to_many') return refMedia.value ? targetMedias.value.length : 0
    const n = (refMedia.value ? 1 : 0) + targetMedias.value.length
    return n >= 2 ? (n * (n - 1)) / 2 : 0
  })

  const showBuilder = computed(() => !activeJob.value || builderOpen.value)

  const selectedResult = computed<ComparisonResult | null>(() => {
    const list = activeJob.value?.results || []
    return list.find((r) => r.id === selectedResultId.value) || null
  })

  function setRefMedia(m: MediaItem) {
    refMedia.value = m
    targetMedias.value = targetMedias.value.filter((t) => t.id !== m.id)
  }

  function addTargetMedia(m: MediaItem) {
    if (refMedia.value?.id === m.id) return
    if (targetMedias.value.some((t) => t.id === m.id)) return
    targetMedias.value.push(m)
  }

  function removeTargetMedia(id: string) {
    targetMedias.value = targetMedias.value.filter((t) => t.id !== id)
  }

  function clearInputs() {
    refMedia.value = null
    targetMedias.value = []
    workspaceError.value = null
  }

  /** Rebuild builder inputs from a job's items so "展開編輯" can tweak and re-run it. */
  function hydrateInputsFromJob(job: JobRecord) {
    const items = job.items || []
    const seen = new Set<string>()
    let refItem: MediaItem | null = null
    const tgts: MediaItem[] = []
    for (const it of items) {
      if (seen.has(it.media_id)) continue
      seen.add(it.media_id)
      if (it.role === 'ref' && !refItem) refItem = stubFromItem(it)
      else tgts.push(stubFromItem(it))
    }
    jobMode.value = job.mode
    pipelineMode.value = job.pipeline_mode
    refMedia.value = refItem
    targetMedias.value = tgts
  }

  function openBuilder(mode: 'new' | 'edit' = 'new') {
    workspaceError.value = null
    if (mode === 'new') {
      refMedia.value = null
      targetMedias.value = []
    } else if (activeJob.value && !refMedia.value && !targetMedias.value.length) {
      hydrateInputsFromJob(activeJob.value)
    }
    builderOpen.value = true
    activeTab.value = 'workspace'
  }

  function closeBuilder() {
    builderOpen.value = false
  }

  async function startJob() {
    if (!canStart.value) return
    submitting.value = true
    workspaceError.value = null
    selectedResultId.value = null
    try {
      const targetIds = targetMedias.value.map((t) => t.id)
      const job = await api.createJob({
        mode: jobMode.value,
        pipeline_mode: pipelineMode.value,
        ref_source: jobMode.value === 'one_to_many' ? refMedia.value?.id : refMedia.value?.id || null,
        target_sources: targetIds,
        resolution: resolution.value,
        match_threshold: matchThreshold.value,
        weights: weights.value,
      })
      activeJob.value = job
      builderOpen.value = false
      connectJobSse(job.id)
    } catch (e: any) {
      workspaceError.value = e?.response?.data?.detail || e?.message || '建立任務失敗'
    } finally {
      submitting.value = false
    }
  }

  async function cancelActiveJob() {
    if (!activeJob.value) return
    await api.cancelJob(activeJob.value.id)
    activeJob.value = await api.getJob(activeJob.value.id)
    closeSse()
  }

  async function retryFailedItems() {
    if (!activeJob.value) return
    const job = await api.retryFailed(activeJob.value.id)
    activeJob.value = job
    connectJobSse(job.id)
  }

  async function openJob(jobId: string) {
    workspaceError.value = null
    const job = await api.getJob(jobId)
    activeJob.value = job
    selectedResultId.value = job.results?.[0]?.id || null
    activeTab.value = 'workspace'
    builderOpen.value = false
    refMedia.value = null
    targetMedias.value = []
    if (job.status === 'queued' || job.status === 'running') {
      connectJobSse(job.id)
    } else {
      closeSse()
    }
  }

  if (!restoredOnce && typeof sessionStorage !== 'undefined') {
    restoredOnce = true
    const lastId = sessionStorage.getItem('vss_active_job_id')
    if (lastId && !activeJob.value) {
      openJob(lastId).catch(() => sessionStorage.removeItem('vss_active_job_id'))
    }
  }

  async function submitReview(resultId: string, status: ReviewStatus, note = '') {
    const updated = await api.updateReview(resultId, status, note)
    if (activeJob.value?.results) {
      const idx = activeJob.value.results.findIndex((r) => r.id === resultId)
      if (idx >= 0) {
        activeJob.value.results[idx] = { ...activeJob.value.results[idx], ...updated }
      }
    }
  }

  return {
    activeTab,
    jobMode,
    pipelineMode,
    resolution,
    matchThreshold,
    weights,
    refMedia,
    targetMedias,
    activeJob,
    selectedResultId,
    selectedResult,
    submitting,
    workspaceError,
    isRunning,
    canStart,
    pairCount,
    builderOpen,
    showBuilder,
    openBuilder,
    closeBuilder,
    setRefMedia,
    addTargetMedia,
    removeTargetMedia,
    clearInputs,
    startJob,
    cancelActiveJob,
    retryFailedItems,
    openJob,
    submitReview,
  }
}
