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

const savedTab = (
  typeof sessionStorage !== 'undefined' ? sessionStorage.getItem('vss_active_tab') : null
) as NavTab | null
const activeTab = ref<NavTab>(
  savedTab && ['workspace', 'library', 'history', 'settings'].includes(savedTab) ? savedTab : 'workspace'
)
watch(activeTab, (v) => {
  if (typeof sessionStorage !== 'undefined') sessionStorage.setItem('vss_active_tab', v)
})
const jobMode = ref<JobMode>('one_to_many')
const pipelineMode = ref<PipelineMode>('multimodal')
const resolution = ref('480p')
const matchThreshold = ref(60)
const weights = ref({ visual: 0.45, audio: 0.3, text: 0.25 })

const sampleFps = ref<number | null>(null)
const reconnecting = ref(false)
const validWeights = computed(() => Object.values(weights.value).every((w) => w > 0 && w <= 1))
const refMedia = ref<MediaItem | null>(null)
const targetMedias = ref<MediaItem[]>([])
const activeJob = ref<JobRecord | null>(null)
const selectedResultId = ref<string | null>(null)
const submitting = ref(false)
const workspaceError = ref<string | null>(null)
/** Comparison Builder visibility (always shown when there is no active job). */
const builderOpen = ref(false)
const resultView = ref<'list' | 'inspect' | null>(null)
watch(() => activeJob.value?.id, () => { resultView.value = null }, { flush: 'sync' })

function stubFromItem(it: JobItem): MediaItem {
  return {
    id: it.media_id,
    source_type: (it.source_type as MediaItem['source_type']) || 'local',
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

function applyConfig(config: Record<string, unknown>) {
  if (typeof config.resolution === 'string') resolution.value = config.resolution
  if (typeof config.match_threshold === 'number') matchThreshold.value = config.match_threshold
  if (config.sample_fps === null || typeof config.sample_fps === 'number') sampleFps.value = config.sample_fps
  if (config.weights) weights.value = { ...(config.weights as typeof weights.value) }
}

function closeSse() {
  reconnecting.value = false
  if (sse) {
    sse.close()
    sse = null
  }
}

function connectJobSse(jobId: string) {
  closeSse()
  const stream = (sse = new EventSource(`/api/jobs/${jobId}/events`))
  stream.onopen = () => {
    if (stream === sse) reconnecting.value = false
  }
  stream.onmessage = async (evt) => {
    if (stream !== sse) return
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
      selectedResultId.value ??= data.job.results?.[0]?.id ?? null
      if (!['queued', 'running'].includes(data.job.status)) closeSse()
      return
    }

    if (data.type === 'item_progress' && activeJob.value.items) {
      const it = activeJob.value.items.find((x) => x.id === data.item_id)
      if (it) {
        it.phase = data.phase
        it.percent = Math.max(it.percent || 0, Math.min(100, data.percent))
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
      const job = activeJob.value
      const rows = (job.results ??= [])
      const row = data.result as ComparisonResult
      if (data.completed_pairs <= job.completed_pairs) return
      // SSE carries the new row. Join titles locally and reconcile once at completion.
      for (const side of ['ref', 'target'] as const) {
        const item = job.items?.find((it) => it.media_id === row[`${side}_media_id`])
        row[`${side}_title`] = item?.title
        row[`${side}_duration`] = item?.duration
        row[`${side}_source_type`] = item?.source_type
      }
      job.completed_pairs = data.completed_pairs
      rows.push(row)
      selectedResultId.value ??= row.id
    } else if (data.type === 'job_status') {
      if (['queued', 'running'].includes(data.status)) {
        activeJob.value.status = data.status
        return
      }
      try {
        const job = await api.getJob(jobId)
        if (stream !== sse) return
        activeJob.value = job
        selectedResultId.value ??= job.results?.[0]?.id ?? null
        closeSse()
      } catch {
        if (stream === sse) connectJobSse(jobId)
      }
    }
  }
  stream.onerror = () => {
    if (stream === sse) reconnecting.value = true
  }
}

let navigation = 0
export function useWorkspace() {
  const isRunning = computed(() => activeJob.value?.status === 'queued' || activeJob.value?.status === 'running')

  const canStart = computed(() => {
    if (!validWeights.value || submitting.value || isRunning.value) return false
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
    applyConfig(job.config)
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
    } else if (activeJob.value) {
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
    const nav = ++navigation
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
        sample_fps: sampleFps.value,
        match_threshold: matchThreshold.value,
        weights: weights.value,
      })
      if (nav !== navigation) return
      activeJob.value = job
      clearInputs()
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
    const id = activeJob.value.id
    try {
      await api.cancelJob(id)
      const job = await api.getJob(id)
      if (activeJob.value?.id !== id) return
      activeJob.value = job
      closeSse()
    } catch {
      workspaceError.value = '無法確認取消狀態，請重新開啟任務。'
    }
  }

  async function retryFailedItems() {
    if (!activeJob.value || submitting.value) return
    submitting.value = true
    workspaceError.value = null
    const id = activeJob.value.id
    try {
      const job = await api.retryFailed(id)
      if (id !== activeJob.value?.id) return
      activeJob.value = job
      connectJobSse(job.id)
    } catch (e: any) {
      workspaceError.value = e?.response?.data?.detail || '重試失敗，請稍後再試。'
    } finally {
      submitting.value = false
    }
  }

  async function openJob(jobId: string, restore = false) {
    workspaceError.value = null
    const nav = ++navigation
    const job = await api.getJob(jobId)
    if (nav !== navigation) return
    activeJob.value = job
    selectedResultId.value = job.results?.[0]?.id || null
    if (!restore) {
      activeTab.value = 'workspace'
      builderOpen.value = false
    }
    if (job.status === 'queued' || job.status === 'running') {
      connectJobSse(job.id)
    } else {
      closeSse()
    }
  }

  if (!restoredOnce && typeof sessionStorage !== 'undefined') {
    restoredOnce = true
    api
      .getSettings()
      .then((st) => {
        if (!builderOpen.value) applyConfig({ ...st })
      })
      .catch(() => {
        workspaceError.value = '無法讀取設定，暫用預設值。'
      })
    const lastId = sessionStorage.getItem('vss_active_job_id')
    if (lastId && !activeJob.value && !history.state?.studio?.job) {
      openJob(lastId, true).catch(() => sessionStorage.removeItem('vss_active_job_id'))
    }
  }

  async function submitReview(resultId: string, status: ReviewStatus, note = '') {
    const updated = await api.updateReview(resultId, status, note).catch(() => {
      workspaceError.value = '審核尚未儲存，請重試。'
      return null
    })
    if (!updated) return
    workspaceError.value = null
    if (activeJob.value?.results) {
      const idx = activeJob.value.results.findIndex((r) => r.id === resultId)
      if (idx >= 0) {
        activeJob.value.results[idx] = { ...activeJob.value.results[idx], ...updated }
      }
    }
  }

  return {
    reconnecting,
    validWeights,
    sampleFps,
    applyConfig,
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
    resultView,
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
