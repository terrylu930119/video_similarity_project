import type { JobMode, MatchType, PipelineMode, ReviewStatus } from '@/types/api'

export function formatDuration(sec?: number | null): string {
  if (!sec || sec <= 0) return '0:00'
  const s = Math.round(sec)
  const m = Math.floor(s / 60)
  const rem = s % 60
  const h = Math.floor(m / 60)
  if (h > 0) return `${h}:${String(m % 60).padStart(2, '0')}:${String(rem).padStart(2, '0')}`
  return `${m}:${String(rem).padStart(2, '0')}`
}

export function formatTimeSec(sec: number): string {
  const s = Math.max(0, sec)
  const m = Math.floor(s / 60)
  const rem = (s % 60).toFixed(1).padStart(4, '0')
  return `${m}:${rem}`
}

/** Tabular timecode: `00:06.0`, or `1:02:03.4` past an hour. */
export function formatTimecode(sec?: number | null): string {
  const s = Math.max(0, Number.isFinite(sec as number) ? (sec as number) : 0)
  const tenths = Math.floor(s * 10 + 1e-6)
  const totalSec = Math.floor(tenths / 10)
  const d = tenths % 10
  const h = Math.floor(totalSec / 3600)
  const m = Math.floor((totalSec % 3600) / 60)
  const r = totalSec % 60
  const mmss = `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}.${d}`
  return h > 0 ? `${h}:${mmss}` : mmss
}

export function matchTypeLabel(mt: MatchType): string {
  const map: Record<MatchType, string> = {
    exact_duplicate: '高度重複',
    near_duplicate: '高度相似',
    clip_match: '片段擷取',
    partial_overlap: '部分重合',
    audio_match_only: '僅音訊重合',
    visual_match_only: '僅畫面重合',
    text_match_only: '僅文本重合',
    different: '無關內容',
  }
  return map[mt] || mt
}

export function matchTypeClass(mt: MatchType): string {
  if (mt === 'exact_duplicate' || mt === 'near_duplicate') return 'pill-danger'
  if (mt === 'clip_match' || mt === 'partial_overlap' || mt === 'audio_match_only' || mt === 'visual_match_only' || mt === 'text_match_only') {
    return 'pill-warning'
  }
  return 'pill-neutral'
}

export function modalityStatusLabel(status?: string | null, detail?: string | null): string {
  if (status === 'matched') return '已符合'
  if (status === 'semantic_only') return '僅語意相似'
  if (status === 'not_matched') return '未重合'
  if (status === 'unavailable') return detail || '無此模態'
  if (status === 'insufficient_data') return detail || '資料不足'
  if (status === 'error') return detail || '分析失敗'
  return detail || '未匹配'
}

export function textRelationLabel(rel?: string | null): string {
  if (rel === 'verbatim_overlap') return '逐字重合'
  if (rel === 'cross_lingual_match') return '跨語言重合'
  if (rel === 'semantic_similar') return '語意相似（非重合）'
  if (rel === 'unrelated') return '無關內容'
  if (rel === 'unavailable') return '無文本資料'
  return '—'
}

export function reviewStatusLabel(rs: ReviewStatus): string {
  const map: Record<ReviewStatus, string> = {
    unreviewed: '待審核',
    confirmed: '已確認重複',
    false_positive: '已標記誤判',
    flagged: '待追蹤',
  }
  return map[rs] || rs
}

export function reviewStatusClass(rs: ReviewStatus): string {
  if (rs === 'confirmed') return 'pill-danger'
  if (rs === 'false_positive') return 'pill-success'
  if (rs === 'flagged') return 'pill-warning'
  return 'pill-neutral'
}

export function sourceTypeLabel(st?: string): string {
  if (st === 'youtube') return 'YouTube'
  if (st === 'bilibili') return 'Bilibili'
  if (st === 'local') return '本機'
  return '網址'
}

/* ---------- Job / item status (fully localized) ---------- */

const JOB_STATUS_LABELS: Record<string, string> = {
  queued: '排隊中',
  running: '分析中',
  completed: '已完成',
  partial: '部分完成',
  failed: '失敗',
  canceled: '已取消',
  cancelled: '已取消',
}

export function jobStatusLabel(st?: string | null): string {
  if (!st) return '—'
  return JOB_STATUS_LABELS[st] || st
}

export function jobStatusClass(st?: string | null): string {
  if (st === 'completed') return 'pill-success'
  if (st === 'partial') return 'pill-warning'
  if (st === 'failed') return 'pill-danger'
  if (st === 'running') return 'pill-info'
  return 'pill-neutral'
}

export function isJobActive(st?: string | null): boolean {
  return st === 'queued' || st === 'running'
}

const ITEM_STATUS_LABELS: Record<string, string> = {
  queued: '排隊中',
  running: '處理中',
  completed: '已完成',
  failed: '失敗',
  canceled: '已取消',
  cancelled: '已取消',
}

export function itemStatusLabel(st?: string | null): string {
  if (!st) return '—'
  return ITEM_STATUS_LABELS[st] || st
}

const PHASE_LABELS: Record<string, string> = {
  queued: '等待中',
  download: '下載中',
  downloading: '下載中',
  probe: '解析中',
  decode: '解碼影格',
  frames: '擷取影格',
  visual: '視覺特徵',
  audio: '音訊指紋',
  text: '語音轉錄',
  asr: '語音轉錄',
  transcribe: '語音轉錄',
  compare: '比對中',
  align: '時間對齊',
  done: '完成',
  completed: '完成',
  error: '錯誤',
}

export function phaseLabel(phase?: string | null): string {
  if (!phase) return ''
  return PHASE_LABELS[phase.toLowerCase()] || phase
}

const TEXT_STATUS_LABELS: Record<string, string> = {
  ok: '已比對',
  compared: '已比對',
  skipped: '已略過',
  no_speech: '無語音內容',
  empty: '無語音內容',
  not_meaningful: '文本不足',
  unavailable: '無法取得',
  error: '轉錄失敗',
}

export function textStatusLabel(st?: string | null): string {
  if (!st) return '—'
  return TEXT_STATUS_LABELS[st] || st
}

const MEDIA_STATUS_LABELS: Record<string, string> = {
  ready: '就緒',
  pending: '待處理',
  queued: '排隊中',
  downloading: '下載中',
  probed: '已解析',
  indexed: '已索引',
  remote: '遠端來源',
  error: '錯誤',
  failed: '失敗',
}

export function mediaStatusLabel(st?: string | null): string {
  if (!st) return '—'
  return MEDIA_STATUS_LABELS[st] || st
}

export function pipelineLabel(_p?: PipelineMode | string | null): string {
  return '完整多模態'
}

export function jobModeLabel(m?: JobMode | string | null): string {
  return m === 'all_pairs' ? '批次 N×N' : '1 對多'
}

export function percent(v: number, digits = 0): string {
  return `${(v * 100).toFixed(digits)}%`
}

const ERROR_CODE_LABELS: Record<string, string> = {
  access_denied: '存取受拒 (403)',
  format_unavailable: '格式不可用',
  auth_required: '需要登入授權',
  session_expired: '登入已過期',
  rate_limited: '請求過於頻繁 (429)',
  geo_blocked: '地區限制',
  network_error: '網路連線異常',
  unavailable: '影片無法取得',
  interrupted_restart: '重啟中斷',
  missing_media: '遺失媒體資料',
  processing_error: '處理錯誤',
}

export function errorCodeLabel(code?: string | null): string {
  if (!code) return ''
  return ERROR_CODE_LABELS[code] || code
}
