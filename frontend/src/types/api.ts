export type NavTab = 'workspace' | 'library' | 'history' | 'settings'
export type ThemeMode = 'dark' | 'light' | 'system'
export type JobMode = 'one_to_many' | 'all_pairs'
export type PipelineMode = 'multimodal' | string
export type ModalityStatus = 'matched' | 'not_matched' | 'semantic_only' | 'unavailable' | 'insufficient_data' | 'error'
export type ReviewStatus = 'unreviewed' | 'confirmed' | 'false_positive' | 'flagged'
export type MatchType =
  | 'exact_duplicate'
  | 'near_duplicate'
  | 'clip_match'
  | 'partial_overlap'
  | 'audio_match_only'
  | 'visual_match_only'
  | 'text_match_only'
  | 'different'

export interface ModalityResult {
  status: ModalityStatus
  available: boolean
  score: number | null
  confidence: number
  relation?: string
  semantic_score?: number
  lexical_score?: number
  coverage_ref: number
  coverage_target: number
  matched_segments: MatchedSegment[]
  detail: string
}

export interface MediaItem {
  id: string
  source_type: 'local' | 'youtube' | 'bilibili' | 'generic'
  source_uri: string
  canonical_id?: string
  title: string
  duration: number
  width: number
  height: number
  fps: number
  file_path?: string | null
  thumbnail_path?: string | null
  status: string
  metadata: Record<string, unknown>
  created_at: number
  updated_at: number
}

export interface MatchedSegment {
  ref_start: number
  ref_end: number
  target_start: number
  target_end: number
  duration: number
  confidence: number
  speed_ratio: number
}

export interface ComparisonResult {
  id: string
  job_id: string
  ref_media_id: string
  target_media_id: string
  ref_title?: string
  ref_source_type?: string
  ref_source_uri?: string
  ref_duration?: number
  target_title?: string
  target_source_type?: string
  target_source_uri?: string
  target_duration?: number
  overall_score: number
  visual_score: number
  audio_score: number
  text_score: number
  match_type: MatchType
  coverage_ref: number
  coverage_target: number
  speed_ratio: number
  lag_seconds: number
  text_meaningful: boolean
  text_status: string
  audio_available: boolean
  weights_used: Record<string, number>
  matched_segments: MatchedSegment[]
  ref_transcript: string
  target_transcript: string
  modalities?: Record<'visual' | 'audio' | 'text', ModalityResult>
  review_status: ReviewStatus
  review_note: string
  reviewed_at?: number | null
}

export interface JobItem {
  id: string
  job_id: string
  media_id: string
  role: 'ref' | 'target'
  status: 'queued' | 'running' | 'completed' | 'failed' | 'canceled'
  phase: string
  percent: number
  message: string
  error_code?: string | null
  error_detail?: string | null
  logs: string[]
  title?: string
  source_type?: string
  source_uri?: string
  duration?: number
}

export interface JobRecord {
  id: string
  mode: JobMode
  pipeline_mode: PipelineMode
  status: 'queued' | 'running' | 'completed' | 'partial' | 'failed' | 'canceled'
  ref_media_id?: string | null
  ref_title?: string | null
  config: Record<string, unknown>
  total_pairs: number
  completed_pairs: number
  failed_items: number
  match_count?: number
  result_count?: number
  started_at?: number | null
  finished_at?: number | null
  created_at: number
  items?: JobItem[]
  results?: ComparisonResult[]
}

export interface SystemTelemetry {
  gpu_available: boolean
  gpu_name: string | null
  vram_allocated_mb: number
  vram_reserved_mb: number
  vram_total_mb: number
  ram_process_mb: number
  ram_system_pct: number
  cpu_pct: number
  loaded_models: string[]
  cache_size_mb: number
}

export interface SiteAuthStatus {
  site: string
  configured: boolean
  auth_type: string
  status: 'cookie_free_ready' | 'valid' | 'expiring_soon' | 'expired' | 'auth_failed' | 'not_configured'
  days_remaining?: number | null
  browser_name?: string | null
  last_error?: string | null
  notes?: string
}

export interface AppSettings {
  pipeline_mode: PipelineMode
  resolution: string
  match_threshold: number
  weights: { visual: number; audio: number; text: number }
  whisper_model: string
  sample_fps: number | null
}

/** Playhead positions of the dual video studio (seconds). */
export interface StudioTimes {
  ref: number
  tgt: number
}
