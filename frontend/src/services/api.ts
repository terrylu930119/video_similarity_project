import axios from 'axios'
import type {
  AppSettings,
  ComparisonResult,
  JobMode,
  JobRecord,
  MediaItem,
  PipelineMode,
  ReviewStatus,
  SiteAuthStatus,
  SystemTelemetry,
} from '@/types/api'

const http = axios.create({
  baseURL: '/api',
  headers: { 'Content-Type': 'application/json' },
})

export const api = {
  // Media
  listMedia: (params?: { source_type?: string; q?: string; sort_by?: string; offset?: number }) =>
    http.get<{ items: MediaItem[] }>('/media', { params }).then((r) => r.data.items),

  uploadMedia: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return http
      .post<{ item: MediaItem }>('/media/upload', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      .then((r) => r.data.item)
  },

  importLocal: (payload: { paths?: string[]; directory?: string; recursive?: boolean }) =>
    http
      .post<{ imported: MediaItem[]; errors: { source: string; error: string }[] }>('/media/import-local', payload)
      .then((r) => r.data),

  importUrls: (urls: string[], probe_metadata = true) =>
    http
      .post<{ imported: MediaItem[]; errors: { source: string; error: string }[] }>('/media/import-urls', {
        urls,
        probe_metadata,
      })
      .then((r) => r.data),

  deleteMedia: (id: string) => http.delete(`/media/${id}`).then((r) => r.data),

  thumbnailUrl: (id: string) => `/api/media/${id}/thumbnail`,
  streamUrl: (id: string) => `/api/media/${id}/stream`,

  // Jobs
  createJob: (payload: {
    mode: JobMode
    pipeline_mode: PipelineMode
    ref_source?: string | null
    target_sources: string[]
    resolution?: string
    sample_fps?: number | null
    match_threshold?: number
    weights?: { visual: number; audio: number; text: number }
  }) => http.post<{ job: JobRecord }>('/jobs', payload).then((r) => r.data.job),

  listJobs: () => http.get<{ jobs: JobRecord[] }>('/jobs').then((r) => r.data.jobs),

  getJob: (id: string) => http.get<{ job: JobRecord }>(`/jobs/${id}`).then((r) => r.data.job),

  cancelJob: (id: string) => http.post<{ ok: boolean }>(`/jobs/${id}/cancel`).then((r) => r.data),

  retryFailed: (id: string) => http.post<{ job: JobRecord }>(`/jobs/${id}/retry-failed`).then((r) => r.data.job),

  exportJobUrl: (id: string, format: 'json' | 'csv') => `/api/jobs/${id}/export?format=${format}`,

  // Reviews
  updateReview: (resultId: string, review_status: ReviewStatus, review_note = '') =>
    http
      .patch<{ result: ComparisonResult }>(`/results/${resultId}/review`, {
        review_status,
        review_note,
      })
      .then((r) => r.data.result),

  // Settings & System
  getSettings: () => http.get<{ settings: AppSettings }>('/settings').then((r) => r.data.settings),

  patchSettings: (patch: Partial<AppSettings>) =>
    http.patch<{ settings: AppSettings }>('/settings', patch).then((r) => r.data.settings),

  getTelemetry: () => http.get<SystemTelemetry>('/system/telemetry').then((r) => r.data),

  clearCache: () => http.post<{ ok: boolean; removed_files: number }>('/system/cache/clear').then((r) => r.data),

  unloadModels: () => http.post<{ ok: boolean; telemetry: SystemTelemetry }>('/system/models/unload').then((r) => r.data),

  // Sources Auth
  getSourcesStatus: () => http.get<{ sources: SiteAuthStatus[] }>('/sources/status').then((r) => r.data.sources),

  saveSiteAuth: (site: string, payload: { auth_type: string; secret_value?: string; browser_name?: string }) =>
    http.post<{ status: SiteAuthStatus; warning?: string | null }>(`/sources/${site}/auth`, payload).then((r) => r.data),

  deleteSiteAuth: (site: string) => http.delete(`/sources/${site}/auth`).then((r) => r.data),

  testSiteSource: (site: string, url: string) =>
    http.post<{ ok: boolean; metadata?: Record<string, unknown>; error?: string }>(`/sources/${site}/test`, { url }).then((r) => r.data),
}
