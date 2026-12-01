import { api, qs } from './client'
import type {
  Alert, AlertDismissal, AlertStatus, DismissReason, Analytics, Annotation, Camera, ClassInfo, DatasetImage, DatasetStats, DatasetSummary,
  DetectionRow, Evaluation, EvaluationListItem, Experiment, ExperimentDetail, HardExample, Health,
  Capture, CctvTestResult, ImageDetectResult, ScheduleConfig, ScheduleStatus, Job, RtspConfig, LiveFrame, ModelInfo, SearchResult, Settings, SystemEvent, SystemHealth,
  TestLabResponse, VideoResult, Store, Identity, LitterEvent, LitterEventQuery, LitterAnalysis, LitterAnalytics, LitterAnalyticsQuery, ReviewStatus,
} from './types'
import type {
  DashboardReport, SampledAnalysisRow, SampledAutoUpload, SampledCreateBody, SampledDetectionRow, SampledHourlyRow, SampledJob,
  SampledMedia, SampledMonth, SampledOverview,
} from './sampledTypes'
import type { ResultChecksQuery, ResultChecksResponse } from './resultsTypes'

/** GET /api/detect/video/{job_id}/report - format table (JSON) | csv (importer columns) | csv_full (+ store, source). */
/** ``document`` = the 11-column store/day document download (backend/services/report_document.py; per_object is
 *  not used by it). */
export function videoDashboardReportPath(id: string, format: 'table' | 'csv' | 'csv_full' | 'document', perObject = false): string {
  return `/api/detect/video/${encodeURIComponent(id)}/report${qs({ format, per_object: perObject ? 'true' : undefined })}`
}

export type AlertQuery = {
  limit?: number; offset?: number; camera_id?: string; class?: string; severity?: string; status?: string
  min_confidence?: number; start?: string; end?: string
}

export const Api = {
  // bounded: a hung backend must read as offline, not as 'checking' forever
  health: () => api<Health>('/api/health', { signal: AbortSignal.timeout(8000) }),
  systemHealth: () => api<SystemHealth>('/api/system/health'),
  classes: () => api<{ classes: ClassInfo[] }>('/api/classes'),
  events: (limit = 100, camera_id?: string) => api<{ events: SystemEvent[] }>(`/api/events${qs({ limit, camera_id })}`),
  search: (q: string) => api<SearchResult>(`/api/search${qs({ q })}`),

  stores: () => api<{ stores: Store[] }>('/api/stores'),
  createStore: (body: { id: string; name: string }) => api<Store>('/api/stores', { method: 'POST', body }),
  updateStore: (id: string, body: { name: string }) => api<Store>(`/api/stores/${encodeURIComponent(id)}`, { method: 'PUT', body }),

  cameras: () => api<{ cameras: Camera[] }>('/api/cameras'),
  camera: (id: string) => api<Camera>(`/api/cameras/${encodeURIComponent(id)}`),
  createCamera: (body: Partial<Camera>) => api<Camera>('/api/cameras', { method: 'POST', body }),
  updateCamera: (id: string, body: Partial<Camera>) => api<Camera>(`/api/cameras/${encodeURIComponent(id)}`, { method: 'PUT', body }),
  deleteCamera: (id: string) => api<{ deleted: string }>(`/api/cameras/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  restartCamera: (id: string) => api<{ restarted: string; running: boolean }>(`/api/cameras/${encodeURIComponent(id)}/restart`, { method: 'POST' }),
  live: (id: string, since = 0, signal?: AbortSignal) => api<LiveFrame>(`/api/cameras/${encodeURIComponent(id)}/live${qs({ since })}`, { signal }),

  alerts: (q: AlertQuery = {}) => api<{ alerts: Alert[]; total: number }>(`/api/alerts${qs(q)}`),
  alert: (id: number) => api<Alert>(`/api/alerts/${id}`),
  updateAlert: (id: number, body: { status?: AlertStatus; notes?: string }) => api<Alert>(`/api/alerts/${id}`, { method: 'PATCH', body }),
  /** Pilot CCTV room decisions: Confirm, or Dismiss with a reason (logged with crop, full frame and time). */
  confirmAlert: (id: number, note?: string) => api<Alert>(`/api/alerts/${id}/confirm`, { method: 'POST', body: note ? { note } : {} }),
  dismissAlert: (id: number, reason: DismissReason, note?: string) => api<Alert>(`/api/alerts/${id}/dismiss`, { method: 'POST', body: { reason, ...(note ? { note } : {}) } }),
  dismissals: (limit = 100, offset = 0) => api<{ dismissals: AlertDismissal[]; total: number }>(`/api/alerts/dismissals${qs({ limit, offset })}`),
  alertTimeline: (id: number) => api<{ observations: { ts: string; frame_idx: number; video_time_sec: number | null; class: string; confidence: number; status: string }[]; note: string | null }>(`/api/alerts/${id}/timeline`),

  detections: (q: { limit?: number; offset?: number; camera_id?: string; status?: string; job_id?: string; start?: string; end?: string; class?: string; model_version?: string; min_confidence?: number }) =>
    api<{ detections: DetectionRow[]; count: number; total: number }>(`/api/detections${qs(q)}`),
  analytics: (q: { start?: string; end?: string; camera_id?: string; class?: string; model_version?: string }) => api<Analytics>(`/api/analytics${qs(q)}`),

  cctvDefaults: () => api<{ defaults: Partial<RtspConfig> & { has_password?: boolean }; path_template: string; template_note: string }>('/api/cctv/defaults'),
  cctvTest: (body: { camera_id: string; rtsp: RtspConfig; password?: string }) => api<CctvTestResult>('/api/cctv/test', { method: 'POST', body }),
  cctvSave: (id: string, body: Record<string, unknown>) => api<Camera>(`/api/cctv/${encodeURIComponent(id)}`, { method: 'PUT', body }),
  cctvConnect: (id: string) => api<Camera>(`/api/cctv/${encodeURIComponent(id)}/connect`, { method: 'POST' }),
  cctvStop: (id: string) => api<Camera>(`/api/cctv/${encodeURIComponent(id)}/stop`, { method: 'POST' }),
  schedule: (id: string) => api<ScheduleStatus>(`/api/schedule/${encodeURIComponent(id)}`),
  saveSchedule: (id: string, body: Partial<ScheduleConfig>) => api<ScheduleStatus>(`/api/schedule/${encodeURIComponent(id)}`, { method: 'PUT', body }),
  scheduleAction: (id: string, action: 'start' | 'pause' | 'resume' | 'stop' | 'capture-now') =>
    api<{ schedule: ScheduleStatus; capture?: Capture }>(`/api/schedule/${encodeURIComponent(id)}/${action}`, { method: 'POST' }),
  captures: (camera_id?: string, limit = 12) => api<{ captures: Capture[] }>(`/api/captures${qs({ camera_id, limit })}`),

  detectImage: (form: FormData) => api<ImageDetectResult>('/api/detect/image', { form }),
  /** Full-video tracking analysis (form: file, store_id, camera_id, recording_start, sample_interval_sec, tiling, ...). */
  detectVideo: (form: FormData) => api<{ job_id: string; status: string; status_url?: string; identity?: Identity }>('/api/detect/video', { form }),
  job: <R = VideoResult>(id: string) => api<Job<R>>(`/api/jobs/${id}`),
  jobs: (limit = 50) => api<{ jobs: Job[] }>(`/api/jobs${qs({ limit })}`),

  models: () => api<{ models: ModelInfo[]; active: string | null }>('/api/models'),
  registerModel: (body: { experiment_id: string; version: string; name?: string; notes?: string }) => api<{ version: string }>('/api/models/register', { method: 'POST', body }),
  activateModel: (version: string) => api<{ active: string }>('/api/models/activate', { method: 'POST', body: { version } }),

  settings: () => api<{ settings: Settings; defaults: Settings; overrides: Partial<Settings> }>('/api/settings'),
  saveSettings: (patch: Record<string, unknown>) => api<{ settings: Settings }>('/api/settings', { method: 'PUT', body: patch }),

  datasets: () => api<{ datasets: DatasetSummary[] }>('/api/datasets'),
  dataset: (name: string) => api<DatasetStats>(`/api/datasets/${encodeURIComponent(name)}`),
  datasetImages: (name: string, q: { split?: string; class?: string; size?: string; status?: string; offset?: number; limit?: number }) =>
    api<{ total: number; items: DatasetImage[] }>(`/api/datasets/${encodeURIComponent(name)}/images${qs(q)}`),
  annotation: (name: string, id: string) => api<Annotation>(`/api/datasets/${encodeURIComponent(name)}/annotation${qs({ id })}`),
  saveAnnotation: (name: string, id: string, boxes: { cls: number; cx: number; cy: number; w: number; h: number }[]) =>
    api<{ image: string; objects: number }>(`/api/datasets/${encodeURIComponent(name)}/annotation`, { method: 'PUT', body: { id, boxes } }),
  createDatasetVersion: (name: string, newName: string) => api<DatasetSummary>(`/api/datasets/${encodeURIComponent(name)}/versions`, { method: 'POST', body: { name: newName } }),

  experiments: () => api<{ experiments: Experiment[] }>('/api/experiments'),
  experiment: (id: string) => api<ExperimentDetail>(`/api/experiments/${encodeURIComponent(id)}`),

  startEvaluation: (body: { model_version?: string; dataset: string; split: string; compare_tiling: boolean; operating_threshold?: number }) =>
    api<{ job_id: string }>('/api/evaluations', { method: 'POST', body }),
  evaluations: () => api<{ evaluations: EvaluationListItem[] }>('/api/evaluations'),
  evaluation: (id: string) => api<Evaluation>(`/api/evaluations/${id}`),

  testlabRun: (body: { dataset: string; image: string; versions: string[]; confidence: number; iou?: number; image_size?: number; tiling: string }) =>
    api<TestLabResponse>('/api/testlab/run', { method: 'POST', body }),
  testlabUpload: (form: FormData) => api<TestLabResponse>('/api/testlab/upload', { form }),

  addReview: (body: { dataset: string; image: string; model_version: string; verdict: string; cls?: string; confidence?: number; bbox: number[] }) =>
    api<{ id: number }>('/api/testlab/reviews', { method: 'POST', body }),

  // four-screenshot video analysis
  sampledUpload: (form: FormData) => api<SampledMedia>('/api/sampled/media', { form }),
  /** Zero-click: upload + automatic analysis in one request (the server returns the job it created). */
  sampledAutoUpload: (file: File, defaults: { camera_id?: string; store_id?: string; recording_start?: string }) => {
    const form = new FormData()
    form.append('file', file)
    form.append('auto_analyze', 'true')
    if (defaults.camera_id) form.append('camera_id', defaults.camera_id)
    if (defaults.store_id) form.append('store_id', defaults.store_id)
    if (defaults.recording_start) form.append('recording_start', defaults.recording_start)
    return api<SampledAutoUpload>('/api/sampled/media', { form })
  },
  /** Image Analysis: one image + its capture date -> a one-screenshot job (same job view / polling as a video). */
  imageAnalyze: (file: File, fields: { capture_date: string; camera_id?: string; store_id?: string }) => {
    const form = new FormData()
    form.append('file', file)
    form.append('capture_date', fields.capture_date)
    if (fields.camera_id) form.append('camera_id', fields.camera_id)
    if (fields.store_id) form.append('store_id', fields.store_id)
    return api<SampledAutoUpload>('/api/images', { form })
  },
  sampledMedia: (id: string) => api<SampledMedia>(`/api/sampled/media/${encodeURIComponent(id)}`),
  sampledCreate: (body: SampledCreateBody) => api<{ job_id: string; reused: boolean; state: string }>('/api/sampled/jobs', { method: 'POST', body }),
  sampledJob: (id: string) => api<SampledJob>(`/api/sampled/jobs/${encodeURIComponent(id)}`),
  // dashboard import rows of a finished four-screenshot job: the table (JSON) and the two CSV downloads
  videoDashboardReport: (id: string, perObject = false) =>
    api<DashboardReport>(videoDashboardReportPath(id, 'table', perObject)),
  sampledCancel: (id: string) => api<{ job_id: string; state: string }>(`/api/sampled/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
  sampledOverview: () => api<SampledOverview>('/api/sampled/reports/overview'),
  sampledMonth: (month: string, by: 'completion' | 'recording') => api<SampledMonth>(`/api/sampled/reports/months/${month}${qs({ by })}`),
  sampledHistory: (q: { store?: string; camera?: string; start?: string; end?: string; state?: string; q?: string; limit?: number; offset?: number }) =>
    api<{ total: number; stores: string[]; cameras: string[]; analyses: SampledAnalysisRow[] }>(`/api/sampled/reports/history${qs(q)}`),
  sampledDetections: (q: { store?: string; camera?: string; class?: string; start?: string; end?: string; limit?: number; offset?: number }) =>
    api<{ total: number; classes: string[]; detections: SampledDetectionRow[] }>(`/api/sampled/reports/detections${qs(q)}`),
  sampledHourly: (q: { store?: string; camera?: string; date?: string }) =>
    api<{ available: boolean; basis: string; rows: SampledHourlyRow[]; excluded_analyses: number; note: string }>(`/api/sampled/reports/hourly${qs(q)}`),

  // litter events and analytics
  litterEvents: (q: LitterEventQuery = {}) => api<{ events: LitterEvent[]; total: number }>(`/api/litter/events${qs(q)}`),
  reviewLitterEvent: (eventId: string, body: { review_status: ReviewStatus; note?: string }) =>
    api<LitterEvent>(`/api/litter/events/${encodeURIComponent(eventId)}`, { method: 'PATCH', body }),
  litterAnalyses: (limit = 20) => api<{ analyses: LitterAnalysis[] }>(`/api/litter/analyses${qs({ limit })}`),
  litterAnalytics: (q: LitterAnalyticsQuery = {}) => api<LitterAnalytics>(`/api/litter/analytics${qs(q)}`),

  // Results view: one row per camera check with the importer CSV fields
  resultChecks: (q: ResultChecksQuery = {}) => api<ResultChecksResponse>(`/api/results/checks${qs(q)}`),

  hardExamples: (q: { kind?: string; status?: string; offset?: number; limit?: number }) =>
    api<{ items: HardExample[]; total: number; counts: { kind: string; review_status: string; n: number }[] }>(`/api/hard-examples${qs(q)}`),
  updateHardExample: (id: number, review_status: string) => api<HardExample>(`/api/hard-examples/${id}`, { method: 'PATCH', body: { review_status } }),
}
