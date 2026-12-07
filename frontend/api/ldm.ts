// S3 litter service (backend/service/app.py): dashboard, alerts, results, camera pavement calibration.
// Every number comes from validated final results only; a screenshot is LITTER_DETECTED or NO_LITTER_DETECTED, and
// one that could not be analysed is an ERROR (operational problem, never counted as clean).
import { api, qs } from './client'

export type Outcome = 'LITTER_DETECTED' | 'NO_LITTER_DETECTED' | 'ERROR'

export const REPORT_COLUMNS = ['store_id', 'camera_id', 'timestamp', 'litter_class', 'confidence_score', 'detection_status'] as const

export interface Filters { store?: string; camera?: string; date_from?: string; date_to?: string }
export interface FilterOptions { stores: string[]; cameras: string[]; classes: string[] }

export interface LitterObject { litter_class: string; confidence_score: number }

export interface AlertItem {
  id: string
  analysis_id: string
  idx: number
  store_id: string
  camera_id: string
  /** recording / capture time (ISO, +05:30); a date only (YYYY-MM-DD) when no recording time is known */
  timestamp: string
  source_file: string
  litter_count: number
  objects: LitterObject[]
  image_url: string
}

export interface GroupStats {
  analyses: number; litter_analyses: number; clean_analyses: number; error_analyses: number; litter_objects: number
  store_id?: string; camera_id?: string
}
export interface TrendRow { period: string; analyses: number; litter_analyses: number; clean_analyses: number; litter_objects: number }

export interface Dashboard {
  total_analyses: number
  litter_analyses: number
  clean_analyses: number
  error_analyses: number
  screenshots: { total: number; litter: number; clean: number; error: number }
  validated_litter_objects: number
  clean_percentage: number | null
  litter_frequency: number | null
  class_distribution: { litter_class: string; count: number }[]
  by_store: GroupStats[]
  by_camera: GroupStats[]
  daily: TrendRow[]
  weekly: TrendRow[]
  recent_alerts: AlertItem[]
  options: FilterOptions
}

export interface CheckRow {
  job_id: string
  idx: number
  image_url: string
  original_url: string
  timestamp: string
  store_id: string
  store_key: string
  camera_id: string
  image_name: string
  source_file: string
  detection_status: Outcome
  litter_count: number
  objects: LitterObject[]
  litter_class: string
  confidence_score: string
  error: string | null
}

export interface ChecksResponse {
  rows: CheckRow[]
  total: number
  summary: { total: number; LITTER_DETECTED: number; NO_LITTER_DETECTED: number; ERROR: number; litter_objects: number }
  options: FilterOptions
}

export interface Polygon { points: [number, number][]; holes: [number, number][][] }

export interface CameraRoi {
  camera_id: string
  source: string | null
  polygons: Polygon[]
  frame_size: [number, number] | null
  calibrated: boolean
  calibrated_by: string | null
  note: string | null
  created_at: string | null
  updated_at: string | null
  reference: { job_id: string; idx: number } | null
}

export const LdmApi = {
  dashboard: (f: Filters = {}) => api<Dashboard>(`/api/dashboard${qs({ ...f })}`),
  alerts: (f: Filters & { limit?: number; offset?: number } = {}) =>
    api<{ alerts: AlertItem[]; total: number; options: FilterOptions }>(`/api/alerts${qs({ ...f })}`),
  checks: (q: Filters & { status?: string; litter_class?: string; job_id?: string; limit?: number; offset?: number } = {}) =>
    api<ChecksResponse>(`/api/results/checks${qs({ ...q })}`),
  /** the six-column CSV report of every stored analysis (filters as the Results page) */
  reportCsvPath: (f: Filters = {}) => `/api/results/document.csv${qs({ ...f })}`,
  /** the six-column CSV report of one analysis */
  analysisReportPath: (jobId: string) => `/api/detect/video/${encodeURIComponent(jobId)}/report?format=csv`,
  cameras: () => api<{ cameras: CameraRoi[] }>('/api/cameras'),
  calibrate: (cameraId: string, body: { polygons: Polygon[]; job_id: string; idx: number; note?: string }) =>
    api<CameraRoi>(`/api/cameras/${encodeURIComponent(cameraId)}/roi`, { method: 'PUT', body }),
  deleteCalibration: (cameraId: string) =>
    api<{ camera_id: string; deleted: boolean }>(`/api/cameras/${encodeURIComponent(cameraId)}/roi`, { method: 'DELETE' }),
}

/** Outcome label, tone and hint: the only two statuses plus the separate operational error. */
export const OUTCOME_INFO: Record<Outcome, { label: string; tone: 'crit' | 'ok' | 'warn'; hint: string }> = {
  LITTER_DETECTED: { label: 'LITTER DETECTED', tone: 'crit', hint: 'Validated litter on the monitored pavement.' },
  NO_LITTER_DETECTED: { label: 'NO LITTER DETECTED — CLEAN', tone: 'ok', hint: 'The monitored pavement was analysed and no litter was validated.' },
  ERROR: { label: 'NOT ANALYSED', tone: 'warn', hint: 'Operational error (corrupted picture or no monitored pavement): not analysed, never counted as clean.' },
}

export function outcomeInfo(o: string | null | undefined) {
  return OUTCOME_INFO[(o ?? '') as Outcome] ?? OUTCOME_INFO.ERROR
}
