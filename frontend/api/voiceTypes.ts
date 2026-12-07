// Voice Analytics (/api/voice/*): types of the VIMS responses forwarded by backend/api/routes_voice.py.

export type FulfillmentStatus = 'FULFILLED' | 'NOT_FULFILLED' | 'UNKNOWN'
export type DataSource = 'real' | 'synthetic_demo' | null

export interface VoiceStore { store_id: string; name: string; city?: string | null; timezone?: string }

export interface VoiceStatus {
  available: boolean
  configured: boolean
  stores: VoiceStore[]
  default_store: string
  version?: string | null
  message: string | null
}

export interface VoiceJob {
  job_id: string
  stage: string
  status: 'pending' | 'running' | 'succeeded' | 'failed' | 'skipped' | 'cancelled'
  error?: string | null
  attempts?: number
  started_ts?: string | null
  finished_ts?: string | null
  created_ts?: string
  model_name?: string | null
}

export interface VoiceRecording {
  recording_id: string
  store_id: string
  camera_id: string | null
  start_ts: string | null
  duration_s: number | null
  original_filename?: string | null
  file_size_bytes?: number | null
  data_source?: DataSource
  status: 'registered' | 'processing' | 'processed' | 'partial' | 'failed'
  audio_deleted_ts: string | null
  created_ts: string
}

export interface VoiceRecordingDetail extends VoiceRecording {
  jobs: VoiceJob[]
  stage_summaries?: Record<string, Record<string, unknown>>
}

export interface VoiceUploadResult { recording: VoiceRecording; jobs: VoiceJob[]; duplicate: boolean }

export interface VoiceTurn {
  turn_id: string
  speaker: string
  role: 'customer' | 'shopkeeper' | 'unknown'
  role_confidence: number
  start_s: number
  end_s: number
  text: string | null
  language?: string | null
  asr_confidence?: number | null
  low_confidence?: boolean
  overlap?: boolean
  translation_en?: string | null
  diarization_status?: string
  is_context?: boolean
  is_request?: boolean
  is_reply?: boolean
}

export interface VoiceEvidence { turn_id: string; speaker: string; role: string; kind: string; cues: string[]; start_s: number; end_s: number }

export interface VoiceFulfillment {
  assessment_id: string
  status: FulfillmentStatus
  confidence: number
  reason_code: string
  reason: string
  product: string | null
  product_key: string | null
  customer_speaker: string | null
  evidence: VoiceEvidence[]
}

export interface VoiceExtraction {
  extraction_id?: string
  requested_text: string | null
  product_name: string | null
  brand: string | null
  variant: string | null
  pack_size: string | null
  quantity: number | null
  intent: string | null
  shopkeeper_response: string | null
  overall_confidence?: number | null
}

export interface VoiceConversation {
  conversation_id: string
  start_s: number
  end_s: number
  ambiguous: boolean
  inventory_related: boolean
  customer_speakers: string[]
  grouping_confidence: number
  turns: VoiceTurn[]
  extraction: VoiceExtraction | null
  result: { outcome: string; reason: string | null; stock_qty: number | null } | null
  fulfillment: VoiceFulfillment | null
}

export interface VoiceConversations {
  recording_id: string
  conversations: VoiceConversation[]
  turns: VoiceTurn[]
  diarization: { status?: string; backend?: string; speaker_count?: number; notes?: string[] } | null
  roles: Record<string, { role: string; confidence: number }> | null
}

export interface VoiceRequest {
  request_id: string
  recording_id: string
  camera_id: string | null
  data_source: DataSource
  event_ts: string
  local_date: string
  iso_week: string
  conversation_id: string
  customer_speaker: string | null
  product: string | null
  product_key: string | null
  sku_id: string | null
  brand: string | null
  product_name: string | null
  variant: string | null
  pack_size: string | null
  quantity: number | null
  intent: string | null
  customer_request: string | null
  shopkeeper_response: string | null
  fulfillment_status: FulfillmentStatus
  fulfillment_confidence: number
  fulfillment_reason_code: string
  fulfillment_reason: string
  stock_related: boolean
  inventory_outcome: string | null
  evidence_start_s: number | null
  evidence_end_s: number | null
  evidence: VoiceEvidence[]
}

export interface VoiceRequestsPage { total: number; page: number; page_size: number; items: VoiceRequest[]; notes: string[] }

export interface WeeklyCounts {
  requests: number
  fulfilled: number
  not_fulfilled: number
  unknown: number
  stock_unfulfilled: number
  estimated_customers: number
}

export interface WeeklyProduct extends WeeklyCounts {
  product_key: string
  product: string
  sku_id: string | null
  by_period: Record<string, number>
  unfulfilled_by_period: Record<string, number>
  peak_unfulfilled_week: string | null
  peak_unfulfilled_count: number
  high_unfulfilled_demand: boolean
}

export interface WeeklyReport {
  store_id: string
  timezone: string
  granularity: 'day' | 'week'
  from: string | null
  to: string | null
  periods: string[]
  totals: WeeklyCounts & { recordings: number; conversations: number }
  series: (WeeklyCounts & { period: string })[]
  products: WeeklyProduct[]
  high_demand: WeeklyProduct[]
  high_demand_threshold: number
  data_sources: string[]
  contains_synthetic_demo: boolean
  notes: string[]
}

export interface VoiceNotification {
  notification_id: string
  type: string
  severity: 'low' | 'medium' | 'high'
  title: string
  message: string
  status: 'new' | 'read' | 'acknowledged' | 'reviewed' | 'resolved' | 'dismissed'
  created_ts: string
  recording_id: string | null
  camera_id: string | null
  sku_id: string | null
  product?: string | null
  reviewer_note?: string | null
  details?: Record<string, unknown> | null
}

export interface VoiceNotificationsPage { items: VoiceNotification[]; total?: number }
export interface VoiceNotificationCounts { unread?: number; open?: number; [k: string]: unknown }
