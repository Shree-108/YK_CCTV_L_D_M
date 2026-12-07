// Voice Analytics endpoints (/api/voice/*, backend/api/routes_voice.py). Kept apart from the litter endpoints.
import { api, qs } from './client'
import type {
  FulfillmentStatus, VoiceConversations, VoiceNotificationCounts, VoiceNotificationsPage, VoiceRecording,
  VoiceRecordingDetail, VoiceRequestsPage, VoiceStatus, VoiceUploadResult, WeeklyReport,
} from './voiceTypes'

const enc = encodeURIComponent

export interface RequestFilters {
  from?: string; to?: string; status?: FulfillmentStatus | ''; camera_id?: string; product_key?: string
  recording_id?: string; page?: number; page_size?: number
}

export const VoiceApi = {
  status: () => api<VoiceStatus>('/api/voice/status', { signal: AbortSignal.timeout(10000) }),

  upload: (form: FormData) => api<VoiceUploadResult>('/api/voice/recordings', { form }),
  recordings: (store: string) => api<VoiceRecording[]>(`/api/voice/stores/${enc(store)}/recordings`),
  recording: (id: string) => api<VoiceRecordingDetail>(`/api/voice/recordings/${enc(id)}`),
  conversations: (id: string) => api<VoiceConversations>(`/api/voice/recordings/${enc(id)}/conversations`),
  retry: (id: string) => api<unknown>(`/api/voice/recordings/${enc(id)}/process`, { method: 'POST', body: {} }),
  cancel: (id: string) => api<unknown>(`/api/voice/recordings/${enc(id)}/cancel`, { method: 'POST' }),
  audioPath: (id: string, start: number, end: number) =>
    `/api/voice/recordings/${enc(id)}/audio${qs({ start: Math.max(0, start).toFixed(2), end: end.toFixed(2) })}`,

  requests: (store: string, f: RequestFilters) =>
    api<VoiceRequestsPage>(`/api/voice/stores/${enc(store)}/requests${qs({ ...f })}`),
  requestsExportPath: (store: string, f: RequestFilters) =>
    `/api/voice/stores/${enc(store)}/requests/export${qs({ ...f, page: undefined, page_size: undefined })}`,
  weekly: (store: string, f: { from?: string; to?: string; granularity: 'day' | 'week'; camera_id?: string }) =>
    api<WeeklyReport>(`/api/voice/stores/${enc(store)}/analytics/weekly${qs(f)}`),

  notifications: (store: string, f: { status?: string; type?: string; limit?: number; offset?: number }) =>
    api<VoiceNotificationsPage>(`/api/voice/stores/${enc(store)}/notifications${qs(f)}`),
  notificationCounts: (store: string) => api<VoiceNotificationCounts>(`/api/voice/stores/${enc(store)}/notifications/counts`),
  setNotificationStatus: (id: string, status: string, note?: string) =>
    api<unknown>(`/api/voice/notifications/${enc(id)}`, { method: 'PATCH', body: { status, note } }),
}
