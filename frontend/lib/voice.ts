/**
 * Voice Analytics display rules. Pure functions (no React, no fetch), unit-tested in frontend/tests/voice.test.mjs.
 */

type Tone = 'ok' | 'warn' | 'crit' | 'info' | 'exp' | 'neutral'

export const FULFILLMENT: Record<string, { label: string; tone: Tone; hint: string }> = {
  FULFILLED: { label: 'Fulfilled', tone: 'ok', hint: 'Available and a purchase was heard (payment, acceptance or price for a "give me" request)' },
  NOT_FULFILLED: { label: 'Not fulfilled', tone: 'crit', hint: 'The shopkeeper said it is not available (now)' },
  UNKNOWN: { label: 'Unknown', tone: 'neutral', hint: 'Not enough evidence; "available" alone is never counted as a sale' },
}

export function fulfillmentInfo(status: string | null | undefined) {
  return FULFILLMENT[status ?? ''] ?? { label: status ? status.replace(/_/g, ' ').toLowerCase() : '—', tone: 'neutral' as Tone, hint: '' }
}

const REASONS: Record<string, string> = {
  purchase_confirmed: 'purchase heard',
  unavailable_confirmed: 'said not available',
  available_later: 'available later',
  alternative_offered: 'alternative offered',
  availability_only: 'available, no purchase heard',
  declined: 'customer declined',
  contradictory: 'contradictory answers',
  ambiguous: 'reply may be for another customer',
  low_confidence: 'low confidence',
  no_reply: 'no answer heard',
  alternative_unconfirmed: 'alternative offered, item not discussed',
  unclear_response: 'answer unclear',
}
export const reasonLabel = (code: string | null | undefined) => (code ? REASONS[code] ?? code.replace(/_/g, ' ') : '')

/** 75.4 -> "1:15", 3725 -> "1:02:05" (recording-relative timestamps). */
export function clock(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return '—'
  const s = Math.max(0, Math.floor(sec))
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}` : `${m}:${String(r).padStart(2, '0')}`
}

export const pctText = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${Math.round(v * 100)}%`)

export const ROLE_LABEL: Record<string, string> = { customer: 'Customer', shopkeeper: 'Shopkeeper', unknown: 'Unknown role' }

// ---------------------------------------------------------------- processing progress
export const STAGES = ['extract', 'standardize', 'quality', 'vad', 'denoise', 'normalize', 'overlap', 'diarize', 'asr',
  'reprocess', 'roles', 'grouping', 'extraction', 'matching', 'verification'] as const

export const STAGE_LABEL: Record<string, string> = {
  extract: 'Extract audio (FFmpeg)', standardize: 'Standardize', quality: 'Audio quality', vad: 'Speech detection',
  denoise: 'Noise reduction', normalize: 'Loudness', overlap: 'Overlap detection', diarize: 'Speakers',
  asr: 'Transcription', reprocess: 'Low-confidence retry', roles: 'Speaker roles', grouping: 'Conversations',
  extraction: 'Product requests', matching: 'Catalog match', verification: 'Fulfilment + alerts',
}

export interface JobLike { stage: string; status: string; error?: string | null; finished_ts?: string | null; created_ts?: string }

/** Latest job per stage, in pipeline order, plus overall progress (0..1), current stage and the first error. */
export function stageProgress(jobs: JobLike[]) {
  const latest = new Map<string, JobLike>()
  for (const j of jobs) {
    const prev = latest.get(j.stage)
    if (!prev || (j.created_ts ?? '') >= (prev.created_ts ?? '')) latest.set(j.stage, j)
  }
  const rows = STAGES.filter((s) => latest.has(s)).map((s) => ({ ...latest.get(s)!, label: STAGE_LABEL[s] }))
  const done = rows.filter((r) => r.status === 'succeeded').length
  const failed = rows.find((r) => r.status === 'failed')
  const current = rows.find((r) => r.status === 'running') ?? rows.find((r) => r.status === 'pending')
  return {
    rows,
    progress: rows.length ? done / rows.length : 0,
    current: current?.label ?? null,
    error: failed ? `${failed.label}: ${failed.error ?? 'failed'}` : null,
    finished: rows.length > 0 && rows.every((r) => ['succeeded', 'failed', 'skipped', 'cancelled'].includes(r.status)),
  }
}

export const isActive = (status: string | null | undefined) => status === 'processing' || status === 'registered'

// ---------------------------------------------------------------- weekly analytics
export interface ProductRow { product: string; by_period: Record<string, number>; unfulfilled_by_period: Record<string, number> }

/** Product x period matrix (rows in input order, one value per period, 0 when absent). */
export function pivot(products: ProductRow[], periods: string[]) {
  return products.map((p) => ({
    product: p.product,
    requests: periods.map((k) => p.by_period[k] ?? 0),
    unfulfilled: periods.map((k) => p.unfulfilled_by_period[k] ?? 0),
  }))
}

/** "2026-W48" -> "W48 2026"; dates unchanged. */
export const periodLabel = (p: string) => (/^\d{4}-W\d{2}$/.test(p) ? `${p.slice(5)} ${p.slice(0, 4)}` : p)

/** Default filter: the last `weeks` full ISO weeks ending today, as YYYY-MM-DD (local time). */
export function lastWeeksRange(weeks: number, today = new Date()): { from: string; to: string } {
  const d = new Date(today.getFullYear(), today.getMonth(), today.getDate())
  const monday = new Date(d)
  monday.setDate(d.getDate() - ((d.getDay() + 6) % 7) - 7 * (weeks - 1))
  const iso = (x: Date) => `${x.getFullYear()}-${String(x.getMonth() + 1).padStart(2, '0')}-${String(x.getDate()).padStart(2, '0')}`
  return { from: iso(monday), to: iso(d) }
}

// ---------------------------------------------------------------- transcripts
export interface TurnLike { speaker: string; start_s: number; end_s: number; role?: string }

/** Turns grouped per speaker (S1, S2 ...), each with its talk time; speakers in order of first appearance. */
export function bySpeaker<T extends TurnLike>(turns: T[]) {
  const out = new Map<string, { speaker: string; role: string; turns: T[]; talk_s: number }>()
  for (const t of [...turns].sort((a, b) => a.start_s - b.start_s)) {
    const g = out.get(t.speaker) ?? { speaker: t.speaker, role: t.role ?? 'unknown', turns: [], talk_s: 0 }
    g.turns.push(t)
    g.talk_s += Math.max(0, t.end_s - t.start_s)
    out.set(t.speaker, g)
  }
  return [...out.values()]
}

export const AUDIO_EXTENSIONS = ['.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.mp4', '.mkv', '.avi', '.mov', '.ts', '.webm']

export function validateVoiceFile(f: { name: string; size: number }, maxMb = 500): string | null {
  const ext = f.name.includes('.') ? f.name.slice(f.name.lastIndexOf('.')).toLowerCase() : ''
  if (!AUDIO_EXTENSIONS.includes(ext)) return `Unsupported file type '${ext || '?'}'. Use audio or video: ${AUDIO_EXTENSIONS.join(', ')}`
  if (f.size === 0) return 'The file is empty.'
  if (f.size > maxMb * 1024 * 1024) return `File too large (limit ${maxMb} MB).`
  return null
}

export const NOTIFICATION_LABEL: Record<string, string> = {
  DEMAND_NOT_FULFILLED: 'Request not fulfilled', WEEKLY_UNFULFILLED_DEMAND: 'High weekly unfulfilled demand',
  UNMET_DEMAND: 'Unmet demand', POTENTIAL_STOCK_DISCREPANCY: 'Stock check needed',
  REPEATED_UNAVAILABLE_REQUESTS: 'Repeated requests', PRODUCT_NOT_IN_CATALOG: 'Not in catalog',
  INVENTORY_UNVERIFIED: 'Stock record outdated', NEEDS_REVIEW: 'Review needed', LOW_STOCK: 'Low stock',
  ANALYSIS_FAILED: 'Analysis failed',
}
