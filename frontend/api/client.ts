// Centralized API client. All data shown in the UI comes through here.

// Same-origin API: Nginx routes /ldm-api/ to the FastAPI backend (next.config.mjs does the same for `next dev`).
export const API_BASE = '/ldm-api'

export class ApiError extends Error {
  constructor(public status: number, message: string, public detail?: unknown) {
    super(message)
  }
  get isNetwork() {
    return this.status === 0
  }
}

function messageFrom(detail: unknown, status: number): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (typeof d === 'object' && d && 'msg' in d ? `${(d as { loc?: unknown[] }).loc?.slice(-1)[0] ?? ''} ${(d as { msg: string }).msg}`.trim() : String(d)))
      .join('; ')
  }
  return `Request failed (${status})`
}

export interface RequestOptions {
  method?: string
  body?: unknown
  form?: FormData
  signal?: AbortSignal
}

export async function api<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = {}
  let body: BodyInit | undefined
  if (opts.form) body = opts.form
  else if (opts.body !== undefined) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(opts.body)
  }
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, { method: opts.method ?? (body ? 'POST' : 'GET'), headers, body, signal: opts.signal })
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new ApiError(0, `Backend not reachable at ${API_BASE}. Is the API server running?`)
  }
  if (!res.ok) {
    let detail: unknown
    try {
      detail = (await res.json()).detail
    } catch {
      detail = undefined
    }
    throw new ApiError(res.status, messageFrom(detail, res.status), detail)
  }
  const ct = res.headers.get('content-type') ?? ''
  return (ct.includes('application/json') ? res.json() : res.text()) as Promise<T>
}

export const url = (path: string) => `${API_BASE}${path}`

/** Fixed, user-facing text for a failed download (server error bodies are never shown). */
export function downloadErrorMessage(status: number): string {
  if (status === 0) return `Backend not reachable at ${API_BASE}. Is the API server running?`
  if (status === 404) return 'Nothing to download: the file was not found.'
  if (status === 422) return 'The report was not exported: required data is missing (for example no recording time). Enter Recording start and analyse again.'
  return `The download failed (error ${status}). Please try again.`
}

/** The file name in a Content-Disposition header (``attachment; filename="2026_11_06.csv"``), or null. */
export function contentDispositionName(value: string | null): string | null {
  const m = value?.match(/filename="?([^";]+)"?/i)
  return m ? m[1].trim() : null
}

/** Download a file through fetch (a plain link would show the server's raw error JSON on failure). Returns the
 *  response headers (the CSV reports list what they could not fill in X-Report-Missing). ``serverName``: save under
 *  the name the server sends (Content-Disposition), ``filename`` only when it sends none. */
export async function downloadFile(path: string, filename: string, serverName = false): Promise<Headers> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`)
  } catch {
    throw new ApiError(0, downloadErrorMessage(0))
  }
  if (!res.ok) {
    throw new ApiError(res.status, downloadErrorMessage(res.status))
  }
  const blob = await res.blob()
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = (serverName && contentDispositionName(res.headers.get('Content-Disposition'))) || filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  return res.headers
}

/** The CSV reports' notes on missing information (X-Report-Missing), split into lines; empty when complete. */
export function reportMissing(headers: Headers): string[] {
  const v = headers.get('X-Report-Missing')
  return v ? v.split(' | ').filter(Boolean) : []
}

export function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const p = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== '') p.set(k, String(v))
  const s = p.toString()
  return s ? `?${s}` : ''
}
