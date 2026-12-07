// Captured Date of Image / Video Analysis: the current date in Asia/Kolkata (IST), assigned automatically.
// It is the ANALYSIS date (the server assigns the same IST date when the upload arrives and files the S3 outputs
// under it); it is not a recording timestamp. Pure functions, unit-tested in frontend/tests/capturedDate.test.mjs.

export const CAPTURE_TZ = 'Asia/Kolkata'

/** { iso: YYYY-MM-DD, display: DD-MM-YYYY } of ``now`` in Asia/Kolkata, whatever the browser's timezone. */
export function istDate(now: Date = new Date()): { iso: string; display: string } {
  const parts = new Intl.DateTimeFormat('en-GB', { timeZone: CAPTURE_TZ, year: 'numeric', month: '2-digit', day: '2-digit' })
    .formatToParts(now)
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? ''
  const [y, m, d] = [get('year'), get('month'), get('day')]
  return { iso: `${y}-${m}-${d}`, display: `${d}-${m}-${y}` }
}

/** YYYY-MM-DD -> DD-MM-YYYY ('' for anything else). */
export function displayDate(iso: string | null | undefined): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso ?? '')
  return m ? `${m[3]}-${m[2]}-${m[1]}` : ''
}
