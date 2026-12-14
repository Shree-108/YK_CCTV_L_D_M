'use client'

// Shared pieces of the two-page app (Analysis, Result): plain-word result labels, date formatting and the picture
// tile. One look for both pages: the same colours (ok / crit / warn tokens), font sizes and rounded panels.
import type { ReactNode } from 'react'
import { AlertTriangle, CircleHelp, ShieldCheck, type LucideIcon } from 'lucide-react'
import { url } from '../../api/client'
import { cx } from '../../lib/format'
import { CAPTURE_TZ, istDate } from '../../lib/capturedDate'

export type PlainOutcome = 'litter' | 'clean' | 'error'

/** LITTER_DETECTED / NO_LITTER_DETECTED / anything else (invalid image: covered, blurred, too dark or bright,
 * or not readable - never clean) -> plain outcome. */
export function plainOutcome(status: string | null | undefined): PlainOutcome {
  return status === 'LITTER_DETECTED' ? 'litter' : status === 'NO_LITTER_DETECTED' ? 'clean' : 'error'
}

export const OUTCOME_TEXT: Record<PlainOutcome, { label: string; icon: LucideIcon; chip: string; banner: string }> = {
  litter: { label: 'Litter found', icon: AlertTriangle, chip: 'bg-crit-bg text-crit border-crit/30', banner: 'bg-crit-bg text-crit border-crit/40' },
  clean: { label: 'No litter found', icon: ShieldCheck, chip: 'bg-ok-bg text-ok border-ok/30', banner: 'bg-ok-bg text-ok border-ok/40' },
  error: { label: 'Invalid image', icon: CircleHelp, chip: 'bg-warn-bg text-warn border-warn/30', banner: 'bg-warn-bg text-warn border-warn/40' },
}

export function OutcomeChip({ status, className }: { status: string | null | undefined; className?: string }) {
  const o = OUTCOME_TEXT[plainOutcome(status)]
  return (
    <span className={cx('inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-3 py-1 text-[14px] font-medium', o.chip, className)}>
      <o.icon className="size-4" aria-hidden />{o.label}
    </span>
  )
}

/** Today's date (India time) as YYYY-MM-DD. */
export const today = () => istDate().iso

const DATE_FMT = new Intl.DateTimeFormat('en-IN', { timeZone: CAPTURE_TZ, day: 'numeric', month: 'short', year: 'numeric' })
const TIME_FMT = new Intl.DateTimeFormat('en-IN', { timeZone: CAPTURE_TZ, hour: 'numeric', minute: '2-digit', hour12: true })

/** "8 Dec 2026, 10:30 am"; a date without a time ("2026-12-08") -> "8 Dec 2026". */
export function formatWhen(ts: string | null | undefined, opts: { timeOnly?: boolean } = {}): string {
  if (!ts) return ''
  const dateOnly = /^\d{4}-\d{2}-\d{2}$/.test(ts)
  const d = new Date(dateOnly ? `${ts}T12:00:00+05:30` : ts)
  if (Number.isNaN(d.getTime())) return ts
  if (dateOnly) return opts.timeOnly ? '' : DATE_FMT.format(d)
  return opts.timeOnly ? TIME_FMT.format(d) : `${DATE_FMT.format(d)}, ${TIME_FMT.format(d)}`
}

/** A picture (server path) in a dark frame; `onOpen` makes it a button. */
export function Picture({ src, alt, onOpen, className, fit = 'contain' }: {
  src: string | null; alt: string; onOpen?: () => void; className?: string; fit?: 'contain' | 'cover'
}) {
  const img = src
    // eslint-disable-next-line @next/next/no-img-element
    ? <img src={url(src)} alt={alt} loading="lazy" className={cx('size-full', fit === 'cover' ? 'object-cover' : 'object-contain')} />
    : <span className="flex size-full items-center justify-center text-[14px] text-fg-3">No picture</span>
  const cls = cx('relative block overflow-hidden rounded-lg bg-video', className)
  return onOpen
    ? <button type="button" onClick={onOpen} className={cx(cls, 'cursor-zoom-in focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-fg')} aria-label={`Open ${alt}`}>{img}</button>
    : <div className={cls}>{img}</div>
}

/** Page title (+ an optional plain sentence), as the Uniform Detection app's page header. */
export function PageTitle({ title, text, actions }: { title: string; text?: string; actions?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-[26px] font-semibold tracking-tight text-fg md:text-[28px]">{title}</h1>
        {text && <p className="mt-1.5 text-[16px] text-fg-2">{text}</p>}
      </div>
      {actions}
    </div>
  )
}

/** A rounded section with an optional heading row. */
export function Section({ title, actions, children, className }: { title?: string; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cx('rounded-2xl border border-line bg-panel p-5 md:p-7', className)}>
      {(title || actions) && (
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          {title && <h2 className="text-[19px] font-semibold text-fg">{title}</h2>}
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}
