'use client'

// Alerts bell (top-right of the top bar): one alert per checked picture with litter (GET /api/alerts), latest first.
// The badge counts alerts this browser has not seen yet (seen ids kept in localStorage); opening the list marks them
// seen. Selecting an alert opens that result on the Analysis page.
import Link from 'next/link'
import { useEffect, useRef, useState } from 'react'
import { Bell } from 'lucide-react'
import { LdmApi } from '../../api/ldm'
import { useQuery } from '../../hooks/useQuery'
import { cx } from '../../lib/format'
import { Picture, formatWhen } from './common'

const SEEN_KEY = 'ldm.alerts.seen'
const SHOWN = 20

function readSeen(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(SEEN_KEY) ?? '[]') as string[]) } catch { return new Set() }
}

export function AlertsBell() {
  const q = useQuery('ldm:bell', () => LdmApi.alerts({ limit: SHOWN }), { poll: 30000 })
  const alerts = q.data?.alerts ?? []
  const [seen, setSeen] = useState<Set<string>>(() => new Set())
  const [freshAtOpen, setFreshAtOpen] = useState<Set<string>>(() => new Set())
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => setSeen(readSeen()), [])

  const fresh = alerts.filter((a) => !seen.has(a.id))
  const toggle = () => {
    if (!open) {
      setFreshAtOpen(new Set(fresh.map((a) => a.id)))
      const next = new Set([...seen, ...alerts.map((a) => a.id)])
      setSeen(next)
      try { localStorage.setItem(SEEN_KEY, JSON.stringify([...next].slice(-500))) } catch { /* private mode */ }
    }
    setOpen(!open)
  }

  useEffect(() => {
    if (!open) return
    const out = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', out)
    document.addEventListener('keydown', esc)
    return () => { document.removeEventListener('mousedown', out); document.removeEventListener('keydown', esc) }
  }, [open])

  const count = fresh.length
  return (
    <div ref={box} className="relative">
      <button type="button" onClick={toggle} aria-expanded={open} aria-haspopup="dialog"
        aria-label={count ? `Alerts, ${count} new` : 'Alerts'}
        className={cx('relative inline-flex size-11 items-center justify-center rounded-xl border transition-colors',
          open ? 'border-fg bg-hover text-fg' : 'border-line-strong bg-panel text-fg hover:bg-hover')}>
        <Bell className="size-[22px]" aria-hidden />
        {count > 0 && (
          <span className="absolute -right-1.5 -top-1.5 flex h-6 min-w-6 items-center justify-center rounded-full bg-crit px-1.5 text-[13px] font-bold text-white ring-2 ring-panel">
            {count > 9 ? '9+' : count}
          </span>
        )}
      </button>
      {open && (
        <div role="dialog" aria-label="Alerts"
          className="absolute right-0 top-[calc(100%+10px)] z-50 flex max-h-[min(560px,75vh)] w-[min(400px,calc(100vw-24px))] flex-col overflow-hidden rounded-2xl border border-line bg-panel shadow-[var(--shadow)] animate-in fade-in slide-in-from-top-1 duration-100">
          <div className="border-b border-line px-5 py-4">
            <h2 className="text-[17px] font-semibold text-fg">Alerts</h2>
            <p className="text-[14px] text-fg-3">Pictures where litter was found</p>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">
            {q.error && !q.data ? <p className="px-5 py-8 text-center text-[15px] text-crit">We could not load the alerts.</p>
              : !q.data ? <p className="px-5 py-8 text-center text-[15px] text-fg-3">Loadingâ€¦</p>
              : alerts.length === 0 ? <p className="px-5 py-10 text-center text-[15px] text-fg-3">No alerts. No litter has been found.</p>
              : (
                <ul>
                  {alerts.map((a) => (
                    <li key={a.id} className="border-b border-line/70 last:border-0">
                      <Link href={`/?job=${encodeURIComponent(a.analysis_id)}`} onClick={() => setOpen(false)}
                        className="flex items-center gap-3.5 px-5 py-3.5 hover:bg-hover">
                        <Picture src={a.image_url} alt="Picture with litter" fit="cover" className="h-14 w-20 shrink-0" />
                        <span className="flex min-w-0 flex-1 flex-col">
                          <span className="flex items-center gap-2 text-[15px] font-medium text-fg">
                            Litter found
                            {freshAtOpen.has(a.id) && <span className="rounded-full bg-crit px-2 py-0.5 text-[11px] font-bold uppercase text-white">New</span>}
                          </span>
                          <span className="truncate text-[14px] text-fg-3">{formatWhen(a.timestamp)}</span>
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
          </div>
          <Link href="/result" onClick={() => setOpen(false)} className="border-t border-line px-5 py-3.5 text-center text-[15px] font-medium text-fg hover:bg-hover">
            See all results
          </Link>
        </div>
      )}
    </div>
  )
}
