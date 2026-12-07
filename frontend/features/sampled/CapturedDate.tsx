'use client'

// Read-only "Captured Date" of Image and Video Analysis: today's date in Asia/Kolkata (DD-MM-YYYY), assigned
// automatically. It re-reads the clock every 30 s and when the tab becomes visible again, so a page left open overnight
// shows the new date for the next analysis. The server assigns the same IST date when the upload arrives.
import { useEffect, useState } from 'react'
import { istDate } from '../../lib/capturedDate'
import { Field, Input } from '../../components/ui/primitives'

export function useCapturedDate() {
  const [d, setD] = useState(() => istDate())
  useEffect(() => {
    const tick = () => setD((cur) => { const n = istDate(); return n.iso === cur.iso ? cur : n })
    const t = window.setInterval(tick, 30_000)
    document.addEventListener('visibilitychange', tick)
    window.addEventListener('focus', tick)
    return () => { window.clearInterval(t); document.removeEventListener('visibilitychange', tick); window.removeEventListener('focus', tick) }
  }, [])
  return d
}

export function CapturedDateField({ value }: { value: string }) {
  return (
    <Field label="Captured Date" htmlFor="captured-date">
      <Input id="captured-date" value={value} readOnly tabIndex={-1} aria-readonly="true" className="max-w-[160px] tabular cursor-default" />
    </Field>
  )
}
