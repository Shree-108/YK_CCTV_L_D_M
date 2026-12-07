'use client'

// Voice Analytics · Notifications: unfulfilled requests, weekly high demand, stock checks, failed analyses.
import Link from 'next/link'
import { useState } from 'react'
import { Bell, CheckCheck, Eye, MessagesSquare, XCircle } from 'lucide-react'
import { VoiceApi } from '../../api/voice'
import type { VoiceNotification } from '../../api/voiceTypes'
import { invalidate, useMutation, useQuery } from '../../hooks/useQuery'
import { useApp } from '../../stores/app'
import { dateTime } from '../../lib/format'
import { NOTIFICATION_LABEL } from '../../lib/voice'
import { Badge, Button, Field, Panel, Select, StatusBadge, Tabs } from '../../components/ui/primitives'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'
import { Note, VoicePage } from './shared'

const SEVERITY_TONE = { high: 'crit', medium: 'warn', low: 'info' } as const
const OPEN = 'new,read,acknowledged'

export default function VoiceNotificationsPage() {
  return (
    <VoicePage title="Voice Notifications"
      description="Alerts from analysed conversations. Wording is neutral: an alert describes what was said and what the records show, never who is at fault.">
      {(store) => <Feed store={store} />}
    </VoicePage>
  )
}

function Feed({ store }: { store: string }) {
  const [tab, setTab] = useState<'open' | 'all'>('open')
  const [type, setType] = useState('')
  const counts = useQuery(`voice:ncounts:${store}`, () => VoiceApi.notificationCounts(store), { poll: 30000 })
  const params = { status: tab === 'open' ? OPEN : undefined, type: type || undefined, limit: 100 }
  const q = useQuery(`voice:notifications:${store}:${tab}:${type}`, () => VoiceApi.notifications(store, params), { poll: 30000 })
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <Tabs value={tab} onChange={setTab} tabs={[
          { value: 'open', label: 'Open', count: counts.data?.open ?? null },
          { value: 'all', label: 'All' },
        ]} />
        <Field label="Type" htmlFor="vn-type">
          <Select id="vn-type" value={type} onChange={(e) => setType(e.target.value)}>
            <option value="">All types</option>
            {Object.entries(NOTIFICATION_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </Select>
        </Field>
      </div>
      {q.error && !q.data ? <ErrorState error={q.error} onRetry={q.refetch} compact />
        : !q.data ? <LoadingState rows={4} />
        : q.data.items.length === 0 ? <EmptyState icon={Bell} title={tab === 'open' ? 'No open notifications' : 'No notifications'} />
        : <ul className="flex flex-col gap-3">{q.data.items.map((n) => <Item key={n.notification_id} n={n} store={store} />)}</ul>}
      <Note>Each recording raises at most one “Request not fulfilled” alert per product, and each product at most one weekly high-demand alert per week (its count is updated); re-analysing a recording never duplicates alerts.</Note>
    </div>
  )
}

function Item({ n, store }: { n: VoiceNotification; store: string }) {
  const { toast } = useApp()
  const m = useMutation((status: string) => VoiceApi.setNotificationStatus(n.notification_id, status))
  const set = async (status: string) => {
    if (await m.run(status)) {
      invalidate(`voice:notifications:${store}`)
      invalidate(`voice:ncounts:${store}`)
    } else toast({ tone: 'crit', title: 'Could not update the notification' })
  }
  const d = (n.details ?? {}) as Record<string, unknown>
  const open = ['new', 'read', 'acknowledged'].includes(n.status)
  return (
    <li>
      <Panel title={<span className="flex flex-wrap items-center gap-2">{n.title}<Badge tone={SEVERITY_TONE[n.severity] ?? 'neutral'}>{n.severity}</Badge></span>}
        subtitle={`${NOTIFICATION_LABEL[n.type] ?? n.type} · ${dateTime(n.created_ts)}${n.camera_id ? ` · ${n.camera_id}` : ''}`}
        actions={<StatusBadge status={n.status} />}>
        <div className="flex flex-col gap-3">
          <p className="text-[13px] text-fg-2">{n.message}</p>
          {typeof d.count === 'number' && (
            <p className="text-[12px] text-fg-3">Week {String(d.week)}: {d.count} unfulfilled requests across {String(d.recordings)} recording(s) · threshold {String(d.threshold)}</p>
          )}
          <div className="flex flex-wrap gap-2">
            {n.recording_id && (
              <Link href={`/voice/conversations?recording=${encodeURIComponent(n.recording_id)}`}
                className="inline-flex h-7 items-center gap-1.5 rounded-md border border-line px-2 text-xs font-medium text-fg hover:bg-hover">
                <MessagesSquare className="size-3.5" aria-hidden />Evidence
              </Link>
            )}
            {n.status === 'new' && <Button size="sm" icon={Eye} disabled={m.pending} onClick={() => set('read')}>Mark read</Button>}
            {open && <Button size="sm" icon={CheckCheck} disabled={m.pending} onClick={() => set('resolved')}>Resolve</Button>}
            {open && <Button size="sm" variant="ghost" icon={XCircle} disabled={m.pending} onClick={() => set('dismissed')}>Dismiss</Button>}
          </div>
        </div>
      </Panel>
    </li>
  )
}
