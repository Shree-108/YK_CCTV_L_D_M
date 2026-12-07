'use client'

// Shared pieces of the Voice Analytics pages: service status, store selection, status badges, demo-data notice.
import { useEffect, useState, type ReactNode } from 'react'
import { AlertTriangle, FlaskConical, Info, RefreshCw } from 'lucide-react'
import { VoiceApi } from '../../api/voice'
import type { VoiceStatus } from '../../api/voiceTypes'
import { useQuery } from '../../hooks/useQuery'
import { Badge, Button, Field, PageHeader, Select } from '../../components/ui/primitives'
import { LoadingState } from '../../components/ui/states'
import { fulfillmentInfo, pctText, reasonLabel } from '../../lib/voice'

const STORE_KEY = 'ldm.voice.store'

function savedStore(): string {
  try { return localStorage.getItem(STORE_KEY) ?? '' } catch { return '' }
}

/** Page frame: header + store selector; renders `children(storeId)` only when the voice service is reachable. */
export function VoicePage({ title, description, actions, children }: {
  title: string; description: ReactNode; actions?: (store: string) => ReactNode; children: (store: string, status: VoiceStatus) => ReactNode
}) {
  const st = useQuery('voice:status', VoiceApi.status, { poll: 30000 })
  const [store, setStore] = useState('')
  useEffect(() => {
    if (!st.data || store) return
    const ids = st.data.stores.map((s) => s.store_id)
    const pick = [savedStore(), st.data.default_store].find((s) => s && ids.includes(s)) ?? ids[0] ?? ''
    setStore(pick)
  }, [st.data, store])
  const choose = (s: string) => {
    setStore(s)
    try { localStorage.setItem(STORE_KEY, s) } catch { /* private mode */ }
  }
  const s = st.data
  return (
    <div className="flex flex-col gap-4">
      <PageHeader title={title} description={description}
        actions={<>
          {s?.available && s.stores.length > 1 && (
            <Field label="Store">
              <Select aria-label="Store" value={store} onChange={(e) => choose(e.target.value)}>
                {s.stores.map((x) => <option key={x.store_id} value={x.store_id}>{x.name || x.store_id}</option>)}
              </Select>
            </Field>
          )}
          {s?.available && store && actions?.(store)}
        </>} />
      {!s && !st.error && <LoadingState rows={2} label="Connecting to the voice analytics service" />}
      {(st.error || (s && !s.available)) && (
        <div role="alert" className="flex flex-wrap items-start gap-3 rounded-xl border border-warn/40 bg-warn-bg p-4">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warn" aria-hidden />
          <div className="min-w-0 flex-1">
            <p className="text-[13px] font-medium text-fg">Voice analytics service unavailable</p>
            <p className="mt-0.5 text-[12px] text-fg-2">{s?.message ?? (st.error as Error | undefined)?.message}</p>
            <p className="mt-1 text-[11.5px] text-fg-3">Litter detection is not affected. See docs/VOICE_ANALYTICS.md to start the service.</p>
          </div>
          <Button size="sm" icon={RefreshCw} onClick={() => st.refetch()}>Retry</Button>
        </div>
      )}
      {s?.available && store && children(store, s)}
      {s?.available && !store && <p className="text-[13px] text-fg-3">No stores are configured in the voice service.</p>}
    </div>
  )
}

export function FulfillmentBadge({ status, confidence, reason }: { status: string; confidence?: number | null; reason?: string | null }) {
  const f = fulfillmentInfo(status)
  const title = [f.hint, reason ? `Reason: ${reasonLabel(reason)}` : '', confidence !== undefined && confidence !== null ? `Confidence ${pctText(confidence)}` : '']
    .filter(Boolean).join(' · ')
  return <Badge tone={f.tone} dot title={title}>{f.label}{confidence !== undefined && confidence !== null && <span className="opacity-70">· {pctText(confidence)}</span>}</Badge>
}

/** Shown wherever synthetic demo recordings are part of the numbers (never presented as real analysis). */
export function DemoNotice({ show, what = 'these results' }: { show: boolean; what?: string }) {
  if (!show) return null
  return (
    <div className="flex items-start gap-2.5 rounded-lg border border-exp/40 bg-exp-bg px-3 py-2 text-[12px] text-fg-2">
      <FlaskConical className="mt-0.5 size-3.5 shrink-0 text-exp" aria-hidden />
      <span><b className="text-fg">Synthetic demo data.</b> Some of {what} come from generated test audio (text-to-speech), not a real store recording. They demonstrate the workflow only.</span>
    </div>
  )
}

export function SourceBadge({ source }: { source: string | null | undefined }) {
  if (source === 'synthetic_demo') return <Badge tone="exp" title="Generated test audio, not a real store recording">demo</Badge>
  if (source === 'real') return null
  return <Badge tone="neutral" title="The upload did not declare whether this is real or demo audio">unlabelled</Badge>
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <p className="flex items-start gap-1.5 text-[11.5px] text-fg-3">
      <Info className="mt-px size-3 shrink-0" aria-hidden />
      <span>{children}</span>
    </p>
  )
}
