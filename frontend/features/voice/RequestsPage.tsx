'use client'

// Voice Analytics · Product Requests: every customer request with its fulfilment status, filters and CSV export.
import Link from 'next/link'
import { useState } from 'react'
import { Download, PackageSearch } from 'lucide-react'
import { downloadFile } from '../../api/client'
import { VoiceApi, type RequestFilters } from '../../api/voice'
import type { FulfillmentStatus, VoiceRequest } from '../../api/voiceTypes'
import { useQuery } from '../../hooks/useQuery'
import { useApp } from '../../stores/app'
import { dateTime } from '../../lib/format'
import { clock, lastWeeksRange, reasonLabel } from '../../lib/voice'
import { Badge, Button, Field, Input, Panel, Select } from '../../components/ui/primitives'
import { DataTable, type Column } from '../../components/ui/table'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'
import { DemoNotice, FulfillmentBadge, Note, SourceBadge, VoicePage } from './shared'

const PAGE = 50

const columns: Column<VoiceRequest>[] = [
  { key: 'at', header: 'When', cell: (r) => dateTime(r.event_ts), sortValue: (r) => r.event_ts, width: '150px' },
  { key: 'product', header: 'Product', cell: (r) => (
    <div className="min-w-0">
      <div className="truncate font-medium text-fg">{r.product ?? r.product_name ?? 'Unidentified product'}</div>
      <div className="truncate text-[11px] text-fg-3" lang="hi">“{r.customer_request ?? '—'}”</div>
    </div>), sortValue: (r) => r.product ?? '' },
  { key: 'qty', header: 'Qty', cell: (r) => r.quantity ?? '—', align: 'right', width: '50px' },
  { key: 'intent', header: 'Intent', cell: (r) => r.intent?.replace(/_/g, ' ') ?? '—', hideable: true },
  { key: 'cust', header: 'Customer', cell: (r) => <Badge tone="info" title="Speaker id within this recording only">{r.customer_speaker ?? '—'}</Badge> },
  { key: 'answer', header: 'Shopkeeper answer', cell: (r) => r.shopkeeper_response?.replace(/_/g, ' ') ?? '—', hideable: true },
  { key: 'status', header: 'Fulfilment', cell: (r) => (
    <div className="flex flex-col items-start gap-0.5">
      <FulfillmentBadge status={r.fulfillment_status} confidence={r.fulfillment_confidence} reason={r.fulfillment_reason_code} />
      <span className="text-[11px] text-fg-3">{reasonLabel(r.fulfillment_reason_code)}</span>
    </div>), sortValue: (r) => r.fulfillment_status },
  { key: 'stock', header: 'Stock check', cell: (r) => r.inventory_outcome?.replace(/_/g, ' ').toLowerCase() ?? '—', hideable: true, defaultHidden: true },
  { key: 'evidence', header: 'Evidence', cell: (r) => (
    <Link className="font-mono text-[11.5px] text-info hover:underline" href={`/voice/conversations?recording=${encodeURIComponent(r.recording_id)}`}>
      {clock(r.evidence_start_s)}–{clock(r.evidence_end_s)}
    </Link>) },
  { key: 'cam', header: 'Camera', cell: (r) => r.camera_id ?? '—', hideable: true },
  { key: 'src', header: '', cell: (r) => <SourceBadge source={r.data_source} /> },
]

export default function VoiceRequestsPage() {
  return (
    <VoicePage title="Product Requests"
      description="What customers asked for, extracted from the conversation (product, brand, variant, quantity), and whether the request was fulfilled.">
      {(store) => <Requests store={store} />}
    </VoicePage>
  )
}

function Requests({ store }: { store: string }) {
  const { toast } = useApp()
  const [f, setF] = useState<RequestFilters>({ ...lastWeeksRange(4), status: '', camera_id: '' })
  const [offset, setOffset] = useState(0)
  const filters = { ...f, page: Math.floor(offset / PAGE) + 1, page_size: PAGE }
  const q = useQuery(`voice:requests:${store}:${JSON.stringify(filters)}`, () => VoiceApi.requests(store, filters), { poll: 30000 })
  const [exporting, setExporting] = useState(false)
  const set = (patch: Partial<RequestFilters>) => { setOffset(0); setF((x) => ({ ...x, ...patch })) }
  const exportCsv = async () => {
    setExporting(true)
    try {
      await downloadFile(VoiceApi.requestsExportPath(store, f), `product_requests_${store}.csv`, true)
    } catch (e) {
      toast({ tone: 'crit', title: 'Export failed', body: (e as Error).message })
    } finally {
      setExporting(false)
    }
  }
  const items = q.data?.items ?? []
  return (
    <div className="flex flex-col gap-4">
      <Panel>
        <div className="flex flex-wrap items-end gap-3">
          <Field label="From" htmlFor="rq-from"><Input id="rq-from" type="date" value={f.from ?? ''} onChange={(e) => set({ from: e.target.value })} /></Field>
          <Field label="To" htmlFor="rq-to"><Input id="rq-to" type="date" value={f.to ?? ''} onChange={(e) => set({ to: e.target.value })} /></Field>
          <Field label="Fulfilment" htmlFor="rq-status">
            <Select id="rq-status" value={f.status ?? ''} onChange={(e) => set({ status: e.target.value as FulfillmentStatus | '' })}>
              <option value="">All</option><option value="FULFILLED">Fulfilled</option>
              <option value="NOT_FULFILLED">Not fulfilled</option><option value="UNKNOWN">Unknown</option>
            </Select>
          </Field>
          <Field label="Camera" htmlFor="rq-cam"><Input id="rq-cam" value={f.camera_id ?? ''} placeholder="all" onChange={(e) => set({ camera_id: e.target.value })} /></Field>
          <div className="ml-auto"><Button icon={Download} loading={exporting} onClick={exportCsv}>Export CSV</Button></div>
        </div>
      </Panel>
      <DemoNotice show={items.some((r) => r.data_source === 'synthetic_demo')} what="these requests" />
      <Panel title="Requests" subtitle={q.data ? `${q.data.total} in range` : undefined} noPad icon={PackageSearch}>
        {q.error && !q.data ? <ErrorState error={q.error} onRetry={q.refetch} compact />
          : !q.data ? <LoadingState rows={5} className="p-4" />
          : <DataTable rows={items} columns={columns} rowKey={(r) => r.request_id} dense
              serverPage={{ offset, total: q.data.total, limit: PAGE, onChange: setOffset }}
              empty={<EmptyState icon={PackageSearch} title="No product requests in this range" compact />} />}
      </Panel>
      <Note>“Fulfilled” needs purchase evidence (payment, acceptance, or a price after a “give me” request). A shopkeeper saying “available” alone is Unknown. Customer ids (S1, S2…) are per recording only.</Note>
    </div>
  )
}
