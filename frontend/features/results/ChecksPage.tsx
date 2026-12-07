'use client'

// Results: ONE ROW = ONE ANALYSED PICTURE (each screenshot of a video analysis, each analysed image), latest analysis
// per input (GET /api/results/checks). Status is LITTER DETECTED or NO LITTER DETECTED; a picture that could not be
// analysed is listed as NOT ANALYSED with its reason (operational error, never clean). Export CSV = the six-column
// report of the filtered results.
import { useEffect, useState } from 'react'
import { AlertTriangle, ListChecks, ShieldCheck, XCircle } from 'lucide-react'
import { url } from '../../api/client'
import { LdmApi, outcomeInfo, type CheckRow, type Filters } from '../../api/ldm'
import { qs } from '../../api/client'
import { useQuery } from '../../hooks/useQuery'
import { className as cls, num } from '../../lib/format'
import { Badge, Field, PageHeader, Panel, Select } from '../../components/ui/primitives'
import { DataTable } from '../../components/ui/table'
import { KpiCard } from '../../components/ui/kpi'
import { EmptyState, ErrorState } from '../../components/ui/states'
import { ExportCsvButton } from '../alerts/ExportCsvButton'
import { FilterBar } from '../ldm/DashboardPage'

const PAGE = 50

export default function ChecksPage() {
  const [f, setF] = useState<Filters>({})
  const [status, setStatus] = useState('')
  const [litterClass, setLitterClass] = useState('')
  const [offset, setOffset] = useState(0)
  useEffect(() => setOffset(0), [JSON.stringify(f), status, litterClass]) // eslint-disable-line react-hooks/exhaustive-deps
  const q = { ...f, status: status || undefined, litter_class: litterClass || undefined, limit: PAGE, offset }
  const res = useQuery(`results:checks:${JSON.stringify(q)}`, () => LdmApi.checks(q), { poll: 15000 })
  const s = res.data?.summary
  const pick = (v: string) => setStatus(status === v ? '' : v)
  const exportQuery = qs({ ...f }).replace(/^\?/, '')

  return (
    <div className="flex flex-col gap-4">
      <PageHeader title="Results"
        description="One row per analysed picture. Times are recording / capture times in India time (+05:30); a date alone means no recording time is known."
        actions={<ExportCsvButton document query={exportQuery} />} />
      <FilterBar f={f} setF={setF} options={res.data?.options} />
      <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        <KpiCard label="Analysed pictures" icon={ListChecks} tone="info" value={s ? num(s.LITTER_DETECTED + s.NO_LITTER_DETECTED) : null} loading={!s} onClick={() => setStatus('')} />
        <KpiCard label="Litter detected" icon={AlertTriangle} tone="crit" value={s ? num(s.LITTER_DETECTED) : null} loading={!s} sub={s ? `${num(s.litter_objects)} validated objects` : undefined} onClick={() => pick('LITTER_DETECTED')} />
        <KpiCard label="No litter detected" icon={ShieldCheck} tone="ok" value={s ? num(s.NO_LITTER_DETECTED) : null} loading={!s} sub="clean" onClick={() => pick('NO_LITTER_DETECTED')} />
        <KpiCard label="Not analysed" icon={XCircle} tone="warn" value={s ? num(s.ERROR) : null} loading={!s} sub="operational errors" onClick={() => pick('ERROR')} />
      </div>
      <Panel noPad>
        <div className="grid grid-cols-2 gap-3 border-b border-line bg-panel-2/40 px-4 py-3 md:grid-cols-4">
          <Field label="Status"><Select value={status} onChange={(e) => setStatus(e.target.value)}>
            <option value="">All</option><option value="LITTER_DETECTED">LITTER DETECTED</option><option value="NO_LITTER_DETECTED">NO LITTER DETECTED</option>
            <option value="ERROR">Not analysed (error)</option></Select></Field>
          <Field label="Class"><Select value={litterClass} onChange={(e) => setLitterClass(e.target.value)}>
            <option value="">All</option>{res.data?.options.classes.map((v) => <option key={v} value={v}>{cls(v)}</option>)}</Select></Field>
        </div>
        {res.error && !res.data ? <ErrorState error={res.error} onRetry={res.refetch} compact /> : (
          <DataTable<CheckRow> rows={res.data?.rows ?? []} rowKey={(r) => `${r.job_id}:${r.idx}`}
            serverPage={{ offset, limit: PAGE, total: res.data?.total ?? 0, onChange: setOffset }}
            toolbar={<span className="text-[12px] text-fg-3">{res.data ? `${num(res.data.total)} pictures` : 'Loading…'}</span>}
            empty={res.data ? <EmptyState icon={ListChecks} compact title="No results match" body="Each screenshot of a finished video analysis and each analysed image appears here." /> : <div className="p-3"><div className="skeleton h-24 rounded-md" /></div>}
            columns={[
              { key: 'thumb', header: 'Image', cell: (r) => (
                <a href={url(r.image_url)} target="_blank" rel="noreferrer" title="Open the annotated image">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={url(r.image_url)} alt={`Annotated screenshot ${r.idx} of ${r.job_id}`} loading="lazy" className="h-11 w-16 rounded-md border border-line bg-video object-cover" />
                </a>) },
              { key: 'store_id', header: 'store_id', sortValue: (r) => r.store_id, cell: (r) => <span className="font-mono">{r.store_id || '—'}</span> },
              { key: 'camera_id', header: 'camera_id', sortValue: (r) => r.camera_id, cell: (r) => r.camera_id ? <span className="font-mono">{r.camera_id}</span> : <span className="text-fg-3">—</span> },
              { key: 'timestamp', header: 'timestamp', sortValue: (r) => r.timestamp, cell: (r) => <span className="whitespace-nowrap font-mono text-[12px]">{r.timestamp.replace('T', ' ')}</span> },
              { key: 'detection_status', header: 'detection_status', sortValue: (r) => r.detection_status, cell: (r) => {
                const i = outcomeInfo(r.detection_status)
                return <Badge tone={i.tone} dot title={i.hint}>{r.detection_status === 'LITTER_DETECTED' ? `${i.label} (${r.litter_count})` : i.label}</Badge>
              } },
              { key: 'objects', header: 'litter (class, confidence)', cell: (r) => r.detection_status === 'ERROR'
                ? <span className="block max-w-[320px] truncate text-[12px] text-warn" title={r.error ?? undefined}>{r.error}</span>
                : r.objects.length ? <span className="text-[12px] text-fg">{r.objects.map((o) => `${cls(o.litter_class)} ${o.confidence_score.toFixed(2)}`).join(', ')}</span>
                : <span className="text-fg-3" aria-label="empty">—</span> },
              { key: 'source', header: 'Source', cell: (r) => <span className="block max-w-[200px] truncate font-mono text-[11px] text-fg-2" title={`${r.source_file} · ${r.job_id}`}>{r.source_file}</span> },
            ]} />
        )}
      </Panel>
    </div>
  )
}
