'use client'

// Dashboard (owner brief 2026-12-06): built from validated final results only (GET /api/dashboard). An analysis is
// "with litter" when one of its screenshots has validated litter, "clean" when its analysed screenshots are clean;
// analyses whose screenshots could not be analysed are counted separately as errors and never as clean.
import Link from 'next/link'
import { useState } from 'react'
import { AlertTriangle, BarChart3, Camera, LayoutGrid, ShieldCheck, Store } from 'lucide-react'
import { url } from '../../api/client'
import { LdmApi, type AlertItem, type Filters, type GroupStats, type TrendRow } from '../../api/ldm'
import { useQuery } from '../../hooks/useQuery'
import { className as cls, cx, num } from '../../lib/format'
import { Badge, Field, Input, PageHeader, Panel, Segmented, Select } from '../../components/ui/primitives'
import { KpiCard } from '../../components/ui/kpi'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'

export function FilterBar({ f, setF, options }: { f: Filters; setF: (f: Filters) => void; options?: { stores: string[]; cameras: string[] } }) {
  return (
    <div className="grid grid-cols-2 gap-3 rounded-lg border border-line bg-panel px-4 py-3 md:grid-cols-4" role="search" aria-label="Filters">
      <Field label="From"><Input type="date" value={f.date_from ?? ''} onChange={(e) => setF({ ...f, date_from: e.target.value || undefined })} /></Field>
      <Field label="To"><Input type="date" value={f.date_to ?? ''} onChange={(e) => setF({ ...f, date_to: e.target.value || undefined })} /></Field>
      <Field label="Store"><Select value={f.store ?? ''} onChange={(e) => setF({ ...f, store: e.target.value || undefined })}>
        <option value="">All stores</option>{options?.stores.map((v) => <option key={v} value={v}>{v}</option>)}</Select></Field>
      <Field label="Camera"><Select value={f.camera ?? ''} onChange={(e) => setF({ ...f, camera: e.target.value || undefined })}>
        <option value="">All cameras</option>{options?.cameras.map((v) => <option key={v} value={v}>{v}</option>)}</Select></Field>
    </div>
  )
}

/** Single-series vertical bars (one hue, thin marks, value on hover). */
function TrendBars({ rows, label }: { rows: TrendRow[]; label: string }) {
  const max = Math.max(1, ...rows.map((r) => r.litter_analyses))
  if (!rows.length) return <EmptyState compact title="No analyses in this period" />
  return (
    <figure className="flex flex-col gap-2" aria-label={label}>
      <div className="flex h-40 items-end gap-[2px] border-b border-line pb-px">
        {rows.map((r) => (
          <div key={r.period} className="group relative flex h-full min-w-[6px] flex-1 items-end justify-center"
            title={`${r.period}: ${r.litter_analyses} with litter, ${r.clean_analyses} clean, ${r.analyses} analyses, ${r.litter_objects} objects`}>
            <div className="w-full max-w-[28px] rounded-t-[4px] bg-info transition-opacity group-hover:opacity-80"
              style={{ height: `${(r.litter_analyses / max) * 100}%`, minHeight: r.litter_analyses ? 2 : 0 }} />
          </div>
        ))}
      </div>
      <figcaption className="flex justify-between text-[11px] text-fg-3"><span>{rows[0].period}</span><span>Analyses with litter (hover for details)</span><span>{rows[rows.length - 1].period}</span></figcaption>
    </figure>
  )
}

function ClassBars({ rows }: { rows: { litter_class: string; count: number }[] }) {
  const max = Math.max(1, ...rows.map((r) => r.count))
  if (!rows.length) return <EmptyState compact title="No validated litter" />
  return (
    <ul className="flex flex-col gap-1.5" aria-label="Validated litter objects per class">
      {rows.map((r) => (
        <li key={r.litter_class} className="grid grid-cols-[120px_1fr_36px] items-center gap-2 text-[12px]" title={`${cls(r.litter_class)}: ${r.count}`}>
          <span className="truncate capitalize text-fg-2">{cls(r.litter_class)}</span>
          <span className="h-3 rounded-r-[4px] bg-info" style={{ width: `${(r.count / max) * 100}%`, minWidth: 2 }} />
          <span className="tabular text-right text-fg">{num(r.count)}</span>
        </li>
      ))}
    </ul>
  )
}

function GroupTable({ rows, keyName, label }: { rows: GroupStats[]; keyName: 'store_id' | 'camera_id'; label: string }) {
  if (!rows.length) return <EmptyState compact title="No analyses" />
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-[12px]">
        <thead><tr className="border-b border-line text-left text-[11px] uppercase tracking-[0.05em] text-fg-3">
          <th className="py-1.5 pr-2 font-semibold">{label}</th><th className="px-2 text-right font-semibold">Analyses</th>
          <th className="px-2 text-right font-semibold">With litter</th><th className="px-2 text-right font-semibold">Clean</th>
          <th className="px-2 text-right font-semibold">Objects</th><th className="pl-2 text-right font-semibold">Errors</th></tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r[keyName]} className="border-b border-line/60 last:border-0">
            <td className="py-1.5 pr-2 font-mono text-fg">{r[keyName]}</td>
            <td className="tabular px-2 text-right">{num(r.analyses)}</td>
            <td className={cx('tabular px-2 text-right', r.litter_analyses ? 'font-medium text-crit' : '')}>{num(r.litter_analyses)}</td>
            <td className="tabular px-2 text-right">{num(r.clean_analyses)}</td>
            <td className="tabular px-2 text-right">{num(r.litter_objects)}</td>
            <td className="tabular pl-2 text-right text-fg-3">{num(r.error_analyses)}</td>
          </tr>))}
        </tbody>
      </table>
    </div>
  )
}

export function AlertRow({ a }: { a: AlertItem }) {
  return (
    <li className="flex items-center gap-3 border-b border-line/60 py-2 last:border-0">
      <a href={url(a.image_url)} target="_blank" rel="noreferrer" title="Open the annotated screenshot">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={url(a.image_url)} alt={`Litter at ${a.camera_id || 'unknown camera'}`} loading="lazy" className="h-12 w-20 rounded-md border border-line bg-video object-cover" />
      </a>
      <div className="min-w-0 flex-1 text-[12px]">
        <div className="flex flex-wrap items-center gap-1.5"><Badge tone="crit" dot>LITTER DETECTED ({a.litter_count})</Badge>
          <span className="font-mono text-fg">{a.store_id}{a.camera_id ? ` · ${a.camera_id}` : ''}</span></div>
        <div className="truncate text-fg-3">{a.timestamp.replace('T', ' ')} · {a.objects.map((o) => `${cls(o.litter_class)} ${o.confidence_score.toFixed(0)}%`).join(', ')}</div>
      </div>
    </li>
  )
}

export default function DashboardPage() {
  const [f, setF] = useState<Filters>({})
  const [period, setPeriod] = useState<'daily' | 'weekly'>('daily')
  const q = useQuery(`ldm:dashboard:${JSON.stringify(f)}`, () => LdmApi.dashboard(f), { poll: 30000 })
  const d = q.data
  return (
    <div className="flex flex-col gap-4">
      <PageHeader title="Dashboard" description="Validated results only. Errors (pictures that could not be analysed) are counted separately and never as clean." />
      <FilterBar f={f} setF={setF} options={d?.options} />
      {q.error && !d ? <ErrorState error={q.error} onRetry={q.refetch} /> : (<>
        <div className="grid grid-cols-2 gap-3 xl:grid-cols-5">
          <KpiCard label="Analyses" icon={LayoutGrid} tone="info" value={d ? num(d.total_analyses) : null} loading={!d}
            sub={d ? `${num(d.screenshots.total)} screenshots${d.error_analyses ? ` · ${d.error_analyses} with errors` : ''}` : undefined} />
          <KpiCard label="With litter" icon={AlertTriangle} tone="crit" value={d ? num(d.litter_analyses) : null} loading={!d} sub="LITTER DETECTED" />
          <KpiCard label="Clean" icon={ShieldCheck} tone="ok" value={d ? num(d.clean_analyses) : null} loading={!d} sub="NO LITTER DETECTED" />
          <KpiCard label="Validated detections" icon={BarChart3} tone="neutral" value={d ? num(d.validated_litter_objects) : null} loading={!d} sub="litter objects" />
          <KpiCard label="Clean %" icon={ShieldCheck} tone="ok" value={d ? (d.clean_percentage === null ? '—' : `${num(d.clean_percentage, 1)}%`) : null} loading={!d}
            sub={d && d.litter_frequency !== null ? `litter on ${num(d.litter_frequency, 1)}% of screenshots` : 'of analysed'} />
        </div>
        <div className="grid gap-4 xl:grid-cols-3">
          <Panel title="Litter trend" icon={BarChart3} className="xl:col-span-2"
            actions={<Segmented size="sm" label="Trend period" value={period} onChange={setPeriod} options={[{ value: 'daily', label: 'Daily' }, { value: 'weekly', label: 'Weekly' }]} />}>
            {!d ? <LoadingState rows={3} /> : <TrendBars rows={d[period]} label={`${period} litter trend`} />}
          </Panel>
          <Panel title="Litter classes" icon={BarChart3}>{!d ? <LoadingState rows={3} /> : <ClassBars rows={d.class_distribution} />}</Panel>
        </div>
        <div className="grid gap-4 xl:grid-cols-3">
          <Panel title="Stores" icon={Store}>{!d ? <LoadingState rows={2} /> : <GroupTable rows={d.by_store} keyName="store_id" label="Store" />}</Panel>
          <Panel title="Cameras" icon={Camera}>{!d ? <LoadingState rows={2} /> : <GroupTable rows={d.by_camera} keyName="camera_id" label="Camera" />}</Panel>
          <Panel title="Recent alerts" icon={AlertTriangle} actions={<Link href="/alerts" className="text-[12px] text-info hover:underline">All alerts</Link>}>
            {!d ? <LoadingState rows={2} /> : d.recent_alerts.length === 0 ? <EmptyState compact title="No litter alerts" /> :
              <ul>{d.recent_alerts.slice(0, 5).map((a) => <AlertRow key={a.id} a={a} />)}</ul>}
          </Panel>
        </div>
      </>)}
    </div>
  )
}
