'use client'

// Voice Analytics · Weekly Analytics: request totals, fulfilment split, product x period frequency, high unfulfilled demand.
import { useMemo, useState } from 'react'
import { CalendarRange, CheckCircle2, CircleHelp, Flame, ShoppingCart, Users, XCircle } from 'lucide-react'
import { VoiceApi } from '../../api/voice'
import type { WeeklyProduct, WeeklyReport } from '../../api/voiceTypes'
import { useQuery } from '../../hooks/useQuery'
import { lastWeeksRange, periodLabel, pivot } from '../../lib/voice'
import { Badge, Field, Input, Panel, Segmented } from '../../components/ui/primitives'
import { BarList, Legend, LineChart, StackBar } from '../../components/ui/charts'
import { KpiCard } from '../../components/ui/kpi'
import { DataTable, type Column } from '../../components/ui/table'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'
import { DemoNotice, Note, VoicePage } from './shared'

const COLORS = { fulfilled: 'var(--ok)', not_fulfilled: 'var(--crit)', unknown: 'var(--fg-3)' }

export default function VoiceWeeklyPage() {
  return (
    <VoicePage title="Weekly Analytics" description="Inventory demand heard in conversations: how often each product was requested, and how often it could not be supplied.">
      {(store) => <Weekly store={store} />}
    </VoicePage>
  )
}

function Weekly({ store }: { store: string }) {
  const [granularity, setGranularity] = useState<'week' | 'day'>('week')
  const [range, setRange] = useState(lastWeeksRange(8))
  const f = { ...range, granularity }
  const q = useQuery(`voice:weekly:${store}:${JSON.stringify(f)}`, () => VoiceApi.weekly(store, f), { poll: 60000 })
  return (
    <div className="flex flex-col gap-4">
      <Panel>
        <div className="flex flex-wrap items-end gap-3">
          <Field label="View"><Segmented label="Granularity" value={granularity} onChange={setGranularity}
            options={[{ value: 'week', label: 'Weekly' }, { value: 'day', label: 'Daily' }]} /></Field>
          <Field label="From" htmlFor="wk-from"><Input id="wk-from" type="date" value={range.from} onChange={(e) => setRange((r) => ({ ...r, from: e.target.value }))} /></Field>
          <Field label="To" htmlFor="wk-to"><Input id="wk-to" type="date" value={range.to} onChange={(e) => setRange((r) => ({ ...r, to: e.target.value }))} /></Field>
          <div className="flex gap-1.5 pb-0.5">
            {[1, 4, 8].map((w) => (
              <button key={w} onClick={() => setRange(lastWeeksRange(w))} className="h-7 rounded-md border border-line px-2 text-xs text-fg-2 hover:bg-hover">
                {w === 1 ? 'This week' : `Last ${w} weeks`}
              </button>
            ))}
          </div>
        </div>
      </Panel>
      {q.error && !q.data ? <ErrorState error={q.error} onRetry={q.refetch} compact />
        : !q.data ? <LoadingState rows={6} />
        : q.data.totals.requests === 0 ? <EmptyState icon={CalendarRange} title="No product requests in this range" body="Analysed recordings with customer product requests will appear here." />
        : <Report r={q.data} />}
    </div>
  )
}

function Report({ r }: { r: WeeklyReport }) {
  const t = r.totals
  const labels = r.series.map((s) => periodLabel(s.period))
  const matrix = useMemo(() => pivot(r.products, r.periods), [r.products, r.periods])
  const columns: Column<WeeklyProduct & { idx: number }>[] = [
    { key: 'p', header: 'Product', cell: (p) => (
      <span className="flex items-center gap-1.5 font-medium text-fg">{p.product}{p.high_unfulfilled_demand && <Badge tone="crit" title={`At least ${r.high_demand_threshold} unfulfilled requests in one week`}>high demand</Badge>}</span>),
      sortValue: (p) => p.product },
    { key: 'n', header: 'Requests', cell: (p) => p.requests, sortValue: (p) => p.requests, align: 'right' },
    { key: 'nf', header: 'Not fulfilled', cell: (p) => <span className={p.not_fulfilled ? 'text-crit' : undefined}>{p.not_fulfilled}</span>, sortValue: (p) => p.not_fulfilled, align: 'right' },
    { key: 'f', header: 'Fulfilled', cell: (p) => p.fulfilled, sortValue: (p) => p.fulfilled, align: 'right' },
    { key: 'u', header: 'Unknown', cell: (p) => p.unknown, sortValue: (p) => p.unknown, align: 'right' },
    ...r.periods.map((per, i) => ({
      key: `per-${per}`, header: periodLabel(per), align: 'right' as const, hideable: true,
      cell: (p: WeeklyProduct & { idx: number }) => {
        const m = matrix[p.idx]
        return m.requests[i] ? <span title={`${m.unfulfilled[i]} not fulfilled (stock)`}>{m.requests[i]}{m.unfulfilled[i] ? <sup className="ml-0.5 text-crit">{m.unfulfilled[i]}</sup> : null}</span> : <span className="text-fg-3">·</span>
      },
      sortValue: (p: WeeklyProduct & { idx: number }) => matrix[p.idx].requests[i],
    })),
  ]
  return (
    <div className="flex flex-col gap-4">
      <DemoNotice show={r.contains_synthetic_demo} what="these numbers" />
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <KpiCard label="Product requests" value={t.requests} sub={`${t.conversations} conversations · ${t.recordings} recordings`} icon={ShoppingCart} tone="info" />
        <KpiCard label="Fulfilled" value={t.fulfilled} sub="purchase heard" icon={CheckCircle2} tone="ok" />
        <KpiCard label="Not fulfilled" value={t.not_fulfilled} sub={`${t.stock_unfulfilled} because unavailable`} icon={XCircle} tone="crit" />
        <KpiCard label="Unknown" value={t.unknown} sub="not enough evidence" icon={CircleHelp} />
        <KpiCard label="Customers (estimate)" value={t.estimated_customers} sub="per-recording speakers" icon={Users} />
      </div>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <Panel title={r.granularity === 'week' ? 'Requests per week' : 'Requests per day'} subtitle={`${r.from} – ${r.to} · ${r.timezone}`}>
          <LineChart ariaLabel="Requests by fulfilment status over time" labels={labels} series={[
            { name: 'Fulfilled', color: COLORS.fulfilled, values: r.series.map((s) => s.fulfilled) },
            { name: 'Not fulfilled', color: COLORS.not_fulfilled, values: r.series.map((s) => s.not_fulfilled) },
            { name: 'Unknown', color: COLORS.unknown, values: r.series.map((s) => s.unknown), dashed: true },
          ]} />
          <div className="mt-2"><Legend items={[{ name: 'Fulfilled', color: COLORS.fulfilled }, { name: 'Not fulfilled', color: COLORS.not_fulfilled }, { name: 'Unknown', color: COLORS.unknown }]} /></div>
          <div className="mt-3"><StackBar parts={[
            { label: 'Fulfilled', value: t.fulfilled, color: COLORS.fulfilled },
            { label: 'Not fulfilled', value: t.not_fulfilled, color: COLORS.not_fulfilled },
            { label: 'Unknown', value: t.unknown, color: COLORS.unknown },
          ]} /></div>
        </Panel>
        <Panel title="High unfulfilled demand" subtitle={`≥ ${r.high_demand_threshold} unavailable requests in one week`} icon={Flame}>
          {r.high_demand.length === 0
            ? <EmptyState title="No product reached the threshold" compact />
            : <BarList color="var(--crit)" data={r.high_demand.map((p) => ({ label: p.product, value: p.peak_unfulfilled_count,
                hint: <span className="pl-1 text-[10.5px] text-fg-3">peak {p.peak_unfulfilled_week ? periodLabel(p.peak_unfulfilled_week) : '—'}</span> }))} />}
        </Panel>
      </div>
      <Panel title="Product-wise frequency" subtitle={`Requests per ${r.granularity}; superscript = not fulfilled because unavailable`} noPad>
        <DataTable rows={r.products.map((p, idx) => ({ ...p, idx }))} columns={columns} rowKey={(p) => p.product_key} dense pageSize={50} />
      </Panel>
      <div className="flex flex-col gap-1">{r.notes.map((n) => <Note key={n}>{n}</Note>)}</div>
    </div>
  )
}
