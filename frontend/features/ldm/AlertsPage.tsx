'use client'

// Alerts: one alert per screenshot with validated litter (GET /api/alerts), newest first. Clean screenshots and
// screenshots that could not be analysed never raise an alert.
import { useEffect, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import { LdmApi, type Filters } from '../../api/ldm'
import { useQuery } from '../../hooks/useQuery'
import { num } from '../../lib/format'
import { Button, PageHeader, Panel } from '../../components/ui/primitives'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'
import { AlertRow, FilterBar } from './DashboardPage'

const PAGE = 50

export default function AlertsPage() {
  const [f, setF] = useState<Filters>({})
  const [offset, setOffset] = useState(0)
  useEffect(() => setOffset(0), [JSON.stringify(f)]) // eslint-disable-line react-hooks/exhaustive-deps
  const q = useQuery(`ldm:alerts:${JSON.stringify(f)}:${offset}`, () => LdmApi.alerts({ ...f, limit: PAGE, offset }), { poll: 30000 })
  const d = q.data
  return (
    <div className="flex flex-col gap-4">
      <PageHeader title="Alerts" description="Screenshots with validated litter on the monitored pavement." />
      <FilterBar f={f} setF={setF} options={d?.options} />
      <Panel title={d ? `${num(d.total)} alert${d.total === 1 ? '' : 's'}` : 'Alerts'} icon={AlertTriangle}>
        {q.error && !d ? <ErrorState error={q.error} onRetry={q.refetch} compact /> : !d ? <LoadingState rows={4} /> :
          d.alerts.length === 0 ? <EmptyState compact icon={AlertTriangle} title="No litter alerts" body="Analyses with validated litter appear here." /> : (<>
            <ul>{d.alerts.map((a) => <AlertRow key={a.id} a={a} />)}</ul>
            {d.total > PAGE && (
              <div className="mt-3 flex items-center justify-end gap-2 text-[12px] text-fg-3">
                {offset + 1}–{Math.min(offset + PAGE, d.total)} of {d.total}
                <Button size="sm" variant="ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</Button>
                <Button size="sm" variant="ghost" disabled={offset + PAGE >= d.total} onClick={() => setOffset(offset + PAGE)}>Next</Button>
              </div>
            )}
          </>)}
      </Panel>
    </div>
  )
}
