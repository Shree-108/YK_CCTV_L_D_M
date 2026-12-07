'use client'

// The CSV report of one analysis (GET /api/detect/video/{job_id}/report?format=csv; also report.csv in its S3 folder):
// exactly store_id, camera_id, timestamp, litter_class, confidence_score, detection_status. One row per validated
// litter object, one NO_LITTER_DETECTED row (empty class and score) per clean screenshot; screenshots that could not
// be analysed have no row (they are shown as errors on the screenshot cards). One "Download CSV" button.
import { useState } from 'react'
import { Download, FileText } from 'lucide-react'
import { api, downloadFile } from '../../api/client'
import { LdmApi, REPORT_COLUMNS, outcomeInfo } from '../../api/ldm'
import { useQuery } from '../../hooks/useQuery'
import { parseCsv } from '../../lib/csv'
import { className as cls } from '../../lib/format'
import { useApp } from '../../stores/app'
import { Badge, Button, Panel } from '../../components/ui/primitives'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'

export function DashboardTable({ jobId }: { jobId: string }) {
  const { toast } = useApp()
  const [busy, setBusy] = useState(false)
  const path = LdmApi.analysisReportPath(jobId)
  const q = useQuery(`sampled:report:${jobId}`, () => api<string>(path))
  const data = typeof q.data === 'string' ? parseCsv(q.data) : null
  const download = async () => {
    setBusy(true)
    try { await downloadFile(path, `${jobId}_report.csv`, true) } catch (e) { toast({ tone: 'crit', title: 'Download failed', body: (e as Error).message }) } finally { setBusy(false) }
  }
  return (
    <Panel title="CSV report" icon={FileText} subtitle="Validated results only: one row per litter object, one row per clean screenshot"
      actions={<Button size="sm" variant="primary" icon={Download} loading={busy} onClick={download}
        title="store_id, camera_id, timestamp, litter_class, confidence_score, detection_status">Download CSV</Button>}>
      {q.error && !q.data ? <ErrorState error={q.error} onRetry={q.refetch} compact /> : !data ? <LoadingState rows={3} /> :
        data.rows.length === 0 ? <EmptyState compact title="No analysed screenshot" body="Every screenshot of this analysis had an operational error, so the report has no rows." /> : (
          <div className="overflow-x-auto rounded-lg border border-line">
            <table className="w-full border-collapse text-[12px]">
              <thead><tr className="border-b border-line bg-panel-2 text-left">
                {REPORT_COLUMNS.map((c) => <th key={c} className="whitespace-nowrap px-3 py-2 font-mono text-[11px] font-semibold text-fg-3">{c}</th>)}
              </tr></thead>
              <tbody>
                {data.rows.map((r, i) => (
                  <tr key={i} className="border-b border-line/70 last:border-0">
                    {REPORT_COLUMNS.map((c) => (
                      <td key={c} className="whitespace-nowrap px-3 py-2 text-fg-2">
                        {c === 'detection_status' ? <Badge tone={outcomeInfo(r[c]).tone} dot>{r[c]}</Badge>
                          : c === 'litter_class' && r[c] ? <span className="capitalize text-fg">{cls(r[c])}</span>
                          : r[c] ? <span className={c === 'confidence_score' ? 'tabular' : 'font-mono'}>{r[c]}</span>
                          : <span className="text-fg-3" aria-label="empty">—</span>}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
    </Panel>
  )
}
