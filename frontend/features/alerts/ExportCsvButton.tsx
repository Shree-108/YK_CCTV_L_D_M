'use client'

// CSV export (alerts / detections). Downloads through fetch so a failure becomes a short message instead of the
// server's JSON.
// ``document``: the Results page's one Export CSV button - the six-column report (store_id, camera_id, timestamp,
// litter_class, confidence_score, detection_status) of every stored analysis, with the page's filters in ``query``
// (GET /api/results/document.csv, the same serializer as each analysis' report.csv).
// Pages that do not pass ``document`` render exactly the button they always had.
import { useState } from 'react'
import { Download, type LucideIcon } from 'lucide-react'
import { ApiError, downloadFile, reportMissing } from '../../api/client'
import { Button } from '../../components/ui/primitives'
import { useApp } from '../../stores/app'

const stamp = () => new Date().toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '_')

export function ExportCsvButton({ table, query, label = 'Export CSV', icon = Download, document }: {
  table?: 'alerts' | 'detections'
  query?: string
  label?: string
  icon?: LucideIcon
  document?: boolean
}) {
  const { toast } = useApp()
  const [busy, setBusy] = useState(false)
  return (
    <Button icon={icon} loading={busy}
      title={document ? 'Download the CSV report: store_id, camera_id, timestamp, litter_class, confidence_score, detection_status' : `Download ${table} as CSV`}
      onClick={async () => {
        setBusy(true)
        try {
          if (document) {
            const missing = reportMissing(await downloadFile(`${'/api/results/document.csv'}${query ? `?${query}` : ''}`, 'litter_report.csv', true))
            if (missing.length) toast({ tone: 'warn', title: 'CSV exported: some information is missing', body: missing.join(' • ') })
          }
          else await downloadFile(`/api/export/${table}.csv${query ? `?${query}` : ''}`, `${table}_${stamp()}.csv`)
        } catch (e) {
          toast({ tone: 'crit', title: 'Export failed',
                  body: e instanceof ApiError ? e.message : 'The download failed. Please try again.' })
        } finally {
          setBusy(false)
        }
      }}>{label}</Button>
  )
}
