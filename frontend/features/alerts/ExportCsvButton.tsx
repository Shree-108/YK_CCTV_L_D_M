'use client'

// CSV export (alerts / detections). Downloads through fetch so a failure becomes a short message instead of the
// server's JSON.
// Optional importer format (``importerQuery``): offers the ai_garbage_detection import CSV (9 columns, one row per
// camera check, built by backend/services/garbage_export.py) next to the old table export, which stays available.
// Pages that do not pass ``importerQuery`` render exactly the button they always had.
import { useState } from 'react'
import { Download, type LucideIcon } from 'lucide-react'
import { ApiError, api, downloadFile } from '../../api/client'
import { Button, Select } from '../../components/ui/primitives'
import { useApp } from '../../stores/app'

const stamp = () => new Date().toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '_')

type Format = 'importer' | 'legacy'

export function ExportCsvButton({ table, query, label = 'Export CSV', icon = Download, importerQuery }: {
  table: 'alerts' | 'detections'
  query?: string
  label?: string
  icon?: LucideIcon
  importerQuery?: string
}) {
  const { toast } = useApp()
  const [busy, setBusy] = useState(false)
  const [format, setFormat] = useState<Format>('importer')
  const importer = importerQuery !== undefined && format === 'importer'
  const button = (
    <Button icon={icon} loading={busy}
      title={importer ? 'Download the import-ready checks in the importer CSV format (9 columns)' : `Download ${table} as CSV`}
      onClick={async () => {
        setBusy(true)
        try {
          if (importer) {
            // the day file storage/daily_csv/YYYY-MM-DD.csv: the page's "From" date, else the newest day
            const day = new URLSearchParams(importerQuery).get('date_from') || (await api<{ days: string[] }>('/api/results/daily')).days[0]
            if (!day) throw new ApiError(404, 'No daily CSV exists yet: it is written when a scan finishes.')
            await downloadFile(`/api/results/daily/${day}.csv`, `${day}.csv`)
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
  if (importerQuery === undefined) return button
  return (
    <span className="inline-flex items-center gap-2">
      <Select aria-label="CSV format" className="w-auto" value={format} onChange={(e) => setFormat(e.target.value as Format)}>
        <option value="importer">Importer format (9 columns)</option>
        <option value="legacy">Old format ({table} CSV)</option>
      </Select>
      {button}
    </span>
  )
}
