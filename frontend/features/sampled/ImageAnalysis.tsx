'use client'

// Image Analysis (S3 app): drop one image -> the same analysis as one video screenshot (existing detector, pavement
// ROI, shadow / false-positive suppression) -> analysed image, individual CSV and the cumulative complete CSV in S3.
// Only the file is sent: the store comes from the server configuration (default_store) and the Captured Date is the
// analysis date assigned automatically (IST). The server returns a one-screenshot job, shown with the job view of
// Video Analysis. URL state: ?job=<id> (survives reloads; the job runs on the server and is rebuilt from S3).
import { usePathname, useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useRef, useState } from 'react'
import { ImageIcon } from 'lucide-react'
import { Api } from '../../api/endpoints'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { Button, PageHeader, Panel } from '../../components/ui/primitives'
import { ErrorState, LoadingState } from '../../components/ui/states'
import { DropZone } from '../detection/common'
import { AutoJobView } from './AutoAnalysis'
import { CapturedDateField, useCapturedDate } from './CapturedDate'
import { isActive } from './shared'

const ACCEPT = 'image/jpeg,image/png,image/webp,image/bmp,.jpg,.jpeg,.png,.webp,.bmp'
const EXTS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
const MAX_MB = 25

export function validateImage(f: File): string | null {
  const ext = f.name.includes('.') ? f.name.slice(f.name.lastIndexOf('.')).toLowerCase() : ''
  if (!EXTS.includes(ext)) return `Unsupported file type “${ext || f.name}”. Use ${EXTS.join(', ')}.`
  if (f.size === 0) return 'The file is empty.'
  if (f.size > MAX_MB * 1024 * 1024) return `The image is larger than ${MAX_MB} MB.`
  return null
}

function ImageUpload({ onJob }: { onJob: (id: string) => void }) {
  const captured = useCapturedDate()
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<Error | null>(null)
  const running = useRef(false)                    // a doubled drop event uploads once

  const drop = async (f: File) => {
    if (running.current) return
    const bad = validateImage(f)
    setError(bad ? new Error(bad) : null)
    if (bad) return
    running.current = true
    setBusy(f.name)
    try {
      const r = await Api.imageAnalyze(f)
      invalidate('sampled:')
      onJob(r.job_id)
    } catch (e) { setError(e as Error) } finally { running.current = false; setBusy(null) }
  }

  return (
    <Panel title="Upload image" icon={ImageIcon}>
      <div className="flex flex-col gap-3">
        <CapturedDateField value={captured.display} />
        {busy ? (
          <div className="flex min-h-[320px] flex-col items-center justify-center gap-3 rounded-xl border border-line bg-panel-2/50 p-6 text-center" aria-live="polite">
            <div className="h-1.5 w-56 overflow-hidden rounded-full bg-panel"><div className="h-full w-1/3 animate-pulse rounded-full bg-info" /></div>
            <p className="text-[13px] font-medium text-fg">Uploading “{busy}”…</p>
          </div>
        ) : (
          <DropZone accept={ACCEPT} onFile={(f) => { void drop(f) }} label="Drag and drop a CCTV image here" hint={`JPEG, PNG, WebP or BMP · up to ${MAX_MB} MB`} />
        )}
        {error && <ErrorState error={error} title="Image not analysed" compact />}
      </div>
    </Panel>
  )
}

export default function ImageAnalysisPage() {
  const params = useSearchParams()
  const router = useRouter()
  const pathname = usePathname()
  const jobId = params.get('job')
  const go = (id: string | null) => router.replace(id ? `${pathname}?job=${encodeURIComponent(id)}` : pathname, { scroll: false })
  const [polling, setPolling] = useState(true)
  const job = useQuery(jobId ? `sampled:job:${jobId}` : null, () => Api.sampledJob(jobId!), { poll: polling ? 1500 : undefined })
  const j = job.data?.id === jobId ? job.data : undefined
  useEffect(() => { setPolling(!j || isActive(j.state)) }, [j?.state]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="flex flex-col gap-4">
      <PageHeader title="Image Analysis" />
      {jobId ? (
        j ? <AutoJobView job={j} onNew={() => go(null)} />
          : job.error ? <Panel><ErrorState error={job.error} onRetry={job.refetch} action={<Button onClick={() => go(null)}>New analysis</Button>} /></Panel>
            : <Panel><LoadingState rows={5} /></Panel>
      ) : (
        <ImageUpload onJob={(id) => go(id)} />
      )}
    </div>
  )
}
