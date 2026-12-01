'use client'

// Image Analysis (S3 app): one image + its capture date -> the same analysis as one video screenshot (existing
// detector, pavement ROI, shadow / false-positive suppression) -> analysed image, individual CSV and the cumulative
// complete CSV stored in S3. The server returns a one-screenshot job, shown with the Video Analysis job view.
// URL state: ?job=<id> (survives reloads; the job runs on the server and is rebuilt from S3 after a restart).
import { usePathname, useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useState } from 'react'
import { ImageIcon, Info, Play, RotateCcw } from 'lucide-react'
import { Api } from '../../api/endpoints'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { DEFAULTS_KEY, cleanDefaults, type UploadDefaults } from '../../lib/autoAnalysis'
import { Button, Field, Input, PageHeader, Panel } from '../../components/ui/primitives'
import { ErrorState, LoadingState } from '../../components/ui/states'
import { DropZone, FileInfo, fileExt, fileSize } from '../detection/common'
import { StoreCameraSelect } from '../stores/StoreCameraSelect'
import { AutoJobView } from './AutoAnalysis'
import { isActive } from './shared'

const ACCEPT = 'image/jpeg,image/png,image/webp,image/bmp,.jpg,.jpeg,.png,.webp,.bmp'
const EXTS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
const MAX_MB = 25

function readDefaults(): UploadDefaults {
  try { return cleanDefaults(JSON.parse(window.localStorage.getItem(DEFAULTS_KEY) ?? 'null')) } catch { return cleanDefaults(null) }
}

/** The capture date (required) + optional time -> the form value: YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS]. */
export function captureValue(date: string, time: string): string {
  return date ? (time ? `${date}T${time}` : date) : ''
}

export function validateImage(f: File): string | null {
  const ext = f.name.includes('.') ? f.name.slice(f.name.lastIndexOf('.')).toLowerCase() : ''
  if (!EXTS.includes(ext)) return `Unsupported file type “${ext || f.name}”. Use ${EXTS.join(', ')}.`
  if (f.size === 0) return 'The file is empty.'
  if (f.size > MAX_MB * 1024 * 1024) return `The image is larger than ${MAX_MB} MB.`
  return null
}

function ImageUpload({ onJob }: { onJob: (id: string) => void }) {
  const [file, setFile] = useState<File | null>(null)
  const [src, setSrc] = useState<string | null>(null)
  const [dims, setDims] = useState<[number, number] | null>(null)
  const [date, setDate] = useState('')
  const [time, setTime] = useState('')
  const [who, setWho] = useState<UploadDefaults>({ camera_id: '', store_id: '' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Error | null>(null)
  useEffect(() => { setWho(readDefaults()) }, [])
  useEffect(() => () => { if (src) URL.revokeObjectURL(src) }, [src])

  const pick = (f: File) => {
    const bad = validateImage(f)
    setError(bad ? new Error(bad) : null)
    if (bad) return
    const u = URL.createObjectURL(f)
    setFile(f); setSrc(u); setDims(null)
    const im = new Image()
    im.onload = () => setDims([im.naturalWidth, im.naturalHeight])
    im.src = u
  }
  const clear = () => { setFile(null); setSrc(null); setDims(null); setError(null) }
  const run = async () => {
    if (!file || !date) return
    setBusy(true); setError(null)
    try {
      try { window.localStorage.setItem(DEFAULTS_KEY, JSON.stringify(cleanDefaults(who))) } catch { /* not remembered */ }
      const r = await Api.imageAnalyze(file, { capture_date: captureValue(date, time), ...cleanDefaults(who) })
      invalidate('sampled:')
      onJob(r.job_id)
    } catch (e) { setError(e as Error) } finally { setBusy(false) }
  }

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
      <Panel title={file ? file.name : 'Image'} icon={ImageIcon} subtitle="Choose an image, enter its capture date, then analyse"
        actions={file ? <Button size="sm" variant="ghost" icon={RotateCcw} onClick={clear} disabled={busy}>Clear</Button> : undefined}>
        <div className="flex flex-col gap-3">
          {!file ? (
            <DropZone accept={ACCEPT} onFile={pick} label="Drag and drop a CCTV image here" hint={`JPEG, PNG, WebP or BMP · up to ${MAX_MB} MB`} />
          ) : (<>
            <div className="relative aspect-video overflow-hidden rounded-md bg-video">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              {src && <img src={src} alt="Selected image" className="size-full object-contain" />}
            </div>
            <FileInfo items={[['File name', file.name], ['Size', fileSize(file.size)], ['Format', fileExt(file)], ['Resolution', dims ? `${dims[0]} × ${dims[1]}px` : '—']]} />
          </>)}
          <div className="flex flex-col gap-3 rounded-lg border border-line px-3 py-3">
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="Capture date (required)" hint="The day the picture was recorded (India time).">
                <Input type="date" value={date} disabled={busy} onChange={(e) => setDate(e.target.value)} aria-label="Capture date" required />
              </Field>
              <Field label="Capture time (optional)" hint="Empty: only the date is recorded, and the remark says so.">
                <Input type="time" step={1} value={time} disabled={busy || !date} onChange={(e) => setTime(e.target.value)} aria-label="Capture time" />
              </Field>
            </div>
            <p className="text-[12.5px] text-fg-2">Camera and store (optional; shared with Video Analysis). Without a store, the configured default store is used.</p>
            <StoreCameraSelect columns={2} value={who} onChange={(v) => setWho(v)} disabled={busy} />
          </div>
          {error && <ErrorState error={error} title="Image not analysed" compact />}
          <Button variant="primary" icon={Play} disabled={!file || !date} loading={busy} onClick={run} className="self-start">Analyse image</Button>
        </div>
      </Panel>
      <Panel title="What happens" icon={Info}>
        <ol className="flex flex-col gap-3 text-[13px] text-fg-2">
          {[
            'The monitored pavement (ROI) is found in the image, exactly as for a video screenshot.',
            'The litter model analyses the whole image; only litter on the pavement counts. Shadows and surface patterns are rejected.',
            'The original and annotated image, the confirmed litter, classes and confidence scores appear here.',
            'The analysed image and its CSV are stored in S3, and the image is added to the cumulative complete CSV.',
          ].map((t, i) => (
            <li key={i} className="flex gap-3"><span className="flex size-5 shrink-0 items-center justify-center rounded-full border border-line-strong text-[11px] font-semibold text-fg">{i + 1}</span>{t}</li>
          ))}
        </ol>
        <p className="mt-3 text-[12px] text-fg-3">One analysed image adds one entry to the complete CSV; one video adds four.</p>
      </Panel>
    </div>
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
      <PageHeader title="Image Analysis"
        description="One CCTV image and its capture date: litter is detected on the monitored pavement only; the analysed image and the CSV are stored in S3 automatically." />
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
