'use client'

// Analysis (the opening page), styled like the Uniform Detection app's analysis box, for litter:
//   Captured date (today by default) -> one large drop area for an image or a video (file-type chips) -> "Check for
//   litter". An image goes to the image analysis, a video to the video analysis (up to 12 clear moments) - both on
//   the server. The result: one banner ("Litter found: 3 items" / "No litter found"), then the checked pictures with
//   the boxes and "Litter N" tags drawn by the server; for a video every moment has a "Litter found" / "Clean" badge.
// Below: the pictures captured on a chosen day (today first). URL state: ?job=<id> (survives reloads).
import { usePathname, useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, CircleHelp, FileVideo, ImageIcon, Loader2, RotateCcw, ScanSearch, ShieldCheck, Upload } from 'lucide-react'
import { Api } from '../../api/endpoints'
import { LdmApi } from '../../api/ldm'
import type { SampledFrame, SampledJob } from '../../api/sampledTypes'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { validateVideo } from '../../lib/autoAnalysis'
import { cx } from '../../lib/format'
import { Modal } from '../../components/ui/overlay'
import { validateImage } from '../sampled/ImageAnalysis'
import { isActive } from '../sampled/shared'
import { OutcomeChip, PageTitle, Picture, Section, formatWhen, plainOutcome, today } from './common'

const IMAGE_TYPES = ['JPG', 'JPEG', 'PNG', 'WEBP']
const VIDEO_TYPES = ['MP4', 'MOV', 'AVI', 'MKV', 'WEBM']
const IMAGE_EXT = IMAGE_TYPES.map((t) => `.${t.toLowerCase()}`)
const VIDEO_EXT = VIDEO_TYPES.map((t) => `.${t.toLowerCase()}`)
const ACCEPT = [...IMAGE_EXT, ...VIDEO_EXT, 'image/jpeg', 'image/png', 'image/webp', 'video/mp4', 'video/quicktime',
  'video/x-msvideo', 'video/x-matroska', 'video/webm'].join(',')
const ext = (name: string) => (name.includes('.') ? name.slice(name.lastIndexOf('.')).toLowerCase() : '')
const items = (n: number) => `${n} item${n === 1 ? '' : 's'}`
const sizeText = (b: number) => (b >= 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`)

/** Validated litter on one checked picture. */
const litterOn = (f: SampledFrame) => f.litter_count ?? f.detections?.length ?? 0

// ---------------------------------------------------------------- choose + send a file
function CheckForm({ onJob }: { onJob: (id: string) => void }) {
  const input = useRef<HTMLInputElement>(null)
  const running = useRef(false)                       // a doubled click sends once
  const [day, setDay] = useState(today)
  const [file, setFile] = useState<File | null>(null)
  const [over, setOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const pick = (f?: File | null) => {
    if (!f) return
    const isImage = IMAGE_EXT.includes(ext(f.name))
    const isVideo = VIDEO_EXT.includes(ext(f.name))
    const bad = !isImage && !isVideo
      ? `“${f.name}” is not an image or video we can check. Please choose a ${[...IMAGE_TYPES, ...VIDEO_TYPES].join(', ')} file.`
      : isImage ? validateImage(f) : validateVideo(f)
    setError(bad)
    setFile(bad ? null : f)
  }

  const send = async () => {
    if (!file || running.current) return
    running.current = true
    setBusy(true)
    setError(null)
    try {
      const isImage = IMAGE_EXT.includes(ext(file.name))
      const r = isImage ? await Api.imageAnalyze(file, day) : await Api.sampledAutoUpload(file, day)
      invalidate('sampled:')
      onJob(r.job_id)
    } catch (e) {
      setError(`We could not send “${file.name}”. Please try again. (${(e as Error).message})`)
    } finally { running.current = false; setBusy(false) }
  }

  if (busy) return <Working text={`Sending “${file?.name ?? 'your file'}”…`} sub="Please keep this page open." />
  const isVideo = !!file && VIDEO_EXT.includes(ext(file.name))
  return (
    <div className="flex flex-col gap-4">
      <label className="flex w-fit flex-col gap-1.5">
        <span className="text-[14px] font-medium text-fg-2">Captured date</span>
        <input type="date" value={day} max={today()} onChange={(e) => setDay(e.target.value || today())}
          className="h-11 rounded-xl border border-line-strong bg-panel px-3 text-[15px] text-fg [color-scheme:inherit]" />
      </label>
      <div role="button" tabIndex={0} aria-label="Drop image or video here, or click to choose"
        onClick={() => input.current?.click()}
        onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.current?.click() } }}
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]) }}
        className={cx('flex min-h-[320px] cursor-pointer flex-col items-center justify-center gap-4 rounded-2xl border-2 border-dashed px-6 py-8 text-center transition-colors',
          over ? 'border-info bg-info-bg' : file ? 'border-fg-3 bg-panel-2' : 'border-line-strong bg-panel hover:border-info hover:bg-panel-2')}>
        {file ? (
          <>
            {isVideo ? <FileVideo className="size-14 text-info" aria-hidden /> : <ImageIcon className="size-14 text-info" aria-hidden />}
            <span className="max-w-full truncate text-2xl font-semibold text-fg">{file.name}</span>
            <span className="text-[15px] text-fg-2">{isVideo ? 'Video' : 'Image'} · {sizeText(file.size)} · click to choose another file</span>
          </>
        ) : (
          <>
            <Upload className="size-14 text-info" aria-hidden />
            <span className="text-2xl font-semibold text-fg">Drop image or video here, or click to choose</span>
          </>
        )}
        <span className="flex flex-wrap justify-center gap-2" aria-label="File types">
          {[...IMAGE_TYPES, ...VIDEO_TYPES].map((t) => (
            <span key={t} className="rounded-md border border-line-strong bg-panel-2 px-2.5 py-1 font-mono text-[12px] font-semibold tracking-wide text-fg-2">{t}</span>
          ))}
        </span>
        <input ref={input} type="file" accept={ACCEPT} className="hidden"
          onChange={(e) => { pick(e.target.files?.[0]); e.target.value = '' }} />
      </div>
      <button type="button" onClick={() => void send()} disabled={!file}
        className="inline-flex h-14 w-full items-center justify-center gap-2.5 rounded-xl bg-info text-[18px] font-semibold text-on-accent shadow-[var(--glow)] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40">
        <ScanSearch className="size-5" aria-hidden />Check for litter
      </button>
      {error && <ErrorBox message={error} />}
    </div>
  )
}

function Working({ text, sub }: { text: string; sub?: string }) {
  return (
    <div role="status" aria-live="polite" className="flex min-h-[320px] flex-col items-center justify-center gap-5 rounded-2xl border border-line bg-panel px-6 text-center">
      <Loader2 className="size-12 animate-spin text-info" aria-hidden />
      <span className="text-2xl font-semibold text-fg">{text}</span>
      {sub && <span className="text-[15px] text-fg-3">{sub}</span>}
    </div>
  )
}

function ErrorBox({ message }: { message: string }) {
  return <p role="alert" className="rounded-xl border-2 border-crit/50 bg-crit-bg px-5 py-4 text-lg font-semibold text-crit">{message}</p>
}

// ---------------------------------------------------------------- result of one file
const WORKING: Record<string, string> = {
  UPLOADING: 'Sending your file…', QUEUED: 'Waiting to start…', PROCESSING: 'Checking for litter…',
  EXTRACTING_SCREENSHOTS: 'Taking pictures from the video…', RUNNING_DETECTION: 'Checking for litter…',
  GENERATING_REPORT: 'Saving the result…',
}

function Banner({ tone, children }: { tone: 'litter' | 'clean' | 'error'; children: React.ReactNode }) {
  const m = tone === 'litter' ? { box: 'border-crit/50 bg-crit-bg', text: 'text-crit', icon: AlertTriangle }
    : tone === 'clean' ? { box: 'border-ok/50 bg-ok-bg', text: 'text-ok', icon: ShieldCheck }
      : { box: 'border-warn/50 bg-warn-bg', text: 'text-warn', icon: CircleHelp }
  return (
    <div role="status" aria-live="polite" className={cx('flex items-center gap-4 rounded-xl border-2 px-6 py-5', m.box)}>
      <m.icon className={cx('size-11 shrink-0', m.text)} aria-hidden />
      <span className={cx('text-2xl font-bold tracking-tight md:text-3xl', m.text)}>{children}</span>
    </div>
  )
}

/** Plain reason of an invalid picture: the backend's "invalid image - <reason>" text, else unreadable. */
function invalidReason(error: string | null | undefined): string {
  const e = (error ?? '').trim()
  return e.startsWith('invalid image - ') ? e.slice('invalid image - '.length) : 'the file could not be opened or read'
}

function MomentBadge({ outcome }: { outcome: string | null | undefined }) {
  if (outcome !== 'LITTER_DETECTED' && outcome !== 'NO_LITTER_DETECTED') {
    return <span className="inline-flex items-center gap-1.5 rounded-md border border-warn/50 bg-warn-bg px-2.5 py-1 text-[15px] font-semibold text-warn"><CircleHelp className="size-4" aria-hidden />Invalid</span>
  }
  return outcome === 'LITTER_DETECTED'
    ? <span className="inline-flex items-center gap-1.5 rounded-md border border-crit/50 bg-crit-bg px-2.5 py-1 text-[15px] font-semibold text-crit"><AlertTriangle className="size-4" aria-hidden />Litter found</span>
    : <span className="inline-flex items-center gap-1.5 rounded-md border border-ok/50 bg-ok-bg px-2.5 py-1 text-[15px] font-semibold text-ok"><ShieldCheck className="size-4" aria-hidden />Clean</span>
}

function JobResult({ job, onNew }: { job: SampledJob; onNew: () => void }) {
  const [open, setOpen] = useState<number | null>(null)
  const image = job.kind === 'image'
  const working = job.state === 'queued' || job.state === 'running'
  const status = job.state === 'done' ? job.summary?.overall_analysis_status : 'ERROR'
  const outcome = plainOutcome(status)
  const frames = job.frames.filter((f) => f.annotated_url || f.status !== 'planned')
  const most = Math.max(0, ...frames.map(litterOn))
  const shown = frames.find((f) => f.idx === open)

  if (working) {
    return <Working text={WORKING[job.lifecycle] ?? 'Checking for litter…'}
      sub={image ? 'This usually takes a few seconds.' : 'Videos can take a minute or two.'} />
  }
  return (
    <div className="flex flex-col gap-4">
      {outcome === 'litter' ? <Banner tone="litter">Litter found: {items(most || 1)}</Banner>
        : outcome === 'clean' ? <Banner tone="clean">No litter found</Banner>
          : <Banner tone="error">Invalid {image ? 'image' : 'video'}: not checked for litter</Banner>}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <span className="min-w-0 truncate text-[15px] font-medium text-fg">{job.video_name ?? (image ? 'Your image' : 'Your video')}</span>
        <button type="button" onClick={onNew}
          className="inline-flex h-11 items-center gap-2 rounded-xl bg-info px-5 text-[15px] font-semibold text-on-accent shadow-[var(--glow)] hover:opacity-90">
          <RotateCcw className="size-4" aria-hidden />Check another file</button>
      </div>
      {outcome === 'error' && (
        <p className="text-[15px] text-fg-2">
          {image
            ? <>This picture cannot be used: {invalidReason(frames[0]?.error ?? job.summary?.errors?.[0]?.error)}. Please retake it with a clean, uncovered lens, steady and in good light, showing the full area around the shop.</>
            : <>No moment of this video could be used (camera covered, blurred, too dark or too bright, or not readable). Please check the camera and try another recording.</>}
        </p>
      )}
      {!image && frames.length > 0 && <p className="text-[17px] font-medium text-fg">We checked {frames.length} moment{frames.length === 1 ? '' : 's'} from your video</p>}
      {frames.length > 0 && (
        <div className={cx('grid gap-4', !image && 'md:grid-cols-2')}>
          {frames.map((f) => (
            <figure key={f.idx} className="flex flex-col overflow-hidden rounded-xl border border-line bg-panel">
              <Picture src={f.annotated_url} alt={image ? 'Checked image with litter marked' : `Moment ${f.idx} of the video with litter marked`}
                className={cx('w-full rounded-none', image ? 'max-h-[75vh] aspect-video' : 'aspect-video')}
                onOpen={f.annotated_url ? () => setOpen(f.idx) : undefined} />
              {!image && (                                   // an image's result is the banner above
                <figcaption className="flex flex-wrap items-center gap-3 px-4 py-3">
                  <span className="text-xl font-semibold text-fg">Moment {f.idx}</span>
                  <MomentBadge outcome={f.outcome} />
                </figcaption>
              )}
            </figure>
          ))}
        </div>
      )}
      <Modal open={!!shown} onClose={() => setOpen(null)} title={image ? 'Checked image' : `Moment ${shown?.idx ?? ''}`} width="w-[min(1100px,96vw)]">
        {shown && <Picture src={shown.annotated_url} alt="Checked picture, enlarged" className="max-h-[75vh] w-full aspect-video" />}
      </Modal>
    </div>
  )
}

// ---------------------------------------------------------------- captured images of a day
function CapturedImages({ onOpen }: { onOpen: (jobId: string) => void }) {
  const [day, setDay] = useState(today)
  const q = useQuery(`results:captured:${day}`, () => LdmApi.checks({ date_from: day, date_to: day, limit: 60 }), { poll: 20000 })
  const rows = q.data?.rows ?? []
  return (
    <Section title="Captured images"
      actions={
        <label className="flex items-center gap-3 text-[15px] text-fg-2">
          Date
          <input type="date" value={day} max={today()} onChange={(e) => setDay(e.target.value || today())}
            className="h-11 rounded-xl border border-line-strong bg-panel-2 px-3 text-[15px] text-fg [color-scheme:inherit]" />
          {day !== today() && <button type="button" onClick={() => setDay(today())} className="text-[15px] font-medium text-fg underline-offset-4 hover:underline">Today</button>}
        </label>
      }>
      {q.error && !q.data ? <p className="text-[15px] text-crit">We could not load the images. Please refresh the page.</p>
        : !q.data ? <div className="grid grid-cols-2 gap-4 md:grid-cols-4">{[0, 1, 2, 3].map((i) => <div key={i} className="skeleton aspect-video rounded-lg" />)}</div>
        : rows.length === 0 ? <p className="py-8 text-center text-[16px] text-fg-3">No images were captured {day === today() ? 'today' : `on ${formatWhen(day)}`}.</p>
        : (
          <ul className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-4">
            {rows.map((r) => (
              <li key={`${r.job_id}:${r.idx}`} className="flex flex-col gap-2">
                <Picture src={r.image_url} alt={`Captured image, ${formatWhen(r.timestamp)}`} className="aspect-video w-full" fit="cover" onOpen={() => onOpen(r.job_id)} />
                <OutcomeChip status={r.detection_status} className="self-start text-[13px]" />
                <span className="text-[14px] text-fg-3">{formatWhen(r.timestamp, { timeOnly: true }) || formatWhen(r.timestamp)}</span>
              </li>
            ))}
          </ul>
        )}
    </Section>
  )
}

// ---------------------------------------------------------------- page
export default function AnalysisPage() {
  const params = useSearchParams()
  const router = useRouter()
  const pathname = usePathname()
  const jobId = params.get('job')
  const go = (id: string | null) => {
    router.replace(id ? `${pathname}?job=${encodeURIComponent(id)}` : pathname, { scroll: false })
    document.getElementById('main')?.scrollTo({ top: 0, behavior: 'smooth' })
  }
  const [polling, setPolling] = useState(true)
  const job = useQuery(jobId ? `sampled:job:${jobId}` : null, () => Api.sampledJob(jobId!), { poll: polling ? 1500 : undefined })
  const j = job.data && (job.data.id === jobId || job.data.analysis_id === jobId) ? job.data : undefined
  useEffect(() => { setPolling(!j || isActive(j.state)) }, [j?.state]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (j && !isActive(j.state)) invalidate('results:') }, [j?.state]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-6">
      <PageTitle title="Analysis" />
      {jobId ? (
        j ? <JobResult job={j} onNew={() => go(null)} />
          : job.error ? (
            <div className="flex flex-col items-start gap-4">
              <ErrorBox message="We could not find this result." />
              <button type="button" onClick={() => go(null)} className="inline-flex h-11 items-center rounded-xl bg-info px-5 text-[15px] font-semibold text-on-accent">Check a new file</button>
            </div>
          ) : <Working text="Loading…" />
      ) : (
        <CheckForm onJob={(id) => go(id)} />
      )}
      <CapturedImages onOpen={(id) => go(id)} />
    </div>
  )
}
