'use client'

// Zero-click video analysis: drop a video -> upload + automatic analysis (one request) -> live progress ->
// four screenshots (original + annotated), summary and reports. Nothing to click after the drop.
// Logic (validation, duplicate-drop guard, lifecycle, labels) lives in frontend/lib/autoAnalysis.ts (unit-tested).
import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, Check, CircleSlash, Download, FileVideo, ImageIcon, Layers, Loader2, MousePointerClick, RotateCcw, ScanSearch, ShieldCheck, X } from 'lucide-react'
import { url } from '../../api/client'
import { Api } from '../../api/endpoints'
import type { SampledFrame, SampledJob, SampledStage } from '../../api/sampledTypes'
import type { RoiBlock } from '../../api/types'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { cx, dateTime, duration, num, pct } from '../../lib/format'
import {
  LIFECYCLE_STEPS, createAutoUploader, isTerminal, overallLabel, resultsReady,
  screenshotFacts, stepIndex, validateVideo, type Lifecycle,
} from '../../lib/autoAnalysis'
import { useApp } from '../../stores/app'
import { Badge, Button, Panel, type Tone } from '../../components/ui/primitives'
import { MetricCard } from '../../components/ui/kpi'
import { ErrorState } from '../../components/ui/states'
import { DropZone, litterName } from '../detection/common'
import { IdentityBlock } from '../detection/AnalysisOutputs'
import { OUTCOME } from './shared'
import { DashboardTable } from './DashboardTable'
import { CapturedDateField, useCapturedDate } from './CapturedDate'
import { displayDate } from '../../lib/capturedDate'
import { REGION_COLOR, REGION_FILL, RegionOverlay, RegionToggle } from '../../components/vision/Overlay'
import { CalibratePavement } from '../ldm/CalibratePavement'

const ACCEPT = 'video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm,.mkv,.avi,.m4v,.mov,.mp4,.webm'
const LIFECYCLE_TONE: Record<Lifecycle, Tone> = {
  UPLOADING: 'info', QUEUED: 'neutral', PROCESSING: 'warn', EXTRACTING_SCREENSHOTS: 'warn', RUNNING_DETECTION: 'warn',
  GENERATING_REPORT: 'warn', COMPLETED: 'ok', FAILED: 'crit', CANCELLED: 'neutral',
}

/** Where a stopped job got to (for the progress strip of a FAILED / CANCELLED job). */
function stageLifecycle(stage: SampledStage): Lifecycle {
  return stage === 'sampling' ? 'EXTRACTING_SCREENSHOTS'
    : stage === 'analysing' || stage === 'generating_images' ? 'RUNNING_DETECTION'
    : stage === 'generating_csv' ? 'GENERATING_REPORT' : 'PROCESSING'
}

export function LifecycleSteps({ current, stopped }: { current: number; stopped?: 'FAILED' | 'CANCELLED' }) {
  return (
    <ol className="flex flex-wrap items-center gap-x-2 gap-y-1.5" aria-label="Analysis progress">
      {LIFECYCLE_STEPS.map((s, i) => {
        const done = i < current
        const now = i === current
        const halted = now && stopped
        return (
          <li key={s.key} className="flex items-center gap-2" aria-current={now ? 'step' : undefined}>
            <span className={cx('flex size-6 items-center justify-center rounded-full border text-[11px] font-semibold',
              done ? 'border-ok/40 bg-ok-bg text-ok' : halted ? 'border-crit/40 bg-crit-bg text-crit'
                : now ? 'border-info bg-info text-on-accent' : 'border-line-strong text-fg-3')}>
              {done ? <Check className="size-3.5" aria-hidden /> : halted ? <X className="size-3.5" aria-hidden />
                : now ? <Loader2 className="size-3.5 animate-spin" aria-hidden /> : i + 1}
            </span>
            <span className={cx('text-[12.5px]', done || now ? 'font-medium text-fg' : 'text-fg-3')}>{s.label}</span>
            {i < LIFECYCLE_STEPS.length - 1 && <span className="mx-1 hidden h-px w-6 bg-line-strong sm:block" aria-hidden />}
          </li>
        )
      })}
    </ol>
  )
}

// ---------------------------------------------------------------- drop -> upload -> job
// Only the file is sent: the store comes from the server configuration (default_store) and the Captured Date is the
// analysis date assigned automatically (IST). ``onAdvanced`` is kept for the caller's signature (manual flow).
export function AutoUpload({ onJob }: { onJob: (jobId: string) => void; onAdvanced?: () => void }) {
  const { toast } = useApp()
  const health = useQuery('health', Api.health)
  const captured = useCapturedDate()
  const [uploading, setUploading] = useState<string | null>(null)
  const [error, setError] = useState<Error | null>(null)
  const latest = useRef({ limits: health.data?.limits ?? null, onJob })
  latest.current = { limits: health.data?.limits ?? null, onJob }

  // one uploader for the page's lifetime: it is what makes a doubled drop event upload once
  const uploader = useRef<ReturnType<typeof createAutoUploader<File>>>(null)
  if (!uploader.current) {
    uploader.current = createAutoUploader<File>({
      validate: (f) => validateVideo(f, latest.current.limits),
      upload: (f) => Api.sampledAutoUpload(f),
      onStart: (f) => { setError(null); setUploading(f.name) },
      onJob: (id, r) => {
        setUploading(null)
        invalidate('sampled:')
        if (r.duplicate_of_active) toast({ tone: 'warn', title: 'Already being analysed', body: 'This video is already being analysed. Showing that analysis.' })
        latest.current.onJob(id)
      },
      onError: (e) => { setUploading(null); setError(e) },
    })
  }

  const noModel = health.data && !health.data.model
  const exts = (health.data?.limits?.video_extensions ?? ['.mp4', '.mov', '.avi', '.mkv', '.m4v', '.webm']).map((e) => e.slice(1).toUpperCase()).join(', ')

  return (
    <Panel title="Upload video" icon={FileVideo}>
      <div className="flex flex-col gap-3">
        <CapturedDateField value={captured.display} />
        {uploading ? (
          <div className="flex min-h-[320px] flex-col items-center justify-center gap-4 rounded-xl border border-line bg-panel-2/50 p-6 text-center" aria-live="polite">
            <LifecycleSteps current={0} />
            <p className="text-[13px] font-medium text-fg">Uploading “{uploading}”…</p>
          </div>
        ) : (
          <DropZone accept={ACCEPT} onFile={(f) => { void uploader.current!.drop(f) }} label="Drag and drop a CCTV video here"
            hint={`${exts}${health.data?.limits ? ` · up to ${health.data.limits.max_video_mb} MB` : ''}`} />
        )}
        {error && <ErrorState error={error} title="Analysis not started" compact />}
        {noModel && <p className="rounded-md bg-crit-bg px-3 py-2 text-[12.5px] text-crit">No detection model is loaded on the server; videos cannot be analysed.</p>}
      </div>
    </Panel>
  )
}

// ---------------------------------------------------------------- job: progress + results
export function AutoJobView({ job, onNew }: { job: SampledJob; onNew: () => void }) {
  const { toast } = useApp()
  const [cancelling, setCancelling] = useState(false)
  const l = job.lifecycle
  const stopped = l === 'FAILED' || l === 'CANCELLED' ? l : undefined
  const current = stepIndex(l, stopped ? stageLifecycle(job.stage) : undefined)
  const ready = resultsReady(job)
  const s = job.summary
  const jobRoi = job.frames.find((f) => f.roi)?.roi ?? null
  const overall = overallLabel(s?.overall_analysis_status)
  const image = job.kind === 'image'
  const cancel = async () => {
    setCancelling(true)
    try { await Api.sampledCancel(job.id); invalidate(`sampled:job:${job.id}`) } catch (e) { toast({ tone: 'crit', title: 'Could not cancel', body: (e as Error).message }) } finally { setCancelling(false) }
  }
  return (
    <>
      <Panel title={job.video_name ?? (image ? 'Image analysis' : 'Video analysis')} icon={image ? ImageIcon : FileVideo}
        subtitle={[job.analysis_date && `Captured Date ${displayDate(job.analysis_date)}`, job.media && duration(job.media.duration_sec), `started ${dateTime(job.created_at)}`].filter(Boolean).join(' · ')}
        actions={<>
          <Badge tone={LIFECYCLE_TONE[l]} dot>{l.replace(/_/g, ' ')}</Badge>
          {!isTerminal(l) && <Button size="sm" variant="ghost" icon={X} loading={cancelling} onClick={cancel}>Cancel</Button>}
          <Button size="sm" icon={RotateCcw} onClick={onNew}>{image ? 'Analyse another image' : 'Analyse another video'}</Button>
        </>}>
        <div className="flex flex-col gap-3">
          <LifecycleSteps current={current} stopped={stopped} />
          {job.error && (
            <p className="flex gap-2 rounded-md bg-crit-bg px-3 py-2 text-[12.5px] text-crit"><AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden />
              <span>{job.error}{l === 'FAILED' ? ` FAILED: nothing about litter can be concluded from this ${image ? 'image' : 'video'}.` : ''}</span></p>
          )}
          {job.identity && <IdentityBlock identity={job.identity} />}
        </div>
      </Panel>

      {ready && s && (
        <Panel title="Result" icon={Layers} subtitle={s.note}>
          <div className={cx('mb-3 flex items-center gap-3 rounded-lg px-4 py-3 text-[15px] font-semibold',
            overall.tone === 'crit' ? 'bg-crit-bg text-crit' : overall.tone === 'ok' ? 'bg-ok-bg text-ok' : 'bg-warn-bg text-warn')} role="status">
            {overall.tone === 'ok' ? <ShieldCheck className="size-5" aria-hidden /> : <AlertTriangle className="size-5" aria-hidden />}
            {overall.text}{s.overall_analysis_status === 'LITTER_DETECTED' ? ` · ${s.total_objects_detected} object${s.total_objects_detected === 1 ? '' : 's'}` : ''}
          </div>
          <div className="grid grid-cols-2 gap-2.5 md:grid-cols-4">
            <MetricCard label="Validated litter objects" value={num(s.total_objects_detected)} tone={s.total_objects_detected ? 'crit' : undefined}
              hint={image ? 'on the monitored pavement' : 'all screenshots, monitored pavement'} />
            <MetricCard label={image ? 'Image' : 'Screenshots with litter'} value={image ? (s.screenshots_litter ? 'litter' : s.screenshots_clean ? 'clean' : '—') : `${s.screenshots_litter} of ${s.screenshots_planned}`}
              tone={s.screenshots_litter ? 'crit' : undefined} />
            <MetricCard label={image ? 'Analysed' : 'Clean screenshots'} value={image ? (s.screenshots_analysed ? 'yes' : 'no') : `${s.screenshots_clean} of ${s.screenshots_planned}`} tone={s.screenshots_clean ? 'ok' : undefined} />
            <MetricCard label="Analysis duration" value={typeof s.processing_duration_seconds === 'number' ? `${num(s.processing_duration_seconds, 1)} s` : '—'} />
          </div>
          {s.screenshots_error > 0 && (
            <div className="mt-3 rounded-md border border-warn/40 bg-warn-bg px-3 py-2 text-[12.5px] text-fg" role="status">
              <div className="font-medium text-warn">{s.screenshots_error} {image ? 'image' : `screenshot${s.screenshots_error === 1 ? '' : 's'}`} not analysed (operational error, not counted as clean)</div>
              <ul className="mt-1 flex flex-col gap-0.5 text-fg-2">{s.errors.map((e) => <li key={e.idx}>{image ? '' : `#${e.idx}: `}{e.error ?? e.error_type}</li>)}</ul>
            </div>
          )}
        </Panel>
      )}

      {job.frames.some((f) => f.status !== 'planned') && (
        <Panel title={image ? 'Image' : 'Four screenshots'} icon={ScanSearch}
          subtitle={ready ? 'Original (with the monitored pavement) and annotated: only validated litter is boxed' : image ? 'The image appears when it has been analysed' : 'Screenshots appear as they are analysed'}
          actions={jobRoi?.applied ? <RegionToggle /> : undefined}>
          {jobRoi && <div className="mb-3"><PavementNotice roi={jobRoi} /></div>}
          <div className={cx('grid gap-3', !image && 'lg:grid-cols-2')}>
            {job.frames.map((f) => <AutoFrameCard key={f.idx} frame={f} done={isTerminal(l)} image={image}
              jobId={job.analysis_id ?? job.id} cameraId={job.camera_id ?? jobRoi?.camera_id ?? null} />)}
          </div>
        </Panel>
      )}

      {ready && job.state === 'done' && <DashboardTable jobId={job.id} />}
    </>
  )
}

/** Monitored pavement of the analysis: calibrated camera polygon, or the automatic region (and why it failed). */
export function PavementNotice({ roi }: { roi: RoiBlock }) {
  const calibrated = roi.source === 'manual' || roi.source === 'sam_click'
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-md border border-line bg-panel-2 px-3 py-2 text-[12px]" role="status">
      <span className="inline-block size-2.5 rounded-sm" style={{ background: REGION_FILL, outline: `2px solid ${REGION_COLOR}` }} aria-hidden />
      <span className="font-medium text-fg">Monitored pavement</span>
      {roi.applied && calibrated && <Badge tone="ok">calibrated{roi.camera_id ? ` · ${roi.camera_id}` : ''}</Badge>}
      {roi.applied && !calibrated && <Badge tone="info">automatic{typeof roi.confidence === 'number' ? ` · confidence ${roi.confidence.toFixed(2)}` : ''}</Badge>}
      {!roi.applied && <Badge tone="warn">not determined</Badge>}
      {(!roi.applied || roi.reliable === false) && <span className="text-fg-2">{roi.reason ? `${roi.reason}. ` : ''}Calibrate this camera once (button on a screenshot) to analyse it.</span>}
      {roi.applied && !calibrated && roi.reliable !== false && <span className="text-fg-3">Calibrate the camera for an exact pavement boundary.</span>}
    </div>
  )
}

export function AutoFrameCard({ frame, done, image: isImage, jobId, cameraId }: {
  frame: SampledFrame; done: boolean; image?: boolean; jobId?: string; cameraId?: string | null
}) {
  const facts = screenshotFacts(frame)
  const o = frame.outcome ? OUTCOME[frame.outcome] : null
  const pending = !done && !frame.outcome
  const [calibrate, setCalibrate] = useState(false)
  const roi = frame.roi?.applied ? frame.roi : null
  const image = (src: string | null, label: string, dl: string | null, overlay = false) => (
    <figure className="flex min-w-0 flex-col gap-1">
      <div className="relative aspect-video overflow-hidden rounded-md bg-video">
        {src ? (<>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={url(src)} alt={isImage ? `Image, ${label.toLowerCase()}` : `Screenshot ${frame.idx}, ${label.toLowerCase()}, at ${frame.video_timestamp}`} loading="lazy" className="size-full object-contain" />
          {overlay && roi && <RegionOverlay regions={roi.polygons} width={frame.image_size?.[0]} height={frame.image_size?.[1]} />}
        </>) : (
          <div className="flex size-full flex-col items-center justify-center gap-1.5 p-3 text-center text-[12px] text-fg-3">
            {pending ? <Loader2 className="size-4 animate-spin" aria-hidden /> : <CircleSlash className="size-4" aria-hidden />}
            {pending ? 'Processing…' : 'Not available'}
          </div>
        )}
      </div>
      <figcaption className="flex items-center justify-between text-[11.5px] text-fg-3">
        {label}
        {dl && <a href={url(dl)} className="inline-flex items-center gap-1 text-fg-2 hover:text-fg"><Download className="size-3" aria-hidden />JPG</a>}
      </figcaption>
    </figure>
  )
  return (
    <article className="flex min-w-0 flex-col gap-2.5 rounded-xl border border-line bg-panel p-3">
      <header className="flex flex-wrap items-center justify-between gap-2">
        {isImage ? (
          <div className="text-[13px] font-medium text-fg">Analysed image
            {frame.recording_timestamp && <span className="ml-2 font-mono text-[12px] font-normal text-fg-3">captured {frame.recording_timestamp}</span>}
          </div>
        ) : (
          <div className="text-[13px] font-medium text-fg">Screenshot {frame.idx}
            <span className="ml-2 font-mono text-[12px] font-normal text-fg-3">{frame.video_timestamp}</span>
          </div>
        )}
        <div className="flex items-center gap-1.5">
          {o ? <Badge tone={o.tone} dot title={o.hint}>{frame.outcome === 'LITTER_DETECTED' ? `${o.label} (${facts.count})` : o.label}</Badge> : pending ? <Badge>processing</Badge> : null}
        </div>
      </header>
      <div className="grid grid-cols-2 gap-2">
        {image(frame.original_url, roi ? 'Original + monitored pavement' : 'Original', frame.download_original_url, true)}
        {image(frame.annotated_url, 'Annotated', frame.download_annotated_url)}
      </div>
      {frame.outcome === 'LITTER_DETECTED' && facts.count > 0 && (
        <ul className="flex flex-wrap gap-1.5" aria-label="Validated litter">
          {facts.items.map((d, i) => (
            <li key={i} className="inline-flex items-center gap-1.5 rounded-full border border-crit/30 bg-crit-bg px-2 py-0.5 text-[12px]">
              <span className="size-1.5 rounded-full bg-crit" aria-hidden /><span className="text-fg">{litterName(d.cls)}</span>
              <span className="tabular text-fg-3">{pct(d.confidence, 0)}</span>
            </li>
          ))}
        </ul>
      )}
      {frame.outcome === 'NO_LITTER_DETECTED' && (
        <p className="flex items-center gap-1.5 text-[12.5px] font-medium text-ok"><ShieldCheck className="size-4" aria-hidden />Clean: no litter on the monitored pavement</p>
      )}
      {frame.outcome === 'ERROR' && (
        <p className="flex gap-1.5 text-[12px] text-warn"><AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden />Not analysed: {frame.error ?? 'operational error'}</p>
      )}
      {jobId && frame.original_url && done && !calibrate && (
        <Button size="sm" variant="ghost" icon={MousePointerClick} className="self-end" onClick={() => setCalibrate(true)}>
          {roi?.source === 'manual' ? 'Re-calibrate pavement' : 'Calibrate pavement'}</Button>
      )}
      {calibrate && jobId && frame.original_url && (
        <CalibratePavement jobId={jobId} idx={frame.idx} originalUrl={frame.original_url} size={frame.image_size}
          cameraId={cameraId} initial={roi?.source === 'manual' ? roi.polygons : undefined} onClose={() => setCalibrate(false)} />
      )}
    </article>
  )
}
