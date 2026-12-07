'use client'

// Voice Analytics · Audio/Video Analysis: upload CCTV audio or video, follow the pipeline stage by stage.
import Link from 'next/link'
import { useMemo, useRef, useState } from 'react'
import { CheckCircle2, CircleDashed, FileAudio, Loader2, MessagesSquare, RotateCcw, Square, Upload, XCircle } from 'lucide-react'
import { VoiceApi } from '../../api/voice'
import type { VoiceRecording } from '../../api/voiceTypes'
import { invalidate, useMutation, useQuery } from '../../hooks/useQuery'
import { useApp } from '../../stores/app'
import { cx, dateTime, duration } from '../../lib/format'
import { isActive, stageProgress, validateVoiceFile } from '../../lib/voice'
import { Button, Field, Input, Panel, StatusBadge, Toggle } from '../../components/ui/primitives'
import { DataTable, type Column } from '../../components/ui/table'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'
import { DemoNotice, Note, SourceBadge, VoicePage } from './shared'

const REC_STATUS: Record<string, string> = { registered: 'queued', processing: 'running', processed: 'done', partial: 'failed', failed: 'failed' }

function UploadPanel({ store, onUploaded }: { store: string; onUploaded: (id: string) => void }) {
  const { toast } = useApp()
  const fileRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [camera, setCamera] = useState('')
  const [start, setStart] = useState('')
  const [demo, setDemo] = useState(false)
  const problem = file ? validateVoiceFile(file) : null
  const up = useMutation(async () => {
    const fd = new FormData()
    fd.append('file', file!)
    fd.append('store_id', store)
    if (camera.trim()) fd.append('camera_id', camera.trim())
    if (start) fd.append('start_ts', new Date(start).toISOString())
    fd.append('data_source', demo ? 'synthetic_demo' : 'real')
    return VoiceApi.upload(fd)
  })
  const submit = async () => {
    const r = await up.run()
    if (!r) return
    toast({ tone: r.duplicate ? 'info' : 'ok', title: r.duplicate ? 'Already analysed' : 'Upload received',
      body: r.duplicate ? 'This exact file was uploaded before; showing the existing analysis.' : 'Audio is being extracted and analysed.' })
    setFile(null)
    if (fileRef.current) fileRef.current.value = ''
    invalidate(`voice:recordings:${store}`)
    onUploaded(r.recording.recording_id)
  }
  return (
    <Panel title="Upload CCTV recording" subtitle="Video or audio · the audio track is extracted with FFmpeg" icon={Upload}>
      <div className="flex flex-col gap-3">
        <Field label="Audio or video file" htmlFor="voice-file">
          <Input id="voice-file" ref={fileRef} type="file" accept="audio/*,video/*,.ts,.mkv"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </Field>
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Camera (optional)" htmlFor="voice-cam">
            <Input id="voice-cam" value={camera} maxLength={40} placeholder="e.g. counter-cam" onChange={(e) => setCamera(e.target.value)} />
          </Field>
          <Field label="Recording start (optional)" htmlFor="voice-start" hint="Used for daily/weekly analytics; upload time otherwise">
            <Input id="voice-start" type="datetime-local" value={start} onChange={(e) => setStart(e.target.value)} />
          </Field>
        </div>
        <Toggle checked={demo} onChange={setDemo} label="Synthetic demo audio"
          description="Tick for generated test audio. It is labelled 'demo' everywhere and never presented as real analysis." />
        {problem && <p role="alert" className="text-[12px] text-crit">{problem}</p>}
        {up.error && <p role="alert" className="text-[12px] text-crit">{up.error.message}</p>}
        <div className="flex items-center gap-2">
          <Button variant="primary" icon={Upload} disabled={!file || !!problem} loading={up.pending} onClick={submit}>Upload and analyse</Button>
          {up.pending && <span className="text-[12px] text-fg-3">Uploading… large videos can take a while.</span>}
        </div>
        <Note>Supported: Hindi, English and Hinglish (and Marathi) speech. Recordings and transcripts follow the voice service's retention settings.</Note>
      </div>
    </Panel>
  )
}

function StageIcon({ status }: { status: string }) {
  if (status === 'succeeded') return <CheckCircle2 className="size-3.5 text-ok" aria-label="done" />
  if (status === 'failed') return <XCircle className="size-3.5 text-crit" aria-label="failed" />
  if (status === 'running') return <Loader2 className="size-3.5 animate-spin text-info" aria-label="running" />
  return <CircleDashed className="size-3.5 text-fg-3" aria-label={status} />
}

function Progress({ id }: { id: string }) {
  const { toast } = useApp()
  const q = useQuery(`voice:recording:${id}`, () => VoiceApi.recording(id), { poll: 2500 })
  const retry = useMutation(() => VoiceApi.retry(id))
  const cancel = useMutation(() => VoiceApi.cancel(id))
  if (q.error && !q.data) return <ErrorState error={q.error} onRetry={q.refetch} compact />
  if (!q.data) return <LoadingState rows={4} />
  const rec = q.data
  const p = stageProgress(rec.jobs)
  const act = async (m: typeof retry, label: string) => {
    if (await m.run()) { toast({ tone: 'info', title: label }); void q.refetch() }
  }
  return (
    <Panel title={rec.original_filename ?? rec.recording_id} subtitle={`${rec.camera_id ?? 'no camera'} · ${duration(rec.duration_s)} · ${dateTime(rec.created_ts)}`}
      icon={FileAudio}
      actions={<>
        <SourceBadge source={rec.data_source} />
        {isActive(rec.status) && <Button size="sm" icon={Square} loading={cancel.pending} onClick={() => act(cancel, 'Cancelling queued stages')}>Cancel</Button>}
        {(rec.status === 'partial' || rec.status === 'failed') && <Button size="sm" icon={RotateCcw} loading={retry.pending} onClick={() => act(retry, 'Retrying failed stages')}>Retry</Button>}
        {rec.status === 'processed' && (
          <Link href={`/voice/conversations?recording=${encodeURIComponent(rec.recording_id)}`}
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-line px-2 text-xs font-medium text-fg hover:bg-hover">
            <MessagesSquare className="size-3.5" aria-hidden />Open conversations
          </Link>
        )}
      </>}>
      <div className="flex flex-col gap-3">
        <div>
          <div className="mb-1 flex justify-between text-[12px] text-fg-2">
            <span>{p.error ? 'Stopped with an error' : p.finished ? 'Analysis complete' : p.current ? `Running: ${p.current}` : 'Queued'}</span>
            <span className="tabular">{Math.round(p.progress * 100)}%</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-panel-2" role="progressbar" aria-valuenow={Math.round(p.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
            <div className={cx('h-full rounded-full transition-[width]', p.error ? 'bg-crit' : 'bg-info')} style={{ width: `${p.progress * 100}%` }} />
          </div>
        </div>
        {p.error && <p role="alert" className="rounded-md border border-crit/40 bg-crit-bg px-3 py-2 text-[12px] text-crit">{p.error}</p>}
        {rec.audio_deleted_ts && <Note>The audio of this recording was deleted by the retention policy; transcripts and results are kept.</Note>}
        <ol className="grid gap-1 sm:grid-cols-2 lg:grid-cols-3">
          {p.rows.map((r) => (
            <li key={r.stage} className="flex items-center gap-2 rounded-md px-2 py-1 text-[12px] text-fg-2" title={r.error ?? undefined}>
              <StageIcon status={r.status} /><span className="truncate">{r.label}</span>
            </li>
          ))}
        </ol>
      </div>
    </Panel>
  )
}

function Recordings({ store, selected, onSelect }: { store: string; selected: string | null; onSelect: (id: string) => void }) {
  const q = useQuery(`voice:recordings:${store}`, () => VoiceApi.recordings(store), { poll: 5000 })
  const rows = useMemo(() => [...(q.data ?? [])].sort((a, b) => b.created_ts.localeCompare(a.created_ts)), [q.data])
  const cols: Column<VoiceRecording>[] = [
    { key: 'file', header: 'Recording', cell: (r) => <span className="font-medium text-fg">{r.original_filename ?? r.recording_id}</span>, sortValue: (r) => r.original_filename ?? '' },
    { key: 'cam', header: 'Camera', cell: (r) => r.camera_id ?? '—' },
    { key: 'dur', header: 'Length', cell: (r) => duration(r.duration_s), sortValue: (r) => r.duration_s ?? 0, align: 'right' },
    { key: 'at', header: 'Uploaded', cell: (r) => dateTime(r.created_ts), sortValue: (r) => r.created_ts },
    { key: 'st', header: 'Status', cell: (r) => <StatusBadge status={REC_STATUS[r.status] ?? r.status} /> },
    { key: 'src', header: 'Source', cell: (r) => <SourceBadge source={r.data_source} /> },
  ]
  return (
    <Panel title="Recordings" subtitle="Select one to see its progress" noPad>
      {q.error && !q.data ? <ErrorState error={q.error} onRetry={q.refetch} compact />
        : !q.data ? <LoadingState rows={3} className="p-4" />
        : <DataTable rows={rows} columns={cols} rowKey={(r) => r.recording_id} onRowClick={(r) => onSelect(r.recording_id)} selectedKey={selected} dense
            empty={<EmptyState icon={FileAudio} title="No recordings yet" body="Upload a CCTV video or audio file to start." compact />} />}
      {rows.some((r) => r.data_source === 'synthetic_demo') && <div className="p-3"><DemoNotice show what="these recordings" /></div>}
    </Panel>
  )
}

export default function VoiceAnalysisPage() {
  const [selected, setSelected] = useState<string | null>(null)
  return (
    <VoicePage title="Audio/Video Analysis"
      description="Upload CCTV recordings. Speech is separated by speaker, transcribed (Hindi, English, Hinglish), and customer product requests are checked against the shopkeeper's answer.">
      {(store) => (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,420px)_minmax(0,1fr)]">
          <div className="flex flex-col gap-4">
            <UploadPanel store={store} onUploaded={setSelected} />
          </div>
          <div className="flex flex-col gap-4">
            {selected ? <Progress key={selected} id={selected} /> : (
              <Panel><EmptyState icon={FileAudio} title="No recording selected" body="Upload a file or pick a recording below to follow its analysis." compact /></Panel>
            )}
            <Recordings store={store} selected={selected} onSelect={setSelected} />
          </div>
        </div>
      )}
    </VoicePage>
  )
}
