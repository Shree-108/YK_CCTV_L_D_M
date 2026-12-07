'use client'

// Voice Analytics · Conversations: timestamped transcript per speaker, conversations, extracted products, fulfilment.
import { useRouter, useSearchParams } from 'next/navigation'
import { useMemo, useRef, useState } from 'react'
import { AlertTriangle, MessagesSquare, Play, ShoppingBag, Users } from 'lucide-react'
import { url } from '../../api/client'
import { VoiceApi } from '../../api/voice'
import type { VoiceConversation, VoiceTurn } from '../../api/voiceTypes'
import { useQuery } from '../../hooks/useQuery'
import { cx, dateTime } from '../../lib/format'
import { bySpeaker, clock, pctText, reasonLabel, ROLE_LABEL } from '../../lib/voice'
import { Badge, Field, KeyValue, Panel, Select, Tabs } from '../../components/ui/primitives'
import { EmptyState, ErrorState, LoadingState } from '../../components/ui/states'
import { DemoNotice, FulfillmentBadge, Note, SourceBadge, VoicePage } from './shared'

const ROLE_TONE = { customer: 'info', shopkeeper: 'ok', unknown: 'neutral' } as const

/** One <audio> for the page: plays the evidence clip of a turn (original, not denoised, audio). */
function useClip(recordingId: string) {
  const ref = useRef<HTMLAudioElement>(null)
  const [err, setErr] = useState<string | null>(null)
  const play = (start: number, end: number) => {
    const a = ref.current
    if (!a) return
    setErr(null)
    a.src = url(VoiceApi.audioPath(recordingId, start - 0.3, end + 0.3))
    a.play().catch(() => setErr('The clip could not be played (the audio may have been removed by the retention policy).'))
  }
  const player = (
    <div className="flex flex-col gap-1">
      <audio ref={ref} controls preload="none" className="h-8 w-full" onError={() => setErr('The clip could not be loaded.')} />
      {err && <p role="alert" className="text-[11.5px] text-crit">{err}</p>}
    </div>
  )
  return { play, player }
}

function SpeakerTag({ t }: { t: Pick<VoiceTurn, 'speaker' | 'role' | 'role_confidence'> }) {
  return (
    <Badge tone={ROLE_TONE[t.role] ?? 'neutral'} title={`${ROLE_LABEL[t.role] ?? t.role} (role confidence ${pctText(t.role_confidence)})`}>
      {t.speaker} · {t.role === 'unknown' ? 'Unknown' : ROLE_LABEL[t.role]}
    </Badge>
  )
}

function TurnRow({ t, onPlay, highlight }: { t: VoiceTurn; onPlay: () => void; highlight?: string }) {
  return (
    <li className={cx('grid grid-cols-[64px_minmax(0,1fr)] gap-x-3 rounded-md px-2 py-1.5', highlight)}>
      <button onClick={onPlay} title="Play this part" className="flex h-6 items-center gap-1 font-mono text-[11.5px] text-fg-3 hover:text-info">
        <Play className="size-3" aria-hidden />{clock(t.start_s)}
      </button>
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-1.5">
          <SpeakerTag t={t} />
          {t.language && <span className="text-[10.5px] uppercase text-fg-3">{t.language}</span>}
          {t.low_confidence && <Badge tone="warn" title={`Speech recognition confidence ${pctText(t.asr_confidence)}`}>low confidence</Badge>}
          {t.overlap && <Badge tone="warn">overlapping speech</Badge>}
          {t.is_request && <Badge tone="info">request</Badge>}
          {t.is_reply && <Badge tone="neutral">answer</Badge>}
        </div>
        <p lang={t.language === 'en' ? 'en' : 'hi'} className="mt-0.5 text-[13.5px] leading-snug text-fg">{t.text || <i className="text-fg-3">(no speech recognised)</i>}</p>
        {t.translation_en && <p className="text-[12px] text-fg-3">EN: {t.translation_en}</p>}
      </div>
    </li>
  )
}

function ConversationCard({ c, onPlay }: { c: VoiceConversation; onPlay: (s: number, e: number) => void }) {
  const e = c.extraction, f = c.fulfillment
  return (
    <Panel title={<span className="flex items-center gap-2">{f?.product ?? e?.product_name ?? 'Conversation'}{f && <FulfillmentBadge status={f.status} confidence={f.confidence} reason={f.reason_code} />}</span>}
      subtitle={`${clock(c.start_s)} – ${clock(c.end_s)} · customer ${c.customer_speakers.join(', ') || '—'}`} icon={ShoppingBag}>
      <div className="flex flex-col gap-3">
        {c.ambiguous && <p className="flex items-center gap-1.5 text-[12px] text-warn"><AlertTriangle className="size-3.5" />The answer may belong to another customer, so it was not attributed.</p>}
        {e && (
          <KeyValue cols={3} items={[
            ['Requested', e.requested_text ?? '—'], ['Product', e.product_name ?? '—'], ['Brand', e.brand ?? '—'],
            ['Variant', e.variant ?? '—'], ['Pack', e.pack_size ?? '—'], ['Quantity', e.quantity ?? '—'],
            ['Intent', e.intent?.replace(/_/g, ' ') ?? '—'], ['Shopkeeper answer', e.shopkeeper_response?.replace(/_/g, ' ') ?? '—'],
            ['Stock check', c.result?.outcome?.replace(/_/g, ' ').toLowerCase() ?? '—'],
          ]} />
        )}
        {f && (
          <div className="rounded-md border border-line bg-panel-2 px-3 py-2 text-[12px] text-fg-2">
            <b className="text-fg">Fulfilment:</b> {f.reason} <span className="text-fg-3">({reasonLabel(f.reason_code)}, confidence {pctText(f.confidence)})</span>
            {f.evidence.length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1">
                {f.evidence.map((ev, i) => (
                  <button key={`${ev.turn_id}-${i}`} onClick={() => onPlay(ev.start_s, ev.end_s)} title={ev.cues.join(', ') || ev.kind}
                    className="inline-flex items-center gap-1 rounded border border-line bg-panel px-1.5 py-px font-mono text-[11px] hover:border-info">
                    <Play className="size-2.5" aria-hidden />{ev.kind} {clock(ev.start_s)}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        <ul className="flex flex-col">
          {c.turns.map((t) => (
            <TurnRow key={t.turn_id} t={t} onPlay={() => onPlay(t.start_s, t.end_s)} highlight={t.is_context ? 'opacity-60' : undefined} />
          ))}
        </ul>
      </div>
    </Panel>
  )
}

function RecordingView({ id }: { id: string }) {
  const rec = useQuery(`voice:recording:${id}`, () => VoiceApi.recording(id))
  const q = useQuery(`voice:conversations:${id}`, () => VoiceApi.conversations(id))
  const [tab, setTab] = useState<'conversations' | 'speakers' | 'transcript'>('conversations')
  const clip = useClip(id)
  if (q.error && !q.data) return <ErrorState error={q.error} onRetry={q.refetch} compact />
  if (!q.data) return <LoadingState rows={6} />
  const d = q.data
  const retail = d.conversations.filter((c) => c.inventory_related)
  const speakers = bySpeaker(d.turns)
  const diar = d.diarization
  return (
    <div className="flex flex-col gap-4">
      <Panel title={rec.data?.original_filename ?? id} subtitle={rec.data ? `${rec.data.camera_id ?? 'no camera'} · ${dateTime(rec.data.start_ts ?? rec.data.created_ts)}` : undefined}
        icon={Users} actions={<SourceBadge source={rec.data?.data_source} />}>
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap gap-2 text-[12px] text-fg-2">
            <Badge tone="info">{diar?.speaker_count ?? speakers.length} estimated speakers</Badge>
            <Badge tone="neutral">{retail.length} product conversations</Badge>
            <Badge tone="neutral">{d.turns.length} speech turns</Badge>
          </div>
          {diar?.status && diar.status !== 'ok' && (
            <Note>Speaker separation used the {diar.status === 'heuristic' ? 'lightweight fallback (voice-feature clustering)' : 'single-speaker fallback'}; speaker counts and roles are approximate. Speaker ids (S1, S2…) are per recording only.</Note>
          )}
          {clip.player}
        </div>
      </Panel>
      <DemoNotice show={rec.data?.data_source === 'synthetic_demo'} what="this recording" />
      <Tabs value={tab} onChange={setTab} tabs={[
        { value: 'conversations', label: 'Product conversations', count: retail.length },
        { value: 'speakers', label: 'By speaker', count: speakers.length },
        { value: 'transcript', label: 'Full transcript', count: d.turns.length },
      ]} />
      {tab === 'conversations' && (retail.length === 0
        ? <EmptyState icon={MessagesSquare} title="No product requests found" body="No customer asked for a product in this recording (or the speech could not be recognised)." />
        : retail.map((c) => <ConversationCard key={c.conversation_id} c={c} onPlay={clip.play} />))}
      {tab === 'speakers' && (
        <div className="grid gap-4 lg:grid-cols-2">
          {speakers.map((g) => (
            <Panel key={g.speaker} title={<SpeakerTag t={{ speaker: g.speaker, role: g.role as VoiceTurn['role'], role_confidence: g.turns[0]?.role_confidence ?? 0 }} />}
              subtitle={`${g.turns.length} turns · ${clock(g.talk_s)} talking`}>
              <ul className="flex flex-col">{g.turns.map((t) => <TurnRow key={t.turn_id} t={t} onPlay={() => clip.play(t.start_s, t.end_s)} />)}</ul>
            </Panel>
          ))}
        </div>
      )}
      {tab === 'transcript' && (
        <Panel title="Original transcript" subtitle="As recognised, in the spoken language and script (kept for verification)">
          <ul className="flex flex-col">{[...d.turns].sort((a, b) => a.start_s - b.start_s).map((t) => <TurnRow key={t.turn_id} t={t} onPlay={() => clip.play(t.start_s, t.end_s)} />)}</ul>
        </Panel>
      )}
    </div>
  )
}

export default function VoiceConversationsPage() {
  const params = useSearchParams()
  const router = useRouter()
  const selected = params.get('recording')
  return (
    <VoicePage title="Conversations" description="Who said what and when: timestamped transcripts per speaker, the product each customer asked for, and whether it was fulfilled.">
      {(store) => <Picker store={store} selected={selected} onSelect={(id) => router.replace(`/voice/conversations?recording=${encodeURIComponent(id)}`)} />}
    </VoicePage>
  )
}

function Picker({ store, selected, onSelect }: { store: string; selected: string | null; onSelect: (id: string) => void }) {
  const q = useQuery(`voice:recordings:${store}`, () => VoiceApi.recordings(store), { poll: 15000 })
  const done = useMemo(() => (q.data ?? []).filter((r) => r.status === 'processed' || r.status === 'partial')
    .sort((a, b) => b.created_ts.localeCompare(a.created_ts)), [q.data])
  const current = selected ?? done[0]?.recording_id ?? null
  if (q.error && !q.data) return <ErrorState error={q.error} onRetry={q.refetch} compact />
  if (!q.data) return <LoadingState rows={3} />
  if (!done.length) return <EmptyState icon={MessagesSquare} title="No analysed recordings yet" body="Upload a recording on the Audio/Video Analysis page." />
  return (
    <div className="flex flex-col gap-4">
      <Field label="Recording" htmlFor="voice-rec">
        <Select id="voice-rec" value={current ?? ''} onChange={(e) => onSelect(e.target.value)} className="max-w-xl">
          {done.map((r) => (
            <option key={r.recording_id} value={r.recording_id}>
              {(r.original_filename ?? r.recording_id) + (r.camera_id ? ` · ${r.camera_id}` : '') + ` · ${dateTime(r.start_ts ?? r.created_ts)}` + (r.data_source === 'synthetic_demo' ? ' · demo' : '')}
            </option>
          ))}
        </Select>
      </Field>
      {current && <RecordingView key={current} id={current} />}
    </div>
  )
}
