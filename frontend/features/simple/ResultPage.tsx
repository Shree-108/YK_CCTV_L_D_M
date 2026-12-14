'use client'

// Result: a few summary cards and the list of past results (one row per checked picture: date, picture, result),
// latest capture date first, from the stored results (GET /api/results/checks). Plain words only; "Download report" keeps the
// existing CSV report of the stored results.
import { useEffect, useState } from 'react'
import { AlertTriangle, Download, ListChecks, ShieldCheck, type LucideIcon } from 'lucide-react'
import { url } from '../../api/client'
import { LdmApi, type CheckRow } from '../../api/ldm'
import { useQuery } from '../../hooks/useQuery'
import { cx, num } from '../../lib/format'
import { Modal } from '../../components/ui/overlay'
import { OutcomeChip, PageTitle, Picture, Section, formatWhen } from './common'

const PAGE = 25
type Show = '' | 'LITTER_DETECTED' | 'NO_LITTER_DETECTED'

function SummaryCard({ label, value, icon: Icon, tone, active, onClick }: {
  label: string; value: number | null; icon: LucideIcon; tone: 'neutral' | 'crit' | 'ok'; active: boolean; onClick: () => void
}) {
  return (
    <button type="button" onClick={onClick} aria-pressed={active}
      className={cx('flex items-center gap-4 rounded-2xl border bg-panel p-5 text-left transition-colors md:p-6',
        active ? 'border-fg' : 'border-line hover:border-line-strong hover:bg-hover')}>
      <span className={cx('flex size-14 shrink-0 items-center justify-center rounded-xl',
        tone === 'crit' ? 'bg-crit-bg text-crit' : tone === 'ok' ? 'bg-ok-bg text-ok' : 'bg-info-bg text-fg')}>
        <Icon className="size-7" aria-hidden />
      </span>
      <span className="flex flex-col">
        <span className="text-[15px] text-fg-2">{label}</span>
        <span className="text-[32px] font-semibold leading-tight text-fg tabular">{value === null ? '–' : num(value)}</span>
      </span>
    </button>
  )
}

export default function ResultPage() {
  const [show, setShow] = useState<Show>('')
  const [offset, setOffset] = useState(0)
  const [open, setOpen] = useState<CheckRow | null>(null)
  useEffect(() => setOffset(0), [show])
  const all = useQuery('results:summary', () => LdmApi.checks({ limit: 1 }), { poll: 20000 })
  const list = useQuery(`results:list:${show}:${offset}`, () => LdmApi.checks({ status: show || undefined, limit: PAGE, offset }), { poll: 20000 })
  const s = all.data?.summary
  const rows = list.data?.rows ?? []
  const total = list.data?.total ?? 0
  const pick = (v: Show) => setShow(show === v ? '' : v)

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-7">
      <PageTitle title="Result" text="Everything that has been checked, sorted by date."
        actions={<a href={url(LdmApi.reportCsvPath())} download
          className="inline-flex h-11 items-center gap-2 rounded-xl border border-line-strong bg-panel px-5 text-[15px] font-medium text-fg hover:bg-hover">
          <Download className="size-4" aria-hidden />Download report</a>} />

      <div className="grid gap-4 sm:grid-cols-3">
        <SummaryCard label="Total checked" icon={ListChecks} tone="neutral" value={s ? s.LITTER_DETECTED + s.NO_LITTER_DETECTED + s.ERROR : null} active={show === ''} onClick={() => setShow('')} />
        <SummaryCard label="Litter found" icon={AlertTriangle} tone="crit" value={s ? s.LITTER_DETECTED : null} active={show === 'LITTER_DETECTED'} onClick={() => pick('LITTER_DETECTED')} />
        <SummaryCard label="No litter" icon={ShieldCheck} tone="ok" value={s ? s.NO_LITTER_DETECTED : null} active={show === 'NO_LITTER_DETECTED'} onClick={() => pick('NO_LITTER_DETECTED')} />
      </div>
      {s && s.ERROR > 0 && <p className="-mt-3 text-[15px] text-fg-3">{num(s.ERROR)} invalid image{s.ERROR === 1 ? '' : 's'} (camera covered, blurred, too dark or too bright, or not readable).</p>}

      <Section title={show === 'LITTER_DETECTED' ? 'Litter found' : show === 'NO_LITTER_DETECTED' ? 'No litter' : 'All results'}
        actions={show ? <button type="button" onClick={() => setShow('')} className="text-[15px] font-medium text-fg underline-offset-4 hover:underline">Show all</button> : undefined}>
        {list.error && !list.data ? <p className="text-[15px] text-crit">We could not load the results. Please refresh the page.</p>
          : !list.data ? <div className="flex flex-col gap-3">{[0, 1, 2].map((i) => <div key={i} className="skeleton h-20 rounded-lg" />)}</div>
          : rows.length === 0 ? <p className="py-10 text-center text-[16px] text-fg-3">No results yet. Check a photo or video on the Analysis page.</p>
          : (<>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-line text-[14px] text-fg-3">
                    <th scope="col" className="py-3 pr-4 font-medium">Date</th>
                    <th scope="col" className="px-4 py-3 font-medium">Picture</th>
                    <th scope="col" className="py-3 pl-4 font-medium">Result</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={`${r.job_id}:${r.idx}`} className="border-b border-line/70 last:border-0">
                      <td className="py-3 pr-4 text-[15px] text-fg">{formatWhen(r.timestamp)}</td>
                      <td className="px-4 py-3">
                        <Picture src={r.image_url} alt={`Checked picture, ${formatWhen(r.timestamp)}`} fit="cover" className="h-16 w-28 md:h-20 md:w-36" onOpen={() => setOpen(r)} />
                      </td>
                      <td className="py-3 pl-4"><OutcomeChip status={r.detection_status} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {total > PAGE && (
              <div className="mt-5 flex flex-wrap items-center justify-end gap-3 text-[15px] text-fg-2">
                {offset + 1}–{Math.min(offset + PAGE, total)} of {num(total)}
                <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}
                  className="h-11 rounded-xl border border-line-strong px-5 font-medium text-fg hover:bg-hover disabled:opacity-40">Previous</button>
                <button type="button" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}
                  className="h-11 rounded-xl border border-line-strong px-5 font-medium text-fg hover:bg-hover disabled:opacity-40">Next</button>
              </div>
            )}
          </>)}
      </Section>

      <Modal open={!!open} onClose={() => setOpen(null)} title={open ? formatWhen(open.timestamp) : ''} width="w-[min(1100px,96vw)]">
        {open && (
          <div className="flex flex-col gap-4">
            <Picture src={open.image_url} alt="Checked picture, enlarged" className="aspect-video max-h-[70vh] w-full" />
            <OutcomeChip status={open.detection_status} className="self-start" />
          </div>
        )}
      </Modal>
    </div>
  )
}
