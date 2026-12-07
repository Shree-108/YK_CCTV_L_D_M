'use client'

// One-time pavement calibration of a camera (PUT /api/cameras/{camera_id}/roi). The operator clicks the corners of
// the store-front pavement on an analysed ORIGINAL screenshot (road, vehicles, opposite pavement, walls, signage and
// poles left outside). The polygon is stored with the camera's view signature: later uploads of the same camera are
// recognised automatically and reuse it for every screenshot. Points are normalised (0..1), so the polygon stays
// aligned at any picture size.
import { useState } from 'react'
import { Check, MousePointerClick, Save, Trash2, Undo2, X } from 'lucide-react'
import { url } from '../../api/client'
import { LdmApi, type Polygon } from '../../api/ldm'
import { invalidate } from '../../hooks/useQuery'
import { useApp } from '../../stores/app'
import { Badge, Button, Field, Input } from '../../components/ui/primitives'

const ID_RE = /^[A-Za-z0-9._-]{1,40}$/

export function CalibratePavement({ jobId, idx, originalUrl, size, cameraId, initial, onClose, onSaved }: {
  jobId: string
  idx: number
  originalUrl: string
  size: [number, number] | null
  cameraId?: string | null
  initial?: Polygon[]
  onClose: () => void
  onSaved?: (cameraId: string) => void
}) {
  const { toast } = useApp()
  const [w, h] = size ?? [1920, 1080]
  const [polys, setPolys] = useState<Polygon[]>(initial ?? [])
  const [cur, setCur] = useState<[number, number][]>([])
  const [cam, setCam] = useState(cameraId ?? '')
  const [busy, setBusy] = useState(false)
  const click = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    // the picture is letter-boxed inside the box (object-contain): map the click into picture coordinates
    const scale = Math.min(r.width / w, r.height / h)
    const ox = (r.width - w * scale) / 2, oy = (r.height - h * scale) / 2
    const x = (e.clientX - r.left - ox) / (w * scale), y = (e.clientY - r.top - oy) / (h * scale)
    if (x < 0 || x > 1 || y < 0 || y > 1) return
    setCur([...cur, [Math.round(x * 10000) / 10000, Math.round(y * 10000) / 10000]])
  }
  const close = () => { if (cur.length >= 3) { setPolys([...polys, { points: cur, holes: [] }]); setCur([]) } }
  const all = cur.length >= 3 ? [...polys, { points: cur, holes: [] }] : polys
  const save = async () => {
    if (!ID_RE.test(cam)) { toast({ tone: 'warn', title: 'Enter the camera ID', body: '1-40 characters: letters, digits, . _ -' }); return }
    setBusy(true)
    try {
      await LdmApi.calibrate(cam, { polygons: all, job_id: jobId, idx })
      invalidate('ldm:cameras')
      toast({ tone: 'ok', title: `Pavement of ${cam} calibrated`, body: 'Later uploads of this camera are recognised and use this pavement.' })
      onSaved?.(cam)
      onClose()
    } catch (e) {
      toast({ tone: 'crit', title: 'Calibration not saved', body: (e as Error).message })
    } finally { setBusy(false) }
  }
  const px = (p: [number, number]) => `${p[0] * w},${p[1] * h}`
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-info/40 bg-panel p-3" role="dialog" aria-label="Calibrate monitored pavement">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-[13px] font-medium text-fg"><MousePointerClick className="size-4 text-info" aria-hidden />
          Calibrate the monitored pavement</div>
        <Button size="sm" variant="ghost" icon={X} onClick={onClose}>Close</Button>
      </div>
      <p className="text-[12px] text-fg-2">Click the corners of the store-front pavement only. Leave the road, vehicles, the opposite pavement, walls,
        signage and poles outside. Close the shape, add more shapes if needed, then save it for the camera.</p>
      <div className="relative aspect-video overflow-hidden rounded-md bg-video">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={url(originalUrl)} alt="Original screenshot used for calibration" className="size-full object-contain" />
        <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="xMidYMid meet" className="absolute inset-0 size-full cursor-crosshair" onClick={click}>
          {polys.map((p, i) => <polygon key={i} points={p.points.map(px).join(' ')} fill="rgba(30,140,255,0.18)" stroke="#1e8cff" strokeWidth={Math.max(2, w / 500)} />)}
          {cur.length > 0 && <polyline points={cur.map(px).join(' ')} fill="none" stroke="#ffb020" strokeWidth={Math.max(2, w / 500)} strokeDasharray="8 6" />}
          {cur.map((p, i) => <circle key={i} cx={p[0] * w} cy={p[1] * h} r={Math.max(4, w / 300)} fill="#ffb020" />)}
        </svg>
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Camera ID"><Input value={cam} onChange={(e) => setCam(e.target.value.trim())} placeholder="e.g. CAM_FRONT_01" className="w-48" /></Field>
        <Button size="sm" icon={Check} disabled={cur.length < 3} onClick={close}>Close shape</Button>
        <Button size="sm" variant="ghost" icon={Undo2} disabled={!cur.length && !polys.length} onClick={() => cur.length ? setCur(cur.slice(0, -1)) : setPolys(polys.slice(0, -1))}>Undo</Button>
        <Button size="sm" variant="ghost" icon={Trash2} disabled={!cur.length && !polys.length} onClick={() => { setCur([]); setPolys([]) }}>Clear</Button>
        <Badge>{all.length} shape{all.length === 1 ? '' : 's'}</Badge>
        <Button size="sm" icon={Save} loading={busy} disabled={!all.length || !cam} onClick={save} className="ml-auto">Save calibration</Button>
      </div>
    </div>
  )
}
