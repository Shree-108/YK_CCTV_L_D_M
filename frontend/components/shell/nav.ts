import {
  Activity, AlertTriangle, Cctv, BarChart3, Boxes, Camera, ClipboardCheck, Database, FileBarChart, FileVideo,
  FlaskConical, History, ImageIcon, LifeBuoy, LayoutGrid, ListChecks, Microscope, ScanSearch, Settings, Sparkles, Tags, Target, type LucideIcon,
} from 'lucide-react'

export type BadgeKey = 'online' | 'newAlerts' | 'cameras' | 'hardPending'

export interface NavItem { href: string; label: string; icon: LucideIcon; badge?: BadgeKey; description: string }
export interface NavGroup { label: string; items: NavItem[]; hidden?: boolean }

// The sidebar shows the core workflow (Workspace) and System pages. Advanced tools are hidden from the sidebar
// but remain reachable through the Ctrl+K command palette and in-page links.
// Database-free S3 app (backend/service/app.py): the sidebar shows exactly Image Analysis, Video Analysis and Results.
// System Health and the other pages stay in the code (Retired group) but are not shown in the shell; the backend
// health endpoints (/api/health, /api/v1/health, /api/system/health) remain for deployment checks.
export const NAV: NavGroup[] = [
  { label: 'Workspace', items: [
    { href: '/detect/image', label: 'Image Analysis', icon: ImageIcon, description: 'Upload a CCTV image and its capture date: it is analysed and stored in S3' },
    { href: '/detect/video', label: 'Video Analysis', icon: FileVideo, description: 'Upload a CCTV video and its recording date: four screenshots are analysed and stored in S3' },
    { href: '/checks', label: 'Results', icon: ListChecks, description: 'Every analysed screenshot from S3 and the complete CSV' },
  ] },
  { label: 'Retired', hidden: true, items: [
    { href: '/system', label: 'System Health', icon: Activity, description: 'Backend, model and S3 storage status' },
    { href: '/', label: 'Overview', icon: LayoutGrid, description: 'Litter events, trends, stores and recent analyses' },
    { href: '/alerts', label: 'Alerts', icon: AlertTriangle, badge: 'newAlerts', description: 'Detected litter incidents' },
    { href: '/analytics', label: 'Analytics', icon: BarChart3, description: 'Detection trends and distributions' },
    { href: '/settings', label: 'Settings', icon: Settings, description: 'Detection, alerts, appearance, security' },
    { href: '/results', label: 'Results Dashboard', icon: FileBarChart, description: 'Four-screenshot video analyses: summary, CSV, monthly, history' },
    { href: '/live-cctv', label: 'Live CCTV', icon: Cctv, badge: 'online', description: 'Connect an authorized NVR/RTSP stream and detect litter live' },
    { href: '/cameras', label: 'Camera Integration', icon: Camera, badge: 'cameras', description: 'Stores, cameras and RTSP configuration' },
    { href: '/help', label: 'Help Center', icon: LifeBuoy, description: 'How to use the litter detection workspace' },
    { href: '/history', label: 'History', icon: History, description: 'Searchable detection log' },
    { href: '/test-lab', label: 'Test Lab', icon: Microscope, description: 'Compare models on the same input' },
    { href: '/model-lab', label: 'Model Lab', icon: Sparkles, description: 'Model cards, deployment and rollback' },
    { href: '/models', label: 'Models', icon: Boxes, description: 'Model comparison table' },
    { href: '/experiments', label: 'Experiments', icon: FlaskConical, description: 'Training runs and curves' },
    { href: '/evaluation', label: 'Evaluation', icon: Target, description: 'Metrics, PR curves and threshold lab' },
    { href: '/datasets', label: 'Dataset Lab', icon: Database, description: 'Dataset versions, stats and validation' },
    { href: '/ground-truth', label: 'Ground Truth', icon: ClipboardCheck, description: 'Review and edit annotations' },
    { href: '/hard-examples', label: 'Hard Examples', icon: ScanSearch, badge: 'hardPending', description: 'Mined failure cases for retraining' },
    { href: '/labeling', label: 'Label mined detections', icon: Tags, description: 'Keyboard review of low-confidence mining (TP / FP types / missed boxes)' },
    { href: '/reports', label: 'Reports', icon: FileBarChart, description: 'Exports and evaluation reports' },
    { href: '/live', label: 'Live cameras', icon: Camera, description: 'Live camera wall (requires real cameras)' },
  ] },
]

// palette + page titles: only the pages this app serves
export const ALL_NAV = NAV.filter((g) => !g.hidden).flatMap((g) => g.items.map((i) => ({ ...i, group: g.label })))

const ALIASES: Record<string, string> = { '/upload': '/detect/image' }

export function navFor(pathname: string) {
  const p = ALIASES[pathname] ?? pathname
  return ALL_NAV.filter((i) => i.href === '/' ? p === '/' : p === i.href || p.startsWith(`${i.href}/`))
    .sort((a, b) => b.href.length - a.href.length)[0]
}
