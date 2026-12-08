import { ListChecks, ScanSearch, type LucideIcon } from 'lucide-react'

export interface NavItem { href: string; label: string; icon: LucideIcon; description: string }

// The sidebar shows exactly two pages (owner brief 2026-12-08): Analysis (the opening page) and Result. Alerts are the
// bell in the top bar. Every other route redirects to one of these two (next.config.mjs).
export const NAV: NavItem[] = [
  { href: '/', label: 'Analysis', icon: ScanSearch, description: 'Check a photo or video for litter' },
  { href: '/result', label: 'Result', icon: ListChecks, description: 'Everything that has been checked' },
]

export function navFor(pathname: string) {
  return NAV.filter((i) => (i.href === '/' ? pathname === '/' : pathname === i.href || pathname.startsWith(`${i.href}/`)))[0]
}
