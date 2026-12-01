'use client'

// Application shell of the three-section app (Image Analysis, Video Analysis, Results). Infrastructure information
// (backend connection, model runtime, system health, search, alert / notification badges) is not shown to users; the
// backend keeps its health endpoints for deployment checks and every page still reports its own errors.
import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { useEffect, type ReactNode } from 'react'
import { ChevronsLeft, ChevronsRight, Menu, X } from 'lucide-react'
import { cx } from '../../lib/format'
import { BRAND, MODULE_NAME } from '../../lib/module'
import { asset } from '../../lib/paths'
import { useApp } from '../../stores/app'
import { IconButton } from '../ui/primitives'
import { Toaster } from '../ui/overlay'
import { NAV, navFor } from './nav'

/** Yatrikart wordmark + the active AI module (lib/module.ts). Logo is white; inverted in light theme. */
function Brand({ collapsed }: { collapsed?: boolean }) {
  return (
    <div className={cx('flex h-14 shrink-0 items-center border-b border-line', collapsed ? 'justify-center px-0' : 'px-5')}>
      {collapsed ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={asset('/brand/yatrikart-mark.png')} alt={`${BRAND} · ${MODULE_NAME}`} title={`${BRAND} · ${MODULE_NAME}`}
          className="brand-logo h-6 w-auto select-none" draggable={false} />
      ) : (
        <div className="flex min-w-0 flex-col gap-1">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={asset('/brand/yatrikart-wordmark.png')} alt={BRAND} className="brand-logo h-[18px] w-auto self-start select-none" draggable={false} />
          <div className="truncate text-[9.5px] font-semibold uppercase tracking-[0.26em] text-fg-3">{MODULE_NAME}</div>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- sidebar
function Sidebar({ collapsed, onNavigate, onToggle }: { collapsed: boolean; onNavigate?: () => void; onToggle?: () => void }) {
  const pathname = usePathname()
  const active = navFor(pathname)
  return (
    <nav aria-label="Primary" className="flex h-full flex-col">
      <Brand collapsed={collapsed} />
      <div className="min-h-0 flex-1 overflow-y-auto py-3">
        {NAV.filter((g) => !g.hidden).map((g, gi) => (
          <div key={g.label} className="mb-3">
            {collapsed
              ? gi > 0 && <div className="mx-3 mb-3 border-t border-line" aria-hidden />
              : <div className="px-5 pb-1.5 text-[10px] font-semibold uppercase tracking-[0.16em] text-fg-3">{g.label}</div>}
            <ul className="flex flex-col gap-0.5">
              {g.items.map((it) => {
                const on = active?.href === it.href
                return (
                  <li key={it.href} className="px-2.5">
                    <Link href={it.href} onClick={onNavigate} title={collapsed ? it.label : undefined}
                      aria-current={on ? 'page' : undefined}
                      className={cx('group relative flex h-9 items-center gap-3 rounded-md text-[13.5px] transition-colors',
                        collapsed ? 'justify-center' : 'px-3',
                        on ? 'bg-info-bg font-medium text-fg' : 'text-fg-2 hover:bg-hover hover:text-fg')}>
                      {on && <span className="absolute -left-2.5 bottom-1.5 top-1.5 w-[3px] rounded-r-full bg-info" aria-hidden />}
                      <it.icon className={cx('size-4 shrink-0', on ? 'text-fg' : 'text-fg-3 group-hover:text-fg-2')} aria-hidden />
                      {!collapsed && <span className="flex-1 truncate">{it.label}</span>}
                    </Link>
                  </li>
                )
              })}
            </ul>
          </div>
        ))}
      </div>
      {onToggle && (
        <div className={cx('flex shrink-0 items-center border-t border-line py-2.5', collapsed ? 'justify-center px-2' : 'justify-end px-3')}>
          <button onClick={onToggle} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="inline-flex size-8 shrink-0 items-center justify-center rounded-md text-fg-3 hover:bg-hover hover:text-fg">
            {collapsed ? <ChevronsRight className="size-4" /> : <ChevronsLeft className="size-4" />}
          </button>
        </div>
      )}
    </nav>
  )
}

// ---------------------------------------------------------------- top bar
function Topbar() {
  const pathname = usePathname()
  const item = navFor(pathname)
  const { setMobileNavOpen } = useApp()
  return (
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center gap-3 border-b border-line bg-panel/95 px-3 backdrop-blur md:px-5">
      <IconButton icon={Menu} label="Open navigation" className="lg:hidden" onClick={() => setMobileNavOpen(true)} />
      <div className="min-w-0 shrink">
        <div className="truncate text-[15px] font-semibold leading-tight text-fg">{item?.label ?? MODULE_NAME}</div>
        <div className="hidden truncate text-[11px] text-fg-3 sm:block">{item?.description ?? `${BRAND} · ${MODULE_NAME}`}</div>
      </div>
    </header>
  )
}

// ---------------------------------------------------------------- shell
export function AppShell({ children }: { children: ReactNode }) {
  const { sidebarCollapsed, setSidebarCollapsed, mobileNavOpen, setMobileNavOpen } = useApp()
  const pathname = usePathname()
  useEffect(() => setMobileNavOpen(false), [pathname]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="flex h-dvh overflow-hidden bg-bg">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-[70] focus:rounded focus:bg-info focus:px-2 focus:py-1 focus:text-on-accent">Skip to content</a>
      <aside className={cx('relative hidden shrink-0 border-r border-line bg-panel transition-[width] duration-150 lg:block', sidebarCollapsed ? 'w-[60px]' : 'w-[240px]')}>
        <Sidebar collapsed={sidebarCollapsed} onToggle={() => setSidebarCollapsed(!sidebarCollapsed)} />
      </aside>
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-black/55" onClick={() => setMobileNavOpen(false)} aria-hidden />
          <aside className="relative h-full w-[264px] border-r border-line bg-panel animate-in slide-in-from-left-8 duration-150">
            <IconButton icon={X} label="Close navigation" className="absolute right-2 top-3 z-10" onClick={() => setMobileNavOpen(false)} />
            <Sidebar collapsed={false} onNavigate={() => setMobileNavOpen(false)} />
          </aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <Topbar />
        <main id="main" className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-[1800px] p-3 md:p-6">{children}</div>
        </main>
      </div>
      <Toaster />
    </div>
  )
}
