'use client'

// Application shell of the two-page app: sidebar (Analysis, Result), top bar with the page name and the alerts bell.
// The Yatrikart card at the top of the sidebar opens the Result dashboard. No version or technical information is
// shown anywhere in the shell.
import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { useEffect, type ReactNode } from 'react'
import { ChevronsLeft, ChevronsRight, Menu, X } from 'lucide-react'
import { cx } from '../../lib/format'
import { asset } from '../../lib/paths'
import { useApp } from '../../stores/app'
import { IconButton } from '../ui/primitives'
import { Toaster } from '../ui/overlay'
import { AlertsBell } from '../../features/simple/AlertsBell'
import { NAV, navFor } from './nav'

const APP_NAME = 'Litter Detection Model'

/** Yatrikart card: logo + app name; opens the Result dashboard. Logo is white; inverted in light theme. */
function Brand({ collapsed, onNavigate }: { collapsed?: boolean; onNavigate?: () => void }) {
  return (
    <Link href="/result" onClick={onNavigate} aria-label="Yatrikart: open the Result dashboard" title="Open the Result dashboard"
      className={cx('flex h-16 shrink-0 items-center hover:opacity-90', collapsed ? 'justify-center px-0' : 'px-5')}>
      {collapsed ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={asset('/brand/yatrikart-mark.png')} alt="" className="brand-logo h-7 w-auto select-none" draggable={false} />
      ) : (
        <span className="flex min-w-0 flex-col gap-1">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={asset('/brand/yatrikart-wordmark.png')} alt="" className="brand-logo h-[19px] w-auto self-start select-none" draggable={false} />
          <span className="truncate text-[14px] font-semibold text-fg">{APP_NAME}</span>
        </span>
      )}
    </Link>
  )
}

// ---------------------------------------------------------------- sidebar
function Sidebar({ collapsed, onNavigate, onToggle }: { collapsed: boolean; onNavigate?: () => void; onToggle?: () => void }) {
  const active = navFor(usePathname())
  return (
    <nav aria-label="Primary" className="flex h-full flex-col">
      <Brand collapsed={collapsed} onNavigate={onNavigate} />
      <ul className="flex min-h-0 flex-1 flex-col gap-1.5 overflow-y-auto px-3 py-5">
        {NAV.map((it) => {
          const on = active?.href === it.href
          return (
            <li key={it.href}>
              <Link href={it.href} onClick={onNavigate} title={collapsed ? it.label : undefined} aria-current={on ? 'page' : undefined}
                className={cx('flex h-12 items-center gap-3.5 rounded-xl text-[16px] transition-colors',
                  collapsed ? 'justify-center' : 'px-4',
                  on ? 'bg-info-bg font-semibold text-info shadow-[inset_2px_0_0_var(--info)]' : 'text-fg-2 hover:bg-hover hover:text-fg')}>
                <it.icon className="size-5 shrink-0" aria-hidden />
                {!collapsed && <span className="truncate">{it.label}</span>}
              </Link>
            </li>
          )
        })}
      </ul>
      {onToggle && (
        <div className={cx('flex shrink-0 items-center border-t border-line py-3', collapsed ? 'justify-center px-2' : 'justify-end px-3')}>
          <button onClick={onToggle} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="inline-flex size-10 shrink-0 items-center justify-center rounded-xl text-fg-3 hover:bg-hover hover:text-fg">
            {collapsed ? <ChevronsRight className="size-5" /> : <ChevronsLeft className="size-5" />}
          </button>
        </div>
      )}
    </nav>
  )
}

// ---------------------------------------------------------------- top bar
function Topbar() {
  const item = navFor(usePathname())
  const { setMobileNavOpen } = useApp()
  return (
    <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center gap-3 border-b border-line bg-bg/90 px-3 backdrop-blur md:px-6">
      <IconButton icon={Menu} label="Open menu" className="lg:hidden" onClick={() => setMobileNavOpen(true)} />
      <div className="min-w-0 flex-1">
        <div className="truncate text-[11px] font-semibold uppercase tracking-[0.1em] text-fg-3">{APP_NAME}</div>
        <div className="truncate text-[17px] font-semibold text-fg">{item?.label ?? APP_NAME}</div>
      </div>
      <AlertsBell />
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
      <aside className={cx('relative hidden shrink-0 border-r border-line bg-sidebar transition-[width] duration-150 lg:block', sidebarCollapsed ? 'w-[72px]' : 'w-[250px]')}>
        <Sidebar collapsed={sidebarCollapsed} onToggle={() => setSidebarCollapsed(!sidebarCollapsed)} />
      </aside>
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-black/55" onClick={() => setMobileNavOpen(false)} aria-hidden />
          <aside className="relative h-full w-[270px] border-r border-line bg-sidebar animate-in slide-in-from-left-8 duration-150">
            <IconButton icon={X} label="Close menu" className="absolute right-2 top-4 z-10" onClick={() => setMobileNavOpen(false)} />
            <Sidebar collapsed={false} onNavigate={() => setMobileNavOpen(false)} />
          </aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <Topbar />
        <main id="main" className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-[1800px] px-4 py-6 md:px-8 md:py-9">{children}</div>
        </main>
      </div>
      <Toaster />
    </div>
  )
}
