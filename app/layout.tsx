import type { Metadata, Viewport } from 'next'
import { headers } from 'next/headers'
import './globals.css'
import { AppProvider } from '@/frontend/stores/app'
import { AppShell } from '@/frontend/components/shell/AppShell'

// One browser tab title on every page (owner brief 2026-12-08): no page sets its own title.
export const metadata: Metadata = {
  title: 'Litter Detection Model',
  description: 'Check photos and videos for litter.',
  icons: { icon: [{ url: '/ldm/icon.svg', type: 'image/svg+xml' }] },
}

export const viewport: Viewport = {
  colorScheme: 'dark light',
  themeColor: '#0a0a0a',
}

// Applies the saved theme before first paint (prevents a light/dark flash).
const THEME_SCRIPT = `(function(){try{var t=JSON.parse(localStorage.getItem('lm.theme')||'"dark"');var d=t==='dark'||(t==='system'&&!matchMedia('(prefers-color-scheme: light)').matches);document.documentElement.dataset.theme=d?'dark':'light'}catch(e){document.documentElement.dataset.theme='dark'}})()`

export default async function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  // per-request nonce from proxy.ts (Content-Security-Policy): the only inline script must carry it
  const nonce = (await headers()).get('x-nonce') ?? undefined
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <head>
        <script nonce={nonce} dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body>
        <AppProvider>
          <AppShell>{children}</AppShell>
        </AppProvider>
      </body>
    </html>
  )
}
