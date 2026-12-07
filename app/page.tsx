import { Suspense } from 'react'
import Feature from '@/frontend/features/ldm/DashboardPage'

export const metadata = { title: 'Dashboard' }

// Start page: the dashboard of validated results (owner brief 2026-12-06).
export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
