import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/NotificationsPage'

export const metadata = { title: 'Voice · Notifications' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
