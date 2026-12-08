import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/NotificationsPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
