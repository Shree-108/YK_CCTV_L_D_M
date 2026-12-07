import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/WeeklyPage'

export const metadata = { title: 'Voice · Weekly Analytics' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
