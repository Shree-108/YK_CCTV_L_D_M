import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/RequestsPage'

export const metadata = { title: 'Voice · Product Requests' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
