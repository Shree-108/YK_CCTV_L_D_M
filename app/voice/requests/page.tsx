import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/RequestsPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
