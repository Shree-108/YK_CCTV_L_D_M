import { Suspense } from 'react'
import Feature from '@/frontend/features/results/ChecksPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
