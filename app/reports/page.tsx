import { Suspense } from 'react'
import Feature from '@/frontend/features/analytics/ReportsPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
