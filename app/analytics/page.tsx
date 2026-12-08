import { Suspense } from 'react'
import Feature from '@/frontend/features/analytics/AnalyticsPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
