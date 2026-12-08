import { Suspense } from 'react'
import Feature from '@/frontend/features/sampled/ResultsDashboard'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
