import { Suspense } from 'react'
import Feature from '@/frontend/features/sampled/VideoAnalysisHub'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
