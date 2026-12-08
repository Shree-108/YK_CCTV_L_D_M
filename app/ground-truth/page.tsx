import { Suspense } from 'react'
import Feature from '@/frontend/features/data/GroundTruthPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
