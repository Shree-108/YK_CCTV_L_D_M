import { Suspense } from 'react'
import Feature from '@/frontend/features/sampled/ImageAnalysis'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
