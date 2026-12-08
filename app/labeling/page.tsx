import { Suspense } from 'react'
import Feature from '@/frontend/features/labeling/LabelingPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
