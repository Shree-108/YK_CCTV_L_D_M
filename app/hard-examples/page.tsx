import { Suspense } from 'react'
import Feature from '@/frontend/features/data/HardExamplesPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
