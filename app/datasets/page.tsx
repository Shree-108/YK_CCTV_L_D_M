import { Suspense } from 'react'
import Feature from '@/frontend/features/data/DatasetsPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
