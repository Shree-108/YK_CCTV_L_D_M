import { Suspense } from 'react'
import Feature from '@/frontend/features/system/SystemHealthPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
