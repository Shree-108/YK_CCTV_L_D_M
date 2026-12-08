import { Suspense } from 'react'
import Feature from '@/frontend/features/cameras/LivePage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
