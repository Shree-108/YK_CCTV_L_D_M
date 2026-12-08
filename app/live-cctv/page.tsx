import { Suspense } from 'react'
import Feature from '@/frontend/features/cameras/LiveCctvPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
