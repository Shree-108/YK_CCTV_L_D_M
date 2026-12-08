import { Suspense } from 'react'
import Feature from '@/frontend/features/system/HelpCenterPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
