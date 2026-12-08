import { Suspense } from 'react'
import Feature from '@/frontend/features/alerts/HistoryPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
