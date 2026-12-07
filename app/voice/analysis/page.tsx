import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/AnalysisPage'

export const metadata = { title: 'Voice · Audio/Video Analysis' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
