import { Suspense } from 'react'
import Feature from '@/frontend/features/simple/AnalysisPage'

// Opening page: Analysis (owner brief 2026-12-08). The browser tab title is set once in app/layout.tsx.
export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
