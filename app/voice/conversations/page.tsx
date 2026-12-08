import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/ConversationsPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
