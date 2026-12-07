import { Suspense } from 'react'
import Feature from '@/frontend/features/voice/ConversationsPage'

export const metadata = { title: 'Voice · Conversations' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
