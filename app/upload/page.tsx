import { Suspense } from 'react'
import Feature from '@/frontend/features/detection/UploadPage'

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
