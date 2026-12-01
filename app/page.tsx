import { redirect } from 'next/navigation'

// The database-free S3 app has no overview dashboard: the start page is Video Analysis.
export default function Page() {
  redirect('/detect/video')
}
