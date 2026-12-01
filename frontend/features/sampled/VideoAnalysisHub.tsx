'use client'

// Video Analysis: the four-screenshot quick check. In the database-free S3 app it is the only mode (the full-video
// tracking analysis needs the SQLite backend and is not served); results are stored in S3.
import Link from 'next/link'
import { BarChart3 } from 'lucide-react'
import { PageHeader } from '../../components/ui/primitives'
import SampledAnalysisPage from './SampledAnalysisPage'

export default function VideoAnalysisHub() {
  return (
    <div className="flex flex-col gap-4">
      <PageHeader title="Video Analysis"
        description="Quick check: four screenshots of the video are analysed; the annotated screenshots and the CSV are stored in S3 automatically."
        actions={
          <Link href="/checks" className="inline-flex h-8 items-center gap-1.5 rounded-md border border-line bg-panel-2 px-3 text-[13px] font-medium text-fg hover:border-line-strong hover:bg-hover">
            <BarChart3 className="size-3.5" aria-hidden />Quick-check results
          </Link>} />
      <SampledAnalysisPage />
    </div>
  )
}
