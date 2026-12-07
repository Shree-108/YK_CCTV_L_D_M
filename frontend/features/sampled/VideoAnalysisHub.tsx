'use client'

// Video Analysis: the four-screenshot quick check. In the database-free S3 app it is the only mode (the full-video
// tracking analysis needs the SQLite backend and is not served); results are stored in S3.
import { PageHeader } from '../../components/ui/primitives'
import SampledAnalysisPage from './SampledAnalysisPage'

export default function VideoAnalysisHub() {
  return (
    <div className="flex flex-col gap-4">
      <PageHeader title="Video Analysis" />
      <SampledAnalysisPage />
    </div>
  )
}
