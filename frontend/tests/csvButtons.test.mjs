// Source guard: exactly one CSV download per section (Video Analysis "Download CSV", Results "Export CSV"), both on
// the 11-column document endpoints. Run: npm run test:frontend
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const src = (p) => readFileSync(new URL(`../${p}`, import.meta.url), 'utf8')

test('Video Analysis results panel: one Download CSV button, document format only', () => {
  const s = src('features/sampled/DashboardTable.tsx')
  assert.equal(s.match(/<Button\b/g).length, 1)
  assert.equal(s.match(/>Download CSV<\/Button>/g).length, 1)
  assert.match(s, /videoDashboardReportPath\(jobId, 'document'\)/)
  assert.doesNotMatch(s, /Download CSV \((full|dashboard import)\)|Detailed CSV|csv_full/)
})

test('Results page: one Export CSV button, no format dropdown, cumulative document endpoint', () => {
  const page = src('features/results/ChecksPage.tsx')
  assert.equal(page.match(/<ExportCsvButton\b/g).length, 1)
  assert.match(page, /<ExportCsvButton document \/>/)
  const btn = src('features/alerts/ExportCsvButton.tsx')
  assert.doesNotMatch(btn, /<Select\b|importerQuery|Importer format/)
  assert.match(btn, /'\/api\/results\/document\.csv'/)
})
