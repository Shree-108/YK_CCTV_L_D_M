// Source guard: exactly one CSV download per section (Video Analysis "Download CSV", Results "Export CSV"), both on
// the six-column report endpoints (owner brief 2026-12-06). Run: npm run test:frontend
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const src = (p) => readFileSync(new URL(`../${p}`, import.meta.url), 'utf8')

test('Video Analysis results panel: one Download CSV button, six-column report', () => {
  const s = src('features/sampled/DashboardTable.tsx')
  assert.equal(s.match(/<Button\b/g).length, 1)
  assert.equal(s.match(/>Download CSV<\/Button>/g).length, 1)
  assert.match(s, /LdmApi\.analysisReportPath\(jobId\)/)
  assert.doesNotMatch(s, /Download CSV \((full|dashboard import)\)|Detailed CSV|csv_full/)
})

test('Results page: one Export CSV button, no format dropdown, cumulative document endpoint', () => {
  const page = src('features/results/ChecksPage.tsx')
  assert.equal(page.match(/<ExportCsvButton\b/g).length, 1)
  assert.match(page, /<ExportCsvButton document query=\{exportQuery\} \/>/)
  const btn = src('features/alerts/ExportCsvButton.tsx')
  assert.doesNotMatch(btn, /<Select\b|importerQuery|Importer format/)
  assert.match(btn, /'\/api\/results\/document\.csv'/)
})
