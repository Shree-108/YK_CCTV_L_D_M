// Unit tests: automatic Captured Date (frontend/lib/capturedDate.ts). Run: npm run test:frontend
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { displayDate, istDate } from '../lib/capturedDate.ts'

test('Captured Date is the Asia/Kolkata date in DD-MM-YYYY, whatever the browser timezone', () => {
  // 2026-12-01 18:29:59 UTC = 23:59:59 IST (still the 1st); 18:30:00 UTC = 00:00 IST on the 2nd
  assert.deepEqual(istDate(new Date('2026-12-01T18:29:59Z')), { iso: '2026-12-01', display: '01-12-2026' })
  assert.deepEqual(istDate(new Date('2026-12-01T18:30:00Z')), { iso: '2026-12-02', display: '02-12-2026' })
  // month / year rollover
  assert.deepEqual(istDate(new Date('2026-12-31T18:30:00Z')), { iso: '2027-01-01', display: '01-01-2027' })
})

test('displayDate converts the server analysis date and rejects anything else', () => {
  assert.equal(displayDate('2026-12-02'), '02-12-2026')
  assert.equal(displayDate('2026-12-02T00:00:00+05:30'), '')
  assert.equal(displayDate(null), '')
  assert.equal(displayDate(undefined), '')
})
