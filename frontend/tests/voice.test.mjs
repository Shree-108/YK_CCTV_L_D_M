// Unit tests: Voice Analytics display rules (frontend/lib/voice.ts). Run: npm run test:frontend
import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  bySpeaker, clock, fulfillmentInfo, lastWeeksRange, periodLabel, pivot, reasonLabel, stageProgress, validateVoiceFile,
} from '../lib/voice.ts'

test('fulfilment labels and tones; unknown status falls back to text', () => {
  assert.deepEqual([fulfillmentInfo('FULFILLED').tone, fulfillmentInfo('NOT_FULFILLED').tone, fulfillmentInfo('UNKNOWN').tone],
    ['ok', 'crit', 'neutral'])
  assert.match(fulfillmentInfo('UNKNOWN').hint, /available.*never/i)
  assert.equal(fulfillmentInfo('SOMETHING_ELSE').label, 'something else')
  assert.equal(reasonLabel('availability_only'), 'available, no purchase heard')
  assert.equal(reasonLabel('new_code'), 'new code')
})

test('recording clock', () => {
  assert.equal(clock(0), '0:00')
  assert.equal(clock(75.9), '1:15')
  assert.equal(clock(3725), '1:02:05')
  assert.equal(clock(null), '—')
})

test('stage progress: latest job per stage, current stage, first error', () => {
  const jobs = [
    { stage: 'extract', status: 'succeeded', created_ts: '1' },
    { stage: 'asr', status: 'failed', error: 'model missing', created_ts: '1' },
    { stage: 'asr', status: 'running', created_ts: '2' },  // retried: newer job wins
    { stage: 'vad', status: 'succeeded', created_ts: '1' },
    { stage: 'roles', status: 'pending', created_ts: '1' },
  ]
  const p = stageProgress(jobs)
  assert.deepEqual(p.rows.map((r) => r.stage), ['extract', 'vad', 'asr', 'roles'])  // pipeline order
  assert.equal(p.progress, 0.5)
  assert.equal(p.current, 'Transcription')
  assert.equal(p.error, null)
  assert.equal(p.finished, false)
  const failed = stageProgress([{ stage: 'extract', status: 'failed', error: 'no audio stream', created_ts: '1' }])
  assert.equal(failed.error, 'Extract audio (FFmpeg): no audio stream')
  assert.equal(failed.finished, true)
  assert.deepEqual(stageProgress([]).progress, 0)
})

test('product x period pivot fills missing periods with 0', () => {
  const m = pivot([{ product: 'Cola', by_period: { '2026-W48': 2 }, unfulfilled_by_period: { '2026-W48': 1 } }],
    ['2026-W47', '2026-W48'])
  assert.deepEqual(m, [{ product: 'Cola', requests: [0, 2], unfulfilled: [0, 1] }])
  assert.equal(periodLabel('2026-W48'), 'W48 2026')
  assert.equal(periodLabel('2026-11-30'), '2026-11-30')
})

test('last N weeks starts on a Monday', () => {
  const wed = new Date(2026, 11, 2)  // Wednesday 2 Dec 2026
  assert.deepEqual(lastWeeksRange(1, wed), { from: '2026-11-30', to: '2026-12-02' })
  assert.deepEqual(lastWeeksRange(2, wed), { from: '2026-11-23', to: '2026-12-02' })
  const sun = new Date(2026, 10, 29)
  assert.equal(lastWeeksRange(1, sun).from, '2026-11-23')
})

test('turns grouped per speaker with talk time', () => {
  const g = bySpeaker([
    { speaker: 'S2', start_s: 3, end_s: 4, role: 'shopkeeper' },
    { speaker: 'S1', start_s: 0, end_s: 2, role: 'customer' },
    { speaker: 'S1', start_s: 5, end_s: 6.5, role: 'customer' },
  ])
  assert.deepEqual(g.map((x) => [x.speaker, x.turns.length, x.talk_s]), [['S1', 2, 3.5], ['S2', 1, 1]])
})

test('upload validation', () => {
  assert.equal(validateVoiceFile({ name: 'clip.MP4', size: 10 }), null)
  assert.equal(validateVoiceFile({ name: 'audio.wav', size: 10 }), null)
  assert.match(validateVoiceFile({ name: 'notes.txt', size: 10 }), /Unsupported/)
  assert.match(validateVoiceFile({ name: 'a.wav', size: 0 }), /empty/)
  assert.match(validateVoiceFile({ name: 'a.wav', size: 600 * 1024 * 1024 }), /too large/)
})
