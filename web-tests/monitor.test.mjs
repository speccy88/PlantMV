import test from 'node:test'
import assert from 'node:assert/strict'
import { monitor } from '../web/monitor.js'
import { fitModels, exportSensor } from '../web/models.js'

const settings = {
  mode: 'value',
  key: 'x',
  count: 3,
  auto: false,
  low: -2,
  high: 2,
  lambda: 0.2,
  L: 3,
  k: 0.5,
  h: 5,
  gap: 30,
}
const run = (x, opts = {}) =>
  monitor(
    x.map((value) => ({ x: value })),
    ['x'],
    null,
    { ...settings, ...opts },
  )
const close = (v, expected) => assert.ok(Math.abs(v - expected) < 1e-11, `${v} ≠ ${expected}`)

test('Reference statistics and limits are independent of all later measurements', () => {
  const a = run([-1, 0, 1, 2, 3, 4], { auto: true })
  const b = run([-1, 0, 1, 1000, -50, null, 9000], { auto: true })
  assert.deepEqual(a.summary, b.summary)
  assert.equal(a.low, -3)
  assert.equal(b.high, 3)
  assert.deepEqual(
    a.records.slice(3).map((r) => r.signal),
    ['normal', 'normal', 'high'],
  )
  assert.ok(a.records.slice(0, 3).every((r) => r.phase === 'reference' && !r.signal))
})

test('Manual limits are strict, allow zero and support one-sided monitoring', () => {
  const a = run([-1, 0, 1, -1, 0, 1, null], { low: null, high: 0 })
  assert.deepEqual(
    a.records.slice(3).map((r) => r.signal),
    ['normal', 'normal', 'high', 'unknown'],
  )
  const blank = run([-1, 0, 1, 300], { low: null, high: null })
  assert.equal(blank.records[3].signal, 'unset')
  const constant = run([3, 3, 3, 4], { auto: true })
  assert.equal(constant.records[3].signal, 'unset')
  assert.equal(constant.records[3].ewma, 'unset')
  assert.equal(run([3, 3, 3, 4]).records[3].signal, 'high')
})

test('Startup EWMA, two-sided CUSUM and episode boundaries follow hand calculations', () => {
  const a = run([-1, 0, 1, 4, 4, null, 4, 0, -4, -4])
  const [first, second, missing, reset] = a.records.slice(3)
  close(first.ew, 0.8)
  close(first.bound, 0.6)
  close(second.ew, 1.44)
  close(second.bound, 3 * 0.2 * Math.sqrt(1 + 0.8 ** 2))
  assert.equal(first.cusum, 'normal')
  assert.equal(second.plus, 7)
  assert.equal(second.cusum, 'high')
  assert.equal(missing.cusum, 'unknown')
  assert.equal(missing.ewma, 'unknown')
  assert.equal(reset.plus, 3.5)
  close(reset.ew, 0.8)
  assert.equal(a.records.at(-1).minus, -7)
  const e = a.episodes.filter((r) => r.detector === 'signal')
  assert.deepEqual(
    e.map((r) => [r.start, r.end, r.count, r.peak]),
    [
      [4, 5, 2, 4],
      [7, 7, 1, 4],
      [9, 10, 2, -4],
    ],
  )
})

test('CUSUM tracks upward and downward streams independently with no automatic reset after a signal', () => {
  const a = run([-1, 0, 1, 20, -7])
  assert.equal(a.records.at(-1).cusum, 'both')
  assert.deepEqual(
    a.episodes.filter((e) => e.detector === 'cusum').map((e) => [e.side, e.count]),
    [
      ['high', 2],
      ['low', 1],
    ],
  )
})

test('UTC cutoff keeps ties together. Time gaps, ties and missing timestamps interrupt streams', () => {
  const base = Date.UTC(2025, 0, 1)
  const iso = (i) => new Date(base + i * 60000).toISOString()
  const rows = [1, 0, 2, 3, 4, 45, 45, null].map((i) => ({
    date: i === null ? null : iso(i),
    x: i !== null && i < 3 ? i - 1 : 4,
  }))
  const a = monitor(rows, ['date', 'x'], 'date', { ...settings, cutoff: iso(3) })
  assert.deepEqual(
    a.records.slice(0, 3).map((r) => r.value),
    [-1, 0, 1],
  )
  assert.equal(a.records.at(-1).signal, 'unknown')
  assert.deepEqual(
    a.episodes.filter((e) => e.detector === 'signal').map((e) => e.count),
    [2, 1, 1],
  )
  assert.equal(a.records[5].plus, 3.5)
  assert.equal(a.records[6].plus, 3.5)
})

test('Saved soft sensor residual is measured minus predicted and requires complete inputs', () => {
  const rows = [1, 2, 3, 4, 5].map((x) => ({ x, y: 2 * x + 1 }))
  const m = fitModels(
    rows.map((r) => [r.x]),
    rows.map((r) => r.y),
    3,
  )
  const sensor = exportSensor(m.ols, m, 'y', ['x'])
  rows.push({ x: null, y: 10 }, { x: 1, y: null }, { x: 3, y: 11 })
  const s = { ...settings, mode: 'sensor', sensor }
  const a = monitor(rows, ['x', 'y'], null, s)
  assert.equal(a.records[5].signal, 'unknown')
  assert.equal(a.records[6].signal, 'unknown')
  close(a.records.at(-1).value, 4)
  assert.equal(a.records.at(-1).signal, 'high')
  assert.throws(() => monitor(rows, ['x'], null, s), /target/)
  assert.throws(() => monitor(rows, ['y'], null, s), /missing/)
})

test('Reference, cutoff and drift settings are validated', () => {
  const x = [-1, 0, 1, 4]
  assert.throws(() => run(x, { count: 4 }), /sample/)
  assert.throws(() => run(x, { count: 1.5 }), /cutoff/)
  assert.throws(() => run([-1, null, null, 4]), /sample/)
  for (const s of [
    { lambda: 0 },
    { lambda: 1.1 },
    { L: -1 },
    { high: -3 },
    { gap: -1 },
    { h: 0 },
    { k: -1 },
  ]) {
    assert.throws(() => run(x, s), /limits/)
  }
})
