import test from 'node:test'
import assert from 'node:assert/strict'
import { aggregateEnergy, fitEnergy, readEnergyModel, scoreEnergy } from '../web/energy.js'

const base = {
  time: 'stamp',
  target: 'reading',
  predictors: ['x'],
  zone: 'UTC',
  period: 'hour',
  role: 'start',
  end: '',
  minutes: 60,
  unit: 'MW',
  method: 'ols',
  components: 1,
  rule: 'iqr',
  multiplier: 1.5,
  exclude: false,
  reason: '',
}
const instant = (hours, start = '2025-01-01T00:00Z') =>
  new Date(Date.parse(start) + hours * 3600000).toISOString()
const row = (h, reading = 1, x = 2) => ({ stamp: instant(h), reading, x })
const close = (actual, expected, tol = 1e-9) =>
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tol, actual + ' vs ' + expected)

test('Constant power follows Toronto local time through 23 and 25 hour days', () => {
  for (const [start, n] of [
    ['2025-03-09T00:00:00-05:00', 23],
    ['2025-11-02T00:00:00-04:00', 25],
  ]) {
    const rows = Array.from({ length: n }, (_, i) => ({ ...row(i), stamp: instant(i, start) }))
    const c = { ...base, zone: 'America/Toronto', period: 'day' }
    const days = aggregateEnergy(rows, c)
    assert.equal(days.length, 1)
    assert.equal(days[0].hours, n)
    assert.equal(days[0].measured, n)
    assert.equal(days[0].meterCoverage, 1)
    assert.equal(days[0].name, start.slice(0, 10))
    const hours = aggregateEnergy(rows, { ...c, period: 'hour' })
    assert.equal(new Set(hours.map((p) => p.name)).size, n)
    assert.equal(hours.filter((p) => p.name.includes(' 01:00 ')).length, n === 25 ? 2 : 1)
    assert.ok(hours.every((p) => p.hours === 1 && p.mw === 1))
  }
})

test('Convert kW and interval kWh once and weight predictors by overlap', () => {
  const c = { ...base, unit: 'kW', end: 'end' }
  const data = [
    { ...row(0, 2000, 8), end: instant(0.25) },
    { ...row(0.25, 1000, 4), end: instant(2) },
  ]
  const p = aggregateEnergy(data.reverse(), c)
  close(p[0].measured, 1.25)
  close(p[1].measured, 1)
  close(p[0].x[0], 5)
  const e = aggregateEnergy([{ ...row(0, 12000), end: instant(2) }], { ...c, unit: 'kWh' })
  assert.deepEqual(
    e.map((x) => x.measured),
    [6, 6],
  )
  const [a] = aggregateEnergy([row(0.5, 2), row(1, 1)], { ...base, minutes: 30, unit: 'MWh', role: 'end' })
  assert.equal(a.start, instant(0))
  assert.equal(a.mw, 3)
})

test('Point integration splits a ramp and leaves long gaps empty', () => {
  const c = { ...base, role: 'sample', minutes: 120 }
  const p = aggregateEnergy([row(0, 0, 2), row(2, 4, 6), row(5, 8, 12)], c)
  assert.deepEqual(
    p.map((r) => r.measured),
    [1, 3, null, null, null],
  )
  assert.deepEqual(
    p.map((r) => r.x[0]),
    [3, 5, null, null, null],
  )
  assert.equal(p[2].reason, 'meter')
  assert.throws(() => aggregateEnergy([row(0), row(1)], { ...c, unit: 'kWh' }), /unit/)
})

test('Reject ambiguous, invalid and overlapping timestamps and duplicate mappings', () => {
  for (const stamp of ['2025-10-01T02:00', '2025-02-30T00:00Z', null, '2025-01-02T24:00Z']) {
    assert.throws(() => aggregateEnergy([{ ...row(0), stamp }], base), /time/)
  }
  for (const h of [0, 0.5]) assert.throws(() => aggregateEnergy([row(0), row(h)], base), /overlap/)
  assert.throws(() => aggregateEnergy([row(0)], { ...base, predictors: ['reading'] }), /mapping/)
  assert.throws(() => aggregateEnergy([row(0)], { ...base, minutes: 0 }), /settings/)
})

test('Distinguish genuine zero, partial power, missing predictors and missing intervals', () => {
  const p = aggregateEnergy(
    [row(0, 0), row(0.5, 0), row(1, 4), row(1.5, null), row(3, 3, null), row(3.5, 3)],
    { ...base, minutes: 30 },
  )
  assert.deepEqual(
    p.map((r) => r.measured),
    [0, 2, null, 3],
  )
  assert.deepEqual(
    p.map((r) => r.reason),
    ['', 'meter', 'meter', 'driver'],
  )
  assert.deepEqual(
    p.map((r) => r.jointCoverage),
    [1, 0.5, 0, 0.5],
  )
  assert.equal(p[1].mw, null)
  assert.equal(p[3].x[0], null)
})

test('Screening uses training meter values, before predictor exclusions. Flagging is separate from exclusion.', () => {
  const data = [1, 2, 3, 4, 5, 6, 7, 100, 900].map((v, i) => row(i, v, i === 0 ? null : i))
  const p = aggregateEnergy(data, base)
  const m = fitEnergy(p, base, 8)
  assert.deepEqual(m.limits, [-2.5, 11.5])
  assert.equal(m.refN, 8)
  assert.equal(m.n, 7)
  assert.equal(scoreEnergy(p, m)[7].flag, true)
  assert.throws(() => fitEnergy(p, { ...base, exclude: true }, 8), /reason/)
  const c = { ...base, exclude: true, reason: 'Instrument check' }
  const reviewed = fitEnergy(p, c, 8)
  assert.equal(reviewed.n, 6)
  const changed = aggregateEnergy(data.slice(0, 8).concat(row(8, 11.5, 5)), base)
  assert.deepEqual(fitEnergy(changed, c, 8), reviewed)
  assert.equal(scoreEnergy(changed, reviewed)[8].flag, false)
  assert.equal(scoreEnergy(p, reviewed)[8].savings, null)
  assert.equal(scoreEnergy(p, reviewed)[8].reason, 'flag')
  const sd = fitEnergy(p, { ...base, rule: 'sd', multiplier: 1 }, 5)
  close(sd.limits[0], 3 - Math.sqrt(2.5))
})

test('OLS and PLS recover a linear baseline. Frozen replay preserves signed savings on later data only.', () => {
  const rows = Array.from({ length: 16 }, (_, i) => {
    const z = (i % 3) - 1
    return { ...row(i, 5 + 2 * i - 0.5 * z + (i === 14 ? 1 : i === 15 ? -4 : 0), i), z }
  })
  for (const method of ['ols', 'pls']) {
    const c = { ...base, method, predictors: ['x', 'z'], components: 2 }
    const p = aggregateEnergy(rows, c)
    const m = fitEnergy(p, c, 14)
    close(m.intercept, 5)
    close(m.slopes[0], 2)
    close(m.slopes[1], -0.5)
    const fixed = readEnergyModel(JSON.stringify(m))
    const result = scoreEnergy(p, fixed)
    assert.deepEqual(result, scoreEnergy(p, m))
    assert.equal(result[13].savings, null)
    assert.equal(result[14].phase, 'follow')
    assert.equal(result[14].extra, true)
    close(result[14].residual, 1)
    close(result[14].savings, -1)
    close(result[15].savings, 4)
    const later = scoreEnergy(aggregateEnergy(rows.slice(14), fixed.config), fixed)
    assert.deepEqual(later, result.slice(14))
    assert.throws(() => readEnergyModel(JSON.stringify({ ...m, slopes: [2, null] })), /model/)
    assert.throws(() => readEnergyModel('{}'), /model/)
  }
})

test('Fixed mean power converts to adjusted MWh over actual hours', () => {
  const c = { ...base, zone: 'America/Toronto', period: 'day' }
  const rows = Array.from({ length: 24 * 5 + 23 }, (_, i) => {
    const x = Math.floor(i / 24)
    return { stamp: instant(i, '2025-03-04T05:00Z'), x, reading: 3 + x - Number(x === 5) }
  })
  const p = aggregateEnergy(rows, c)
  const last = scoreEnergy(p, fitEnergy(p, c, 5)).at(-1)
  close(last.adjusted, 8 * 23)
  close(last.savings, 23)
})

test('Check model dates, training rank and pre-training replay', () => {
  const rows = Array.from({ length: 10 }, (_, i) => ({ ...row(i, i + 3, i), redundant: 2 * i }))
  const c = { ...base, predictors: ['x', 'redundant'] }
  assert.throws(() => fitEnergy(aggregateEnergy(rows, c), c, 7), /rank/)
  const p = aggregateEnergy(rows, base)
  const model = fitEnergy(p.slice(2), base, 5)
  const earlier = scoreEnergy(p, model)[0]
  assert.equal(earlier.phase, 'prior')
  assert.equal(earlier.savings, null)
  assert.throws(() => readEnergyModel(JSON.stringify({ ...model, end: instant(7.5) })), /model/)
  assert.throws(() => fitEnergy(p, { ...base, method: 'pls', components: 2 }, 5), /components/)
})
