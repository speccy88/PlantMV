// Reference values come from examples/process_trials.py and independent SciPy,
// statsmodels and scikit-learn checks. The tests themselves use only Node.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { parseText } from '../web/data.js'
import { compareCampaigns, evaluateAlarms, predictEvents, forecast, interval } from '../web/trials.js'

const { rows } = parseText(readFileSync(new URL('../web/demo.csv', import.meta.url), 'utf8'))
const trial = {
  campaign: 'campaign',
  condition: 'configuration',
  outcome: 'kwh_t',
  levels: ['0', '1'],
  aggregation: 'mean',
}
const event = {
  clock: 'timestamp',
  campaign: 'campaign',
  event: 'event_onset',
  alarm: 'alarm',
  horizon: 2,
  minutes: 15,
}
const risk = { ...event, predictors: ['vibration'], cutoff: '49', threshold: 0.15 }
const series = {
  clock: 'timestamp',
  target: 'kwh_t',
  minutes: 15,
  horizons: [1, 4, 16],
  trainPct: 75,
  lags: 12,
  season: 96,
  alpha: 1,
}
const close = (x, expected, tol = 1e-8) =>
  assert.ok(Number.isFinite(x) && Math.abs(x - expected) < tol, x + ' vs ' + expected)

test('Welch inference uses campaigns as units regardless of sampling density', () => {
  const r = compareCampaigns(rows, trial),
    d = r.effects[0]
  assert.deepEqual(
    r.summary.map((g) => g.n),
    [32, 32],
  )
  close(d.delta, -8.2946157351)
  close(d.low, -20.0815793565)
  close(d.high, 3.4923478862)
  close(d.p, 0.1635423)
  close(compareCampaigns(rows.concat(rows.slice(0, 24)), trial).effects[0].p, d.p)
  close(interval(0, 1, 1).high, 12.7062047362)
  assert.equal(interval(1, 0, 3).p, null)
})

test('Ratios use sums, missing readings invalidate a whole campaign, and denominators must be positive', () => {
  const x = rows.slice(0, 144).map((r, i) => ({ ...r, w: i + 1 }))
  const spec = { ...trial, aggregation: 'ratio', denominator: 'w' }
  x[0].kwh_t = null
  const result = compareCampaigns(x, spec)
  assert.equal(result.removed, 24)
  assert.equal(result.cells.length, 5)
  const sum = (name) => x.slice(24, 48).reduce((v, r) => v + r[name], 0)
  close(result.cells[0].y, sum('kwh_t') / sum('w'))
  x[1].w = 0
  assert.throws(() => compareCampaigns(x, spec), /positive/)
  assert.throws(() => compareCampaigns(rows, { ...trial, aggregation: 'one' }), /one row/)
})

test('Paired alignment follows block IDs and rejects duplicate units. Omnibus and rank tests include tie corrections', () => {
  const x = [10, 12, 15, 9, 10, 9, 8, 7, 10, 3, 5, 6, 2, 4, 7, 5, 3, 6, 8, 11, 10].map((y, i) => ({
    campaign: Math.floor(i / 3),
    configuration: i % 3,
    kwh_t: y,
  }))
  const spec = { ...trial, levels: [0, 1, 2], design: 'paired', aggregation: 'one' }
  const shuffled = x.map((_, i) => x[(i * 11) % x.length])
  const r = compareCampaigns(shuffled, spec)
  close(r.effects[0].p, 0.19747302644)
  close(r.effects[0].high, 2.6885295952)
  close(r.overall.stat, 6.67567567567)
  close(r.overall.df1, 1.99417334304)
  assert.ok(r.effects.every((d) => d.holm >= d.p && d.holm <= 1))
  const partial = compareCampaigns(x.slice(0, -1), spec)
  assert.equal(partial.incomplete, 1)
  assert.equal(partial.cells.length, 18)
  assert.throws(() => compareCampaigns(x.concat(x[0]), spec), /one row/)
  assert.throws(() => compareCampaigns(x, trial), /paired/)
  const friedman = compareCampaigns(x, { ...spec, rank: true })
  close(friedman.overall.p, 0.04978706837)
  close(friedman.effects[0].p, 0.25)
  assert.equal(friedman.effects[0].exact, true)
  const independent = x.map((r, i) => ({ ...r, campaign: i }))
  const config = { ...spec, design: 'independent' }
  close(compareCampaigns(independent, config).overall.p, 0.355259253538)
  const kruskal = compareCampaigns(independent, { ...config, rank: true })
  close(kruskal.overall.p, 0.430139998906)
  close(kruskal.effects[0].p, 0.56357937195)
  assert.equal(kruskal.effects[0].exact, false)
  const small = [1, 2, 3, 4, 5, 6].map((kwh_t, i) => ({ campaign: i, configuration: Number(i >= 3), kwh_t }))
  const mann = compareCampaigns(small, { ...trial, rank: true })
  close(mann.effects[0].p, 0.1)
  assert.equal(mann.effects[0].exact, true)
})

test('Grade-specific HC3 effects agree with the desktop reference. Unsupported targets are withheld', () => {
  const spec = { ...trial, design: 'adjusted', grade: 'grade', load: 'load', slopes: true }
  const { effects, interaction } = compareCampaigns(rows, spec)
  assert.deepEqual(
    effects.map((e) => e.target),
    [53.5, 53.5],
  )
  close(effects[0].delta, -22.00468806566)
  close(effects[1].delta, 5.41545659536)
  close(effects[1].se, 1.2872069479)
  close(effects[1].slopeP, 0.1404719346)
  assert.ok(interaction.p < 1e-30)
  const shifted = rows.map((r) => (r.grade || !r.configuration ? r : { ...r, load: r.load + 100 }))
  assert.equal(compareCampaigns(shifted, spec).effects.length, 1)
  const sparse = [1, 2, 10, 101, 0, 99, 100, 101].map((load, i) => ({
    load,
    campaign: i,
    configuration: Number(i >= 4),
    grade: 'A',
    kwh_t: i * i,
  }))
  assert.equal(compareCampaigns(sparse, spec).coverage[0].status, 'outside')
  assert.throws(() => compareCampaigns([{ ...rows[0], load: 2 }, ...rows], spec), /load changes/)
})

test('Prospective episode matching reproduces the documented counts and eligible exposure', () => {
  const r = evaluateAlarms(rows.slice().reverse(), event)
  assert.deepEqual([r.hits, r.missed, r.falseAlarms, r.hours, r.windows], [39, 29, 121, 352, 1408])
  close(r.falsePerHour, 0.34375)
  assert.equal(r.censoredEvents, 5)
  assert.equal(r.censoredAlarms, 15)
})

test('The first warning earns credit. Repeats, sustained alarms, simultaneous onsets and censored tails differ', () => {
  const x = rows
    .slice(0, 11)
    .map((r, i) => ({ ...r, alarm: +[0, 2, 4, 5, 6, 10].includes(i), event_onset: +[3, 4, 7].includes(i) }))
  const result = evaluateAlarms(x, { ...event, horizon: 3 })
  assert.deepEqual(
    result.alarms.map((r) => r.status),
    ['hit', 'repeat', 'hit', 'censored'],
  )
  assert.deepEqual(
    result.events.map((r) => r.status),
    ['hit', 'missed', 'hit'],
  )
  assert.equal(result.medianLead, 45)
  close(result.precision, 2 / 3)
  const unknown = x.map((r, i) => (i === 1 ? { ...r, event_onset: null } : r))
  const r = evaluateAlarms(unknown, { ...event, horizon: 3 })
  assert.equal(r.unknown, 1)
  assert.equal(r.hits, 1)
  assert.equal(r.windows, 6)
  assert.equal(
    evaluateAlarms(
      x.filter((_, i) => i !== 1),
      { ...event, horizon: 3 },
    ).windows,
    6,
  )
  assert.throws(() => evaluateAlarms(x.concat(x[0]), event), /unique/)
  assert.throws(() => evaluateAlarms(x, { ...event, minutes: 20 }), /exceeds/)
  assert.throws(() => evaluateAlarms([{ ...x[0], alarm: 2 }, ...x.slice(1)], event), /blank/)
})

test('Logistic validation prevents horizon and scaling leakage, uses whole campaigns and scores a constant baseline', () => {
  const result = predictEvents(rows, risk)
  assert.deepEqual(
    result.coverage.map((x) => x.windows),
    [1056, 352],
  )
  close(result.model.brier, 0.08331804649)
  close(result.baseline.brier, 0.08729338843)
  close(result.model.auc, 0.6678690344)
  close(result.baseline.auc, 0.5)
  close(result.coefficients[0].odds, 3.798308677)
  assert.equal(
    result.calibration.reduce((n, b) => n + b.n, 0),
    352,
  )
  const changed = rows.map((r) => (r.campaign < 49 ? r : { ...r, vibration: 0, event_onset: 0 }))
  const retest = predictEvents(changed, risk)
  assert.deepEqual(retest.coefficients, result.coefficients)
  assert.equal(retest.model.auc, null)
  assert.throws(
    () =>
      predictEvents(
        rows.map((r, i) => (i === 1200 ? { ...r, campaign: 1 } : r)),
        risk,
      ),
    /intact/,
  )
  assert.throws(() => predictEvents(rows, { ...risk, predictors: ['event_onset'] }), /distinct/)
  assert.throws(
    () =>
      predictEvents(
        rows.map((r) => ({ ...r, vibration: 1 })),
        risk,
      ),
    /constant/,
  )
})

test('Direct ridge validation matches standardized scikit-learn fits at common origins. Refits are future-only', () => {
  const r = forecast(rows, series)
  assert.equal(r.test, 369)
  assert.ok(r.metrics.every((m) => m.n === r.test))
  const scores = r.metrics.filter((m) => m.method === 'ridge')
  close(scores[0].mae, 3.55734158)
  close(scores[1].mae, 7.99600995)
  close(scores[2].mae, 18.50789424)
  close(r.points[0].ridge, 1568.8405631)
  close(r.future[2].ridge, 1552.21739927)
  assert.equal(r.future[0].time, '2025-01-17T00:00:00.000Z')
  const other = forecast(
    rows.map((r, i) => (i < 1152 ? r : { ...r, kwh_t: r.kwh_t + 50 })),
    series,
  )
  assert.deepEqual(other.fit, r.fit)
  assert.notDeepEqual(other.refit, r.refit)
  assert.equal(other.points[0].ridge, r.points[0].ridge)
})

test('Forecasts honor gaps, campaign breaks and missing tail values. The seasonal horizon wraps to past observations', () => {
  const x = rows.slice(0, 100).map((r, i) => ({ ...r, kwh_t: i % 4 }))
  const spec = { ...series, season: 4, horizons: [1, 7], lags: 0 }
  const r = forecast(x, spec)
  assert.equal(r.future[1].seasonal, 2)
  assert.equal(r.metrics[1].mae, 0)
  assert.equal(r.metrics[1].mase, null)
  assert.equal(
    forecast(
      x.map((r, i) => (i === 99 ? { ...r, kwh_t: null } : r)),
      spec,
    ).future.length,
    0,
  )
  const gap = forecast(
    x.filter((_, i) => i !== 83),
    spec,
  )
  const split = forecast(x, { ...spec, campaign: 'campaign' })
  assert.ok(gap.test < r.test && split.test < r.test)
  for (const v of gap.points) assert.equal(Date.parse(v.time) - Date.parse(v.origin), v.horizon * 900000)
  assert.throws(() => forecast(x, { ...spec, horizons: [0] }), /horizons/)
})

test('An optional delayed process input is visible only when published, including after the final refit', () => {
  const spec = { ...series, lags: 2, season: 0, horizons: [1], aux: 'input', delay: 2, alpha: 1e-5 }
  const input = (i) => Math.sin(i * i * 0.41)
  const x = rows.slice(0, 180).map((r, i) => ({ ...r, kwh_t: input(i - 3), input: input(i) }))
  const r = forecast(x, spec)
  close(r.fit[0].extraWeights[0], 1, 1e-6)
  assert.ok(r.metrics[1].mae < 1e-6)
  const changed = x.map((r, i) => (i < 178 ? r : { ...r, input: null }))
  assert.deepEqual(forecast(changed, spec).future, r.future)
  changed[177].input = null
  assert.equal(forecast(changed, spec).future.length, 0)
  assert.throws(() => forecast(x, { ...spec, delay: -1 }), /delay/)
})
