import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  applySensor,
  biplotPlane,
  exportSensor,
  exportPCA,
  loadingRows,
  fitModels,
  fitPCA,
  metrics,
  partition,
} from '../web/models.js'

const close = (x, expected, tol = 1e-9) => {
  assert.ok(Number.isFinite(x) && Math.abs(x - expected) < tol, `${x} ≠ ${expected}`)
}
const rows = readFileSync(new URL('../web/demo.csv', import.meta.url), 'utf8')
  .trim()
  .split(/\r?\n/)
const header = rows.shift().split(',')
const demo = rows.map((line) =>
  Object.fromEntries(line.split(',').map((s, i) => [header[i], i ? Number(s) : s])),
)
const predictors = ['load', 'vibration', 'temperature_c']
const { X, split: n } = partition(demo, predictors, 'timestamp', 20)
const y = demo.map((r) => r.kwh_t)
const sensors = demo.map((r) => [r.load, r.kwh_t, r.vibration])
const fit = fitModels(X, y, n, 2, 1)

test('Shared complete cases retain zeros and keep tied timestamps together', () => {
  const data = [3, 2, 2, 1, 5, 0, null].map((i) => ({
    time: i === null ? null : '2025-01-0' + (i + 1) + 'T00:00:00Z',
    x: i,
    y: i === 5 ? null : i,
  }))
  const { X, split } = partition(data, ['x', 'y'], 'time', 40)
  assert.deepEqual(X, [
    [0, 0],
    [1, 1],
    [2, 2],
    [2, 2],
    [3, 3],
  ])
  assert.equal(split, 2)
})

test('OLS diagnostics agree with statsmodels OLS with an intercept and HC3', () => {
  const d = fit.diagnostics
  assert.equal(n, 1228)
  close(fit.ols.intercept, 1656.480317243733)
  close(fit.ols.coefficients[0], -1.950373265351267)
  close(d.stats[1].se, 0.348314834043092)
  close(d.stats[0].hc3, 16.489865176399906)
  close(d.stats[2].hc3, 1.251622452357333)
  close(d.stats[2].p, 0.08994460768905953)
  close(d.stats[3].upper, 1.268974536751321)
  close(d.influence[10].cook, 8.621181487511423e-6, 1e-12)
  assert.deepEqual(fit.blocks.at(-1).validation, fit.ols.validation)
  const drop = 13
  const removed = fitModels(
    X.filter((_, i) => i !== drop),
    y.filter((_, i) => i !== drop),
    n - 1,
  )
  close(d.sensitivity(drop).rmse, removed.ols.validation.rmse)
})

test('Ridge on sample z-scores and PLSRegression(scale=True) agree with scikit-learn', () => {
  close(fit.ridge.coefficients[1], 2.116992377796143)
  close(fit.pls.coefficients[0], -2.036288344418337)
  close(fit.pls.validation.rmse, 22.74394135233418)
  close(fit.latent.vip[2], 1.266060933667461)
  for (const model of [fit.ols, fit.pls, fit.ridge]) {
    assert.equal(model.train.n, n)
    assert.equal(model.validation.n, demo.length - n)
    const sensor = JSON.parse(JSON.stringify(exportSensor(model, fit, 'kwh_t', predictors)))
    const pred = applySensor(sensor, demo, header)
    pred.forEach((v, i) => close(v, model.predictions[i]))
  }
})

test('Python MLP artifacts run locally and no missing predictor is imputed', () => {
  const sensor = {
    schema_version: '1.0',
    kind: 'mlp',
    target: 'y',
    predictors: ['x'],
    x_center: [2],
    x_scale: [2],
    y_center: 5,
    y_scale: 3,
    hidden_weights: [[3]],
    hidden_bias: [-1],
    output_bias: 1,
    output_weights: [2],
  }
  const pred = applySensor(sensor, [{ x: 4 }, { x: null }], ['x'])
  close(pred[0], 8 + 6 * Math.tanh(2))
  assert.equal(pred[1], null)
  assert.throws(() => applySensor(sensor, [], ['a']), /missing/)
  assert.throws(() => applySensor({ ...sensor, x_scale: [0] }, [], ['x']), /schema/)
  assert.throws(() => applySensor({ ...sensor, hidden_weights: [[]] }, [], ['x']), /schema/)
})

test('PCA eigenvalues, limits and masked Q² agree with desktop PCA and component_curve', () => {
  const m = fitPCA(sensors, n, 2)
  close(m.eigen[0].value, 1.30019048241054)
  close(m.limits.t2, 7.661859206635568)
  close(m.limits.spe, 3.061399305377164)
  close(m.q2[0], -0.266455265656504)
  close(m.q2[1], -10.611560619997677)
  close(m.sensors[1].coverage, 0.6579083190253917)
  close(m.sensors[1].rmse, 37.06694942705863)
  const artifact = exportPCA(m, ['load', 'kwh_t', 'vibration'], n)
  assert.equal(artifact.training_rows, n)
  close(artifact.loadings[1][0], 0.7089559375948871)
  assert.equal(artifact.loadings[0].length, 2)
  const x = sensors[1300].slice()
  const masked = m.inspect(x).detail[1].masked
  x[1] = 1e8
  close(m.inspect(x).detail[1].masked, masked)
  const full = fitPCA(sensors, n, 3)
  assert.equal(full.sensors[0].rmse, null)
  assert.equal(full.q2[2], null)
  assert.equal(full.limits.spe, null)
  assert.ok(full.spe.every((v) => v === 0))
})

test('A different holdout cannot change fitted coefficients, scaling or thresholds', () => {
  const changed = X.map((x, i) => (i < n ? x : x.map((v) => v + 50)))
  const changedY = y.map((v, i) => (i < n ? v : v + 10))
  const future = fitModels(changed, changedY, n, 2)
  for (const key of ['ols', 'pls', 'ridge']) assert.deepEqual(fit[key].coefficients, future[key].coefficients)
  assert.deepEqual(fitPCA(X, n, 1).limits, fitPCA(changed, n, 1).limits)
})

test('Rank deficiency and degenerate residuals are explicit', () => {
  const x = [[1], [2], [3], [4], [5], [6]],
    y = x.map(([v]) => 2 * v + 1)
  const collinear = x.map(([v]) => [v, 2 * v])
  const exact = fitModels(x, y, 5)
  assert.equal(exact.diagnostics.influence[0].cook, null)
  const singular = fitModels(collinear, y, 5, 2)
  assert.equal(singular.ols, null)
  assert.ok(singular.ridge)
  assert.equal(singular.latent.components.length, 1)
  assert.throws(() => fitPCA(collinear, 5, 2), /rank/)
  assert.throws(
    () =>
      fitModels(
        x,
        y.map(() => 1),
        5,
      ),
    /constant/,
  )
  assert.equal(metrics([0, 0], [1, 1]).r2, null)
})

test('Linked rows preserve object identity after sorting, tied timestamps and omissions', () => {
  const source = [
    { time: '2025-02-03', x: 4, y: 3 },
    { time: '2025-02-01', x: 0, y: 4 },
    { time: '2025-02-01', x: null, y: 2 },
    { time: '2025-02-01', x: 0, y: 4 },
    { time: '2025-02-02', x: 1, y: 8 },
    { time: null, x: 2, y: 4 },
  ]
  const parts = partition(source, ['x', 'y'], 'time', 50)
  const group = new WeakMap([[source[3], 'blue']])
  const indices = [1, 3, 4, 0]
  for (const [i, j] of indices.entries()) {
    assert.equal(parts.source[i], source[j])
    assert.equal(parts.labels[i], source[j].time)
    assert.deepEqual(parts.X[i], [source[j].x, source[j].y])
  }
  assert.equal(group.get(parts.source[1]), 'blue')
  assert.equal(group.has(parts.source[0]), false)
  assert.equal(parts.source.slice(parts.split)[0], source[4])
  assert.equal(partition(source, ['x'], null, 20).source.at(-1), source.at(-1))
})

test('Sorted loading coordinates reproduce sensor-score correlations and normalized contributions', () => {
  const vars = ['load', 'kwh_t', 'vibration']
  const pca = fitPCA(sensors, n, 2)
  for (let a = 0; a < 2; a++) {
    const ranked = loadingRows(pca, vars, a)
    close(
      ranked.reduce((s, row) => s + row.contribution, 0),
      100,
    )
    for (const [i, { j, name, correlation, weight }] of ranked.entries()) {
      assert.equal(name, vars[j])
      if (i) assert.ok(Math.abs(weight) <= Math.abs(ranked[i - 1].weight))
      let cross = 0,
        xx = 0,
        tt = 0
      for (let row = 0; row < n; row++) {
        const x = sensors[row][j] - pca.center[j],
          t = pca.scores[row][a]
        cross += x * t
        xx += x * x
        tt += t * t
      }
      close(correlation, cross / Math.sqrt(xx * tt))
    }
  }
})

test('Biplot geometry reconstructs the same standardized measurement for both coordinate systems and every magnification', () => {
  const fit = fitPCA(sensors, n, 2)
  for (const correlation of [true, false]) {
    for (const factor of [1, 2, 3]) {
      const { xs, ys, vectors, bounds } = biplotPlane(fit, 1, 0, n, { correlation, factor })
      assert.equal(xs.length, sensors.length)
      if (correlation) {
        close(xs.slice(0, n).reduce((sum, v) => sum + v * v, 0) / (n - 1), 1)
        close(ys.slice(0, n).reduce((sum, v) => sum + v * v, 0) / (n - 1), 1)
      }
      for (const { x, y, j } of vectors) {
        assert.ok(x <= bounds.xmax && x >= bounds.xmin && y <= bounds.ymax && y >= bounds.ymin)
        for (const i of [0, 222, n - 1, n, sensors.length - 1]) {
          const predicted = fit.inspect(sensors[i]).detail[j].estimate
          close((xs[i] * x + ys[i] * y) / factor, (predicted - fit.center[j]) / fit.scale[j])
        }
      }
    }
  }
})

test('Biplot contour uses the empirical 95th percentile on selected reference axes only', () => {
  const fit = fitPCA(sensors, n, 3)
  const p = biplotPlane(fit, 2, 0, n, { contour: true })
  const q = biplotPlane(fit, 2, 0, n, { contour: true, correlation: true, factor: 3 })
  const distances = fit.scores
    .slice(0, n)
    .map((row) => Math.hypot(row[2] / Math.sqrt(fit.eigen[2].value), row[0] / Math.sqrt(fit.eigen[0].value)))
    .sort((a, b) => a - b)
  const pos = (n - 1) * 0.95
  const r = (1 - (pos % 1)) * distances[Math.floor(pos)] + (pos % 1) * distances[Math.ceil(pos)]
  close(q.ellipse.rx, r)
  close(q.ellipse.ry, r)
  close(p.ellipse.rx, r * Math.sqrt(fit.eigen[2].value))
  close(p.ellipse.ry, r * Math.sqrt(fit.eigen[0].value))
  const altered = { ...fit, scores: fit.scores.map((row, i) => (i < n ? row : [99999, 99999, 99999])) }
  assert.deepEqual(biplotPlane(altered, 2, 0, n, { contour: true }).ellipse, p.ellipse)
  assert.equal(biplotPlane(fit, 2, 0, n).ellipse, null)
  assert.throws(() => biplotPlane(fit, 2, 2, n), /plane/)
  assert.throws(() => biplotPlane(fit, 2, 0, n, { factor: 0 }), /plane/)
  assert.throws(() => biplotPlane(fit, 0, 3, n), /plane/)
})
