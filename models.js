import { interval } from './trials.js'

// PlantMV browser models. All fits use complete cases and training-only scaling.
const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i))
const zeros = (n) => Array(n).fill(0)
const finite = Number.isFinite
const dot = (x, y) => {
  let s = 0
  for (let i = 0; i < x.length; i++) s += x[i] * y[i]
  return s
}
const sum = (x) => x.reduce((s, v) => s + v, 0)
const mean = (x) => x[0] + x.reduce((s, v) => s + (v - x[0]), 0) / x.length
const norm2 = (x) => dot(x, x)
const sampleSD = (x, m) => Math.sqrt(x.reduce((s, v) => s + (v - m) ** 2, 0) / (x.length - 1))
const centre = (row, model) => row.map((x, j) => (x - model.center[j]) / model.scale[j])
const validRank = (rank, p) => Number.isInteger(rank) && rank > 0 && rank <= p

export function partition(rows, columns, time, pct) {
  const cases = []
  rows.forEach((row, i) => {
    const data = columns.map((key) => row[key])
    const stamp = time ? Date.parse(row[time]) : i
    if (finite(stamp) && data.every(finite)) {
      cases.push({ row, data, stamp, label: time ? row[time] : i + 1 })
    }
  })
  if (time) cases.sort((a, b) => a.stamp - b.stamp)
  let split = Math.floor((cases.length * (100 - pct)) / 100)
  // Keep simultaneous observations on one side of the boundary.
  while (split > 0 && split < cases.length && cases[split - 1].stamp === cases[split].stamp) split--
  return {
    source: cases.map((c) => c.row),
    X: cases.map((c) => c.data),
    labels: cases.map((c) => c.label),
    split,
  }
}

function scaling(X, n) {
  const p = X[0]?.length
  if (!p || !Number.isInteger(n) || n < 2 || n > X.length) throw Error('sample')
  const center = [],
    scale = []
  for (let j = 0; j < p; j++) {
    const x = seq(n, (i) => X[i][j])
    center[j] = mean(x)
    scale[j] = sampleSD(x, center[j])
    if (!(scale[j] > 0 && finite(scale[j]))) throw Error('constant')
  }
  return { center, scale }
}

// Givens QR, keeping only R. Updating with augmented rows also implements Ridge.
function triangular(X, n, model, y) {
  const p = X[0].length + (y ? 1 : 0)
  const R = seq(p, () => zeros(p))
  for (let i = 0; i < n; i++) {
    const row = centre(X[i], model)
    if (y) row.push(y[i])
    updateQR(R, row)
  }
  return R
}
function updateQR(R, row) {
  for (let j = 0; j < row.length; j++) {
    if (!row[j]) continue
    const r = R[j],
      length = Math.hypot(r[j], row[j])
    const c = r[j] / length,
      s = row[j] / length
    r[j] = length
    for (let k = j + 1; k < row.length; k++) {
      const next = c * r[k] + s * row[k]
      row[k] = c * row[k] - s * r[k]
      r[k] = next
    }
  }
}

// One-sided Jacobi SVD on the small triangular factor, avoiding X'X inversion.
function basis(X, n) {
  const m = scaling(X, n),
    R = triangular(X, n, m),
    p = R.length
  const V = seq(p, (i) => seq(p, (j) => +(i === j)))
  const A = seq(p, (j) => R.map((row) => row[j]))
  for (let sweep = 0; sweep < 60; sweep++) {
    let changed = false
    for (let j = 0; j < p; j++)
      for (let k = j + 1; k < p; k++) {
        const a = norm2(A[j]),
          b = norm2(A[k]),
          d = dot(A[j], A[k])
        if (Math.abs(d) <= 1e-14 * Math.sqrt(a * b) || Math.min(a, b) <= 1e-30) continue
        const tau = (b - a) / (2 * d)
        const t = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(1, tau))
        const c = 1 / Math.hypot(1, t),
          s = t * c
        for (const B of [A, V])
          for (let h = 0; h < p; h++) {
            const x = B[j][h],
              y = B[k][h]
            B[j][h] = c * x - s * y
            B[k][h] = s * x + c * y
          }
        changed = true
      }
    if (!changed) break
    if (sweep === 59) throw Error('convergence')
  }
  const eigen = A.map((col, i) => {
    const pivot = V[i].reduce((a, b) => (Math.abs(a) >= Math.abs(b) ? a : b))
    return { value: norm2(col) / (n - 1), v: V[i].map((x) => x * Math.sign(pivot)) }
  }).sort((a, b) => b.value - a.value)
  const tol = eigen[0].value * (Number.EPSILON * Math.max(n, p)) ** 2
  return { ...m, eigen, rank: eigen.filter((e) => e.value > tol).length }
}

function maskedCurve(X, k) {
  // Five contiguous validation folds within the reference, matching the desktop method.
  const n = X.length,
    p = X[0].length,
    folds = Math.min(5, n),
    press = zeros(k)
  let baseline = 0,
    start = 0
  for (let f = 0; f < folds; f++) {
    const end = start + Math.floor(n / folds) + +(f < n % folds)
    const train = X.slice(0, start).concat(X.slice(end))
    let fit
    try {
      fit = basis(train, train.length)
    } catch {
      return press.map(() => null)
    }
    const leverage = zeros(p)
    const denom = fit.eigen.slice(0, k).map(({ v }) => v.map((w, j) => 1 - (leverage[j] += w * w)))
    for (let i = start; i < end; i++) {
      const z = centre(X[i], fit),
        residual = z.slice()
      baseline += norm2(z)
      for (let a = 0; a < k; a++) {
        if (a >= fit.rank || denom[a].some((x) => x <= 1e-10)) {
          press[a] = NaN
          continue
        }
        const v = fit.eigen[a].v,
          score = dot(z, v)
        for (let j = 0; j < p; j++) {
          residual[j] -= score * v[j]
          press[a] += (residual[j] / denom[a][j]) ** 2
        }
      }
    }
    start = end
  }
  return press.map((s) => (baseline && finite(s) ? 1 - s / baseline : null))
}

function percentile(values, pct) {
  const ordered = values.slice().sort((a, b) => a - b)
  const pos = ((ordered.length - 1) * pct) / 100,
    j = Math.floor(pos)
  return ordered[j] + (ordered[Math.ceil(pos)] - ordered[j]) * (pos - j)
}

export function fitPCA(X, n, k, pct = 99) {
  const fit = basis(X, n)
  if (!validRank(k, fit.rank)) throw Error('rank')
  const pcs = fit.eigen.slice(0, k)
  const sensors = fit.center.map((m, j) => {
    const row = pcs.map((e) => e.v[j]),
      denominator = 1 - norm2(row)
    // Explicitly zero the hidden variable so its value never enters its estimate.
    const weights =
      denominator > 1e-10
        ? fit.center.map((_, h) =>
            h === j
              ? 0
              : dot(
                  row,
                  pcs.map((e) => e.v[h]),
                ) / denominator,
          )
        : null
    return { weights, coverage: sum(pcs.map((e) => e.value * e.v[j] ** 2)) }
  })
  function inspect(x) {
    const z = centre(x, fit),
      scores = pcs.map((e) => dot(e.v, z))
    const tol = Number.EPSILON * (k + x.length) * Math.sqrt(norm2(z))
    const detail = sensors.map(({ weights }, j) => {
      let estimate = 0,
        signed = 0
      pcs.forEach(({ value, v }, a) => {
        estimate += v[j] * scores[a]
        signed += (v[j] * scores[a]) / Math.sqrt(value)
      })
      if (k === x.length || Math.abs(z[j] - estimate) <= tol) estimate = z[j]
      const raw = (v) => fit.center[j] + fit.scale[j] * v
      return {
        z: z[j],
        spe: (z[j] - estimate) ** 2,
        t2: signed ** 2,
        estimate: raw(estimate),
        masked: weights ? raw(dot(z, weights)) : null,
      }
    })
    return { scores, detail, spe: sum(detail.map((d) => d.spe)), t2: sum(detail.map((d) => d.t2)) }
  }
  const errors = sensors.map(() => ({ n: 0, sum: 0, squared: 0 }))
  const scores = [],
    t2 = [],
    spe = []
  X.forEach((x, i) => {
    const row = inspect(x)
    scores.push(row.scores)
    t2.push(row.t2)
    spe.push(row.spe)
    if (i >= n)
      row.detail.forEach((d, j) => {
        if (!finite(d.masked)) return
        const e = x[j] - d.masked
        errors[j].n++
        errors[j].sum += e
        errors[j].squared += e * e
      })
  })
  errors.forEach((e, j) =>
    Object.assign(sensors[j], {
      pairs: e.n,
      bias: e.n ? e.sum / e.n : null,
      rmse: e.n ? Math.sqrt(e.squared / e.n) : null,
    }),
  )
  const limits = {
    t2: percentile(t2.slice(0, n), pct),
    spe: k === fit.center.length ? null : percentile(spe.slice(0, n), pct),
  }
  return { ...fit, inspect, sensors, scores, t2, spe, limits, q2: maskedCurve(X.slice(0, n), k) }
}

// Python ExploratoryPCA holds one row per sensor. Limits travel in the scores CSV.
export function exportPCA(fit, variables, n) {
  const pcs = fit.eigen.slice(0, fit.q2.length)
  return {
    schema_version: '1.0',
    variables,
    training_rows: n,
    center: fit.center,
    scale: fit.scale,
    loadings: variables.map((_, j) => pcs.map((e) => e.v[j])),
    eigenvalues: fit.eigen.map((e) => e.value),
  }
}

export function metrics(y, predictions) {
  const n = y.length,
    m = mean(y)
  const residuals = y.map((v, i) => v - predictions[i])
  const sse = norm2(residuals),
    total = norm2(y.map((v) => v - m))
  const rmse = Math.sqrt(sse / n)
  return {
    n,
    r2: total ? 1 - sse / total : null,
    rmse,
    cv: m ? (100 * rmse) / m : null,
    mae: sum(residuals.map(Math.abs)) / n,
    bias: mean(residuals),
    dw:
      n > 1 && sse > Number.EPSILON ** 2 * norm2(y) * 100
        ? norm2(residuals.slice(1).map((v, i) => v - residuals[i])) / sse
        : null,
  }
}

function solve(R, b, n) {
  const out = zeros(b.length)
  for (let j = b.length - 1; j >= 0; j--) {
    if (!(R[j][j] > 1e-12 * Math.sqrt(n))) return null
    let v = b[j]
    for (let k = j + 1; k < b.length; k++) v -= R[j][k] * out[k]
    out[j] = v / R[j][j]
  }
  return out
}

// PLS1 with X and y deflation. Rotations map the original standardized X to scores.
function pls1(X, y, n, m, k) {
  const p = m.center.length,
    residual = seq(n, (i) => centre(X[i], m)),
    r = y.slice()
  const components = [],
    coefs = zeros(p)
  for (let a = 0; a < k; a++) {
    const cross = seq(p, (j) => r.reduce((s, v, i) => s + v * residual[i][j], 0))
    const length = Math.sqrt(norm2(cross))
    if (length <= 1e-13 * n) break
    const sign = Math.sign(cross.reduce((x, v) => (Math.abs(x) >= Math.abs(v) ? x : v)))
    const w = cross.map((v) => (sign * v) / length)
    const rotation = w.slice()
    for (const c of components) {
      const overlap = dot(c.loading, w)
      for (let j = 0; j < p; j++) rotation[j] -= overlap * c.rotation[j]
    }
    const score = residual.map((x) => dot(x, w)),
      ss = norm2(score)
    if (ss <= 1e-24 * n) break
    const q = dot(score, r) / ss
    const loading = seq(p, (j) => score.reduce((s, v, i) => s + v * residual[i][j], 0) / ss)
    for (let j = 0; j < p; j++) coefs[j] += rotation[j] * q
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < p; j++) residual[i][j] -= score[i] * loading[j]
      r[i] -= score[i] * q
    }
    components.push({ w, loading, rotation, q, ssY: ss * q * q })
  }
  const total = sum(components.map((c) => c.ssY))
  const vip = seq(p, (j) =>
    total ? Math.sqrt((p * sum(components.map((c) => c.ssY * c.w[j] ** 2))) / total) : null,
  )
  return { components, vip, coefs }
}

function olsDiagnostics(X, y, m, R, ols, n) {
  const p = X[0].length,
    df = n - p - 1
  const inv = seq(p, (j) =>
    solve(
      R,
      seq(p, (i) => +(i === j)),
      n,
    ),
  )
  const columns = seq(p, (j) => inv.map((row) => row[j]))
  const mse = (ols.train.rmse ** 2 * n) / df
  const active = mse > 1e-26 * m.sy ** 2
  const interceptRow = m.center.map((x, j) => x / m.scale[j])
  const hc3 = zeros(p + 1)
  const influence = seq(n, (i) => {
    const z = centre(X[i], m)
    const q = inv.map((col) => dot(z, col))
    const h = 1 / n + norm2(q)
    // HC3 uses residuals inflated by inverse deletion leverage.
    if (1 - h > 1e-12) {
      const delta = (y[i] - ols.predictions[i]) / (1 - h)
      const slopes = columns.map((row) => dot(row, q))
      hc3[0] += ((1 / n - dot(slopes, interceptRow)) * delta) ** 2
      for (let j = 0; j < p; j++) hc3[j + 1] += ((slopes[j] * delta) / m.scale[j]) ** 2
    } else hc3.fill(NaN)
    const r = active && 1 - h > 1e-12 ? (y[i] - ols.predictions[i]) / Math.sqrt(mse * (1 - h)) : null
    const cook = r === null ? null : (r * r * h) / ((p + 1) * (1 - h))
    return { i, h, r, cook }
  })
  // Exact single-row deletion on the same validation observations.
  function sensitivity(i) {
    const { h } = influence[i]
    if (1 - h <= 1e-12) return null
    const q = inv.map((col) => dot(centre(X[i], m), col))
    const delta = (y[i] - ols.predictions[i]) / (1 - h)
    const slopes = columns.map((row) => dot(row, q))
    const predictions = X.slice(n).map(
      (x, j) => ols.predictions[j + n] - delta * (1 / n + dot(slopes, centre(x, m))),
    )
    return metrics(y.slice(n), predictions)
  }
  const stats = [ols.intercept, ...ols.coefficients].map((beta, i) => {
    const j = i - 1
    const v = i
      ? norm2(columns[j]) / m.scale[j] ** 2
      : 1 / n + sum(inv.map((col) => dot(interceptRow, col) ** 2))
    const se = active ? Math.sqrt(mse * v) : null,
      t = se ? beta / se : null
    const ci = interval(beta, se, df)
    return {
      beta,
      se,
      hc3: active && finite(hc3[i]) ? Math.sqrt(hc3[i]) : null,
      t,
      p: ci.p,
      lower: ci.low,
      upper: ci.high,
      vif: i ? norm2(columns[j]) * (n - 1) : null,
    }
  })
  return {
    stats,
    influence,
    sensitivity,
    df,
    rmse: Math.sqrt(mse),
    adjusted: 1 - ((1 - ols.train.r2) * (n - 1)) / df,
  }
}

export function fitModels(X, y, n, k = 1, alpha = 1) {
  const m = scaling(X, n),
    p = m.center.length
  if (!validRank(k, p) || !(alpha > 0 && finite(alpha))) throw Error('rank')
  if (n >= X.length || n < 3 || y.length !== X.length) throw Error('sample')
  const train = y.slice(0, n),
    validation = y.slice(n)
  m.my = mean(train)
  m.sy = sampleSD(train, m.my)
  if (!(m.sy > 0 && finite(m.sy))) throw Error('constant')
  const z = train.map((v) => (v - m.my) / m.sy)
  const R = triangular(X, n, m, z)
  function evaluate(kind, b) {
    if (!b) return null
    const coefficients = b.map((v, j) => (v * m.sy) / m.scale[j])
    const intercept = m.my - dot(coefficients, m.center)
    const predictions = X.map((x) => {
      let yhat = m.my
      for (let j = 0; j < b.length; j++) yhat += coefficients[j] * (x[j] - m.center[j])
      return yhat
    })
    if (!finite(intercept) || !predictions.every(finite)) throw Error('range')
    return {
      kind,
      coefficients,
      intercept,
      predictions,
      train: metrics(train, predictions.slice(0, n)),
      validation: metrics(validation, predictions.slice(n)),
    }
  }
  const blocks = []
  let ols
  for (let size = 1; size <= p; size++) {
    const b =
      n > size
        ? solve(
            R,
            seq(size, (j) => R[j][p]),
            n,
          )
        : null
    ols = evaluate('ols', b)
    if (ols) blocks.push({ size, train: ols.train, validation: ols.validation })
  }
  const diagnostics = ols && n > p + 1 ? olsDiagnostics(X, y, m, R, ols, n) : null
  for (let j = 0; j < p; j++) {
    const penalty = zeros(p + 1)
    penalty[j] = Math.sqrt(alpha)
    updateQR(R, penalty)
  }
  const ridge = evaluate(
    'ridge',
    solve(
      R,
      seq(p, (j) => R[j][p]),
      n,
    ),
  )
  const latent = pls1(X, z, n, m, k)
  const pls = latent.components.length ? evaluate('pls', latent.coefs) : null
  return { m, ols, ridge, pls, latent, blocks, diagnostics }
}

// Compatible with the Python application's PredictiveArtifact schema.
export function exportSensor(model, fit, target, predictors) {
  return {
    schema_version: '1.0',
    kind: model.kind,
    target,
    predictors,
    x_center: fit.m.center,
    x_scale: fit.m.scale,
    y_center: fit.m.my,
    y_scale: fit.m.sy,
    coefficients: model.coefficients,
    intercept: model.intercept,
  }
}

export function applySensor(a, rows, columns) {
  const vector = (v, count) => Array.isArray(v) && v.length === count && v.every(finite)
  const p = a?.predictors?.length
  if (
    a?.schema_version !== '1.0' ||
    typeof a.target !== 'string' ||
    !a.target ||
    !Array.isArray(a.predictors) ||
    !p ||
    a.predictors.some((key) => typeof key !== 'string') ||
    new Set([a.target, ...a.predictors]).size !== p + 1 ||
    !vector(a.x_center, p) ||
    !vector(a.x_scale, p) ||
    a.x_scale.some((x) => x <= 0) ||
    !finite(a.y_center) ||
    !finite(a.y_scale) ||
    a.y_scale <= 0
  )
    throw Error('schema')
  if (a.kind === 'mlp') {
    const h = a.hidden_bias?.length
    if (
      !h ||
      !vector(a.hidden_bias, h) ||
      !vector(a.output_weights, h) ||
      !finite(a.output_bias) ||
      !Array.isArray(a.hidden_weights) ||
      a.hidden_weights.length !== p ||
      a.hidden_weights.some((row) => !vector(row, h))
    )
      throw Error('schema')
  } else if (!['ols', 'ridge', 'pls'].includes(a.kind) || !finite(a.intercept) || !vector(a.coefficients, p))
    throw Error('schema')
  if (a.predictors.some((key) => !columns.includes(key))) throw Error('missing')
  return rows.map((row) => {
    const x = a.predictors.map((key) => row[key])
    if (!x.every(finite)) return null
    let value
    if (a.kind === 'mlp') {
      const hidden = a.hidden_bias.slice()
      x.forEach((v, j) => {
        const z = (v - a.x_center[j]) / a.x_scale[j]
        for (let l = 0; l < hidden.length; l++) hidden[l] += z * a.hidden_weights[j][l]
      })
      value = a.y_center + a.y_scale * (dot(hidden.map(Math.tanh), a.output_weights) + a.output_bias)
    } else value = a.intercept + dot(x, a.coefficients)
    return finite(value) ? value : null
  })
}

const opt = (v, label, active) => `<option value="${v}"${active ? ' selected' : ''}>${label}</option>`
const metric = (title, value, hint) =>
  `<div class="metric"><span>${title}</span><strong>${value}</strong><small>${hint}</small></div>`
const csvButton = (key, label) => `<button type="button" data-csv="${key}">${label} ↓ CSV</button>`
function dataTable(ctx, key, data, limit) {
  const panel = ctx.root.querySelector(`[data-table="${key}"]`)
  const display =
    key === 'inference'
      ? data.map((row) => ({
          ...row,
          p: row.p !== null && row.p < 0.00001 ? '<0.00001' : row.p,
        }))
      : data
  if (panel) ctx.table(panel, display, limit)
  const button = ctx.root.querySelector(`[data-csv="${key}"]`)
  if (button) button.onclick = () => ctx.csv(`plantmv-${key}.csv`, data)
}

function sensorPanel(ctx) {
  const { t, esc, root, rows, columns, time } = ctx
  root.insertAdjacentHTML(
    'beforeend',
    `
    <details class="panel" data-import><summary>${t('Apply a saved soft sensor', 'Appliquer un capteur logiciel enregistré')}</summary>
      <p class="hint">${t(
        'Import a PlantMV OLS, Ridge, PLS or MLP sensor. Predictor names must match. The target is optional.',
        'Importez un capteur PlantMV OLS, Ridge, PLS ou MLP. Les noms des prédicteurs doivent correspondre. La cible est facultative.',
      )}</p>
      <label>${t('Sensor file', 'Fichier du capteur')} (.json)<input type="file" accept=".json,application/json"></label>
      <div data-applied role="status"></div>
    </details>`,
  )
  const out = root.querySelector('[data-applied]')
  root.querySelector('[data-import] input').onchange = async (event) => {
    const file = event.target.files[0]
    if (!file) return
    out.textContent = ''
    try {
      const model = JSON.parse(await file.text())
      const predictions = applySensor(model, rows, columns)
      const result = rows.map((r, i) => {
        const v = predictions[i],
          y = r[model.target]
        return {
          Observation: time ? r[time] : i + 1,
          [t('Target', 'Cible')]: model.target,
          [t('Prediction', 'Prédiction')]: v,
          [t('Measured', 'Mesure')]: finite(y) ? y : null,
          [t('Residual', 'Résidu')]: finite(v) && finite(y) ? y - v : null,
        }
      })
      out.innerHTML = `<h3>${esc(model.target)} · ${esc(model.kind.toUpperCase())}</h3>
        <p>${predictions.filter(finite).length} / ${rows.length} ${t('predictions available', 'prédictions disponibles')}</p>
        ${csvButton('sensor', t('Predictions', 'Prédictions'))}<div data-table="sensor"></div>`
      dataTable(ctx, 'sensor', result, 20)
    } catch (e) {
      out.textContent =
        e.message === 'missing'
          ? t(
              'Required predictors are missing. Check column names.',
              'Des prédicteurs sont absents. Vérifiez les noms des colonnes.',
            )
          : t(
              'Choose an individual PlantMV 1.0 sensor in a supported format.',
              'Choisissez un capteur PlantMV 1.0 individuel dans un format pris en charge.',
            )
    }
  }
}

// Inputs are keyed by position in the current numeric column list.
function controls(ctx, pca) {
  const { t, root, numeric, esc, time, state: s } = ctx
  root.classList.add('stack')
  if (!pca) sensorPanel(ctx)
  if (numeric.length < 2) {
    root.insertAdjacentHTML(
      'beforeend',
      `<p class="notice">${t('Fitting requires at least two numeric columns.', 'L’ajustement exige au moins deux colonnes numériques.')}</p>`,
    )
    return
  }
  if (!numeric.includes(s.target)) s.target = numeric.includes('kwh_t') ? 'kwh_t' : numeric[0]
  const eligible = numeric.filter((c) => pca || c !== s.target)
  const preferred = ['load', 'kwh_t', 'vibration'].filter((k) => eligible.includes(k))
  const selected = Array.isArray(s.vars) ? [...new Set(s.vars.filter((c) => eligible.includes(c)))] : []
  s.vars = selected.length ? selected : preferred.length >= 2 ? preferred : eligible.slice(0, pca ? 3 : 2)
  s.k = validRank(s.k, s.vars.length) ? s.k : pca && s.vars.length > 2 ? 2 : 1
  if (!Number.isInteger(s.pct) || s.pct > 90 || s.pct < +!pca) s.pct = 20
  if (!finite(s.alpha) || s.alpha <= 0) s.alpha = 1
  if (!finite(s.limit) || s.limit < 50 || s.limit > 100) s.limit = 99
  if (!time || typeof s.cutoff !== 'string' || !finite(Date.parse(s.cutoff + 'Z'))) s.cutoff = ''
  const input = (name, label, min, max, step = 1) =>
    `<label>${label}<input type="number" name="${name}" min="${min}" max="${max}" step="${step}" value="${s[name]}" required></label>`
  root.insertAdjacentHTML(
    'beforeend',
    `
    <form class="panel stack" data-settings>
      <div class="controls">
        ${pca ? '' : `<label>${t('Target', 'Cible')}<select name="target">${numeric.map((c, i) => opt(i, esc(c), s.target === c)).join('')}</select></label>`}
        ${input('pct', t('Validation at end (%)', 'Validation en fin de série (%)'), +!pca, 90)}
        ${time ? `<label>${t('Or validate from (UTC)', 'Ou valider à partir du (UTC)')}<input type="datetime-local" step="1" name="cutoff" value="${esc(s.cutoff)}"></label>` : ''}
        ${input('k', pca ? t('Components', 'Composantes') : t('PLS components', 'Composantes PLS'), 1, 32)}
        ${pca ? input('limit', t('Limit percentile', 'Centile du seuil'), 50, 100, 'any') : input('alpha', 'Ridge λ', 1e-10, 1e10, 'any')}
      </div>
      <div><h3>${pca ? t('Measurements', 'Mesures') : t('Predictors in block order', 'Prédicteurs par ordre de bloc')}</h3>
        <div class="row" style="flex-wrap:wrap;max-height:11rem;overflow:auto">
          ${numeric
            .map(
              (c, j) => `<label style="display:flex;align-items:center;gap:5px;flex-direction:row">
            <input type="checkbox" name="x" value="${j}" ${s.vars.includes(c) ? 'checked' : ''}>${esc(c)}</label>`,
            )
            .join('')}
        </div>
      </div>
      <div class="row"><button class="primary" type="submit">${pca ? t('Fit PCA', 'Ajuster l’ACP') : t('Compare models', 'Comparer les modèles')}</button>
        <span class="hint" data-status></span></div>
    </form><div data-result class="stack"></div>`,
  )
  const form = root.querySelector('[data-settings]'),
    fields = form.elements
  const pending = s.vars.slice()
  const tracking = () => {
    const target = pca ? null : numeric[+fields.target.value]
    for (const el of form.querySelectorAll('[name=x]')) {
      const key = numeric[+el.value]
      el.disabled = key === target
      if (el.disabled) {
        el.checked = false
        if (pending.includes(key)) pending.splice(pending.indexOf(key), 1)
      }
    }
    if (time) fields.pct.disabled = !!fields.cutoff.value
    form.querySelector('[data-status]').textContent = pending.join(' → ')
  }
  form.onchange = (event) => {
    if (event.target.name === 'x') {
      const key = numeric[+event.target.value]
      if (event.target.checked) pending.push(key)
      else pending.splice(pending.indexOf(key), 1)
    }
    tracking()
    form.querySelector('[data-status]').textContent +=
      ' · ' +
      t('Apply changes to refresh results.', 'Appliquez les modifications pour actualiser les résultats.')
  }
  form.onsubmit = (event) => {
    event.preventDefault()
    if (pending.length < (pca ? 2 : 1) || pending.length > 32 || +fields.k.value > pending.length) {
      form.querySelector('[data-status]').textContent = t(
        'Select enough variables for the components requested, up to 32.',
        'Choisissez assez de variables pour les composantes demandées, jusqu’à 32.',
      )
      return
    }
    s.vars = pending.slice()
    if (!pca) s.target = numeric[+fields.target.value]
    for (const k of ['k', 'pct', 'limit', 'alpha']) if (fields[k]) s[k] = +fields[k].value
    s.cutoff = fields.cutoff?.value || ''
    tracking()
    calculate(ctx, pca, root.querySelector('[data-result]'))
  }
  tracking()
  calculate(ctx, pca, root.querySelector('[data-result]'))
}

function calculate(ctx, pca, out) {
  const { rows, time, state: s, t, esc } = ctx
  const cols = pca ? s.vars : [...s.vars, s.target]
  if (s.vars.length > 32) {
    out.textContent = t('Select at most 32 variables.', 'Sélectionnez au plus 32 variables.')
    return
  }
  const { X, labels, split, source } = partition(rows, cols, time, s.pct)
  const n = s.cutoff ? labels.filter((v) => Date.parse(v) < Date.parse(s.cutoff + 'Z')).length : split
  const val = X.length - n
  const summary = `<div class="hint">${t('Reference', 'Référence')} · ${n} &nbsp; ${t('Validation', 'Validation')} · ${val}
    &nbsp; ${t('Incomplete rows skipped', 'Lignes incomplètes ignorées')} · ${rows.length - X.length}
    ${val ? ' &nbsp; ' + t('Validation starts at', 'Début de la validation à') + ' ' + esc(labels[n]) : ''}
    ${!time ? ' · ' + t('Using row order without a timestamp.', 'Ordre des lignes sans horodatage.') : ''}</div>`
  out.innerHTML = summary
  try {
    if (n < 3 || (s.cutoff && !val) || (!pca && !val)) throw Error('sample')
    if (pca) showPCA(ctx, out, X, labels, source, n, fitPCA(X, n, s.k, s.limit))
    else {
      const y = X.map((x) => x.pop())
      showModels(ctx, out, X, y, labels, source, n, fitModels(X, y, n, s.k, s.alpha))
    }
  } catch (err) {
    const errors = {
      sample: t(
        'Keep at least three complete reference rows and check the validation period.',
        'Conservez au moins trois lignes de référence complètes et vérifiez la période de validation.',
      ),
      constant: t(
        'All selected variables must vary in the reference period.',
        'Toutes les variables sélectionnées doivent varier dans la période de référence.',
      ),
      rank: t(
        'Reduce the number of components or choose independent variables.',
        'Réduisez le nombre de composantes ou choisissez des variables indépendantes.',
      ),
      convergence: t('The decomposition did not converge.', 'La décomposition n’a pas convergé.'),
      range: t('Check the numeric range of your measurements.', 'Vérifiez la plage numérique des mesures.'),
    }
    if (!Object.hasOwn(errors, err.message)) throw err
    out.innerHTML = summary + `<div class="warning">${errors[err.message]}</div>`
  }
}

export function renderModels(ctx) {
  controls(ctx, false)
}
export function renderPCA(ctx) {
  controls(ctx, true)
}

function showPCA(ctx, out, X, labels, source, n, fit) {
  const {
    t,
    fmt,
    line,
    esc,
    state: { vars, k, limit },
  } = ctx
  const { scores, eigen, sensors, t2, spe, limits, q2 } = fit
  const ref = t('Reference', 'Référence'),
    val = 'Validation',
    pc = t('PC', 'CP')
  const $ = (key) => out.querySelector('[data-' + key + ']')
  const valN = labels.length - n
  const count = (a, lim, start, stop) => a.slice(start, stop).filter((v) => v > lim).length
  const info = (a, lim) =>
    lim === null
      ? t('Full rank', 'Rang complet')
      : `${ref} · ${count(a, lim, 0, n)} / ${n}` + (valN ? ` · ${val} · ${count(a, lim, n)} / ${valN}` : '')
  const optionList = (active) => seq(k, (i) => opt(i, pc + (i + 1), i === active)).join('')
  const variance = sum(eigen.slice(0, k).map((e) => e.value)) / vars.length
  const threshold = t('Limit', 'Seuil')
  out.insertAdjacentHTML(
    'beforeend',
    `
    <div class="grid2">
      <section class="panel"><h2>${t('Observation scores', 'Scores des observations')}</h2>
        ${
          k > 1
            ? `<div class="controls"><label>${t('View', 'Vue')}<select data-view>
            <option value="scores">Scores</option><option value="biplot">Biplot</option>
          </select></label><label>X<select data-xaxis>${optionList(0)}</select></label>
          <label>Y<select data-yaxis>${optionList(1)}</select></label></div>`
            : ''
        }
        <div data-scores></div>
        ${
          k > 1
            ? `<div data-biplot-tools class="stack" style="gap:10px;margin:8px 0" hidden>
          <div class="controls">
            <label>${t('Variable vector', 'Vecteur de variable')}
              <select data-biplot-variable>${vars.map((v, j) => opt(j, esc(v), j === 0)).join('')}</select>
            </label>
            <label>${t('Arrow scale', 'Échelle des flèches')}<select data-biplot-factor>
              <option value="1">×1</option><option value="2">×2</option><option value="3">×3</option>
            </select></label>
            <label><input type="checkbox" data-contour>${t('95% reference contour', 'Contour de référence à 95 %')}</label>
          </div>
          <div class="controls">
            <label>${t('Coordinates', 'Coordonnées')}
              <select data-biplot-scale>
                <option value="weights">${t('Scores and weights', 'Scores et poids')}</option>
                <option value="correlation">${t('Standardized scores and correlations', 'Scores standardisés et corrélations')}</option>
              </select>
            </label>
            <button type="button" data-vector-export>${t('Vectors', 'Vecteurs')} ↓ CSV</button>
          </div>
          <p class="hint" data-biplot-help></p>
          <p data-biplot-readout aria-live="polite"></p>
        </div>`
            : ''
        }
        <button type="button" data-selected-row class="plain"></button>
        <p class="hint" data-leading aria-live="polite"></p>
      </section>
      <section class="panel"><h2>${t('Standardized measurements', 'Mesures standardisées')}</h2>
        <div class="row" data-channels style="min-height:61px;max-height:6rem;overflow:auto"></div>
        <div data-zlines></div>
        <p class="hint">${t('Reference mean and standard deviation. Select up to three signals.', 'Moyenne et écart-type de référence. Choisissez jusqu’à trois signaux.')}</p>
        ${
          k > 1
            ? `<div data-estimates hidden style="margin-top:16px">
          <h3>${t('Selected observation in reference SD units', 'Observation choisie en écarts-types de référence')}</h3>
          <p class="hint" data-point-label></p>
          <div data-point-table></div>
        </div>`
            : ''
        }
      </section>
    </div>
    <section class="panel" data-profile hidden></section>
    <div class="metrics">
      ${metric(t('Explained variance', 'Variance expliquée'), fmt(100 * variance) + '%', t('Components retained', 'Composantes retenues') + ' · ' + k)}
      ${metric(t('Masked Q²', 'Q² masqué'), finite(q2[k - 1]) ? fmt(q2[k - 1], 3) : '—', t('Contiguous reference folds', 'Blocs contigus de référence'))}
      ${metric('T² · ' + threshold, fmt(limits.t2, 3), info(t2, limits.t2))}
      ${metric('SPE · ' + threshold, finite(limits.spe) ? fmt(limits.spe, 3) : '—', info(spe, limits.spe))}
    </div>
    <section class="panel stack">
      <div class="row"><h2>${t('Variable loadings', 'Saturations des variables')}</h2>
        <label>${t('Coordinates', 'Coordonnées')}<select data-scale>
          <option value="weights">${t('Eigenvector weights', 'Poids des vecteurs propres')}</option>
          <option value="correlation">${t('Correlation loadings', 'Corrélations avec les composantes')}</option>
        </select></label>
        <label>${t('Variable', 'Variable')}<select data-variable>${vars.map((v, j) => opt(j, esc(v), j === 0)).join('')}</select></label>
        <button data-view-trend>${t('Open in Trends', 'Ouvrir dans Tendances')}</button>
      </div>
      <div class="${k > 1 ? 'grid2' : 'stack'}">
        ${k > 1 ? `<div><div data-loading-map></div><button type="button" data-save-map class="plain">${t('Save loading chart', 'Enregistrer le graphique')} ↓ SVG</button><p class="hint">${t('The variable map follows the X and Y axes of the score plot.', 'La carte des variables reprend les axes X et Y du graphique des scores.')}</p></div>` : ''}
        <div>
          <div class="row"><label>${t('Component', 'Composante')}<select data-component>${optionList(0)}</select></label>
          ${csvButton('weights', t('Ranked loadings', 'Saturations classées'))}</div>
          <div data-bars style="margin-top:12px;max-height:300px;overflow:auto"></div>
          <p class="hint">${t('Sorted by absolute value on a scale from −1 to +1.', 'Classement par valeur absolue sur une échelle de −1 à +1.')}</p>
        </div>
      </div>
      <div data-loading-detail></div>
      <p class="hint">${t(
        'Eigenvector weights define the score from standardized measurements. Multiplying a weight by the square root of its eigenvalue gives the correlation with that score. Select a variable to inspect its signal without changing row groups.',
        'Les poids du vecteur propre définissent le score à partir des mesures standardisées. Multiplier un poids par la racine carrée de sa valeur propre donne la corrélation avec ce score. Choisissez une variable pour examiner son signal sans changer les groupes de lignes.',
      )}</p>
    </section>
    <div class="grid2">
      <section class="panel"><h2>${t('Hotelling’s T²', 'T² de Hotelling')}</h2><div data-t2></div></section>
      <section class="panel"><h2>${t('Squared prediction error', 'Erreur quadratique de prédiction')}</h2><div data-spe></div></section>
    </div>
    <div class="hint">${t(
      'Counts above each empirical reference limit use a strict inequality. T² measures distance in the retained directions. SPE measures the remaining standardized error.',
      'Les décomptes incluent les valeurs strictement supérieures aux seuils empiriques de référence. T² mesure la distance dans les directions retenues. Le SPE mesure l’erreur résiduelle standardisée.',
    )}</div>
    <section class="panel stack">
      <h2>${t('Observation contributions', 'Contributions de l’observation')}</h2>
      <div class="controls"><label>${t('Complete row', 'Ligne complète')}<input type="number" min="1" max="${X.length}" data-index></label>
        <button data-maxspe>${t('Largest SPE', 'SPE maximal')}</button><button data-maxt2>${t('Largest T²', 'T² maximal')}</button>
        ${csvButton('scores', t('All scores', 'Tous les scores'))}</div>
      <div data-current></div><div data-table="contribution"></div>
    </section>
      <section class="panel"><h2>${t('Component variance', 'Variance des composantes')}</h2>
        <div data-table="eigen"></div>
        <p class="hint">${t(
          'Q² masks one sensor at a time in up to five contiguous folds. Negative values indicate larger errors than the reference mean. Undefined results appear as a dash.',
          'Le Q² masque chaque capteur à tour de rôle dans cinq blocs contigus au maximum. Une valeur négative indique des erreurs supérieures à celles de la moyenne de référence. Un tiret indique une valeur indéterminée.',
        )}</p>
      </section>
    <section class="panel stack"><div class="row"><h2>${t('Variance by sensor and masked validation', 'Variance par capteur et validation masquée')}</h2>
      ${csvButton('coverage', t('Coverage', 'Couverture'))}</div>
      <div data-table="coverage"></div>
      <p class="hint">${
        valN
          ? t(
              'Masking hides each sensor before estimation. Validation RMSE and bias (measured minus estimated) retain the original units. A full-rank projection cannot estimate a masked measurement.',
              'Le masquage cache chaque capteur avant estimation. La RMSE et le biais de validation (mesure moins estimation) conservent les unités d’origine. Une projection de rang complet ne peut pas estimer une mesure masquée.',
            )
          : t(
              'Reserve a validation period for masked errors.',
              'Réservez une période de validation pour les erreurs masquées.',
            )
      }</p>
      <div class="controls"><label>${t('Reconstruction', 'Reconstruction')}<select data-sensor>${vars.map((v, j) => opt(j, esc(v), j === 0)).join('')}</select></label></div>
      <div data-trace></div>
    </section>
    <section class="panel"><div class="row"><h2>${t('Reference scaling and loadings', 'Échelles de référence et vecteurs propres')}</h2>
      ${csvButton('loadings', t('Loadings', 'Vecteurs propres'))}
      <button data-pca-export>${t('PCA basis', 'Base ACP')} ↓ JSON</button></div><div data-table="loadings"></div></section>`,
  )
  $('pca-export').onclick = () =>
    ctx.download('plantmv-pca.json', JSON.stringify(exportPCA(fit, vars, n), null, 2), 'application/json')
  for (const [key, name, values] of [
    ['t2', 'T²', t2],
    ['spe', 'SPE', spe],
  ]) {
    const series = [{ name, values }]
    if (limits[key] !== null)
      series.push({
        name: threshold + ' · P' + limit,
        values: values.map(() => limits[key]),
        color: '#ce7619',
      })
    line($(key), series, labels, { rows: source, onPick: (i) => inspect(i) })
  }
  let cumulative = 0
  dataTable(
    ctx,
    'eigen',
    eigen.map(({ value }, i) => ({
      [pc]: i + 1,
      [t('Eigenvalue', 'Valeur propre')]: value,
      '%': (100 * value) / vars.length,
      'R²': (cumulative += value / vars.length),
      'Q²': q2[i] ?? null,
    })),
  )
  const sensor = t('Sensor', 'Capteur')
  dataTable(
    ctx,
    'coverage',
    sensors.map((v, j) => ({
      [sensor]: vars[j],
      [t('Explained %', 'Expliqué %')]: v.coverage * 100,
      [t('Pairs', 'Paires')]: v.pairs,
      [t('Indeterminate', 'Indéterminés')]: valN - v.pairs,
      RMSE: v.rmse,
      [t('Bias', 'Biais')]: v.bias,
    })),
  )
  const pcCols = (values) => Object.fromEntries(values.map((v, a) => [pc + (a + 1), v]))
  dataTable(
    ctx,
    'loadings',
    vars.map((v, j) => ({
      [sensor]: v,
      [t('Mean', 'Moyenne')]: fit.center[j],
      [t('SD', 'Écart-type')]: fit.scale[j],
      ...pcCols(eigen.slice(0, k).map((e) => e.v[j])),
    })),
  )
  const peak = (a) => a.reduce((best, v, i) => (v > a[best] ? i : best), 0)
  const measured = t('Measured', 'Mesure'),
    projected = t('Projected', 'Projection'),
    masked = t('Masked', 'Masquée')
  let updateBiplot
  function inspect(i) {
    if (!Number.isInteger(i) || i < 0 || i >= X.length) return
    $('index').value = i + 1
    updateBiplot?.()
    $('current').textContent = [
      labels[i],
      i < n ? ref : val,
      'T² ' + fmt(t2[i], 3),
      'SPE ' + fmt(spe[i], 3),
    ].join(' · ')
    const detail = fit.inspect(X[i]).detail
    const original = ctx.linked?.sourceIndex?.(source[i])
    $('selected-row').textContent =
      t('View contributions', 'Voir les contributions') + ' · ' + labels[i] + ' ↓'
    const leading = spe[i] > 0 ? 'spe' : 't2'
    const j = peak(detail.map((d) => d[leading]))
    $('leading').textContent = [
      finite(original)
        ? t('Source row ', 'Ligne source ') + (original + 1)
        : t('Complete row ', 'Ligne complète ') + (i + 1),
      t('Largest contribution to ', 'Contribution maximale au ') + (leading === 'spe' ? 'SPE' : 'T²'),
      vars[j] + ' · ' + fmt(detail[j][leading], 3),
    ].join(' · ')
    dataTable(
      ctx,
      'contribution',
      detail
        .map((d, j) => ({
          [sensor]: vars[j],
          [measured]: X[i][j],
          [projected]: d.estimate,
          [masked]: d.masked,
          Z: d.z,
          SPE: d.spe,
          'T²': d.t2,
        }))
        .sort((a, b) => b.SPE - a.SPE),
    )
  }
  $('index').onchange = (event) => inspect(+event.target.value - 1)
  $('maxspe').onclick = () => inspect(peak(spe))
  $('maxt2').onclick = () => inspect(peak(t2))
  inspect(peak(limits.spe === null ? t2 : spe))
  const trace = () => {
    const j = +$('sensor').value,
      w = sensors[j].weights
    const loading = eigen.slice(0, k).map((e) => e.v[j])
    const series = [
      { name: measured, values: X.map((x) => x[j]) },
      { name: projected, values: scores.map((v) => fit.center[j] + fit.scale[j] * dot(v, loading)) },
    ]
    if (w)
      series.push({
        name: masked,
        values: X.map((x) => fit.center[j] + fit.scale[j] * dot(centre(x, fit), w)),
      })
    line($('trace'), series, labels, { rows: source, onPick: (i) => inspect(i) })
  }
  $('selected-row').onclick = () => $('current').scrollIntoView({ block: 'center' })
  updateBiplot = linkedPCA(ctx, $, X, labels, source, fit, inspect, trace, pc, n)
  out.querySelector('[data-csv="scores"]').onclick = () =>
    ctx.csv(
      'plantmv-scores.csv',
      labels.map((label, i) => ({
        Observation: label,
        [t('Group', 'Groupe')]: ctx.linked?.name(ctx.linked.group(source[i])) ?? null,
        [t('Period', 'Période')]: i < n ? ref : val,
        ...pcCols(scores[i]),
        'T²': t2[i],
        SPE: spe[i],
        ['T² ' + threshold]: limits.t2,
        ['SPE ' + threshold]: limits.spe,
      })),
    )
}

function showModels(ctx, out, X, y, labels, source, n, fit) {
  const { state: s, t, esc, line, scatter, fmt } = ctx
  const { ols, ridge, pls, diagnostics: d, latent } = fit
  const models = [ols, ridge, pls].filter(Boolean)
  const names = { ols: 'OLS', ridge: 'Ridge', pls: 'PLS' }
  const train = t('Training', 'Apprentissage'),
    val = 'Validation'
  const measured = t('Measured', 'Mesure'),
    predicted = t('Predicted', 'Prédiction')
  const residual = t('Residual', 'Résidu'),
    bias = t('Bias', 'Biais'),
    term = t('Term', 'Terme')
  const period = t('Period', 'Période'),
    method = t('Method', 'Méthode')
  const $ = (key) => out.querySelector('[data-' + key + ']')
  const terms = [t('Intercept', 'Constante'), ...s.vars]
  const rows = models.flatMap((m) =>
    [m.train, m.validation].map((v, i) => ({
      [method]: names[m.kind],
      [period]: i ? val : train,
      n: v.n,
      'R²': v.r2,
      RMSE: v.rmse,
      'CV(RMSE) %': v.cv,
      MAE: v.mae,
      [bias]: v.bias,
      'Durbin–Watson': v.dw,
    })),
  )
  out.insertAdjacentHTML(
    'beforeend',
    `
    <section class="panel">
      <div class="row"><h2>${t('Model comparison', 'Comparaison des modèles')} · ${esc(s.target)}</h2>
        ${csvButton('comparison', t('Metrics', 'Indicateurs'))}</div>
      <div data-table="comparison"></div>
      <p class="hint">${t(
        'Prediction RMSE divides the error sum of squares by n before taking the square root. Bias is measured minus predicted. Durbin–Watson uses consecutive complete rows. Ridge penalizes standardized slopes. Reserve fresh data if you tune on validation.',
        'La RMSE de prédiction utilise n comme diviseur de la somme des carrés des erreurs. Le biais est la mesure moins la prédiction. Durbin–Watson utilise les lignes complètes successives. Ridge pénalise les pentes standardisées. Prévoyez de nouvelles données si vous ajustez les réglages sur la validation.',
      )}</p>
      ${!ols ? `<p class="warning">${t('OLS is unavailable. Check collinearity and the number of training rows.', 'OLS indisponible. Vérifiez la colinéarité et le nombre de lignes d’apprentissage.')}</p>` : ''}
      ${latent.components.length < s.k ? `<p class="warning">${t('PLS stopped at the number of estimable components', 'PLS a atteint le nombre de composantes estimables')} · ${latent.components.length} / ${s.k}</p>` : ''}
    </section>
    <section class="panel stack">
      <div class="controls"><label>${t('Inspect model', 'Examiner le modèle')}<select data-method>
        ${models.map((m) => opt(m.kind, names[m.kind], m.kind === s.method)).join('')}</select></label>
        <label>${period}<select data-period>${opt(1, val, true)}${opt(0, train)}${opt(2, t('All rows', 'Toutes les lignes'))}</select></label>
        <button data-export>${t('Save soft sensor', 'Enregistrer le capteur')} ↓ JSON</button>
        ${csvButton('predictions', t('All predictions', 'Toutes les prédictions'))}
      </div>
      <div data-pred></div>
      <div class="grid2"><div><h3>${t('Measured versus predicted', 'Mesure selon la prédiction')}</h3><div data-xy></div></div>
        <div><h3>${t('Residuals versus predicted', 'Résidus selon la prédiction')}</h3><div data-err></div></div></div>
      <h3>${t('Residuals by observation', 'Résidus par observation')}</h3><div data-series></div>
    </section>
    <section class="panel">
      <div class="row"><h2>${t('Coefficients in original units', 'Coefficients en unités d’origine')}</h2>
        ${csvButton('coefficients', t('Coefficients', 'Coefficients'))}</div>
      <div data-table="coefficients"></div>
      <p class="hint">${t('VIP measures variable importance in PLS. PLS requires a separate Hydro-Québec method review.', 'Le VIP mesure l’importance des variables en PLS. La méthode PLS exige un examen distinct par Hydro-Québec.')}</p>
      ${
        pls
          ? `<details><summary>${t('PLS components', 'Composantes PLS')} · ${latent.components.length}</summary>
        <div class="controls"><label>${t('Component', 'Composante')}<select data-latent-pc>
        ${latent.components.map((_, i) => opt(i, 'PLS ' + (i + 1), i === 0)).join('')}</select></label>
        <label>${t('Variable chart', 'Graphique des variables')}<select data-latent-kind>
        <option value="loading">${t('X loadings', 'Saturations X')}</option>
        <option value="w">${t('X weights', 'Poids X')}</option></select></label>
        <button type="button" data-latent-trends>${t('Open in Trends', 'Voir les tendances')}</button></div>
        <div data-latent-bars></div>
        <div data-table="latent"></div>${csvButton('latent', t('Weights and loadings', 'Poids et saturations'))}
        <div data-pls></div></details>`
          : ''
      }
    </section>`,
  )
  dataTable(ctx, 'comparison', rows)
  dataTable(
    ctx,
    'coefficients',
    terms.map((key, i) => ({
      [term]: key,
      ...Object.fromEntries(models.map((m) => [names[m.kind], i ? m.coefficients[i - 1] : m.intercept])),
      VIP: i ? latent.vip[i - 1] : null,
    })),
  )
  const scoreCols = (x) => {
    const z = centre(x, fit.m)
    return Object.fromEntries(latent.components.map((c, j) => ['PLS ' + (j + 1), dot(z, c.rotation)]))
  }
  if (pls) {
    let selected = 0
    function drawPLS() {
      const component = latent.components[+$('latent-pc').value]
      const values = component[$('latent-kind').value]
      const ranked = s.vars
        .map((name, j) => ({ name, j, weight: values[j] }))
        .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
      loadingBars(
        ctx,
        $('latent-bars'),
        ranked,
        false,
        selected,
        (j) => {
          selected = j
          drawPLS()
        },
        Math.max(1, ...values.map(Math.abs)),
      )
    }
    $('latent-pc').onchange = $('latent-kind').onchange = drawPLS
    $('latent-trends').onclick = () => {
      ctx.data.settings.trends = { keys: [s.vars[selected], s.target], standard: true }
      ctx.go('trends')
    }
    drawPLS()
    dataTable(
      ctx,
      'latent',
      latent.components.flatMap((c, a) =>
        s.vars.map((v, j) => ({
          [t('Component', 'Composante')]: a + 1,
          [term]: v,
          [t('Weight', 'Poids')]: c.w[j],
          [t('X loading', 'Saturation X')]: c.loading[j],
          [t('Y loading', 'Saturation Y')]: c.q,
        })),
      ),
    )
    line(
      $('pls'),
      latent.components.slice(0, 4).map((c, a) => ({
        name: 'PLS ' + (a + 1),
        values: X.map((x) => dot(centre(x, fit.m), c.rotation)),
      })),
      labels,
      { rows: source },
    )
  }
  const draw = () => {
    s.method = $('method').value
    const m = fit[s.method],
      part = +$('period').value
    const range = (values) => (part === 2 ? values : part === 1 ? values.slice(n) : values.slice(0, n))
    const values = range(y),
      times = range(labels),
      linkedRows = range(source),
      pred = range(m.predictions)
    const errors = values.map((v, i) => v - pred[i])
    line(
      $('pred'),
      [
        { name: measured, values },
        { name: predicted, values: pred },
      ],
      times,
      { rows: linkedRows },
    )
    scatter($('xy'), pred, values, { rows: linkedRows, xLabel: predicted, yLabel: measured })
    scatter($('err'), pred, errors, { rows: linkedRows, xLabel: predicted, yLabel: residual })
    line($('series'), [{ name: residual, values: errors, color: '#435bc5' }], times, {
      rows: linkedRows,
      height: 185,
    })
    $('export').onclick = () =>
      ctx.download(
        'plantmv-' + m.kind + '.json',
        JSON.stringify(exportSensor(m, fit, s.target, s.vars), null, 2),
        'application/json',
      )
  }
  $('method').onchange = $('period').onchange = draw
  draw()
  out.querySelector('[data-csv="predictions"]').onclick = () =>
    ctx.csv(
      'plantmv-predictions.csv',
      labels.map((label, i) => ({
        Observation: label,
        [t('Group', 'Groupe')]: ctx.linked?.name(ctx.linked.group(source[i])) ?? null,
        [period]: i < n ? train : val,
        [measured]: y[i],
        ...Object.fromEntries(
          models.flatMap((m) => [
            [names[m.kind] + ' ' + predicted, m.predictions[i]],
            [names[m.kind] + ' ' + residual, y[i] - m.predictions[i]],
          ]),
        ),
        ...scoreCols(X[i]),
      })),
    )
  if (fit.blocks.length) {
    out.insertAdjacentHTML(
      'beforeend',
      `<section class="panel">
      <div class="row"><h2>${t('Cumulative OLS predictor blocks', 'Blocs cumulatifs de prédicteurs OLS')}</h2>
        ${csvButton('blocks', t('Blocks', 'Blocs'))}</div><div data-table="blocks"></div></section>`,
    )
    dataTable(
      ctx,
      'blocks',
      fit.blocks.map((b, i) => ({
        [t('Added predictor', 'Prédicteur ajouté')]: s.vars[b.size - 1],
        [train + ' R²']: b.train.r2,
        'Δ R²': i ? b.train.r2 - fit.blocks[i - 1].train.r2 : null,
        [val + ' RMSE']: b.validation.rmse,
        [val + ' · ' + bias]: b.validation.bias,
      })),
    )
  }
  if (!d) return
  out.insertAdjacentHTML(
    'beforeend',
    `
    <section class="panel">
      <div class="row"><h2>${t('OLS inference', 'Inférence OLS')}</h2>${csvButton('inference', 'OLS')}</div>
      <p>${t('Adjusted R²', 'R² ajusté')} · ${fmt(d.adjusted, 4)} &nbsp;
        ${t('Regression RMSE', 'RMSE de régression')} · ${fmt(d.rmse, 4)} &nbsp;
        ${t('Residual degrees of freedom', 'Degrés de liberté résiduels')} · ${d.df}</p>
      <div data-table="inference"></div>
      <p class="hint">${t(
        'The t tests and 95% intervals use classical standard errors. HC3 allows unequal variance. VIF measures variance inflation from other predictors.',
        'Les tests t et les intervalles à 95 % utilisent les erreurs types classiques. HC3 tient compte des variances inégales. Le VIF mesure l’inflation de la variance due aux autres prédicteurs.',
      )}</p>
    </section>
    <section class="panel stack">
      <div class="row"><h2>${t('OLS observation influence', 'Influence des observations OLS')}</h2>
        ${csvButton('influence', t('Full ranking', 'Classement complet'))}</div>
      <div class="controls">
        <label>${t('Simulate omitting training row', 'Simuler le retrait de la ligne d’apprentissage')}
          <input data-sim type="number" min="1" max="${n}"></label><div data-delta></div>
      </div>
      <p class="hint">${t(
        'The simulation keeps the fitted model and validation period unchanged. Cook’s distance can be undefined at unit leverage or near-zero residual variance.',
        'La simulation conserve le modèle ajusté et la période de validation. La distance de Cook peut être indéterminée à levier unitaire ou si la variance résiduelle est quasi nulle.',
      )}</p>
      <div data-table="influence"></div>
    </section>`,
  )
  dataTable(
    ctx,
    'inference',
    d.stats.map((r, i) => ({
      [term]: terms[i],
      β: r.beta,
      [t('SE', 'ET')]: r.se,
      HC3: r.hc3,
      t: r.t,
      p: r.p,
      '2.5%': r.lower,
      '97.5%': r.upper,
      VIF: r.vif,
    })),
  )
  const ranked = d.influence.slice().sort((a, b) => (b.cook ?? -1) - (a.cook ?? -1))
  dataTable(
    ctx,
    'influence',
    ranked.map((r) => ({
      [t('Row', 'Ligne')]: r.i + 1,
      Observation: labels[r.i],
      [measured]: y[r.i],
      [predicted]: ols.predictions[r.i],
      [residual]: y[r.i] - ols.predictions[r.i],
      [t('Leverage', 'Levier')]: r.h,
      [t('Studentized residual', 'Résidu studentisé')]: r.r,
      Cook: r.cook,
    })),
    15,
  )
  $('sim').onchange = () => {
    const i = +$('sim').value - 1
    const v = Number.isInteger(i) && i >= 0 && i < n ? d.sensitivity(i) : null
    $('delta').textContent = v
      ? labels[i] + ' · ' + val + ' RMSE · ' + fmt(ols.validation.rmse, 4) + ' → ' + fmt(v.rmse, 4)
      : '—'
  }
  $('sim').value = ranked[0].i + 1
  $('sim').onchange()
}

// A loading marks a variable rather than an observation. Its index always refers
// to the fitted column order, even when the signed bar chart is sorted.
export function loadingRows(fit, variables, component) {
  const { v, value } = fit.eigen[component]
  return variables
    .map((name, j) => ({
      name,
      j,
      weight: v[j],
      correlation: v[j] * Math.sqrt(value),
      contribution: 100 * v[j] ** 2,
    }))
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
}

function loadingMap(ctx, host, points, selected, xlabel, ylabel, correlation, choose) {
  const { esc, fmt, t } = ctx
  const cx = 240,
    cy = 172,
    r = 135
  const nodes = points.map(({ j, name, x, y }) => ({ j, name, x, y, px: cx + r * x, py: cy - r * y }))
  // Labels use two outer columns so neighbouring sensors remain individually clickable.
  for (const side of [-1, 1]) {
    const block = nodes.filter((o) => (o.x < 0 ? -1 : 1) === side).sort((a, b) => a.py - b.py)
    const step = Math.min(19, 304 / Math.max(1, block.length - 1))
    let last = 20 - step
    for (const [i, o] of block.entries()) {
      o.ly = Math.min(324 - (block.length - 1 - i) * step, Math.max(last + step, o.py))
      o.lx = cx + (r + 14) * side
      o.side = side
      last = o.ly
    }
  }
  const tick = (x, y, label) =>
    `<text x="${x}" y="${y}" text-anchor="middle" fill="#64748b" font-size="12">${label}</text>`
  host.innerHTML = `<svg viewBox="0 0 480 344" style="width:100%;max-height:390px;display:block" role="group" aria-label="${t('Variable coordinates', 'Coordonnées des variables')}">
    ${correlation ? `<circle cx="${cx}" cy="${cy}" r="${r}" fill="#f7fafc" stroke="#a2b8c8"/>` : ''}
    <path d="M105 172 H375 M240 37 V307" stroke="#8b9eaf"/>
    ${tick(112, 187, '−1')}${tick(365, 187, '+1')}${tick(256, 45, '+1')}${tick(256, 308, '−1')}${tick(232, 188, '0')}
    ${tick(cx, 20, ylabel)}${tick(cx, 334, xlabel)}
    ${nodes
      .sort((a, b) => +(a.j === selected) - +(b.j === selected))
      .map((o) => {
        const active = o.j === selected
        const color = active ? '#b55509' : '#087e83'
        const title = esc(o.name) + ' · ' + xlabel + ' ' + fmt(o.x, 4) + ' · ' + ylabel + ' ' + fmt(o.y, 4)
        const short = o.name.length > 12 ? o.name.slice(0, 11) + '…' : o.name
        return `<g role="button" tabindex="0" data-loading="${o.j}" aria-label="${title}" aria-pressed="${active}" style="cursor:pointer">
        <title>${title}</title>
        <line x1="${cx}" y1="${cy}" x2="${o.px}" y2="${o.py}" stroke="${color}" stroke-width="${active ? 2.5 : 1.3}"/>
        <line x1="${o.px}" y1="${o.py}" x2="${o.lx}" y2="${o.ly}" stroke="${color}" stroke-dasharray="2 3" opacity=".6"/>
        <circle cx="${o.px}" cy="${o.py}" r="${active ? 6 : 4.5}" fill="${color}" stroke="white"/>
        <text x="${o.lx + o.side * 3}" y="${o.ly + 4}" text-anchor="${o.side < 0 ? 'end' : 'start'}" fill="${active ? color : '#29465e'}"
          font-size="12" font-weight="${active ? '700' : '500'}"${short.length > 10 ? ' textLength="81" lengthAdjust="spacingAndGlyphs"' : ''}>${esc(short)}</text>
      </g>`
      })
      .join('')}
  </svg>`
  for (const node of host.querySelectorAll('[data-loading]')) {
    node.onclick = () => choose(+node.dataset.loading)
    node.onkeydown = (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault()
        choose(+node.dataset.loading)
        host.querySelector('[data-loading="' + node.dataset.loading + '"]').focus()
      }
    }
  }
}

function linkedPCA(ctx, $, X, labels, source, fit, inspect, trace, pc, n) {
  const { state: s, t, esc, fmt, line, scatter, linked } = ctx
  const { k, vars } = s
  const { scores, eigen } = fit
  const index = (v) => Number.isInteger(v) && v >= 0 && v < k
  const key = (i) => pc + (i + 1)
  let x = index(s.axisX) ? s.axisX : 0
  let y = index(s.axisY) && s.axisY !== x ? s.axisY : x === 0 ? 1 : 0
  let selected = Math.max(0, vars.indexOf(s.selectedVariable))
  const signals = Array.isArray(s.signals)
    ? [...new Set(s.signals.filter((v) => vars.includes(v)))].slice(0, 3)
    : []
  if (!signals.length) signals.push(...vars.slice(0, 3))
  $('scale').value = s.coordinates === 'correlation' ? 'correlation' : 'weights'
  $('component').value = index(s.component) ? s.component : 0
  const biplot = () => k > 1 && $('view').value === 'biplot'
  let plane = null
  function readout() {
    if (!plane) return
    const j = selected,
      i = +$('index').value - 1
    if (!Number.isInteger(i) || i < 0 || i >= X.length) return
    const arrow = plane.vectors[j]
    const estimate = (plane.xs[i] * arrow.x + plane.ys[i] * arrow.y) / plane.factor
    const observed = (X[i][j] - fit.center[j]) / fit.scale[j]
    $('point-label').textContent = labels[i]
    ctx.table(
      $('point-table'),
      signals.map((name) => {
        const q = vars.indexOf(name),
          v = plane.vectors[q]
        const z = (X[i][q] - fit.center[q]) / fit.scale[q]
        const projection = (plane.xs[i] * v.x + plane.ys[i] * v.y) / plane.factor
        return {
          Variable: name,
          [t('Measured', 'Mesure')]: z,
          [key(x) + ' + ' + key(y)]: projection,
          [t('Difference', 'Écart')]: z - projection,
        }
      }),
    )
    $('biplot-readout').textContent = [
      vars[j],
      t('Two-axis estimate', 'Estimation sur deux axes') + ' ' + fmt(estimate, 3) + ' σ',
      t('Measured', 'Mesure') + ' ' + fmt(observed, 3) + ' σ',
    ].join(' · ')
  }
  const options = { rows: source, onPick: inspect, height: 270 }
  function drawSignals() {
    s.signals = signals.slice()
    $('channels').innerHTML = vars
      .map(
        (v, j) =>
          `<label><input type="checkbox" data-channel="${j}" ${signals.includes(v) ? 'checked' : ''}>${esc(v)}</label>`,
      )
      .join('')
    $('channels').onchange = (e) => {
      const name = vars[+e.target.dataset.channel]
      if (e.target.checked) {
        if (signals.length === 3) signals.shift()
        signals.push(name)
      } else if (signals.length > 1) signals.splice(signals.indexOf(name), 1)
      drawSignals()
    }
    line(
      $('zlines'),
      signals.map((name) => {
        const j = vars.indexOf(name)
        return { name, values: X.map((row) => (row[j] - fit.center[j]) / fit.scale[j]) }
      }),
      labels,
      { ...options, height: biplot() ? 320 : 270 },
    )
    readout()
  }
  function drawLoadings() {
    const a = +$('component').value
    const correlation = $('scale').value === 'correlation'
    s.coordinates = $('scale').value
    s.component = a
    const sorted = loadingRows(fit, vars, a)
    if (k > 1) {
      const val = (j, i) => eigen[i].v[j] * (correlation ? Math.sqrt(eigen[i].value) : 1)
      $('save-map').onclick = () => {
        const svg = $('loading-map').querySelector('svg')
        ctx.download('PlantMV-PCA.svg', new XMLSerializer().serializeToString(svg), 'image/svg+xml')
      }
      loadingMap(
        ctx,
        $('loading-map'),
        vars.map((name, j) => ({ name, j, x: val(j, x), y: val(j, y) })),
        selected,
        key(x),
        key(y),
        correlation,
        choose,
      )
    }
    loadingBars(ctx, $('bars'), sorted, correlation, selected, choose)
    const current = sorted.find((d) => d.j === selected)
    const wt = t('Weight', 'Poids'),
      corr = t('Correlation', 'Corrélation')
    $('loading-detail').textContent = [
      current.name,
      key(a),
      wt + ' ' + fmt(current.weight, 4),
      corr + ' ' + fmt(current.correlation, 4),
      'Contribution ' + fmt(current.contribution, 2) + '%',
    ].join(' · ')
    dataTable(
      ctx,
      'weights',
      sorted.map((d) => ({
        Variable: d.name,
        [pc]: a + 1,
        [wt]: d.weight,
        [corr]: d.correlation,
        'Contribution %': d.contribution,
      })),
    )
  }
  function choose(j) {
    selected = j
    s.selectedVariable = vars[j]
    $('variable').value = $('sensor').value = j
    if (!signals.includes(vars[j])) {
      if (signals.length === 3) signals.pop()
      signals.push(vars[j])
      drawSignals()
    }
    drawLoadings()
    trace()
    if (biplot()) project()
  }
  $('variable').onchange = $('sensor').onchange = (e) => choose(+e.target.value)
  $('component').onchange = drawLoadings
  $('scale').onchange = () => {
    drawLoadings()
    if (biplot()) project()
  }
  $('view-trend').onclick = () => {
    const trend = (ctx.data.settings.trends ??= {})
    trend.variable = vars[selected]
    trend.keys = [vars[selected], ...signals.filter((name) => name !== vars[selected])].slice(0, 3)
    trend.standard = true
    ctx.go('trends')
  }
  function project() {
    if (k === 1) line($('scores'), [{ name: key(0), values: scores.map((v) => v[0]) }], labels, options)
    else {
      s.axisX = x
      s.axisY = y
      $('xaxis').value = x
      $('yaxis').value = y
      s.scoreView = $('view').value
      $('biplot-tools').hidden = $('estimates').hidden = !biplot()
      plane = null
      if (biplot()) {
        const correlation = $('scale').value === 'correlation'
        const factor = +$('biplot-factor').value
        const contour = $('contour').checked
        s.arrowScale = factor
        s.showContour = contour
        $('biplot-variable').value = selected
        $('biplot-scale').value = $('scale').value
        plane = biplotPlane(fit, x, y, n, { factor, correlation, contour })
        const units = correlation ? t(' / SD', ' / ÉT') : ''
        const vectors = correlation ? t('correlations', 'corrélations') : t('weights', 'poids')
        const overlay = vectorOverlay(plane, vars, selected, choose)
        scatter($('scores'), plane.xs, plane.ys, {
          ...options,
          ...overlay,
          height: 320,
          xLabel: key(x) + units,
          yLabel: key(y) + units,
          bounds: plane.bounds,
          equalScale: true,
        })
        $('biplot-help').textContent =
          t(
            'Arrows show ' +
              vectors +
              ' × ' +
              factor +
              '. Divide the point–arrow dot product by ' +
              factor +
              ' to estimate the standardized measurement from these axes.',
            'Les flèches représentent les ' +
              vectors +
              ' × ' +
              factor +
              '. Divisez le produit scalaire du point et de la flèche par ' +
              factor +
              ' pour estimer la mesure standardisée sur ces axes.',
          ) +
          (contour
            ? t(
                ' The dashed ellipse uses the reference 95th percentile of the two-axis standardized distance.',
                ' L’ellipse en pointillés suit le 95ᵉ centile de la distance standardisée de référence sur les deux axes.',
              )
            : '')
        $('vector-export').onclick = () =>
          ctx.csv(
            'plantmv-biplot.csv',
            plane.vectors.map((v, j) => ({
              Variable: vars[j],
              [t('Coordinates', 'Coordonnées')]: vectors,
              [t('Factor', 'Facteur')]: factor,
              [key(x)]: v.x / factor,
              [key(y)]: v.y / factor,
              [t('Arrow X', 'Flèche X')]: v.x,
              [t('Arrow Y', 'Flèche Y')]: v.y,
            })),
          )
        readout()
        return
      }
      scatter(
        $('scores'),
        scores.map((v) => v[x]),
        scores.map((v) => v[y]),
        { ...options, xLabel: key(x), yLabel: key(y) },
      )
    }
  }
  if (k > 1) {
    $('view').value = s.scoreView === 'biplot' ? 'biplot' : 'scores'
    $('biplot-factor').value = [1, 2, 3].includes(s.arrowScale) ? s.arrowScale : 2
    $('contour').checked = s.showContour === true
    $('view').onchange = () => {
      project()
      drawSignals()
    }
    $('biplot-factor').onchange = $('contour').onchange = project
    $('biplot-variable').onchange = (e) => choose(+e.target.value)
    $('biplot-scale').onchange = (e) => {
      $('scale').value = e.target.value
      drawLoadings()
      project()
    }
    $('xaxis').onchange = (e) => {
      const i = +e.target.value
      if (i === y) y = x
      x = i
      project()
      drawLoadings()
    }
    $('yaxis').onchange = (e) => {
      const i = +e.target.value
      if (i === x) x = y
      y = i
      project()
      drawLoadings()
    }
  }
  drawSignals()
  if (!biplot()) project()
  choose(selected)
  const profile = $('profile')
  linked?.track(profile, () => {
    const ids = source.map((r) => linked.group(r))
    const active = linked.focus?.() || linked.active()
    const id = active && ids.includes(active) ? active : ids.find(Boolean)
    profile.hidden = !id
    if (!id) return
    const group = linked.name(id)
    const count = ids.filter((v) => v === id).length
    const other = source.length - count
    profile.innerHTML = `<div class="row"><h2>${t('Mean measurements by group', 'Mesures moyennes par groupe')}</h2>
      <strong style="color:${esc(linked.color(id))}">${esc(group)} · ${count}</strong>
      ${csvButton('profile', t('Means', 'Moyennes'))}</div><div data-table="profile"></div>`
    dataTable(
      ctx,
      'profile',
      vars.map((name, j) => {
        let a = 0,
          b = 0
        for (let i = 0; i < X.length; i++) {
          if (ids[i] === id) a += X[i][j]
          else b += X[i][j]
        }
        return {
          Variable: name,
          [t('Group', 'Groupe') + ' · ' + group]: a / count,
          [t('Other rows', 'Autres lignes')]: other ? b / other : null,
          [t('Difference in reference SD', 'Écart en écarts-types de référence')]: other
            ? (a / count - b / other) / fit.scale[j]
            : null,
        }
      }),
    )
  })
  return readout
}

function loadingBars(ctx, bars, sorted, correlation, selected, choose, bound = 1) {
  const { esc, fmt } = ctx
  bars.innerHTML = sorted
    .map(({ name, j, weight, correlation: r }) => {
      const v = correlation ? r : weight
      const active = j === selected
      const width = Math.min(50, (Math.abs(v) * 50) / bound)
      const color = v < 0 ? '#435bc5' : '#087e83'
      return `<button type="button" data-bar="${j}" aria-pressed="${active}" title="${esc(name)}"
          style="display:grid;grid-template-columns:31% 1fr 62px;width:100%;align-items:center;gap:6px;text-align:left;margin:4px 0;background:${active ? '#fff5e8' : 'white'};border-color:${active ? '#e19b46' : '#dde6ec'}">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(name)}</span>
          <span style="position:relative;height:18px;background:linear-gradient(90deg,transparent 49.6%,#9ba9ba 49.6%,#9ba9ba 50.4%,transparent 50.4%)">
            <span style="position:absolute;top:3px;height:12px;border-radius:2px;left:${v < 0 ? 50 - width : 50}%;width:${width}%;background:${color}"></span>
          </span><span style="text-align:right;font-variant-numeric:tabular-nums">${fmt(v, 4)}</span>
        </button>`
    })
    .join('')
  bars.onclick = (e) => {
    const bar = e.target.closest('[data-bar]')
    if (bar) choose(+bar.dataset.bar)
  }
}

// If Z = T Vᵀ, scores T and eigenvector weights V may be rescaled by
// reciprocal diagonal factors without changing their cross-product.
// The separate display magnification multiplies both arrow coordinates equally.
export function biplotPlane(fit, x, y, n, { factor = 2, correlation = false, contour = false } = {}) {
  const { scores, eigen } = fit
  if (
    x === y ||
    ![x, y].every((i) => Number.isInteger(i) && i >= 0 && i < scores[0].length) ||
    !Number.isInteger(n) ||
    n < 2 ||
    n > scores.length ||
    !finite(factor) ||
    factor <= 0
  )
    throw Error('plane')
  const dx = Math.sqrt(eigen[x].value),
    dy = Math.sqrt(eigen[y].value)
  const sx = correlation ? dx : 1,
    sy = correlation ? dy : 1
  const xs = scores.map((row) => row[x] / sx)
  const ys = scores.map((row) => row[y] / sy)
  const vectors = eigen[x].v.map((v, j) => ({ j, x: factor * sx * v, y: factor * sy * eigen[y].v[j] }))
  let ellipse = null
  if (contour) {
    const distances = seq(n, (i) => Math.hypot(scores[i][x] / dx, scores[i][y] / dy))
    const radius = percentile(distances, 95)
    ellipse = { rx: (radius * dx) / sx, ry: (radius * dy) / sy }
  }
  const rx = ellipse?.rx || 0,
    ry = ellipse?.ry || 0
  const bounds = { xmin: -rx, xmax: rx, ymin: -ry, ymax: ry }
  function include(a, b) {
    bounds.xmin = Math.min(bounds.xmin, a)
    bounds.xmax = Math.max(bounds.xmax, a)
    bounds.ymin = Math.min(bounds.ymin, b)
    bounds.ymax = Math.max(bounds.ymax, b)
  }
  xs.forEach((v, i) => include(v, ys[i]))
  vectors.forEach((v) => include(v.x, v.y))
  const pad = 0.06 * (bounds.xmax - bounds.xmin)
  bounds.xmin -= pad
  bounds.xmax += pad
  return { xs, ys, vectors, factor, ellipse, bounds }
}

// Vector tips and names have their own hit areas. A vector selection never
// writes to the linked observation groups, including when a colour is active.
function vectorOverlay(plane, vars, selected, choose) {
  const hits = []
  function overlayPick(x, y) {
    const hit = hits.find((box) => Math.abs(x - box.x) <= box.w && Math.abs(y - box.y) <= box.h)
    if (!hit) return false
    choose(hit.j)
    return true
  }
  function overlay({ cx, px, py, L, R, top, bot }) {
    hits.length = 0
    const ox = px(0),
      oy = py(0)
    cx.save()
    cx.beginPath()
    cx.rect(L, top, R - L, bot - top)
    cx.clip()
    cx.lineWidth = 1
    cx.globalAlpha = 1
    cx.strokeStyle = 'rgba(38,58,80,.44)'
    cx.beginPath()
    cx.moveTo(L, oy)
    cx.lineTo(R, oy)
    cx.moveTo(ox, top)
    cx.lineTo(ox, bot)
    cx.stroke()
    if (plane.ellipse) {
      cx.beginPath()
      cx.setLineDash([5, 4])
      cx.strokeStyle = '#46566f'
      cx.ellipse(
        ox,
        oy,
        Math.abs(px(plane.ellipse.rx) - ox),
        Math.abs(py(plane.ellipse.ry) - oy),
        0,
        0,
        2 * Math.PI,
      )
      cx.stroke()
      cx.setLineDash([])
    }
    const points = plane.vectors
      .map(({ x, y, j }) => {
        const a = px(x),
          b = py(y)
        return {
          j,
          a,
          b,
          length: Math.hypot(a - ox, b - oy),
          angle: Math.atan2(b - oy, a - ox),
          active: j === selected,
          color: j === selected ? '#a74408' : '#172e51',
        }
      })
      .sort((a, b) => +b.active - +a.active || b.length - a.length)
    for (const p of points.slice().reverse()) {
      const { a, b, length, angle, color, active } = p
      if (length < 2) continue
      cx.save()
      cx.translate(ox, oy)
      cx.rotate(angle)
      cx.lineCap = 'round'
      cx.lineJoin = 'round'
      const size = Math.min(length * 0.5, active ? 9 : 7)
      cx.beginPath()
      cx.moveTo(0, 0)
      cx.lineTo(length, 0)
      cx.lineTo(length - size, -size * 0.52)
      cx.moveTo(length, 0)
      cx.lineTo(length - size, size * 0.52)
      cx.strokeStyle = 'rgba(255,255,255,.9)'
      cx.lineWidth = active ? 5 : 4
      cx.stroke()
      cx.strokeStyle = color
      cx.lineWidth = active ? 2.5 : 1.65
      cx.stroke()
      cx.restore()
    }
    // Reserve all endpoints, then place a limited number of labels in free
    // space. The selected variable gets first choice, including a zero vector.
    const boxes = [{ x: ox, y: oy, w: 6, h: 6 }]
    for (const { a, b, length, j } of points) {
      if (length < 2) continue
      const tip = { x: a, y: b, w: 7, h: 7, j }
      hits.push(tip)
      boxes.push(tip)
    }
    cx.font = '600 11px system-ui,sans-serif'
    cx.textBaseline = 'middle'
    cx.textAlign = 'center'
    for (const p of points.slice(0, 8)) {
      if (p.length < 2 && !p.active) continue
      const label = vars[p.j].length <= 15 ? vars[p.j] : vars[p.j].slice(0, 14) + '…'
      const w = Math.min(56, (R - L) / 4, cx.measureText(label).width / 2 + 6)
      let box
      for (const gap of [4, 18, 34, 54]) {
        for (const shift of [0, -1, 1, -2, 2, -3, 3, 4]) {
          const a = p.angle + (shift * Math.PI) / 4
          const x = Math.max(L + w + 1, Math.min(R - w - 1, p.a + Math.cos(a) * (w + gap + 10)))
          const y = Math.max(top + 10, Math.min(bot - 10, p.b + Math.sin(a) * (20 + gap)))
          if (boxes.some((v) => Math.abs(v.x - x) < w + v.w + 2 && Math.abs(v.y - y) < v.h + 11)) continue
          box = { x, y, w, h: 9, j: p.j }
          break
        }
        if (box) break
      }
      if (!box) continue
      const { x, y } = box
      boxes.push(box)
      hits.push(box)
      cx.strokeStyle = p.color
      cx.lineWidth = 1
      cx.beginPath()
      cx.moveTo(p.a, p.b)
      cx.lineTo(x, y)
      cx.setLineDash([2, 3])
      cx.stroke()
      cx.setLineDash([])
      cx.fillStyle = p.active ? '#fff1db' : '#fff'
      cx.fillRect(x - w, y - 9, 2 * w, 18)
      cx.strokeRect(x - w, y - 9, 2 * w, 18)
      cx.fillStyle = p.color
      cx.fillText(label, x, y + 0.5, 2 * w - 8)
    }
    cx.restore()
  }
  return { overlay, overlayPick }
}
