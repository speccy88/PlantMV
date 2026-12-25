// PlantMV Web. All source intervals and model ranges are half-open instants.
const HOUR = 3600000
const finite = Number.isFinite
const iso = (ms) => new Date(ms).toISOString()
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0)
const check = (ok, code = 'settings') => {
  if (!ok) throw new Error(code)
}

function timestamp(value) {
  check(
    typeof value === 'string' &&
      /^\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d{1,3})?)?(?:Z|[+-]\d\d:?\d\d)$/i.test(value),
    'time',
  )
  const ms = Date.parse(value.replace(' ', 'T'))
  const date = Date.parse(value.slice(0, 10) + 'T00:00:00Z')
  check(
    finite(ms) &&
      finite(date) &&
      iso(date).slice(0, 10) === value.slice(0, 10) &&
      value.slice(11, 13) < '24' &&
      value.slice(0, 4) >= '1900',
    'time',
  )
  return ms
}

function validate(c) {
  check(c && Array.isArray(c.predictors) && c.predictors.length <= 4)
  const cols = [c.time, c.target, ...c.predictors]
  if (c.end) cols.push(c.end)
  check(cols.every((x) => typeof x === 'string' && x.length) && new Set(cols).size === cols.length, 'mapping')
  check(['America/Toronto', 'UTC'].includes(c.zone) && ['hour', 'day'].includes(c.period))
  check(['start', 'end', 'sample'].includes(c.role) && (!c.end || c.role === 'start'))
  check(['MW', 'kW', 'MWh', 'kWh'].includes(c.unit) && !(c.role === 'sample' && c.unit.endsWith('h')), 'unit')
  check(
    finite(c.minutes) &&
      c.minutes > 0 &&
      c.minutes <= 1440 &&
      Math.abs(c.minutes * 60000 - Math.round(c.minutes * 60000)) < 1e-7,
  )
}

// In both supported zones, local midnights fall on UTC hour boundaries.
// Step over local hours to distinguish both occurrences of 01:00 in autumn.
function calendar(start, end, c) {
  const clock = new Intl.DateTimeFormat('en-CA', {
    timeZone: c.zone,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    hourCycle: 'h23',
    timeZoneName: 'shortOffset',
  })
  const local = (ms) => Object.fromEntries(clock.formatToParts(ms).map((p) => [p.type, p.value]))
  const label = (p) => p.year + '-' + p.month + '-' + p.day
  const periods = []
  let a = Math.floor(start / HOUR) * HOUR
  if (c.period === 'day') while (local(a).hour !== '00') a -= HOUR
  while (a < end) {
    check(periods.length < 100000, 'size')
    const p = local(a)
    let b = a + HOUR
    let name = label(p)
    if (c.period === 'day') {
      b = a + 23 * HOUR
      while (local(b).hour !== '00') b += HOUR
    } else name += ' ' + p.hour + ':00 ' + p.timeZoneName
    periods.push({
      name,
      a,
      b,
      hours: (b - a) / HOUR,
      meterMs: 0,
      completeMs: 0,
      total: 0,
      sums: c.predictors.map(() => 0),
      negative: false,
    })
    a = b
  }
  return periods
}

export function aggregateEnergy(rows, c) {
  validate(c)
  const sample = c.role === 'sample'
  check(rows.length > (sample ? 1 : 0), 'empty')
  const source = rows.map((row) => ({ row, ms: timestamp(row[c.time]) })).sort((x, y) => x.ms - y.ms)
  const duration = Math.round(c.minutes * 60000)
  const intervals = []
  const scale = c.unit.startsWith('k') ? 0.001 : 1
  const isEnergy = c.unit.endsWith('h')
  for (let i = 0; i < source.length - Number(sample); i++) {
    const { row, ms } = source[i]
    const next = sample ? source[i + 1] : source[i]
    const a = c.role === 'end' ? ms - duration : ms
    const b = sample ? next.ms : c.end ? timestamp(row[c.end]) : a + duration
    check(b > a && (!i || a >= intervals[i - 1].b), 'overlap')
    intervals.push({ a, b, row, next: next.row })
  }
  const periods = calendar(intervals[0].a, intervals.at(-1).b, c)
  let cursor = 0
  for (const { a, b, row, next } of intervals) {
    if (sample && b - a > duration) continue
    const y = row[c.target],
      z = next[c.target]
    if (!finite(y) || !finite(z)) continue
    const complete = c.predictors.every((x) => finite(row[x]) && finite(next[x]))
    while (periods[cursor].b <= a) cursor++
    for (let j = cursor; j < periods.length && periods[j].a < b; j++) {
      const p = periods[j],
        left = Math.max(p.a, a),
        right = Math.min(p.b, b)
      const dt = right - left
      // A straight line's average on a subinterval is its midpoint value.
      const f = (left - a + (right - a)) / (2 * (b - a))
      const average = (key) => (sample ? (1 - f) * row[key] + f * next[key] : row[key])
      p.total += (average(c.target) * scale * dt) / (isEnergy ? b - a : HOUR)
      p.negative ||= y < 0 || z < 0
      p.meterMs += dt
      if (!complete) continue
      p.completeMs += dt
      c.predictors.forEach((key, k) => {
        p.sums[k] += average(key) * dt
      })
    }
  }
  return periods.map((p) => {
    const ms = p.b - p.a
    const validMeter = p.meterMs === ms
    const validX = p.completeMs === ms
    check(finite(p.total) && p.sums.every(finite), 'range')
    return {
      name: p.name,
      start: iso(p.a),
      end: iso(p.b),
      hours: p.hours,
      meterCoverage: p.meterMs / ms,
      jointCoverage: p.completeMs / ms,
      measured: p.meterMs ? p.total : null,
      mw: validMeter ? p.total / p.hours : null,
      x: p.sums.map((v) => (validX ? v / ms : null)),
      negative: p.negative,
      reason: !validMeter ? 'meter' : !validX ? 'driver' : '',
    }
  })
}

function bounds(values, method, k) {
  if (method === 'off') return null
  check(['iqr', 'sd'].includes(method) && finite(k) && k > 0)
  check(values.length >= 2, 'short')
  if (method === 'sd') {
    const m = mean(values)
    const d = Math.sqrt(values.reduce((s, x) => s + (x - m) ** 2, 0) / (values.length - 1))
    return [m - k * d, m + k * d]
  }
  values.sort((a, b) => a - b)
  const quantile = (q) => {
    const t = (values.length - 1) * q,
      lo = Math.floor(t)
    return values[lo] + (values[Math.ceil(t)] - values[lo]) * (t - lo)
  }
  const l = quantile(0.25),
    h = quantile(0.75)
  return [l - k * (h - l), h + k * (h - l)]
}

const outside = (v, limits) => !!limits && finite(v) && (v < limits[0] || v > limits[1])

// Regress mean MW on centred, scaled columns. Sequential orthogonal
// projection gives OLS in column order, or PLS1 in covariance directions.
function regress(data, c) {
  const cols = c.predictors.map((_, i) => data.map((r) => r.x[i]))
  const centers = cols.map(mean)
  const scales = cols.map((x, j) => Math.sqrt(mean(x.map((v) => (v - centers[j]) ** 2))))
  check(
    scales.every((v) => v > 0 && finite(v)),
    'rank',
  )
  const X = cols.map((x, j) => x.map((v) => (v - centers[j]) / scales[j]))
  const yMean = mean(data.map((r) => r.mw))
  const y = data.map((r) => r.mw - yMean)
  const initialNorm = Math.sqrt(dot(y, y) * data.length)
  const basis = cols.map((_, i) => cols.map((_, j) => +(i === j)))
  const beta = cols.map(() => 0)
  const count = c.method === 'ols' ? cols.length : c.components
  check(Number.isInteger(count) && count >= 1 && count <= cols.length, 'components')
  for (let i = 0; i < count; i++) {
    const w = c.method === 'ols' ? cols.map((_, j) => +(i === j)) : X.map((x) => dot(x, y))
    const norm = Math.hypot(...w)
    check(finite(norm) && norm > (c.method === 'pls' ? 1e-13 * initialNorm : 0), 'rank')
    const combine = (vectors) =>
      vectors[0].map((_, k) => vectors.reduce((s, v, j) => s + (w[j] / norm) * v[k], 0))
    const score = combine(X),
      direction = combine(basis)
    const ss = dot(score, score)
    check(ss > 1e-18 * data.length && finite(ss), 'rank')
    const q = dot(score, y) / ss
    for (let j = 0; j < cols.length; j++) {
      beta[j] += direction[j] * q
      const p = dot(X[j], score) / ss
      for (let k = 0; k < data.length; k++) X[j][k] -= p * score[k]
      for (let k = 0; k < cols.length; k++) basis[j][k] -= p * direction[k]
    }
    for (let k = 0; k < y.length; k++) y[k] -= q * score[k]
  }
  const slopes = beta.map((v, j) => v / scales[j])
  const intercept = yMean - dot(slopes, centers)
  const ranges = cols.map((x) =>
    x.reduce(([a, b], v) => [Math.min(a, v), Math.max(b, v)], [Infinity, -Infinity]),
  )
  check([intercept, ...slopes].every(finite), 'range')
  return { intercept, slopes, ranges }
}

export function fitEnergy(periods, c, cutoff) {
  validate(c)
  check(c.predictors.length && ['ols', 'pls'].includes(c.method), 'mapping')
  check(Number.isInteger(cutoff) && cutoff > 0 && cutoff < periods.length, 'short')
  check(!c.exclude || (c.rule !== 'off' && c.reason?.trim()), 'reason')
  const train = periods.slice(0, cutoff)
  const ref = train.map((r) => r.mw).filter(finite)
  const limits = bounds(ref, c.rule, c.multiplier)
  const eligible = train.filter((r) => !r.reason && !(c.exclude && outside(r.mw, limits)))
  check(eligible.length > c.predictors.length + 1, 'short')
  return {
    format: 'PlantMV-Web-Energy/1',
    config: { ...c, predictors: [...c.predictors] },
    start: train[0].start,
    end: train.at(-1).end,
    n: eligible.length,
    refN: ref.length,
    limits,
    ...regress(eligible, c),
  }
}

export function readEnergyModel(json) {
  let m
  try {
    m = JSON.parse(json)
  } catch {
    throw new Error('model')
  }
  check(m?.format === 'PlantMV-Web-Energy/1', 'model')
  const c = m.config
  validate(c)
  const n = c.predictors.length
  const pair = (x) => Array.isArray(x) && x.length === 2 && x.every(finite) && x[0] <= x[1]
  check(
    n &&
      ['ols', 'pls'].includes(c.method) &&
      (c.method === 'ols' || (Number.isInteger(c.components) && c.components > 0 && c.components <= n)) &&
      typeof c.exclude === 'boolean' &&
      typeof c.reason === 'string' &&
      (!c.exclude || (c.rule !== 'off' && c.reason.trim())) &&
      (c.rule === 'off'
        ? m.limits === null
        : ['iqr', 'sd'].includes(c.rule) && finite(c.multiplier) && c.multiplier > 0 && pair(m.limits)) &&
      finite(m.intercept) &&
      Array.isArray(m.slopes) &&
      m.slopes.length === n &&
      m.slopes.every(finite) &&
      Array.isArray(m.ranges) &&
      m.ranges.length === n &&
      m.ranges.every(pair) &&
      Number.isInteger(m.n) &&
      m.n > n + 1 &&
      Number.isInteger(m.refN) &&
      m.refN >= m.n &&
      timestamp(m.end) > timestamp(m.start),
    'model',
  )
  for (const point of [m.start, m.end]) {
    const ms = timestamp(point)
    check(calendar(ms, ms + 1, c)[0].a === ms, 'model')
  }
  return m
}

export function scoreEnergy(periods, m) {
  const end = timestamp(m.end),
    start = timestamp(m.start)
  return periods.map((p) => {
    const flag = outside(p.mw, m.limits)
    const reason = p.reason || (flag && m.config.exclude ? 'flag' : '')
    const extra = p.x.some((v, i) => outside(v, m.ranges[i]))
    const phase = timestamp(p.start) >= end ? 'follow' : timestamp(p.start) < start ? 'prior' : 'train'
    const adjusted = reason ? null : (m.intercept + dot(p.x, m.slopes)) * p.hours
    check(reason || finite(adjusted), 'range')
    const residual = reason ? null : p.measured - adjusted
    const savings = reason || phase !== 'follow' ? null : -residual
    return { ...p, phase, flag, reason, extra, adjusted, residual, savings }
  })
}

function message(code, t) {
  const messages = {
    time: t(
      'Use ISO timestamps with Z or an explicit UTC offset on every row.',
      'Chaque horodatage ISO doit inclure Z ou un décalage UTC explicite.',
    ),
    empty: t(
      'No intervals available. Point samples need two or more readings.',
      'Aucun intervalle disponible. Il faut au moins deux mesures instantanées.',
    ),
    overlap: t(
      'Check duplicate timestamps, reversed boundaries and overlapping intervals.',
      'Vérifiez les horodatages en double, les bornes inversées et les chevauchements.',
    ),
    unit: t(
      'Confirm the source unit and interval type. Point samples require kW or MW.',
      'Confirmez l’unité et le type de mesure. Les mesures instantanées exigent des kW ou des MW.',
    ),
    mapping: t(
      'Select distinct time, meter and predictor columns present in this dataset.',
      'Sélectionnez des colonnes distinctes pour le temps, le compteur et les prédicteurs dans ces données.',
    ),
    short: t(
      'Use more complete training periods than coefficients, with at least one later period. Try hourly periods for shorter datasets.',
      'Utilisez plus de périodes complètes d’entraînement que de coefficients, puis au moins une période ultérieure. Essayez une fréquence horaire pour les séries courtes.',
    ),
    reason: t(
      'Select a screening rule and document the reason for any exclusion.',
      'Choisissez une règle de détection et justifiez toute exclusion.',
    ),
    components: t(
      'Choose between one component and the number of predictors.',
      'Choisissez entre une composante et le nombre de prédicteurs.',
    ),
    rank: t(
      'Check for constant or redundant predictors, or reduce the PLS component count.',
      'Vérifiez les prédicteurs constants ou redondants ou réduisez le nombre de composantes PLS.',
    ),
    size: t(
      'Select a range of at most 100,000 periods.',
      'Choisissez une plage de 100 000 périodes au maximum.',
    ),
    range: t(
      'Values exceed the numerical range. Check the source units.',
      'Les valeurs dépassent les limites numériques. Vérifiez les unités.',
    ),
    model: t(
      'Select an intact PlantMV Web energy JSON file with matching columns.',
      'Sélectionnez un fichier JSON d’énergie PlantMV Web intact avec les mêmes colonnes.',
    ),
    split: t(
      'Choose a first follow-up period after training.',
      'Sélectionnez la première période de suivi après l’entraînement.',
    ),
  }
  return (
    messages[code] ||
    t(
      'Check the settings. Use intervals up to 1,440 minutes.',
      'Vérifiez les paramètres. La durée maximale est de 1 440 minutes.',
    )
  )
}

function summarize(rows) {
  const included = rows.filter((r) => finite(r.residual))
  const n = included.length
  const total = (key) => (n ? included.reduce((s, r) => s + r[key], 0) : null)
  const observed = total('measured'),
    adjusted = total('adjusted')
  const savings = n && included.every((r) => finite(r.savings)) ? total('savings') : null
  const sse = included.reduce((s, r) => s + r.residual ** 2, 0)
  const sst = included.reduce((s, r) => s + (r.measured - observed / n) ** 2, 0)
  return {
    n,
    observed,
    adjusted,
    savings,
    r2: sst > 0 ? 1 - sse / sst : null,
    rmse: n ? Math.sqrt(sse / n) : null,
    bias: n ? total('residual') / n : null,
  }
}

function showResults(ctx, data, m, host) {
  const { esc, t, fmt, line, table, state } = ctx
  const d = (x, n = 2) => (finite(x) ? fmt(x, n) : '—')
  const metric = (title, value, sub) =>
    '<div class="metric"><span>' +
    title +
    '</span><strong>' +
    value +
    '</strong><small>' +
    sub +
    '</small></div>'
  const names = {
    train: t('Training', 'Entraînement'),
    follow: t('Follow-up', 'Suivi'),
    prior: t('Earlier', 'Avant'),
  }
  const observed = t('Measured', 'Mesure'),
    adjusted = t('Adjusted baseline', 'Référence ajustée')
  const savings = t('Savings', 'Économies')
  const follow = data.filter((r) => r.phase === 'follow')
  const a = summarize(follow)
  const per = t('Included periods', 'Périodes incluses')
  const count = data.filter((r) => r.flag).length
  const extra = follow.filter((r) => !r.reason && r.extra).length
  const model = m.config
  const equation = [
    d(m.intercept, 6),
    ...m.slopes.map((v, i) => (v < 0 ? ' − ' : ' + ') + d(Math.abs(v), 6) + ' × ' + esc(model.predictors[i])),
  ].join('')
  const limits = m.limits
    ? '<p class="hint">' +
      t('Training limits on mean power', 'Limites d’entraînement sur la puissance moyenne') +
      ' (' +
      (model.rule === 'sd' ? t('sample SD', 'écart-type de l’échantillon') : 'IQR') +
      ' × ' +
      d(model.multiplier) +
      ', n = ' +
      m.refN +
      ') ' +
      d(m.limits[0], 4) +
      ' – ' +
      d(m.limits[1], 4) +
      ' MW · ' +
      count +
      ' ' +
      (model.exclude
        ? t('flagged. Exclusion reason', 'signalées. Motif d’exclusion') + ' — ' + esc(model.reason)
        : t('flagged for review only', 'signalées pour examen uniquement')) +
      '</p>'
    : ''
  host.innerHTML =
    '<div class="stack"><div class="metrics">' +
    metric(per, a.n + ' / ' + follow.length, names.follow) +
    metric(observed, d(a.observed), 'MWh') +
    metric(adjusted, d(a.adjusted), 'MWh') +
    metric(
      savings,
      d(a.savings),
      a.adjusted > 0 ? 'MWh · ' + d((100 * a.savings) / a.adjusted, 1) + ' %' : 'MWh',
    ) +
    '</div><section class="panel"><div class="row"><h2>' +
    t('Measured and adjusted energy', 'Énergie mesurée et ajustée') +
    ' · MWh</h2>' +
    '<button type="button" data-save>' +
    t('Save fixed model', 'Enregistrer le modèle fixe') +
    ' (.json)</button></div>' +
    (a.n
      ? ''
      : '<p class="warning">' +
        t(
          'No complete follow-up periods. Check coverage and dates.',
          'Aucune période de suivi complète. Vérifiez la couverture et les dates.',
        ) +
        '</p>') +
    (follow.length
      ? '<p class="hint">' +
        names.follow +
        ' · ' +
        esc(follow[0].name) +
        ' – ' +
        esc(follow.at(-1).name) +
        ' · ' +
        esc(model.zone) +
        '</p>'
      : '') +
    '<div data-curve></div><p class="hint">' +
    t(
      'Savings equal the adjusted baseline minus measured energy for included follow-up periods. Negative savings reduce the total. The comparison alone cannot establish the cause of a change.',
      'Les économies correspondent à la référence ajustée moins la mesure des périodes de suivi incluses. Les valeurs négatives réduisent le total. La comparaison seule ne permet pas d’attribuer la cause d’un changement.',
    ) +
    '</p>' +
    (extra
      ? '<p class="warning">' +
        t(
          'Included follow-up periods outside the training predictor ranges',
          'Périodes de suivi incluses hors des plages des prédicteurs d’entraînement',
        ) +
        ' · ' +
        extra +
        '</p>'
      : '') +
    '<details><summary>' +
    t('Monthly totals and cost estimate', 'Totaux mensuels et estimation des coûts') +
    '</summary>' +
    '<div class="controls"><label>' +
    t('Flat rate (CAD/kWh)', 'Tarif fixe (CAD/kWh)') +
    '<input type="number" step="any" min="0" data-rate value="' +
    esc(state.rate ?? '') +
    '"></label></div>' +
    '<div data-month></div></details></section>' +
    '<section class="panel"><h2>' +
    model.method.toUpperCase() +
    (model.method === 'pls' ? ' · ' + model.components + ' ' + t('components', 'composantes') : '') +
    ' · ' +
    t('Mean power model', 'Modèle de puissance moyenne') +
    '</h2><p>MW = ' +
    equation +
    '</p>' +
    '<p class="hint">' +
    names.train +
    ' · [' +
    esc(m.start) +
    ', ' +
    esc(m.end) +
    ') · n = ' +
    m.n +
    '</p>' +
    limits +
    '<div data-quality></div><p class="hint">' +
    t(
      'Adjusted energy equals expected MW times elapsed local hours. Residuals equal measured minus adjusted MWh. RMSE uses all included periods as the divisor. Review these results before using them for verification.',
      'La référence ajustée correspond aux MW prévus multipliés par les heures locales écoulées. Le résidu correspond aux MWh mesurés moins les MWh ajustés. Le calcul de la RMSE divise par le nombre de périodes incluses. Examinez ces résultats avant toute vérification.',
    ) +
    '</p><details><summary>' +
    t('Residuals and predictor ranges', 'Résidus et plages des prédicteurs') +
    '</summary><div data-residual></div><div data-terms></div></details></section></div>'
  host.querySelector('[data-save]').onclick = () =>
    ctx.download('PlantMV-energy.json', JSON.stringify(m, null, 2), 'application/json')
  const labels = data.map((p) => p.name)
  line(
    host.querySelector('[data-curve]'),
    [
      { name: observed, values: data.map((p) => (p.reason ? null : p.measured)), color: '#087e83' },
      { name: adjusted, values: data.map((p) => p.adjusted), color: '#435bc5' },
    ],
    labels,
    { height: 260, yLabel: 'MWh' },
  )
  const residual = host.querySelector('[data-residual]')
  residual.parentNode.ontoggle = () => {
    if (residual.parentNode.open)
      line(residual, [{ name: t('Residual', 'Résidu'), values: data.map((p) => p.residual) }], labels, {
        height: 185,
        yLabel: 'MWh',
      })
  }
  table(
    host.querySelector('[data-terms]'),
    model.predictors.map((x, i) => ({
      [t('Predictor', 'Prédicteur')]: x,
      [t('Slope', 'Pente')]: d(m.slopes[i], 6),
      Min: d(m.ranges[i][0], 4),
      Max: d(m.ranges[i][1], 4),
    })),
  )
  table(
    host.querySelector('[data-quality]'),
    ['train', 'follow'].map((phase) => {
      const b = phase === 'train' ? summarize(data.filter((p) => p.phase === phase)) : a
      return {
        [t('Current dataset', 'Jeu de données actuel')]: names[phase],
        n: b.n,
        'R²': d(b.r2, 3),
        'RMSE (MWh)': d(b.rmse, 3),
        [t('Bias (MWh)', 'Biais (MWh)')]: d(b.bias, 3),
      }
    }),
  )
  const monthly = new Map()
  for (const r of follow) {
    const month = r.name.slice(0, 7)
    if (!monthly.has(month)) monthly.set(month, [])
    monthly.get(month).push(r)
  }
  const rate = host.querySelector('[data-rate]')
  const update = () => {
    state.rate = rate.value
    const price = rate.valueAsNumber
    table(
      host.querySelector('[data-month]'),
      Array.from(monthly, ([month, items]) => {
        const b = summarize(items)
        return {
          [t('Month', 'Mois')]: month,
          [per]: b.n + ' / ' + items.length,
          [observed + ' (MWh)']: d(b.observed),
          [adjusted + ' (MWh)']: d(b.adjusted),
          [savings + ' (MWh)']: d(b.savings),
          CAD: price >= 0 && finite(b.savings) ? d(1000 * b.savings * price) : '—',
        }
      }),
    )
  }
  rate.oninput = update
  update()
}

function showAudit(ctx, data, c, host, model) {
  const { t, table, csv, fmt } = ctx
  const reasons = {
    meter: t('Incomplete meter data', 'Données du compteur incomplètes'),
    driver: t('Missing predictor', 'Prédicteur absent'),
    flag: c.reason,
  }
  const phase = {
    train: t('Training', 'Entraînement'),
    follow: t('Follow-up', 'Suivi'),
    prior: t('Earlier', 'Avant'),
  }
  const records = data.map((r) => ({
    [t('Period', 'Période')]: r.name,
    [t('Sample', 'Échantillon')]: phase[r.phase] || '—',
    [t('Hours', 'Heures')]: r.hours,
    [t('Meter %', 'Compteur %')]: r.meterCoverage * 100,
    [t('Complete %', 'Complet %')]: r.jointCoverage * 100,
    [t('Measured MWh', 'MWh mesurés')]: r.measured,
    [t('Adjusted MWh', 'MWh ajustés')]: r.adjusted ?? null,
    [t('Residual MWh', 'Résidu MWh')]: r.residual ?? null,
    [t('Savings MWh', 'Économies MWh')]: r.savings ?? null,
    [t('Exclusion', 'Exclusion')]: reasons[r.reason] || '',
    [t('Flags', 'Indicateurs')]: [
      r.flag && t('Threshold', 'Seuil'),
      r.extra && t('Extrapolation', 'Extrapolation'),
      r.negative && t('Negative input', 'Entrée négative'),
      r.adjusted < 0 && t('Negative estimate', 'Estimation négative'),
    ]
      .filter(Boolean)
      .join(', '),
    [t('Start UTC', 'Début UTC')]: r.start,
    [t('End UTC', 'Fin UTC')]: r.end,
    [t('Mean power (MW)', 'Puissance moyenne (MW)')]: r.mw,
    [t('Lower limit (MW)', 'Limite inférieure (MW)')]: model?.limits?.[0] ?? null,
    [t('Upper limit (MW)', 'Limite supérieure (MW)')]: model?.limits?.[1] ?? null,
    ...Object.fromEntries(c.predictors.map((key, i) => ['X' + (i + 1) + ' · ' + key, r.x[i]])),
  }))
  const complete = data.filter((p) => p.jointCoverage === 1).length
  host.innerHTML =
    '<section class="panel"><div class="row"><h2>' +
    t('Coverage and results', 'Couverture et résultats') +
    '</h2><button type="button">' +
    t('Export all periods', 'Exporter toutes les périodes') +
    ' (.csv)</button></div>' +
    '<p class="hint">' +
    complete +
    ' / ' +
    data.length +
    ' ' +
    t(
      'periods have full joint coverage. Incomplete measurements show available energy only and are excluded from fitting and totals.',
      'périodes ont une couverture conjointe complète. Les mesures incomplètes indiquent seulement l’énergie disponible et sont exclues du modèle et des totaux.',
    ) +
    (data.length > 150
      ? t(
          ' The table shows the first 150 periods. The CSV includes all periods.',
          ' Le tableau présente les 150 premières périodes. Le fichier CSV comprend toutes les périodes.',
        )
      : '') +
    '</p>' +
    (data.some((r) => r.negative || r.adjusted < 0)
      ? '<p class="warning">' +
        t(
          'Negative meter readings or estimates are retained and marked in the table. Verify the meter direction and operating range.',
          'Les mesures ou estimations négatives sont conservées et signalées dans le tableau. Vérifiez le sens du compteur et la plage de fonctionnement.',
        ) +
        '</p>'
      : '') +
    '<div data-audit></div></section>'
  table(
    host.querySelector('[data-audit]'),
    records
      .slice(0, 150)
      .map((row) =>
        Object.fromEntries(Object.entries(row).map(([k, v]) => [k, finite(v) ? fmt(v, 3) : (v ?? '—')])),
      ),
  )
  host.querySelector('button').onclick = () => csv('PlantMV-energy.csv', records)
}

export function renderEnergy(ctx) {
  const { root, state, columns, numeric, t, esc } = ctx
  const demo =
    ['load', 'power_mw', 'event_onset', 'kwh_t', 'temperature_c'].every((x) => numeric.includes(x)) &&
    ctx.time === 'timestamp'
  let frozen
  if (state.frozen) {
    try {
      frozen = readEnergyModel(JSON.stringify(state.frozen))
    } catch {
      root.innerHTML = '<div class="warning"><p></p><button type="button"></button></div>'
      root.querySelector('p').textContent = message('model', t)
      const clear = root.querySelector('button')
      clear.textContent = t('Return to fitting', 'Revenir à l’ajustement')
      clear.onclick = () => {
        delete state.frozen
        renderEnergy(ctx)
      }
      return
    }
  }
  const c = frozen?.config ||
    state.settings || {
      time: ctx.time || '',
      target: demo ? 'power_mw' : numeric[0] || '',
      predictors: demo ? ['load'] : [],
      zone: 'America/Toronto',
      period: 'day',
      role: 'start',
      end: '',
      minutes: 15,
      unit: demo ? 'MW' : '',
      method: 'ols',
      components: 1,
      rule: 'iqr',
      multiplier: 1.5,
      exclude: false,
      reason: '',
    }
  const blank = [['', t('Select', 'Choisir')]]
  const options = (keys) => keys.map((key) => [key, key])
  const select = (key, label, pairs, value = c[key]) =>
    '<label>' +
    label +
    '<select name="' +
    key +
    '">' +
    pairs
      .map(
        ([v, s]) =>
          '<option value="' + esc(v) + '"' + (value === v ? ' selected' : '') + '>' + esc(s) + '</option>',
      )
      .join('') +
    '</select></label>'
  const number = (key, label, params) =>
    '<label>' +
    label +
    '<input required type="number" name="' +
    key +
    '" ' +
    params +
    ' value="' +
    esc(String(c[key])) +
    '"></label>'
  const timeOptions = blank.concat(options(columns))
  const predictors = Array.from({ length: 4 }, (_, j) =>
    select(
      'x' + j,
      t('Predictor ', 'Prédicteur ') + (j + 1),
      blank.concat(options(numeric)),
      c.predictors[j] || '',
    ),
  )
  const cutLabel = (period) =>
    period === 'day'
      ? t('First follow-up day (local)', 'Premier jour de suivi (local)')
      : t('First follow-up hour (UTC)', 'Première heure de suivi (UTC)')
  const settings = frozen
    ? '<div class="notice"><strong>' +
      t('Fixed model in use', 'Modèle fixe en cours d’utilisation') +
      '</strong><p>' +
      [
        c.target,
        c.unit,
        c.zone,
        c.period === 'day' ? t('Daily', 'Quotidien') : t('Hourly', 'Horaire'),
        c.time,
        c.end || c.minutes + ' min',
        c.role === 'start'
          ? t('Start', 'Début')
          : c.role === 'end'
            ? t('End', 'Fin')
            : t('Point samples', 'Mesures instantanées'),
      ]
        .map(esc)
        .join(' · ') +
      '</p><button type="button" data-clear>' +
      t('Return to fitting', 'Revenir à l’ajustement') +
      '</button></div>'
    : '<form class="stack"><div class="controls">' +
      select('time', t('Time', 'Horodatage'), timeOptions) +
      select('target', t('Meter', 'Compteur'), blank.concat(options(numeric))) +
      select(
        'unit',
        t('Source unit', 'Unité source'),
        blank.concat([
          ['MW', t('MW · power', 'MW · puissance')],
          ['kW', t('kW · power', 'kW · puissance')],
          ['MWh', t('MWh · interval', 'MWh · intervalle')],
          ['kWh', t('kWh · interval', 'kWh · intervalle')],
        ]),
      ) +
      select('role', t('Timestamp role', 'Rôle de l’horodatage'), [
        ['start', t('Interval start', 'Début d’intervalle')],
        ['end', t('Interval end', 'Fin d’intervalle')],
        ['sample', t('Point sample', 'Mesure instantanée')],
      ]) +
      number('minutes', t('Minutes', 'Minutes'), 'min="0.001" max="1440" step="0.001"') +
      select('zone', t('Plant time', 'Heure locale'), options(['America/Toronto', 'UTC'])) +
      select('period', t('Group by', 'Regrouper par'), [
        ['day', t('Day', 'Jour')],
        ['hour', t('Hour', 'Heure')],
      ]) +
      '</div><div class="controls">' +
      predictors[0] +
      select('method', t('Baseline', 'Référence'), [
        ['ols', 'OLS'],
        ['pls', 'PLS'],
      ]) +
      '<label><span data-cut>' +
      cutLabel(c.period) +
      '</span><input ' +
      (c.period === 'day' ? 'type="date"' : 'type="datetime-local" step="3600"') +
      ' name="cut" value="' +
      esc(state.cut || '') +
      '"></label>' +
      '<button type="submit" class="primary">' +
      t('Calculate', 'Calculer') +
      '</button></div>' +
      '<details' +
      (state.expanded ? ' open' : '') +
      '><summary>' +
      t(
        'Additional predictors, interval end and screening',
        'Autres prédicteurs, fin d’intervalle et détection',
      ) +
      '</summary><div class="controls">' +
      predictors.slice(1).join('') +
      number('components', t('PLS components', 'Composantes PLS'), 'min="1" max="4"') +
      select('end', t('Optional end column', 'Colonne de fin facultative'), timeOptions) +
      select('rule', t('Mean MW limits', 'Limites des MW moyens'), [
        ['off', t('None', 'Aucune')],
        ['iqr', t('IQR', 'Écart interquartile')],
        ['sd', t('Sample SD', 'Écart-type de l’échantillon')],
      ]) +
      number('multiplier', t('Multiplier', 'Multiplicateur'), 'min="0.01" step="any"') +
      select(
        'action',
        t('Flagged periods', 'Périodes signalées'),
        [
          ['keep', t('Keep', 'Conserver')],
          ['exclude', t('Exclude', 'Exclure')],
        ],
        c.exclude ? 'exclude' : 'keep',
      ) +
      '<label>' +
      t('Reason for exclusion', 'Motif d’exclusion') +
      '<input name="reason" maxlength="250" value="' +
      esc(c.reason) +
      '"></label></div>' +
      '<p class="hint">' +
      t(
        'Limits use complete meter periods in training before exclusions. Exclusion applies to both samples and can bias the estimated savings.',
        'Les limites utilisent les périodes de mesure complètes de l’entraînement avant les exclusions. L’exclusion vise les deux échantillons et peut biaiser les économies estimées.',
      ) +
      '</p></details><p class="hint">' +
      t(
        'With no date, the first 70% of periods form the training set. Confirm average power or interval energy. Cumulative readings are unsupported. Use explicit UTC offsets. The data importer treats unzoned times in the detected time column as UTC.',
        'Sans date, l’entraînement utilise les périodes initiales (70 %). Confirmez la puissance moyenne ou l’énergie par intervalle. Les relevés cumulatifs sont incompatibles. Précisez les décalages UTC. L’importateur traite les heures sans fuseau de la colonne temporelle détectée comme des heures UTC.',
      ) +
      '</p><details><summary>' +
      t('Interval calculations', 'Calculs par intervalle') +
      '</summary><p class="hint">' +
      t(
        'Minutes defines the interval duration. An explicit end column overrides it for start timestamps. Energy is prorated across boundaries. Predictors are time-weighted means. For point samples, minutes sets the maximum gap for linear interpolation of power and predictors between consecutive readings. Longer gaps remain missing.',
        'La durée est en minutes. Pour un début d’intervalle, la colonne de fin est prioritaire. L’énergie est répartie au prorata de la durée. Les prédicteurs sont des moyennes pondérées par la durée. Pour les mesures instantanées, les minutes définissent l’écart maximal d’interpolation linéaire de la puissance et des prédicteurs entre mesures consécutives. Au-delà, les données restent manquantes.',
      ) +
      '</p></details></form>'
  root.innerHTML =
    '<div class="stack"><section class="panel stack"><div class="row"><h2>' +
    t('Interval settings', 'Paramètres des intervalles') +
    '</h2><button type="button" data-open>' +
    t('Open fixed model', 'Ouvrir un modèle fixe') +
    ' (.json)</button><input type="file" hidden accept=".json" data-file></div>' +
    settings +
    '<div role="alert" hidden class="warning" data-message></div></section>' +
    '<div data-results></div><div data-periods></div></div>'
  const find = (selector) => root.querySelector(selector)
  const warn = (code) => {
    const p = find('[data-message]')
    p.textContent = message(code, t)
    p.hidden = false
  }
  const file = find('[data-file]')
  find('[data-open]').onclick = () => file.click()
  file.onchange = async () => {
    const f = file.files[0]
    if (!f) return
    try {
      check(f.size <= 100000, 'model')
      const m = readEnergyModel(await f.text())
      const config = m.config
      check(
        [config.target, ...config.predictors].every((x) => numeric.includes(x)) &&
          columns.includes(config.time) &&
          (!config.end || columns.includes(config.end)),
        'mapping',
      )
      if (!root.contains(file)) return
      state.frozen = m
      renderEnergy(ctx)
    } catch {
      if (root.contains(file)) warn('model')
    }
    file.value = ''
  }
  if (frozen)
    find('[data-clear]').onclick = () => {
      delete state.frozen
      renderEnergy(ctx)
    }
  else {
    const form = find('form')
    form.elements.period.onchange = () => {
      const daily = form.elements.period.value === 'day'
      const cut = form.elements.cut
      cut.value = ''
      cut.type = daily ? 'date' : 'datetime-local'
      cut.step = daily ? '1' : '3600'
      form.querySelector('[data-cut]').textContent = cutLabel(form.elements.period.value)
    }
    form.oninput = () => {
      find('[data-results]').hidden = true
      find('[data-periods]').hidden = true
      find('[data-message]').hidden = true
    }
    form.onsubmit = (e) => {
      e.preventDefault()
      const entries = Object.fromEntries(new FormData(form))
      const { cut, action, x0, x1, x2, x3, ...next } = entries
      for (const key of ['components', 'minutes', 'multiplier']) next[key] = Number(next[key])
      next.predictors = [x0, x1, x2, x3].filter(Boolean)
      next.exclude = action === 'exclude'
      next.reason = next.reason.trim()
      state.settings = next
      state.cut = cut
      state.expanded = form.querySelector('details').open
      renderEnergy(ctx)
    }
    if (!state.settings && !demo) return
  }
  let data, model
  try {
    check(
      [c.target, ...c.predictors].every((k) => numeric.includes(k)) &&
        columns.includes(c.time) &&
        (!c.end || columns.includes(c.end)),
      'mapping',
    )
    data = aggregateEnergy(ctx.rows, c)
    const split = state.cut
      ? data.findIndex((p) => (c.period === 'day' ? p.name : p.start.slice(0, 16)) === state.cut.slice(0, 16))
      : Math.floor(0.7 * data.length)
    if (!frozen && state.cut) check(split > 0, 'split')
    model = frozen || fitEnergy(data, c, split)
    data = scoreEnergy(data, model)
    showResults(ctx, data, model, find('[data-results]'))
  } catch (e) {
    warn(e.message)
  }
  if (data) showAudit(ctx, data, c, find('[data-periods]'), model)
}
