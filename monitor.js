import { instant, stats } from './data.js'
import { applySensor } from './models.js'

const finite = Number.isFinite
const detectors = ['signal', 'ewma', 'cusum']

// A fixed cutoff is independent of the number of later observations. Neither
// missing values nor absent predictors are dropped from the monitoring timeline.
export function monitor(rows, columns, time, s) {
  if (!['value', 'sensor'].includes(s.mode)) throw Error('source')
  if (s.mode === 'sensor' && !s.sensor) throw Error('sensor')
  const key = s.mode === 'sensor' ? s.sensor.target : s.key
  if (!columns.includes(key)) throw Error('target')
  const pred = s.mode === 'sensor' ? applySensor(s.sensor, rows, columns) : null
  const stamp = rows.map((row, i) => (time ? instant(row[time]) : i))
  const cutoff = time ? instant(s.cutoff) : s.count
  if (!finite(cutoff) || (!time && !Number.isInteger(cutoff))) throw Error('cutoff')
  const order = rows.map((_, i) => i)
  if (time)
    order.sort((a, b) => (finite(stamp[a]) ? stamp[a] : Infinity) - (finite(stamp[b]) ? stamp[b] : Infinity))
  const records = order.map((i) => {
    const measured = finite(rows[i][key]) ? rows[i][key] : null
    const prediction = pred?.[i] ?? null
    const value = !finite(measured)
      ? null
      : !pred
        ? measured
        : finite(prediction)
          ? measured - prediction
          : null
    return {
      label: time ? rows[i][time] : i + 1,
      i,
      measured,
      prediction,
      value,
      phase: !finite(stamp[i]) ? 'unknown' : stamp[i] < cutoff ? 'reference' : 'later',
    }
  })
  const reference = records.filter((r) => r.phase === 'reference')
  const summary = stats(reference.map((r) => r.value))
  const { mean, sd, n } = summary
  if (n < 2 || !records.some((r) => r.phase === 'later')) throw Error('sample')
  const { lambda, L, k, h, gap } = s
  if (
    ![lambda, L, k, h, gap].every(finite) ||
    lambda <= 0 ||
    lambda > 1 ||
    L <= 0 ||
    k < 0 ||
    h <= 0 ||
    gap < 0
  )
    throw Error('limits')
  const auto = s.auto === true
  if (
    !auto &&
    ((s.low !== null && !finite(s.low)) ||
      (s.high !== null && !finite(s.high)) ||
      (s.low !== null && s.high !== null && s.low >= s.high))
  )
    throw Error('limits')
  const drift = sd > 0 && finite(sd)
  const low = auto ? (drift ? mean - 3 * sd : null) : s.low
  const high = auto ? (drift ? mean + 3 * sd : null) : s.high
  const episodes = [],
    active = {}
  function add(detector, side, row, v, stream = detector) {
    if (!side) {
      delete active[stream]
      return
    }
    let e = active[stream]
    if (!e || e.side !== side) {
      e = { detector, side, start: row.label, end: row.label, count: 0, peak: v }
      active[stream] = e
      episodes.push(e)
    }
    e.end = row.label
    e.count++
    e.peak = side === 'high' ? Math.max(e.peak, v) : Math.min(e.peak, v)
  }
  let previous = null,
    age = 0,
    ew = 0,
    plus = 0,
    minus = 0
  function reset() {
    age = ew = plus = minus = 0
    previous = null
    for (const name of Object.keys(active)) delete active[name]
  }
  for (const r of records) {
    const { value: v, phase } = r
    if (phase === 'reference') continue
    if (phase === 'unknown' || !finite(v)) {
      r.signal = r.ewma = r.cusum = 'unknown'
      reset()
      continue
    }
    const now = stamp[r.i]
    r.gap = previous !== null && (now <= previous || (time && gap > 0 && now - previous > gap * 60000))
    if (r.gap) reset()
    previous = now
    r.signal =
      low !== null && v < low
        ? 'low'
        : high !== null && v > high
          ? 'high'
          : low === null && high === null
            ? 'unset'
            : 'normal'
    add('signal', ['low', 'high'].includes(r.signal) ? r.signal : null, r, v)
    if (!drift) {
      r.ewma = r.cusum = 'unset'
      continue
    }
    const z = (v - mean) / sd
    age++
    ew = lambda * z + (1 - lambda) * ew
    // Start-up EWMA variance for a fixed mean and independent unit-variance samples.
    const bound = L * Math.sqrt((lambda / (2 - lambda)) * (1 - (1 - lambda) ** (2 * age)))
    plus = Math.max(0, plus + z - k)
    minus = Math.min(0, minus + z + k)
    Object.assign(r, { z, ew, bound, plus, minus })
    r.ewma = ew > bound ? 'high' : ew < -bound ? 'low' : 'normal'
    r.cusum = plus > h && minus < -h ? 'both' : plus > h ? 'high' : minus < -h ? 'low' : 'normal'
    add('ewma', r.ewma === 'normal' ? null : r.ewma, r, ew)
    add('cusum', plus > h ? 'high' : null, r, plus, 'positive')
    add('cusum', minus < -h ? 'low' : null, r, minus, 'negative')
  }
  return { records, episodes, summary, low, high, key, drift }
}

function defaults(ctx) {
  const { rows, numeric, time, state: s } = ctx
  if (!numeric.includes(s.key)) s.key = numeric.includes('vibration') ? 'vibration' : numeric[0]
  if (!['value', 'sensor'].includes(s.mode)) s.mode = 'value'
  const points = time
    ? rows
        .map((r) => instant(r[time]))
        .filter(finite)
        .sort((a, b) => a - b)
    : []
  // Match the default 20% holdout used by Predictive models on complete data.
  const first = Math.max(2, Math.floor((time ? points.length : rows.length) * 0.8))
  if (time && !finite(instant(s.cutoff)))
    s.cutoff = points.length > first ? new Date(points[first]).toISOString() : ''
  if (!Number.isInteger(s.count)) s.count = first
  const intervals = points
    .slice(1, first)
    .map((v, i) => v - points[i])
    .filter((v) => v > 0)
  const gap = (1.5 * (stats(intervals).median || 0)) / 60000
  if (typeof s.auto !== 'boolean') s.auto = true
  for (const [name, v] of Object.entries({ lambda: 0.2, L: 3, k: 0.5, h: 5, gap, low: null, high: null })) {
    if (!finite(s[name])) s[name] = v
  }
}

export function renderMonitor(ctx) {
  const { root, t, esc, time, numeric, state: s, rows, columns } = ctx
  defaults(ctx)
  root.classList.add('stack')
  const $ = (q) => root.querySelector(q)
  const input = (
    label,
    key,
    min = '',
    max = '',
  ) => `<label>${label}<input name="${key}" type="number" step="any"
    ${min !== '' ? 'min="' + min + '"' : ''} ${max !== '' ? 'max="' + max + '"' : ''} ${['low', 'high'].includes(key) ? '' : 'required'} value="${s[key] ?? ''}"></label>`
  const x = t('Individual measurement', 'Mesure individuelle')
  const residual = t('Prediction residual', 'Résidu de prédiction')
  const date = time && finite(instant(s.cutoff)) ? new Date(instant(s.cutoff)).toISOString().slice(0, -1) : ''
  root.innerHTML = `
   <form class="panel stack">
    <div class="controls">
      <label>${t('Indicator', 'Indicateur')}<select name="mode">
        <option value="value">${x}</option><option value="sensor" ${s.mode === 'sensor' ? 'selected' : ''}>${residual}</option>
      </select></label>
      <label data-raw>${t('Measurement', 'Mesure')}<select name="key">${numeric
        .map((v, i) => `<option value="${i}" ${v === s.key ? 'selected' : ''}>${esc(v)}</option>`)
        .join('')}</select></label>
      ${
        time
          ? `<label>${t('Monitor from (UTC)', 'Suivre à partir du (UTC)')}<input type="datetime-local" required name="cutoff" step="any" value="${date}"></label>
        ${input(t('Maximum gap (min)', 'Écart maximal (min)'), 'gap', 0)}`
          : input(t('Reference rows', 'Lignes de référence'), 'count', 2, rows.length - 1)
      }
    </div>
    <div data-saved>
      <label>${t('PlantMV soft sensor (.json)', 'Capteur logiciel PlantMV (.json)')}<input type="file" accept=".json,application/json" name="sensor"></label>
      <p class="hint" data-identity></p>
      <p class="hint">${t(
        'Use a saved sensor from Predictive models. The residual is measured minus predicted. Verify that training predates monitoring. The project will include the sensor parameters.',
        'Utilisez un capteur enregistré dans Modèles prédictifs. Le résidu est la mesure moins la prédiction. Vérifiez que l’apprentissage précède le suivi. Le projet inclura les paramètres du capteur.',
      )}</p>
    </div>
    <div class="controls">
      <label>${t('Measurement or residual limits', 'Seuils de mesure ou de résidu')}<select name="auto">
        <option value="yes">${t('Reference mean ± 3 SD', 'Moyenne de référence ± 3 écarts-types')}</option>
        <option value="no" ${!s.auto ? 'selected' : ''}>${t('Manual limits', 'Seuils manuels')}</option>
      </select></label>
      ${input(t('Lower limit', 'Seuil inférieur'), 'low')}${input(t('Upper limit', 'Seuil supérieur'), 'high')}
    </div>
    <details>
      <summary>${t('EWMA and CUSUM parameters', 'Paramètres EWMA et CUSUM')}</summary>
      <div class="controls">
        ${input('EWMA λ', 'lambda', 0, 1)}${input('EWMA L', 'L', 0)}
        ${input('CUSUM k', 'k', 0)}${input('CUSUM h', 'h', 0)}
      </div>
      <p class="hint">${t(
        'EWMA weights the current standardized value by λ. The start-up limits use L standard deviations. Two-sided tabular CUSUM accumulates deviations beyond k and signals above h or below −h.',
        'La moyenne EWMA donne le poids λ à la valeur standardisée courante. Ses limites de démarrage utilisent L écarts-types. Le CUSUM bilatéral cumule les écarts au-delà de k et signale les valeurs au-dessus de h ou sous −h.',
      )}</p>
    </details>
    <div class="row"><button class="primary" type="submit">${t('Apply monitoring', 'Appliquer le suivi')}</button>
      <span class="hint">${t(
        'Leave an unused manual limit blank. Earlier rows define the reference. Changing filters recalculates it.',
        'Laissez vide tout seuil manuel inutilisé. Les lignes antérieures définissent la référence. Un changement de filtre la recalcule.',
      )}</span></div>
   </form>
   <div data-output class="stack" aria-live="polite"></div>`
  const form = $('form'),
    f = form.elements,
    out = $('[data-output]')
  function visibility() {
    const use = f.mode.value === 'sensor'
    $('[data-saved]').hidden = !use
    $('[data-raw]').hidden = use
    f.low.disabled = f.high.disabled = f.auto.value === 'yes'
    $('[data-identity]').textContent =
      s.sensor && Array.isArray(s.sensor.predictors)
        ? String(s.sensor.target) + ' ← ' + s.sensor.predictors.join(', ')
        : ''
  }
  function error(e) {
    const msg = {
      cutoff: t(
        'Select a valid start date or reference length.',
        'Choisissez une date de début ou une longueur de référence valide.',
      ),
      sample: t(
        'Keep two valid reference values and at least one later row.',
        'Conservez deux valeurs de référence valides et au moins une ligne ultérieure.',
      ),
      target: t(
        'The sensor target must be present for residual monitoring.',
        'La cible du capteur doit être présente pour suivre le résidu.',
      ),
      missing: t('Some sensor predictors are absent.', 'Certains prédicteurs du capteur sont absents.'),
      limits: t(
        'Check the lower and upper limits. λ, L and h must be positive.',
        'Vérifiez les seuils inférieur et supérieur. λ, L et h doivent être positifs.',
      ),
    }
    out.innerHTML =
      '<div class="warning">' +
      (Object.hasOwn(msg, e.message)
        ? msg[e.message]
        : t(
            'Choose a valid individual PlantMV OLS, Ridge, PLS or MLP sensor file.',
            'Choisissez un fichier de capteur PlantMV individuel valide de type OLS, Ridge, PLS ou MLP.',
          )) +
      '</div>'
  }
  function draw() {
    let result
    try {
      result = monitor(rows, columns, time, s)
    } catch (e) {
      error(e)
      return
    }
    renderResults(ctx, out, result)
  }
  form.onchange = () => {
    visibility()
    out.innerHTML =
      '<p class="notice">' +
      t('Apply the changes to update monitoring.', 'Appliquez les modifications pour actualiser le suivi.') +
      '</p>'
  }
  form.onsubmit = async (e) => {
    e.preventDefault()
    const next = { ...s, key: numeric[+f.key.value], mode: f.mode.value, auto: f.auto.value === 'yes' }
    if (time) next.cutoff = f.cutoff.value + 'Z'
    for (const name of ['count', 'gap', 'lambda', 'L', 'k', 'h', 'low', 'high']) {
      if (f[name]) next[name] = f[name].value === '' ? null : +f[name].value
    }
    if (next.mode === 'sensor' && f.sensor.files[0]) {
      try {
        const model = JSON.parse(await f.sensor.files[0].text())
        applySensor(model, [], columns)
        const fields = [
          'schema_version',
          'target',
          'kind',
          'predictors',
          'x_center',
          'x_scale',
          'y_center',
          'y_scale',
          ...(model.kind === 'mlp'
            ? ['hidden_weights', 'hidden_bias', 'output_weights', 'output_bias']
            : ['intercept', 'coefficients']),
        ]
        next.sensor = Object.fromEntries(fields.map((name) => [name, model[name]]))
      } catch (err) {
        error(err)
        return
      }
    }
    Object.assign(s, next)
    visibility()
    draw()
  }
  visibility()
  draw()
}

function renderResults(ctx, out, result) {
  const { t, fmt, esc, line, table, csv, time, state: s } = ctx
  const { records, episodes, summary, low, high, key, drift } = result
  const $ = (selector) => out.querySelector(selector)
  const text = {
    reference: t('Reference', 'Référence'),
    later: t('Monitoring', 'Suivi'),
    unknown: t('Indeterminate', 'Indéterminé'),
    normal: t('Within limits', 'Dans les limites'),
    low: t('Low', 'Bas'),
    high: t('High', 'Haut'),
    unset: t('No limit', 'Sans seuil'),
    both: t('Both limits', 'Deux seuils'),
    signal: s.mode === 'sensor' ? t('Residual', 'Résidu') : key,
    ewma: 'EWMA',
    cusum: 'CUSUM',
  }
  const lower = t('Lower limit', 'Seuil inférieur'),
    upper = t('Upper limit', 'Seuil supérieur')
  const later = records.filter((r) => r.phase !== 'reference')
  const valid = later.filter((r) => r.signal !== 'unknown')
  const bad = valid.filter((r) => ['high', 'low'].includes(r.signal)).length
  const displayedMean = Math.abs(summary.mean) < 1e-12 * summary.sd ? 0 : summary.mean
  const metric = (name, v, desc) =>
    `<div class="metric"><span>${name}</span><strong>${v}</strong><small>${desc}</small></div>`
  const tip =
    t(
      'Drift charts use standardized values and reset at missing values.',
      'Les courbes de dérive utilisent des valeurs standardisées et redémarrent après une valeur manquante.',
    ) +
    (time
      ? ' ' +
        t(
          'Duplicate times and gaps beyond the selected duration also reset the charts. Zero disables the gap check.',
          'Les heures en double et les écarts supérieurs à la durée choisie relancent aussi le calcul. Zéro désactive la vérification de durée.',
        )
      : ' ' +
        t(
          'The worksheet order defines consecutive rows.',
          'L’ordre de la feuille définit les lignes consécutives.',
        ))
  out.innerHTML = `
    <div class="metrics">
      ${metric(t('Reference mean', 'Moyenne de référence'), fmt(displayedMean, 3), t('Valid values', 'Valeurs valides') + ' · ' + fmt(summary.n, 0))}
      ${metric(t('Reference SD', 'Écart-type de référence'), fmt(summary.sd, 3), t('Missing', 'Manquantes') + ' · ' + summary.missing)}
      ${metric(t('Limit violations', 'Dépassements'), low === null && high === null ? '—' : fmt(bad, 0), text.unknown + ' · ' + (later.length - valid.length))}
      ${metric(t('Episodes', 'Épisodes'), fmt(episodes.length, 0), t('Across all indicators', 'Tous les indicateurs'))}
    </div>
    <section class="panel stack">
      <div class="row"><h2>${esc(key)}${s.mode === 'sensor' ? ' · ' + text.signal : ''}</h2>
        <button data-export>${t('All observations', 'Toutes les observations')} ↓ CSV</button></div>
      <p class="hint">${text.later} · ${esc(later[0].label)} &nbsp; ${lower} · ${fmt(low, 4)} &nbsp; ${upper} · ${fmt(high, 4)}</p>
      <div data-signal></div>
    </section>
    ${
      drift
        ? `<div class="grid2">
      <section class="panel"><h2>${t('Exponentially weighted mean', 'Moyenne exponentiellement pondérée')}</h2><div data-ewma></div></section>
      <section class="panel"><h2>${t('Two-sided cumulative sum', 'Somme cumulative bilatérale')}</h2><div data-cusum></div></section>
    </div><p class="hint">${tip}</p>`
        : `<p class="warning">${t(
            'Reference variation is insufficient for automatic limits and drift charts. Set manual limits to check readings.',
            'La variation de référence est insuffisante pour les seuils automatiques et les courbes de dérive. Utilisez des seuils manuels pour vérifier les mesures.',
          )}</p>`
    }
    <section class="panel stack">
      <div class="row"><h2>${t('Consecutive exceedances', 'Dépassements consécutifs')}</h2>
        <button data-episodes ${episodes.length ? '' : 'disabled'}>${t('Episodes', 'Épisodes')} ↓ CSV</button></div>
      <p class="hint">${t(
        'Each episode follows one indicator and direction. Peak values use the units of the corresponding chart. Alarms are exploratory. Verify sampling and serial dependence before operational use.',
        'Chaque épisode suit un indicateur et une direction. Les valeurs extrêmes utilisent les unités du graphique associé. Les alarmes sont exploratoires. Vérifiez l’échantillonnage et la dépendance sérielle avant tout usage opérationnel.',
      )}</p>
      <div data-episode-table></div>
    </section>
    <section class="panel stack">
      <div class="row"><h2>${t('Monitoring observations', 'Observations du suivi')}</h2>
        <label>${t('Show', 'Afficher')}<select data-filter>
          <option value="all">${t('All monitored rows', 'Toutes les lignes du suivi')}</option>
          <option value="violations">${t('Any exceedance', 'Tout dépassement')}</option>
          <option value="missing">${text.unknown}</option>
        </select></label>
      </div><div data-observations></div>
    </section>`
  const trace = later.flatMap((r) => (r.gap ? [{ label: '—' }, r] : [r]))
  const limits = (a, b) => [
    ...(a === null ? [] : [{ name: lower, values: trace.map(() => a), color: '#ce7619' }]),
    ...(b === null ? [] : [{ name: upper, values: trace.map(() => b), color: '#be5481' }]),
  ]
  const labels = trace.map((r) => r.label)
  const aligned = { rows: trace.map((r) => ctx.rows[r.i]) }
  line(
    $('[data-signal]'),
    [{ name: text.signal, values: trace.map((r) => r.value) }, ...limits(low, high)],
    labels,
    aligned,
  )
  if (drift) {
    line(
      $('[data-ewma]'),
      [
        { name: 'EWMA', values: trace.map((r) => r.ew) },
        { name: lower, values: trace.map((r) => (finite(r.bound) ? -r.bound : null)), color: '#ce7619' },
        { name: upper, values: trace.map((r) => r.bound), color: '#be5481' },
      ],
      labels,
      aligned,
    )
    line(
      $('[data-cusum]'),
      [
        { name: 'C+', values: trace.map((r) => r.plus) },
        { name: 'C−', values: trace.map((r) => r.minus) },
        ...limits(-s.h, s.h),
      ],
      labels,
      aligned,
    )
  }
  const episodeRows = episodes.map((e) => ({
    [t('Indicator', 'Indicateur')]: text[e.detector],
    Direction: text[e.side],
    [t('First', 'Début')]: e.start,
    [t('Last', 'Fin')]: e.end,
    [t('Observations', 'Observations')]: e.count,
    [t('Extreme', 'Extrême')]: e.peak,
  }))
  table($('[data-episode-table]'), episodeRows, 30)
  $('[data-episodes]').onclick = () => csv('plantmv-episodes.csv', episodeRows)
  const record = (r) => ({
    Observation: r.label,
    [t('Phase', 'Phase')]: text[r.phase],
    Variable: key,
    [t('Measured', 'Mesure')]: r.measured,
    ...(s.mode === 'sensor' ? { [t('Prediction', 'Prédiction')]: r.prediction, [text.signal]: r.value } : {}),
    [lower]: low,
    [upper]: high,
    [t('Limit check', 'Vérification')]: text[r.signal] ?? null,
    Z: r.z,
    EWMA: r.ew,
    'EWMA ±': r.bound,
    [t('EWMA status', 'État EWMA')]: text[r.ewma] ?? null,
    'C+': r.plus,
    'C−': r.minus,
    'CUSUM ±': s.h,
    [t('CUSUM status', 'État CUSUM')]: text[r.cusum] ?? null,
    [t('Time gap or duplicate', 'Écart ou doublon')]: r.gap ? 1 : 0,
  })
  $('[data-export]').onclick = () => csv('plantmv-monitor.csv', records.map(record))
  const show = () => {
    const choice = $('[data-filter]').value
    const selected =
      choice === 'missing'
        ? later.filter((r) => r.signal === 'unknown')
        : choice === 'violations'
          ? later.filter((r) => detectors.some((d) => ['high', 'low', 'both'].includes(r[d])))
          : later
    table($('[data-observations]'), selected.map(record), 75)
  }
  $('[data-filter]').onchange = show
  show()
}
