// Campaign-level comparisons, prospective alarm scoring and chronological forecasts.
// All calculations operate on the current selection without changing the input rows.
const sum = (x) => x.reduce((a, b) => a + b, 0)
const mean = (x) => sum(x) / x.length
const sq = (n) => n * n
const variance = (x) => {
  const m = mean(x)
  return x.reduce((s, v) => s + sq(v - m), 0) / (x.length - 1)
}
const ratio = (a, b) => (b ? a / b : null)
const finite = Number.isFinite
const key = (value) => String(value ?? '').trim()
const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i))
const unique = (x) => [...new Set(x)]
const quantile = (x, p) => {
  const sorted = x.slice().sort((a, b) => a - b)
  const i = p * (sorted.length - 1)
  return sorted[Math.floor(i)] + (i % 1) * (sorted[Math.ceil(i)] - sorted[Math.floor(i)])
}
function check(ok, en, fr) {
  if (!ok) throw Object.assign(new Error(en), { fr })
}
function requireColumns(rows, names) {
  check(
    rows.length &&
      names.every((n) => n && Object.hasOwn(rows[0], n)) &&
      unique(names).length === names.length,
    'Select distinct columns for each role and check the data selection.',
    'Choisissez des colonnes distinctes pour chaque rôle et vérifiez la sélection de données.',
  )
}

// Lanczos log gamma, continued fraction for the regularized incomplete beta,
// and upper incomplete gamma for chi-squared and normal tail probabilities.
function logGamma(z) {
  const c = [
    676.5203681218851, -1259.1392167224028, 771.3234287776531, -176.6150291621406, 12.5073432786869,
    -0.13857109526572, 9.984369578019572e-6, 1.5056327351493116e-7,
  ]
  const a = c.reduce((s, v, i) => s + v / (z + i), 0.9999999999998099)
  const x = z + 6.5
  return 0.9189385332046727 + (z - 0.5) * Math.log(x) - x + Math.log(a)
}
const safe = (x) => (Math.abs(x) < 1e-290 ? 1e-290 : x)
const probability = (p) => Math.max(0, Math.min(1, p))
function beta(x, a, b) {
  if (x <= 0 || x >= 1) return probability(x)
  if (x > (a + 1) / (a + b + 2)) return 1 - beta(1 - x, b, a)
  const scale = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log1p(-x))
  let c = 1,
    d = 1 / safe(1 - ((a + b) * x) / (a + 1)),
    f = d
  for (let m = 1; m < 500; m++) {
    const z = a + 2 * m
    let r = 1
    for (const v of [(m * (b - m) * x) / ((z - 1) * z), (-(a + m) * (a + b + m) * x) / (z * (z + 1))]) {
      c = safe(1 + v / c)
      d = 1 / safe(1 + v * d)
      r *= c * d
    }
    f *= r
    if (Math.abs(r - 1) < 2e-14) break
  }
  return probability((scale * f) / a)
}
function chiTail(stat, df) {
  if (stat <= 0) return 1
  if (stat === Infinity) return 0
  const a = df / 2,
    x = stat / 2,
    scale = Math.exp(a * Math.log(x) - x - logGamma(a))
  if (x < a + 1) {
    let term = 1 / a,
      total = term
    for (let i = 1; i < 2000; i++) {
      term *= x / (a + i)
      total += term
      if (term < 1e-14 * total) break
    }
    return probability(1 - scale * total)
  }
  let b = x + 1 - a,
    c = 1e290,
    d = 1 / b,
    total = d
  for (let i = 1; i < 1000; i++) {
    b += 2
    c = safe(b + (i * (a - i)) / c)
    d = 1 / safe(b + i * (a - i) * d)
    total *= c * d
    if (Math.abs(c * d - 1) < 1e-14) break
  }
  return probability(scale * total)
}
export const tTail = (t, df) => beta(df / (df + sq(t)), df / 2, 0.5)
export function interval(delta, se, df) {
  if (!(se > 0) || !(df > 0) || !finite(df) || !finite(se)) return { delta, low: null, high: null, p: null }
  let lo = 0,
    hi = 13 // t(0.975, 1) < 13 and every df here is >= 1.
  for (let i = 0; i < 48; i++) {
    const m = (lo + hi) / 2
    if (tTail(m, df) > 0.05) lo = m
    else hi = m
  }
  return { delta, low: delta - se * hi, high: delta + se * hi, p: tTail(delta / se, df) }
}
function holm(effects, name = 'p', result = 'holm') {
  let previous = 0
  const sorted = effects.slice().sort((a, b) => (a[name] ?? 1) - (b[name] ?? 1))
  sorted.forEach((e, i) => {
    e[result] =
      e[name] == null ? null : (previous = Math.min(1, Math.max(previous, (sorted.length - i) * e[name])))
  })
}

// Shared symmetric system for the small study designs, Newton steps and ridge fits.
// Return null for rank failure. Callers decide whether to withhold a single effect or stop.
const zeros = (n) => Array(n).fill(0)
const matrix = (n) => seq(n, () => zeros(n))
const dot = (x, y) => x.reduce((s, v, i) => s + v * y[i], 0)
function outer(a, x, w = 1) {
  for (let i = 0; i < x.length; i++) {
    for (let j = 0; j <= i; j++) a[i][j] += x[i] * x[j] * w
  }
}
function cholesky(a) {
  const n = a.length,
    L = matrix(n)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let v = a[i][j]
      for (let k = 0; k < j; k++) v -= L[i][k] * L[j][k]
      if (i === j && !(v > 1e-12 * a[i][i])) return null
      L[i][j] = i === j ? Math.sqrt(v) : v / L[j][j]
    }
  }
  return (rhs) => {
    const x = rhs.slice()
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < i; j++) x[i] -= L[i][j] * x[j]
      x[i] /= L[i][i]
    }
    for (let i = n - 1; i >= 0; i--) {
      for (let j = i + 1; j < n; j++) x[i] -= L[j][i] * x[j]
      x[i] /= L[i][i]
    }
    return x
  }
}

function ranks(x) {
  const order = seq(x.length, (i) => i).sort((a, b) => x[a] - x[b])
  const values = zeros(x.length)
  let ties = 0
  for (let i = 0; i < order.length;) {
    let j = i + 1
    while (j < order.length && x[order[i]] === x[order[j]]) j++
    ties += (j - i) ** 3 - (j - i)
    for (let k = i; k < j; k++) values[order[k]] = (i + j + 1) / 2
    i = j
  }
  return { values, ties }
}
// Small-sample null distributions use subset counts. Doubling signed ranks
// preserves half-unit midranks without floating point comparisons.
function exactRanks(values, diff, size) {
  const paired = size == null
  const ranks = paired ? values.map((v) => 2 * v) : values
  const center = paired ? sum(values) : (size * (values.length + 1)) / 2
  const stop = Math.floor(center - Math.abs(diff) * (paired ? 2 : 1))
  const counts = seq((size ?? 0) + 1, () => zeros(stop + 1))
  counts[0][0] = 1
  for (const v of ranks) {
    for (let k = size ?? 0; k >= (paired ? 0 : 1); k--) {
      const source = counts[paired ? k : k - 1]
      for (let j = stop; j >= v; j--) counts[k][j] += source[j - v]
    }
  }
  let total = paired ? 2 ** values.length : 1
  if (!paired) for (let i = 1; i <= size; i++) total = (total * (values.length - i + 1)) / i
  return probability((2 * sum(counts.at(-1))) / total)
}
function rankP(a, b, paired) {
  let diff, v
  if (paired) {
    const d = b.map((y, i) => y - a[i]).filter((v) => v !== 0)
    const { values, ties } = ranks(d.map(Math.abs))
    diff = dot(values, d.map(Math.sign)) / 2
    if (d.length && (a.length <= 13 || (!ties && d.length === a.length && a.length <= 50))) {
      return { p: exactRanks(values, diff), exact: true }
    }
    v = dot(values, values) / 4
  } else {
    const n = a.length + b.length
    const { values, ties } = ranks(a.concat(b))
    diff = sum(values.slice(0, a.length)) - (a.length * (n + 1)) / 2
    const small = Math.min(a.length, b.length)
    if (!ties && small <= 8 && n <= 200) return { p: exactRanks(values, diff, small), exact: true }
    v = ((a.length * b.length) / 12) * (n + 1 - ties / n / (n - 1))
  }
  const distance = Math.max(0, Math.abs(diff) - (paired ? 0 : 0.5))
  return { p: v > 0 ? chiTail(sq(distance) / v, 1) : null, exact: false }
}
function omnibus(groups, paired, rank) {
  const k = groups.length,
    sizes = groups.map((x) => x.length),
    n = sizes[0],
    total = sum(sizes)
  if (rank) {
    let stat, correction
    if (paired) {
      const blocks = seq(n, (i) => ranks(groups.map((g) => g[i])))
      const sums = seq(k, (i) => sum(blocks.map((b) => b.values[i])))
      correction = 1 - sum(blocks.map((b) => b.ties)) / (n * k * (k * k - 1))
      stat = (12 * sum(sums.map((s) => sq(s - (n * (k + 1)) / 2)))) / (n * k * (k + 1))
    } else {
      const { values, ties } = ranks(groups.flat())
      correction = 1 - ties / (total ** 3 - total)
      let i = 0
      stat =
        (12 *
          sum(
            sizes.map((size) => {
              const group = values.slice(i, i + size)
              i += size
              return size * sq(mean(group) - (total + 1) / 2)
            }),
          )) /
        (total * (total + 1))
    }
    if (correction <= 0) return null
    return { stat: stat / correction, df1: k - 1, p: chiTail(stat / correction, k - 1) }
  }
  let stat,
    df1 = k - 1,
    df2
  const m = groups.map(mean)
  if (paired) {
    const center = seq(n, (i) => mean(groups.map((x) => x[i])))
    const effects = m.map((v) => v - mean(m))
    const residuals = groups.map((g, i) => g.map((y, j) => y - center[j] - effects[i]))
    const gram = residuals.map((x) => residuals.map((y) => dot(x, y)))
    const trace = sum(gram.map((g, i) => g[i]))
    if (!(trace > Number.EPSILON * n * dot(effects, effects))) return null
    df1 = sq(trace) / sum(gram.flat().map(sq)) // Greenhouse-Geisser
    df2 = (n - 1) * df1
    stat = (n * (n - 1) * dot(effects, effects)) / trace
  } else {
    const w = groups.map((g) => g.length / variance(g))
    if (!w.every(finite)) return null
    const center = dot(w, m) / sum(w)
    const v = sum(w.map((x, i) => sq(1 - x / sum(w)) / (sizes[i] - 1))) / (k * k - 1)
    stat =
      dot(
        w,
        m.map((y) => sq(y - center)),
      ) /
      (df1 * (1 + 2 * (k - 2) * v))
    df2 = 1 / (3 * v)
  }
  return { stat, df1, df2, p: beta(df2 / (df2 + df1 * stat), df2 / 2, df1 / 2) }
}

function gradeComparison(cells, s) {
  const coverage = [],
    effects = []
  const groups = new Map()
  for (const c of cells) {
    if (!groups.has(c.grade)) groups.set(c.grade, [])
    groups.get(c.grade).push(c)
  }
  for (const [grade, part] of groups) {
    const arms = s.levels.map((a) => part.filter((c) => c.arm === a))
    const info = { grade, reference: arms[0].length, treatment: arms[1].length, status: 'few' }
    coverage.push(info)
    if (arms.some((a) => a.length < 2)) continue
    info.raw = mean(arms[1].map((c) => c.y)) - mean(arms[0].map((c) => c.y))
    let common = part,
      target = null
    if (s.load) {
      const min = (a) => a.reduce((m, c) => Math.min(m, c.x), Infinity)
      const max = (a) => a.reduce((m, c) => Math.max(m, c.x), -Infinity)
      info.min = Math.max(...arms.map(min))
      info.max = Math.min(...arms.map(max))
      if (info.max <= info.min) {
        info.status = 'disjoint'
        continue
      }
      target = (info.min + info.max) / 2
      const kept = arms.map((a) => a.filter((c) => c.x >= info.min && c.x <= info.max))
      common = kept.flat()
      if (kept.some((a) => a.length < 2)) continue
      if (kept.some((a) => target < min(a) || target > max(a))) {
        info.status = 'outside'
        continue
      }
    }
    info.used = common.length
    const X = common.map((c) => {
      const b = Number(c.arm === s.levels[1]),
        row = [1, b]
      if (s.load) row.push(c.x - target)
      if (s.load && s.slopes) row.push(b * (c.x - target))
      return row
    })
    const y = common.map((c) => c.y),
      p = X[0].length,
      df = y.length - p
    const gram = matrix(p)
    X.forEach((x) => outer(gram, x))
    const solve = cholesky(gram)
    if (!solve || df <= 0) {
      info.status = 'rank'
      continue
    }
    const coef = solve(
      seq(p, (j) =>
        dot(
          X.map((x) => x[j]),
          y,
        ),
      ),
    )
    const residuals = X.map((x, i) => y[i] - dot(x, coef))
    const weights = X.map(solve)
    const leverage = X.map((x, i) => dot(x, weights[i]))
    if (leverage.some((h) => h > 1 - 1e-9)) {
      info.status = 'leverage'
      continue
    }
    if (dot(residuals, residuals) <= 1e-24 * Math.max(1, dot(y, y))) {
      info.status = 'flat'
      continue
    }
    const hc3 = (j) => Math.sqrt(sum(weights.map((w, i) => sq((w[j] * residuals[i]) / (1 - leverage[i])))))
    const se = hc3(1)
    if (!(se > 0)) {
      info.status = 'flat'
      continue
    }
    const effect = { grade, target, se, ...interval(coef[1], se, df) }
    if (s.load) {
      effect.slopeA = coef[2]
      effect.slopeB = coef[2] + (coef[3] ?? 0)
      if (s.slopes) effect.slopeP = hc3(3) ? tTail(coef[3] / hc3(3), df) : null
    }
    effects.push(effect)
    info.status = 'estimated'
  }
  holm(effects)
  if (s.load && s.slopes) holm(effects, 'slopeP', 'slopeHolm')
  let interaction = null
  if (effects.length > 1 && (!s.slopes || unique(effects.map((e) => e.target)).length === 1)) {
    const w = effects.map((e) => 1 / sq(e.se)),
      delta = effects.map((e) => e.delta)
    const center = dot(w, delta) / sum(w),
      df = effects.length - 1
    const stat = dot(
      w,
      delta.map((y) => sq(y - center)),
    )
    interaction = { stat, df, p: chiTail(stat, df) }
  }
  return { effects, coverage, interaction }
}

export function compareCampaigns(rows, settings) {
  const s = { ...settings, levels: settings.levels.map(key) }
  const paired = s.design === 'paired',
    adjusted = s.design === 'adjusted'
  const grade = adjusted && s.grade,
    load = adjusted && s.load
  const denominator = s.aggregation === 'ratio' && s.denominator
  requireColumns(rows, [
    s.campaign,
    s.condition,
    s.outcome,
    ...(adjusted ? [grade] : []),
    ...(load ? [load] : []),
    ...(s.aggregation === 'ratio' ? [denominator] : []),
  ])
  check(
    s.levels.length >= 2 &&
      s.levels.length <= (adjusted ? 2 : 12) &&
      unique(s.levels).length === s.levels.length &&
      s.levels.every(Boolean),
    'Select distinct conditions, up to 12 or exactly two for adjustment.',
    'Sélectionnez des conditions distinctes, au plus 12 ou exactement deux pour l’ajustement.',
  )
  const units = new Map()
  let included = 0,
    removed = 0,
    incomplete = 0
  const cells = []
  for (const row of rows) {
    const arm = key(row[s.condition])
    if (!s.levels.includes(arm)) continue
    const id = key(row[s.campaign])
    check(id, 'A selected campaign ID is missing.', 'Il manque un identifiant de campagne.')
    if (!units.has(id)) units.set(id, new Map())
    const block = units.get(id)
    check(
      paired || !block.size || block.has(arm),
      'A campaign spans conditions. Choose a paired design.',
      'Une campagne comprend plusieurs conditions. Choisissez un plan apparié.',
    )
    check(
      s.aggregation !== 'one' || !block.has(arm),
      'More than one row per campaign and condition.',
      'Plusieurs lignes par campagne et condition.',
    )
    const c = block.get(arm) ?? { id, arm, n: 0, y: 0, w: 0, valid: true }
    block.set(arm, c)
    included++
    c.n++
    const y = row[s.outcome],
      w = denominator ? row[denominator] : 1
    check(!finite(w) || w > 0, 'All denominators must be positive.', 'Chaque dénominateur doit être positif.')
    if (finite(y) && finite(w)) {
      c.y += y
      c.w += w
    } else c.valid = false
    if (grade) {
      const g = key(row[grade])
      check(
        !g || !c.grade || g === c.grade,
        'Grade changes within a campaign.',
        'Le grade varie dans une campagne.',
      )
      if (g) c.grade = g
      else c.valid = false
    }
    if (load) {
      const x = row[load]
      check(
        !finite(x) || !finite(c.x) || x === c.x,
        'Initial load changes within a campaign.',
        'La charge initiale varie dans une campagne.',
      )
      if (finite(x)) c.x = x
      else c.valid = false
    }
  }
  for (const block of units.values()) {
    const valid = []
    for (const c of block.values()) {
      if (c.valid && finite(c.y) && finite(c.w)) {
        c.y /= c.w
        check(finite(c.y), 'Non-finite ratio. Check units.', 'Rapport non fini. Vérifiez les unités.')
        valid.push(c)
      } else removed += c.n
    }
    if (paired && valid.length !== s.levels.length) incomplete++
    else cells.push(...valid)
  }
  check(cells.length, 'No complete campaigns.', 'Aucune campagne complète.')
  const report = { cells, included, removed, incomplete }
  if (adjusted) return { ...report, ...gradeComparison(cells, s) }
  const groups = s.levels.map((a) => cells.filter((c) => c.arm === a).map((c) => c.y))
  check(
    groups.every((g) => g.length >= 2),
    'At least two complete units per condition are required.',
    'Il faut au moins deux unités complètes par condition.',
  )
  const summary = groups.map((g, i) => ({
    condition: s.levels[i],
    n: g.length,
    mean: mean(g),
    median: quantile(g, 0.5),
    sd: Math.sqrt(variance(g)),
  }))
  const effects = []
  for (let i = 0; i < groups.length; i++) {
    for (let j = i + 1; j < groups.length; j++) {
      const a = groups[i],
        b = groups[j],
        u = variance(a) / a.length,
        v = variance(b) / b.length
      const se = Math.sqrt(paired ? variance(b.map((y, k) => y - a[k])) / a.length : u + v)
      const df = paired ? a.length - 1 : sq(u + v) / (sq(u) / (a.length - 1) + sq(v) / (b.length - 1))
      const result = interval(mean(b) - mean(a), se, df)
      if (s.rank) Object.assign(result, rankP(a, b, paired))
      effects.push({ reference: s.levels[i], treatment: s.levels[j], ...result })
    }
  }
  holm(effects)
  const overall = groups.length > 2 ? omnibus(groups, paired, s.rank) : null
  return { ...report, summary, effects, overall }
}

// UTC clocks with missing timestamps never shorten a forecast horizon.
function utc(value) {
  const stamp = key(value).replace(' ', 'T')
  if (!/^\d{4}-\d\d-\d\d(?:T\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?)?$/i.test(stamp)) return NaN
  return Date.parse(stamp.length > 10 && !/(Z|[+-]\d\d:?\d\d)$/i.test(stamp) ? stamp + 'Z' : stamp)
}
const iso = (time) => new Date(time).toISOString()
const integer = (n, max) => Number.isInteger(n) && n >= 1 && n <= max
function timeline(rows, s) {
  check(
    integer(s.minutes, 1440),
    'Use a sampling interval of 1–1440 minutes.',
    'Utilisez un intervalle de 1 à 1440 minutes.',
  )
  const data = rows
    .map((row) => ({ row, time: utc(row[s.clock]), id: s.campaign ? key(row[s.campaign]) : '-' }))
    .sort((a, b) => a.time - b.time)
  let segment = 0
  for (let i = 0; i < data.length; i++) {
    const p = data[i],
      prev = data[i - 1],
      dt = i ? p.time - prev.time : null
    check(
      finite(p.time) && p.id && dt !== 0,
      'Use unique ISO timestamps and complete campaign IDs.',
      'Utilisez des dates ISO uniques et des identifiants de campagne complets.',
    )
    check(
      !i || prev.id !== p.id || dt >= s.minutes * 60000,
      'The sampling interval exceeds the time between readings.',
      'L’intervalle déclaré dépasse le temps entre les mesures.',
    )
    if (!i || prev.id !== p.id || dt !== s.minutes * 60000) segment++
    p.segment = segment
  }
  return data
}
function flag(v) {
  if (v == null || key(v) === '') return null
  check(
    ['0', '1'].includes(key(v)),
    'Use 0, 1 or a blank for each event and alarm.',
    'Utilisez 0, 1 ou une case vide pour chaque événement et alarme.',
  )
  return Number(v)
}
function eventRows(rows, s, predictors = null) {
  requireColumns(rows, [s.clock, s.campaign, s.event, ...(predictors ?? [s.alarm])])
  check(integer(s.horizon, 10080), 'Use a horizon of 1–10080 steps.', 'Utilisez un horizon de 1 à 10080 pas.')
  return timeline(rows, s).map((p) => ({
    ...p,
    event: flag(p.row[s.event]),
    alarm: predictors ? null : flag(p.row[s.alarm]),
  }))
}
function* segments(data, needAlarm) {
  let start = 0
  while (start < data.length) {
    const known = (i) => data[i].event != null && (!needAlarm || data[i].alarm != null)
    let end = start
    while (end < data.length && data[end].segment === data[start].segment && known(end)) end++
    if (end > start) yield [start, end]
    start = end === start ? start + 1 : end
  }
}
function episodes(data, s) {
  const alarms = [],
    events = [],
    h = s.horizon
  let windows = 0,
    hits = 0,
    missed = 0,
    repeats = 0,
    falseAlarms = 0
  for (const [start, end] of segments(data, true)) {
    const matched = new Map()
    windows += Math.max(0, end - start - h)
    let next = start
    for (let i = start; i < end; i++) {
      const point = data[i]
      if (point.event) {
        const lead = matched.get(i) ?? null
        const status = i < start + h ? 'censored' : lead ? 'hit' : 'missed'
        if (status === 'missed') missed++
        events.push({ id: point.id, time: iso(point.time), status, lead })
      }
      if (!point.alarm || (i > start && data[i - 1].alarm)) continue
      // Monotone pointer to the next strictly future onset.
      next = Math.max(next, i + 1)
      while (next < end && !data[next].event) next++
      let status = 'censored',
        lead = null
      if (next < end && next <= i + h) {
        if (next >= start + h) {
          if (matched.has(next)) {
            status = 'repeat'
            repeats++
          } else {
            status = 'hit'
            lead = (next - i) * s.minutes
            matched.set(next, lead)
            hits++
          }
        }
      } else if (i + h < end) {
        status = 'false'
        falseAlarms++
      }
      alarms.push({ id: point.id, time: iso(point.time), status, lead })
    }
  }
  const hours = (windows * s.minutes) / 60
  const leads = alarms.filter((a) => a.lead != null).map((a) => a.lead)
  return {
    windows,
    hours,
    hits,
    missed,
    repeats,
    falseAlarms,
    events,
    alarms,
    precision: ratio(hits, hits + falseAlarms + repeats),
    recall: ratio(hits, hits + missed),
    falsePerHour: ratio(falseAlarms, hours),
    medianLead: hits ? quantile(leads, 0.5) : null,
    unknown: data.filter((p) => p.event == null || p.alarm == null).length,
    censoredAlarms: alarms.length - hits - falseAlarms - repeats,
    censoredEvents: data.filter((p) => p.event === 1).length - hits - missed,
  }
}
export function evaluateAlarms(rows, s) {
  const report = episodes(eventRows(rows, s), s)
  check(
    report.windows,
    'No complete windows. Check cadence and horizon.',
    'Aucune fenêtre complète. Vérifiez la cadence et l’horizon.',
  )
  return report
}

function scoreWindows(truth, prob, threshold) {
  let tp = 0,
    fp = 0,
    tn = 0,
    fn = 0,
    brier = 0
  for (let i = 0; i < truth.length; i++) {
    if (prob[i] >= threshold) truth[i] ? tp++ : fp++
    else truth[i] ? fn++ : tn++
    brier += sq(truth[i] - prob[i])
  }
  const n = tp + fn,
    u = dot(ranks(prob).values, truth) - (n * (n + 1)) / 2
  return {
    tp,
    fp,
    tn,
    fn,
    precision: ratio(tp, tp + fp),
    recall: ratio(tp, n),
    specificity: ratio(tn, tn + fp),
    brier: brier / truth.length,
    auc: ratio(u, n * (tn + fp)),
  }
}
const sigmoid = (z) => 1 / (1 + Math.exp(-z))
function fitLogistic(train, columns) {
  const p = columns.length + 1
  const means = columns.map((c) => mean(train.map((x) => x.row[c])))
  const sd = columns.map((c, j) => Math.sqrt(mean(train.map((x) => sq(x.row[c] - means[j])))))
  const scale = (row) => [1, ...columns.map((c, j) => (row[c] - means[j]) / sd[j])]
  const x = train.map((v) => scale(v.row))
  const gram = matrix(p)
  x.forEach((row) => outer(gram, row))
  check(
    sd.every((v) => v > 0) && cholesky(gram),
    'Remove constant or redundant predictors.',
    'Retirez les prédicteurs constants ou redondants.',
  )
  // Penalized negative log-likelihood, C = 1. The intercept remains unpenalized.
  const loss = (b) =>
    x.reduce(
      (s, v, i) => {
        const z = dot(v, b)
        return s + Math.max(z, 0) - train[i].label * z + Math.log1p(Math.exp(-Math.abs(z)))
      },
      sum(b.slice(1).map(sq)) / 2,
    )
  let b = zeros(p),
    converged = false
  for (let k = 0; k < 80; k++) {
    const H = matrix(p),
      g = b.slice()
    g[0] = 0
    for (let j = 1; j < p; j++) H[j][j] = 1
    x.forEach((v, i) => {
      const pr = sigmoid(dot(v, b))
      outer(H, v, pr * (1 - pr))
      for (let j = 0; j < p; j++) g[j] += v[j] * (pr - train[i].label)
    })
    const solve = cholesky(H)
    if (!solve) break
    const step = solve(g),
      before = loss(b)
    let factor = 1
    const candidate = () => b.map((v, j) => v - factor * step[j])
    while (factor > 1e-6 && loss(candidate()) > before) factor /= 2
    b = candidate()
    if (dot(step, step) < 1e-14) {
      converged = true
      break
    }
  }
  check(converged, 'Logistic fit did not converge.', 'La régression logistique n’a pas convergé.')
  const slopes = columns.map((c, j) => b[j + 1] / sd[j])
  const coefficients = columns.map((name, j) => ({
    name,
    mean: means[j],
    sd: sd[j],
    slope: slopes[j],
    odds: finite(Math.exp(slopes[j])) ? Math.exp(slopes[j]) : null,
  }))
  return { coefficients, intercept: b[0] - dot(slopes, means), predict: (row) => sigmoid(dot(b, scale(row))) }
}

export function predictEvents(rows, s) {
  const cols = s.predictors
  check(
    cols.length && cols.length <= 20 && s.threshold > 0 && s.threshold < 1,
    'Choose 1–20 predictors and a threshold between 0 and 1.',
    'Choisissez de 1 à 20 prédicteurs et un seuil entre 0 et 1.',
  )
  const data = eventRows(rows, s, cols)
  const split = data.findIndex((p) => p.id === key(s.cutoff))
  const train = data.slice(0, split),
    test = data.slice(split)
  const earlier = new Set(train.map((p) => p.id))
  check(
    split > 0 && !test.some((p) => earlier.has(p.id)),
    'Choose a validation start after training that keeps campaigns intact.',
    'Choisissez un début de validation après l’apprentissage sans séparer les campagnes.',
  )
  for (const p of data) p.complete = cols.every((c) => finite(p.row[c]))
  for (const [a, b] of segments(data, false)) {
    let count = 0
    for (let i = b - 1; i >= a; i--) {
      if (i + s.horizon < b) {
        data[i].label = Number(count > 0)
        count -= data[i + s.horizon].event
      }
      count += data[i].event
    }
  }
  const eligible = (p) => p.complete && p.label != null
  const fit = train.filter(eligible),
    valid = test.filter(eligible),
    rate = mean(fit.map((p) => p.label))
  check(
    fit.length > cols.length + 1 && rate > 0 && rate < 1 && valid.length,
    'Training needs both classes and more complete windows than coefficients. Check validation coverage.',
    'L’apprentissage exige les deux classes et plus de fenêtres complètes que de coefficients. Vérifiez la validation.',
  )
  const { coefficients, intercept, predict } = fitLogistic(fit, cols)
  for (const p of test)
    if (p.complete) {
      p.prob = predict(p.row)
      p.alarm = Number(p.prob >= s.threshold)
    }
  const outcomes = valid.map((p) => p.label)
  const model = scoreWindows(
    outcomes,
    valid.map((p) => p.prob),
    s.threshold,
  )
  const baseline = scoreWindows(
    outcomes,
    valid.map(() => rate),
    s.threshold,
  )
  const coverage = [train, test].map((part) => {
    const good = part.filter(eligible)
    return {
      campaigns: new Set(part.map((p) => p.id)).size,
      events: part.filter((p) => p.event === 1).length,
      unknown: part.filter((p) => p.label == null).length,
      missing: part.filter((p) => p.label != null && !p.complete).length,
      windows: good.length,
      rate: mean(good.map((p) => p.label)),
    }
  })
  const bins = [0, 0.1, 0.2, 0.5, 0.8, 1]
  const calibration = bins
    .slice(1)
    .map((hi, i) => {
      const part = valid.filter((p) => (i === 0 || p.prob > bins[i]) && p.prob <= hi)
      return {
        range: bins[i] * 100 + '–' + hi * 100 + '%',
        n: part.length,
        mean: part.length ? mean(part.map((p) => p.prob)) : null,
        observed: part.length ? mean(part.map((p) => p.label)) : null,
      }
    })
    .filter((b) => b.n)
  const points = valid.map((p) => ({
    id: p.id,
    time: iso(p.time),
    probability: p.prob,
    label: p.label,
    alarm: p.alarm,
  }))
  return {
    model,
    baseline,
    coverage,
    coefficients,
    intercept,
    calibration,
    points,
    alarms: episodes(test, s),
  }
}

// One direct fit per horizon, sharing a training-only standardized design.
// Evaluate at rolling origins. Keep fitting labels strictly before validation.
function ridge(values, origins, horizons, lags, alpha, extra, delay) {
  if (!lags) return null
  const p = extra ? 2 * lags : lags
  const at = (i, j) => (j < lags ? values[i - j] : extra[i - delay - (j - lags)])
  const mu = zeros(p),
    sd = zeros(p),
    means = zeros(horizons.length)
  for (const i of origins) {
    for (let j = 0; j < p; j++) mu[j] += at(i, j) / origins.length
    horizons.forEach((h, k) => {
      means[k] += values[i + h] / origins.length
    })
  }
  for (const i of origins) {
    for (let j = 0; j < p; j++) sd[j] += sq(at(i, j) - mu[j])
  }
  for (let j = 0; j < p; j++) sd[j] = Math.sqrt(sd[j] / origins.length) || 1
  const x = zeros(p),
    gram = matrix(p),
    rhs = horizons.map(() => zeros(p))
  for (const i of origins) {
    for (let j = 0; j < p; j++) x[j] = (at(i, j) - mu[j]) / sd[j]
    outer(gram, x)
    horizons.forEach((h, k) => {
      const y = values[i + h] - means[k]
      for (let j = 0; j < p; j++) rhs[k][j] += y * x[j]
    })
  }
  for (let j = 0; j < p; j++) gram[j][j] += alpha
  const solve = cholesky(gram)
  check(solve, 'Increase the ridge penalty.', 'Augmentez la pénalité ridge.')
  return rhs.map((v, k) => {
    const weights = solve(v).map((b, j) => b / sd[j])
    return {
      horizon: horizons[k],
      intercept: means[k] - dot(weights, mu),
      weights: weights.slice(0, lags),
      extraWeights: weights.slice(lags),
    }
  })
}
export function forecast(rows, s) {
  const hs = unique(s.horizons).sort((a, b) => a - b)
  const { lags, season, alpha } = s
  const aux = lags && s.aux
  const delay = aux ? (s.delay ?? 0) : 0
  requireColumns(rows, [s.clock, s.target, ...(s.campaign ? [s.campaign] : []), ...(aux ? [aux] : [])])
  check(
    delay === 0 || integer(delay, 10080),
    'Use a publication delay of 0–10080 steps.',
    'Utilisez un délai de publication de 0 à 10080 pas.',
  )
  check(
    hs.length &&
      hs.length <= 12 &&
      hs.every((h) => integer(h, 10080)) &&
      (lags === 0 || (integer(lags, 128) && finite(alpha) && alpha > 0)) &&
      (season === 0 || integer(season, 10080)) &&
      s.trainPct >= 10 &&
      s.trainPct <= 95,
    'Use 1–12 horizons (1–10080 steps), 0–128 lags, a positive penalty, a 0–10080 step cycle and 10–95% training.',
    'Utilisez de 1 à 12 horizons (1 à 10080 pas), de 0 à 128 retards, une pénalité positive, un cycle de 0 à 10080 pas et de 10 à 95 % d’apprentissage.',
  )
  const data = timeline(rows, s),
    y = data.map((p) => p.row[s.target])
  const extra = aux ? data.map((p) => p.row[aux]) : null
  const n = data.length,
    split = Math.floor((n * s.trainPct) / 100),
    last = n - 1
  const context = Math.max(1, lags, season),
    longest = hs.at(-1)
  const eligible = [],
    errors = []
  let run = 0,
    extraRun = 0
  const ready = () => run >= context && (!extra || extraRun >= lags)
  for (let i = 0; i < n; i++) {
    if (!i || data[i].segment !== data[i - 1].segment) run = extraRun = 0
    run = finite(y[i]) ? run + 1 : 0
    // At origin i, even a later refit must use only the published history.
    if (extra)
      extraRun =
        i >= delay && data[i].segment === data[i - delay].segment && finite(extra[i - delay])
          ? extraRun + 1
          : 0
    const lag = season || 1
    if (
      i >= lag &&
      i < split &&
      data[i - lag].segment === data[i].segment &&
      finite(y[i]) &&
      finite(y[i - lag])
    ) {
      errors.push(Math.abs(y[i] - y[i - lag]))
    }
    if (
      ready() &&
      i + longest < n &&
      data[i].segment === data[i + longest].segment &&
      hs.every((h) => finite(y[i + h]))
    )
      eligible.push(i)
  }
  const train = eligible.filter((i) => i + longest < split)
  const test = eligible.filter((i) => i >= split - 1)
  check(
    train.length && test.length,
    'Too few complete windows. Check the sampling interval, cycle, history, horizons and split.',
    'Trop peu de fenêtres complètes. Vérifiez l’intervalle, le cycle, l’historique, les horizons et la coupure.',
  )
  const scale = errors.length ? mean(errors) : null
  const fit = ridge(y, train, hs, lags, alpha, extra, delay)
  function point(i, k, model) {
    const h = hs[k]
    const result = {
      origin: iso(data[i].time),
      horizon: h,
      time: iso(data[i].time + h * s.minutes * 60000),
      actual: y[i + h] ?? null,
      persistence: y[i],
    }
    if (season) result.seasonal = y[i + 1 + ((h - 1) % season) - season]
    if (model) {
      const ar = model[k].weights.reduce((v, w, j) => v + w * y[i - j], model[k].intercept)
      result.ridge = model[k].extraWeights.reduce((v, w, j) => v + w * extra[i - delay - j], ar)
    }
    return result
  }
  const methods = ['persistence', ...(season ? ['seasonal'] : []), ...(lags ? ['ridge'] : [])]
  const metrics = [],
    points = []
  hs.forEach((h, k) => {
    const values = test.map((i) => point(i, k, fit))
    for (const method of methods) {
      const residuals = values.map((v) => v.actual - v[method]),
        abs = residuals.map(Math.abs)
      const mae = mean(abs)
      metrics.push({
        horizon: h,
        method,
        n: values.length,
        mae,
        p95: quantile(abs, 0.95),
        rmse: Math.sqrt(mean(residuals.map(sq))),
        bias: mean(residuals),
        mase: ratio(mae, scale),
      })
    }
    for (const p of values) points.push(p)
  })
  // Refitting on the full history is exclusively for the unobserved future.
  const refit = ready() ? ridge(y, eligible, hs, lags, alpha, extra, delay) : null
  const future = ready() ? hs.map((h, k) => point(last, k, refit)) : []
  return {
    cutoff: iso(data[split].time),
    train: train.length,
    test: test.length,
    scale,
    methods,
    metrics,
    points,
    future,
    fit,
    refit,
  }
}

// The three worksheets share the same read-only result tables and export controls.
// Always escape column names, campaign labels and restored settings before display.
function worksheet(ctx, refresh, file) {
  const { root, state: s, t, esc, fmt, table } = ctx
  const fields = [],
    controls = []
  const f = (v, digits = 3) => (v == null ? '—' : finite(v) ? fmt(v, digits) : String(v))
  function select(id, title, options, initial) {
    const pairs = options.map((v) => (Array.isArray(v) ? v : [v, v]))
    const valid = (v) => pairs.some(([k]) => k === v)
    if (!valid(s[id])) s[id] = valid(initial) ? initial : (pairs[0]?.[0] ?? '')
    fields.push(id)
    controls.push(
      '<label>' +
        esc(title) +
        '<select name="' +
        id +
        '">' +
        pairs
          .map(
            ([v, name]) =>
              '<option value="' +
              esc(v) +
              '"' +
              (s[id] === v ? ' selected' : '') +
              '>' +
              esc(name) +
              '</option>',
          )
          .join('') +
        '</select></label>',
    )
  }
  function input(id, title, initial, limits = '') {
    s[id] ??= initial
    fields.push(id)
    controls.push(
      '<label>' +
        esc(title) +
        '<input name="' +
        id +
        '" value="' +
        esc(String(s[id])) +
        '" ' +
        (typeof initial === 'number' ? 'type="number" ' + limits : 'type="text"') +
        '></label>',
    )
  }
  function toggle(id, title, initial = false) {
    s[id] ??= initial
    fields.push(id)
    controls.push(
      '<label><input type="checkbox" name="' +
        id +
        '"' +
        (s[id] ? ' checked' : '') +
        '> ' +
        esc(title) +
        '</label>',
    )
  }
  function start(title, hint) {
    root.innerHTML =
      '<div class="stack"><section class="panel stack"><div class="row"><h2>' +
      esc(title) +
      '</h2><button data-report hidden>' +
      t('Save report', 'Enregistrer le rapport') +
      ' · JSON</button></div>' +
      '<div class="controls">' +
      controls.join('') +
      '</div><div class="hint">' +
      esc(hint) +
      '</div></section></div>'
    root.querySelectorAll('[name]').forEach((el) => {
      el.onchange = () => {
        if (!fields.includes(el.name)) return
        s[el.name] = el.type === 'checkbox' ? el.checked : el.type === 'number' ? el.valueAsNumber : el.value
        refresh(ctx)
      }
    })
  }
  function save(result) {
    const btn = root.querySelector('[data-report]')
    btn.hidden = false
    btn.onclick = () => {
      const settings = Object.fromEntries(fields.map((id) => [id, s[id]]))
      ctx.download(
        'PlantMV-' + file + '.json',
        JSON.stringify({ schema: 1, settings, result }, null, 2),
        'application/json',
      )
    }
  }
  function add(html) {
    root.firstElementChild.insertAdjacentHTML('beforeend', html)
    return root.firstElementChild.lastElementChild
  }
  function metrics(values) {
    add(
      '<div class="metrics">' +
        values
          .map(
            ([title, value, caption]) =>
              '<div class="metric"><span>' +
              esc(title) +
              '</span><strong>' +
              esc(String(value)) +
              '</strong><small>' +
              esc(caption ?? '') +
              '</small></div>',
          )
          .join('') +
        '</div>',
    )
  }
  function note(msg, warn = false) {
    add('<div class="' + (warn ? 'warning" role="alert' : 'notice') + '">' + esc(msg) + '</div>')
  }
  function error(e) {
    if (!e.fr) throw e
    note(t(e.message, e.fr), true)
  }
  function panel(title) {
    return add('<section class="panel stack"><h2>' + esc(title) + '</h2><div></div></section>')
      .lastElementChild
  }
  function grid(name, title, data, columns, hint = '') {
    if (!data?.length) return
    const host = add(
      '<section class="panel stack"><div class="row"><h2>' +
        esc(title) +
        '</h2><button>CSV</button></div><div></div>' +
        (hint ? '<div class="hint">' + esc(hint) + '</div>' : '') +
        '</section>',
    )
    const convert = (r, format) =>
      Object.fromEntries(
        Object.entries(columns).map(([k, name]) => {
          const v = r[k]
          const value = !format
            ? v
            : !finite(v)
              ? (v ?? '—')
              : Number.isInteger(v)
                ? v
                : Math.abs(v) < 1e-4
                  ? v.toExponential(3)
                  : f(v, 4)
          return [name, value]
        }),
      )
    host.querySelector('button').onclick = () =>
      ctx.csv(
        'PlantMV-' + name + '.csv',
        data.map((r) => convert(r, false)),
      )
    table(
      host.children[1],
      data.slice(0, 150).map((r) => convert(r, true)),
    )
    if (data.length > 150)
      host.insertAdjacentHTML(
        'beforeend',
        '<div class="hint">' +
          t(
            'Showing the first 150 rows. CSV includes all rows.',
            'Les 150 premières lignes sont affichées. Le fichier CSV contient toutes les lignes.',
          ) +
          '</div>',
      )
  }
  const none = ['', t('None', 'Aucun')]
  const clock = () => {
    select('clock', t('UTC timestamp', 'Horodatage UTC'), ctx.columns, ctx.time)
    input('minutes', t('Interval (min)', 'Intervalle (min)'), 15, 'min="1" max="1440"')
  }
  return { select, input, toggle, start, save, metrics, note, error, panel, grid, f, none, clock }
}

// Forest plot with a shared scale, a zero reference and textual equivalents
// for every marker. Percentage coordinates keep intervals aligned on phones.
function effectPlot(ctx, host, effects) {
  const { esc, fmt, t } = ctx
  const lo = Math.min(0, ...effects.map((e) => e.low)),
    hi = Math.max(0, ...effects.map((e) => e.high))
  if (hi === lo) return
  const pos = (x) => 3 + (94 * (x - lo)) / (hi - lo) + '%'
  const mark = pos(0)
  host.innerHTML =
    effects
      .map((e) => {
        const label = e.grade == null ? e.treatment + ' − ' + e.reference : 'Grade ' + e.grade
        const summary = fmt(e.delta, 3) + '  [' + fmt(e.low, 3) + ' … ' + fmt(e.high, 3) + ']'
        return (
          '<div class="row" style="justify-content:space-between"><strong>' +
          esc(label) +
          '</strong><span>' +
          esc(summary) +
          '</span></div><svg aria-hidden="true" width="100%" height="30">' +
          '<line x1="0" x2="100%" y1="15" y2="15" stroke="#e6ebf0"/>' +
          '<line x1="' +
          mark +
          '" x2="' +
          mark +
          '" y1="0" y2="30" stroke="#5365ce" stroke-dasharray="3 2"/>' +
          '<line x1="' +
          pos(e.low) +
          '" x2="' +
          pos(e.high) +
          '" y1="15" y2="15" stroke="#00867d" stroke-width="3"/>' +
          '<circle cx="' +
          pos(e.delta) +
          '" cy="15" r="5" fill="#00867d" stroke="white"/></svg>'
        )
      })
      .join('') +
    '<div class="hint">' +
    t(
      'The dashed line marks zero difference. Each point shows the mean contrast and each bar its individual 95% interval.',
      'Le trait pointillé indique un écart nul. Chaque point montre le contraste moyen et chaque barre son intervalle individuel à 95 %.',
    ) +
    '</div>'
}

export function renderTrials(ctx) {
  const { t, rows, columns, numeric, state: s } = ctx
  const { select, toggle, start, save, metrics, note, error, grid, f, none, panel } = worksheet(
    ctx,
    renderTrials,
    'trials',
  )
  const condition = t('Condition', 'Condition'),
    outcome = t('Outcome', 'Résultat')
  const reference = t('Reference', 'Référence'),
    treatment = t('Comparison', 'Comparaison')
  select('design', t('Design', 'Plan'), [
    ['independent', t('Independent campaigns', 'Campagnes indépendantes')],
    ['paired', t('Paired or repeated', 'Apparié ou répété')],
    ['adjusted', t('Adjust by grade and load', 'Ajuster par grade et charge')],
  ])
  const paired = s.design === 'paired',
    adjusted = s.design === 'adjusted'
  const prefer = (name, skip = []) =>
    columns.includes(name) ? name : columns.find((c) => c !== ctx.time && !skip.includes(c))
  select('campaign', paired ? t('Block ID', 'Bloc') : t('Campaign', 'Campagne'), columns, prefer('campaign'))
  select('condition', condition, columns, prefer('configuration', [s.campaign]))
  select(
    'outcome',
    outcome,
    numeric,
    numeric.includes('kwh_t') ? 'kwh_t' : numeric.find((c) => c !== s.campaign && c !== s.condition),
  )
  select('aggregation', t('Aggregation', 'Agrégation'), [
    ['mean', t('Mean', 'Moyenne')],
    ['one', t('One row', 'Une ligne')],
    ['ratio', t('Ratio of sums', 'Rapport des sommes')],
  ])
  if (s.aggregation === 'ratio') select('denominator', t('Denominator', 'Dénominateur'), numeric, 'tonnes')
  const arms = unique(rows.map((r) => key(r[s.condition])).filter(Boolean)).sort(
    new Intl.Collator('en', { numeric: true }).compare,
  )
  select('reference', reference, arms, arms[0])
  select('treatment', treatment, arms, arms[1])
  if (adjusted) {
    select('grade', 'Grade', columns, 'grade')
    select('load', t('Initial load', 'Charge initiale'), [none, ...numeric], 'load')
    if (s.load) toggle('slopes', t('Separate slopes', 'Pentes distinctes'))
  } else {
    if (arms.length > 2) toggle('all', t('Include other conditions', 'Inclure les autres conditions'))
    toggle('rank', t('Rank tests', 'Tests de rangs'))
  }
  start(
    t('Campaign comparison', 'Comparaison des campagnes'),
    t(
      'The contrast subtracts the reference from the comparison. Each campaign has equal weight. A missing reading removes its entire campaign and condition.',
      'Le contraste soustrait la référence de la comparaison. Chaque campagne a le même poids. Une mesure manquante écarte toute la cellule campagne et condition.',
    ),
  )
  const levels = [s.reference, s.treatment]
  if (!adjusted && s.all) levels.push(...arms.filter((a) => !levels.includes(a)))
  let r
  try {
    r = compareCampaigns(rows, { ...s, levels })
  } catch (e) {
    return error(e)
  }
  const primary = r.effects[0]
  const difference = t('Mean difference', 'Écart moyen'),
    ci = t('95% CI', 'IC à 95 %')
  const intervals = { delta: difference, low: ci + ' −', high: ci + ' +', p: 'p', holm: 'p Holm' }
  if (primary && !adjusted) {
    metrics([
      [difference, f(primary.delta), s.treatment + ' − ' + s.reference + ' · ' + s.outcome],
      [ci, f(primary.low, 2) + ' … ' + f(primary.high, 2), t('Individual interval', 'Intervalle individuel')],
      [
        'p',
        primary.p == null ? '—' : primary.p < 1e-4 ? '< 0.0001' : f(primary.p, 4),
        s.rank
          ? paired
            ? 'Wilcoxon'
            : 'Mann–Whitney'
          : paired
            ? t('Paired t', 't apparié')
            : t('Welch t', 't de Welch'),
      ],
      [
        t('Analysed units', 'Unités analysées'),
        paired ? r.cells.length / levels.length : r.cells.length,
        s.campaign,
      ],
    ])
  }
  const counts =
    r.included +
    ' ' +
    t('selected rows', 'lignes retenues') +
    ' · ' +
    r.removed +
    ' ' +
    t('rows in incomplete cells', 'lignes de cellules incomplètes') +
    (paired ? ' · ' + r.incomplete + ' ' + t('incomplete blocks', 'blocs incomplets') : '')
  const estimated = r.effects.filter((e) => finite(e.low) && finite(e.high))
  if (estimated.length > 1 && estimated.length <= 20) {
    effectPlot(ctx, panel(t('Mean contrasts', 'Contrastes moyens') + ' · ' + s.outcome), estimated)
  }
  if (!adjusted) {
    grid(
      'conditions',
      t('Conditions', 'Conditions'),
      r.summary,
      {
        condition,
        n: t('Units', 'Unités'),
        mean: t('Mean', 'Moyenne'),
        median: t('Median', 'Médiane'),
        sd: t('Standard deviation', 'Écart-type'),
      },
      counts,
    )
    if (levels.length > 2) {
      const method = s.rank
        ? paired
          ? 'Friedman'
          : 'Kruskal–Wallis'
        : paired
          ? 'ANOVA · Greenhouse–Geisser'
          : t('Welch ANOVA', 'ANOVA de Welch')
      if (r.overall)
        grid('overall', method, [r.overall], {
          stat: s.rank ? 'χ²' : 'F',
          df1: t('df', 'ddl'),
          ...(s.rank ? {} : { df2: t('Residual df', 'ddl résiduels') }),
          p: 'p',
        })
      else
        note(
          t(
            'The overall test is undefined. Check group variances.',
            'Le test global est indéfini. Vérifiez les variances des groupes.',
          ),
          true,
        )
    }
    const effects = s.rank
      ? r.effects.map((e) => ({
          ...e,
          exact: e.exact ? t('Exact', 'Exact') : t('Normal approximation', 'Approximation normale'),
        }))
      : r.effects
    grid(
      'contrasts',
      t('Contrasts', 'Contrastes'),
      effects,
      {
        reference,
        treatment,
        ...intervals,
        ...(s.rank ? { exact: t('Rank p-value method', 'Méthode de calcul de p') } : {}),
      },
      s.rank
        ? t(
            'Rank tests use exact counts for small samples where supported, otherwise a tie-corrected normal approximation. Intervals refer to means.',
            'Les tests de rangs utilisent un calcul exact pour les petits échantillons admissibles, sinon une approximation normale corrigée pour les ex æquo. Les intervalles portent sur les moyennes.',
          )
        : t(
            'Two-sided tests with Holm correction. Intervals are individual. A dash indicates undefined inference.',
            'Tests bilatéraux avec correction de Holm. Les intervalles sont individuels. Un tiret signale une inférence indéfinie.',
          ),
    )
  } else {
    const status = {
      few: t('Too few units', 'Effectif insuffisant'),
      disjoint: t('No overlap', 'Aucune plage commune'),
      outside: t('Unsupported midpoint', 'Milieu hors des valeurs retenues'),
      rank: t('Singular design', 'Plan singulier'),
      leverage: t('Unit leverage', 'Levier unitaire'),
      flat: t('No residual variance', 'Variance résiduelle nulle'),
      estimated: t('Estimated', 'Estimé'),
    }
    grid(
      'coverage',
      t('Coverage by grade', 'Couverture par grade'),
      r.coverage.map((c) => ({ ...c, status: status[c.status] })),
      {
        grade: 'Grade',
        reference: 'N · ' + reference,
        treatment: 'N · ' + treatment,
        raw: t('Raw difference', 'Écart brut'),
        ...(s.load ? { min: t('Common min', 'Min. commun'), max: t('Common max', 'Max. commun') } : {}),
        used: t('Retained', 'Retenus'),
        status: t('Status', 'État'),
      },
      counts,
    )
    if (!primary)
      note(
        t(
          'No supported contrasts. Review coverage by grade.',
          'Aucun contraste estimable. Vérifiez la couverture par grade.',
        ),
        true,
      )
    grid(
      'by-grade',
      t('Contrasts by grade', 'Contrastes par grade'),
      r.effects,
      {
        grade: 'Grade',
        ...(s.load ? { target: t('Target load', 'Charge cible') } : {}),
        ...intervals,
        se: t('HC3 SE', 'ET HC3'),
        ...(s.load
          ? {
              slopeA: t('Reference slope', 'Pente de référence'),
              slopeB: t('Comparison slope', 'Pente de comparaison'),
            }
          : {}),
        ...(s.load && s.slopes
          ? { slopeP: t('Slope p', 'p de pente'), slopeHolm: t('Slope p Holm', 'p de pente Holm') }
          : {}),
      },
      t(
        'Independent fits per grade with HC3 standard errors and individual t intervals. Load adjustment uses the midpoint of the shared range and excludes observations outside it.',
        'Ajustements par grade avec erreurs types HC3 et intervalles t individuels. L’ajustement de charge utilise le milieu de la plage commune et exclut les valeurs hors plage.',
      ),
    )
    if (r.interaction)
      grid(
        'interaction',
        t('Configuration × grade interaction', 'Interaction configuration × grade'),
        [r.interaction],
        { stat: 'Wald χ²', df: t('df', 'ddl'), p: 'p' },
      )
    else if (r.effects.length > 1)
      note(
        t(
          'The target loads differ across grades. The interaction test is unavailable.',
          'Les charges cibles diffèrent entre les grades. Le test d’interaction est indisponible.',
        ),
      )
  }
  grid('campaigns', t('Campaign values', 'Valeurs par campagne'), r.cells, {
    id: t('Campaign or block', 'Campagne ou bloc'),
    arm: condition,
    n: t('Rows', 'Lignes'),
    y: outcome,
    ...(adjusted ? { grade: 'Grade' } : {}),
    ...(adjusted && s.load ? { x: t('Initial load', 'Charge initiale') } : {}),
  })
  save(r)
}

export function renderEvents(ctx) {
  const { t, rows, columns, numeric, state: s } = ctx
  const { select, input, start, save, metrics, note, error, panel, grid, f, none, clock } = worksheet(
    ctx,
    renderEvents,
    'events',
  )
  const campaign = t('Campaign', 'Campagne'),
    onset = t('Event onset', 'Début de l’événement')
  const precision = t('Precision', 'Précision'),
    recall = t('Recall', 'Rappel')
  const probability = t('Probability', 'Probabilité'),
    windows = t('Windows', 'Fenêtres')
  const alarm = t('Alarm', 'Alarme'),
    threshold = t('Threshold', 'Seuil')
  select('method', t('Analysis', 'Analyse'), [
    ['existing', t('Validate alarms', 'Valider les alarmes')],
    ['logistic', t('Predict an event', 'Prédire un événement')],
  ])
  const logistic = s.method === 'logistic'
  clock()
  select('campaign', campaign, columns, 'campaign')
  select('event', onset, columns, 'event_onset')
  input('horizon', t('Horizon (steps)', 'Horizon (pas)'), 2, 'min="1" max="10080"')
  const predictors = []
  if (logistic) {
    const ordered = rows.map((r) => [utc(r[s.clock]), key(r[s.campaign])]).sort((a, b) => a[0] - b[0])
    const ids = unique(ordered.map((r) => r[1])).filter(Boolean)
    select(
      'cutoff',
      t('First validation campaign', 'Première campagne de validation'),
      ids.slice(1),
      ids[Math.floor(ids.length * 0.75)],
    )
    input('threshold', threshold, 0.15, 'min="0" max="1" step="0.01"')
    const available = numeric.filter((c) => ![s.clock, s.event, s.campaign].includes(c))
    for (let i = 0; i < Math.min(20, available.length); i++) {
      const name = 'x' + i
      select(
        name,
        t('Predictor ', 'Prédicteur ') + (i + 1),
        i ? [none, ...available] : available,
        i ? '' : 'vibration',
      )
      if (!s[name]) break
      predictors.push(s[name])
    }
  } else select('alarm', alarm, columns, 'alarm')
  input(
    'source',
    t('Event source or definition', 'Source ou définition de l’événement'),
    ctx.data?.example ? 'process_trials.py' : '',
  )
  start(
    t('Event definition and timing', 'Définition et chronologie des événements'),
    t(
      'Use 1 for a verified onset, 0 for confirmed absence and a blank for unknown status. Gaps and campaign changes interrupt the history.',
      'Utilisez 1 pour un début confirmé, 0 pour une absence confirmée et une case vide pour un état inconnu. Les lacunes et changements de campagne interrompent l’historique.',
    ) +
      (logistic
        ? t(
            ' Use only inputs already available at the prediction time.',
            ' Utilisez seulement les entrées déjà disponibles au moment de la prévision.',
          )
        : ''),
  )
  let result
  try {
    result = logistic ? predictEvents(rows, { ...s, predictors }) : evaluateAlarms(rows, s)
  } catch (e) {
    return error(e)
  }
  const a = logistic ? result.alarms : result
  const pct = (n) => (n == null ? '—' : f(n * 100, 1) + '%')
  metrics(
    logistic
      ? [
          ['Brier', f(result.model.brier, 4), t('Logistic model', 'Modèle logistique')],
          ['Brier', f(result.baseline.brier, 4), t('Training rate', 'Taux d’apprentissage')],
          ['AUC ROC', f(result.model.auc), t('Validation windows', 'Fenêtres de validation')],
          [recall, pct(result.model.recall), t('Validation windows', 'Fenêtres de validation')],
        ]
      : [
          [t('Detections', 'Détections'), a.hits, recall + ' · ' + pct(a.recall)],
          [t('Missed events', 'Événements manqués'), a.missed, t('Eligible onsets', 'Débuts admissibles')],
          [t('False alarms', 'Fausses alarmes'), a.falseAlarms, f(a.falsePerHour) + ' / h'],
          [
            t('Median lead', 'Préavis médian'),
            a.medianLead == null ? '—' : a.medianLead + ' min',
            t('Horizon', 'Horizon') + ' · ' + s.minutes * s.horizon + ' min',
          ],
        ],
  )
  if (logistic) {
    const { model, baseline, coverage, points, coefficients, calibration, intercept } = result
    ctx.line(
      panel(t('Event probability on validation campaigns', 'Probabilité d’événement en validation')),
      [
        { name: probability, values: points.map((p) => p.probability) },
        { name: threshold, values: points.map(() => s.threshold), color: '#e19733' },
      ],
      points.map((p) => p.time),
      { xLabel: 'UTC', yLabel: probability, height: 200 },
    )
    grid(
      'classification',
      t('Validation by window', 'Validation par fenêtre'),
      [
        { method: t('Logistic', 'Logistique'), ...model },
        { method: t('Training rate', 'Taux d’apprentissage'), ...baseline },
      ],
      {
        method: t('Model', 'Modèle'),
        tp: t('TP', 'VP'),
        fp: 'FP',
        tn: t('TN', 'VN'),
        fn: 'FN',
        precision,
        recall,
        specificity: t('Specificity', 'Spécificité'),
        brier: 'Brier',
        auc: 'AUC ROC',
      },
      t(
        'Each positive window contains a future onset within the selected horizon. Overlapping windows can include the same event. Lower Brier scores indicate smaller probability errors.',
        'Une fenêtre positive contient un début futur dans l’horizon retenu. Les fenêtres qui se chevauchent peuvent inclure le même événement. Un score de Brier plus faible indique de plus petites erreurs de probabilité.',
      ),
    )
    grid(
      'windows',
      t('Windows by period', 'Fenêtres par période'),
      coverage.map((v, i) => ({ ...v, period: i ? 'Validation' : t('Training', 'Apprentissage') })),
      {
        period: t('Period', 'Période'),
        campaigns: t('Campaigns', 'Campagnes'),
        events: t('Events', 'Événements'),
        unknown: t('Unknown horizons', 'Horizons inconnus'),
        missing: t('Missing inputs', 'Entrées manquantes'),
        windows,
        rate: t('Positive rate', 'Taux positif'),
      },
    )
    if (Math.min(coverage[0].rate, 1 - coverage[0].rate) * coverage[0].windows < 10 || model.auc == null) {
      note(
        t(
          'Rare or absent class. Check the estimates on additional campaigns.',
          'Classe rare ou absente. Vérifiez les estimations sur d’autres campagnes.',
        ),
        true,
      )
    }
    grid('calibration', t('Calibration', 'Étalonnage'), calibration, {
      range: t('Range', 'Plage'),
      n: windows,
      mean: probability,
      observed: t('Observed rate', 'Taux observé'),
    })
    grid(
      'logistic',
      t('Logistic coefficients', 'Coefficients logistiques'),
      coefficients,
      {
        name: 'Variable',
        mean: t('Training mean', 'Moyenne initiale'),
        sd: t('Training SD', 'Écart-type initial'),
        slope: t('Slope', 'Pente'),
        odds: t('Odds ratio', 'Rapport de cotes'),
      },
      t(
        'L2 penalty, C = 1. Scaling uses training data only. Original-unit intercept ',
        'Pénalité L2, C = 1. La normalisation repose sur l’apprentissage. Constante en unités d’origine ',
      ) + f(intercept, 5),
    )
  }
  const classes = {
    hit: t('Detected', 'Détecté'),
    missed: t('Missed', 'Manqué'),
    repeat: t('Repeat', 'Répétition'),
    false: t('False alarm', 'Fausse alarme'),
    censored: t('Censored', 'Censuré'),
  }
  if (!a.windows)
    note(
      t('No complete alarm windows in validation.', 'Aucune fenêtre d’alarme complète en validation.'),
      true,
    )
  else {
    grid(
      'alarm-summary',
      logistic
        ? t('Validation alarms', 'Alarmes en validation')
        : t('Alarm performance', 'Performance des alarmes'),
      [a],
      {
        hits: t('Detections', 'Détections'),
        missed: t('Misses', 'Manqués'),
        repeats: t('Repeats', 'Répétitions'),
        falseAlarms: t('False alarms', 'Fausses alarmes'),
        recall,
        precision,
        hours: t('Covered hours', 'Heures couvertes'),
        falsePerHour: t('False alarms/h', 'Fausses alarmes/h'),
        medianLead: t('Median lead (min)', 'Préavis médian (min)'),
      },
      t(
        'A sustained alarm counts once. Only the first warning for a future onset earns credit. An onset needs a full prior window. An unmatched alarm needs a complete future window to count as false.',
        'Une alarme continue compte une fois. Seul le premier avertissement pour un début futur est crédité. Un début exige une fenêtre antérieure complète. Une alarme sans événement exige un horizon complet pour être classée fausse.',
      ),
    )
    grid('alarm-coverage', t('Coverage', 'Couverture'), [a], {
      windows,
      unknown: t('Incomplete rows', 'Lignes incomplètes'),
      censoredAlarms: t('Censored alarms', 'Alarmes censurées'),
      censoredEvents: t('Censored events', 'Événements censurés'),
    })
    const details = {
      id: campaign,
      time: 'UTC',
      status: t('Status', 'État'),
      lead: t('Lead (min)', 'Préavis (min)'),
    }
    const localized = (x) => ({ ...x, status: classes[x.status] })
    grid('episodes', t('Alarm episodes', 'Épisodes d’alarme'), a.alarms.map(localized), details)
    grid('onsets', t('Confirmed onsets', 'Débuts confirmés'), a.events.map(localized), details)
  }
  if (logistic)
    grid('probabilities', t('Validation predictions', 'Prévisions de validation'), result.points, {
      id: campaign,
      time: 'UTC',
      probability,
      label: t('Observed class', 'Classe observée'),
      alarm,
    })
  save(result)
}

export function renderForecast(ctx) {
  const { t, rows, numeric, columns, state: s } = ctx
  const { select, input, start, save, metrics, note, error, panel, grid, f, none, clock } = worksheet(
    ctx,
    renderForecast,
    'forecast',
  )
  const names = {
    actual: t('Measured', 'Mesuré'),
    persistence: t('Persistence', 'Persistance'),
    seasonal: t('Seasonal persistence', 'Persistance saisonnière'),
    ridge: t('Ridge regression', 'Régression ridge'),
  }
  const steps = t('Horizon (steps)', 'Horizon (pas)')
  select('target', t('Signal', 'Signal'), numeric, 'kwh_t')
  clock()
  select('campaign', t('Campaign boundary', 'Limite de campagne'), [none, ...columns], '')
  input('trainPct', t('Training (%)', 'Apprentissage (%)'), 75, 'min="10" max="95"')
  input('steps', t('Horizons (steps)', 'Horizons (pas)'), '1, 4, 16')
  input('season', t('Cycle (steps)', 'Cycle (pas)'), rows.length >= 250 ? 96 : 0, 'min="0" max="10080"')
  input('lags', t('History (steps)', 'Historique (pas)'), 12, 'min="0" max="128"')
  if (s.lags) {
    input('alpha', t('Ridge penalty', 'Pénalité ridge'), 1, 'min="0" step="any"')
    select(
      'aux',
      t('Additional signal', 'Signal supplémentaire'),
      [none, ...numeric.filter((c) => c !== s.target && c !== s.campaign)],
      '',
    )
    if (s.aux)
      input('delay', t('Publication delay (steps)', 'Délai de publication (pas)'), 0, 'min="0" max="10080"')
  }
  const horizons = unique(
    String(s.steps)
      .trim()
      .split(/[ ,;]+/)
      .map(Number),
  ).sort((a, b) => a - b)
  if (horizons.length > 1 && horizons.length <= 12) {
    select('chartStep', t('Chart horizon', 'Horizon du graphique'), horizons.map(String), String(horizons[0]))
  }
  start(
    t('Forecast settings', 'Paramètres de prévision'),
    t(
      'Enter horizons separated by commas. Use a cycle of 0 to omit seasonal persistence and a history of 0 to omit ridge regression. For a 15-minute signal, a 24-hour cycle spans 96 steps.',
      'Séparez les horizons par des virgules. Un cycle de 0 désactive la persistance saisonnière et un historique de 0 désactive la régression ridge. À 15 minutes par mesure, un cycle de 24 heures comprend 96 pas.',
    ) +
      (s.lags && s.aux
        ? t(
            ' Set the additional signal’s delay to the number of steps before its value becomes available.',
            ' Définissez le délai du signal supplémentaire selon le nombre de pas avant que sa valeur soit disponible.',
          )
        : ''),
  )
  let r
  try {
    r = forecast(rows, { ...s, horizons })
  } catch (e) {
    return error(e)
  }
  const h = horizons.length === 1 ? horizons[0] : Number(s.chartStep)
  const points = r.points.filter((p) => p.horizon === h)
  const selected = r.metrics.filter((m) => m.horizon === h)
  const caption = h * s.minutes + ' min'
  metrics([
    [
      t('Validation origins', 'Origines de validation'),
      r.test,
      r.cutoff.slice(0, 16).replace('T', ' ') + ' UTC',
    ],
    ...selected.map((v) => [names[v.method], f(v.mae), 'MAE · ' + caption]),
  ])
  const series = ['actual', ...r.methods].map((k) => ({ name: names[k], values: points.map((v) => v[k]) }))
  ctx.line(
    panel(
      t('Measured and predicted values', 'Valeurs mesurées et prévues') + ' · ' + s.target + ' · ' + caption,
    ),
    series,
    points.map((p) => p.time),
    { xLabel: 'UTC', yLabel: s.target },
  )
  grid(
    'forecast-metrics',
    t('Rolling validation', 'Validation à origines successives'),
    r.metrics.map((m) => ({ ...m, method: names[m.method] })),
    {
      horizon: steps,
      method: t('Method', 'Méthode'),
      n: t('Origins', 'Origines'),
      mae: 'MAE',
      p95: t('P95 absolute error', 'P95 erreur absolue'),
      rmse: 'RMSE',
      bias: t('Bias', 'Biais'),
      mase: 'MASE',
    },
    r.train +
      ' ' +
      t(
        'training origins. Every method uses the same complete histories and targets. Bias is measured minus predicted. MASE divides MAE by the training error of seasonal persistence or one-step persistence when the cycle is disabled.',
        'origines d’apprentissage. Les méthodes utilisent les mêmes historiques et cibles complets. Le biais correspond à la mesure moins la prévision. MASE divise la MAE par l’erreur de persistance saisonnière en apprentissage ou de persistance à un pas si le cycle est désactivé.',
      ),
  )
  const labels = {
    origin: t('Origin UTC', 'Origine UTC'),
    time: t('Target UTC', 'Cible UTC'),
    horizon: steps,
  }
  const predictions = Object.fromEntries(r.methods.map((k) => [k, names[k]]))
  if (r.future.length) {
    grid(
      'next',
      t('Forecast after the final observation', 'Prévision après la dernière observation'),
      r.future,
      { ...labels, ...predictions },
      t(
        'Future estimates use all complete history. Each horizon has its own ridge fit. Validation above uses only the earlier training period for fitting.',
        'Les prévisions futures utilisent tout l’historique complet. Chaque horizon possède son propre ajustement ridge. La validation ci-dessus utilise seulement la période d’apprentissage pour l’ajustement.',
      ),
    )
  } else
    note(
      t(
        'The final history is incomplete. No future estimates are available.',
        'L’historique final est incomplet. Aucune prévision future n’est disponible.',
      ),
      true,
    )
  grid('forecasts', t('Validation forecasts', 'Prévisions de validation'), r.points, {
    ...labels,
    actual: names.actual,
    ...predictions,
  })
  if (r.fit) {
    const weights = r.fit.flatMap((m) => [
      { horizon: m.horizon, signal: t('Intercept', 'Constante'), lag: null, value: m.intercept },
      ...m.weights.map((value, lag) => ({ horizon: m.horizon, signal: s.target, lag, value })),
      ...m.extraWeights.map((value, j) => ({ horizon: m.horizon, signal: s.aux, lag: s.delay + j, value })),
    ])
    grid(
      'ridge-weights',
      t('Ridge coefficients for validation', 'Coefficients ridge de validation'),
      weights,
      {
        horizon: steps,
        signal: 'Signal',
        lag: t('Lag from origin', 'Retard depuis l’origine'),
        value: t('Coefficient', 'Coefficient'),
      },
      t(
        'Lag 0 is the observation at the forecast origin. Coefficients use original units and the training period only.',
        'Le retard 0 correspond à la mesure au moment de la prévision. Les coefficients utilisent les unités d’origine et la période d’apprentissage seulement.',
      ),
    )
  }
  save(r)
}
