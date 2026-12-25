// Plain tabular data stays separate from UI state. No formulas are evaluated.
const unsafe = new Set(['__proto__', 'constructor', 'prototype'])
export const validKey = (s) => typeof s === 'string' && !!s.trim() && !unsafe.has(s)
export function parseText(source, separator = '') {
  const s = source.replace(/^\ufeff/, '').replace(/\r\n?/g, '\n')
  if (!separator) {
    const head = s.split('\n')[0].replace(/"([^"]|"")*"/g, '')
    separator = [',', ';', '\t', '|'].sort((a, b) => head.split(b).length - head.split(a).length)[0]
  }
  const matrix = []
  let buf = '',
    row = [],
    quoted = false
  for (let i = 0; i <= s.length; i++) {
    const c = s[i] ?? '\n'
    if (c === '"' && quoted && s[i + 1] === '"') {
      buf += '"'
      i++
    } else if (c === '"' && (quoted || !buf)) quoted = !quoted
    else if (!quoted && (c === separator || c === '\n')) {
      row.push(buf.trim())
      buf = ''
      if (c === '\n') {
        if (row.length > 1 || row[0]) matrix.push(row)
        row = []
      }
    } else buf += c
  }
  if (quoted) throw Error('Unclosed quotation mark / Guillemets non fermés')
  return fromMatrix(matrix, separator !== ',')
}
export function fromMatrix(matrix, decimal = false) {
  const columns = (matrix[0] || []).map((c) => String(c ?? '').trim())
  if (!columns.length || !columns.every(validKey) || new Set(columns).size !== columns.length)
    throw Error(
      'Use distinct, nonempty column names. / Utilisez des noms de colonnes distincts et non vides.',
    )
  const rows = []
  for (let i = 1; i < matrix.length; i++) {
    const row = matrix[i]
    if (row.length > columns.length)
      throw Error('Too many fields on row / Trop de champs à la ligne ' + (i + 1))
    const record = {}
    columns.forEach((key, j) => {
      let v = row[j]
      if (v instanceof Date) v = v.toISOString()
      else if (v == null || /^(?:#N\/A|na|n\/a|nan|null|)$/i.test(v)) v = null
      else if (typeof v === 'boolean') v = Number(v)
      else if (typeof v === 'bigint' || typeof v === 'string') {
        const n = decimal ? String(v).replace(',', '.') : String(v)
        v =
          /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(n) &&
          Number.isFinite(+n) &&
          (!Number.isInteger(+n) || Number.isSafeInteger(+n))
            ? +n
            : String(v)
      } else if (typeof v !== 'number') throw Error('Flat columns only / Colonnes simples uniquement')
      record[key] = v
    })
    rows.push(record)
  }
  if (!rows.length) throw Error('No observations / Aucune observation')
  const time =
    columns.find(
      (k) =>
        rows.some((r) => typeof r[k] === 'string' && /^\d{4}-\d\d-\d\d(?:[T ]|$)/.test(r[k])) &&
        rows.every((r) => r[k] == null || Number.isFinite(instant(r[k]))),
    ) || null
  if (time) for (const r of rows) if (r[time] != null) r[time] = new Date(instant(r[time])).toISOString()
  return { columns, rows, time }
}
export function instant(s) {
  if (typeof s !== 'string' || !/^\d{4}-\d\d-\d\d(?:[T ]|$)/.test(s)) return NaN
  return Date.parse(s.length > 10 && !/(?:z|[+-]\d\d:?\d\d)$/i.test(s) ? s.replace(' ', 'T') + 'Z' : s)
}
export function csvString(rows, keys = Object.keys(rows[0] || {})) {
  function cell(x) {
    if (x == null || (typeof x === 'number' && !Number.isFinite(x))) return ''
    if (typeof x === 'string' && /^[\s\u0000]*[=+\-@\t\r\n]/.test(x)) x = "'" + x
    return '"' + String(x).replaceAll('"', '""') + '"'
  }
  return [keys.map(cell).join(','), ...rows.map((r) => keys.map((k) => cell(r[k])).join(','))].join('\r\n')
}
export const numericKeys = (rows, columns) =>
  columns.filter(
    (c) =>
      rows.some((r) => Number.isFinite(r[c])) && rows.every((r) => r[c] == null || Number.isFinite(r[c])),
  )
const identities = new WeakMap()
export const sourceIndex = (row) => identities.get(row)
export function apply(data) {
  const { time, steps = [], filters = [] } = data
  const columns = [...data.columns]
  const all = data.rows.map((r, i) => {
    const row = { ...r }
    identities.set(row, i)
    return row
  })
  if (time)
    all.sort(
      (a, b) =>
        (a[time] == null ? Infinity : instant(a[time])) - (b[time] == null ? Infinity : instant(b[time])),
    )
  for (const { source, other, name, op, n } of steps) {
    if (!validKey(name) || columns.includes(name) || !columns.includes(source))
      throw Error('Invalid variable / Variable non valide')
    const x = all.map((r) => r[source])
    let total = 0,
      count = 0,
      next = 0,
      prev = -1
    all.forEach((r, i) => {
      const a = x[i],
        b = r[other],
        old = x[i - n]
      let v = null
      if (op === 'lag') v = old
      else if (op === 'mean') {
        if (Number.isFinite(old)) {
          total -= old
          count--
        }
        if (Number.isFinite(a)) {
          total += a
          count++
        }
        if (count === n) v = total / n
      } else if (op === 'fill') {
        if (Number.isFinite(a)) {
          prev = i
          next = i + 1
          v = a
        } else {
          while (next < x.length && !Number.isFinite(x[next])) next++
          if (prev >= 0 && next < x.length && next - prev - 1 <= n)
            v = x[prev] + ((x[next] - x[prev]) * (i - prev)) / (next - prev)
        }
      } else if (Number.isFinite(a)) {
        if (op === 'delta' && Number.isFinite(old)) v = a - old
        if (op === 'log' && a > 0) v = Math.log(a)
        if (op === 'scale') v = a * n
        if (op === 'square') v = a * a
        if (Number.isFinite(b)) {
          if (op === 'add') v = a + b
          if (op === 'sub') v = a - b
          if (op === 'product') v = a * b
          if (op === 'ratio' && b !== 0) v = a / b
        }
      }
      r[name] = Number.isFinite(v) ? v : null
    })
    columns.push(name)
  }
  const numeric = numericKeys(all, columns)
  const rows = all.filter((r) =>
    filters.every(({ source, op, value }) => {
      const v = r[source]
      if (op === 'present') return v != null
      if (op === 'missing') return v == null
      if (v == null) return false
      const a = source === time ? instant(v) : v
      const b = source === time ? instant(value) : numeric.includes(source) ? Number(value) : value
      return { '=': a === b, '≠': a !== b, '>': a > b, '<': a < b, '≥': a >= b, '≤': a <= b }[op] === true
    }),
  )
  return { columns, numeric, rows, time, all }
}
export function stats(arr) {
  const a = arr.filter(Number.isFinite).sort((x, y) => x - y),
    n = a.length
  const mean = n ? a.reduce((s, v) => s + v, 0) / n : null
  function q(p) {
    const f = p * (n - 1),
      i = Math.floor(f)
    return n ? a[i] + (f - i) * (a[Math.ceil(f)] - a[i]) : null
  }
  return {
    n,
    missing: arr.length - n,
    mean,
    sd: n > 1 ? Math.sqrt(a.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1)) : null,
    min: q(0),
    q1: q(0.25),
    median: q(0.5),
    q3: q(0.75),
    max: q(1),
  }
}
const center = (x) => {
  const m = x.reduce((a, b) => a + b, 0) / x.length
  return x.map((a) => a - m)
}
const dot = (x, y) => x.reduce((s, a, i) => s + a * y[i], 0)
function ranks(x) {
  const ids = x.map((_, i) => i).sort((a, b) => x[a] - x[b]),
    out = []
  for (let i = 0; i < x.length;) {
    let j = i + 1
    while (j < x.length && x[ids[j]] === x[ids[i]]) j++
    while (i < j) {
      const start = i
      for (; i < j; i++) out[ids[i]] = (start + j + 1) / 2
    }
  }
  return out
}
export function association(rows, x, y, control = [], rank = false) {
  const keys = [x, y, ...control]
  const complete = rows.filter((r) => keys.every((k) => Number.isFinite(r[k])))
  const n = complete.length
  if (n < 3 + control.length) return { n, r: null }
  const raw = keys.map((k) => complete.map((r) => r[k]))
  let [a, b, ...z] = raw.map((v) => center(rank ? ranks(v) : v))
  const basis = []
  function residual(v) {
    const size = dot(v, v)
    for (const u of basis) {
      const d = dot(v, u)
      v = v.map((x, i) => x - d * u[i])
    }
    const s = dot(v, v)
    return s > size * 1e-24 ? v.map((x) => x / Math.sqrt(s)) : null
  }
  for (const v of z) {
    const u = residual(v)
    if (!u) return { n, r: null }
    basis.push(u)
  }
  const p = residual(a),
    q = residual(b)
  return { n, r: p && q ? Math.max(-1, Math.min(1, dot(p, q))) : null, raw }
}
