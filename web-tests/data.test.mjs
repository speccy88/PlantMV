import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { apply, association, csvString, fromMatrix, instant, parseText, stats } from '../web/data.js'

const close = (x, expected) => assert.ok(Math.abs(x - expected) < 1e-11, `${x} ≠ ${expected}`)

test('Demo correlations agree with NumPy least squares on raw data and average ranks', () => {
  const file = readFileSync(new URL('../web/demo.csv', import.meta.url), 'utf8')
  const { rows, time, numeric } = apply(parseText(file))
  assert.equal(time, 'timestamp')
  assert.equal(rows.length, 1536)
  assert.ok(numeric.includes('vibration'))
  const corr = (controls, rank = false) => {
    const { r, n } = association(rows, 'load', 'kwh_t', controls, rank)
    assert.equal(n, 1536)
    return r
  }
  close(corr([]), -0.2748546656725052)
  close(corr([], true), -0.3188172376117769)
  close(corr(['vibration']), -0.2757108171962145)
  close(corr(['vibration'], true), -0.3197590208479303)
  close(corr(['vibration', 'grade']), -0.5819674076273064)
  close(corr(['vibration', 'grade'], true), -0.6375075342335268)
})

test('Associations use common finite rows and reject constant or redundant terms', () => {
  const rows = [1, 2, 2, 3, 4, 5].map((v, i) => ({ a: v, b: 6 - v, c: i === 4 ? null : i, d: 1 }))
  const partial = association(rows, 'a', 'b', ['c'], true)
  assert.equal(partial.n, 5)
  close(partial.r, -1)
  assert.equal(association(rows, 'a', 'b', ['a']).r, null)
  assert.equal(association(rows, 'a', 'b', ['c', 'c']).r, null)
  assert.equal(association(rows, 'a', 'd').r, null)
  assert.equal(association(rows.slice(0, 2), 'a', 'b').r, null)
})

test('Delimited imports support BOM, quoted separators, newlines, decimal commas and UTC offsets', () => {
  const text =
    '\ufeffdate;value;label\r\n2025-11-02T01:30:00-05:00;0;"A;B"\r\n2025-11-02T01:30:00-04:00;5,25;"line 1\nline ""2"""'
  const data = parseText(text)
  assert.equal(data.time, 'date')
  const { rows, numeric } = apply(data)
  assert.deepEqual(numeric, ['value'])
  assert.deepEqual(
    rows.map((r) => r.value),
    [5.25, 0],
  )
  assert.deepEqual(
    rows.map((r) => r.label),
    ['line 1\nline "2"', 'A;B'],
  )
  assert.equal(instant(rows[1].date) - instant(rows[0].date), 3600000)
  assert.equal(instant('2025-01-01 10:30:00'), Date.UTC(2025, 0, 1, 10, 30))
  assert.deepEqual(parseText('a\tb\n2\tN/A').rows, [{ a: 2, b: null }])
  assert.deepEqual(parseText('a|b\n0|NA').rows, [{ a: 0, b: null }])
  assert.equal(parseText('id\n9007199254740993').rows[0].id, '9007199254740993')
})

test('Import rejects malformed rows, unsafe names and duplicate variables', () => {
  for (const bad of ['a,a\n1,2', 'a,b\n1,2,3', 'a,b\n"1,2', 'a,__proto__\n3,4', 'a,b\n']) {
    assert.throws(() => parseText(bad))
  }
  assert.throws(() => fromMatrix([['x'], [{ nested: 1 }]]))
  const data = parseText('x,y\n1,2')
  for (const name of ['x', 'constructor', '']) {
    assert.throws(() => apply({ ...data, steps: [{ op: 'square', source: 'x', name }] }))
  }
})

test('Time sorting precedes lagging, rolling means, feature recipes and subset filters', () => {
  const data = parseText('date,x,y\n2025-01-03,5,2\n2025-01-01,1,0\n2025-01-04,7,4\n2025-01-02,3,1')
  const original = structuredClone(data)
  const steps = ['lag', 'delta', 'mean', 'scale', 'square', 'product', 'ratio', 'add', 'sub', 'log'].map(
    (op) => ({ name: op, op, source: 'x', other: 'y', n: 2 }),
  )
  steps.push({ name: 'combined', op: 'add', source: 'square', other: 'product' })
  const { rows } = apply({ ...data, steps })
  assert.deepEqual(
    rows.map((r) => r.ratio),
    [null, 3, 2.5, 1.75],
  )
  assert.deepEqual(
    rows.map((r) => r.mean),
    [null, 2, 4, 6],
  )
  assert.deepEqual(
    rows.map((r) => r.delta),
    [null, null, 4, 4],
  )
  const filters = [
    { source: 'date', op: '≥', value: '2025-01-03' },
    { source: 'x', op: '<', value: '7' },
    { source: 'lag', op: 'present' },
    { source: 'y', op: '≠', value: '0' },
  ]
  const subset = apply({ ...data, steps, filters }).rows
  assert.equal(subset.length, 1)
  assert.deepEqual(subset[0], {
    date: '2025-01-03T00:00:00.000Z',
    x: 5,
    y: 2,
    lag: 1,
    delta: 4,
    mean: 4,
    scale: 10,
    square: 25,
    product: 10,
    ratio: 2.5,
    add: 7,
    sub: 3,
    log: Math.log(5),
    combined: 35,
  })
  assert.deepEqual(data, original)
})

test('Missing observations remain missing unless a bounded interpolation is requested', () => {
  const data = fromMatrix([['x'], [null], [0], [null], [4], [null], [null], [10], [null]])
  const steps = [
    { name: 'filled', source: 'x', op: 'fill', n: 1 },
    { name: 'ln', source: 'x', op: 'log' },
    { name: 'mean', op: 'mean', source: 'x', n: 2 },
  ]
  const { rows } = apply({ ...data, steps })
  assert.deepEqual(
    rows.map((r) => r.filled),
    [null, 0, 2, 4, null, null, 10, null],
  )
  assert.ok(rows.every((r) => r.mean === null))
  assert.equal(rows[1].ln, null)
  assert.equal(apply({ ...data, steps, filters: [{ source: 'filled', op: 'missing' }] }).rows.length, 4)
  const result = stats([null, 0, 2, 4, 6, NaN])
  assert.deepEqual(result, {
    n: 4,
    missing: 2,
    mean: 3,
    sd: Math.sqrt(20 / 3),
    min: 0,
    q1: 1.5,
    median: 3,
    q3: 4.5,
    max: 6,
  })
  assert.equal(stats([]).median, null)
})

test('CSV escapes spreadsheet formulas in text and headers, preserving negative numbers', () => {
  const row = { '=sum': '+1', b: '   -1', c: '@input', d: '\t=1', e: -7.2, f: null, g: 'a,"b"', h: '\nhi' }
  const [head, body] = csvString([row]).split('\r\n')
  assert.ok(head.startsWith('"\'=sum"'))
  assert.equal(body, '"\'+1","\'   -1","\'@input","\'\t=1","-7.2",,"a,""b""","\'\nhi"')
})
