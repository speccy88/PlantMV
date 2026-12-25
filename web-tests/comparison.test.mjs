import test from 'node:test'
import assert from 'node:assert/strict'
import { compareGroups } from '../web/comparison.js'

const data = [
  { a: 1, b: 2, c: 4, id: 'red' },
  { a: 3, b: 3, c: 4, id: 'red' },
  { a: 4, b: 2, c: 4, id: 'blue' },
  { a: 6, b: 3, c: 4, id: 'blue' },
  { a: 8, b: null, c: 4, id: null },
]
const compare = (a, b) => compareGroups(data, ['c', 'b', 'a'], (r) => r.id, a, b)

test('Rank absolute directional contrasts using all visible rows for the worksheet sample SD', () => {
  const results = compare('red', 'blue')
  assert.deepEqual(
    results.map((r) => r.key),
    ['a', 'b', 'c'],
  )
  const [a, b, c] = results
  assert.equal(a.count, 5)
  assert.equal(a.first.n, 2)
  assert.equal(a.second.n, 2)
  assert.equal(a.first.mean, 2)
  assert.equal(a.second.median, 5)
  assert.equal(a.delta, -3)
  assert.equal(a.medianDelta, -3)
  assert.ok(Math.abs(a.sd - Math.sqrt(7.3)) < 1e-12)
  assert.ok(Math.abs(a.scaled + 3 / Math.sqrt(7.3)) < 1e-12)
  assert.equal(b.scaled, 0)
  assert.equal(c.delta, 0)
  assert.equal(c.scaled, null)
  assert.equal(compare('blue', 'red')[0].scaled, -a.scaled)
})

test('Unmarked observations are separate from other colours, with independent missing counts', () => {
  const byKey = Object.fromEntries(compare('red', null).map((r) => [r.key, r]))
  assert.equal(byKey.a.second.n, 1)
  assert.equal(byKey.a.delta, -6)
  assert.equal(byKey.b.count, 4)
  assert.equal(byKey.b.second.missing, 1)
  assert.equal(byKey.b.second.mean, null)
  assert.equal(byKey.b.scaled, null)
  assert.equal(byKey.b.delta, null)
  assert.equal(byKey.a.second.missing, 0)
  assert.throws(() => compare('red', 'red'))
})

test('Current filtered population determines the reference, independent of original row order', () => {
  const input = data.slice(0, 4).reverse()
  const result = compareGroups(input, ['a'], (r) => r.id, 'red', 'blue')[0]
  assert.equal(result.count, 4)
  assert.equal(result.delta, -3)
  assert.ok(Math.abs(result.sd - Math.sqrt(13 / 3)) < 1e-12)
})
