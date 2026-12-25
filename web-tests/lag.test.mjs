import test from 'node:test'
import assert from 'node:assert/strict'
import { atLag } from '../web/lag.js'
import { association } from '../web/data.js'

test('Positive lags pair earlier X with later Y and preserve pairwise missingness', () => {
  const x = [2, 3, 5, 1, 7, null, 9, 0, 4, 2]
  const y = [8, 6, ...x.slice(0, -2)]
  assert.deepEqual(atLag(x, y, 2), { lag: 2, n: 7, r: 1 })
  for (let k = -5; k <= 5; k++) {
    const ref = association(
      x.map((v, i) => ({ x: v, y: y[i + k] })),
      'x',
      'y',
    )
    const result = atLag(x, y, k)
    assert.equal(ref.n, result.n)
    assert.ok(Math.abs(ref.r - result.r) < 1e-11)
  }
  assert.equal(atLag(x, y, 9).r, null)
  assert.equal(
    atLag(
      x,
      x.map(() => 1),
      0,
    ).r,
    null,
  )
})
