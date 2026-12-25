import test from 'node:test'
import assert from 'node:assert/strict'
import { apply, parseText, sourceIndex } from '../web/data.js'
import { selection } from '../web/highlights.js'
import { validateProject } from '../web/projects.js'

function fixture() {
  return {
    name: 'Time series',
    version: 'plantmv-web/1',
    settings: {},
    meta: {},
    filters: [],
    steps: [],
    ...parseText('timestamp,x,y\n2025-01-03,2,3\n2025-01-01,2,1\n2025-01-01,3,1\n2025-01-02,,5'),
  }
}

test('Source IDs survive sorting, duplicate times, projections, filtering and JSON backup', () => {
  const data = fixture()
  const linked = selection(data)
  const sorted = apply(data)
  assert.deepEqual(sorted.rows.map(sourceIndex), [1, 2, 3, 0])
  linked.paint(sorted.rows.slice(1, 3), 'blue')
  assert.deepEqual(sorted.rows.map(linked.group), [null, 'blue', 'blue', null])
  data.filters.push({ source: 'x', op: 'present', value: '', reason: 'Complete X' })
  const view = apply(data)
  assert.deepEqual(view.rows.map(linked.group), [null, 'blue', null])
  const backup = validateProject(JSON.parse(JSON.stringify(data)))
  backup.filters = []
  const restored = apply(backup)
  assert.deepEqual(restored.rows.map(selection(backup).group), [null, 'blue', 'blue', null])
  assert.deepEqual(Object.keys(restored.rows[0]), data.columns)
  const forged = JSON.parse(JSON.stringify(data))
  forged.settings.highlights['4'] = 'red'
  assert.throws(() => validateProject(forged))
})

test('Overlapping groups replace only affected rows. Erase, clear and undo never alter data.', () => {
  const data = fixture()
  const original = JSON.stringify(data.rows)
  const { rows } = apply(data)
  const s = selection(data)
  s.paint(rows, 'red')
  s.paint(rows.slice(1, 3), 'blue')
  s.paint(rows.slice(0, 1), 'erase')
  assert.deepEqual(rows.map(s.group), [null, 'blue', 'blue', 'red'])
  s.clear()
  assert.ok(rows.every((r) => !s.group(r)))
  s.undo()
  s.undo()
  assert.deepEqual(rows.map(s.group), ['red', 'blue', 'blue', 'red'])
  s.undo()
  assert.deepEqual(rows.map(s.group), ['red', 'red', 'red', 'red'])
  assert.equal(JSON.stringify(data.rows), original)
})

test('Category groups cover the whole worksheet and a single undo restores the old names and assignments', () => {
  const p = fixture()
  const linked = selection(p)
  p.filters = [{ source: 'x', op: 'present', reason: 'Review numeric measurements' }]
  const { all, rows } = apply(p)
  linked.paint(rows, 'green')
  linked.rename({ green: 'Original' })
  assert.throws(() => linked.assign(rows, 'x'), /Invalid categories/)
  linked.assign(all, 'x')
  assert.deepEqual(all.map(linked.group), ['red', 'blue', null, 'red'])
  assert.deepEqual(linked.labels, { red: 'x = 2', blue: 'x = 3' })
  linked.undo()
  assert.deepEqual(all.map(linked.group), ['green', 'green', null, 'green'])
  assert.deepEqual(linked.labels, { green: 'Original' })
  linked.redo()
  const parsed = validateProject(JSON.parse(JSON.stringify(p)))
  assert.deepEqual(selection(parsed).labels, linked.labels)
  const replay = apply(parsed)
  assert.deepEqual(replay.all.map(selection(parsed).group), ['red', 'blue', null, 'red'])
})

test('Undo followed by another edit cancels redo. Reject invalid saved names.', () => {
  const p = fixture()
  const { rows } = apply(p)
  const s = selection(p)
  s.paint(rows, 'red')
  s.clear()
  s.undo()
  s.rename({ red: 'Reference' })
  assert.equal(s.redo(), false)
  assert.ok(rows.every((r) => s.group(r) === 'red'))
  p.settings.groupNames = { red: 2 }
  assert.throws(() => validateProject(p))
  p.settings.groupNames = { unknown: 'Test' }
  assert.throws(() => validateProject(p))
})
