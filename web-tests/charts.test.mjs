import test from 'node:test'
import assert from 'node:assert/strict'
import { lassoRegion, makeCharts } from '../web/charts.js'

test('Lasso includes boundary points without selecting the empty part of a concave shape', () => {
  const corners = [
    [0, 0],
    [10, 0],
    [10, 3],
    [3, 3],
    [3, 10],
    [0, 10],
  ]
  for (const points of [corners, corners.slice().reverse(), [...corners, corners[0]]]) {
    const inside = lassoRegion(points)
    for (const xy of [
      [1, 8],
      [8, 1],
      [0, 0],
      [0, 5],
      [3, 5],
      [3, 3],
      [10, 1],
      [1, 10],
    ])
      assert.ok(inside(...xy))
    for (const xy of [
      [8, 8],
      [-0.01, 0],
      [0, 11],
      [NaN, 1],
      [1, Infinity],
    ])
      assert.ok(!inside(...xy))
  }
  assert.equal(
    lassoRegion([
      [0, 0],
      [1, 1],
    ])(0, 0),
    false,
  )
  assert.equal(
    lassoRegion([
      [0, 0],
      [1, 0],
      [2, 0],
    ])(1, 0),
    false,
  )
})

test('Lasso uses the even–odd rule at crossings and preserves fractional canvas coordinates', () => {
  const inside = lassoRegion([
    [0, 0],
    [5, 5],
    [0, 5],
    [5, 0],
  ])
  assert.ok(inside(2.5, 0.05) && inside(2.5, 4.95))
  assert.ok(!inside(0.2, 2.5) && !inside(4.99, 2.5))
})

// Exercise the actual chart interaction handlers with a minimal in-memory canvas.
function chart(t, { mode = 'red', shape = 'lasso', focus = null, type = 'scatter', options = {} } = {}) {
  const log = [],
    applied = [],
    picked = []
  const cx = new Proxy(
    { measureText: () => ({ width: 10 }) },
    {
      get: (obj, key) => obj[key] ?? ((...args) => log.push([key, ...args])),
    },
  )
  class Element {
    children = []
    dataset = {}
    style = { setProperty() {} }
    isConnected = true
    getBoundingClientRect() {
      return { width: 500 }
    }
    getContext() {
      return cx
    }
    setAttribute(k, v) {
      this[k] = v
    }
    setPointerCapture() {}
    append(child) {
      this.children.push(child)
      child.parent = this
    }
    remove() {
      this.parent.children = this.parent.children.filter((el) => el !== this)
    }
    set innerHTML(html) {
      if (!html.includes('<canvas>')) return
      const graph = new Element()
      this.children = [new Element(), graph]
      graph.children = [new Element(), new Element(), new Element()]
    }
  }
  for (const [k, v] of Object.entries({
    document: { createElement: () => new Element(), createElementNS: () => new Element() },
    devicePixelRatio: 2,
    ResizeObserver: class {
      observe() {}
    },
  })) {
    const prior = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { configurable: true, value: v })
    t.after(() => (prior ? Object.defineProperty(globalThis, k, prior) : delete globalThis[k]))
  }
  const rows = [{ group: 'red' }, { group: 'blue' }, {}]
  const linked = {
    mode: () => mode,
    shape: () => shape,
    focus: () => focus,
    group: (r) => r.group,
    color: () => '#002244',
    sourceIndex: (r) => rows.indexOf(r),
    name: (g) => g,
    track: (_, f) => f(),
    apply: (chosen, target) => applied.push([chosen.map((r) => rows.indexOf(r)), target]),
  }
  const charts = makeCharts(
    (x) => x,
    String,
    () => {},
    linked,
  )
  const root = new Element()
  let axes
  const o = {
    rows,
    onPick: (i) => picked.push(i),
    overlay: (a) => {
      axes = a
      log.push(['overlay'])
    },
    ...options,
  }
  if (type === 'scatter') charts.scatter(root, [0, 1, 2], [0, 1, 2], o)
  else charts.line(root, [{ name: 'y', values: [0, 1, 2] }], ['a', 'b', 'c'], o)
  const [key, graph] = root.children,
    can = graph.children[0]
  const event = (kind, x, y, id = 1) =>
    can['onpointer' + kind]({ offsetX: x, offsetY: y, pointerId: id, isPrimary: true, button: 0 })
  return { event, axes, applied, picked, can, graph, key, log }
}

test('Lasso closes at the start, erases only enclosed points and ignores a secondary pointer', (t) => {
  const {
    event,
    axes: { px, py },
    applied,
    picked,
    graph,
  } = chart(t, { mode: 'erase' })
  const x = px(1),
    y = py(1)
  event('down', x - 25, y - 15)
  event('move', x + 25, y - 15)
  event('cancel', x, y, 2)
  event('move', x + 25, y + 15)
  event('move', x - 25, y + 15)
  assert.equal(graph.children.at(-1).class, 'lasso-preview')
  event('up', x - 25, y - 15)
  assert.deepEqual(applied, [[[1], 'erase']])
  assert.deepEqual(picked, [])
  assert.equal(graph.children.length, 4)
  event('down', x, y)
  event('cancel', x, y)
  event('up', x, y)
  assert.equal(applied.length, 1)
  assert.equal(graph.children.length, 4)
  event('down', x, y)
  event('up', x, y)
  assert.deepEqual(picked, [1])
})

test('Focused scatter keeps global axes and excludes invisible observations from box selection and taps', (t) => {
  const {
    event,
    axes: { px, py, L, R },
    applied,
    picked,
    can,
  } = chart(t, { shape: 'box', focus: 'blue' })
  assert.equal(can.dataset.marked, '1')
  assert.equal(px(0), L)
  assert.equal(px(2), R)
  event('down', L, 0)
  event('up', R, 250)
  assert.deepEqual(applied, [[[1], 'red']])
  event('down', L, py(0))
  event('up', L, py(0))
  assert.equal(applied.length, 1)
  assert.deepEqual(picked, [])
})

test('Biplot overlay follows markers, extends both axes, preserves angles and can claim taps', (t) => {
  const {
    event,
    axes: { px, py, L, R, top, bot },
    applied,
    picked,
    log,
  } = chart(t, {
    options: {
      bounds: { xmin: -5, xmax: 7, ymin: -2, ymax: 3 },
      equalScale: true,
      overlayPick: () => true,
    },
  })
  assert.ok(px(-5) >= L - 1e-8 && px(7) <= R + 1e-8 && py(-2) <= bot + 1e-8 && py(3) >= top - 1e-8)
  assert.ok(Math.abs(px(1) - px(0) - (py(0) - py(1))) < 1e-8)
  assert.deepEqual(
    log.slice(-3).map((x) => x[0]),
    ['save', 'overlay', 'restore'],
  )
  event('down', px(1), py(1))
  event('up', px(1), py(1))
  assert.deepEqual(applied, [])
  assert.deepEqual(picked, [])
})

test('Zooming to one row centers the label and preserves reset', (t) => {
  const {
    event,
    axes: { px, py, L, R },
    key,
    log,
    picked,
  } = chart(t, { type: 'line', mode: null })
  log.length = 0
  event('down', px(1) - 12, py(1))
  event('up', px(1) + 12, py(1))
  const labels = log.filter((a) => a[0] === 'fillText' && ['a', 'b', 'c'].includes(a[1]))
  assert.deepEqual(
    labels.map(([, v, x]) => [v, x]),
    [['b', (L + R) / 2]],
  )
  assert.equal(key.children[1].hidden, false)
  event('down', L, 50)
  event('up', L, 50)
  assert.deepEqual(picked, [1])
  key.children[1].onclick()
  assert.equal(key.children[1].hidden, true)
})

test('Long freehand gestures stay bounded and respect group isolation', (t) => {
  const {
    event,
    axes: { px, py },
    graph,
    applied,
  } = chart(t, { focus: 'blue' })
  const x = px(1),
    y = py(1)
  event('down', x + 240, y)
  for (let i = 1; i <= 1200; i++) {
    const theta = (2 * Math.PI * i) / 1200
    event('move', x + 240 * Math.cos(theta), y + 260 * Math.sin(theta))
  }
  const points = graph.children.at(-1).children[0].points.split(' ')
  assert.ok(points.length > 50 && points.length <= 512)
  event('up', x + 240, y)
  assert.deepEqual(applied, [[[1], 'red']])
})
