// Group membership is indexed by source position, so dates need not be unique.
import { sourceIndex } from './data.js'

export const styles = {
  red: ['#de394c', 'Red', 'Rouge'],
  blue: ['#2256e0', 'Blue', 'Bleu'],
  gold: ['#b96500', 'Amber', 'Ambre'],
  purple: ['#8b35ce', 'Purple', 'Violet'],
  green: ['#078245', 'Green', 'Vert'],
}
export const groups = Object.keys(styles)
export const letter = (g) => String.fromCharCode(65 + groups.indexOf(g))
export const color = (id) => (groups.includes(id) ? styles[id][0] : '#415a6b')
const sessions = new WeakMap()
export function categories(rows, key) {
  const counts = new Map()
  for (const row of rows) {
    const v = row[key]
    if (v == null) continue
    counts.set(v, (counts.get(v) || 0) + 1)
    if (counts.size > groups.length) return []
  }
  if (counts.size < 2) return []
  return [...counts]
    .sort(([a], [b]) => String(a).localeCompare(String(b), 'en', { numeric: true }))
    .map(([value, n], i) => ({
      id: groups[i],
      value,
      n,
      label: (key + ' = ' + value).slice(0, 60),
    }))
}
export function selection(data) {
  const marks = (data.settings.highlights ??= {})
  const labels = (data.settings.groupNames ??= {})
  const session = sessions.get(data) || { mode: null, past: [], future: [], shape: 'box', focus: null }
  sessions.set(data, session)
  const group = (r) => {
    const i = sourceIndex(r)
    return i != null && groups.includes(marks[i]) ? marks[i] : null
  }
  function move(from, to) {
    const entry = from.pop()
    if (!entry) return false
    // Swap just the edited cells so undo and redo use one copy of each change.
    for (const pair of entry) {
      const [key, prior] = pair
      const bag = groups.includes(key) ? labels : marks
      pair[1] = bag[key] ?? null
      if (prior == null) delete bag[key]
      else bag[key] = prior
    }
    to.push(entry)
    session.focus = null
    return true
  }
  function commit(changes, names) {
    const delta = []
    for (const [i, target] of changes) {
      if (!Number.isInteger(i) || i < 0 || i >= data.rows.length || (marks[i] ?? null) === target) continue
      if (target !== null && !groups.includes(target)) throw Error('Unknown group')
      delta.push([i, marks[i] ?? null])
      if (target) marks[i] = target
      else delete marks[i]
    }
    if (names)
      for (const g of groups) {
        const target = names[g]?.trim().slice(0, 60) || null
        if (target === (labels[g] ?? null)) continue
        delta.push([g, labels[g] ?? null])
        if (target) labels[g] = target
        else delete labels[g]
      }
    if (delta.length) {
      session.future = []
      session.past.push(delta)
      while (
        session.past.length > 1 &&
        (session.past.length > 30 || session.past.reduce((n, d) => n + d.length, 0) > 250000)
      )
        session.past.shift()
    }
    return delta.length
  }
  function paint(rows, target = session.mode) {
    if (!target) return 0
    if (target !== 'erase' && !groups.includes(target)) throw Error('Unknown group')
    return commit(rows.map((row) => [sourceIndex(row), target === 'erase' ? null : target]))
  }
  function clear() {
    session.focus = null
    return commit(Object.keys(marks).map((i) => [Number(i), null]))
  }
  function assign(rows, key) {
    const list = categories(rows, key)
    // A new category legend must describe the complete worksheet.
    if (!list.length || rows.length !== data.rows.length) throw Error('Invalid categories')
    const map = new Map(list.map((item) => [item.value, item.id]))
    const names = Object.fromEntries(list.map((item) => [item.id, item.label]))
    session.focus = session.mode = null
    return commit(
      rows.map((row) => [sourceIndex(row), map.get(row[key]) ?? null]),
      names,
    )
  }
  return {
    session,
    marks,
    labels,
    group,
    paint,
    clear,
    assign,
    rename: (names) => commit([], names),
    undo: () => move(session.past, session.future),
    redo: () => move(session.future, session.past),
  }
}
