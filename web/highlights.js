import { sourceIndex, instant } from './data.js'
import { groups, styles, selection, letter, color } from './groups.js'
import { groupDialogs } from './group-dialogs.js'
export { groups, selection } from './groups.js'

export function createHighlights(ctx, dialog, modal, route) {
  const { data, rows, t, fmt, csv, esc, root, columns, numeric, time } = ctx
  const manager = selection(data)
  const { session, marks, labels, group, paint, undo, redo, clear } = manager
  const name = (id) =>
    groups.includes(id)
      ? labels[id]
        ? letter(id) + ' · ' + labels[id]
        : t(styles[id][1], styles[id][2])
      : t('Unmarked', 'Sans couleur')
  const shape = () => session.shape
  const focus = () => session.focus
  const mode = () => session.mode
  const active = () => (groups.includes(session.mode) ? session.mode : null)
  const subscribers = new Map()
  function track(el, callback) {
    subscribers.set(el, callback)
    callback()
  }
  function refresh() {
    for (const [el, callback] of subscribers) {
      if (!el.isConnected) subscribers.delete(el)
      else callback()
    }
  }
  function apply(items, target = mode()) {
    const n = paint(items, target)
    if (n) refresh()
    return n
  }
  const api = { time, groups, name, color, group, track, active, mode, apply, sourceIndex, shape, focus }
  if (!['overview', 'data', 'trends', 'corr', 'compare', 'pca', 'models', 'monitor'].includes(route))
    return api
  const panel = document.createElement('section')
  panel.className = 'brush-panel'
  panel.setAttribute('aria-label', t('Linked highlights', 'Sélections liées'))
  root.before(panel)
  panel.innerHTML = `<div class="brush-tools">
    <strong>${t('Highlight', 'Surligner')}</strong>
    <button type="button" data-mode="">${t('Inspect', 'Explorer')}</button>
    ${groups.map((g, i) => `<button type="button" class="swatch" data-mode="${g}" aria-label="${esc(name(g))}" title="${esc(name(g))}" style="--swatch:${color(g)}"><i>${String.fromCharCode(i + 65)}</i><span></span></button>`).join('')}
    <button type="button" data-mode="erase">${t('Erase', 'Effacer')}</button>
    <button type="button" data-match>${t('By value', 'Par valeur')}</button>
    <button type="button" data-category>${t('By category', 'Par catégorie')}</button>
    <button type="button" data-manage>${t('Groups', 'Groupes')}</button>
    <span class="spacer"></span><span class="hint" role="status" data-count></span>
    <button type="button" data-undo>${t('Undo', 'Annuler')}</button>
    <button type="button" data-redo>${t('Redo', 'Rétablir')}</button>
    <button type="button" data-clear>${t('Clear all', 'Tout effacer')}</button>
    <button type="button" data-download title="${t('Export highlighted rows', 'Exporter la sélection')}">CSV</button>
    </div>
    <div class="linked-legend" hidden></div>
    <div class="brush-tools brush-detail">
      <button type="button" data-unfocus hidden></button>
      ${['pca', 'corr', 'models'].includes(route) ? '<button type="button" data-shape aria-pressed="false" hidden>Lasso</button>' : ''}
      <span class="brush-tip" hidden></span>
    </div>`
  const find = (s) => panel.querySelector(s)
  panel.querySelectorAll('[data-mode]').forEach(
    (b) =>
      (b.onclick = () => {
        session.mode = b.dataset.mode === session.mode ? null : b.dataset.mode || null
        refresh()
      }),
  )
  const { byCategory, manage } = groupDialogs(ctx, dialog, modal, manager, refresh)
  find('[data-category]').onclick = byCategory
  find('[data-manage]').onclick = manage
  find('[data-redo]').onclick = () => {
    redo()
    refresh()
  }
  find('[data-unfocus]').onclick = () => {
    session.focus = null
    refresh()
  }
  const shapeButton = find('[data-shape]')
  if (shapeButton)
    shapeButton.onclick = () => {
      session.shape = shape() === 'lasso' ? 'box' : 'lasso'
      refresh()
    }
  find('[data-undo]').onclick = () => {
    undo()
    refresh()
  }
  find('[data-clear]').onclick = () => {
    clear()
    refresh()
  }
  find('[data-download]').onclick = () => {
    const records = Object.keys(marks)
      .map(Number)
      .filter((i) => data.rows[i] && groups.includes(marks[i]))
      .map((i) => ({
        ...Object.fromEntries(data.columns.map((k) => ['X · ' + k, data.rows[i][k]])),
        [t('Source row', 'Ligne source')]: i + 1,
        [t('Group', 'Groupe')]: name(marks[i]),
        [t('Colour', 'Couleur')]: color(marks[i]),
      }))
    csv('PlantMV-highlights.csv', records)
  }
  track(panel, () => {
    const counts = new Map(groups.map((g) => [g, 0]))
    for (const g of Object.values(marks)) if (counts.has(g)) counts.set(g, counts.get(g) + 1)
    const total = Array.from(counts.values()).reduce((a, b) => a + b, 0)
    const visible = total ? rows.reduce((n, r) => n + Number(!!group(r)), 0) : 0
    panel.querySelectorAll('[data-mode]').forEach((b) => {
      const g = b.dataset.mode
      b.setAttribute('aria-pressed', String((mode() || '') === g))
      if (groups.includes(g)) b.querySelector('span').textContent = counts.get(g) ? fmt(counts.get(g)) : ''
    })
    find('[data-count]').textContent =
      (visible !== total ? fmt(visible) + ' / ' : '') + fmt(total) + ' ' + t('marked', 'marquées')
    if (focus() && !counts.get(focus())) session.focus = null
    const unfocus = find('[data-unfocus]')
    unfocus.hidden = !focus()
    unfocus.textContent = name(focus()) + ' · ' + t('Show all', 'Tout afficher') + ' ×'
    const legend = find('.linked-legend')
    const named = groups.filter((g) => labels[g] && counts.get(g))
    legend.hidden = named.length === 0
    legend.innerHTML = named
      .map((g) => `<span><i class="dot" style="background:${color(g)}"></i>${esc(name(g))}</span>`)
      .join('')
    if (shapeButton) {
      shapeButton.hidden = !mode()
      shapeButton.setAttribute('aria-pressed', String(shape() === 'lasso'))
    }
    for (const g of groups) {
      const swatch = find('[data-mode="' + g + '"]')
      swatch.title = name(g)
      swatch.setAttribute('aria-label', name(g))
    }
    find('[data-redo]').disabled = !session.future.length
    find('[data-undo]').disabled = !session.past.length
    find('[data-clear]').disabled = find('[data-download]').disabled = !total
    const tip = find('.brush-tip')
    tip.hidden = !mode() || route === 'compare'
    tip.textContent =
      (active() ? name(active()) : t('Erase', 'Effacer')) +
      ' · ' +
      (shapeButton && shape() === 'lasso'
        ? t('Trace around the points to select them.', 'Entourez les points à sélectionner.')
        : route === 'data'
          ? t(
              'Select a row. Shift-click a second row to mark a range.',
              'Sélectionnez une ligne. Maj-clic sur la seconde pour marquer une plage.',
            )
          : t(
              'Tap a point or drag across a trend or scatter plot. Choose Inspect to zoom a trend.',
              'Touchez un point ou glissez sur une courbe ou un nuage. Choisissez Explorer pour agrandir une courbe.',
            ))
  })
  find('[data-match]').onclick = () => {
    const ops = [
      ['range', t('Between (inclusive)', 'Entre (inclus)')],
      ['eq', '='],
      ['lo', '≤'],
      ['hi', '≥'],
      ['empty', t('Missing', 'Manquant')],
    ]
    dialog(
      t('Highlight by value', 'Surligner par valeur'),
      `<form class="stack">
      <label>${t('Variable', 'Variable')}<select name="variable">${columns.map((k, i) => `<option value="${i}" ${k === (numeric.includes('grade') ? 'grade' : numeric[0]) ? 'selected' : ''}>${esc(k)}</option>`).join('')}</select></label>
      <label>${t('Condition', 'Condition')}<select name="comparison">${ops.map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
      <div class="controls"><label><span></span><input name="a" required step="any"></label><label>${t('Through', 'Jusqu’à')}<input name="b" required step="any"></label></div>
      <label>${t('Colour', 'Couleur')}<select name="brush">${groups.map((g) => `<option value="${g}" ${active() === g ? 'selected' : ''}>${esc(name(g))}</option>`).join('')}<option value="erase">${t('Erase', 'Effacer')}</option></select></label>
      <p class="hint">${t('Only rows in the filtered worksheet will change. A new colour replaces the previous one.', 'Seules les lignes de la feuille filtrée changent. La nouvelle couleur remplace la précédente.')}</p>
      <div class="row"><b role="status"></b><span class="spacer"></span><button class="primary">${t('Apply', 'Appliquer')}</button></div></form>`,
    )
    const form = modal.querySelector('form'),
      f = form.elements
    let match = []
    function preview() {
      const k = columns[+f.variable.value]
      const type = k === time ? 'datetime-local' : numeric.includes(k) ? 'number' : 'text'
      f.a.type = f.b.type = type
      if (type === 'text' && !['eq', 'empty'].includes(f.comparison.value)) f.comparison.value = 'eq'
      for (const option of f.comparison.options)
        option.disabled = type === 'text' && !['eq', 'empty'].includes(option.value)
      const op = f.comparison.value
      f.a.disabled = f.a.parentElement.hidden = op === 'empty'
      f.b.disabled = f.b.parentElement.hidden = op !== 'range'
      f.a.previousElementSibling.textContent =
        (op === 'range' ? t('From', 'De') : t('Value', 'Valeur')) + (k === time ? ' UTC' : '')
      const convert = (v) => (k === time ? instant(v) : type === 'number' ? Number(v) : v)
      const a = convert(f.a.value),
        b = convert(f.b.value)
      match = !form.checkValidity()
        ? []
        : rows.filter((r) => {
            if (op === 'empty') return r[k] == null
            if (r[k] == null) return false
            const value = convert(r[k])
            return op === 'eq'
              ? value === a
              : op === 'lo'
                ? value <= a
                : op === 'hi'
                  ? value >= a
                  : value >= a && value <= b
          })
      form.querySelector('[role=status]').textContent =
        fmt(match.length) + ' ' + t('matching rows', 'lignes correspondantes')
      form.querySelector('button').disabled = !match.length
    }
    form.oninput = preview
    form.onchange = preview
    form.onsubmit = (e) => {
      e.preventDefault()
      preview()
      if (match.length) {
        session.mode = f.brush.value
        paint(match)
        modal.close()
        refresh()
      }
    }
    preview()
  }
  return api
}
