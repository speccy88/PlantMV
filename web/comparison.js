import { stats } from './data.js'

const finite = Number.isFinite

// Use one reference population for both groups, including other visible groups.
// Subtracting a fixed origin keeps the variance stable for large offsets.
function worksheetScale(rows, key) {
  let n = 0,
    center = 0,
    ss = 0,
    origin
  for (const row of rows) {
    const v = row[key]
    if (!finite(v)) continue
    origin ??= v
    const x = v - origin
    const d = x - center
    center += d / ++n
    ss += d * (x - center)
  }
  return { count: n, sd: n > 1 ? Math.sqrt(ss / (n - 1)) : null }
}

export function compareGroups(rows, keys, group, left, right) {
  if (left === right) throw Error('Choose distinct groups')
  const a = [],
    b = []
  for (const row of rows) {
    const id = group(row) ?? null
    if (id === left) a.push(row)
    if (id === right) b.push(row)
  }
  const output = keys.map((key) => {
    const first = stats(a.map((row) => row[key]))
    const second = stats(b.map((row) => row[key]))
    const { count, sd } = worksheetScale(rows, key)
    const both = first.n && second.n
    const delta = both ? first.mean - second.mean : null
    const medianDelta = both ? first.median - second.median : null
    const scaled = finite(delta) && sd > 0 && finite(sd) ? delta / sd : null
    return { key, first, second, count, sd, delta, medianDelta, scaled }
  })
  const rank = (x) => (finite(x.scaled) ? Math.abs(x.scaled) : -1)
  return output.sort((x, y) => rank(y) - rank(x))
}

export function renderComparison(ctx) {
  const { root, state, linked, rows, numeric, t, esc, fmt, data, table, csv } = ctx
  const find = (selector) => root.querySelector(selector)
  const label = (id) => esc(linked.name(id))
  const color = (id) => (id === null ? '#61788a' : linked.color(id))
  const dot = (id) => '<i class="dot" style="background:' + color(id) + '"></i>'
  const unit = (key) => data.meta?.[key]?.unit || ''
  const sdText = t('Worksheet SD', 'Écart-type de la feuille')
  const mean = t('Mean', 'Moyenne'),
    median = t('Median', 'Médiane')
  const missing = t('Missing', 'Manquantes')
  const variable = t('Variable', 'Variable')
  const group = t('Group', 'Groupe')
  const comparison = t('Comparison', 'Comparaison'),
    reference = t('Reference', 'Référence')
  const format = (value, decimals = 3) => (finite(value) ? fmt(value, decimals) : '—')
  const signed = (value) => (value > 0 ? '+' : '') + format(value)
  const heading = t('Group selection', 'Sélection des groupes')
  const trendLabel = t('Open in Trends', 'Ouvrir dans Tendances')
  const buttons = new Map()
  const frame = document.createElement('div')
  frame.className = 'stack'
  root.replaceChildren(frame)

  function refresh() {
    const counts = new Map([...linked.groups, null].map((id) => [id, 0]))
    for (const row of rows) {
      const id = linked.group(row) ?? null
      counts.set(id, (counts.get(id) || 0) + 1)
    }
    const available = [...counts.keys()].filter((id) => counts.get(id))
    if (available.length < 2) {
      frame.innerHTML =
        '<section class="panel stack"><h2>' +
        heading +
        '</h2><div class="notice">' +
        t(
          'Select By category above to assign colours to categories, or use By value to mark part of the worksheet. Compare two colours or a colour with the unmarked rows. Each group needs at least one visible row.',
          'Sélectionnez Par catégorie pour attribuer des couleurs aux catégories ou Par valeur pour marquer une partie des lignes. Comparez deux couleurs ou une couleur aux lignes sans couleur. Chaque groupe doit contenir au moins une ligne visible.',
        ) +
        '</div><div class="row"><button data-trends>' +
        t('Mark rows in Trends', 'Surligner dans Tendances') +
        '</button></div></section>'
      find('[data-trends]').onclick = () => ctx.go('trends')
      return
    }

    const savedPair =
      available.includes(state.left) && available.includes(state.right) && state.left !== state.right
    const first = savedPair ? state.left : (available[1] ?? available[0])
    const second = savedPair ? state.right : available[1] === null ? null : available[0]
    const options = (value) =>
      available
        .map(
          (id, i) =>
            '<option value="' +
            i +
            '"' +
            (id === value ? ' selected' : '') +
            '>' +
            label(id) +
            ' · ' +
            fmt(counts.get(id), 0) +
            '</option>',
        )
        .join('')
    const choice = (side, id) =>
      '<label style="flex:1 1 150px"><span>' +
      dot(id) +
      side +
      '</span><select data-group="' +
      side +
      '">' +
      options(id) +
      '</select></label>'
    const results = compareGroups(rows, numeric, linked.group, first, second)
    const scale = results.reduce((m, v) => Math.max(m, Math.abs(v.scaled ?? 0)), 0) || 1
    const display = (id, side) => dot(id) + side + ' · ' + label(id)
    const title = t('Mean difference', 'Différence de moyennes')
    const units = t('Original units', 'Unités d’origine')
    const rankLabel = t('Ranked differences', 'Classement des écarts')
    const compared = counts.get(first) + counts.get(second)
    frame.innerHTML =
      '<section class="panel stack"><div class="controls">' +
      choice(comparison, first) +
      '<button data-swap title="' +
      t('Swap groups', 'Inverser les groupes') +
      '">⇄ ' +
      t('Swap', 'Inverser') +
      '</button>' +
      choice(reference, second) +
      '<button data-export>' +
      t('Comparison', 'Comparaison') +
      ' ↓ CSV</button></div>' +
      '<div class="hint">' +
      fmt(compared, 0) +
      ' / ' +
      fmt(rows.length, 0) +
      ' ' +
      t(
        'visible rows in these groups. Each difference is the comparison mean minus the reference mean, divided by the sample standard deviation of all visible rows for that variable. Missing values are omitted separately for each variable.',
        'lignes visibles dans ces groupes. Chaque écart correspond à la moyenne du groupe de comparaison moins celle du groupe de référence, divisée par l’écart-type de l’échantillon de toutes les lignes visibles pour cette variable. Les valeurs manquantes sont exclues séparément pour chaque variable.',
      ) +
      '</div></section><div class="grid2"><section class="panel stack"><h2>' +
      rankLabel +
      '</h2>' +
      '<div class="row" style="justify-content:space-between;font-size:12px;overflow-wrap:anywhere"><span>' +
      dot(second) +
      t('Higher in reference', 'Référence plus élevée') +
      '</span><span>' +
      dot(first) +
      t('Higher in comparison', 'Comparaison plus élevée') +
      '</span></div>' +
      '<div class="scroll" role="group" aria-label="' +
      rankLabel +
      '" data-rank></div>' +
      '<div class="hint">' +
      t(
        'Select a variable to compare distributions. A dash indicates zero variability or insufficient observations.',
        'Sélectionnez une variable pour comparer les distributions. Un tiret indique une variabilité nulle ou des observations insuffisantes.',
      ) +
      '</div></section><section class="panel stack" data-detail></section></div>' +
      '<section class="panel stack"><h2>' +
      units +
      '</h2><div class="row" style="overflow-wrap:anywhere"><span>' +
      display(first, comparison) +
      '</span><span>' +
      display(second, reference) +
      '</span></div>' +
      '<div data-summary></div><div class="hint">' +
      t(
        'Counts include only observed values. Differences are descriptive. Group selection, operating conditions and repeated measurements may affect the ranking.',
        'Les effectifs ne comprennent que les valeurs observées. Les écarts sont descriptifs. La sélection des groupes, les conditions de fonctionnement et les mesures répétées peuvent influencer le classement.',
      ) +
      '</div></section>'
    const swap = () => {
      state.left = second
      state.right = first
      refresh()
    }
    find('[data-swap]').onclick = swap
    for (const select of frame.querySelectorAll('[data-group]')) {
      select.onchange = () => {
        const value = available[Number(select.value)]
        const isA = select.dataset.group === comparison
        if (value === (isA ? second : first)) return swap()
        state.left = isA ? value : first
        state.right = isA ? second : value
        refresh()
      }
    }
    const rank = find('[data-rank]')
    const detail = find('[data-detail]')
    buttons.clear()
    for (const result of results) {
      const { key, scaled } = result
      const button = document.createElement('button')
      button.type = 'button'
      button.style.cssText =
        'display:grid;width:100%;grid-template-columns:minmax(0,1fr) minmax(65px,1.3fr) 54px;align-items:center;text-align:left;padding:7px 6px;border:1px solid transparent;font-variant-numeric:tabular-nums'
      const width = (Math.abs(scaled ?? 0) / scale) * 50
      const bar = finite(scaled)
        ? '<span style="position:absolute;height:12px;top:4px;border-radius:2px;left:' +
          (scaled < 0 ? 50 - width : 50) +
          '%;width:' +
          width +
          '%;background:' +
          color(scaled < 0 ? second : first) +
          '"></span>'
        : ''
      button.innerHTML =
        '<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">' +
        esc(key) +
        '</span><span style="position:relative;height:20px;background:linear-gradient(90deg,transparent calc(50% - .5px),#95a7b7 calc(50% - .5px),#95a7b7 calc(50% + .5px),transparent calc(50% + .5px))">' +
        bar +
        '</span><span style="text-align:right;font-size:12px">' +
        signed(scaled) +
        '</span>'
      button.title = key + ' · ' + signed(scaled) + ' ' + t('SD', 'écarts-types')
      button.onclick = () => {
        selectVariable(result)
        if (detail.getBoundingClientRect().top >= window.innerHeight)
          detail.scrollIntoView({ block: 'center' })
      }
      buttons.set(key, button)
      rank.append(button)
    }
    function selectVariable(result) {
      const { key, delta, medianDelta, first: a, second: b } = result
      state.variable = key
      for (const [k, button] of buttons) {
        button.setAttribute('aria-pressed', String(k === key))
        button.style.background = k === key ? '#e9f6f4' : ''
        button.style.borderColor = k === key ? '#80bdb9' : 'transparent'
      }
      const nonempty = [a, b].filter((s) => s.n)
      const min = Math.min(...nonempty.map((s) => s.min))
      const max = Math.max(...nonempty.map((s) => s.max))
      const pos = (v) => (max > min ? 2 + (96 * (v - min)) / (max - min) : 50)
      const rect = (side, id, s) => {
        const caption =
          '<div style="overflow-wrap:anywhere">' + display(id, side) + ' · n = ' + fmt(s.n, 0) + '</div>'
        if (!s.n) return caption + '<span class="hint">' + t('No measurements', 'Aucune mesure') + '</span>'
        const mark = (x, y, h, w = 2) =>
          '<line x1="' +
          pos(x) +
          '%" x2="' +
          pos(x) +
          '%" y1="' +
          y +
          '" y2="' +
          (y + h) +
          '" stroke-width="' +
          w +
          '"/>'
        return (
          caption +
          '<svg style="width:100%;height:44px" role="img" aria-label="' +
          label(id) +
          ' · ' +
          median +
          ' ' +
          format(s.median) +
          '"><g stroke="' +
          color(id) +
          '" fill="' +
          color(id) +
          '">' +
          '<line x1="' +
          pos(s.min) +
          '%" x2="' +
          pos(s.max) +
          '%" y1="22" y2="22" stroke-width="1.5"/>' +
          mark(s.min, 14, 16) +
          mark(s.max, 14, 16) +
          '<rect x="' +
          pos(s.q1) +
          '%" y="9" width="' +
          (pos(s.q3) - pos(s.q1)) +
          '%" height="26" rx="2" fill-opacity=".2" stroke-width="1.5"/>' +
          mark(s.median, 8, 28, 3) +
          '</g></svg>'
        )
      }
      const unitText = unit(key) ? ' (' + esc(unit(key)) + ')' : ''
      detail.innerHTML =
        '<div class="row"><h2 style="overflow-wrap:anywhere">' +
        esc(key) +
        unitText +
        '</h2><button data-trend>' +
        trendLabel +
        '</button></div><div class="row"><strong>' +
        title +
        ' ' +
        signed(delta) +
        '</strong><span class="hint">' +
        t('Median difference', 'Différence de médianes') +
        ' ' +
        signed(medianDelta) +
        '</span></div><div>' +
        rect(comparison, first, a) +
        rect(reference, second, b) +
        '<div class="hint" style="display:flex;justify-content:space-between"><span>' +
        format(min) +
        '</span><span>' +
        format(max) +
        '</span></div></div><div class="hint">' +
        t(
          'Boxes span the middle 50% of values. The vertical line marks the median. Whiskers reach the minimum and maximum on a common scale.',
          'Les boîtes délimitent les 50 % centraux des valeurs. Le trait vertical indique la médiane. Les moustaches atteignent le minimum et le maximum sur une échelle commune.',
        ) +
        '</div><div data-quartiles></div>'
      table(
        find('[data-quartiles]'),
        [a, b].map((s, i) => ({
          [group]: i ? reference : comparison,
          [mean]: s.mean,
          Min: s.min,
          Q1: s.q1,
          [median]: s.median,
          Q3: s.q3,
          Max: s.max,
          [missing]: s.missing,
        })),
      )
      find('[data-trend]').onclick = () => {
        const trend = (data.settings.trends ??= {})
        trend.variable = key
        trend.keys = [key]
        trend.standard = false
        trend.stacked = false
        ctx.go('trends')
      }
    }
    const preferred = data.example && results.find((r) => r.key === 'kwh_t' && finite(r.scaled))
    if (results.length)
      selectVariable(results.find((r) => r.key === state.variable) || preferred || results[0])
    const summary = results.map((r) => ({
      [variable]: r.key,
      [t('Unit', 'Unité')]: unit(r.key),
      [mean + ' · ' + comparison]: r.first.mean,
      [mean + ' · ' + reference]: r.second.mean,
      ['Δ ' + mean]: r.delta,
      ['n · ' + comparison]: r.first.n,
      ['n · ' + reference]: r.second.n,
      [median + ' · ' + comparison]: r.first.median,
      [median + ' · ' + reference]: r.second.median,
      ['Δ ' + median]: r.medianDelta,
      [missing + ' · ' + comparison]: r.first.missing,
      [missing + ' · ' + reference]: r.second.missing,
      [sdText]: r.sd,
      [t('Standardized Δ', 'Δ standardisé')]: r.scaled,
    }))
    table(find('[data-summary]'), summary, summary.length)
    find('[data-export]').onclick = () =>
      csv(
        'PlantMV-comparison.csv',
        summary.map((row, i) => ({
          [group + ' · ' + comparison]: linked.name(first),
          [group + ' · ' + reference]: linked.name(second),
          [t('Comparison colour', 'Couleur de comparaison')]: color(first),
          [t('Reference colour', 'Couleur de référence')]: color(second),
          [t('Worksheet n', 'Effectif de la feuille')]: results[i].count,
          ...row,
        })),
      )
  }
  linked.track(frame, refresh)
}
