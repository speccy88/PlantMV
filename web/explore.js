import { mountLags } from './lag.js'
import { icon } from './icons.js'
import { palette } from './charts.js'
import { stats, association, instant, validKey } from './data.js'
const $ = (s) => document.querySelector(s)
const all = (s) => [...document.querySelectorAll(s)]
const options = (ctx, keys, selected) =>
  keys
    .map(
      (k) =>
        `<option value="${ctx.esc(k)}" ${(Array.isArray(selected) ? selected.includes(k) : k === selected) ? 'selected' : ''}>${ctx.esc(k)}</option>`,
    )
    .join('')
const select = (ctx, id, label, keys, selected, extra = '') =>
  `<label>${label}<select id="${id}" ${extra}>${options(ctx, keys, selected)}</select></label>`
const summary = (ctx, keys, rows) =>
  keys.map((k) => {
    const { n, mean, sd, missing, min, q1, median, q3, max } = stats(rows.map((r) => r[k])),
      { t } = ctx
    return {
      [t('Variable', 'Variable')]: k,
      N: n,
      [t('Missing', 'Manquantes')]: missing,
      [t('Mean', 'Moyenne')]: mean,
      [t('Std. dev.', 'Écart type')]: sd,
      Min: min,
      Q1: q1,
      [t('Median', 'Médiane')]: median,
      Q3: q3,
      Max: max,
    }
  })
const measures = ({ data, numeric }) =>
  data.example
    ? ['power_mw', 'kwh_t', 'load', 'vibration'].filter((k) => numeric.includes(k))
    : numeric.slice(0, 4)
function spark(values, i) {
  const a = values.filter(Number.isFinite)
  if (!a.length) return ''
  const n = Math.min(a.length, 60)
  const bins = Array.from({ length: n }, (_, j) => {
    const w = a.slice(Math.floor((j * a.length) / n), Math.floor(((j + 1) * a.length) / n))
    return w.reduce((s, x) => s + x, 0) / w.length
  })
  const min = Math.min(...bins),
    range = Math.max(...bins) - min || 1
  const path = bins
    .map(
      (x, j) =>
        (j ? 'L' : 'M') +
        ((j * 220) / (n - 1 || 1)).toFixed(1) +
        ' ' +
        (31 - (27 * (x - min)) / range).toFixed(1),
    )
    .join(' ')
  return `<svg viewBox="0 0 220 36" preserveAspectRatio="none" class="spark" aria-hidden="true"><defs><linearGradient id="s${i}" x2="0" y2="1"><stop stop-color="${palette[i]}" stop-opacity=".24"/><stop offset="1" stop-color="${palette[i]}" stop-opacity=".015"/></linearGradient></defs><path d="${path} V36H0Z" fill="url(#s${i})"/><path d="${path}" stroke="${palette[i]}" stroke-width="1.6" fill="none" vector-effect="non-scaling-stroke"/></svg>`
}
export function renderOverview(ctx) {
  const { root, data, t, esc, fmt, rows, numeric, time, state: s, go, line, hist, table } = ctx
  const keys = measures(ctx)
  if (!keys.length) keys.push(...numeric.slice(0, 4))
  const labels = data.example
    ? {
        power_mw: [t('Power', 'Puissance'), 'MW'],
        kwh_t: [t('Specific energy', 'Énergie spécifique'), 'kWh/t'],
        load: [t('Process load', 'Charge'), ''],
        vibration: [t('Vibration', 'Vibration'), ''],
      }
    : Object.create(null)
  const label = (k) => data.meta[k]?.label || labels[k]?.[0] || k
  const unit = (k) => data.meta[k]?.unit || labels[k]?.[1] || ''
  if (!numeric.includes(s.key)) s.key = keys[0]
  const k = s.key,
    idx = Math.max(0, keys.indexOf(k))
  const cutoff = time && s.days ? instant(rows.findLast((r) => r[time])?.[time]) - 86400000 * s.days : NaN
  const sample = Number.isFinite(cutoff) ? rows.filter((r) => instant(r[time]) > cutoff) : rows
  const values = sample.map((r) => r[k])
  const st = stats(values)
  root.innerHTML = `<div class="stack">
    <div class="metrics kpis">${keys
      .map((key, i) => {
        const a = sample.map((r) => r[key])
        return `<button class="metric ${key === k ? 'selected' : ''}" data-metric="${i}"><span><i class="dot" style="background:${palette[i]}"></i>${esc(label(key))}</span><strong>${fmt(stats(a).mean)} <small>${esc(unit(key))}</small></strong>${spark(a, i)}</button>`
      })
      .join('')}</div>
    <div class="split">
      <section class="panel"><div class="row"><h2>${t('Process trend', 'Tendance du procédé')}</h2>
      ${time ? `<div class="tabs">${[1, 7, 0].map((d, i) => `<button class="${(s.days || 0) === d ? 'active' : ''}" data-days="${d}">${['24 h', t('7 days', '7 jours'), t('All', 'Tout')][i]}</button>`).join('')}</div>` : ''}</div>
      <div id="trace"></div><div class="row"><span class="hint">${t('Cards show averages', 'Les fiches indiquent les moyennes')} · ${fmt(sample.length)} ${t('rows', 'lignes')}</span><div class="spacer"></div><button class="plain" id="compare">${t('Compare trends', 'Comparer')} ${icon('open', 14)}</button></div></section>
      <section class="panel"><div class="row"><h2>${t('Distribution', 'Distribution')}</h2><select id="measure" aria-label="Variable">${options(ctx, numeric, k)}</select></div>
      <div id="dist"></div>
      <div class="row" style="justify-content:space-between">${[
        ['Min', st.min],
        [t('Median', 'Médiane'), st.median],
        ['Max', st.max],
      ]
        .map(([a, v]) => `<div><span class="hint">${a}</span><br><b>${fmt(v)}</b></div>`)
        .join('')}</div></section>
    </div>
    <section class="panel stack"><div class="row"><h2>${t('Variable summary', 'Résumé des variables')}</h2><button class="plain" id="openData">${t('Open worksheet', 'Ouvrir la feuille')} ${icon('open', 14)}</button></div><div id="summary"></div></section>
    ${data.example ? `<p class="hint">${t('This example uses simulated process measurements.', 'Cet exemple utilise des mesures de procédé simulées.')}</p>` : ''}</div>`
  const stride = Math.ceil(values.length / 460)
  const series = [],
    ticks = []
  for (let i = 0; i < values.length; i += stride) {
    const part = values.slice(i, i + stride)
    series.push(part.every(Number.isFinite) ? part.reduce((a, b) => a + b, 0) / part.length : null)
    ticks.push(time ? sample[i][time] : i + 1)
  }
  const suffix = stride > 1 ? ' · ' + stride + t('-row mean', ' lignes par moyenne') : ''
  line(
    $('#trace'),
    [
      {
        name: label(k) + (unit(k) ? ' (' + unit(k) + ')' : '') + suffix,
        values: series,
        color: palette[idx],
      },
    ],
    ticks,
    {
      area: true,
      height: 252,
      width: 2,
      rows: series.map((_, i) => sample.slice(i * stride, (i + 1) * stride)),
    },
  )
  hist($('#dist'), values, { height: 226, color: palette[(idx + 1) % 4] })
  table($('#summary'), summary(ctx, [...new Set([...keys, ...numeric])], sample))
  all('[data-metric]').forEach(
    (b) =>
      (b.onclick = () => {
        s.key = keys[+b.dataset.metric]
        renderOverview(ctx)
      }),
  )
  all('[data-days]').forEach(
    (b) =>
      (b.onclick = () => {
        s.days = +b.dataset.days
        renderOverview(ctx)
      }),
  )
  $('#measure').onchange = (e) => {
    s.key = e.target.value
    renderOverview(ctx)
  }
  $('#openData').onclick = () => go('data')
  $('#compare').onclick = () => {
    data.settings.trends = { keys: [...new Set([k, ...keys])].slice(0, 3), standard: true }
    go('trends')
  }
}
export function renderData(ctx) {
  const { root, t, esc, fmt, rows, columns, numeric, time, data, state: s, csv, refresh } = ctx
  s.page ??= 0
  root.innerHTML = `<div class="stack"><section class="panel stack">
    <div class="row"><h2>${t('Observations', 'Observations')}</h2><input type="search" id="search" placeholder="${t('Search rows', 'Rechercher')}" value="${esc(s.q)}"><button id="export">${icon('download', 16)} CSV</button></div>
    <div id="sheet" class="scroll"></div>
    <div class="row"><span id="position" class="hint"></span><div class="spacer"></div><button id="prev">${t('Previous', 'Précédent')}</button><button id="next">${t('Next', 'Suivant')}</button></div></section>
    <section class="panel stack"><h2>${t('Variable dictionary', 'Dictionnaire de variables')}</h2>
    <div class="controls">${select(ctx, 'field', t('Column', 'Colonne'), columns, columns[0])}<label>${t('Display name', 'Nom affiché')}<input id="alias"></label><label>${t('Unit', 'Unité')}<input id="unit"></label><button id="record">${t('Apply', 'Appliquer')}</button></div>
    <div id="dictionary"></div>
    <div class="controls">${select(ctx, 'time', t('Time column (UTC)', 'Colonne temporelle (UTC)'), ['', ...data.columns.filter((k) => data.rows.some((r) => r[k] != null) && data.rows.every((r) => r[k] == null || Number.isFinite(instant(r[k]))))], time)}
    <span class="hint">${t('Use ISO 8601. A blank selection keeps source order.', 'Utilisez ISO 8601. Une sélection vide conserve l’ordre source.')}</span></div></section></div>`
  let shown = [],
    anchor = null
  function page() {
    const q = s.q?.toLowerCase()
    const focused = ctx.linked.focus()
    const subset = focused ? rows.filter((r) => ctx.linked.group(r) === focused) : rows
    const filtered = q
      ? subset.filter((r) =>
          columns.some((k) =>
            String(r[k] ?? '')
              .toLowerCase()
              .includes(q),
          ),
        )
      : [...subset]
    if (columns.includes(s.sort))
      filtered.sort((a, b) => {
        const x = a[s.sort],
          y = b[s.sort]
        return x === y ? 0 : x == null ? 1 : y == null ? -1 : (x > y ? 1 : -1) * (s.desc ? -1 : 1)
      })
    const max = Math.max(0, Math.ceil(filtered.length / 100) - 1)
    s.page = Math.min(s.page, max)
    $('#sheet').innerHTML =
      `<table><thead><tr>${columns.map((k, i) => `<th><button data-sort="${i}">${esc(k)} ${s.sort === k ? (s.desc ? '↓' : '↑') : ''}</button></th>`).join('')}</tr></thead>
      <tbody>${filtered
        .slice(100 * s.page, 100 * s.page + 100)
        .map(
          (r) =>
            `<tr>${columns.map((k) => `<td title="${esc(r[k])}">${esc(fmt(r[k], 6))}</td>`).join('')}</tr>`,
        )
        .join('')}</tbody></table>`
    anchor = null
    shown = filtered.slice(100 * s.page, 100 * s.page + 100)
    all('#sheet tbody tr').forEach((tr, i) => {
      tr.onclick = (e) => {
        if (!ctx.linked.mode()) return
        const from = e.shiftKey && anchor != null ? anchor : i
        ctx.linked.apply(shown.slice(Math.min(i, from), Math.max(i, from) + 1))
        anchor = i
      }
    })
    decorate()
    $('#sheet').scrollTop = 0
    $('#position').textContent =
      fmt(filtered.length) + ' ' + t('rows', 'lignes') + ' · Page ' + (s.page + 1) + ' / ' + (max + 1)
    $('#prev').disabled = !s.page
    $('#next').disabled = s.page >= max
    $('#export').onclick = () => csv('PlantMV-worksheet.csv', filtered)
    all('[data-sort]').forEach(
      (b) =>
        (b.onclick = () => {
          const k = columns[+b.dataset.sort]
          s.desc = k === s.sort ? !s.desc : false
          s.sort = k
          s.page = 0
          page()
        }),
    )
  }
  function decorate() {
    all('#sheet tbody tr').forEach((tr, i) => {
      const g = ctx.linked.group(shown[i])
      tr.style.background = g ? ctx.linked.color(g) + '1e' : ''
      tr.style.boxShadow = g ? 'inset 4px 0 ' + ctx.linked.color(g) : ''
      tr.style.cursor = ctx.linked.mode() ? 'crosshair' : ''
      tr.dataset.group = g || ''
    })
  }
  let lastFocus = ctx.linked.focus()
  ctx.linked.track($('#sheet'), () => {
    const next = ctx.linked.focus()
    if (next !== lastFocus || next) {
      if (next !== lastFocus) s.page = 0
      lastFocus = next
      page()
    } else decorate()
  })
  $('#prev').onclick = () => {
    s.page--
    page()
  }
  $('#next').onclick = () => {
    s.page++
    page()
  }
  $('#search').oninput = (e) => {
    s.page = 0
    s.q = e.target.value
    page()
  }
  const field = () => $('#field').value
  $('#field').onchange = () => {
    $('#alias').value = data.meta[field()]?.label || ''
    $('#unit').value = data.meta[field()]?.unit || ''
  }
  $('#field').onchange()
  $('#record').onclick = () => {
    data.meta[field()] = { label: $('#alias').value.trim(), unit: $('#unit').value.trim() }
    dictionary()
  }
  $('#time').onchange = (e) => {
    data.time = e.target.value || null
    refresh()
  }
  function dictionary() {
    ctx.table(
      $('#dictionary'),
      columns.map((k) => ({
        [t('Column', 'Colonne')]: k,
        Type:
          k === time
            ? 'UTC'
            : numeric.includes(k)
              ? t('Numeric', 'Numérique')
              : t('Text / mixed', 'Texte / mixte'),
        [t('Display name', 'Nom affiché')]: data.meta[k]?.label,
        [t('Unit', 'Unité')]: data.meta[k]?.unit,
        [t('Missing', 'Manquantes')]: rows.filter((r) => r[k] == null).length,
        [t('Distinct', 'Valeurs distinctes')]: new Set(rows.map((r) => r[k]).filter((x) => x != null)).size,
      })),
      columns.length,
    )
  }
  dictionary()
  page()
}
export function renderPrepare(ctx) {
  const { root, t, esc, columns, numeric, data, refresh, toast, time } = ctx
  const ops = {
    lag: t('Lag', 'Retard'),
    delta: t('Difference', 'Différence'),
    mean: t('Trailing mean', 'Moyenne mobile'),
    fill: t('Linear interpolation', 'Interpolation linéaire'),
    scale: t('Multiply by constant', 'Multiplier par une constante'),
    square: t('Square', 'Carré'),
    log: 'ln(x)',
    add: 'A + B',
    sub: 'A − B',
    product: 'A × B',
    ratio: 'A / B',
  }
  const cmp = {
    '=': '=',
    '≠': '≠',
    '>': '>',
    '<': '<',
    '≥': '≥',
    '≤': '≤',
    present: t('Present', 'Présent'),
    missing: t('Missing', 'Manquant'),
  }
  const choices = (obj) =>
    Object.entries(obj)
      .map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`)
      .join('')
  const field = measures(ctx)[0] || numeric[0]
  root.innerHTML = `<div class="stack">
    <section class="panel stack"><h2>${t('Derived variables', 'Variables calculées')}</h2>
    <p class="hint">${t('Steps run in sequence on the full worksheet before filtering. Lags and windows count rows. Moving means require complete windows. Interpolation fills only short gaps between two values.', 'Les calculs portent sur la feuille complète avant le filtrage. Retards et fenêtres sont en lignes. Les moyennes exigent des fenêtres complètes. Seules les courtes lacunes entre deux valeurs sont interpolées.')}</p>
    <form class="controls" id="derive">
    ${select(ctx, 'a', 'A', numeric, field)}<label>${t('Operation', 'Opération')}<select id="op">${choices(ops)}</select></label>${select(ctx, 'b', 'B', numeric, numeric[1])}
    <label><span id="nLabel"></span><input id="n" type="number" value="1" required></label>
    <label>${t('New column', 'Nouvelle colonne')}<input id="name" required></label>
    <button class="primary" ${numeric.length ? '' : 'disabled'}>${t('Create column', 'Créer')}</button></form>
    ${data.steps.map(({ source, op, name, n, other }) => `<div>${esc(name)} = ${esc(ops[op])} (${esc(source)}${other ? ', ' + esc(other) : n != null ? ', ' + esc(n) : ''})</div>`).join('')}
    ${data.steps.length ? `<div><button id="undo">${t('Undo last step', 'Annuler la dernière étape')}</button></div>` : ''}</section>
    <section id="filterBox" class="panel stack"><h2>${t('Row filters', 'Filtres de lignes')}</h2>
    <p class="hint">${t('Only rows satisfying every rule enter the analyses. Comparisons exclude missing cells. Time values use UTC.', 'Seules les lignes respectant toutes les règles entrent dans les analyses. Les comparaisons excluent les valeurs manquantes. Les heures sont en UTC.')}</p>
    <form class="controls" id="filterForm">
    ${select(ctx, 'source', t('Keep rows where', 'Conserver si'), columns, time || field)}
    <label>${t('Condition', 'Condition')}<select id="cmp">${choices(cmp)}</select></label>
    <label>${t('Value', 'Valeur')}<input id="value" required></label><label>${t('Reason', 'Motif')}<input id="reason" required pattern=".*\\S.*"></label>
    <button class="primary">${t('Apply filter', 'Appliquer')}</button></form>
    ${data.filters.map(({ source, op, value, reason }, i) => `<div class="row"><b>${esc(source)} ${esc(cmp[op])} ${esc(value)}</b> ${esc(reason)} <button data-delete="${i}">${t('Remove', 'Retirer')}</button></div>`).join('')}
    <div class="row"><strong>${ctx.fmt(ctx.rows.length)} / ${ctx.fmt(data.rows.length)}</strong><button class="plain" id="review">${t('View worksheet', 'Voir la feuille')} ${icon('open', 15)}</button></div></section></div>`
  const v = (id) => $('#' + id).value
  function change() {
    const op = v('op'),
      n = $('#n')
    $('#name').value = v('a') + '_' + op
    $('#b').parentElement.hidden = !['add', 'sub', 'product', 'ratio'].includes(op)
    n.disabled = n.parentElement.hidden = !['scale', 'lag', 'delta', 'mean', 'fill'].includes(op)
    n.min = op === 'scale' ? '' : '1'
    n.step = op === 'scale' ? 'any' : '1'
    $('#nLabel').textContent =
      op === 'scale'
        ? t('Factor', 'Facteur')
        : op === 'fill'
          ? t('Max gap', 'Lacune max.')
          : t('Rows', 'Lignes')
  }
  $('#a').onchange = $('#op').onchange = change
  change()
  $('#derive').onsubmit = (e) => {
    e.preventDefault()
    const name = v('name').trim()
    if (!validKey(name) || columns.includes(name))
      return toast(t('Choose a unique column name.', 'Choisissez un nom unique.'))
    data.steps.push({
      name,
      source: v('a'),
      op: v('op'),
      other: $('#b').parentElement.hidden ? null : v('b'),
      n: $('#n').disabled ? null : +v('n'),
    })
    refresh()
  }
  if ($('#undo'))
    $('#undo').onclick = () => {
      const { name } = data.steps.at(-1)
      if (data.filters.some((f) => f.source === name))
        return toast(t('Remove filters on this column first.', 'Retirez ses filtres au préalable.'))
      data.steps.pop()
      delete data.meta[name]
      for (const [k, v] of Object.entries(data.settings))
        if (k !== 'highlights' && k !== 'groupNames' && JSON.stringify(v).includes(JSON.stringify(name)))
          delete data.settings[k]
      refresh()
    }
  function condition() {
    const val = $('#value')
    val.disabled = val.parentElement.hidden = ['present', 'missing'].includes(v('cmp'))
    val.type = time === v('source') ? 'datetime-local' : numeric.includes(v('source')) ? 'number' : 'text'
    val.step = 'any'
  }
  $('#source').onchange = $('#cmp').onchange = condition
  condition()
  $('#filterForm').onsubmit = (e) => {
    e.preventDefault()
    data.filters.push({
      source: v('source'),
      op: v('cmp'),
      value: $('#value').disabled ? '' : v('value'),
      reason: v('reason').trim(),
    })
    refresh()
  }
  all('[data-delete]').forEach(
    (b) =>
      (b.onclick = () => {
        data.filters.splice(+b.dataset.delete, 1)
        refresh()
      }),
  )
  $('#review').onclick = () => ctx.go('data')
}
export function renderCorr(ctx) {
  const { root, t, esc, rows, numeric, state: s, scatter, fmt, csv } = ctx
  if (numeric.length < 2) {
    root.textContent = t(
      'Select data with two numeric columns.',
      'Choisissez au moins deux colonnes numériques.',
    )
    return
  }
  if (!numeric.includes(s.x)) s.x = numeric.includes('load') ? 'load' : numeric[0]
  if (!numeric.includes(s.y)) s.y = numeric.includes('kwh_t') ? 'kwh_t' : numeric[1]
  if (s.x === s.y) s.y = numeric.find((k) => k !== s.x)
  if (!Array.isArray(s.z)) s.z = numeric.includes('vibration') ? ['vibration'] : []
  const other = numeric.filter((k) => k !== s.x && k !== s.y)
  s.z = s.z.filter((k) => other.includes(k))
  const cols = [...new Set([s.x, s.y, ...numeric])].slice(0, 14)
  const common = rows.filter((r) => [s.x, s.y, ...s.z].every((k) => Number.isFinite(r[k])))
  const simple = association(common, s.x, s.y),
    rank = association(common, s.x, s.y, [], true)
  const partial = association(common, s.x, s.y, s.z)
  const metrics = [
    [t('Complete rows', 'Lignes complètes'), common.length],
    ['Pearson', simple.r],
    ['Spearman', rank.r],
    [t('Partial Pearson', 'Pearson partiel'), s.z.length ? partial.r : null],
  ]
  root.innerHTML = `<div class="stack"><section class="panel stack"><div class="controls">
    ${select(ctx, 'x', 'X', numeric, s.x)}${select(
      ctx,
      'y',
      'Y',
      numeric.filter((k) => k !== s.x),
      s.y,
    )}</div>
    <div><h3>${t('Control variables', 'Variables de contrôle')}</h3><div class="row">${other.map((k, i) => `<label><input data-control="${i}" type="checkbox" ${s.z.includes(k) ? 'checked' : ''}>${esc(k)}</label>`).join('')}</div></div></section>
    <div class="metrics">${metrics.map(([key, v]) => `<div class="metric"><span>${key}</span><strong>${fmt(v, 4)}</strong></div>`).join('')}</div>
    <section class="panel stack"><h2>${esc(s.y)} × ${esc(s.x)}</h2><div id="plot"></div>
    <p class="hint">${t('The scatter plot and coefficients use the same complete rows. Partial Pearson removes linear effects of the selected controls. A dash indicates an unavailable estimate.', 'Le nuage et les coefficients utilisent les mêmes lignes complètes. Le coefficient partiel retire les effets linéaires des variables de contrôle. Un tiret indique une estimation indisponible.')}</p></section>
    <div id="lags"></div><section class="panel stack"><div class="row"><h2>${t('Pairwise correlations', 'Corrélations par paire')}</h2><label><input id="rank" type="checkbox" ${s.rank ? 'checked' : ''}>Spearman</label><button id="pairs">${icon('download', 15)} CSV</button></div>
    <div class="scroll"><table class="heat" id="heat"></table></div>
    <p class="hint">${t('Choose a cell to inspect a pair. Each cell uses its own valid rows. Green indicates positive correlation, amber negative. Up to 14 variables including X and Y.', 'Choisissez une cellule pour examiner une paire. Chaque cellule utilise ses propres lignes valides. Vert pour une corrélation positive et orange pour une négative. Jusqu’à 14 variables incluant X et Y.')}</p></section></div>`
  mountLags(ctx, $('#lags'), s.x, s.y)
  scatter(
    $('#plot'),
    common.map((r) => r[s.x]),
    common.map((r) => r[s.y]),
    { xLabel: s.x, yLabel: s.y, height: 300, rows: common },
  )
  for (const key of ['x', 'y'])
    $('#' + key).onchange = (e) => {
      s[key] = e.target.value
      renderCorr(ctx)
    }
  all('[data-control]').forEach(
    (b) =>
      (b.onchange = () => {
        s.z = all('[data-control]:checked').map((b) => other[+b.dataset.control])
        renderCorr(ctx)
      }),
  )
  $('#rank').onchange = (e) => {
    s.rank = e.target.checked
    renderCorr(ctx)
  }
  const out = [],
    cache = []
  $('#heat').innerHTML =
    `<thead><tr><th></th>${cols.map((k) => `<th>${esc(k)}</th>`).join('')}</tr></thead><tbody>` +
    cols
      .map((a, i) => {
        cache[i] = []
        return (
          `<tr><td>${esc(a)}</td>` +
          cols
            .map((b, j) => {
              if (j >= i) {
                const { r, n } = association(rows, a, b, [], s.rank)
                cache[i][j] = { r, n }
                out.push({ X: a, Y: b, n, [s.rank ? 'Spearman' : 'Pearson']: r })
              }
              const { r, n } = cache[Math.min(i, j)][Math.max(i, j)]
              const alpha = Math.abs(r)
              return `<td><button style="background:rgba(${r < 0 ? '208,117,27' : '0,124,114'},${alpha});color:${alpha > 0.63 ? 'white' : '#192c3c'}" data-pair="${i},${j}" title="N = ${n}" ${i === j ? 'disabled' : ''}>${fmt(r, 2)}</button></td>`
            })
            .join('') +
          '</tr>'
        )
      })
      .join('') +
    '</tbody>'
  all('[data-pair]').forEach(
    (b) =>
      (b.onclick = () => {
        ;[s.x, s.y] = b.dataset.pair.split(',').map((i) => cols[i])
        renderCorr(ctx)
        $('#plot').scrollIntoView({ block: 'center' })
      }),
  )
  $('#pairs').onclick = () => csv('PlantMV-correlations.csv', out)
}
