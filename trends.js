import { stats } from './data.js'
import { palette } from './charts.js'

export function renderTrends(ctx) {
  const { root, state: s, t, esc, rows, numeric, columns, time, line, hist, table, csv, fmt, linked } = ctx
  const defaults = ['load', 'kwh_t', 'vibration'].filter((key) => numeric.includes(key))
  const selected = Array.isArray(s.keys) ? [...new Set(s.keys.filter((key) => numeric.includes(key)))] : []
  s.keys = selected.length ? selected : defaults.length ? defaults : numeric.slice(0, 3)
  if (typeof s.standard !== 'boolean') s.standard = true
  if (typeof s.stacked !== 'boolean') s.stacked = false
  const categories = columns.filter((key) => key !== time)
  if (!categories.includes(s.group) || new Set(rows.map((row) => row[s.group])).size > 200) s.group = ''
  if (!s.group) delete s.level
  const options = (keys, active) =>
    keys
      .map((key, i) => `<option value="${i}"${active === key ? ' selected' : ''}>${esc(key)}</option>`)
      .join('')
  const all = t('All rows', 'Toutes les lignes')
  const missing = t('Missing', 'Manquant')
  const $ = (selector) => root.querySelector(selector)
  root.innerHTML = `<div class="stack">
    <section class="panel stack">
      <div class="row"><h2>${t('Measurement trends', 'Évolution des mesures')}</h2>
        <label><input type="checkbox" data-stacked ${s.stacked ? 'checked' : ''}>${t('Stacked plots', 'Graphiques en colonne')}</label>
        <label><input type="checkbox" data-standard ${s.standard ? 'checked' : ''}>${t('Standardize series', 'Standardiser les séries')}</label>
        <button data-traces>${t('Series', 'Séries')} ↓ CSV</button></div>
      <div class="row" style="max-height:10rem;overflow:auto">
        ${numeric.map((key, i) => `<label><input type="checkbox" data-key="${i}" ${s.keys.includes(key) ? 'checked' : ''}>${esc(key)}</label>`).join('')}
      </div>
      <div data-line></div><div class="hint" data-hint></div>
    </section>
    <section class="panel stack" data-comparison>
      <div class="row">
        <h2>${t('Highlighted observations', 'Observations surlignées')}</h2>
        <button data-pca-scores>${t('Open PCA scores', 'Voir les scores ACP')}</button>
        <button data-open-groups>${t('Compare groups', 'Comparer les groupes')}</button>
        <button data-comparison-csv disabled>${t('Comparison', 'Comparaison')} ↓ CSV</button>
      </div>
      <div class="row" data-counts aria-live="polite"></div>
      <div data-deltas hidden></div>
      <div class="hint" data-comparison-hint></div>
    </section>
    <section class="panel stack">
      <div class="row"><h2>${t('Descriptive statistics', 'Statistiques descriptives')}</h2>
        <label>${t('Group by', 'Regrouper par')}<select data-group>
          <option value="-1">${all}</option>${options(categories, s.group)}</select></label>
        <button data-summary>${t('Statistics', 'Statistiques')} ↓ CSV</button></div>
      <div data-stats></div>
      <div class="hint">${t(
        'Values use the original units. SD is the sample standard deviation. IQR is the difference between the third and first quartiles.',
        'Les valeurs conservent les unités d’origine. L’écart-type est celui de l’échantillon. L’écart interquartile est la différence entre le troisième et le premier quartile.',
      )}</div>
    </section>
    <section class="panel stack">
      <div class="controls">
        <label>${t('Distribution', 'Distribution')}<select data-variable></select></label>
        <label data-level-label>${t('Group', 'Groupe')}<select data-level></select></label>
        <button data-flags>${t('Flagged rows', 'Lignes signalées')} ↓ CSV</button>
      </div>
      <div class="grid2"><div data-hist></div><div>
        <h3>${t('Interquartile range check', 'Vérification par écart interquartile')}</h3>
        <p class="hint">${t(
          'Review observations below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR. Flagging leaves all rows in the analysis.',
          'Examinez les observations sous Q1 − 1,5 × ÉIQ ou au-dessus de Q3 + 1,5 × ÉIQ. Le signalement conserve toutes les lignes dans l’analyse.',
        )}</p>
        <p data-range></p><div data-flagged></div>
      </div></div>
    </section>
  </div>`
  const labels = rows.map((row, i) => (time ? row[time] : i + 1))
  const measure = t('Variable', 'Variable'),
    group = t('Group', 'Groupe')
  const low = t('Lower limit', 'Limite inférieure'),
    high = t('Upper limit', 'Limite supérieure')
  const selection = t('Highlight group', 'Groupe de surlignage'),
    colorColumn = t('Colour', 'Couleur'),
    unmarked = linked.name(null)

  $('[data-open-groups]').onclick = () => ctx.go('compare')
  $('[data-pca-scores]').onclick = () => {
    ctx.go('pca')
    document.querySelector('#root [data-scores]')?.closest('section')?.scrollIntoView({ block: 'start' })
  }

  function colorFields(row) {
    const id = linked.group(row)
    return {
      [t('Source row', 'Ligne source')]: linked.sourceIndex(row) + 1,
      [selection]: id == null ? unmarked : linked.name(id),
      [colorColumn]: id == null ? '' : linked.color(id),
    }
  }

  function compareHighlights() {
    // Group memberships can change without a worksheet redraw. Look up actual
    // row objects, including when timestamps repeat or a filter is active.
    const subsets = new Map([null, ...linked.groups].map((id) => [id, []]))
    for (const row of rows) subsets.get(linked.group(row) ?? null).push(row)
    const active = linked.groups.filter((id) => subsets.get(id).length)
    const baseline = subsets.get(null)
    const legend = $('[data-counts]')
    legend.replaceChildren()
    for (const id of [...active, null]) {
      const label = document.createElement('span')
      const dot = document.createElement('span')
      dot.className = 'dot'
      dot.style.backgroundColor = id == null ? '#9aaaba' : linked.color(id)
      label.append(dot, id == null ? unmarked : linked.name(id), ' · ', fmt(subsets.get(id).length, 0))
      legend.append(label)
    }
    const output = $('[data-deltas]')
    const button = $('[data-comparison-csv]')
    output.hidden = button.disabled = active.length === 0
    output.replaceChildren()
    button.onclick = null
    const hint = $('[data-comparison-hint]')
    if (!active.length) {
      hint.textContent = t(
        'Highlight observations in a trend or PCA scores plot to compare each colour with the unmarked rows.',
        'Surlignez des observations sur une courbe ou sur le graphique des scores ACP pour comparer chaque couleur aux lignes sans surlignage.',
      )
      return
    }
    function average(subset, key) {
      let count = 0,
        mean = 0
      for (const row of subset) {
        const value = row[key]
        if (!Number.isFinite(value)) continue
        count++
        mean += (value - mean) / count
      }
      return { count, mean: count ? mean : null }
    }
    const reference = s.keys.map((key) => average(baseline, key))
    const records = active.flatMap((id) =>
      s.keys.map((key, i) => {
        const sample = average(subsets.get(id), key)
        const ref = reference[i]
        return {
          [selection]: linked.name(id),
          [measure]: key,
          n: sample.count,
          [t('Group mean', 'Moyenne du groupe')]: sample.mean,
          [t('Unmarked n', 'n sans surlignage')]: ref.count,
          [t('Unmarked mean', 'Moyenne sans surlignage')]: ref.mean,
          [t('Mean difference', 'Écart moyen')]: sample.count && ref.count ? sample.mean - ref.mean : null,
          [colorColumn]: linked.color(id),
        }
      }),
    )
    table(
      output,
      records.map(({ [colorColumn]: color, ...values }) => values),
    )
    button.onclick = () => csv('plantmv-highlight-comparison.csv', records)
    hint.textContent = baseline.length
      ? t(
          'Each difference is the group mean minus the unmarked mean in original units. Counts exclude missing values for each variable.',
          'Chaque écart correspond à la moyenne du groupe moins celle des lignes sans surlignage, en unités d’origine. Les effectifs excluent les valeurs manquantes de chaque variable.',
        )
      : t(
          'Every row is highlighted. Use Compare groups to compare two colours directly.',
          'Toutes les lignes sont surlignées. Utilisez Comparer les groupes pour comparer deux couleurs.',
        )
  }

  function drawLine() {
    const skipped = []
    const series = s.keys.map((name, i) => {
      const values = rows.map((row) => row[name])
      const color = palette[i % palette.length]
      if (!s.standard) return { name, values, color }
      const { mean, sd } = stats(values)
      if (!(sd > 0)) skipped.push(name)
      return {
        name,
        color,
        values: values.map((v) => (Number.isFinite(v) && sd > 0 ? (v - mean) / sd : null)),
      }
    })
    const plots = $('[data-line]')
    for (const el of plots.children) el._resize?.disconnect()
    plots.replaceChildren()
    plots.classList.toggle('stack', s.stacked)
    const sync = new EventTarget()
    const panels = s.stacked ? series.map((v) => [v]) : [series]
    for (const traces of panels) {
      const plot = document.createElement('div')
      plots.append(plot)
      line(plot, traces, labels, { rows, ...(s.stacked ? { height: 180, left: 70, sync } : { height: 325 }) })
    }
    const note = s.standard
      ? t(
          'Each series uses its own mean and sample standard deviation over the filtered rows.',
          'Chaque série utilise sa moyenne et son écart-type sur les lignes filtrées.',
        )
      : s.stacked
        ? t(
            'Each plot uses the original units of its signal.',
            'Chaque graphique conserve les unités d’origine de son signal.',
          )
        : t('Traces share an axis in original units.', 'Les courbes partagent un axe en unités d’origine.')
    $('[data-hint]').textContent =
      note +
      ' ' +
      (s.stacked
        ? t(
            'The plots share a horizontal axis and zoom range.',
            'Les graphiques partagent le même axe horizontal et la même plage de zoom.',
          )
        : t('Choose Inspect and drag to zoom.', 'Choisissez Explorer et faites glisser pour agrandir.')) +
      (skipped.length
        ? ' ' + t('Insufficient variation', 'Variation insuffisante') + ' · ' + skipped.join(', ')
        : '')
    $('[data-traces]').onclick = () =>
      csv(
        s.standard ? 'plantmv-z.csv' : 'plantmv-trends.csv',
        labels.map((label, i) =>
          Object.fromEntries([
            ['Observation', label],
            ...Object.entries(colorFields(rows[i])),
            ...series.map((v, j) => [(s.standard ? 'Z' : 'X') + (j + 1) + ' · ' + v.name, v.values[i]]),
          ]),
        ),
      )
  }

  let groups = []
  function distribution() {
    const key = s.variable
    const level = groups[+$('[data-level]').value]
    const subset = level ? level[1] : rows.map((_, i) => i)
    const values = subset.map((i) => rows[i][key])
    hist($('[data-hist]'), values, { height: 245, color: palette[s.keys.indexOf(key) % palette.length] })
    const { q1, q3, n } = stats(values)
    const spread = q3 - q1
    const lower = q1 - 1.5 * spread,
      upper = q3 + 1.5 * spread
    const flags = [],
      flaggedRows = []
    values.forEach((v, j) => {
      if (Number.isFinite(v) && (v < lower || v > upper)) {
        flaggedRows.push(rows[subset[j]])
        flags.push({
          Observation: labels[subset[j]],
          [measure]: key,
          [t('Value', 'Valeur')]: v,
          [low]: lower,
          [high]: upper,
        })
      }
    })
    $('[data-range]').textContent = n
      ? [
          low + ' ' + fmt(lower, 3),
          high + ' ' + fmt(upper, 3),
          t('Flagged', 'Signalées') + ' ' + flags.length + ' / ' + n,
        ].join(' · ')
      : t('No numeric values', 'Aucune valeur numérique')
    table($('[data-flagged]'), flags, 10)
    $('[data-flags]').disabled = !flags.length
    $('[data-flags]').onclick = () =>
      csv(
        'plantmv-outliers.csv',
        flags.map((r, i) => ({ ...r, ...colorFields(flaggedRows[i]) })),
      )
  }

  function summarize() {
    const map = new Map()
    for (let i = 0; i < rows.length; i++) {
      const key = s.group ? rows[i][s.group] : all
      if (!map.has(key)) map.set(key, [])
      map.get(key).push(i)
    }
    groups = [...map]
    const records = []
    for (const [category, ids] of groups)
      for (const key of s.keys) {
        const v = stats(ids.map((i) => rows[i][key]))
        records.push({
          [measure]: key,
          ...(s.group ? { [group + ' · ' + s.group]: category ?? missing } : {}),
          n: v.n,
          [missing]: v.missing,
          [t('Mean', 'Moyenne')]: v.mean,
          [t('SD', 'Écart-type')]: v.sd,
          Min: v.min,
          Q1: v.q1,
          [t('Median', 'Médiane')]: v.median,
          Q3: v.q3,
          Max: v.max,
          [t('IQR', 'ÉIQ')]: v.n ? v.q3 - v.q1 : null,
        })
      }
    table($('[data-stats]'), records)
    $('[data-summary]').onclick = () => csv('plantmv-statistics.csv', records)
    if (!s.keys.includes(s.variable)) s.variable = s.keys[0]
    $('[data-variable]').innerHTML = options(s.keys, s.variable)
    $('[data-level-label]').hidden = !s.group
    $('[data-level]').innerHTML =
      `<option value="-1">${all}</option>` +
      options(
        groups.map(([v]) => v ?? missing),
        null,
      )
    $('[data-level]').value = String(groups.findIndex(([v]) => v === s.level))
    distribution()
  }

  for (const box of root.querySelectorAll('[data-key]'))
    box.onchange = () => {
      const name = numeric[+box.dataset.key]
      if (box.checked) s.keys.push(name)
      else if (s.keys.length === 1) {
        box.checked = true
        return
      } else s.keys = s.keys.filter((k) => k !== name)
      drawLine()
      summarize()
      compareHighlights()
    }
  $('[data-stacked]').onchange = (e) => {
    s.stacked = e.target.checked
    drawLine()
  }
  $('[data-standard]').onchange = (e) => {
    s.standard = e.target.checked
    drawLine()
  }
  $('[data-variable]').onchange = (e) => {
    s.variable = s.keys[+e.target.value]
    distribution()
  }
  $('[data-level]').onchange = (e) => {
    if (+e.target.value < 0) delete s.level
    else s.level = groups[+e.target.value][0]
    distribution()
  }
  $('[data-group]').onchange = (e) => {
    const key = categories[+e.target.value] || ''
    if (key && new Set(rows.map((row) => row[key])).size > 200) {
      e.target.value = String(categories.indexOf(s.group))
      ctx.toast(
        t(
          'Choose a category with at most 200 groups.',
          'Choisissez une catégorie contenant au plus 200 groupes.',
        ),
      )
      return
    }
    s.group = key
    delete s.level
    summarize()
  }
  drawLine()
  summarize()
  linked.track($('[data-comparison]'), compareHighlights)
}
