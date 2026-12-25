import { selection } from './groups.js'
import { renderComparison } from './comparison.js'
import { createHighlights } from './highlights.js'
import { renderMonitor } from './monitor.js'
import { renderTrends } from './trends.js'
import { parseText, apply, csvString } from './data.js'
import { icon } from './icons.js'
import { makeCharts } from './charts.js'
import { setupProjects } from './projects.js'
import { renderOverview, renderData, renderPrepare, renderCorr } from './explore.js'
import { renderTrials, renderEvents, renderForecast } from './trials.js'
import { renderPCA, renderModels } from './models.js'
import { renderEnergy } from './energy.js'

const $ = (s) => document.querySelector(s)
const modal = $('#modal')
let lang = 'en',
  data,
  view,
  route = 'overview',
  timer
try {
  lang = localStorage.getItem('plantmv.lang') === 'fr' ? 'fr' : 'en'
} catch {}
const t = (en, fr) => (lang === 'fr' ? fr : en)
const esc = (x) =>
  String(x ?? '').replace(
    /[&<>"']/g,
    (v) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[v],
  )
const formats = {}
function fmt(x, d = 2) {
  if (x == null || (typeof x === 'number' && !Number.isFinite(x))) return '—'
  if (typeof x !== 'number') return String(x)
  d = Number.isInteger(d) ? Math.max(0, Math.min(d, 12)) : 2
  return (formats[lang + d] ??= new Intl.NumberFormat(t('en-CA', 'fr-CA'), {
    maximumFractionDigits: d,
  })).format(x)
}
function download(name, content, mime = 'text/plain') {
  const a = document.createElement('a')
  a.download = name
  a.href = URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type: mime }))
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 15000)
}
function csv(name, rows) {
  download(name, '\ufeff' + csvString(rows), 'text/csv;charset=utf-8')
}
function table(el, rows, max = 150) {
  if (!el) return
  if (!rows?.length) {
    el.textContent = t('No records', 'Aucun enregistrement')
    return
  }
  const keys = Object.keys(rows[0])
  el.innerHTML =
    '<div class="scroll"><table><thead><tr>' +
    keys.map((k) => '<th>' + esc(k) + '</th>').join('') +
    '</tr></thead><tbody>' +
    rows
      .slice(0, max)
      .map((r) => '<tr>' + keys.map((k) => '<td>' + esc(fmt(r[k], 5)) + '</td>').join('') + '</tr>')
      .join('') +
    '</tbody></table></div>' +
    (rows.length > max ? '<small>' + fmt(max) + ' / ' + fmt(rows.length) + '</small>' : '')
}

const { importDialog, saveDialog, projectDialog } = setupProjects({
  t,
  esc,
  $,
  modal,
  dialog,
  menu,
  start,
  demo,
  download,
  toast,
  getData: () => data,
  render,
})
const pages = {
  overview: ['Overview', 'Vue d’ensemble', renderOverview],
  data: ['Worksheet', 'Feuille de données', renderData],
  prepare: ['Prepare data', 'Préparation', renderPrepare],
  trends: ['Trends & statistics', 'Tendances et statistiques', renderTrends],
  compare: ['Compare groups', 'Comparer les groupes', renderComparison],
  corr: ['Correlations', 'Corrélations', renderCorr],
  trials: ['Operating trials', 'Essais de procédé', renderTrials],
  events: ['Events & alarms', 'Événements et alarmes', renderEvents],
  pca: ['PCA monitoring', 'Suivi par ACP', renderPCA],
  models: ['Predictive models', 'Modèles prédictifs', renderModels],
  forecast: ['Forecasts', 'Prévisions', renderForecast],
  monitor: ['Monitoring', 'Surveillance', renderMonitor],
  energy: ['Energy M&V', 'Mesure et vérification', renderEnergy],
}
function toast(msg) {
  clearTimeout(timer)
  $('#toast').textContent = msg
  $('#toast').hidden = false
  timer = setTimeout(() => ($('#toast').hidden = true), 4700)
}
function dialog(heading, html) {
  modal.innerHTML =
    '<div class="row"><h2 id="dialogTitle">' +
    heading +
    '</h2><button class="plain" type="button" id="dismiss" aria-label="' +
    t('Close', 'Fermer') +
    '">' +
    icon('close') +
    '</button></div>' +
    html
  modal.setAttribute('aria-labelledby', 'dialogTitle')
  $('#dismiss').onclick = () => modal.close()
  if (!modal.open) modal.showModal()
}
function menu(open = false) {
  document.body.classList.toggle('opened', open)
  $('#menu')?.setAttribute('aria-expanded', String(open))
}
function go(name) {
  if (!Object.hasOwn(pages, name)) return
  menu()
  route = name
  if (location.hash !== '#' + route) history.pushState(null, '', '#' + route)
  render()
  window.scrollTo(0, 0)
  $('#content').focus({ preventScroll: true })
}
window.onpopstate = () => {
  if (data) {
    route = Object.hasOwn(pages, location.hash.slice(1)) ? location.hash.slice(1) : 'overview'
    render()
  }
}
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') menu()
})
$('#veil').onclick = () => menu()
function header() {
  document.documentElement.lang = lang
  $('.skip').textContent = t('Skip to content', 'Aller au contenu')
  $('#rail').innerHTML =
    '<div class="brand"><img src="./mark.svg" width="34" height="34" alt="">PlantMV</div><nav>' +
    Object.entries(pages)
      .map(
        ([id, p]) =>
          (id === 'overview'
            ? '<h3>' + t('Workspace', 'Espace de travail') + '</h3>'
            : id === 'trends'
              ? '<h3>' + t('Analysis', 'Analyse') + '</h3>'
              : id === 'pca'
                ? '<h3>' + t('Modelling', 'Modélisation') + '</h3>'
                : '') +
          '<button data-page="' +
          id +
          '" ' +
          (route === id ? 'class="active" aria-current="page"' : '') +
          '>' +
          icon(id) +
          t(...p) +
          '</button>',
      )
      .join('') +
    '</nav><footer><button id="projects">' +
    icon('folder') +
    t('Projects', 'Projets') +
    '</button><button id="help">' +
    icon('help') +
    t('User guide', 'Guide d’utilisation') +
    '</button><div class="local">' +
    icon('shield', 17) +
    t('Local processing', 'Traitement local') +
    '</div></footer>'
  $('#rail')
    .querySelectorAll('[data-page]')
    .forEach((b) => (b.onclick = () => go(b.dataset.page)))
  $('#projects').onclick = projectDialog
  $('#help').onclick = help
  const save = t('Save project', 'Enregistrer'),
    load = t('Import data', 'Importer')
  $('#bar').innerHTML =
    '<button id="menu" class="plain" aria-label="Menu" aria-expanded="false">' +
    icon('menu', 23) +
    '</button>' +
    '<button class="project plain" title="' +
    t('Projects', 'Projets') +
    '">' +
    icon('db', 19) +
    '<span>' +
    esc(
      data.example && data.name === 'Process trials' ? t('Process trials', 'Essais de procédé') : data.name,
    ) +
    '</span>' +
    icon('down', 15) +
    '</button><div class="spacer"></div>' +
    '<div class="tabs">' +
    ['en', 'fr']
      .map(
        (l) =>
          '<button data-lang="' +
          l +
          '" aria-pressed="' +
          (lang === l) +
          '" class="' +
          (lang === l ? 'active' : '') +
          '">' +
          l.toUpperCase() +
          '</button>',
      )
      .join('') +
    '</div>' +
    '<button id="save" title="' +
    save +
    '" aria-label="' +
    save +
    '">' +
    icon('save', 16) +
    '<span class="label-wide">' +
    save +
    '</span></button>' +
    '<button class="primary" id="import" title="' +
    load +
    '" aria-label="' +
    load +
    '">' +
    icon('upload', 17) +
    '<span class="label-wide">' +
    load +
    '</span></button>'
  $('#menu').onclick = () => menu(true)
  $('.project').onclick = projectDialog
  $('#bar')
    .querySelectorAll('[data-lang]')
    .forEach(
      (b) =>
        (b.onclick = () => {
          lang = b.dataset.lang
          try {
            localStorage.setItem('plantmv.lang', lang)
          } catch {}
          render()
        }),
    )
  $('#import').onclick = importDialog
  $('#save').onclick = saveDialog
}
function render() {
  header()
  const { rows, columns, numeric, time } = view
  const name = route === 'overview' ? t('Process overview', 'Vue d’ensemble du procédé') : t(...pages[route])
  document.title = name + ' · PlantMV'
  const count = fmt(rows.length) + (rows.length !== data.rows.length ? ' / ' + fmt(data.rows.length) : '')
  const times = time ? rows.filter((r) => r[time] != null) : []
  const period = new Intl.DateTimeFormat(t('en-CA', 'fr-CA'), {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    timeZone: 'UTC',
  })
  const range = times.length
    ? ' &nbsp;·&nbsp; ' + period.formatRange(new Date(times[0][time]), new Date(times.at(-1)[time])) + ' UTC'
    : ''
  const print = t('Print / Save PDF', 'Imprimer / Enregistrer en PDF')
  $('#content').innerHTML =
    '<div class="pagehead"><div><h1>' +
    name +
    '</h1><p class="hint">' +
    count +
    ' ' +
    t('observations', 'observations') +
    ' &nbsp;·&nbsp; ' +
    columns.length +
    ' ' +
    t('variables', 'variables') +
    range +
    '</p></div><div class="row"><button id="filters">' +
    icon('filter', 15) +
    t('Filters', 'Filtres') +
    (data.filters.length ? ' (' + data.filters.length + ')' : '') +
    '</button><button id="print" aria-label="' +
    print +
    '" title="' +
    print +
    '">' +
    icon('print', 16) +
    '</button></div></div><section id="root"></section>'
  $('#filters').onclick = () => {
    go('prepare')
    $('#filterBox')?.scrollIntoView({ block: 'center' })
  }
  $('#print').onclick = () => window.print()
  const root = $('#root')
  const state = (data.settings[route] ??= {})
  const ctx = {
    root,
    allRows: view.all,
    rows,
    columns,
    numeric,
    time,
    state,
    t,
    esc,
    fmt,
    csv,
    download,
    table,

    data,
    go,
    toast,
    render,
    refresh,
  }
  if (route !== 'prepare' && route !== 'data' && (!rows.length || !numeric.length)) {
    root.innerHTML =
      '<div class="notice">' +
      t(
        'This view requires numeric observations. Review the worksheet and filters.',
        'Cette vue nécessite des observations numériques. Vérifiez les données et les filtres.',
      ) +
      '</div>'
    return
  }
  try {
    ctx.linked = createHighlights(ctx, dialog, modal, route)
    Object.assign(ctx, makeCharts(t, fmt, download, ctx.linked))
    pages[route][2](ctx)
  } catch (e) {
    root.innerHTML = '<p class="warning">' + esc(e.message) + '</p>'
    console.error(e)
  }
}
function refresh() {
  view = apply(data)
  render()
}
function start(raw, name, example = false, initial = false) {
  const next = {
    version: 'plantmv-web/1',
    steps: [],
    filters: [],
    settings: {},
    meta: {},
    name,
    example,
    ...raw,
  }
  const applied = apply(next)
  // The link only configures the bundled example on first navigation.
  if (initial && example && new URLSearchParams(location.search).get('groups') === 'grade') {
    selection(next).assign(applied.all, 'grade')
    next.settings.pca = { scoreView: 'biplot', showContour: true, coordinates: 'correlation' }
    next.settings.trends = { stacked: true }
    next.settings.compare = { variable: 'kwh_t' }
  }
  data = next
  view = applied
  modal.close()
  go(initial && Object.hasOwn(pages, location.hash.slice(1)) ? location.hash.slice(1) : 'overview')
}
async function demo(initial = false) {
  const res = await fetch('./demo.csv')
  if (!res.ok) throw Error('demo.csv ' + res.status)
  start(parseText(await res.text()), 'Process trials', true, initial)
}
function help() {
  menu()
  const guides = [
    [
      'overview',
      'Select a measurement to see its trend and distribution. Drag across a line chart to zoom. Use ↺ to reset.',
      'Sélectionnez une mesure pour voir la tendance et la distribution. Glissez sur une courbe pour agrandir une période. Utilisez ↺ pour revenir.',
    ],
    [
      'data',
      'Import a table with one header row. Use ISO dates with an offset or UTC. Times without offsets are read as UTC. The demo contains simulated data.',
      'Importez une table avec une ligne d’en-tête. Utilisez des dates ISO avec décalage ou en UTC. Sans décalage, l’heure est lue en UTC. Les données de démonstration sont simulées.',
    ],
    [
      'prepare',
      'Create derived columns before filtering. A lag counts rows. Record a reason for each filter.',
      'Créez des colonnes calculées avant de filtrer. Le retard est exprimé en lignes. Justifiez chaque filtre.',
    ],
    [
      'trends',
      'Choose a highlight colour and drag over a trend or use By value. Stacked plots share the same selection and zoom. Choose Inspect to zoom.',
      'Choisissez une couleur et glissez sur une courbe ou utilisez Par valeur. Les graphiques en colonne partagent la sélection et le zoom. Choisissez Explorer pour agrandir.',
    ],
    [
      'compare',
      'Choose By category to colour each grade or configuration. Compare two groups and inspect their measurement distributions. Groups lets you rename or isolate a selection.',
      'Utilisez Par catégorie pour attribuer une couleur à chaque qualité ou configuration. Comparez deux groupes et leurs distributions. Groupes permet de renommer ou d’isoler une sélection.',
    ],
    [
      'corr',
      'Select a cell and adjust for a third variable. Check how many complete rows remain.',
      'Choisissez une cellule et contrôlez une troisième variable. Vérifiez le nombre de lignes complètes.',
    ],
    [
      'trials',
      'Compare energy by configuration. Use campaigns as the independent units and review load overlap by grade.',
      'Comparez l’énergie par configuration. Utilisez les campagnes comme unités indépendantes et vérifiez les plages de charge par qualité.',
    ],
    [
      'events',
      'Choose an alarm and an event onset. Check the warning horizon and the number of missed events.',
      'Choisissez une alarme et un début d’événement. Vérifiez le délai et le nombre d’événements manqués.',
    ],
    [
      'pca',
      'Choose a colour and draw a box or lasso around scores. Select Biplot to see the variable directions. Under Variable loadings, select an arrow or signed bar to inspect a variable, then Open in Trends.',
      'Choisissez une couleur et entourez des scores avec un rectangle ou le lasso. Affichez les flèches des variables dans le graphique conjoint. Sous Saturations des variables, sélectionnez une flèche ou une barre, puis Voir les tendances.',
    ],
    [
      'models',
      'Select the target and predictors. Compare errors on later rows kept out of training.',
      'Choisissez la cible et les prédicteurs. Comparez les erreurs sur les données ultérieures réservées au test.',
    ],
    [
      'forecast',
      'Choose a horizon and compare forecast errors against persistence.',
      'Choisissez un horizon et comparez les erreurs de prévision à la persistance.',
    ],
    [
      'monitor',
      'Set measurement limits or track residuals. Review the reference interval and the sequence of flagged episodes.',
      'Définissez des limites de mesure ou suivez les résidus. Vérifiez la période de référence et la séquence des épisodes signalés.',
    ],
    [
      'energy',
      'Set meter units, interval and time zone. Inspect coverage before comparing the baseline to follow-up consumption.',
      'Précisez les unités, le pas de temps et le fuseau. Vérifiez la couverture avant de comparer la référence à la consommation de suivi.',
    ],
  ]
  dialog(
    t('User guide', 'Guide d’utilisation'),
    '<div class="stack">' +
      guides
        .map(
          ([id, en, fr]) =>
            '<div><button class="plain" data-guide="' +
            id +
            '">' +
            t(...pages[id]) +
            icon('open', 14) +
            '</button><p>' +
            t(en, fr) +
            '</p></div>',
        )
        .join('') +
      '<a href="./NOTICE.txt" target="_blank">' +
      t('Software licences', 'Licences logicielles') +
      '</a><a href="./sqlite-notice.txt" target="_blank">SQLite · sql.js</a></div>',
  )
  modal.querySelectorAll('[data-guide]').forEach(
    (b) =>
      (b.onclick = () => {
        modal.close()
        go(b.dataset.guide)
      }),
  )
}
demo(true).catch((e) => {
  $('#content').innerHTML =
    '<div class="warning">' +
    t(
      'Could not open the example. Use HTTP(S) to serve the web folder.',
      'Exemple indisponible. Servez le dossier web par HTTP(S).',
    ) +
    ' ' +
    esc(e.message) +
    '</div>'
})
