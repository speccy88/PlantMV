import { groups } from './highlights.js'
import { parseText, fromMatrix, validKey, instant } from './data.js'

const schema = 'plantmv-web/1'
const plain = (v) => !!v && typeof v === 'object' && Object.getPrototypeOf(v) === Object.prototype
const scalar = (v) => v === null || typeof v === 'string' || Number.isFinite(v) || typeof v === 'boolean'
const requireValid = (ok) => {
  if (!ok) throw Error('project')
}

function checkTree(v, depth = 0) {
  requireValid(depth < 32)
  if (scalar(v)) return
  if (Array.isArray(v)) return v.forEach((x) => checkTree(x, depth + 1))
  requireValid(plain(v))
  for (const [key, x] of Object.entries(v)) {
    requireValid(validKey(key))
    checkTree(x, depth + 1)
  }
}

// Only the tabular data and declarative worksheet state can be restored.
export function validateProject(p) {
  requireValid(plain(p) && p.version === schema && typeof p.name === 'string' && p.name.trim())
  const { rows, columns, time, steps, filters, settings, meta } = p
  requireValid(
    Array.isArray(columns) &&
      columns.length &&
      columns.every(validKey) &&
      new Set(columns).size === columns.length,
  )
  requireValid(time === null || columns.includes(time))
  requireValid(Array.isArray(rows) && rows.length)
  for (const row of rows) {
    requireValid(plain(row) && Object.keys(row).length === columns.length)
    for (const k of columns) requireValid(Object.hasOwn(row, k) && scalar(row[k]))
    if (time && row[time] != null) requireValid(Number.isFinite(instant(row[time])))
  }
  requireValid(Array.isArray(steps) && Array.isArray(filters) && plain(settings) && plain(meta))
  for (const part of [steps, filters, settings, meta]) checkTree(part)
  requireValid(Object.values(settings).every(plain))
  for (const [g, label] of Object.entries(settings.groupNames || {}))
    requireValid(groups.includes(g) && typeof label === 'string' && label.length <= 60)
  for (const [i, g] of Object.entries(settings.highlights || {})) {
    requireValid(
      String(Number(i)) === i && Number.isInteger(+i) && +i >= 0 && +i < rows.length && groups.includes(g),
    )
  }
  for (const entry of Object.values(meta)) {
    requireValid(
      plain(entry) && ['label', 'unit'].every((k) => entry[k] == null || typeof entry[k] === 'string'),
    )
  }
  const available = new Set(columns)
  for (const s of steps) {
    requireValid(plain(s) && available.has(s.source) && validKey(s.name) && !available.has(s.name))
    requireValid(
      ['lag', 'mean', 'fill', 'delta', 'log', 'scale', 'square', 'add', 'sub', 'product', 'ratio'].includes(
        s.op,
      ),
    )
    if (['lag', 'mean', 'fill', 'delta'].includes(s.op)) requireValid(Number.isSafeInteger(s.n) && s.n > 0)
    if (s.op === 'scale') requireValid(Number.isFinite(s.n))
    if (['add', 'sub', 'product', 'ratio'].includes(s.op)) requireValid(available.has(s.other))
    available.add(s.name)
  }
  for (const f of filters) {
    requireValid(
      plain(f) &&
        available.has(f.source) &&
        ['=', '≠', '>', '<', '≥', '≤', 'present', 'missing'].includes(f.op),
    )
    if (!['present', 'missing'].includes(f.op))
      requireValid(typeof f.value === 'string' || Number.isFinite(f.value))
  }
  return {
    version: schema,
    name: p.name.trim(),
    example: p.example === true,
    columns,
    rows,
    time,
    steps,
    filters,
    meta,
    settings,
  }
}

export function fromRecords(records) {
  requireValid(Array.isArray(records) && records.length && records.every(plain))
  const keys = Object.keys(records[0])
  requireValid(keys.length && keys.every(validKey))
  const matrix = [keys]
  for (const row of records) {
    requireValid(Object.keys(row).length === keys.length && keys.every((k) => Object.hasOwn(row, k)))
    matrix.push(keys.map((k) => row[k]))
  }
  return fromMatrix(matrix)
}

// Separate summaries let the browser list large projects without reading their rows.
// Revision checks run inside the write transaction, including across browser tabs.
function openStore() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open('PlantMV-web-projects', 1)
    req.onupgradeneeded = () => {
      req.result.createObjectStore('data')
      req.result.createObjectStore('summaries')
    }
    req.onsuccess = () => resolve(req.result)
    req.onerror = req.onblocked = () => reject(Error('storage'))
  })
}

export async function projects(action, name, revision, project) {
  const db = await openStore()
  try {
    return await new Promise((resolve, reject) => {
      const write = action === 'save' || action === 'delete'
      const tx = db.transaction(['summaries', 'data'], write ? 'readwrite' : 'readonly')
      const meta = tx.objectStore('summaries'),
        data = tx.objectStore('data')
      const req = action === 'list' ? meta.getAll() : action === 'load' ? data.get(name) : meta.get(name)
      let result,
        conflict = false
      tx.oncomplete = () => resolve(result)
      tx.onabort = () => reject(Error(conflict ? 'conflict' : 'storage'))
      req.onsuccess = () => {
        result = req.result
        if (!write) return
        if (result?.revision !== revision) {
          conflict = true
          tx.abort()
          return
        }
        if (action === 'delete') {
          data.delete(name)
          meta.delete(name)
        } else {
          const random = crypto.getRandomValues(new Uint32Array(4)).join('-')
          data.put(project, name)
          meta.put(
            {
              name,
              revision: random,
              saved: Date.now(),
              count: project.rows.length,
              width: project.columns.length,
            },
            name,
          )
        }
      }
    })
  } finally {
    db.close()
  }
}

export function setupProjects({
  t,
  esc,
  modal,
  dialog,
  menu,
  start,
  demo,
  download,
  toast,
  getData,
  render,
}) {
  const find = (s) => modal.querySelector(s)
  const status = '<div class="warning" role="alert" data-error hidden></div>'
  const error = (msg) => {
    const node = find('[data-error]')
    if (node) {
      node.textContent = msg
      node.hidden = false
    }
  }
  const active = (el) => modal.open && modal.contains(el)
  const local = () =>
    t(
      'Browser storage is unavailable or full. Download a JSON copy instead.',
      'Le stockage du navigateur est inaccessible ou plein. Téléchargez une copie JSON.',
    )
  const conflict = () =>
    t(
      'This project changed in another tab. Reopen the dialog and check the saved version.',
      'Ce projet a changé dans un autre onglet. Rouvrez la fenêtre et vérifiez la version enregistrée.',
    )
  const invalid = () =>
    t(
      'Invalid project. Choose a PlantMV Web project JSON file.',
      'Projet non valide. Choisissez un fichier JSON de projet PlantMV Web.',
    )
  const size = (p) =>
    p.rows.length + ' ' + t('rows', 'lignes') + ' × ' + p.columns.length + ' ' + t('columns', 'colonnes')
  const caution = () =>
    t(
      'Opening data replaces the current workspace. Save changes first.',
      'L’ouverture remplace les données de la session. Enregistrez vos modifications au préalable.',
    )

  function saveDialog() {
    menu()
    const current = getData()
    if (!current) return importDialog()
    dialog(
      t('Save project', 'Enregistrer le projet'),
      '<form class="stack"><label>' +
        t('Project name', 'Nom du projet') +
        '<input name="title" required value="' +
        esc(current.name) +
        '"></label>' +
        '<p class="hint">' +
        size(current) +
        ' · ' +
        t(
          'The project includes source data, transformations, filters and analysis settings.',
          'Le projet comprend les données sources, les transformations, les filtres et les paramètres d’analyse.',
        ) +
        '</p>' +
        '<div class="row"><button type="submit" class="primary">' +
        t('Save in browser', 'Enregistrer dans le navigateur') +
        '</button><button type="button" data-export>' +
        t('Download JSON', 'Télécharger le JSON') +
        '</button></div>' +
        '<p class="hint">' +
        t(
          'Browser copies share site storage with other apps at the same origin. Clearing site data removes them. Keep a JSON backup for use on another device.',
          'Le stockage est partagé avec les autres applications de même origine. Effacer les données du site les supprime. Conservez une copie JSON pour un autre appareil.',
        ) +
        '</p><div data-existing hidden></div>' +
        status +
        '</form>',
    )
    const form = find('form'),
      title = form.elements.title,
      existing = find('[data-existing]')
    let approval
    title.oninput = () => {
      approval = undefined
      existing.hidden = true
      find('[data-error]').hidden = true
    }
    function snapshot() {
      const name = title.value.trim()
      if (!name) {
        error(t('Enter a name.', 'Saisissez un nom.'))
        return
      }
      try {
        return validateProject(JSON.parse(JSON.stringify({ ...current, version: schema, name })))
      } catch {
        error(invalid())
      }
    }
    find('[data-export]').onclick = () => {
      const p = snapshot()
      if (p)
        download(
          p.name.replace(/[^a-zA-Z0-9._ -]/g, '_').slice(0, 100) + '.plantmv.json',
          JSON.stringify(p),
          'application/json',
        )
    }
    form.onsubmit = async (e) => {
      e.preventDefault()
      const p = snapshot()
      if (!p) return
      const save = find('[type=submit]')
      title.disabled = save.disabled = true
      try {
        const prior = approval || (await projects('lookup', p.name))
        if (!active(form)) return
        if (prior && !approval) {
          existing.innerHTML =
            '<p>' +
            t('A project already exists under this name.', 'Un projet porte déjà ce nom.') +
            '</p><button type="button" class="danger">' +
            t('Replace saved copy', 'Remplacer la copie enregistrée') +
            '</button>'
          existing.hidden = false
          existing.querySelector('button').onclick = () => {
            approval = prior
            existing.hidden = true
            form.requestSubmit()
          }
          return
        }
        await projects('save', p.name, approval?.revision, p)
        if (getData() === current) {
          current.name = p.name
          render()
        }
        if (active(form)) modal.close()
        toast(t('Project saved in this browser.', 'Projet enregistré dans ce navigateur.'))
      } catch (e) {
        if (active(form)) error(e.message === 'conflict' ? conflict() : local())
      } finally {
        title.disabled = save.disabled = false
        approval = undefined
      }
    }
  }

  async function projectDialog() {
    menu()
    dialog(
      t('Projects', 'Projets'),
      '<div class="stack"><p class="hint">' +
        caution() +
        '</p>' +
        '<div class="row"><button class="primary" data-import>' +
        t('Open a file', 'Ouvrir un fichier') +
        '</button><button data-demo>' +
        t('Load example', 'Charger l’exemple') +
        '</button></div>' +
        '<h3>' +
        t('In this browser', 'Dans ce navigateur') +
        '</h3><div data-saved class="stack">…</div>' +
        status +
        '</div>',
    )
    find('[data-import]').onclick = importDialog
    find('[data-demo]').onclick = async () => {
      try {
        await demo()
      } catch {
        error(t('Could not load the example.', 'Impossible de charger l’exemple.'))
      }
    }
    const list = find('[data-saved]')
    try {
      const saved = await projects('list')
      if (!active(list)) return
      list.textContent = saved.length ? '' : t('No projects saved here yet.', 'Aucun projet enregistré ici.')
      for (const item of saved.sort((a, b) => b.saved - a.saved)) {
        const card = document.createElement('section')
        card.className = 'panel'
        const when = new Date(item.saved).toLocaleString(t('en-CA', 'fr-CA'))
        card.innerHTML =
          '<h3 style="overflow-wrap:anywhere">' +
          esc(item.name) +
          '</h3><small>' +
          item.count +
          ' × ' +
          item.width +
          ' · ' +
          esc(when) +
          '</small><div class="row">' +
          '<button data-load>' +
          t('Open', 'Ouvrir') +
          '</button><button class="danger" data-delete>' +
          t('Delete', 'Supprimer') +
          '</button></div>'
        list.append(card)
        card.querySelector('[data-load]').onclick = async () => {
          try {
            const p = validateProject(await projects('load', item.name))
            if (active(card)) start(p, p.name, p.example)
          } catch {
            if (active(card)) error(invalid())
          }
        }
        card.querySelector('[data-delete]').onclick = () => {
          const actions = card.querySelector('.row')
          actions.innerHTML =
            '<button class="danger">' +
            t('Confirm deletion', 'Confirmer la suppression') +
            '</button><button>' +
            t('Cancel', 'Annuler') +
            '</button>'
          actions.lastElementChild.onclick = projectDialog
          actions.firstElementChild.onclick = async () => {
            try {
              await projects('delete', item.name, item.revision)
              if (active(card)) projectDialog()
            } catch (e) {
              if (active(card)) error(e.message === 'conflict' ? conflict() : local())
            }
          }
        }
      }
    } catch {
      if (active(list)) {
        list.textContent = ''
        error(local())
      }
    }
  }

  function importDialog() {
    menu()
    dialog(
      t('Import data', 'Importer des données'),
      '<form class="stack">' +
        '<label>' +
        t('File', 'Fichier') +
        ' · CSV, TSV, XLSX, Parquet, SQLite, JSON (PlantMV Web)' +
        '<input name="file" type="file" accept=".csv,.tsv,.txt,.xlsx,.parquet,.db,.sqlite,.sqlite3,.json"></label>' +
        '<div data-db hidden><label>' +
        t('SQLite table', 'Table SQLite') +
        '<select name="dbtable"></select></label><small>' +
        t(
          'Use a complete database export with committed data. Only ordinary tables can be opened. Binary fields are unsupported.',
          'Utilisez une copie complète avec les données validées. Seules les tables ordinaires sont accessibles. Les champs binaires sont incompatibles.',
        ) +
        ' <a href="./sqlite-notice.txt" target="_blank" rel="noopener">' +
        t('Licence', 'Licence') +
        '</a></small></div>' +
        '<label>' +
        t(
          'Or paste delimited text with column names',
          'Ou collez du texte délimité avec les noms des colonnes',
        ) +
        '<textarea name="text" rows="3" spellcheck="false" placeholder="time,value"></textarea></label>' +
        '<div class="controls"><label>' +
        t('Separator', 'Séparateur') +
        '<select name="sep"><option value="">' +
        t('Automatic', 'Automatique') +
        '</option>' +
        '<option value=",">' +
        t('Comma', 'Virgule') +
        '</option><option value=";">' +
        t('Semicolon', 'Point-virgule') +
        '</option><option value="tab">' +
        t('Tab', 'Tabulation') +
        '</option><option value="|">|</option></select></label>' +
        '<label>' +
        t('Text encoding', 'Encodage du texte') +
        '<select name="encoding"><option>UTF-8</option><option>Windows-1252</option><option>UTF-16LE</option></select></label>' +
        '<label>' +
        t('XLSX sheet', 'Feuille XLSX') +
        '<input type="number" name="sheet" min="1" value="1" required style="width:6em"></label></div>' +
        '<p class="hint">' +
        t(
          'Use the first row for column names. Dates without a time zone are read as UTC. JSON must be a PlantMV Web project.',
          'La première ligne contient les noms des colonnes. Les dates sans fuseau sont lues en UTC. Le JSON doit être un projet PlantMV Web.',
        ) +
        '</p><div data-preview></div>' +
        status +
        '<div class="row">' +
        '<button type="submit" class="primary">' +
        t('Open', 'Ouvrir') +
        '</button>' +
        '<button type="button" data-inspect>' +
        t('Preview', 'Aperçu') +
        '</button></div>' +
        '<small>' +
        caution() +
        '</small></form>',
    )
    const form = find('form'),
      fields = form.elements,
      preview = find('[data-preview]')
    const dbBox = find('[data-db]'),
      picker = fields.dbtable
    const isDatabase = (file) => /\.(db|sqlite|sqlite3)$/i.test(file?.name ?? '')
    const dbError = () =>
      t(
        'Choose a valid SQLite file with a nonempty ordinary table and no binary fields.',
        'Choisissez un fichier SQLite valide contenant une table ordinaire non vide sans champs binaires.',
      )
    let cached,
      db,
      serial = 0
    function dispose() {
      serial++
      db?.close()
      db = null
      dbBox.hidden = true
      picker.required = false
      picker.replaceChildren()
    }
    modal.addEventListener('close', dispose, { once: true })
    async function discover(file) {
      dispose()
      if (!isDatabase(file)) return
      const token = serial
      dbBox.hidden = false
      picker.required = true
      picker.add(new Option(t('Reading tables…', 'Lecture des tables…'), ''))
      try {
        const { openSQLite } = await import('./sqlite.js')
        const next = await openSQLite(await file.arrayBuffer())
        if (serial !== token || !active(form)) {
          next.close()
          return
        }
        db = next
        picker.replaceChildren()
        if (db.tables.length > 1) picker.add(new Option(t('Select a table', 'Choisir une table'), ''))
        for (const name of db.tables) picker.add(new Option(name, name))
      } catch {
        if (serial === token && active(form)) {
          dispose()
          error(dbError())
        }
      }
    }
    form.oninput = (e) => {
      if (e.target === fields.file && fields.file.files.length) fields.text.value = ''
      if (e.target === fields.text) fields.file.value = ''
      cached = null
      preview.textContent = ''
      find('[data-error]').hidden = true
      if (e.target === fields.file || e.target === fields.text) discover(fields.file.files[0])
    }
    const parse = async (file) => {
      const sep = fields.sep.value === 'tab' ? '\t' : fields.sep.value
      if (!file) return parseText(fields.text.value, sep)
      const ext = file.name.split('.').pop().toLowerCase()
      if (isDatabase(file)) {
        if (!db) throw Error('file')
        return db.read(picker.value)
      }
      if (ext === 'json') return validateProject(JSON.parse((await file.text()).replace(/^\ufeff/, '')))
      if (ext === 'xlsx') {
        const { readSheet } = await import('./readers.js')
        return fromMatrix(await readSheet(file, Number(fields.sheet.value)))
      }
      if (ext === 'parquet') {
        const { parquetReadObjects } = await import('./readers.js')
        return fromRecords(await parquetReadObjects({ file: await file.arrayBuffer() }))
      }
      if (file.name.includes('.') && !['csv', 'tsv', 'txt'].includes(ext)) throw Error('format')
      const source = new TextDecoder(fields.encoding.value, { fatal: true }).decode(await file.arrayBuffer())
      return parseText(source, sep || (ext === 'tsv' ? '\t' : ''))
    }
    const run = async (inspect) => {
      if (!form.reportValidity()) return
      const file = fields.file.files[0]
      if (!file && !fields.text.value.trim()) {
        error(t('Select a file or paste text.', 'Sélectionnez un fichier ou collez du texte.'))
        return
      }
      const controls = Array.from(fields)
      controls.forEach((el) => (el.disabled = true))
      find('[data-error]').hidden = true
      preview.textContent = t('Reading data…', 'Lecture des données…')
      try {
        const raw = cached || (await parse(file))
        if (!active(form)) return
        cached = raw
        const name =
          raw.name ||
          (file?.name.replace(/\.[^.]+$/, '') || t('Pasted data', 'Données collées')) +
            (isDatabase(file) ? ' · ' + picker.value : '')
        if (!inspect) {
          start(raw, name, raw.example === true)
          return
        }
        const keys = raw.columns.slice(0, 12)
        const cell = (x) => esc(String(x ?? '—').slice(0, 80))
        preview.innerHTML =
          '<h3>' +
          esc(name) +
          '</h3><small>' +
          size(raw) +
          ' · ' +
          t('First 5 rows, up to 12 columns', '5 premières lignes, jusqu’à 12 colonnes') +
          '</small>' +
          '<div class="scroll"><table><thead><tr>' +
          keys.map((k) => '<th>' + cell(k) + '</th>').join('') +
          '</tr></thead><tbody>' +
          raw.rows
            .slice(0, 5)
            .map((row) => '<tr>' + keys.map((k) => '<td>' + cell(row[k]) + '</td>').join('') + '</tr>')
            .join('') +
          '</tbody></table></div>'
      } catch {
        if (active(form)) {
          preview.textContent = ''
          error(
            isDatabase(file)
              ? dbError()
              : file?.name.toLowerCase().endsWith('.json')
                ? invalid()
                : t(
                    'Could not read the table. Check the format, sheet number, encoding, separator and unique headers. Parquet requires flat columns.',
                    'Lecture impossible. Vérifiez le format, le numéro de feuille, l’encodage, le séparateur et les en-têtes uniques. Les colonnes Parquet doivent être simples.',
                  ),
          )
        }
      } finally {
        controls.forEach((el) => (el.disabled = false))
      }
    }
    find('[data-inspect]').onclick = () => run(true)
    form.onsubmit = (e) => {
      e.preventDefault()
      run(false)
    }
  }
  return { importDialog, saveDialog, projectDialog }
}
