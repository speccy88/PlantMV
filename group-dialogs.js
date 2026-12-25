import { groups, styles, categories, color, letter } from './groups.js'
const chip = (g) => `<i class="group-chip" style="background:${color(g)}">${letter(g)}</i>`
export function groupDialogs(ctx, dialog, modal, manager, refresh) {
  const { t, esc, fmt, columns, allRows, time, rows } = ctx
  const { session, labels, group, assign, rename } = manager
  function byCategory() {
    const choices = columns
      .filter((k) => k !== time)
      .map((key) => ({ key, levels: categories(allRows, key) }))
      .filter((c) => c.levels.length)
    if (!choices.length) {
      dialog(
        t('Highlight by category', 'Surligner par catégorie'),
        `<p>${t('Choose a worksheet with a column containing two to five distinct values. For continuous measurements, use By value to select an interval.', 'Choisissez une feuille avec une colonne de deux à cinq valeurs distinctes. Pour les mesures continues, utilisez Par valeur pour sélectionner un intervalle.')}</p>`,
      )
      return
    }
    dialog(
      t('Highlight by category', 'Surligner par catégorie'),
      `<form class="stack">
      <label>${t('Category column', 'Colonne de catégorie')}
      <select name="column">${choices.map(({ key }, i) => `<option value="${i}" ${key === 'grade' ? 'selected' : ''}>${esc(key)}</option>`).join('')}</select></label>
      <div data-levels></div><p class="hint">${t('Columns with two to five distinct values are listed. This replaces the groups and names on the full worksheet, including filtered-out rows. Missing values remain unmarked. Use Undo to restore the previous groups.', 'Les colonnes de deux à cinq valeurs distinctes sont proposées. Cette opération remplace les groupes et les noms de toute la feuille, y compris les lignes filtrées. Les valeurs manquantes restent sans couleur. Annuler restaure les groupes précédents.')}</p>
      <div class="row"><button class="primary" type="submit">${t('Assign colours', 'Attribuer les couleurs')}</button></div>
    </form>`,
    )
    const form = modal.querySelector('form'),
      field = form.elements.column
    const preview = () => {
      const { levels } = choices[Number(field.value)]
      const skipped = allRows.length - levels.reduce((total, v) => total + v.n, 0)
      form.querySelector('[data-levels]').innerHTML =
        levels
          .map(
            ({ id, label, n }) =>
              `<div class="level-row">${chip(id)}<b>${esc(label)}</b><span class="spacer"></span>${fmt(n)}</div>`,
          )
          .join('') +
        (skipped
          ? `<div class="level-row">${t('Unmarked', 'Sans couleur')}<span class="spacer"></span>${fmt(skipped)}</div>`
          : '')
    }
    field.onchange = preview
    form.onsubmit = (e) => {
      e.preventDefault()
      assign(allRows, choices[Number(field.value)].key)
      modal.close()
      refresh()
    }
    preview()
  }
  function manage() {
    const counts = new Map(groups.map((g) => [g, 0]))
    for (const row of rows) if (group(row)) counts.set(group(row), counts.get(group(row)) + 1)
    dialog(
      t('Highlight groups', 'Groupes de surlignage'),
      `<form class="stack">
      <p class="hint">${t('Name a group or isolate its points in the worksheet and linked charts. Trends keep the other rows visible for context. Analysis samples and fitted models stay unchanged.', 'Nommez un groupe ou isolez ses points dans la feuille et les graphiques liés. Les tendances conservent les autres lignes pour donner le contexte. Les échantillons et modèles restent inchangés.')}</p>
      <div>${groups.map((g) => `<label class="level-row">${chip(g)}<input name="${g}" maxlength="60" aria-label="${letter(g)}" placeholder="${t(styles[g][1], styles[g][2])}" value="${esc(labels[g] || '')}"><span>${fmt(counts.get(g))}</span></label>`).join('')}</div>
      <label>${t('Focus on', 'Isoler')}<select name="focusGroup"><option value="">${t('All observations', 'Toutes les observations')}</option>
        ${groups.map((g) => `<option value="${g}" ${session.focus === g ? 'selected' : ''} ${!counts.get(g) ? 'disabled' : ''}>${letter(g)} · ${esc(labels[g] || t(styles[g][1], styles[g][2]))}</option>`).join('')}
      </select></label>
      <div class="row"><button type="submit" class="primary">${t('Apply', 'Appliquer')}</button><span class="spacer"></span><button type="button" data-reset-names>${t('Reset names', 'Réinitialiser les noms')}</button></div>
    </form>`,
    )
    const form = modal.querySelector('form')
    const update = () =>
      groups.forEach((g, i) => {
        const field = form.elements[g]
        form.elements.focusGroup.options[i + 1].textContent =
          letter(g) + ' · ' + (field.value.trim() || field.placeholder)
      })
    form.oninput = update
    form.querySelector('[data-reset-names]').onclick = () => {
      for (const g of groups) form.elements[g].value = ''
      update()
    }
    form.onsubmit = (e) => {
      e.preventDefault()
      rename(Object.fromEntries(groups.map((g) => [g, form.elements[g].value])))
      session.focus = form.elements.focusGroup.value || null
      session.mode = null
      modal.close()
      refresh()
    }
  }
  return { manage, byCategory }
}
