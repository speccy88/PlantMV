// Canvas traces keep exact values in the worksheet. Horizontal drag zooms by row.
export const palette = ['#00867d', '#5365ce', '#ce7619', '#be5481', '#437daf', '#658d30']
const finite = Number.isFinite
export function makeCharts(t, fmt, download) {
  const line = (el, series, labels, options = {}) => draw(el, series, labels, options, 'line')
  const scatter = (el, x, y, options = {}) =>
    draw(el, [{ values: y, name: options.yLabel || 'Y' }], x, options, 'scatter')
  const hist = (el, x, options = {}) => {
    const a = x.filter(finite)
    if (!a.length) {
      el.textContent = '—'
      return
    }
    let [min, max] = bounds(a)
    const n = max === min ? 1 : Math.min(28, Math.ceil(Math.sqrt(a.length)))
    const w = (max - min) / n || 1,
      bins = Array(n).fill(0)
    a.forEach((v) => bins[Math.min(n - 1, Math.floor((v - min) / w))]++)
    draw(
      el,
      [{ name: t('Count', 'Effectif'), values: bins }],
      bins.map((_, i) => min + (i + 0.5) * w),
      { ...options, w },
      'bar',
    )
  }
  function bounds(values) {
    let min = Infinity,
      max = -Infinity
    for (const v of values)
      if (finite(v)) {
        min = Math.min(v, min)
        max = Math.max(v, max)
      }
    return [min, max]
  }
  function draw(el, series, labels, o, kind) {
    if (!el) return
    el._resize?.disconnect()
    el.innerHTML =
      '<div class="key"></div><div class="graph"><canvas></canvas><div class="pointer" hidden></div><div class="tooltip" hidden></div></div>'
    const [key, graph] = el.children,
      [can, bar, tip] = graph.children
    const colors = series.map((s, i) => s.color || palette[i % palette.length])
    const isLine = kind === 'line',
      isBar = kind === 'bar'
    const cx = can.getContext('2d'),
      hidden = new Set()
    can.role = 'img'
    can.setAttribute('aria-label', series.map((s) => s.name).join(' · '))
    let from = 0,
      to = labels.length,
      drag = null,
      px,
      py,
      L,
      R,
      H,
      W,
      bot,
      top
    function action(content, fn, title) {
      const b = document.createElement('button')
      b.type = 'button'
      b.textContent = content
      b.title = title
      b.onclick = fn
      key.append(b)
      return b
    }
    series.forEach((s, i) => {
      const b = action(
        s.name || o.yLabel || 'Y',
        () => {
          if (hidden.has(i)) hidden.delete(i)
          else if (hidden.size + 1 < series.length) hidden.add(i)
          b.classList.toggle('muted', hidden.has(i))
          render()
        },
        t('Series', 'Série'),
      )
      b.style.setProperty('--color', colors[i])
      b.className = 'series'
      if (series.length === 1) b.disabled = true
    })
    const reset = action(
      '↺',
      () => {
        from = 0
        to = labels.length
        render()
      },
      t('Reset zoom', 'Réinitialiser le zoom'),
    )
    reset.hidden = true
    const exp = action(
      '',
      () => can.toBlob((b) => download('PlantMV.png', b, 'image/png')),
      t('Save chart as PNG', 'Enregistrer le graphique en PNG'),
    )
    exp.innerHTML =
      '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M12 2v13m-5-5 5 5 5-5M4 15v6h16v-6"/></svg>'
    exp.className = 'chart-save'
    const number = (v) =>
      finite(v)
        ? Math.abs(v) > 99999 || (Math.abs(v) > 0 && Math.abs(v) < 0.001)
          ? v.toExponential(1)
          : fmt(v, Math.abs(v) < 10 ? 2 : Math.abs(v) < 100 ? 1 : 0)
        : '—'
    const date = new Intl.DateTimeFormat(t('en-CA', 'fr-CA'), {
      timeZone: 'UTC',
      day: 'numeric',
      month: 'short',
    })
    function tick(x) {
      if (finite(x)) return number(x)
      if (/^\d{4}-\d\d-\d\d/.test(x) && finite(Date.parse(x)))
        return Date.parse(labels[to - 1]) - Date.parse(labels[from]) < 86400000 && x.length > 15
          ? x.slice(11, 16)
          : date.format(new Date(x))
      return String(x ?? '').slice(0, 14)
    }
    function render() {
      W = Math.round(graph.getBoundingClientRect().width)
      if (W < 80) return
      H = o.height || 250
      const d = Math.min(3, devicePixelRatio || 1)
      can.width = W * d
      can.height = H * d
      can.style.height = H + 'px'
      cx.scale(d, d)
      cx.fillStyle = 'white'
      cx.fillRect(0, 0, W, H)
      cx.font = '11px system-ui,sans-serif'
      top = 15
      bot = H - (o.xLabel ? 51 : 33)
      let lo = isBar ? 0 : Infinity,
        hi = -Infinity
      series.forEach((s, i) => {
        if (hidden.has(i)) return
        const [a, b] = bounds(s.values.slice(from, to))
        lo = Math.min(lo, a)
        hi = Math.max(hi, b)
      })
      if (!finite(hi)) {
        cx.fillStyle = '#748196'
        cx.fillText(t('No valid values', 'Aucune valeur valide'), 14, H / 2)
        return
      }
      const pad = (hi - lo || Math.abs(hi) || 1) * 0.08
      lo -= isBar ? 0 : pad
      hi += pad
      const rough = (hi - lo) / 4.5,
        power = 10 ** Math.floor(Math.log10(rough))
      const unit = ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((v) => v * power >= rough) || 10) * power
      lo = Math.floor(lo / unit) * unit
      hi = Math.ceil(hi / unit) * unit
      const vals = Array.from(
        { length: Math.min(10, Math.round((hi - lo) / unit) + 1) },
        (_, i) => lo + i * unit,
      )
      const axis = (v) =>
        Math.abs(v) < unit / 100
          ? '0'
          : unit < 0.001 || Math.abs(v) > 99999
            ? v.toExponential(1)
            : fmt(v, Math.max(0, Math.min(4, 1 - Math.floor(Math.log10(unit)))))
      L = Math.max(30, ...vals.map((v) => cx.measureText(axis(v)).width + 10))
      R = W - 18
      py = (v) => bot - ((v - lo) / (hi - lo)) * (bot - top)
      let [min, max] = kind === 'scatter' ? bounds(labels) : [from, to - 1]
      if (isBar) {
        min -= 0.5
        max += 0.5
      }
      if (min === max) {
        min -= 1
        max += 1
      }
      px = (v) => L + ((v - min) / (max - min)) * (R - L)
      cx.textAlign = 'right'
      cx.textBaseline = 'middle'
      cx.fillStyle = '#63758a'
      cx.strokeStyle = '#e8edf2'
      vals.forEach((v) => {
        const y = py(v)
        cx.fillText(axis(v), L - 10, y)
        cx.beginPath()
        cx.moveTo(L, y)
        cx.lineTo(R, y)
        cx.stroke()
      })
      cx.textAlign = 'center'
      const ticks = Math.max(1, Math.min(to - from - 1, Math.floor((R - L) / 77)))
      for (let i = 0; i <= ticks; i++) {
        const x = min + ((max - min) * i) / ticks
        const v =
          kind === 'scatter' ? number(x) : tick(labels[Math.min(to - 1, Math.max(from, Math.round(x)))])
        cx.fillText(
          v,
          Math.min(W - cx.measureText(v).width / 2 - 1, Math.max(cx.measureText(v).width / 2, px(x))),
          bot + 18,
        )
      }
      if (o.xLabel) cx.fillText(o.xLabel, (L + R) / 2, H - 9, R - L)
      series.forEach(({ values }, i) => {
        if (hidden.has(i)) return
        cx.strokeStyle = colors[i]
        cx.fillStyle = colors[i]
        cx.lineWidth = o.width || 1.65
        cx.lineJoin = 'round'
        if (isLine) {
          let start = null,
            end
          function flush() {
            if (start == null) return
            cx.stroke()
            if (start === end) {
              cx.fillRect(px(end) - 2, py(values[end]) - 2, 4, 4)
            }
            if (o.area) {
              cx.lineTo(px(end), bot)
              cx.lineTo(px(start), bot)
              cx.closePath()
              const g = cx.createLinearGradient(0, top, 0, bot)
              g.addColorStop(0, colors[i] + '44')
              g.addColorStop(1, colors[i] + '03')
              cx.fillStyle = g
              cx.fill()
              cx.fillStyle = colors[i]
            }
            start = null
          }
          for (let j = from; j < to; j++) {
            if (!finite(values[j])) {
              flush()
              continue
            }
            if (start === null) {
              start = j
              cx.beginPath()
              cx.moveTo(px(j), py(values[j]))
            } else cx.lineTo(px(j), py(values[j]))
            end = j
          }
          flush()
        } else if (isBar) {
          const w = (R - L) / labels.length
          values.forEach((v, j) => {
            cx.fillStyle = o.color || palette[1]
            cx.fillRect(px(j) - w / 2 + 1, py(v), Math.max(1, w - 2), bot - py(v))
          })
        } else {
          cx.globalAlpha = 0.52
          values.forEach((v, j) => {
            if (!finite(labels[j]) || !finite(v)) return
            cx.beginPath()
            cx.arc(px(labels[j]), py(v), 2.7, 0, 2 * Math.PI)
            cx.fill()
          })
          cx.globalAlpha = 1
        }
      })
      reset.hidden = from === 0 && to === labels.length
    }
    function hide() {
      bar.hidden = tip.hidden = true
    }
    const index = (x) =>
      Math.max(from, Math.min(to - 1, Math.round(from + ((x - L) / (R - L)) * (to - from - 1))))
    can.onpointermove = (e) => {
      if (!px) return
      const x = e.offsetX
      let j = isBar ? Math.max(0, Math.min(to - 1, Math.floor(((x - L) / (R - L)) * to))) : index(x)
      if (kind === 'scatter') {
        let min = Infinity
        labels.forEach((v, k) => {
          const y = series[0].values[k]
          if (!finite(v) || !finite(y)) return
          const dist = (px(v) - x) ** 2 + (py(y) - e.offsetY) ** 2
          if (dist < min) {
            min = dist
            j = k
          }
        })
      }
      tip.hidden = false
      bar.hidden = kind === 'scatter'
      const spot = px(kind === 'scatter' ? labels[j] : j)
      bar.style.cssText = 'left:' + spot + 'px;top:' + top + 'px;height:' + (bot - top) + 'px'
      tip.textContent = [
        isBar ? number(labels[j] - o.w / 2) + ' – ' + number(labels[j] + o.w / 2) : labels[j],
        ...series.map((s, i) => (hidden.has(i) ? '' : s.name + '  ' + fmt(s.values[j], 4))).filter(Boolean),
      ].join('\n')
      tip.style.left =
        Math.max(0, Math.min(spot > W / 2 ? spot - tip.offsetWidth - 10 : spot + 9, W - tip.offsetWidth)) +
        'px'
    }
    can.onpointerleave = () => {
      hide()
      drag = null
    }
    can.onpointerdown = (e) => {
      drag = index(e.offsetX)
      can.onpointermove(e)
    }
    can.onpointerup = (e) => {
      const j = index(e.offsetX)
      if (isLine && drag !== null && Math.abs(drag - j) > 3) {
        from = Math.min(j, drag)
        to = Math.max(j, drag) + 1
        hide()
        render()
      }
      drag = null
    }
    el._resize = new ResizeObserver(() => {
      if (Math.round(graph.clientWidth) !== W) render()
    })
    el._resize.observe(graph)
    render()
  }
  return { line, scatter, hist }
}
