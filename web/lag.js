// Correlate X[i] with Y[i + lag]. Only finite pairs are eligible.
// The default double precision calculation updates centered sums in one pass.
export function atLag(x, y, lag) {
  let n = 0,
    mx = 0,
    my = 0,
    xx = 0,
    yy = 0,
    xy = 0
  for (let i = Math.max(0, -lag); i < Math.min(x.length, y.length - lag); i++) {
    const a = x[i],
      b = y[i + lag]
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue
    n++
    const dx = a - mx,
      dy = b - my
    mx += dx / n
    my += dy / n
    xx += dx * (a - mx)
    yy += dy * (b - my)
    xy += dx * (b - my)
  }
  return { lag, n, r: n >= 3 && xx > 0 && yy > 0 ? Math.min(1, Math.max(-1, xy / Math.sqrt(xx * yy))) : null }
}
const shader = `
struct Sums {
  linear: vec4f,
  squares: vec2f,
}
@group(0) @binding(0) var<storage,read> xy: array<vec4f>;
@group(0) @binding(1) var<storage,read_write> results: array<vec4f>;
var<workgroup> totals: array<Sums,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) j: u32) {
  let shift = i32(g.x) - i32(arrayLength(&results)/2u);
  let size = i32(arrayLength(&xy));
  var acc = Sums(vec4f(0.0),vec2f(0.0));
  for(var p = max(0,-shift)+i32(j);p<min(size,size-shift);p+=128){
    let a = xy[p];
    let b = xy[p+shift];
    if (a.z*b.w>0.0) {
      acc.linear += vec4f(a.x,b.y,a.x*b.y,1.0);
      acc.squares += vec2f(a.x*a.x,b.y*b.y);
    }
  }
  totals[j] = acc;
  workgroupBarrier();
  for(var d=64u; d>0u; d=d/2u){
    if(j<d){
      totals[j].linear += totals[j+d].linear;
      totals[j].squares += totals[j+d].squares;
    }
    workgroupBarrier();
  }
  if(j==0u){
    let sums=totals[0].linear;
    let q=totals[0].squares;
    let centered=q-sums.xy*sums.xy/max(1.0,sums.w);
    let cov=sums.z-sums.x*sums.y/max(1.0,sums.w);
    // Small pairwise variances may suffer from cancellation. Mark for CPU replay.
    var r=2.0;
    if(all(centered>q*0.01)){
      r=cov/sqrt(centered.x*centered.y);
    }
    results[g.x]=vec4f(r,sums.w,centered);
  }
}`
function scale(values, buf, index) {
  let mean = 0,
    n = 0,
    s = 0
  for (const v of values)
    if (Number.isFinite(v)) {
      const delta = v - mean
      mean += delta / ++n
      s += delta * (v - mean)
    }
  const std = Math.sqrt(s / n) || 1
  values.forEach((v, i) => {
    if (!Number.isFinite(v)) return
    buf[i * 4 + index] = (v - mean) / std
    buf[i * 4 + index + 2] = 1
  })
}
export async function gpuLags(x, y, radius) {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw Error('WebGPU')
  const device = await adapter.requestDevice()
  try {
    const count = 2 * radius + 1,
      bytes = count * 16
    if (x.length * 16 > device.limits.maxStorageBufferBindingSize) throw Error('Size')
    const values = new Float32Array(x.length * 4)
    scale(x, values, 0)
    scale(y, values, 1)
    const U = GPUBufferUsage
    const input = device.createBuffer({ size: values.byteLength, usage: U.STORAGE | U.COPY_DST })
    const result = device.createBuffer({ size: bytes, usage: U.STORAGE | U.COPY_SRC })
    const read = device.createBuffer({ size: bytes, usage: U.MAP_READ | U.COPY_DST })
    device.queue.writeBuffer(input, 0, values)
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' },
    })
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input } },
        { binding: 1, resource: { buffer: result } },
      ],
    })
    const cmd = device.createCommandEncoder()
    const pass = cmd.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(count)
    pass.end()
    cmd.copyBufferToBuffer(result, 0, read, 0, bytes)
    device.queue.submit([cmd.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const a = new Float32Array(read.getMappedRange())
    const output = Array.from({ length: count }, (_, i) => {
      const r = a[i * 4],
        n = a[i * 4 + 1],
        lag = i - radius
      if (n < 3) return { n, r: null, lag }
      if (!Number.isFinite(r) || Math.abs(r) > 1) return atLag(x, y, lag)
      return { n, r, lag }
    })
    read.unmap()
    return output
  } finally {
    device.destroy()
  }
}
export function mountLags(ctx, el, xKey, yKey) {
  const { rows, t, esc, line, fmt, csv, state: s } = ctx
  const max = Math.min(2048, Math.floor(rows.length / 2), Math.floor((200000000 / rows.length - 1) / 2))
  if (max < 1 || rows.length < 5) return
  el.innerHTML =
    '<div class="panel stack"><h2>' +
    t('Lag correlations', 'Corrélations décalées') +
    '</h2>' +
    '<p class="hint">' +
    t(
      'A positive lag pairs an earlier X value with a later Y value. Lags count filtered rows, including across gaps and campaigns. Check spacing before interpreting a delay.',
      'Un décalage positif associe X à une valeur ultérieure de Y. Le calcul compte les lignes filtrées, même entre campagnes et en cas de lacune. Vérifiez les intervalles avant d’interpréter un délai.',
    ) +
    '</p>' +
    '<form class="controls"><label>' +
    t('Maximum lag (rows)', 'Décalage maximal (lignes)') +
    '<input type="number" required min="1" max="' +
    max +
    '" value="' +
    Math.max(1, Math.min(max, Number(s.radius) || 24)) +
    '"></label>' +
    '<label><input type="checkbox" ' +
    (s.gpu ? 'checked' : '') +
    '> WebGPU (FP32)</label><button class="primary">' +
    t('Calculate', 'Calculer') +
    '</button></form>' +
    '<div role="status"></div><div data-trace></div><div><button type="button" hidden>CSV</button></div></div>'
  const form = el.querySelector('form'),
    msg = el.querySelector('[role=status]'),
    btn = form.querySelector('button')
  const trace = el.querySelector('[data-trace]'),
    save = el.querySelector('[type=button]')
  form.onsubmit = async (e) => {
    e.preventDefault()
    btn.disabled = true
    save.hidden = true
    trace.replaceChildren()
    msg.textContent = t('Calculating…', 'Calcul en cours…')
    const k = (s.radius = Number(form.elements[0].value))
    const gpu = (s.gpu = form.elements[1].checked)
    const x = rows.map((r) => r[xKey]),
      y = rows.map((r) => r[yKey])
    let output
    if (gpu) {
      try {
        output = await gpuLags(x, y, k)
      } catch {
        /* CPU fallback */
      }
    }
    const used = !!output
    if (!output) {
      output = []
      let start = performance.now()
      for (let lag = -k; lag <= k; lag++) {
        output.push(atLag(x, y, lag))
        if (performance.now() - start > 24) {
          await new Promise((resolve) => setTimeout(resolve, 0))
          if (!el.isConnected) return
          start = performance.now()
        }
      }
    }
    if (!el.isConnected) return
    btn.disabled = false
    const best = output
      .filter((p) => p.r != null)
      .sort((a, b) => Math.abs(b.r) - Math.abs(a.r) || Math.abs(a.lag) - Math.abs(b.lag))[0]
    const engine = used
      ? 'WebGPU (FP32)'
      : gpu
        ? t('WebGPU unavailable · CPU', 'WebGPU indisponible · CPU')
        : 'CPU (FP64)'
    if (!best) {
      msg.textContent = engine + ' · ' + t('No estimable correlations.', 'Aucune corrélation estimable.')
      return
    }
    const exact = atLag(x, y, best.lag)
    msg.innerHTML =
      '<strong>' +
      esc(engine) +
      '</strong> · ' +
      t('Peak absolute correlation at lag ', 'Corrélation absolue maximale au décalage ') +
      best.lag +
      ' · r = ' +
      fmt(exact.r, 5) +
      ' · n = ' +
      fmt(exact.n, 0) +
      (used ? ' · ' + t('Peak checked on CPU', 'Pic vérifié sur processeur') : '')
    line(
      trace,
      [{ name: xKey + ' → ' + yKey, values: output.map((p) => p.r) }],
      output.map((p) => p.lag),
      { xLabel: t('Lag (rows)', 'Décalage (lignes)'), height: 220 },
    )
    save.hidden = false
    save.onclick = () =>
      csv(
        'PlantMV-lags.csv',
        output.map((p) => ({ X: xKey, Y: yKey, ...p, engine })),
      )
  }
}
