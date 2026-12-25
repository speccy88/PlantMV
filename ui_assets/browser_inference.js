// Each invocation computes one complete observation. The intercept is added in double
// precision after reading the dot products back from the device.
async function predictGPU(inputs, weights, rows, tr) {
  if (!navigator.gpu) throw new Error(tr("WebGPU est indisponible dans ce navigateur.", "WebGPU is unavailable in this browser."));
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error(tr("Aucun adaptateur WebGPU accessible.", "No WebGPU adapter is available."));
  const device = await adapter.requestDevice();
  const buffers = [];
  const buffer = (size, usage) => {
    const mem = device.createBuffer({size, usage});
    buffers.push(mem);
    return mem;
  };
  try {
    device.pushErrorScope("validation");
    const shader = device.createShaderModule({code: `
      @group(0) @binding(0) var<storage,read> x: array<f32>;
      @group(0) @binding(1) var<storage,read> w: array<f32>;
      @group(0) @binding(2) var<storage,read_write> y: array<f32>;
      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        let row = id.x;
        if (row >= arrayLength(&y)) { return; }
        let cols = arrayLength(&w);
        var sum = 0.0;
        for (var j = 0u; j < cols; j++) { sum += x[row*cols+j] * w[j]; }
        y[row] = sum;
      }`});
    const pipeline = await device.createComputePipelineAsync({
      layout:"auto", compute:{module:shader, entryPoint:"main"}
    });
    const write = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const x = buffer(inputs.byteLength, write);
    const w = buffer(weights.byteLength, write);
    device.queue.writeBuffer(x, 0, inputs);
    device.queue.writeBuffer(w, 0, weights);
    const y = buffer(rows*4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const read = buffer(rows*4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const group = device.createBindGroup({
      layout:pipeline.getBindGroupLayout(0),
      entries:[x,w,y].map((mem,binding) => ({binding,resource:{buffer:mem}}))
    });
    const command = device.createCommandEncoder();
    const pass = command.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(rows/64));
    pass.end();
    command.copyBufferToBuffer(y,0,read,0,rows*4);
    device.queue.submit([command.finish()]);
    const error = await device.popErrorScope();
    if (error) throw new Error(error.message);
    await read.mapAsync(GPUMapMode.READ);
    const output = new Float32Array(read.getMappedRange().slice(0));
    const info = adapter.info;
    const label = info?.description || info?.architecture || info?.vendor;
    const fallback = info?.isFallbackAdapter || /swiftshader|llvmpipe/i.test(label || "");
    const engine = ["WebGPU", label, fallback ? tr("adaptateur de repli", "fallback adapter") : ""].filter(Boolean).join(" · ");
    return {output, engine};
  } finally {
    for (const mem of buffers) mem.destroy();
    device.destroy();
  }
}

async function predictWebNN(inputs, weights, rows, tr) {
  if (!navigator.ml || !globalThis.MLGraphBuilder) {
    throw new Error(tr("WebNN est indisponible. Vérifiez la prise en charge dans Edge et les pilotes Ryzen AI.", "WebNN is unavailable. Check Edge support and the Ryzen AI drivers."));
  }
  // Current WebNN contexts expose preferences; older Edge versions use deviceType.
  const ctx = await navigator.ml.createContext({
    accelerated:true, powerPreference:"low-power", deviceType:"npu"
  });
  let graph, x, y;
  try {
    const builder = new MLGraphBuilder(ctx);
    const shape = [rows, weights.length];
    const spec = {dataType:"float32", shape};
    const input = builder.input("input", spec);
    const w = builder.constant({dataType:"float32",shape:[weights.length,1]}, weights);
    graph = await builder.build({prediction:builder.matmul(input, w)});
    x = await ctx.createTensor({...spec,writable:true});
    y = await ctx.createTensor({dataType:"float32",shape:[rows,1],readable:true});
    ctx.writeTensor(x, inputs);
    ctx.dispatch(graph,{input:x},{prediction:y});
    const output = new Float32Array(await ctx.readTensor(y));
    const devices = Array.from(graph.devices || []);
    return {output, engine:devices.length ? "WebNN · " + devices.join(", ") :
      tr("WebNN · périphérique physique non indiqué par le navigateur", "WebNN · the browser did not report the physical device")};
  } finally {
    y?.destroy();
    x?.destroy();
    graph?.destroy();
    ctx.destroy();
  }
}

export default function renderInference({parentElement, data}) {
  const section = parentElement.querySelector("section");
  const status = section.querySelector("[role=status]");
  const download = section.querySelector("a");
  const buttons = [...section.querySelectorAll("button")];
  // The renderer is shared, but each render uses the current session language.
  const tr = (fr, en) => data.language === "en" ? en : fr;
  section.setAttribute("aria-label", tr("Calcul local des prédictions", "Local predictions"));
  for (const button of buttons) {
    const engine = button.dataset.engine === "gpu" ? "WebGPU" : "WebNN";
    button.textContent = tr("Calculer avec ", "Calculate with ") + engine;
  }
  download.textContent = tr("Télécharger les prédictions (CSV)", "Download predictions (CSV)");
  download.download = tr("predictions-navigateur.csv", "browser-predictions.csv");
  let active = true;
  let url;
  const clearFile = () => {
    if (url) URL.revokeObjectURL(url);
    url = undefined;
    download.hidden = true;
    download.removeAttribute("href");
  };
  const run = async (backend) => {
    clearFile();
    buttons.forEach(b => { b.disabled = true; });
    status.textContent = tr("Calcul des prédictions en cours…", "Calculating predictions…");
    try {
      if (!window.isSecureContext) throw new Error(tr("Ouvrez PlantMV avec HTTPS ou localhost.", "Open PlantMV over HTTPS or localhost."));
      const bytes = Uint8Array.from(atob(data.input), c => c.charCodeAt(0));
      const x = new Float32Array(bytes.buffer);
      const w = Float32Array.from(data.weights);
      const begin = performance.now();
      const {output,engine} = await backend(x, w, data.positions.length, tr);
      if (!active) return;
      const predicted = Float64Array.from(output, dot => data.offset + data.scale * dot);
      if (predicted.length !== data.positions.length || !predicted.every(Number.isFinite)) {
        throw new Error(tr("Résultat numérique invalide pour ce lot.", "Invalid numerical result for this batch."));
      }
      let error = 0;
      data.sample.forEach((position, i) => {
        const difference = Math.abs(predicted[position] - data.reference[i]);
        error = Math.max(error, difference);
        if (difference > 5e-5 * data.scale + 1e-12 * Math.abs(data.reference[i])) {
          throw new Error(tr("L’écart avec la référence Python dépasse la tolérance du calcul en simple précision.", "The difference from the Python reference exceeds the single-precision tolerance."));
        }
      });
      const elapsed = performance.now() - begin;
      const records = [tr("Ligne source,Prédiction", "Source row,Prediction")];
      let j = 0;
      data.ids.forEach((id, i) => {
        // Source indices can be textual. Keep spreadsheet formula prefixes inert.
        const text = /^[=+@\t\r-]/.test(id) && !/^-?\d+$/.test(id) ? "'" + id : id;
        const value = data.positions[j] === i ? predicted[j++] : "";
        records.push('"' + text.replaceAll('"','""') + '",' + value);
      });
      url = URL.createObjectURL(new Blob(["\uFEFF"+records.join("\r\n")],{type:"text/csv;charset=utf-8"}));
      download.href = url;
      download.hidden = false;
      const count = predicted.length;
      const duration = Math.round(elapsed);
      const checks = data.sample.length;
      status.textContent = engine + " · " + tr(
        `${count} prédictions · ${duration} ms (initialisation et transfert compris). Écart maximal avec Python sur ${checks} observations de contrôle`,
        `${count} predictions · ${duration} ms (including setup and transfer). Maximum difference from Python on ${checks} check observations`
      ) + " · " + error.toPrecision(3) + ".";
    } catch (err) {
      if (active) status.textContent = tr("Calcul local indisponible. ", "Local calculation unavailable. ") + err.message;
    } finally {
      if (active) buttons.forEach(b => { b.disabled = false; });
    }
  };
  clearFile();
  status.textContent = "";
  for (const button of buttons) {
    button.disabled = false;
    button.onclick = () => run(button.dataset.engine === "gpu" ? predictGPU : predictWebNN);
  }
  return () => {
    active = false;
    clearFile();
    buttons.forEach(b => { b.onclick = null; });
  };
}
