export default function renderPeriod({data, parentElement, setTriggerValue}) {
  const root = parentElement.querySelector(".period-overview");
  const track = root.querySelector(".period-track");
  const canvas = root.querySelector("canvas");
  const band = root.querySelector(".period-band");
  const handles = Array.from(root.querySelectorAll(".period-handle"));
  const status = root.querySelector("output");
  const limits = root.querySelectorAll(".period-limits span");
  const clamp = (n, lower = 0, upper = 1) => Math.max(lower, Math.min(upper, n));

  // Render all wall-clock labels in UTC. Naive source times are encoded as wall-clock
  // values on this same scale and retain their source clock on every client.
  const dateFormat = new Intl.DateTimeFormat(data.en ? "en-CA" : "fr-CA", {
    timeZone: "UTC", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
    ...(data.precise ? { fractionalSecondDigits: 3 } : {})
  });
  const label = value => dateFormat.format(new Date(data.firstMs + value * data.spanMs));
  const boundaries = data.en ? ["Start", "End"] : ["Début", "Fin"];
  handles.forEach((handle, i) => handle.setAttribute("aria-label", boundaries[i]));
  const values = [data.start, data.end];
  const fixed = data.fixed;
  root.querySelector(".period-variable").textContent = data.name;
  root.querySelector(".period-zone").textContent = data.utc ? "UTC" : "";
  limits[0].textContent = label(0);
  limits[1].textContent = label(1);

  function paintSelection() {
    band.style.left = values[0] * 100 + "%";
    band.style.width = (values[1] - values[0]) * 100 + "%";
    handles.forEach((handle, i) => {
      handle.style.left = values[i] * 100 + "%";
      handle.setAttribute("aria-valuemin", String(i === 0 ? 0 : values[0] * 100));
      handle.setAttribute("aria-valuemax", String(i === 0 ? values[1] * 100 : 100));
      handle.setAttribute("aria-valuenow", String(values[i] * 100));
      handle.setAttribute("aria-valuetext", label(values[i]) + (data.utc ? " UTC" : ""));
      handle.title = boundaries[i] + " · " + label(values[i]);
      handle.disabled = fixed;
    });
    status.textContent = fixed ? label(0) : label(values[0]) + "  →  " + label(values[1]);
  }
  function paintCurve() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (width <= 0 || height <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const valid = data.bins.filter(bin => bin[1] !== null);
    if (!valid.length) return;
    const bottom = Math.min(...valid.map(bin => bin[1]));
    const top = Math.max(...valid.map(bin => bin[2]));
    const y = v => top === bottom ? height / 2 : 6 + (top - v) / (top - bottom) * (height - 12);
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = "#688a99";
    ctx.beginPath();
    for (const bin of valid) {
      const x = bin[0] * width;
      ctx.moveTo(x, y(bin[1]));
      ctx.lineTo(x, y(bin[2]));
    }
    ctx.stroke();
    ctx.strokeStyle = "#39778e";
    ctx.beginPath();
    let move = true;
    for (const [position, , , average] of data.bins) {
      if (average === null) { move = true; continue; }
      const x = position * width;
      if (move) { ctx.moveTo(x, y(average)); ctx.lineTo(x + 0.8, y(average)); }
      else ctx.lineTo(x, y(average));
      move = false;
    }
    ctx.stroke();
  }
  const send = () => setTriggerValue("period", {scope: data.scope, start: values[0], end: values[1]});
  const fraction = event => {
    const rect = track.getBoundingClientRect();
    return clamp((event.clientX - rect.left) / rect.width);
  };
  function updateHandle(i, target) {
    values[i] = i === 0 ? clamp(target, 0, values[1]) : clamp(target, values[0], 1);
    paintSelection();
  }

  let drag = null;
  track.onpointerdown = event => {
    if (fixed || drag || !event.isPrimary || event.button !== 0) return;
    const handle = event.target.closest(".period-handle");
    if (handle) handle.focus({preventScroll: true});
    drag = {id: event.pointerId, handle: handles.indexOf(handle), anchor: fraction(event),
            previous: [...values], pixel: event.clientX};
    track.setPointerCapture(event.pointerId);
    event.preventDefault();
  };
  function moveDrag(event) {
    if (!drag || drag.id !== event.pointerId) return;
    const target = fraction(event);
    if (drag.handle >= 0) {
      const value = target === 0 || target === 1 ? target : drag.previous[drag.handle] + target - drag.anchor;
      updateHandle(drag.handle, value);
      return;
    }
    values[0] = Math.min(drag.anchor, target);
    values[1] = Math.max(drag.anchor, target);
    paintSelection();
  }
  track.onpointermove = moveDrag;
  track.onpointerup = event => {
    if (!drag || drag.id !== event.pointerId) return;
    const changed = Math.abs(event.clientX - drag.pixel) >= 2;
    if (changed) moveDrag(event);
    else { [values[0], values[1]] = drag.previous; paintSelection(); }
    const previous = drag.previous;
    drag = null;
    if (track.hasPointerCapture(event.pointerId)) track.releasePointerCapture(event.pointerId);
    if (changed && (previous[0] !== values[0] || previous[1] !== values[1])) send();
  };
  track.onlostpointercapture = track.onpointercancel = () => {
    if (!drag) return;
    [values[0], values[1]] = drag.previous;
    drag = null;
    paintSelection();
  };
  handles.forEach((handle, i) => {
    handle.onkeydown = event => {
      if (fixed) return;
      const step = event.shiftKey ? 0.1 : 0.01;
      const targets = {ArrowLeft: values[i] - step, ArrowRight: values[i] + step,
                       ArrowDown: values[i] - step, ArrowUp: values[i] + step, Home: 0, End: 1};
      if (!(event.key in targets)) return;
      event.preventDefault();
      const old = values[i];
      updateHandle(i, targets[event.key]);
      if (old !== values[i]) send();
    };
  });
  paintSelection();
  const observer = new ResizeObserver(paintCurve);
  observer.observe(canvas);
  paintCurve();
  return () => {
    observer.disconnect();
    track.onpointerdown = track.onpointermove = track.onpointerup = null;
    track.onlostpointercapture = track.onpointercancel = null;
    handles.forEach(handle => { handle.onkeydown = null; });
  };
}
