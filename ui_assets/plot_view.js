// Streamlit owns the chart and its selections. Only subscribe to public Plotly events.
export default function mountViewport({ data, parentElement, setTriggerValue }) {
  const root = parentElement.host || parentElement;
  const host = root.closest(".st-key-plot_host_" + CSS.escape(data.scope));
  if (!host) return;
  let attached;
  const axes = new Set(data.axes);
  const send = (patch) => setTriggerValue("change", { scope: data.scope, ...patch });

  function relayout(changes) {
    // The home action restores complete initial ranges. Native drag and pan events
    // report individual endpoints. A reopened chart's initial ranges are the saved
    // zoom, so its home action must restore the original chart specification.
    const initial = Object.entries(data.initial);
    if (initial.length && initial.every(([axis, range]) => {
      if (range == null) {
        return changes[axis + ".autorange"] === true && axis + ".showspikes" in changes;
      }
      const restored = changes[axis + ".range"];
      return Array.isArray(restored) && restored.every((v, i) => v === range[i]);
    })) {
      send({ reset: true });
      return;
    }
    const updates = {};
    for (const axis of axes) {
      if (changes[axis + ".autorange"] === true) {
        updates[axis] = "auto";
      } else if (Array.isArray(changes[axis + ".range"])) {
        updates[axis] = changes[axis + ".range"];
      } else if (axis + ".range[0]" in changes || axis + ".range[1]" in changes) {
        const range = attached.layout?.[axis]?.range;
        updates[axis] = [
          changes[axis + ".range[0]"] ?? range?.[0], changes[axis + ".range[1]"] ?? range?.[1],
        ];
      }
    }
    if (Object.keys(updates).length) send({ axes: updates });
  }

  function restyle([changes, indices]) {
    if (!("visible" in changes)) return;
    const visibility = Object.create(null);
    indices.forEach((index, position) => {
      const trace = attached.data[index];
      const group = trace?.legendgroup || trace?.name;
      const incoming = Array.isArray(changes.visible) ? changes.visible[position] : changes.visible;
      const value = trace?.visible ?? incoming;
      if (group != null && [true, false, "legendonly"].includes(value))
        visibility[group] = value === true;
    });
    if (Object.keys(visibility).length) send({ visibility });
  }

  function detach() {
    if (!attached) return;
    attached.removeListener?.("plotly_relayout", relayout);
    attached.removeListener?.("plotly_restyle", restyle);
    attached = null;
  }
  function connect() {
    if (attached?.isConnected && host.contains(attached)) return;
    detach();
    const chart = host.querySelector(".js-plotly-plot");
    if (typeof chart?.on !== "function") return;
    attached = chart;
    chart.on("plotly_relayout", relayout);
    chart.on("plotly_restyle", restyle);
  }
  const observer = new MutationObserver(connect);
  observer.observe(host, { childList: true, subtree: true });
  connect();
  return () => { observer.disconnect(); detach(); };
}
