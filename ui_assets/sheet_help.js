// Follow the native selectbox's ARIA relationships. Browsing an option must
// neither change the selection nor submit the Streamlit form.
export default function mountSheetHelp({ data, parentElement }) {
  const inline = parentElement.querySelector(".pm-sheet-inline");
  const tip = parentElement.querySelector(".pm-sheet-tooltip");
  parentElement.querySelectorAll(".pm-sheet-note").forEach(node => {
    node.textContent = data.en ? "Generated data example" : "Exemple sur données fictives";
  });
  const form = inline.closest('[data-testid="stForm"]');
  const options = new Map(data.options.map(item => [item.label, item]));
  const selector = ".st-key-" + CSS.escape(data.widget) + ' [role="combobox"]';
  inline.id = data.widget + "-preview";
  tip.id = data.widget + "-tip";
  if (!tip.showPopover) tip.hidden = true;
  let combo, hovered, describedOption, pending;
  let selected = data.selected;

  function paint(card, item) {
    if (!item || card.dataset.label === item.label) return;
    card.dataset.label = item.label;
    card.querySelector(".pm-sheet-title").textContent = item.label;
    card.querySelector(".pm-sheet-purpose").textContent = item.purpose;
    card.querySelector(".pm-sheet-contents").textContent = item.contents;
    const image = card.querySelector("img");
    image.alt = item.image_alt;
    image.src = item.image;
  }

  function describe(element, id, enabled) {
    if (!element) return;
    const ids = new Set((element.getAttribute("aria-describedby") || "").split(/\s+/).filter(Boolean));
    if (enabled === ids.has(id)) return;
    if (enabled) ids.add(id);
    else ids.delete(id);
    if (ids.size) element.setAttribute("aria-describedby", [...ids].join(" "));
    else element.removeAttribute("aria-describedby");
  }

  function hideTip() {
    describe(describedOption, tip.id, false);
    describedOption = null;
    describe(combo, tip.id, false);
    if (tip.hidePopover && tip.matches(":popover-open")) tip.hidePopover();
  }

  function listbox() {
    return combo?.getAttribute("aria-expanded") === "true"
      ? document.getElementById(combo.getAttribute("aria-controls")) : null;
  }

  function showTip(option, list, item) {
    if (!tip.showPopover || !window.matchMedia("(any-hover: hover)").matches) return false;
    const gutter = 8;
    const bounds = list.getBoundingClientRect();
    const row = option.getBoundingClientRect();
    if (row.bottom <= bounds.top || row.top >= bounds.bottom) return false;
    paint(tip, item);
    if (!tip.matches(":popover-open")) tip.showPopover();
    const { width, height } = tip.getBoundingClientRect();
    const vw = document.documentElement.clientWidth;
    const vh = window.innerHeight;
    let left;
    let top;
    // Prefer the side of the option list. Never cover the options on a narrow screen.
    if (bounds.right + width + 2 * gutter <= vw) left = bounds.right + gutter;
    else if (bounds.left >= width + 2 * gutter) left = bounds.left - width - gutter;
    else if (vh - bounds.bottom >= height + 2 * gutter) top = bounds.bottom + gutter;
    else if (bounds.top >= height + 2 * gutter) top = bounds.top - height - gutter;
    else return false;
    tip.style.left = (left ?? Math.max(gutter, Math.min(bounds.left, vw - width - gutter))) + "px";
    tip.style.top = (top ?? Math.max(gutter, Math.min(row.top, vh - height - gutter))) + "px";
    if (describedOption !== option) describe(describedOption, tip.id, false);
    describedOption = option;
    describe(option, tip.id, true);
    describe(combo, tip.id, true);
    return true;
  }

  function refresh() {
    pending = null;
    const list = listbox();
    let preview = options.get(selected);
    let hasTip = false;
    if (list) {
      const focused = document.getElementById(combo.getAttribute("aria-activedescendant"));
      const option = [hovered, focused].find(node => node && list.contains(node));
      const item = options.get(option?.textContent.trim());
      if (item) {
        hasTip = showTip(option, list, item);
        if (!hasTip) preview = item;
      }
    } else {
      hovered = null;
      // The input holds the search string while the menu is open.
      if (options.has(combo?.value)) selected = combo.value;
      preview = options.get(selected);
    }
    if (!hasTip) hideTip();
    inline.hidden = !preview;
    inline.style.visibility = hasTip ? "hidden" : "";
    paint(inline, preview);
    describe(combo, inline.id, !!preview && !hasTip);
  }

  function schedule() {
    if (pending == null) pending = requestAnimationFrame(refresh);
  }

  function point(event) {
    if (event.pointerType === "touch") return;
    const option = event.target.closest?.('[role="option"]');
    if (option && listbox()?.contains(option) && hovered !== option) {
      hovered = option;
      schedule();
    }
  }

  function keyboard(event) {
    if (event.target !== combo) return;
    hovered = null;
    schedule();
  }

  const attributes = new MutationObserver(schedule);
  function connect() {
    const next = form?.querySelector(selector);
    if (!next || next === combo) return;
    attributes.disconnect();
    describe(combo, inline.id, false);
    hideTip();
    combo = next;
    hovered = null;
    attributes.observe(combo, { attributes: true, attributeFilter: [
      "aria-controls", "aria-expanded", "aria-activedescendant", "value"
    ] });
    schedule();
  }

  const lifecycle = new MutationObserver(connect);
  if (form) lifecycle.observe(form, { subtree: true, childList: true });
  const listeners = new AbortController();
  const capture = { signal: listeners.signal, capture: true };
  document.addEventListener("pointermove", point, capture);
  document.addEventListener("keydown", keyboard, capture);
  document.addEventListener("scroll", () => { if (listbox()) schedule(); }, capture);
  window.addEventListener("resize", schedule, { signal: listeners.signal });
  connect();
  schedule();
  return () => {
    listeners.abort();
    lifecycle.disconnect();
    attributes.disconnect();
    if (pending != null) cancelAnimationFrame(pending);
    hideTip();
    describe(combo, inline.id, false);
  };
}
