// The same observed level controls the map, counts and inspector. Native range
// keyboard/touch behavior and direct label selection use exactly the same IDs.
export function createContrastSlider({ options, onSelect, onAxis, onClearGroup }) {
  const get = (id) => document.getElementById(id);
  const axis = get('contrastAxis'), track = get('timeTrack'), stops = get('contrastStops');
  const jump = get('contrastJump'), value = get('contrastValue'), position = get('contrastPosition');
  const prev = get('contrastPrev'), next = get('contrastNext'), status = get('contrastStatus');
  let active = null, axesKey = '', pending = '', epoch = 0, previousItems = [], index = -1;
  let optionListComplete = false, controlsAxis = '', pendingFrame = 0;
  const selectedAxes = new Map();
  let gesture = null, dragged = false, lastScope = '', requestedValue = null;

  function sameItems(a, b) {
    return a === b || (a.length === b.length && a.every((item, i) =>
      b[i].id === item.id && b[i].label === item.label));
  }
  function select(i) {
    if (!Number.isInteger(i) || !active?.items[i]) return;
    const change = { axis: active.id, id: active.items[i].id };
    const current = requestedValue?.axis === change.axis ? requestedValue.id : active.value;
    if (current === change.id) return;
    // A recorded contrast can still be loading when the user returns to the
    // starting stop. Submit that last choice even if the old plot is visible.
    requestedValue = change;
    Promise.resolve(onSelect(change.axis, change.id)).finally(() => {
      if (requestedValue === change) requestedValue = null;
    });
  }
  function fillValues() {
    if (!active || optionListComplete) return;
    const fragment = document.createDocumentFragment();
    for (const item of active.items) fragment.append(new Option(item.label, item.id));
    value.replaceChildren(fragment);
    value.selectedIndex = index;
    optionListComplete = true;
  }
  function refresh() {
    const { scope, axes, grouped, canRemapVisits } = options();
    if (scope !== lastScope) {
      cancel();
      lastScope = scope;
    }
    get('clearContrastGroup').hidden = !grouped;
    get('changeVisitPair').hidden = !canRemapVisits;
    const key = JSON.stringify(axes.map(({ id, name }) => [id, name]));
    if (key !== axesKey) {
      axis.replaceChildren(...axes.map((a) => new Option(a.name, a.id)));
      axesKey = key;
    }
    const saved = selectedAxes.get(scope);
    active = axes.find((a) => a.id === saved && a.items?.length) || axes.find((a) => a.items?.length);
    axis.disabled = axes.length < 2;
    if (!axes.some((a) => a.id === pending)) pending = '';
    axis.value = pending || active?.id || '';
    const items = active?.items || [];
    index = items.findIndex((item) => item.id === active.value);
    const compact = active?.id === 'visit' || active?.id === 'change' ||
      (items.length <= 4 && items.every((x) => x.label.length <= 26));
    const changed = controlsAxis !== active?.id || !sameItems(items, previousItems);
    if (changed) {
      controlsAxis = active?.id;
      previousItems = items;
      optionListComplete = false;
      stops.replaceChildren();
      if (compact) items.forEach((item, i) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = item.label;
        button.title = item.label;
        button.disabled = items.length === 1;
        if (active.id === 'visit') button.dataset.visit = item.id;
        button.onclick = (event) => {
          if (!dragged || event.detail === 0) select(i);
        };
        stops.append(button);
      });
    }
    stops.hidden = !compact;
    jump.hidden = compact;
    stops.style.setProperty('--stop-count', String(Math.max(items.length, 1)));
    for (let i = 0; i < stops.children.length; i++)
      stops.children[i].setAttribute('aria-pressed', String(i === index));
    if (!compact && index >= 0) {
      // Large gene-set collections already have a searchable result menu.
      // Populate this native jump list on first interaction with it.
      if (items.length <= 250 || document.activeElement === value) fillValues();
      if (optionListComplete) value.selectedIndex = index;
      else if (changed || value.value !== items[index].id)
        value.replaceChildren(new Option(items[index].label, items[index].id));
    }
    position.textContent = index < 0 ? '' : (index + 1).toLocaleString() + ' / ' + items.length.toLocaleString();
    prev.disabled = index <= 0;
    next.disabled = index < 0 || index === items.length - 1;
    track.max = String(Math.max(items.length - 1, 1));
    track.value = String(Math.max(index, 0));
    track.disabled = track.hidden = items.length < 2;
    track.setAttribute('aria-label', (active?.name || 'Contrast') + ' slider');
    track.setAttribute('aria-valuetext', items[index]?.label || '');
    track.style.setProperty('--position', (items.length > 1 ? 100 * index / (items.length - 1) : 0) + '%');
  }
  function cancel() {
    requestedValue = null;
    gesture = null;
    dragged = false;
    cancelAnimationFrame(pendingFrame);
    pendingFrame = 0;
    pending = '';
    epoch++;
    status.textContent = '';
    track.parentElement.inert = false;
  }
  axis.onchange = async () => {
    cancel();
    const call = epoch, id = axis.value;
    const { scope, axes } = options();
    pending = id;
    const chosen = axes.find((a) => a.id === id);
    if (!chosen?.items) status.textContent = 'Opening ' + chosen.name + '…';
    get('timeTrack').parentElement.inert = true;
    try {
      await onAxis(id, () => epoch === call && options().scope === scope);
      if (epoch !== call || options().scope !== scope) return;
      selectedAxes.set(scope, id);
      status.textContent = '';
    } catch (error) {
      if (epoch !== call) return;
      status.textContent = error.message || 'Could not open this grouping.';
    } finally {
      if (epoch === call) {
        track.parentElement.inert = false;
        pending = '';
        refresh();
      }
    }
  };
  stops.onpointerdown = (event) => {
    if (event.button !== 0 || !event.isPrimary || !active?.items?.length) return;
    dragged = false;
    gesture = { pointer: event.pointerId, x: event.clientX, y: event.clientY, axis: active.id };
    event.target.setPointerCapture(event.pointerId);
  };
  stops.onpointermove = (event) => {
    if (!gesture || gesture.pointer !== event.pointerId || gesture.axis !== active?.id) return;
    const dx = Math.abs(event.clientX - gesture.x), dy = Math.abs(event.clientY - gesture.y);
    if (!dragged && dy > dx && dy > 6) { gesture = null; return; }
    if (!dragged && dx < 5) return;
    dragged = true;
    const bounds = stops.getBoundingClientRect(), n = active.items.length;
    select(Math.max(0, Math.min(n - 1, Math.floor(n * (event.clientX - bounds.left) / bounds.width))));
  };
  stops.onpointerup = stops.onpointercancel = () => { gesture = null; };
  track.oninput = () => {
    cancelAnimationFrame(pendingFrame);
    const id = active?.id, i = track.valueAsNumber;
    pendingFrame = requestAnimationFrame(() => {
      pendingFrame = 0;
      if (active?.id === id) select(i);
    });
  };
  track.onchange = () => {
    cancelAnimationFrame(pendingFrame);
    pendingFrame = 0;
    select(track.valueAsNumber);
  };
  value.onfocus = value.onpointerdown = fillValues;
  value.onchange = () => select(active.items.findIndex((item) => item.id === value.value));
  value.onkeydown = (event) => {
    if (!active || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const last = active.items.length - 1;
    const byKey = { Home: 0, End: last, ArrowUp: Math.max(0, index - 1), ArrowDown: Math.min(last, index + 1) };
    if (Object.hasOwn(byKey, event.key)) {
      event.preventDefault();
      select(byKey[event.key]);
    }
  };
  prev.onclick = () => select(index - 1);
  next.onclick = () => select(index + 1);
  get('clearContrastGroup').onclick = () => {
    cancel();
    selectedAxes.set('study', 'visit');
    onClearGroup();
  };
  return {
    refresh,
    reset() { cancel(); selectedAxes.clear(); previousItems = []; controlsAxis = ''; },
    useVisits() { cancel(); selectedAxes.set('study', 'visit'); }
  };
}
