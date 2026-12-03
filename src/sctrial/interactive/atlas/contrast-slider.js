// The same observed level controls the map, counts and inspector. Native range
// keyboard/touch behavior and direct label selection use exactly the same IDs.
export function createContrastSlider({ options, onSelect, onAxis, onClearGroup, onShowVisit, onShowChange, onLayout, onArmFilter, onShowMembers, onEnterMap }) {
  const get = (id) => document.getElementById(id);
  const axis = get('contrastAxis'), track = get('timeTrack'), stops = get('contrastStops');
  const jump = get('contrastJump'), value = get('contrastValue'), position = get('contrastPosition');
  const prev = get('contrastPrev'), next = get('contrastNext'), status = get('contrastStatus');
  const visitControls = get('contrastVisits');
  let visitKey = '';
  let layoutTask = 0;
  const selectKeys = new WeakMap();
  function choices(control, rows, selected) {
    const key = JSON.stringify(rows);
    if (selectKeys.get(control) !== key) {
      control.replaceChildren(...rows.map(([id, label]) => new Option(label, id)));
      selectKeys.set(control, key);
    }
    control.value = selected;
  }
  function layoutControls(layout) {
    if (!layout) return;
    const side = layout.mode !== 'single';
    get('contrastSingle').setAttribute('aria-pressed', String(!side));
    get('contrastSide').setAttribute('aria-pressed', String(side));
    get('contrastSplitWrap').hidden = !side;
    const modes = [['visit', 'Visits']];
    if (layout.allowArmSplit) modes.push(['arm', 'Study arms'], ['armVisit', 'Arms × visits']);
    if (layout.hasParticipants) modes.push(['participant', 'Participants'], ['participantVisit', 'Participants × visits']);
    if (layout.fields.length) modes.push(['obs', 'Study field'], ['obsVisit', 'Study field × visits']);
    choices(get('contrastSplit'), modes, side ? layout.mode : 'visit');
    get('contrastFieldWrap').hidden = !side || !layout.mode.startsWith('obs');
    choices(get('contrastField'), layout.fields.map(field => [field, field]), layout.field || layout.fields[0] || '');
    get('contrastArmWrap').hidden = layout.arms.length < 2 || (active?.id === 'arm' && !side);
    choices(get('contrastArmFilter'), layout.arms.map(({ id, label }) => [id, label]), layout.arm);
    get('contrastMembers').hidden = !layout.showMembers;
  }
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
    // Honor the last stop if the user moves again during an asynchronous update.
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
    const { scope, axes, grouped, canRemapVisits, visitAction, contextTitle, contextLabel, visits = [],
      currentVisit, difference, canShowChange, layout } = options();
    axis.closest('.contrast-nav').hidden = axes.length === 0;
    if (scope !== lastScope) {
      cancel();
      lastScope = scope;
    }
    get('clearContrastGroup').hidden = !grouped;
    get('changeVisitPair').hidden = !canRemapVisits;
    get('changeVisitPair').textContent = visitAction || 'Change visit pair';
    const key = JSON.stringify(axes.map(({ id, name }) => [id, name]));
    if (key !== axesKey) {
      axis.replaceChildren(...axes.map((a) => new Option(a.name, a.id)));
      axesKey = key;
    }
    const saved = selectedAxes.get(scope);
    active = axes.find((a) => a.id === saved && a.items?.length) || axes.find((a) => a.items?.length);
    layoutControls(layout);
    get('contrastContextTitle').textContent = contextTitle || '';
    get('contrastContext').textContent = contextLabel || '';
    const pairKey = JSON.stringify(visits.map(({ id, label }) => [id, label]));
    if (visitKey !== pairKey) {
      visitKey = pairKey;
      visitControls.replaceChildren(...visits.map((visit, i) => {
        const button = document.createElement('button');
        const role = i === 0 ? 'Reference' : 'Comparison';
        button.type = 'button';
        button.dataset.visitRole = role;
        button.textContent = visit.label;
        button.setAttribute('aria-label', role + ' visit, ' + visit.label);
        button.onclick = () => onShowVisit(visit.id);
        return button;
      }));
    }
    visitControls.hidden = active?.id === 'visit' || !visits.length;
    for (const [i, b] of Array.from(visitControls.children).entries())
      b.setAttribute('aria-pressed', String(!difference && visits[i].id === currentVisit));
    get('mapVisitChange').hidden = !canShowChange;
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
      value.replaceChildren();
      if (compact) items.forEach((item, i) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = item.label;
        button.title = item.label;
        button.disabled = items.length === 1;
        if (active.id === 'visit') {
          button.dataset.visit = item.id;
          const visitRole = i === 0 ? 'Reference' : 'Comparison';
          button.dataset.visitRole = visitRole;
          button.setAttribute('aria-label', visitRole + ' visit, ' + item.label);
        }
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
      // Defer building long participant and annotation lists until first use.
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
    if (!chosen) return;
    if (!chosen.items) status.textContent = 'Opening ' + chosen.name + '…';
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
  value.onchange = () => select(active?.items.findIndex((item) => item.id === value.value));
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
  get('mapVisitChange').onclick = event => {
    onShowChange();
    if (event.detail === 0) onEnterMap(get('mapDisplayChoices').querySelector('[data-mv-display="change"]'));
  };
  async function chooseLayout(mode, launcher = null, field = get('contrastField').value) {
    const task = ++layoutTask;
    status.textContent = mode.startsWith('obs') ? 'Opening ' + field + '…' : '';
    try {
      await onLayout(mode, field);
      if (task === layoutTask) {
        status.textContent = '';
        if (launcher && document.activeElement === launcher) {
          const { top, bottom } = launcher.getBoundingClientRect();
          if (launcher.tagName !== 'SELECT' || top < 0 || bottom > window.innerHeight) onEnterMap(launcher);
        }
      }
    } catch (error) {
      if (task === layoutTask) status.textContent = error.message || 'Could not open this layout.';
    } finally {
      if (task === layoutTask) refresh();
    }
  }
  get('contrastSingle').onclick = event => void chooseLayout('single', event.detail === 0 && event.currentTarget);
  get('contrastSide').onclick = event => {
    const launcher = event.detail === 0 && event.currentTarget;
    const layout = options().layout;
    if (layout?.mode === 'single')
      void chooseLayout(layout.previousSplit?.mode ?? 'visit', launcher, layout.previousSplit?.field);
    else if (launcher) onEnterMap(launcher);
  };
  get('contrastSplit').onchange = get('contrastField').onchange = event => {
    const select = event.currentTarget;
    void chooseLayout(get('contrastSplit').value, select.matches(':focus-visible') && select);
  };
  get('contrastArmFilter').onchange = () => onArmFilter(get('contrastArmFilter').value);
  get('contrastMembers').onclick = async () => {
    try { await onShowMembers(); }
    catch (error) { status.textContent = error.message || 'Could not open the gene profile.'; }
  };
  get('clearContrastGroup').onclick = () => {
    cancel();
    selectedAxes.set('study', 'visit');
    onClearGroup();
  };
  return {
    refresh,
    snapshot() { return selectedAxes.get('study') || (lastScope === 'study' ? active?.id : null) || 'visit'; },
    restore(id) {
      cancel();
      selectedAxes.set('study', typeof id === 'string' ? id : 'visit');
      refresh();
    },
    reset() { cancel(); selectedAxes.clear(); previousItems = []; controlsAxis = ''; },
    useVisits() { cancel(); selectedAxes.set('study', 'visit'); }
  };
}
