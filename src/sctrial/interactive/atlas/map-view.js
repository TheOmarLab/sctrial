import { displayCellMeasurement } from './cell-measurement.js';
import { populationLegend, setLegendContent } from './map-legend.js';
import { ALL_CELL_TYPES, inspectorPopulation } from './population-scope.js';
import { collectPanelEvidence } from './panel-evidence.js';
import { nounFor } from './display-text.js';
// Each panel draws all recorded coordinates in its displayed stratum.
const modes = {
  single: 'Single map',
  visit: 'Visit',
  arm: 'Study arm',
  armVisit: 'Study arm × visit',
  participant: 'Participant',
  participantVisit: 'Participant × visit',
  obs: 'Other study field',
  obsVisit: 'Other study field × visit'
};
const count = new Intl.NumberFormat('en-US');
const cellCount = (n) => count.format(n) + ' ' + nounFor(n, 'cell');
const ramp = ['#29394b', '#694d91', '#cb648e', '#fb9b64', '#fff0ad'];
const rampColors = Array.from({ length: 256 }, (_, q) => {
  const t = (q * 4) / 255,
    lo = Math.min(3, Math.floor(t));
  const channels = [1, 3, 5].map((i) =>
    Math.round(
      parseInt(ramp[lo].slice(i, i + 2), 16) * (1 - t + lo) +
        parseInt(ramp[lo + 1].slice(i, i + 2), 16) * (t - lo)
    )
  );
  return 'rgb(' + channels.join(',') + ')';
});
const tag = (name, text, cls) => {
  const el = document.createElement(name);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
function action(text, handler, cls) {
  const b = tag('button', text, cls);
  b.type = 'button';
  b.onclick = handler;
  return b;
}
function dimension(mode) {
  if (mode.startsWith('arm')) return 'arms';
  if (mode.startsWith('participant')) return 'participants';
  if (mode.startsWith('obs')) return 'fieldValues';
  return '';
}
const bothVisits = (mode) => mode === 'visit' || mode.endsWith('Visit');
function initial() {
  return { mode: 'single', populationIds: null, facets: null, field: '', fieldData: null };
}
function decode(state) {
  const layout = state.study.map,
    payload = state.points,
    w = layout.categoryBytes || 1;
  const view = ArrayBuffer.isView(payload)
    ? new DataView(payload.buffer, payload.byteOffset, payload.byteLength)
    : new DataView(payload);
  const read = { 1: 'getUint8', 2: 'getUint16', 4: 'getUint32' }[w];
  if (!read || view.byteLength !== layout.rows * layout.stride)
    throw Error('The cell map does not match its layout.');
  const x = new Uint16Array(layout.rows),
    y = new Uint16Array(layout.rows),
    pop = new Uint32Array(layout.rows),
    arm = new Uint32Array(layout.rows),
    visit = new Uint8Array(layout.rows);
  const off = 4 + 2 * w;
  for (let r = 0; r < layout.rows; r++) {
    const i = r * layout.stride;
    x[r] = view.getUint16(i, true);
    y[r] = view.getUint16(i + 2, true);
    pop[r] = view[read](i + 4, true);
    arm[r] = view[read](i + 4 + w, true);
    visit[r] = view.getUint8(i + off);
  }
  return { x, y, pop, arm, visit, view, signalOffset: off + 1 };
}
function categories(data) {
  if (!data) return [];
  const rows = data.labels.map((label, index) => ({ id: String(index), label: String(label) }));
  if (data.codes.includes(-1)) rows.push({ id: '-1', label: 'Missing value' });
  return rows;
}
function choicesBox(root, title) {
  const heading = tag('div', null, 'mv-check-title');
  const label = tag('strong', title),
    status = tag('small');
  heading.append(label, status);
  const search = tag('input');
  search.type = 'search';
  search.placeholder = 'Search ' + title.toLowerCase();
  search.setAttribute('aria-label', search.placeholder);
  const tools = tag('div', null, 'mv-check-tools');
  const list = tag('div', null, 'mv-check-list'),
    pager = tag('div', null, 'mv-list-pages');
  let rows = [],
    filtered = [],
    chosen = new Set(),
    offset = 0,
    changed = () => {};
  function refresh() {
    status.textContent = count.format(chosen.size) + ' / ' + count.format(rows.length);
    list.replaceChildren(
      ...filtered.slice(offset, offset + 40).map((row) => {
        const field = tag('label'),
          c = tag('input');
        c.type = 'checkbox';
        c.value = row.id;
        c.checked = chosen.has(row.id);
        const name = tag('span', row.label);
        c.onchange = () => {
          if (c.checked) chosen.add(row.id);
          else chosen.delete(row.id);
          status.textContent = count.format(chosen.size) + ' / ' + count.format(rows.length);
          changed();
        };
        field.append(c);
        if (row.color) {
          const sw = tag('i', null, 'mv-swatch');
          sw.style.background = row.color;
          field.append(sw);
        }
        field.append(name);
        return field;
      })
    );
    if (!filtered.length) list.append(tag('small', 'No matching labels.'));
    pager.hidden = filtered.length <= 40;
    prior.disabled = !offset;
    next.disabled = offset + 40 >= filtered.length;
    position.textContent =
      (filtered.length
        ? count.format(offset + 1) + '–' + count.format(Math.min(filtered.length, offset + 40))
        : '0') +
      ' of ' +
      count.format(filtered.length);
  }
  function filter() {
    filtered = rows.filter((row) => row.label.toLowerCase().includes(search.value.trim().toLowerCase()));
    offset = 0;
    refresh();
  }
  const all = action('All', () => {
    chosen = new Set(rows.map((r) => r.id));
    refresh();
    changed();
  });
  const none = action('Clear ' + title.toLowerCase(), () => {
    chosen.clear();
    refresh();
    changed();
  });
  all.setAttribute('aria-label', 'Select all ' + title.toLowerCase());
  none.setAttribute('aria-label', 'Clear ' + title.toLowerCase());
  tools.append(search, all, none);
  search.oninput = filter;
  const prior = action('Previous', () => {
      offset -= 40;
      refresh();
    }),
    next = action('Next', () => {
      offset += 40;
      refresh();
    }),
    position = tag('small');
  pager.append(prior, position, next);
  root.append(heading, tools, list, pager);
  return {
    load(items, ids, onChange) {
      rows = items;
      chosen = new Set(ids ?? rows.map((r) => r.id));
      changed = onChange;
      search.value = '';
      filter();
    },
    get count() {
      return chosen.size;
    },
    ids() {
      return chosen.size === rows.length ? null : [...chosen];
    }
  };
}
const formHTML = `<div class="mv-dialog-head"><h2 id="mvTitle">Map views</h2><button type="button" data-mv="close" aria-label="Close map views">×</button></div>
<form data-mv="form"><div class="mv-controls"><label>Split maps by<select data-mv="mode"></select></label><label data-mv="columnWrap" hidden>Study field<select data-mv="column"></select></label></div>
<div class="mv-controls"><label data-mv="armWrap">Arm filter<select data-mv="arm"></select></label><label data-mv="displayWrap" hidden>Map display<select data-mv="display"><option value="cells">Cells</option><option value="density">Population density</option><option value="change">Visit change</option></select></label></div>
<div data-mv="populations" class="mv-choices"></div><div data-mv="arms" class="mv-choices" hidden></div><div data-mv="participants" class="mv-choices" hidden></div><div data-mv="fieldValues" class="mv-choices" hidden></div>
<p data-mv="preview" role="status"></p><p data-mv="status" class="mv-status" role="status"></p><div class="mv-actions"><button type="button" data-mv="cancel">Cancel</button><button type="submit" data-mv="apply">Apply views</button></div></form>`;
const panelHTML = `<div class="mv-facet-head"><div><h3 data-mv="heading"></h3><small id="mapPanelCount" hidden></small><small data-mv="scope"></small></div><div class="mv-camera"><button type="button" data-mv="out" aria-label="Zoom out all maps">−</button><button type="button" data-mv="in" aria-label="Zoom in all maps">+</button><button type="button" data-mv="fit">Fit maps</button></div></div>
<div class="mv-display-bar"><div data-mv="plotKey" class="mv-plot-key"></div></div><div data-mv="legend" class="mv-legend" role="group" aria-label="Map color legend"></div><div data-mv="grid" class="mv-grid"></div><div class="mv-bottom"><div class="mv-ruler" data-mv="ruler"></div><div data-mv="paging" class="mv-paging"><button type="button" data-mv="prev">Previous</button><span data-mv="page"></span><button type="button" data-mv="next">Next</button></div></div>
<output data-mv="hit" class="mv-hit"></output>`;
function tick(value) {
  if (value === 0) return '0';
  return Math.abs(value) < 0.01 || Math.abs(value) >= 10000
    ? value.toExponential(1)
    : String(Number(value.toPrecision(3)));
}
function tickStep(span, pixels) {
  const intervals = Math.max(2, Math.min(5, Math.floor(pixels / 50)));
  const target = span / intervals;
  if (!(target > 0)) return 1;
  const base = 10 ** Math.floor(Math.log10(target));
  const multiple = [10, 5, 2.5, 2, 1].find((n) => n * base <= target) || 1;
  return multiple * base;
}

function nice(value) {
  if (!(value > 0)) return 1;
  const base = 10 ** Math.floor(Math.log10(value));
  return ([1, 2, 5, 10].find((n) => n * base >= value) || 10) * base;
}
// Coordinate bins have one physical side length. The denominator is every captured cell
// in that facet and visit, regardless of which cell types are drawn on the map.
function makeDensity(data, layout, bounds, codes, facets, activeArm, densityPopulations, filter) {
  const facetIds = new Set(facets.map(facet => Number(facet?.id ?? 0)));
  // The coordinate bins and color limits are shared across browser values and
  // panels. Each individual facet, value and visit has its own denominator.
  const strata = new Map();
  const xspan = layout.xDomain[1] - layout.xDomain[0],
    yspan = layout.yDomain[1] - layout.yDomain[0];
  const x0 = bounds.xDomain[0],
    y0 = bounds.yDomain[0];
  const dx = bounds.xDomain[1] - x0,
    dy = bounds.yDomain[1] - y0;
  const side = (Math.max(dx, dy) || Math.max(xspan, yspan) || 1) / 48;
  const width = Math.max(1, Math.ceil(dx / side)),
    height = Math.max(1, Math.ceil(dy / side));
  for (let row = 0; row < data.pop.length; row++) {
    if (activeArm > 0 && activeArm !== data.arm[row]) continue;
    const facetId = codes ? codes[row] : 0;
    if (!facetIds.has(facetId)) continue;
    const scope = filter ? filter.codes[row] : 0;
    let groups = strata.get(scope);
    if (!groups) strata.set(scope, groups = new Map());
    let group = groups.get(facetId);
    if (!group) {
      group = { totals: [0, 0], bins: new Map() };
      groups.set(facetId, group);
    }
    const visit = data.visit[row];
    group.totals[visit]++;
    if (!densityPopulations[data.pop[row]]) continue;
    const x = layout.xDomain[0] + (data.x[row] / 65535) * xspan,
      y = layout.yDomain[0] + (data.y[row] / 65535) * yspan;
    const bx = Math.max(0, Math.min(width - 1, Math.floor((x - x0) / side)));
    const by = Math.max(0, Math.min(height - 1, Math.floor((y - y0) / side)));
    const i = by * width + bx;
    let bin = group.bins.get(i);
    if (!bin) {
      bin = [0, 0];
      group.bins.set(i, bin);
    }
    bin[visit]++;
  }
  let maximum = 0,
    maxDifference = 0;
  for (const groups of strata.values()) {
    for (const group of groups.values()) {
      const { totals, bins } = group;
      group.integral = totals[0] && totals[1] ? 0 : null;
      for (const bin of bins.values()) {
        const pre = totals[0] ? (100 * bin[0]) / totals[0] : null,
          post = totals[1] ? (100 * bin[1]) / totals[1] : null;
        maximum = Math.max(maximum, pre ?? 0, post ?? 0);
        if (pre !== null && post !== null) {
          maxDifference = Math.max(maxDifference, Math.abs(post - pre));
          group.integral += post - pre;
        }
      }
    }
  }
  return { strata, width, side, x0, y0, maximum, maxDifference };
}
function signed(n) {
  return (n > 0 ? '+' : '') + tick(n);
}
function binColor(value, maximum) {
  const strength = maximum ? Math.sqrt(Math.min(1, Math.abs(value) / maximum)) : 0;
  const neutral = [21, 34, 45], end = value < 0 ? [176, 140, 252] : [92, 244, 192];
  return 'rgb(' + neutral.map((c, i) => Math.round(c + (end[i] - c) * strength)).join(',') + ')';
}

function binLegend(maximum, change) {
  const key = tag('div', null, 'mv-bin-key');
  const scale = tag('canvas', null, 'mv-colorbar');
  scale.dataset.scale = change ? 'change' : 'density';
  scale.setAttribute('aria-hidden', 'true');
  scale.width = 257;
  scale.height = 1;
  const context = scale.getContext('2d');
  const minimum = change ? -maximum : 0;
  for (let x = 0; x < scale.width; x++) {
    const value = minimum + (maximum - minimum) * x / (scale.width - 1);
    context.fillStyle = binColor(value, maximum);
    context.fillRect(x, 0, 1, 1);
  }
  const ticks = tag('div', null, 'mv-bin-ticks');
  for (const fraction of maximum ? [0, 0.25, 0.5, 0.75, 1] : [0.5]) {
    const value = minimum + (maximum - minimum) * fraction;
    const label = tag('span', change ? signed(value) : tick(value));
    label.style.left = (100 * fraction) + '%';
    ticks.append(label);
  }
  key.append(scale, ticks);
  return key;
}

function densityPaint(context, g, model, facet, visit, display) {
  const group = model.groups.get(Number(facet?.id ?? 0));
  if (!group) return;
  const [pre, post] = group.totals;
  if (display === 'change' && (!pre || !post)) return;
  const maximum = display === 'change' ? model.maxDifference : model.maximum,
    side = model.side * g.scale;
  if (!maximum) return;
  // Shared square-root color scale preserves sign and exposes sparse bins.
  for (const [i, bin] of group.bins) {
    const value =
      display === 'change'
        ? 100 * (bin[1] / post - bin[0] / pre)
        : group.totals[visit]
          ? (100 * bin[visit]) / group.totals[visit]
          : 0;
    if (value === 0) continue;
    context.fillStyle = binColor(value, maximum);
    const x = g.ox + (model.x0 + (i % model.width) * model.side) * g.scale;
    const y = g.oy - (model.y0 + (Math.floor(i / model.width) + 1) * model.side) * g.scale;
    context.fillRect(x, y, side + 0.04, side + 0.04);
  }
}

const mapLaunchers = new WeakMap();
export function focusMapFrom(launcher, target = null, scroll = true) {
  target ??= document.querySelector('#facetMaps:not([hidden]) .mv-panel[data-active="true"] .mv-plot-box canvas')
    || document.querySelector('#field:not([hidden]) #map[tabindex="0"]');
  if (!target?.getClientRects().length || !launcher) return;
  const handleEscape = event => {
    if (event.key !== 'Escape') return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const control = launcher.getClientRects().length ? launcher : document.getElementById('contrastSide');
    control.focus();
  };
  mapLaunchers.set(target, launcher);
  target.addEventListener('keydown', handleEscape, true);
  target.addEventListener('blur', () => {
    target.removeEventListener('keydown', handleEscape, true);
    mapLaunchers.delete(target);
    target.removeAttribute('aria-describedby');
  }, { once: true });
  target.setAttribute('aria-describedby', 'mapKeyboardReturn');
  target.focus({ preventScroll: true });
  if (scroll) target.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

export function createMapViews({
  onChange = () => {},
  onInspectEvidence = () => {},
  onSelectPopulation = () => {},
  onPanelChange = () => {}
} = {}) {
  const trigger = document.getElementById('mapViews'),
    host = document.getElementById('facetMaps'),
    field = document.getElementById('field');
  const dialog = tag('dialog', null, 'mv-dialog');
  dialog.setAttribute('aria-labelledby', 'mvTitle');
  dialog.innerHTML = formHTML;
  document.body.append(dialog);
  host.innerHTML = panelHTML;
  const ui = Object.fromEntries(
    [...dialog.querySelectorAll('[data-mv]'), ...host.querySelectorAll('[data-mv]')].map((el) => [
      el.dataset.mv,
      el
    ])
  );
  ui.displays = document.getElementById('mapDisplayChoices');
  const panelCount = document.getElementById('mapPanelCount');
  const boxes = Object.fromEntries(
    [
      ['populations', 'Cell types'],
      ['arms', 'Study arms'],
      ['participants', 'Participants'],
      ['fieldValues', 'Field values']
    ].map(([k, t]) => [k, choicesBox(ui[k], t)])
  );
  for (const [id, title] of Object.entries(modes)) ui.mode.append(new Option(title, id));
  let state,
    data,
    source,
    config = initial(),
    browse = null,
    draftData = null,
    fieldTask = 0,
    loading = false,
    fieldError = '',
    page = 0,
    panels = [],
    inspectedCell = null,
    currentSignal = null;
  let viewKey = '',
    frame = 0,
    zoom = 1,
    centerX = 0,
    centerY = 0,
    drag = null,
    fitBounds = null,
    fitArm = null;

  let previousSplit = null;
  let sliderLevels = [],
    sliderPageSize = 1;
  let populationDisplay = 'cells',
    selectedFacet = null,
    selectedPanel = null,
    exactCache = null,
    densityModel = null,
    densityKey = '',
    lastVisit = '';
  const resize = new ResizeObserver(() => queueDraw());
  document.fonts.ready.then(queueDraw);
  resize.observe(host);
  function cameraReset() {
    zoom = 1;
    if (state) {
      const m = fitBounds || state.study.map;
      centerX = (m.xDomain[0] + m.xDomain[1]) / 2;
      centerY = (m.yDomain[0] + m.yDomain[1]) / 2;
    }
  }
  function getData() {
    if (!data) data = decode(state);
    return data;
  }
  function layoutArm(mode) {
    if (dimension(mode) === 'arms' && dimension(config.mode) !== 'arms' && !state.armExplicit)
      return state.study.arms[0].id;
    return state.arm;
  }
  function numberOfPanels(mode, groups, display) {
    return groups * (bothVisits(mode) && display !== 'change' ? state.study.visits.length : 1);
  }
  function panelLabel(n) { return count.format(n) + (n === 1 ? ' panel' : ' panels'); }
  const draftFacets = new Map();
  let draftArmExplicit = false, draftArm = '';
  function ready() {
    const kind = dimension(ui.mode.value);
    const groups = kind ? boxes[kind].count : 1;
    const display = ui.displayWrap.hidden ? 'cells' : ui.display.value;
    ui.preview.textContent = loading || fieldError ? '' : panelLabel(numberOfPanels(ui.mode.value, groups, display));
    ui.apply.disabled =
      loading || !!fieldError || !boxes.populations.count || Boolean(kind && !boxes[kind].count);
    ui.status.textContent =
      fieldError ||
      (loading
        ? 'Reading study field…'
        : !boxes.populations.count
          ? 'Select at least one cell type.'
          : kind && !boxes[kind].count
            ? 'Select at least one map group.'
            : '');
  }
  function rowsFor(kind, dataOverride = config.fieldData) {
    if (kind === 'arms')
      return state.study.arms.slice(1).map((a, i) => ({ id: String(i + 1), label: a.label }));
    if (kind === 'participants') return categories(state.mapParticipants);
    if (kind === 'fieldValues') return categories(dataOverride);
    return [];
  }
  async function optionsChanged() {
    const mode = ui.mode.value,
      kind = dimension(mode),
      fieldName = ui.column.value,
      call = ++fieldTask;
    loading = false;
    fieldError = '';
    draftData = null;
    ui.columnWrap.hidden = kind !== 'fieldValues';
    ui.armWrap.hidden = kind === 'arms' || state.study.arms.length <= 1;
    ui.arm.value = draftArmExplicit ? draftArm : layoutArm(mode);
    ui.displayWrap.hidden = mode === 'single' || state.layer !== 'composition';
    for (const name of ['arms', 'participants', 'fieldValues']) ui[name].hidden = name !== kind;
    if (!kind) {
      ready();
      return;
    }
    if (kind === 'fieldValues') {
      loading = true;
      boxes.fieldValues.load([], null, ready);
      ready();
      try {
        const payload =
          config.field === fieldName && config.fieldData
            ? config.fieldData
            : await state.readMapFacet(fieldName);
        if (call !== fieldTask || !dialog.open) return;
        if (!payload || payload.codes.length !== state.study.map.rows)
          throw Error('The field is not aligned to the displayed cells.');
        draftData = payload;
      } catch (error) {
        if (call !== fieldTask) return;
        fieldError = error.message || 'The study field could not be read.';
      } finally {
        if (call === fieldTask) loading = false;
      }
    }
    if (call !== fieldTask) return;
    const keep = dimension(config.mode) === kind && (kind !== 'fieldValues' || config.field === fieldName);
    const armIndex = state.study.arms.findIndex(a => a.id === ui.arm.value);
    const repeat = config.mode === 'single' && previousSplit?.mode === mode && previousSplit.field === (kind === 'fieldValues' ? fieldName : '');
    const priorFacets = keep ? config.facets : repeat ? previousSplit.facets : null;
    const draftKey = kind === 'fieldValues' ? 'field:' + fieldName : kind;
    const ids = kind === 'arms' && armIndex > 0 ? [String(armIndex)]
      : draftFacets.has(draftKey) ? draftFacets.get(draftKey) : priorFacets;
    boxes[kind].load(rowsFor(kind, draftData), ids, () => {
      const ids = boxes[kind].ids();
      draftFacets.set(draftKey, ids);
      if (kind === 'arms') {
        draftArm = ids?.length === 1 ? state.study.arms[Number(ids[0])].id : state.study.arms[0].id;
        draftArmExplicit = true;
      }
      ready();
    });
    ready();
  }
  function open() {
    if (!state) return;
    ui.mode.value = config.mode;
    ui.display.value = populationDisplay;
    draftFacets.clear();
    draftArmExplicit = false;
    draftArm = state.arm;
    ui.arm.replaceChildren(...state.study.arms.map(a => new Option(a.label, a.id)));
    const cols = state.mapFacetColumns || [];
    ui.column.replaceChildren(...cols.map((name) => new Option(name, name)));
    if (cols.includes(config.field)) ui.column.value = config.field;
    for (const opt of ui.mode.options) {
      const k = dimension(opt.value);
      opt.disabled =
        (k === 'participants' && !state.mapParticipants?.labels?.length) ||
        (k === 'arms' && state.study.arms.length <= 1) ||
        (k === 'fieldValues' && (!cols.length || !state.readMapFacet));
      opt.textContent = modeLabel(opt.value) + (opt.disabled ? ' · unavailable' : '');
    }
    boxes.populations.load(state.study.populations, config.populationIds, ready);
    if (!dialog.open) dialog.showModal();
    void optionsChanged();
  }
  function close() {
    fieldTask++;
    loading = false;
    if (dialog.open) dialog.close();
  }
  function signal() {
    if (state.layer === 'composition') return null;
    const kind = state.layer === 'pathway' ? 'pathway' : 'gene',
      id = state[kind],
      feat = state.study.features.find((f) => f.id === id);
    if (!feat) return null;
    const external = state.lazySignals?.get(kind);
    if (external?.id === id && external.values?.length === state.study.map.rows)
      return { feature: feat, values: external.values };
    const i = state.study.map.featureIds.indexOf(id);
    return i < 0 ? null : { feature: feat, offset: getData().signalOffset + i };
  }
  function signalByte(r) {
    return currentSignal.values
      ? currentSignal.values[r]
      : data.view.getUint8(r * state.study.map.stride + currentSignal.offset);
  }
  function legend() {
    const popIds = config.populationIds ? new Set(config.populationIds) : null;
    const pops = state.study.populations.filter((p) => !popIds || popIds.has(p.id));
    if (currentSignal) {
      const f = currentSignal.feature,
        range = tag('span', null, 'mv-range');
      range.append(tag('span', tick(f.domain[0])), tag('i'), tag('span', tick(f.domain[1]) + ' ' + f.unit));
      delete ui.legend.dataset.key;
      setLegendContent(ui.legend, [tag('strong', f.label), range,
        tag('small', state.mapHighlight ? inspectorPopulation(state.study, state.pop).label : 'Across visible cell types')]);
    } else {
      populationLegend(ui.legend, pops, 5, state.mapHighlight, onSelectPopulation);
    }
  }
  function displayedMode() {
    return state.layer === 'composition' ? populationDisplay : 'cells';
  }
  function selectedVisit() {
    return state.visit === state.study.visits[1].id ? 1 : 0;
  }
  function selectPanel(p, activate = false) {
    selectedFacet = p?.facet?.id ?? null;
    selectedPanel = p?.summary ?? null;
    for (const row of panels) {
      row.card.dataset.active = String(row === p);
      row.select.setAttribute('aria-pressed', String(row === p));
    }
    onPanelChange(selectedPanel, { activate });
  }
  function panelStat(key, value, formatted) {
    const item = tag('span', formatted);
    item.dataset.mvStat = key;
    item.dataset.value = Number.isFinite(value) ? String(value) : '';
    return item;
  }
  function readout(p) {
    const summary = p.summary,
      now = p.visit ? summary.post : summary.pre;
    const other = p.visit ? summary.pre : summary.post,
      section = tag('div', null, 'mv-panel-evidence');
    const focus = inspectorPopulation(state.study, state.pop);
    // A panel that holds one participant shows that participant's own change.
    const pooled = state.study.visits.some((visit) => summary[visit.id].totalParticipants > 1);
    section.style.setProperty('--mv-accent', focus?.color || '#8be1c7');
    const top = tag('div', null, 'mv-summary-line');
    if (state.pop === ALL_CELL_TYPES) {
      const countAt = v => panelStat('cells', summary[v.id].visibleCells, count.format(summary[v.id].visibleCells));
      if (displayedMode() === 'change') {
        for (const v of state.study.visits) top.append(tag('span', v.label), countAt(v));
      } else {
        const visit = state.study.visits[p.visit];
        top.append(countAt(visit), tag('span', 'captured ' + nounFor(summary[visit.id].visibleCells, 'cell')));
      }
      section.append(top);
    } else {
      const fraction = Number.isFinite(now.fraction) ? tick(100 * now.fraction) + '%' : 'Unavailable';
      const measured = panelStat('fraction', now.fraction, fraction);
      measured.className = 'mv-fraction';
      const numer = panelStat('cells', now.cells, count.format(now.cells)),
        denom = panelStat('totalCells', now.totalCells, count.format(now.totalCells));
      const descriptor = tag('span', null, 'mv-cell-ratio');
      descriptor.append(numer, ' / ', denom, ' cells');
      top.append(measured, descriptor);
      section.append(top);
      const bar = tag('div', null, 'mv-share-bar');
      bar.setAttribute('aria-hidden', 'true');
      const fill = tag('i');
      fill.style.width = 100 * (now.fraction ?? 0) + '%';
      bar.append(fill);
      if (p.visit && Number.isFinite(other.fraction)) {
        const marker = tag('b');
        marker.style.left = other.fraction * 100 + '%';
        bar.append(marker);
      }
      if (displayedMode() !== 'change') section.append(bar);
      const diff =
        Number.isFinite(summary.pre.fraction) && Number.isFinite(summary.post.fraction)
          ? 100 * (summary.post.fraction - summary.pre.fraction)
          : null;
      const delta = panelStat(
        'delta',
        diff,
        p.visit || displayedMode() === 'change'
          ? diff === null
            ? 'Change unavailable'
            : signed(diff) + ' pp'
          : 'Reference'
      );
      delta.title =
        state.study.visits[1].label +
        ' minus ' +
        state.study.visits[0].label +
        (pooled ? ', pooled cells' : '') +
        ' · ' +
        (diff === null ? 'unavailable' : signed(diff) + ' percentage points');
      const bottom = tag('div', null, 'mv-change-line');
      if (displayedMode() === 'change') {
        const peer = tag(
          'span',
          Number.isFinite(other.fraction) ? tick(100 * other.fraction) + '%' : 'Unavailable',
          'mv-fraction'
        );
        const endpoints = tag('div', null, 'mv-endpoints');
        const arrow = tag('span', '→');
        endpoints.append(p.visit ? peer : measured, arrow, p.visit ? measured : peer);
        top.replaceChildren(endpoints, delta);
        for (const visit of state.study.visits) {
          const end = summary[visit.id];
          const people = pooled && Number.isInteger(end.totalParticipants)
            ? ' · ' + count.format(end.totalParticipants) +
              (end.totalParticipants === 1 ? ' participant' : ' participants')
            : '';
          bottom.append(tag('span', visit.label + ' · ' + count.format(end.cells) +
            ' / ' + count.format(end.totalCells) + (pooled ? ' pooled cells' : ' cells') + people));
        }
      } else
        bottom.append(
          tag('span', (focus?.label || 'Selected population') + (pooled && p.visit ? ' · pooled change' : '')),
          delta
        );
      section.append(bottom);
    }
    if (summary.signal) {
      const val = now.mean,
        deltaVal =
          Number.isFinite(summary.pre.mean) && Number.isFinite(summary.post.mean)
            ? summary.post.mean - summary.pre.mean
            : null;
      const signalLine = tag('div', null, 'mv-mean-line');
      const text = Number.isFinite(val)
        ? tick(val) + ' ' + summary.signal.unit
        : now.cells === 0
          ? 'No cells'
          : exactCache?.loading
            ? 'Reading…'
            : 'Unavailable';
      const mean = panelStat('mean', val, text);
      signalLine.append(tag('span', 'Mean ' + summary.signal.label), mean);
      if (p.visit && Number.isFinite(deltaVal)) {
        const shift = panelStat('meanDelta', deltaVal, 'Δ ' + signed(deltaVal));
        shift.title =
          'Comparison minus reference in ' + summary.signal.unit + (pooled ? ', mean across pooled cells' : '');
        signalLine.append(shift);
      }
      section.append(signalLine);
    }
    return section;
  }
  function exactFor(feature, kind) {
    if (!feature || state.demo || !['participants', 'fieldValues'].includes(kind) || !state.readMapSignal)
      return null;
    if (exactCache?.feature === feature && exactCache.study === state.study) return exactCache.values;
    const rowCount = state.study.map.rows;
    const entry = { id: feature.id, feature, study: state.study, values: null, loading: true };
    exactCache = entry;
    const read = state.readMapSignal;
    Promise.resolve()
      .then(() => read(feature.id))
      .then((values) => {
        if (!(values instanceof Float64Array) || values.length !== rowCount)
          throw Error('Measurements are not aligned to the cell map.');
        entry.values = values;
      })
      .catch((error) => {
        entry.error = error.message || 'Study measurements unavailable';
      })
      .finally(() => {
        entry.loading = false;
        if (exactCache === entry && currentSignal?.feature.id === feature.id) {
          if (state && browse && config.mode === 'single') buildFocus();
          else if (state && !host.hidden) buildPanels();
        }
      });
    return null;
  }

  function panelTitle(facet, visit, change = false) {
    const label = change
      ? state.study.visits.map(v => v.label).join(' → ')
      : state.study.visits[visit].label;
    if (!facet) {
      const arm = state.study.arms.find(a => a.id === state.arm);
      return [browse?.scopeLabel, arm && arm !== state.study.arms[0] ? arm.label : '', label]
        .filter(Boolean).join(' · ');
    }
    const kind = dimension(config.mode);
    if (kind === 'participants') return 'Participant ' + facet.label + ' · ' + label;
    if (kind === 'fieldValues') return config.field + ' = ' + facet.label + ' · ' + label;
    return facet.label + ' · ' + label;
  }
  function buildFocus() {
    const facet = { id: String(browse.code), label: browse.label };
    currentSignal = signal();
    const feature = currentSignal?.feature;
    const values = exactFor(feature, browse.kind);
    const pair = collectPanelEvidence(state, getData(), {
      mode: 'single', field: browse.field, kind: browse.kind, codes: browse.codes, facets: [facet],
      exactValues: values,
      measurementPending: Boolean(feature && exactCache?.feature === feature && exactCache.loading),
      measurementError: feature && exactCache?.feature === feature ? exactCache.error : null
    }).get(browse.code);
    selectedPanel = {
      ...pair, key: JSON.stringify([browse.id, browse.code, state.arm, state.visit, state.pop, state.layer, feature?.id]),
      visit: state.visit, display: 'cells', browseGroup: browse, label: pair.scopeLabel
    };
    onPanelChange(selectedPanel, { activate: false });
  }
  function buildPanels() {
    const focused = document.activeElement;
    const priorPanel = panels.find(p => focused === p.canvas || focused === p.select);
    const launcher = mapLaunchers.get(focused);
    const d = getData(),
      kind = dimension(config.mode),
      both = bothVisits(config.mode);
    const display = displayedMode(),
      changeView = display === 'change';
    const activeArm = state.study.arms.findIndex((a) => a.id === state.arm);
    const codes =
      kind === 'participants'
        ? state.mapParticipants.codes
        : kind === 'fieldValues'
          ? config.fieldData.codes
          : kind === 'arms'
            ? d.arm
            : null;
    const selected = config.facets && new Set(config.facets);
    const all = kind ? rowsFor(kind).filter(r => (!selected || selected.has(r.id)) &&
      (kind !== 'arms' || activeArm <= 0 || Number(r.id) === activeArm)) : [null];
    const size = both && !changeView ? 3 : 6;
    page = Math.min(page, Math.max(0, Math.ceil(all.length / size) - 1));
    sliderLevels = kind ? all : [];
    sliderPageSize = size;
    const currentFacets = all.slice(page * size, (page + 1) * size);
    const groups = new Map();
    panels = [];
    const visits = changeView
      ? [selectedVisit()]
      : both
        ? [0, 1]
        : [
            Math.max(
              0,
              state.study.visits.findIndex((v) => v.id === state.visit)
            )
          ];
    for (const facet of currentFacets) {
      const byVisit = [];
      for (const v of visits) {
        const row = { facet, visit: v, rows: [], total: 0 };
        panels.push(row);
        byVisit[v] = row;
      }
      groups.set(facet === null ? 0 : Number(facet.id), byVisit);
    }
    ui.grid.classList.toggle('mv-roomy', panels.length <= 2);
    ui.grid.classList.toggle('mv-single', panels.length === 1);
    const selectedPops = config.populationIds && new Set(config.populationIds);
    const visible = state.study.populations.map((p) => !selectedPops || selectedPops.has(p.id));
    // A group or cell-type change refits once. Both visits and every selected
    // group contribute to the bounds, including cells on other pages.
    const focusIndex = state.study.populations.findIndex((p) => p.id === state.pop);
    const densityPopulations = visible.map((shown, i) => shown && (focusIndex < 0 || i === focusIndex));
    const fitScope = JSON.stringify([activeArm, display === 'cells' ? null : focusIndex]);
    const refit = !fitBounds || fitArm !== fitScope;
    const facetCodes = selected ? new Set(config.facets.map(Number)) : null;
    let xmin = Infinity,
      xmax = -Infinity,
      ymin = Infinity,
      ymax = -Infinity;
    for (let r = 0; r < d.x.length; r++) {
      if (activeArm > 0 && d.arm[r] !== activeArm) continue;
      const code = codes ? codes[r] : 0;
      const p = !browse || browse.codes[r] === browse.code ? groups.get(code)?.[d.visit[r]] : null;
      if (p) p.total++;
      if (!visible[d.pop[r]]) continue;
      if (p) p.rows.push(r);
      if (
        refit &&
        (display === 'cells' || densityPopulations[d.pop[r]]) &&
        (!facetCodes || facetCodes.has(code))
      ) {
        xmin = Math.min(xmin, d.x[r]);
        xmax = Math.max(xmax, d.x[r]);
        ymin = Math.min(ymin, d.y[r]);
        ymax = Math.max(ymax, d.y[r]);
      }
    }
    if (refit) {
      const layout = state.study.map;
      const fromCode = (q, domain) => domain[0] + (q / 65535) * (domain[1] - domain[0]);
      fitBounds =
        xmin === Infinity
          ? layout
          : {
              xDomain: [fromCode(xmin, layout.xDomain), fromCode(xmax, layout.xDomain)],
              yDomain: [fromCode(ymin, layout.yDomain), fromCode(ymax, layout.yDomain)]
            };
      fitArm = fitScope;
      cameraReset();
    }
    currentSignal = signal();
    const values = exactFor(currentSignal?.feature, browse?.kind || kind);
    const pairs = collectPanelEvidence(state, d, {
      mode: config.mode,
      field: config.field,
      kind,
      codes,
      facets: currentFacets,
      measurementPending: Boolean(
        currentSignal && exactCache?.feature === currentSignal.feature && exactCache.loading
      ),
      measurementError:
        currentSignal && exactCache?.feature === currentSignal.feature ? exactCache.error : null,
      exactValues: values, filter: browse
    });
    const modelKey = JSON.stringify([
      state.arm,
      state.pop,
      config.mode,
      config.field,
      config.facets,
      config.populationIds,
      browse?.id
    ]);
    if (display !== 'cells' && (densityKey !== modelKey || !densityModel)) {
      densityKey = modelKey;
      densityModel = makeDensity(
        d,
        state.study.map,
        fitBounds,
        codes,
        all,
        activeArm,
        densityPopulations,
        browse
      );
    }
    if (display !== 'cells') densityModel.groups = densityModel.strata.get(browse?.code ?? 0) || new Map();
    host.dataset.display = display;
    for (const button of ui.displays.querySelectorAll('button'))
      button.setAttribute('aria-pressed', String(button.dataset.mvDisplay === display));
    ui.displays.hidden = state.layer !== 'composition';
    panelCount.hidden = false;
    const total = numberOfPanels(config.mode, all.length, display);
    panelCount.textContent = total > panels.length ? panelLabel(panels.length) + ' of ' + count.format(total) : panelLabel(total);
    const focusLabel = state.pop === ALL_CELL_TYPES && selectedPops
      ? (selectedPops.size === 1 ? state.study.populations.find(p => selectedPops.has(p.id))?.label : 'Selected cell types')
      : inspectorPopulation(state.study, state.pop)?.label || 'Selected population';
    if (display !== 'cells') {
      const change = display === 'change',
        maximum = change ? densityModel.maxDifference : densityModel.maximum;
      const label = change
        ? 'Δ cells per 100 · ' + state.study.visits[1].label + ' minus ' + state.study.visits[0].label
        : 'Cells per 100 captured in each coordinate bin';
      setLegendContent(ui.plotKey, [tag('span', label), binLegend(maximum, change)]);
      ui.plotKey.dataset.scaleMaximum = String(maximum);
      ui.plotKey.title =
        'Shared square-root color scale across all selected groups; square bin side ' +
        tick(densityModel.side) +
        ' coordinate units.';
    } else
      ui.plotKey.textContent = currentSignal
        ? currentSignal.feature.label + ' · measured cell positions'
        : '';
    if (
      exactCache?.error &&
      currentSignal?.feature === exactCache.feature &&
      ['participants', 'fieldValues'].includes(kind)
    ) {
      ui.plotKey.append(
        tag('span', exactCache.error),
        action('Retry measurement', () => {
          exactCache = null;
          buildPanels();
        })
      );
    }
    ui.heading.textContent =
      kind === 'fieldValues' ? config.field + (both ? ' × visit' : '') : modeLabel(config.mode);
    const armLabel = state.study.arms[Math.max(0, activeArm)].label;
    ui.scope.textContent =
      (browse ? browse.scopeLabel + ' · ' : '') + armLabel +
      ' · ' +
      (config.populationIds
        ? count.format(config.populationIds.length) + ' selected ' + nounFor(config.populationIds.length, 'cell type')
        : 'All cell types') +
      ' · Inspecting ' +
      focusLabel;
    ui.grid.replaceChildren(
      ...panels.map((p) => {
        const card = tag('figure', null, 'mv-panel');
        card.dataset.visit = state.study.visits[p.visit].id;
        if (browse) card.dataset.browseValue = browse.label;
        if (kind === 'arms') card.dataset.arm = state.study.arms[Number(p.facet.id)]?.id;
        if (kind === 'participants') card.dataset.participant = p.facet.label;
        if (kind === 'fieldValues') {
          card.dataset.field = config.field;
          card.dataset.value = p.facet.label;
        }
        const pair = pairs.get(Number(p.facet?.id ?? 0));
        const countKey = focusIndex < 0 ? 'visibleCells' : 'cells';
        const captionCount = changeView
          ? state.study.visits.map(v => v.label + ' · ' + cellCount(pair[v.id][countKey])).join(' / ')
          : cellCount(display === 'cells' ? p.rows.length : pair[state.study.visits[p.visit].id][countKey]);
        const cap = tag('figcaption'), num = tag('small', captionCount, 'mv-panel-count');
        const title = panelTitle(p.facet, p.visit, changeView);
        const accessibleTitle = [title, p.facet && browse?.scopeLabel,
          p.facet && kind !== 'arms' && activeArm > 0 && armLabel].filter(Boolean).join(' · ');
        card.setAttribute('aria-label', accessibleTitle);
        p.summary = {
          ...pair,
          browseGroup: browse,
          scopeLabel: [browse?.scopeLabel, pair.scopeLabel].filter(Boolean).join(' · '),
          key: JSON.stringify([
            browse?.id, browse?.code, config.mode,
            config.field,
            p.facet?.id ?? null,
            state.study.visits[p.visit].id,
            display
          ]),
          visit: state.study.visits[p.visit].id,
          label: title,
          display
        };
        const select = action('', () => selectPanel(p, true), 'mv-select');
        select.setAttribute('aria-label', 'Inspect ' + accessibleTitle);
        select.append(tag('i', null, 'mv-indicator'), tag('strong', title), num);
        p.card = card;
        p.select = select;
        cap.append(select);
        const box = tag('div', null, 'mv-plot-box'),
          canvas = tag('canvas');
        if (display !== 'cells') {
          const bins = densityModel.groups.get(Number(p.facet?.id ?? 0));
          canvas.dataset.binSize = String(densityModel.side);
          canvas.dataset.binScale = String(changeView ? densityModel.maxDifference : densityModel.maximum);
          canvas.dataset.binnedChange = Number.isFinite(bins?.integral) ? String(bins.integral) : '';
        }
        canvas.tabIndex = 0;
        canvas.setAttribute('role', 'img');
        canvas.setAttribute(
          'aria-label',
          accessibleTitle +
            '. ' +
            count.format(p.rows.length) +
            ' observed ' +
            nounFor(p.rows.length, 'cell') +
            '. Shared axes ' +
            state.axisLabels.join(' by ') +
            '. Arrow keys pan, plus and minus zoom.'
        );
        if (display !== 'cells')
          canvas.setAttribute(
            'aria-label',
            accessibleTitle +
              '. ' +
              (changeView ? 'Signed change in ' : '') +
              focusLabel +
              ' cells per 100 captured cells in each shared coordinate bin. Press Enter to inspect this panel. Arrow keys pan, plus and minus zoom.'
          );
        box.append(canvas);
        p.canvas = canvas;
        if (changeView && (!pair.pre.totalCells || !pair.post.totalCells))
          box.append(tag('span', 'Change unavailable · missing visit', 'mv-empty'));
        else if (display === 'density' && !pair[state.study.visits[p.visit].id][countKey])
          box.append(
            tag('span', p.total ? 'No ' + focusLabel + ' cells' : 'No cells at this visit', 'mv-empty')
          );
        else if (!changeView && !p.rows.length)
          box.append(
            tag('span', p.total ? 'No cells of the selected types' : 'No cells at this visit', 'mv-empty')
          );
        const evidence = readout(p);
        const details = action('View evidence', () => {
          selectPanel(p, true);
          onInspectEvidence();
        }, 'mv-inspect-evidence');
        details.setAttribute('aria-controls', 'populationInspector');
        const context = tag('div', null, 'mv-mobile-context');
        context.append(tag('span', p.summary.armLabel), details);
        evidence.append(context);
        card.append(cap, evidence, box);
        bindCanvas(p);
        return card;
      })
    );
    if (!panels.length) {
      ui.grid.append(tag('p', 'The selected study group has no matching map panels.'));
      ui.ruler.replaceChildren();
    }
    if (inspectedCell && (display !== 'cells' || inspectedCell.mode !== config.mode ||
        inspectedCell.feature !== currentSignal?.feature.id || inspectedCell.population !== state.mapHighlight ||
        !panels.some(panel => panel.visit === inspectedCell.visit && panel.facet?.id === inspectedCell.facet &&
          panel.rows.includes(inspectedCell.row)))) {
      inspectedCell = null;
      ui.hit.textContent = '';
    }
    ui.paging.hidden = !kind || all.length <= size;
    ui.prev.disabled = page === 0;
    ui.next.disabled = (page + 1) * size >= all.length;
    ui.page.textContent =
      count.format(page * size + 1) +
      '–' +
      count.format(Math.min((page + 1) * size, all.length)) +
      ' of ' +
      count.format(all.length);
    legend();
    if (display !== 'cells') ui.legend.replaceChildren();
    queueDraw();
    const choose =
      panels.find((p) => (p.facet?.id ?? null) === selectedFacet && p.visit === selectedVisit()) ||
      panels.find((p) => (p.facet?.id ?? null) === selectedFacet) ||
      panels.find((p) => p.visit === selectedVisit()) ||
      panels[0];
    selectPanel(choose, false);
    // Exact H5AD measurements can finish after the keyboard user has entered a panel.
    if (priorPanel && document.activeElement === document.body) {
      const current = panels.find(p => p.visit === priorPanel.visit && p.facet?.id === priorPanel.facet?.id) || choose;
      if (current) {
        if (launcher) focusMapFrom(launcher, current.canvas, false);
        else (focused === priorPanel.canvas ? current.canvas : current.select).focus({ preventScroll: true });
      }
    }
  }
  function geometry(canvas) {
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      box = { left: 43, right: w - 11, top: 11, bottom: h - 36 };
    const layout = state.study.map,
      dx = layout.xDomain[1] - layout.xDomain[0],
      dy = layout.yDomain[1] - layout.yDomain[0];
    const fitWidth = fitBounds.xDomain[1] - fitBounds.xDomain[0];
    const fitHeight = fitBounds.yDomain[1] - fitBounds.yDomain[0];
    const span = fitWidth || fitHeight || Math.max(dx, dy) || 1;
    const scale =
      0.93 *
      Math.min((box.right - box.left) / (fitWidth || span), (box.bottom - box.top) / (fitHeight || span)) *
      zoom;
    return {
      w,
      h,
      ...box,
      scale,
      ox: (box.left + box.right) / 2 - centerX * scale,
      oy: (box.top + box.bottom) / 2 + centerY * scale,
      dx,
      dy
    };
  }
  function point(r, g) {
    return [
      g.ox + (state.study.map.xDomain[0] + (data.x[r] / 65535) * g.dx) * g.scale,
      g.oy - (state.study.map.yDomain[0] + (data.y[r] / 65535) * g.dy) * g.scale
    ];
  }
  function draw(p) {
    const canvas = p.canvas,
      g = geometry(canvas),
      { w, h, left, right, top, bottom, scale, ox, oy } = g;
    if (!(scale > 0)) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1),
      pw = Math.round(w * ratio),
      ph = Math.round(h * ratio);
    if (canvas.width !== pw) canvas.width = pw;
    if (canvas.height !== ph) canvas.height = ph;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const xmin = (left - ox) / scale,
      xmax = (right - ox) / scale,
      ymin = (oy - bottom) / scale,
      ymax = (oy - top) / scale;
    const xStep = tickStep(xmax - xmin, right - left),
      yStep = tickStep(ymax - ymin, bottom - top);
    ctx.font = '11px Inter,system-ui,sans-serif';
    ctx.fillStyle = '#a8bcc2';
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#23343f';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let n = Math.ceil(xmin / xStep); n <= Math.floor(xmax / xStep); n++) {
      const value = n * xStep,
        x = ox + value * scale;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      ctx.fillText(tick(value), x, bottom + 3);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let n = Math.ceil(ymin / yStep); n <= Math.floor(ymax / yStep); n++) {
      const value = n * yStep,
        y = oy - value * scale;
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.fillText(tick(value), left - 3, y);
    }
    ctx.fillStyle = '#cbdbdf';
    ctx.textAlign = 'center';
    ctx.fillText(state.axisLabels[0], (left + right) / 2, h - 8, right - left);
    ctx.save();
    ctx.translate(8, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(state.axisLabels[1], 0, 0, bottom - top);
    ctx.restore();
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    const display = displayedMode();
    if (display !== 'cells') {
      if (densityModel) densityPaint(ctx, g, densityModel, p.facet, p.visit, display);
      ctx.restore();
      return g;
    }
    ctx.globalAlpha = 0.82;
    const layout = state.study.map,
      bx = ox + layout.xDomain[0] * scale,
      by = oy - layout.yDomain[0] * scale,
      sx = (g.dx * scale) / 65535,
      sy = (g.dy * scale) / 65535;
    const palettes = state.study.populations,
      color = currentSignal ? null : palettes.map((q) => q.color);
    const size = Math.min(3, 0.9 * Math.sqrt(zoom) + 0.45);
    const highlight = palettes.findIndex(pop => pop.id === state.mapHighlight);
    canvas.dataset.highlightedPopulation = state.mapHighlight || '';
    // Paint the focused population last so overlapping cells cannot obscure it.
    for (const faded of highlight < 0 ? [false] : [true, false]) {
      ctx.globalAlpha = faded ? 0.28 : 0.84;
      let last = -1;
      for (const r of p.rows) {
        if (highlight >= 0 && (data.pop[r] !== highlight) !== faded) continue;
        const px = bx + data.x[r] * sx, py = by - data.y[r] * sy;
        if (px < left || px > right || py < top || py > bottom) continue;
        const k = faded ? 0 : currentSignal ? signalByte(r) : data.pop[r];
        if (last !== k) {
          ctx.fillStyle = faded ? '#34464f' : currentSignal ? rampColors[k] : color[k];
          last = k;
        }
        ctx.fillRect(px - size / 2, py - size / 2, size, size);
      }
    }
    ctx.restore();
    return g;
  }
  function queueDraw() {
    if (frame || host.hidden || !panels.length) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (host.hidden || !state) return;
      let g;
      for (const p of panels) g = draw(p) || g;
      if (g) {
        const unit = nice(Math.min(60, 0.28 * (g.right - g.left)) / g.scale / 2);
        const ruler = tag('i');
        ruler.style.width = unit * g.scale + 'px';
        const unitName = state.study.map.coordinateUnit || state.embeddingLabel + ' units';
        ui.ruler.replaceChildren(
          ruler,
          tag('span', tick(unit) + ' ' + unitName + ' · ' + zoom.toFixed(1) + '×')
        );
      }
    });
  }
  function zoomBy(factor) {
    zoom = Math.min(50, Math.max(0.65, zoom * factor));
    queueDraw();
  }
  function bindCanvas(p) {
    const canvas = p.canvas;
    canvas.onkeydown = (e) => {
      const g = geometry(canvas),
        delta = 24 / g.scale;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        selectPanel(p, true);
        return;
      }
      if (e.key === 'Escape' && state.mapHighlight && displayedMode() === 'cells') {
        onSelectPopulation(null);
      } else if (e.key === '+' || e.key === '=') zoomBy(1.35);
      else if (e.key === '-') zoomBy(1 / 1.35);
      else if (e.key === 'Home') {
        cameraReset();
        queueDraw();
      } else if (e.key === 'ArrowRight') centerX += delta;
      else if (e.key === 'ArrowLeft') centerX -= delta;
      else if (e.key === 'ArrowUp') centerY += delta;
      else if (e.key === 'ArrowDown') centerY -= delta;
      else return;
      e.preventDefault();
      queueDraw();
    };
    canvas.onpointerdown = (e) => {
      if (e.button !== 0) return;
      canvas.focus({ preventScroll: true });
      drag = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        initialX: centerX,
        initialY: centerY,
        moved: false
      };
      canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointermove = (e) => {
      if (!drag || drag.id !== e.pointerId) return;
      const dx = e.clientX - drag.x,
        dy = e.clientY - drag.y;
      if (Math.hypot(dx, dy) > 3) drag.moved = true;
      if (drag.moved) {
        const g = geometry(canvas);
        centerX = drag.initialX - dx / g.scale;
        centerY = drag.initialY + dy / g.scale;
        queueDraw();
      }
    };
    canvas.onpointercancel = () => {
      drag = null;
    };
    canvas.onpointerup = (e) => {
      if (!drag || drag.id !== e.pointerId) return;
      const moved = drag.moved;
      drag = null;
      if (moved) return;
      if (displayedMode() !== 'cells') { selectPanel(p, true); return; }
      const g = geometry(canvas),
        b = canvas.getBoundingClientRect(),
        cx = e.clientX - b.left,
        cy = e.clientY - b.top;
      let best = -1,
        threshold = 49;
      for (const r of p.rows) {
        const [x, y] = point(r, g);
        const d = (cx - x) ** 2 + (cy - y) ** 2;
        if (d < threshold) {
          best = r;
          threshold = d;
        }
      }
      selectPanel(p, true);
      if (best < 0) { inspectedCell = null; ui.hit.textContent = ''; onSelectPopulation(null); return; }
      const pop = state.study.populations[data.pop[best]];
      onSelectPopulation(pop.id);
      inspectedCell = { row: best, mode: config.mode, feature: currentSignal?.feature.id,
        population: pop.id, visit: p.visit, facet: p.facet?.id };
      ui.hit.textContent = pop.label + ' · ' + panelTitle(p.facet, p.visit);
      if (currentSignal) {
        const measurement = tag('span');
        ui.hit.append(' · ', measurement);
        displayCellMeasurement(measurement, state, currentSignal.feature, best);
      }
    };
  }
  function modeLabel(mode) {
    const field = state?.study.study.mapping?.arm;
    return mode.startsWith('arm') && field
      ? 'Study arm (' + field + ')' + (mode === 'armVisit' ? ' × visit' : '') : modes[mode];
  }
  function setState(next) {
    if (!next) return;
    if (source !== next.points) {
      source = next.points;
      data = null;
      viewKey = '';
    }
    state = next;
    const active = config.mode !== 'single';
    if (!active) ui.displays.hidden = panelCount.hidden = true;
    host.hidden = !active;
    field.hidden = active;
    const visitChanged = lastVisit !== state.visit;
    lastVisit = state.visit;
    if (!active && !browse) {
      if (selectedPanel) {
        selectedPanel = null;
        onPanelChange(null, { activate: false });
      }
      return;
    }
    const key = JSON.stringify([
      browse?.id, browse?.code,
      state.arm,
      bothVisits(config.mode) && displayedMode() !== 'change' ? 'both' : state.visit,
      state.layer,
      state.pop,
      state.mapHighlight,
      displayedMode(),
      state.gene,
      state.pathway
    ]);
    const selectedFeature =
      state.layer === 'composition'
        ? null
        : state.study.features.find(
            (f) => f.id === (state.layer === 'pathway' ? state.pathway : state.gene)
          );
    if (key !== viewKey || (currentSignal?.feature ?? null) !== (selectedFeature ?? null)) {
      viewKey = key;
      if (active) buildPanels();
      else buildFocus();
    } else if (visitChanged && bothVisits(config.mode) && displayedMode() !== 'change') {
      const counterpart = panels.find(
        (p) => (p.facet?.id ?? null) === selectedFacet && p.visit === selectedVisit()
      );
      if (counterpart) selectPanel(counterpart, false);
    }
  }
  function reset(keepLayout = false) {
    ++layoutRequest;
    close();
    source = data = state = null;
    // Reversing the identical visit pair retains the same source rows in the same order.
    if (!keepLayout) {
      config = initial();
      previousSplit = null;
      browse = null;
      populationDisplay = 'cells';
      selectedFacet = null;
      page = 0;
    }
    selectedPanel = exactCache = densityModel = null;
    sliderLevels = [];
    densityKey = lastVisit = '';
    fitBounds = fitArm = null;
    panels = [];
    drag = null;
    viewKey = '';
    zoom = 1;
    currentSignal = draftData = null;
    field.hidden = false;
    host.hidden = true;
    inspectedCell = null;
    ui.grid.replaceChildren();
    ui.legend.replaceChildren();
    ui.hit.textContent = '';
    if (!keepLayout) {
      trigger.setAttribute('aria-pressed', 'false');
      trigger.title = 'Choose map views and visible cell types';
    }
  }
  ui.form.onsubmit = (e) => {
    e.preventDefault();
    if (ui.apply.disabled) return;
    const mode = ui.mode.value, kind = dimension(mode);
    let facets = kind ? boxes[kind].ids() : null;
    let arm = ui.arm.value;
    if (kind === 'arms') {
      if (facets?.length === 1) {
        arm = state.study.arms[Number(facets[0])].id;
        facets = null;
      } else if (facets) arm = state.study.arms[0].id;
      else if (draftArmExplicit) arm = draftArm;
    }
    const keyboard = document.activeElement?.matches(':focus-visible');
    const settings = { arm, armExplicit: state.armExplicit || draftArmExplicit, facets,
      populationIds: boxes.populations.ids(), display: ui.display.value, fieldData: draftData };
    void setLayout(mode, ui.column.value, settings).then(() => {
      if (keyboard && document.activeElement === trigger) focusMapFrom(trigger);
    });
  };
  function applyConfig({ arm = state.arm, armExplicit = state.armExplicit, preserveLayout = false } = {}) {
    const mode = config.mode;
    viewKey = '';
    close();
    if (!preserveLayout) {
      page = 0;
      fitBounds = fitArm = null;
      densityKey = '';
    }
    trigger.setAttribute('aria-pressed', String(mode !== 'single' || config.populationIds !== null || Boolean(browse)));
    trigger.title =
      modeLabel(mode) +
      (config.populationIds
        ? ' · ' + count.format(config.populationIds.length) + ' selected ' + nounFor(config.populationIds.length, 'cell type')
        : ' · All cell types') + (browse ? ' · ' + browse.scopeLabel : '');
    onChange({
      mode,
      active: mode !== 'single',
      populationIds: config.populationIds,
      arm, armExplicit
    });
    if (state) setState(state);
  }
  function showArmChanges() {
    if (!state || state.study.arms.length < 3) return false;
    const preferred = state.study.arms.findIndex((a) => a.id === 'combo');
    selectedFacet = String(preferred > 0 ? preferred : 1);
    browse = null;
    config = { ...initial(), mode: 'armVisit' };
    populationDisplay = 'change';
    applyConfig({ arm: state.study.arms[0].id });
    return true;
  }
  function setPopulationDisplay(display) {
    if (!state || state.layer !== 'composition') return;
    populationDisplay = display;
    if (config.mode === 'single' && display === 'change') {
      config = { ...config, mode: 'visit' };
      applyConfig();
      return;
    }
    page = 0;
    viewKey = '';
    setState(state);
  }
  for (const button of ui.displays.querySelectorAll('button'))
    button.onclick = event => {
      setPopulationDisplay(button.dataset.mvDisplay);
      if (event.detail === 0) focusMapFrom(button);
    };
  ui.display.onchange = ready;
  ui.arm.onchange = () => {
    draftArm = ui.arm.value;
    draftArmExplicit = true;
    draftFacets.set('arms', null);
    ready();
  };
  ui.mode.onchange = ui.column.onchange = () => void optionsChanged();
  trigger.onclick = open;
  ui.cancel.onclick = ui.close.onclick = close;
  dialog.oncancel = (e) => {
    e.preventDefault();
    close();
  };
  ui.prev.onclick = () => {
    if (page > 0) {
      page--;
      buildPanels();
    }
  };
  ui.next.onclick = () => {
    page++;
    buildPanels();
  };
  ui.in.onclick = () => zoomBy(1.4);
  ui.out.onclick = () => zoomBy(1 / 1.4);
  ui.fit.title = 'Fit the selected cells across both visits and every selected map group';
  ui.fit.onclick = () => {
    cameraReset();
    queueDraw();
  };
  function selectPanelGroup(id) {
    if (config.mode === 'single') return false;
    const index = sliderLevels.findIndex((row) => row.id === String(id));
    if (index < 0) return false;
    selectedFacet = String(id);
    const nextPage = Math.floor(index / sliderPageSize);
    if (nextPage !== page) {
      page = nextPage;
      buildPanels();
    }
    const panel =
      panels.find((p) => p.facet?.id === selectedFacet && p.visit === selectedVisit()) ||
      panels.find((p) => p.facet?.id === selectedFacet);
    if (!panel) return false;
    selectPanel(panel, true);
    return true;
  }
  function splitGroup() {
    const kind = dimension(config.mode);
    if (!kind) return null;
    const id = kind === 'participants' ? 'participant' : kind === 'fieldValues' ? 'obs:' + config.field : 'arm';
    return { id, items: sliderLevels, value: selectedFacet, focused: false };
  }
  let layoutRequest = 0;
  async function setLayout(mode, field = '', settings = null) {
    const request = ++layoutRequest;
    if (!state || !Object.hasOwn(modes, mode)) return;
    const kind = dimension(mode);
    field = kind === 'fieldValues' ? field : '';
    if (!settings && config.mode === mode && config.field === field) return;
    const prior = config, study = state.study;
    let fieldData = null;
    if (kind === 'fieldValues') {
      fieldData = settings?.fieldData || (field === prior.field && prior.fieldData ? prior.fieldData : await state.readMapFacet(field));
      if (request !== layoutRequest || state?.study !== study || prior !== config) return;
      if (fieldData?.codes.length !== study.map.rows) throw Error('Study field values are unavailable for this map.');
    }
    const oldKind = dimension(prior.mode);
    const sameDimension = kind === oldKind && (kind !== 'fieldValues' || field === prior.field);
    // Preserve the inspected participant/annotation as a filter when its panels become a different layout.
    if (!browse && !sameDimension && ['participants', 'fieldValues'].includes(oldKind) && selectedFacet !== null) {
      const previous = oldKind === 'participants' ? state.mapParticipants : prior.fieldData;
      const items = categories(previous), item = items.find(row => row.id === selectedFacet);
      if (item) {
        const participant = oldKind === 'participants', label = item.label;
        browse = { id: participant ? 'participant' : 'obs:' + prior.field, kind: oldKind, field: prior.field,
          items, codes: previous.codes, code: Number(item.id), label, scopeLabel: (participant ? 'Participant' : prior.field) + ' · ' + label };
      }
    }
    let focus = null;
    if (browse && browse.kind === kind && (kind !== 'fieldValues' || browse.field === field)) {
      focus = String(browse.code);
      browse = null;
    } else if (sameDimension) focus = selectedFacet;
    if (mode === 'single' && prior.mode !== 'single')
      previousSplit = { mode: prior.mode, field: prior.field, facets: prior.facets };
    const repeat = prior.mode === 'single' && previousSplit?.mode === mode && previousSplit.field === field;
    const arm = settings?.arm ?? layoutArm(mode);
    config = { ...prior, mode, field, fieldData,
      facets: settings ? settings.facets : sameDimension ? prior.facets : repeat ? previousSplit.facets : null,
      populationIds: settings ? settings.populationIds : prior.populationIds };
    selectedFacet = focus;
    if (settings) populationDisplay = settings.display;
    applyConfig({ arm, armExplicit: settings?.armExplicit ?? state.armExplicit });
    if (focus !== null) selectPanelGroup(focus);
    if (!host.hidden) ui.grid.firstElementChild?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  function snapshot() {
    if (!state) return null;
    const kind = dimension(config.mode);
    function facet(id) {
      if (id === null || !kind) return null;
      const data = kind === 'participants' ? state.mapParticipants : config.fieldData;
      const label = kind === 'arms' ? state.study.arms[Number(id)]?.label :
        id === '-1' ? 'Missing value' : data?.labels[Number(id)];
      return label === undefined ? null : { id: String(id), label: String(label) };
    }
    return {
      mode: config.mode, field: config.field, populationDisplay,
      populationIds: config.populationIds?.slice() || null,
      facets: config.facets?.map(facet).filter(Boolean) || null,
      selectedFacet: facet(selectedFacet),
      browse: browse ? { dimension: browse.id, id: String(browse.code), label: browse.label } : null,
      page, camera: config.mode === 'single' ? null : {zoom, centerX, centerY}
    };
  }
  async function restore(saved) {
    if (!state || !saved || typeof saved !== 'object') return;
    const study = state.study, request = ++layoutRequest;
    const valid = () => state?.study === study && request === layoutRequest;
    const fields = state.mapFacetColumns || [];
    function matchingRow(rows, savedRow) {
      // A genuine label can match the text used for missing observations; keep its exact integer code.
      return savedRow && (rows.find(row => row.id === savedRow.id && row.label === savedRow.label) ||
        rows.find(row => row.label === savedRow.label));
    }
    const payloads = new Map();
    async function readField(name) {
      if (!fields.includes(name) || !state.readMapFacet) return null;
      if (!payloads.has(name)) {
        // An annotation can be missing in an earlier H5AD or unreadable in this session.
        try { payloads.set(name, await state.readMapFacet(name)); }
        catch { payloads.set(name, null); }
      }
      const data = payloads.get(name);
      return data?.codes?.length === study.map.rows ? data : null;
    }
    let mode = Object.hasOwn(modes, saved.mode) ? saved.mode : 'single';
    let kind = dimension(mode);
    const fieldData = kind === 'fieldValues' ? await readField(saved.field) : null;
    if (!valid()) return;
    if ((kind === 'participants' && !state.mapParticipants?.labels.length) ||
        (kind === 'arms' && study.arms.length <= 1) || (kind === 'fieldValues' && !fieldData)) {
      mode = bothVisits(mode) ? 'visit' : 'single';
      kind = '';
    }
    let focus = null;
    const axis = saved.browse?.dimension;
    if (typeof axis === 'string' && (axis === 'participant' || axis.startsWith('obs:'))) {
      const participant = axis === 'participant', field = participant ? '' : axis.slice(4);
      const data = participant ? state.mapParticipants : await readField(field);
      if (!valid()) return;
      const items = categories(data), row = matchingRow(items, saved.browse);
      if (row) focus = { id: axis, kind: participant ? 'participants' : 'fieldValues', field,
        items, codes: data.codes, code: Number(row.id), label: row.label,
        scopeLabel: (participant ? 'Participant' : field) + ' · ' + row.label };
    }
    const available = kind ? rowsFor(kind, fieldData) : [];
    const byId = new Map(available.map(row => [row.id, row]));
    const byLabel = new Map(available.map(row => [row.label, row]));
    const facets = Array.isArray(saved.facets) ? saved.facets.flatMap(ref => {
      const row = byId.get(ref?.id);
      const match = row && row.label === ref.label ? row : byLabel.get(ref?.label);
      return match ? [match.id] : [];
    }) : null;
    const selectedIds = Array.isArray(saved.populationIds) ? new Set(saved.populationIds) : null;
    const populations = selectedIds ? study.populations.filter(p => selectedIds.has(p.id)).map(p => p.id) : null;
    config = { mode, field: kind === 'fieldValues' ? saved.field : '', fieldData,
      facets: facets?.length ? facets : null, populationIds: populations?.length ? populations : null };
    browse = focus;
    populationDisplay = ['cells','density','change'].includes(saved.populationDisplay) ? saved.populationDisplay : 'cells';
    selectedFacet = matchingRow(available, saved.selectedFacet)?.id ?? null;
    page = Number.isSafeInteger(saved.page) ? Math.max(0, saved.page) : 0;
    fitBounds = fitArm = null;
    densityKey = '';
    applyConfig({ preserveLayout: true });
    const camera = saved.camera;
    if (mode !== 'single' && camera && [camera.zoom, camera.centerX, camera.centerY].every(Number.isFinite)) {
      zoom = Math.max(0.65, Math.min(50, camera.zoom));
      centerX = camera.centerX;
      centerY = camera.centerY;
      queueDraw();
    }
  }
  return {
    open, snapshot, restore,
    showArmChanges,
    showAllPopulations() {
      config = { ...config, populationIds: null };
      applyConfig();
    },
    setPopulationDisplay,
    setLayout,
    clearArmSubset() {
      if (previousSplit && dimension(previousSplit.mode) === 'arms') previousSplit.facets = null;
      if (dimension(config.mode) === 'arms' && config.facets) {
        config = { ...config, facets: null };
        viewKey = '';
      }
    },
    getLayout() { return { mode: config.mode, field: config.field, previousSplit }; },
    get showingChange() {
      return config.mode !== 'single' && displayedMode() === 'change';
    },
    get usesSingleScene() {
      return Boolean(browse && config.mode === 'single');
    },
    get sceneFilter() {
      return config.mode === 'single' ? browse : null;
    },
    get splitGroup() {
      return splitGroup();
    },
    selectPanelGroup,
    get contrastGroup() {
      if (browse) return { id: browse.id, items: browse.items, value: String(browse.code), focused: true };
      return splitGroup();
    },
    async browseDimension(id, stillCurrent) {
      if (browse?.id === id) return;
      const participant = id === 'participant';
      const fieldName = participant ? '' : id.slice(4);
      const kind = participant ? 'participants' : 'fieldValues';
      if (dimension(config.mode) === kind && (participant || config.field === fieldName)) return;
      const prior = config, study = state.study;
      const payload = participant ? state.mapParticipants : await state.readMapFacet(fieldName);
      if (!stillCurrent() || prior !== config || study !== state.study) return;
      if (!payload || payload.codes.length !== study.map.rows)
        throw Error('Group labels are not aligned to the cells in this map.');
      const items = categories(payload);
      if (!items.length) throw Error('This study field has no recorded values.');
      const { label, id: first } = items[0];
      const name = participant ? 'Participant' : fieldName;
      browse = { id, kind, field: fieldName, items, codes: payload.codes, code: Number(first), label,
        scopeLabel: name + ' · ' + label };
      applyConfig({ preserveLayout: true });
    },
    clearContrastGroup() {
      if (!browse) return;
      browse = null;
      applyConfig({ preserveLayout: true });
    },
    selectSliderGroup(id) {
      if (browse) {
        const item = browse.items.find(value => value.id === String(id));
        if (!item) return false;
        if (String(browse.code) !== item.id) {
          const name = browse.kind === 'participants' ? 'Participant' : browse.field;
          browse = { ...browse, code: Number(item.id), label: item.label, scopeLabel: name + ' · ' + item.label };
          viewKey = '';
          setState(state);
        }
        return true;
      }
      return selectPanelGroup(id);
    },
    reset,
    setState,
    get selectedPanel() {
      return selectedPanel;
    },
    get active() {
      return config.mode !== 'single';
    },
    get mode() {
      return config.mode;
    }
  };
}
