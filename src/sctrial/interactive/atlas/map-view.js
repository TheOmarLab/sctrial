// Each panel draws all recorded coordinates in its displayed stratum.
const modes = {
  single: 'Single map',
  visit: 'Visit',
  arm: 'Study group',
  armVisit: 'Study group × visit',
  participant: 'Participant',
  participantVisit: 'Participant × visit',
  obs: 'Other study field',
  obsVisit: 'Other study field × visit'
};
const count = new Intl.NumberFormat('en-US');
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
  const none = action('None', () => {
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
<div data-mv="populations" class="mv-choices"></div><div data-mv="arms" class="mv-choices" hidden></div><div data-mv="participants" class="mv-choices" hidden></div><div data-mv="fieldValues" class="mv-choices" hidden></div>
<p data-mv="status" class="mv-status" role="status"></p><div class="mv-actions"><button type="button" data-mv="cancel">Cancel</button><button type="submit" data-mv="apply">Apply views</button></div></form>`;
const panelHTML = `<div class="mv-facet-head"><div><h3 data-mv="heading"></h3><small data-mv="scope"></small></div><div class="mv-camera"><button type="button" data-mv="out" aria-label="Zoom out all maps">−</button><button type="button" data-mv="in" aria-label="Zoom in all maps">+</button><button type="button" data-mv="fit">Fit maps</button></div></div>
<div data-mv="grid" class="mv-grid"></div><div class="mv-bottom"><div class="mv-ruler" data-mv="ruler"></div><div data-mv="paging" class="mv-paging"><button type="button" data-mv="prev">Previous</button><span data-mv="page"></span><button type="button" data-mv="next">Next</button></div></div>
<div data-mv="legend" class="mv-legend"></div><output data-mv="hit" class="mv-hit"></output>`;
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
export function createMapViews({ onChange = () => {}, onSelectPopulation = () => {} } = {}) {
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
  const boxes = Object.fromEntries(
    [
      ['populations', 'Cell types'],
      ['arms', 'Study groups'],
      ['participants', 'Participants'],
      ['fieldValues', 'Field values']
    ].map(([k, t]) => [k, choicesBox(ui[k], t)])
  );
  for (const [id, title] of Object.entries(modes)) ui.mode.append(new Option(title, id));
  let state,
    data,
    source,
    config = initial(),
    draftData = null,
    fieldTask = 0,
    loading = false,
    fieldError = '',
    page = 0,
    panels = [],
    currentSignal = null;
  let viewKey = '',
    frame = 0,
    zoom = 1,
    centerX = 0,
    centerY = 0,
    drag = null,
    fitBounds = null,
    fitArm = null;

  const resize = new ResizeObserver(() => queueDraw());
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
  function ready() {
    const kind = dimension(ui.mode.value);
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
    boxes[kind].load(rowsFor(kind, draftData), keep ? config.facets : null, ready);
    ready();
  }
  function open() {
    if (!state) return;
    ui.mode.value = config.mode;
    const cols = state.mapFacetColumns || [];
    ui.column.replaceChildren(...cols.map((name) => new Option(name, name)));
    if (cols.includes(config.field)) ui.column.value = config.field;
    for (const opt of ui.mode.options) {
      const k = dimension(opt.value);
      opt.disabled =
        (k === 'participants' && !state.mapParticipants?.labels?.length) ||
        (k === 'arms' && state.study.arms.length <= 1) ||
        (k === 'fieldValues' && (!cols.length || !state.readMapFacet));
      opt.textContent = modes[opt.value] + (opt.disabled ? ' · unavailable' : '');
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
      ui.legend.replaceChildren(tag('strong', f.label), range, tag('small', 'Across visible cell types'));
    } else {
      const nodes = pops.slice(0, 9).map((p) => {
        const n = tag('span', null, 'mv-legend-item'),
          dot = tag('i', null, 'mv-swatch');
        dot.style.background = p.color;
        n.append(dot, p.label);
        return n;
      });
      if (pops.length > 9) nodes.push(action('+' + count.format(pops.length - 9) + ' cell types', open));
      ui.legend.replaceChildren(...nodes);
    }
  }
  function panelTitle(facet, visit) {
    const visitName = state.study.visits[visit].label;
    return facet ? facet.label + ' · ' + visitName : visitName;
  }
  function buildPanels() {
    const d = getData(),
      kind = dimension(config.mode),
      both = bothVisits(config.mode);
    const activeArm = state.study.arms.findIndex((a) => a.id === state.arm);
    const selected = config.facets && new Set(config.facets);
    const all = kind
      ? rowsFor(kind).filter(
          (r) =>
            (!selected || selected.has(r.id)) &&
            (kind !== 'arms' || activeArm <= 0 || Number(r.id) === activeArm)
        )
      : [null];
    const size = both ? 3 : 6;
    page = Math.min(page, Math.max(0, Math.ceil(all.length / size) - 1));
    const currentFacets = all.slice(page * size, (page + 1) * size);
    const groups = new Map();
    panels = [];
    const visits = both
      ? [0, 1]
      : [
          Math.max(
            0,
            state.study.visits.findIndex((v) => v.id === state.visit)
          )
        ];
    ui.grid.classList.toggle('mv-roomy', all.length * visits.length <= 2);
    ui.grid.classList.toggle('mv-single', all.length * visits.length === 1);
    for (const facet of currentFacets) {
      const byVisit = [];
      for (const v of visits) {
        const row = { facet, visit: v, rows: [], total: 0 };
        panels.push(row);
        byVisit[v] = row;
      }
      groups.set(facet === null ? 0 : Number(facet.id), byVisit);
    }
    const selectedPops = config.populationIds && new Set(config.populationIds);
    const visible = state.study.populations.map((p) => !selectedPops || selectedPops.has(p.id));
    const codes =
      kind === 'participants'
        ? state.mapParticipants.codes
        : kind === 'fieldValues'
          ? config.fieldData.codes
          : kind === 'arms'
            ? d.arm
            : null;
    // A group or cell-type change refits once. Both visits and every selected
    // group contribute to the bounds, including cells on other pages.
    const refit = !fitBounds || fitArm !== activeArm;
    const facetCodes = selected ? new Set(config.facets.map(Number)) : null;
    let xmin = Infinity,
      xmax = -Infinity,
      ymin = Infinity,
      ymax = -Infinity;
    for (let r = 0; r < d.x.length; r++) {
      if (activeArm > 0 && d.arm[r] !== activeArm) continue;
      const code = codes ? codes[r] : 0;
      const p = groups.get(code)?.[d.visit[r]];
      if (p) p.total++;
      if (!visible[d.pop[r]]) continue;
      if (p) p.rows.push(r);
      if (refit && (!facetCodes || facetCodes.has(code))) {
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
      fitArm = activeArm;
      cameraReset();
    }
    ui.heading.textContent =
      kind === 'fieldValues' ? config.field + (both ? ' × visit' : '') : modes[config.mode];
    const armLabel = state.study.arms[Math.max(0, activeArm)].label;
    ui.scope.textContent =
      armLabel +
      ' · ' +
      (config.populationIds
        ? count.format(config.populationIds.length) + ' selected cell types'
        : 'All cell types') +
      ' · Shared coordinates';
    ui.grid.replaceChildren(
      ...panels.map((p) => {
        const card = tag('figure', null, 'mv-panel');
        card.dataset.visit = state.study.visits[p.visit].id;
        if (kind === 'arms') card.dataset.arm = state.study.arms[Number(p.facet.id)]?.id;
        if (kind === 'participants') card.dataset.participant = p.facet.label;
        if (kind === 'fieldValues') {
          card.dataset.field = config.field;
          card.dataset.value = p.facet.label;
        }
        const cap = tag('figcaption'),
          num = tag('small', count.format(p.rows.length) + ' cells', 'mv-panel-count');
        const title = panelTitle(p.facet, p.visit);
        cap.append(tag('strong', title), num);
        const box = tag('div', null, 'mv-plot-box'),
          canvas = tag('canvas');
        canvas.tabIndex = 0;
        canvas.setAttribute('role', 'img');
        canvas.setAttribute(
          'aria-label',
          title +
            '. ' +
            count.format(p.rows.length) +
            ' observed cells. Shared axes ' +
            state.axisLabels.join(' by ') +
            '. Arrow keys pan, plus and minus zoom.'
        );
        box.append(canvas);
        p.canvas = canvas;
        if (!p.rows.length)
          box.append(
            tag('span', p.total ? 'No cells of the selected types' : 'No cells at this visit', 'mv-empty')
          );
        card.append(cap, box);
        bindCanvas(p);
        return card;
      })
    );
    if (!panels.length) {
      ui.grid.append(tag('p', 'The selected study group has no matching map panels.'));
      ui.ruler.replaceChildren();
    }
    ui.hit.textContent = '';
    ui.paging.hidden = !kind || all.length <= size;
    ui.prev.disabled = page === 0;
    ui.next.disabled = (page + 1) * size >= all.length;
    ui.page.textContent =
      count.format(page * size + 1) +
      '–' +
      count.format(Math.min((page + 1) * size, all.length)) +
      ' of ' +
      count.format(all.length);
    currentSignal = signal();
    legend();
    queueDraw();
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
    ctx.font = '10px system-ui,sans-serif';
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
    ctx.globalAlpha = 0.82;
    const layout = state.study.map,
      bx = ox + layout.xDomain[0] * scale,
      by = oy - layout.yDomain[0] * scale,
      sx = (g.dx * scale) / 65535,
      sy = (g.dy * scale) / 65535;
    const palettes = state.study.populations,
      color = currentSignal ? null : palettes.map((q) => q.color);
    let last = -1;
    const size = Math.min(3, 0.9 * Math.sqrt(zoom) + 0.45);
    for (const r of p.rows) {
      const px = bx + data.x[r] * sx,
        py = by - data.y[r] * sy;
      if (px < left || px > right || py < top || py > bottom) continue;
      const k = currentSignal ? signalByte(r) : data.pop[r];
      if (last !== k) {
        ctx.fillStyle = currentSignal ? rampColors[k] : color[k];
        last = k;
      }
      ctx.fillRect(px - size / 2, py - size / 2, size, size);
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
      if (e.key === '+' || e.key === '=') zoomBy(1.35);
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
      if (best < 0) return;
      const pop = state.study.populations[data.pop[best]];
      let details = pop.label + ' · ' + panelTitle(p.facet, p.visit);
      if (currentSignal) {
        const f = currentSignal.feature,
          value = f.domain[0] + (signalByte(best) / 255) * (f.domain[1] - f.domain[0]);
        details += ' · ' + f.label + ' ≈ ' + tick(value) + ' ' + f.unit;
      }
      ui.hit.textContent = details;
      onSelectPopulation(pop.id);
    };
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
    host.hidden = !active;
    field.hidden = active;
    if (!active) return;
    const key = JSON.stringify([
      state.arm,
      bothVisits(config.mode) ? 'both' : state.visit,
      state.layer,
      state.gene,
      state.pathway
    ]);
    if (key !== viewKey) {
      viewKey = key;
      buildPanels();
    }
  }
  function reset() {
    close();
    source = data = state = null;
    config = initial();
    fitBounds = fitArm = null;
    page = 0;
    panels = [];
    drag = null;
    viewKey = '';
    zoom = 1;
    currentSignal = draftData = null;
    field.hidden = false;
    host.hidden = true;
    ui.grid.replaceChildren();
    ui.legend.replaceChildren();
    ui.hit.textContent = '';
    trigger.setAttribute('aria-pressed', 'false');
    trigger.title = 'Choose map views and visible cell types';
  }
  ui.form.onsubmit = (e) => {
    e.preventDefault();
    if (ui.apply.disabled) return;
    const old = config.mode,
      mode = ui.mode.value,
      kind = dimension(mode);
    config = {
      mode,
      populationIds: boxes.populations.ids(),
      facets: kind ? boxes[kind].ids() : null,
      field: kind === 'fieldValues' ? ui.column.value : '',
      fieldData: kind === 'fieldValues' ? draftData : null
    };
    page = 0;
    viewKey = '';
    close();
    fitBounds = fitArm = null;
    trigger.setAttribute('aria-pressed', String(mode !== 'single' || config.populationIds !== null));
    trigger.title =
      modes[mode] +
      (config.populationIds
        ? ' · ' + count.format(config.populationIds.length) + ' selected cell types'
        : ' · All cell types');
    onChange({
      mode,
      active: mode !== 'single',
      populationIds: config.populationIds,
      resetArm: kind === 'arms' && dimension(old) !== 'arms'
    });
    if (state) setState(state);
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
  return {
    open,
    reset,
    setState,
    get active() {
      return config.mode !== 'single';
    },
    get mode() {
      return config.mode;
    }
  };
}
