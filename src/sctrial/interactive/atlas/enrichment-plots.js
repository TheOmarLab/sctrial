// One row is one recorded pathway contrast. Unknown scores stay empty,
// including when an otherwise compatible comparison has no matching term.
const views = new WeakMap();
const finite = Number.isFinite;
const fmt = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 3 });
const score = (x) => (finite(x) ? fmt.format(x) : 'Unavailable');
const canonical = (x) =>
  String(x ?? '')
    .normalize('NFC')
    .trim()
    .replace(/\s+/g, ' ');
const tag = (name, cls, text) => {
  const el = document.createElement(name);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
};
const action = (text, handler, key) => {
  const el = tag('button', '', text);
  el.type = 'button';
  el.onclick = handler;
  if (key) el.dataset.epControl = key;
  return el;
};
function axisMax(values) {
  let max = 0;
  for (const v of values) if (finite(v)) max = Math.max(max, Math.abs(v));
  if (!max) return 1;
  const power = 10 ** Math.floor(Math.log10(max));
  return power * ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((n) => n >= max / power) || 10);
}
function declared(record, kind) {
  const s = record.scope || {};
  if (kind === 'population') return s.population || record.populationLabel || '';
  if (kind === 'arm') return s.arm || record.armLabel || '';
  if (kind === 'contrast') {
    const a = s.baseline || record.visits?.[0],
      b = s.followup || record.visits?.[1];
    return s.contrast || (a && b ? a + ' → ' + b : '');
  }
  return '';
}
function recordName(record) {
  return record.label || record.path || record.id;
}
function collection(record) {
  return canonical(record.scope?.collection || record.collectionLabel || record.collectionId).toLowerCase();
}
function pathwayIdentity(row) {
  return (
    canonical(row.accession || row.pathwayId || row.label)
      .match(/\b(?:R-(?:HSA|MMU|DRE|RNO)-\d+|GO:\d{7}|WP\d+)\b/i)?.[0]
      ?.toUpperCase() || ''
  );
}
function matchIndex(rows) {
  const byName = new Map(),
    byAccession = new Map();
  for (const row of rows || []) {
    for (const [key, lookup] of [
      [canonical(row.label), byName],
      [pathwayIdentity(row), byAccession]
    ]) {
      if (key) lookup.set(key, lookup.has(key) ? null : row);
    }
  }
  return { byName, byAccession };
}
function match(row, source, other, indexed, sourceIndex) {
  if (source.id === other.id) return row;
  if (!indexed) return null;
  // A gene-set accession identifies a pathway across named collections.
  const accession = pathwayIdentity(row);
  if (accession && sourceIndex.byAccession.get(accession) && indexed.byAccession.has(accession))
    return indexed.byAccession.get(accession);
  const x = indexed.byName.get(canonical(row.label));
  if (!x || !sourceIndex.byName.get(canonical(row.label))) return null;
  const a = collection(source),
    b = collection(other);
  if (a && b && a !== b) return null;
  const sameTable = source.path && source.path === other.path;
  const one = canonical(row.source),
    two = canonical(x.source);
  if (one && two && one !== two) return null;
  // Named collections and a common source table resolve ordinary term names.
  // Distinct, unscoped tables require a recognizable catalog-style term ID.
  const catalogName =
    /^(?:HALLMARK_|REACTOME_|KEGG_|GOBP_|GOCC_|GOMF_|WP_|BIOCARTA_|PID_|R-HSA-|R-MMU-)/.test(
      canonical(row.label)
    );
  return sameTable || (a && b) || (one && two) || catalogName ? x : null;
}
function toolbar(view, redraw, metric) {
  const controls = tag('div', 'ep-toolbar');
  controls.setAttribute('role', 'group');
  controls.setAttribute('aria-label', 'Enrichment plot type');
  for (const [mode, title] of [
    ['bars', metric.toUpperCase() + ' bars'],
    ['dots', 'Dot plot'],
    ['heatmap', 'Heatmap']
  ]) {
    const b = action(
      title,
      () => {
        view.mode = mode;
        redraw();
      },
      mode
    );
    b.setAttribute('aria-pressed', String(view.mode === mode));
    controls.append(b);
  }
  return controls;
}
function scales(max) {
  const el = tag('div', 'ep-axis');
  el.setAttribute('aria-hidden', 'true');
  for (const x of [-max, 0, max]) el.append(tag('span', '', score(x)));
  return el;
}
function sizeChannel(rows, record, view, redraw, parent) {
  const choices = [
    ['fdr', 'FDR'],
    ['adjustedP', 'Adjusted P']
  ].filter(([key]) => rows.some((r) => finite(r[key])));
  if (!choices.length) return null;
  const chosen = choices.find(([k]) => k === view.probability) || choices[0];
  if (choices.length > 1) {
    const label = tag('label', 'ep-prob-select', 'Dot size');
    const select = tag('select');
    select.dataset.epControl = 'p';
    for (const [key, title] of choices) select.add(new Option(title, key));
    select.value = chosen[0];
    select.onchange = () => {
      view.probability = select.value;
      redraw();
    };
    label.append(select);
    parent.append(label);
  }
  const legend = tag('div', 'ep-dot-key');
  legend.append(tag('span', '', chosen[1] + ' · dot area'));
  for (const p of [1, 0.05, 0.0001]) {
    const key = tag('span', 'ep-dot-example'),
      dot = tag('i');
    dot.style.setProperty('--ep-dot', dotSize(p) + 'px');
    key.append(dot, document.createTextNode(p === 0.0001 ? '≤0.0001' : String(p)));
    legend.append(key);
  }
  if (rows.some((r) => !finite(r[chosen[0]]))) legend.append(tag('span', '', 'Open circle · unreported'));
  parent.append(legend);
  return chosen;
}
function dotSize(p) {
  if (!finite(p)) return 9;
  const scaled = p <= 0 ? 1 : Math.min(1, Math.max(0, -Math.log10(p) / 4));
  return Math.sqrt(25 + (324 - 25) * scaled);
}
function series(container, props, view, redraw, metric) {
  const { rows, record, selectedId, onSelect } = props;
  const max = axisMax(rows.map((r) => r[metric])),
    dots = view.mode === 'dots';
  const probability = dots ? sizeChannel(rows, record, view, redraw, container) : null;
  const chart = tag('div', 'ep-series');
  chart.dataset.epPlot = view.mode;
  const heading = tag('div', 'ep-grid ep-scale');
  heading.append(tag('span', '', 'Gene set'), scales(max), tag('span', '', metric.toUpperCase()));
  if (dots && probability) heading.append(tag('span', 'ep-num-head', probability[1]));
  if (dots && probability) chart.classList.add('with-probability');
  chart.append(heading);
  for (const row of rows) {
    const b = action('', () => onSelect?.(row.id), 'term:' + row.id);
    b.className = 'ep-grid ep-series-row rp-row';
    b.dataset.epTerm = row.id;
    b.dataset[metric === 'nes' ? 'epNes' : 'epEs'] = finite(row[metric]) ? String(row[metric]) : '';
    b.setAttribute('aria-pressed', String(selectedId === row.id));
    b.append(tag('span', 'ep-term', row.label));
    const track = tag('span', 'ep-score-track');
    if (finite(row[metric])) {
      const pos = 50 + (50 * row[metric]) / max;
      const marker = tag('i', dots ? 'ep-score-dot' : 'ep-score-bar');
      marker.style.setProperty('--ep-color', row[metric] < 0 ? 'var(--ep-neg)' : 'var(--ep-pos)');
      if (dots) {
        marker.style.left = pos + '%';
        const p = probability ? row[probability[0]] : null;
        marker.style.setProperty('--ep-dot', (probability ? dotSize(p) : 9) + 'px');
        if (probability && !finite(p)) marker.classList.add('unreported');
      } else {
        marker.style.left = Math.min(50, pos) + '%';
        marker.style.width = Math.abs(pos - 50) + '%';
        if (!row[metric]) marker.classList.add('is-zero');
      }
      track.append(marker);
    }
    b.append(track, tag('strong', 'ep-num', finite(row[metric]) ? score(row[metric]) : '–'));
    const value = probability && row[probability[0]];
    if (dots && probability) b.append(tag('span', 'ep-num', finite(value) ? score(value) : '–'));
    b.setAttribute(
      'aria-label',
      row.label +
        ', ' + metric.toUpperCase() + ' ' +
        score(row[metric]) +
        (dots && probability ? ', ' + probability[1] + ' ' + score(value) : '')
    );
    chart.append(b);
  }
  container.append(chart);
}
function choices(records, record, view, redraw) {
  const controls = tag('div', 'ep-heat-controls');
  const group = tag('label', 'ep-group', 'Column labels');
  const sel = tag('select');
  sel.dataset.epControl = 'group';
  for (const [key, title] of [
    ['record', 'Result record'],
    ['arm', 'Study group'],
    ['contrast', 'Visit contrast'],
    ['population', 'Cell type']
  ]) {
    const o = new Option(title, key);
    o.disabled = key !== 'record' && !records.some((r) => declared(r, key));
    sel.add(o);
  }
  if (Array.from(sel.options).some((o) => o.value === view.group && o.disabled)) view.group = 'record';
  sel.value = view.group;
  sel.onchange = () => {
    view.group = sel.value;
    redraw();
  };
  group.append(sel);
  const details = tag('details', 'ep-choose');
  details.open = view.open;
  details.ontoggle = () => {
    if (details.isConnected) view.open = details.open;
  };
  const summary = tag('summary', '', 'Compare results (' + view.ids.size + ')');
  summary.dataset.epControl = 'choose';
  details.append(summary);
  const options = tag('div', 'ep-record-options');
  for (const item of records) {
    const lbl = tag('label'),
      input = tag('input');
    input.type = 'checkbox';
    input.checked = view.ids.has(item.id);
    input.disabled = item.id === record.id;
    input.dataset.epControl = 'choose:' + item.id;
    input.onchange = () => {
      if (input.checked) view.ids.add(item.id);
      else view.ids.delete(item.id);
      view.open = true;
      redraw();
    };
    lbl.append(input, document.createTextNode(recordName(item)));
    options.append(lbl);
  }
  details.append(options);
  controls.append(group, details);
  return controls;
}
function paintScore(td, row, max, metric) {
  td.dataset[metric === 'nes' ? 'epNes' : 'epEs'] = finite(row?.[metric]) ? String(row[metric]) : '';
  if (!row || !finite(row[metric])) {
    td.classList.add('ep-missing');
    td.textContent = '–';
    return;
  }
  const start = [31, 49, 57],
    end = row[metric] < 0 ? [179, 104, 61] : [28, 132, 115];
  const v = Math.min(1, Math.abs(row[metric]) / max);
  const rgb = start.map((base, i) => Math.round(base + (end[i] - base) * v));
  td.style.setProperty('--ep-cell', 'rgb(' + rgb.join(',') + ')');
  td.textContent = score(row[metric]);
}
function load(view, record, props, redraw) {
  if (record.rows) return record;
  if (view.cache.has(record.id)) return view.cache.get(record.id);
  if (!props.loadRecord || view.pending.has(record.id)) return null;
  view.pending.add(record.id);
  Promise.resolve()
    .then(() => props.loadRecord(record.id))
    .then((result) => {
      if (!result?.rows) throw Error('This record has no readable pathway rows.');
      view.cache.set(record.id, { ...record, ...result });
    })
    .catch((err) => view.errors.set(record.id, err.message || 'Unknown error'))
    .finally(() => {
      if (!view.errors.has(record.id)) view.pending.delete(record.id);
      if (views.get(view.container) === view) redraw();
    });
  return null;
}
function heatmap(container, props, view, redraw, metric) {
  const { record, rows, selectedId, onSelect, onRecordSelect } = props;
  const records = props.records?.length ? props.records : [record];
  const byId = new Map(records.map((r) => [r.id, r]));
  for (const key of view.ids) if (!byId.has(key) && key !== record.id) view.ids.delete(key);
  view.ids.add(record.id);
  if (!view.hasComparison && records.length > 1) {
    const next =
      records.find((r) => r.id !== record.id && record.path && r.path === record.path) ||
      records.find((r) => r.id !== record.id && collection(record) && collection(r) === collection(record));
    if (next) view.ids.add(next.id);
    view.hasComparison = true;
  }
  container.append(choices(records, record, view, redraw));
  const selected = records.filter((r) => view.ids.has(r.id));
  const columns = selected.map((d) => {
    const other = d.id === record.id ? record : load(view, d, props, redraw);
    return {
      descriptor: d,
      lookup: other ? matchIndex(other.rows) : null,
      label: view.group === 'record' ? recordName(d) : declared(d, view.group) || recordName(d)
    };
  });
  if (view.group !== 'record') columns.sort((a, b) => a.label.localeCompare(b.label));
  const sourceIndex = matchIndex(record.rows || rows);
  const matrix = rows.map((row) =>
    columns.map((c) => match(row, record, c.descriptor, c.lookup, sourceIndex))
  );
  let limit = 0;
  for (const row of matrix)
    for (const item of row) if (finite(item?.[metric])) limit = Math.max(limit, Math.abs(item[metric]));
  const max = axisMax([limit]);
  const legend = tag('div', 'ep-heat-legend');
  legend.append(
    tag('span', '', metric.toUpperCase()),
    tag('span', '', score(-max)),
    tag('i', 'ep-ramp'),
    tag('span', '', score(max)),
    tag('i', 'ep-no-value'),
    tag('span', '', 'Unavailable')
  );
  container.append(legend);
  const wrapper = tag('div', 'ep-heat-scroll'),
    table = tag('table', 'ep-heat');
  table.dataset.epPlot = 'heatmap';
  const title = metric === 'nes' ? 'Normalized enrichment scores' : 'Enrichment scores';
  table.setAttribute('aria-label', title + ' by recorded contrast');
  table.style.minWidth = 125 + columns.length * 72 + 'px';
  const caption = table.createCaption();
  caption.className = 'sr';
  caption.textContent = title + ' across the selected result records';
  const group = document.createElement('colgroup');
  const nameCol = document.createElement('col');
  nameCol.style.width = Math.max(23, 75 / Math.sqrt(Math.max(1, columns.length))) + '%';
  group.append(nameCol);
  for (let i = 0; i < columns.length; i++) group.append(document.createElement('col'));
  table.append(group);
  const head = table.createTHead().insertRow();
  head.append(tag('th', 'ep-term', 'Gene set'));
  const repeated = new Set(
    columns.filter((c, i) => columns.findIndex((d) => d.label === c.label) !== i).map((c) => c.label)
  );
  for (const c of columns) {
    const th = tag('th', '', c.label);
    th.scope = 'col';
    th.title = recordName(c.descriptor);
    if (repeated.has(c.label) && recordName(c.descriptor) !== c.label)
      th.append(tag('small', '', recordName(c.descriptor)));
    head.append(th);
  }
  const body = table.createTBody();
  rows.forEach((row, i) => {
    const tr = body.insertRow(),
      name = tag('th', 'ep-term', row.label);
    name.scope = 'row';
    tr.append(name);
    if (row.id === selectedId) tr.className = 'is-selected';
    columns.forEach((c, j) => {
      const actual = matrix[i][j],
        cell = tr.insertCell();
      if (!actual) {
        paintScore(cell, null, max, metric);
        cell.setAttribute('aria-label', row.label + ', ' + c.label + ', unavailable');
        return;
      }
      const b = action(
        '',
        () =>
          c.descriptor.id === record.id
            ? onSelect?.(actual.id)
            : onRecordSelect?.(c.descriptor.id, actual.id),
        'cell:' + c.descriptor.id + ':' + actual.id
      );
      if (c.descriptor.id !== record.id && !onRecordSelect) b.disabled = true;
      b.title = row.label + ' · ' + c.label + ' · ' + metric.toUpperCase() + ' ' + score(actual[metric]);
      b.setAttribute('aria-label', b.title);
      b.dataset.epTerm = actual.id;
      b.dataset.epRecord = c.descriptor.id;
      paintScore(b, actual, max, metric);
      cell.append(b);
    });
  });
  wrapper.append(table);
  container.append(wrapper);
  const failed = columns.filter((c) => view.errors.has(c.descriptor.id));
  if (failed.length)
    container.append(
      tag('p', 'ep-caption', 'Could not open ' + failed.map((c) => recordName(c.descriptor)).join(', ') + '.')
    );
  else if (columns.some((c) => c.descriptor.id !== record.id && !c.lookup))
    container.append(tag('p', 'ep-caption', 'Reading selected records…'));
  container.append(
    tag('p', 'ep-caption', 'Each column is one recorded contrast. Cells share the same ' + metric.toUpperCase() + ' color scale.')
  );
}
export function resetEnrichmentPlot(container) {
  views.delete(container);
  container?.replaceChildren();
}
export function renderEnrichmentPlot(container, props) {
  if (!container) return;
  if (!props?.record) {
    resetEnrichmentPlot(container);
    return;
  }
  let view = views.get(container);
  if (!view) {
    view = {
      container,
      mode: 'bars',
      group: 'record',
      ids: new Set(),
      cache: new Map(),
      pending: new Set(),
      errors: new Map(),
      hasComparison: false,
      open: false,
      probability: 'fdr'
    };
    views.set(container, view);
  }
  view.props = props;
  function redraw() {
    if (views.get(container) !== view) return;
    // Read current props after an async comparative record load. Its completion
    // cannot restore an older active pathway, page or source study.
    const current = view.props,
      focus = container.contains(document.activeElement) ? document.activeElement.dataset.epControl : null;
    const scroll = container.querySelector('.ep-heat-scroll')?.scrollLeft || 0;
    const root = tag('div', 'ep-plot');
    // Use one statistic for the whole plot, including every heatmap column.
    const rows = current.record.rows || [];
    const metric = rows.some((row) => finite(row.nes)) || !rows.some((row) => finite(row.es)) ? 'nes' : 'es';
    root.append(toolbar(view, redraw, metric));
    if (!current.rows?.length) root.append(tag('p', 'ep-caption', 'No pathways on this page.'));
    else if (view.mode === 'heatmap') heatmap(root, current, view, redraw, metric);
    else series(root, current, view, redraw, metric);
    container.replaceChildren(root);
    if (focus)
      Array.from(root.querySelectorAll('[data-ep-control]'))
        .find((e) => e.dataset.epControl === focus)
        ?.focus({ preventScroll: true });
    const sw = root.querySelector('.ep-heat-scroll');
    if (sw) sw.scrollLeft = scroll;
  }
  redraw();
}
