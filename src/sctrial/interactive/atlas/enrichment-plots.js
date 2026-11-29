// One row is one recorded pathway contrast. Unknown scores stay empty,
// including when an otherwise compatible comparison has no matching term.
import { loadRecordCurve } from './preranked-gsea.js';

const views = new WeakMap();
const preferredMode = new WeakMap();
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
export function analysisScope(record) {
  const scope = record.analysisScope ?? record.scope?.analysisScope;
  if (scope === 'overall' || scope === 'cellType') return scope;
  if (scope != null) return null;
  // Older atlas runs tested one named cell population. A missing population,
  // or a study-group label alone, cannot establish a pooled-cell analysis.
  const label = canonical(record.scope?.population || record.populationLabel);
  return label && !/^(?:all|overall|unknown|unassigned scope|unspecified|(?:both|all) arms|all cells)$/i.test(label)
    ? 'cellType' : null;
}
function declared(record, kind) {
  const s = record.scope || {};
  if (kind === 'population') return analysisScope(record) === 'cellType' ? s.population || record.populationLabel || '' : '';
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
    ['heatmap', 'Heatmap'],
    ['curve', 'Running ES']
  ]) {
    const b = action(
      title,
      () => {
        view.mode = mode;
        preferredMode.set(view.container, mode);
        redraw();
      },
      mode
    );
    b.setAttribute('aria-pressed', String(view.mode === mode));
    controls.append(b);
  }
  return controls;
}
function sameContrast(a, b, varying = 'population') {
  if (varying !== 'population' && analysisScope(a) !== analysisScope(b)) return false;
  if (!declared(a, 'contrast') || !declared(b, 'contrast')) return false;
  if (!declared(a, 'arm') && !declared(b, 'arm') && a.path !== b.path && !(a.mapping && b.mapping))
    return false;
  for (const axis of ['arm', 'contrast', 'population'])
    if (axis !== varying && declared(a, axis) !== declared(b, axis)) return false;
  if (collection(a) !== collection(b) || (!collection(a) && (!a.path || a.path !== b.path))) return false;
  const extraA = a.fieldScope?.and, extraB = b.fieldScope?.and;
  if (extraA?.column !== extraB?.column || extraA?.label !== extraB?.label) return false;
  // The same local GMT filename can have different contents. Check its definitions after loading.
  const criteria = [
    ['scope', 'field', 'fieldValue', 'analysis', 'method'],
    [
      'mapping',
      'population',
      'visit',
      'arm',
      'participant',
      'baseline',
      'followup',
      'layer',
      'normalization',
      'symbolColumn',
      'includeArtifacts'
    ],
    ['parameters', 'nullModel', 'weight', 'minSize', 'maxSize', 'requestedPermutations', 'requestedSeed']
  ];
  for (const [parent, ...keys] of criteria)
    for (const key of keys) {
      if (varying === 'contrast' && parent === 'mapping' && ['baseline', 'followup'].includes(key)) continue;
      if ((a[parent]?.[key] ?? null) !== (b[parent]?.[key] ?? null)) return false;
    }
  for (const key of ['collectionId', 'collectionRelease', 'collectionSha256'])
    if ((a[key] || '') !== (b[key] || '')) return false;
  return true;
}
function sameDefinitions(a, b) {
  if (!a.rerunCollection && !b.rerunCollection) return true;
  if (a.collectionSha256 && a.collectionSha256 === b.collectionSha256) return true;
  const left = a.rerunCollection,
    right = b.rerunCollection;
  if (!left || !right || left.length !== right.length) return false;
  const sets = new Map(right.map((set) => [set.id, set]));
  return left.every((set) => {
    const found = sets.get(set.id);
    if (found?.label !== set.label || !found?.members || found.members.length !== set.members.length)
      return false;
    const members = new Set(set.members);
    return found.members.every((gene) => members.has(gene));
  });
}
function populationPicker(options, chosen, set) {
  const controls = tag('div', 'ep-populations');
  const label = tag('label', 'ep-population');
  label.append(tag('span', '', 'Cell type'));
  const picker = tag('select');
  picker.dataset.epControl = 'population';
  picker.setAttribute('aria-label', 'Cell type');
  for (const name of options) picker.add(new Option(name, name));
  picker.value = chosen;
  picker.onchange = () => set(picker.value);
  const index = options.indexOf(chosen);
  const previous = action('‹', () => set(options[index - 1]), 'prev-population');
  const next = action('›', () => set(options[index + 1]), 'next-population');
  previous.setAttribute('aria-label', 'Previous cell type');
  next.setAttribute('aria-label', 'Next cell type');
  previous.disabled = index <= 0;
  next.disabled = index >= options.length - 1;
  label.append(picker);
  controls.append(label, previous, next);
  return controls;
}
function setScope(view, scope, population) {
  const { record, onScopeChange } = view.props;
  view.targetScope = scope;
  if (scope === 'cellType' && population) view.lastCell = view.population = population;
  const cell = scope === 'cellType' ? view.population || null : null;
  const pending = analysisScope(record) !== scope || (scope === 'cellType' && cell !== declared(record, 'population'));
  if (onScopeChange) onScopeChange(scope, cell, pending);
  else view.redraw();
}

export function selectPlotPopulation(container, label) {
  const view = views.get(container);
  if (!view || !label) return false;
  setScope(view, 'cellType', label);
  return true;
}

function keepPathway(container, props, view, redraw) {
  const { record, selectedId, records, onRecordSelect, onRunPopulation } = props;
  const row = record.rows.find(r => r.id === selectedId);
  if (!row) return false;
  const current = analysisScope(record);
  const currentCell = declared(record, 'population');
  const related = (records || []).filter(r => r.id === record.id || sameContrast(record, r));
  const savedCells = related.map(r => declared(r, 'population')).filter(Boolean);
  const options = [...new Set([...(props.populations || []).map(p => p.label), ...savedCells])]
    .sort((a, b) => a.localeCompare(b));
  if (!current && !options.length && !related.some(other => other.id !== record.id && analysisScope(other))) {
    container.append(tag('p', 'ep-caption', 'Population scope unreported in this result.'));
    return false;
  }
  const context = JSON.stringify([record.id, selectedId, props.scopeRevision]);
  if (view.popContext !== context) {
    view.popContext = context;
    if (view.recordScope !== current) {
      view.ids.clear();
      view.hasComparison = false;
      view.group = 'record';
    }
    view.recordScope = view.targetScope = current;
    view.population = currentCell || (options.includes(view.lastCell) && view.lastCell) ||
      savedCells[0] || props.selectedPopulation || options[0] || '';
    if (currentCell) view.lastCell = currentCell;
  }

  const controls = tag('div', 'ep-scope-controls');
  const toggle = tag('div', 'ep-scope-toggle');
  toggle.setAttribute('role', 'group');
  toggle.setAttribute('aria-label', 'GSEA population scope');
  for (const [key, label] of [['overall', 'Overall'], ['cellType', 'By cell type']]) {
    const button = action(label, () => setScope(view, key), 'scope-' + key);
    button.setAttribute('aria-pressed', String(view.targetScope === key));
    toggle.append(button);
  }
  controls.append(toggle);
  if (view.targetScope === 'cellType' && options.length) {
    controls.append(populationPicker(options, view.population, name => setScope(view, 'cellType', name)));
  }
  if (current === 'cellType' && view.targetScope === 'cellType' && currentCell === view.population &&
      new Set(savedCells).size > 1 && (view.mode !== 'heatmap' || view.group !== 'population')) {
    controls.append(action('Compare cell types', () => {
      view.mode = 'heatmap';
      preferredMode.set(view.container, view.mode);
      view.group = 'population';
      view.ids = new Set(related.filter(r => declared(r, 'population')).map(r => r.id));
      view.hasComparison = true;
      redraw();
    }, 'compare-cell-types'));
  }
  container.append(controls);
  const target = view.targetScope;
  const chosen = target === 'cellType' ? view.population : '';
  if (!target) {
    container.append(tag('p', 'ep-caption', 'Population scope unreported in this result.'));
    return false;
  }
  if (target === current && (!chosen || chosen === currentCell)) return false;

  const candidates = related.filter(r => analysisScope(r) === target &&
    (target === 'overall' || declared(r, 'population') === chosen));
  const destination = target === 'overall' ? 'all cells' : chosen || 'an individual cell type';
  const missing = tag('div', 'ep-empty ep-scope-pending');
  missing.setAttribute('role', 'status');
  container.append(missing);
  // A later run may have excluded the chosen pathway. Search older compatible
  // runs as well, keeping the original gene-set definition and contrast.
  for (const candidate of candidates.reverse()) {
    const other = load(view, candidate, props, redraw);
    if (!other && view.errors.has(candidate.id)) continue;
    if (!other) {
      missing.textContent = 'Reading GSEA results for ' + destination + '…';
      return true;
    }
    const found = sameDefinitions(record, other) &&
      match(row, record, other, matchIndex(other.rows), matchIndex(record.rows));
    if (found) {
      queueMicrotask(() => {
        if (views.get(view.container) === view && view.popContext === context &&
            view.targetScope === target && (!chosen || view.population === chosen))
          onRecordSelect(other.id, found.id);
      });
      return true;
    }
  }
  const contrast = declared(record, 'contrast');
  missing.append(tag('strong', '', row.label), tag('p', '',
    candidates.some(c => view.errors.has(c.id)) ? 'A recorded result for ' + destination + ' could not be read.' :
      'No matching result for ' + destination + (contrast ? ' at ' + contrast : '') + '.'));
  if (onRunPopulation && (target === 'overall' || props.populations?.some(p => p.label === chosen))) {
    const title = target === 'overall' ? 'Run overall GSEA' : 'Run GSEA for ' + chosen;
    missing.append(action(title, () => onRunPopulation(chosen || null, target), 'run-population'));
  }
  return true;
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
  const group = tag('label', 'ep-group', 'Compare by');
  const sel = tag('select');
  sel.dataset.epControl = 'group';
  for (const [key, title] of [
    ['record', 'Result record'],
    ['arm', 'Study group'],
    ['contrast', 'Visit contrast'],
    ['population', 'Cell type']
  ]) {
    const o = new Option(title, key);
    o.disabled = key !== 'record' && (!records.some((r) => declared(r, key)) ||
      (key === 'population' && analysisScope(record) !== 'cellType'));
    sel.add(o);
  }
  if (Array.from(sel.options).some((o) => o.value === view.group && o.disabled)) view.group = 'record';
  sel.value = view.group;
  sel.onchange = () => {
    view.group = sel.value;
    if (view.group !== 'record') {
      view.ids = new Set(records.filter(r => r.id === record.id ||
        (declared(r, view.group) && sameContrast(record, r, view.group))).map(r => r.id));
    }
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
    input.disabled = item.id === record.id || (view.group !== 'record' &&
      (!declared(item, view.group) || !sameContrast(record, item, view.group)));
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
    const peers = records.filter(r => r.id !== record.id && analysisScope(r) === analysisScope(record));
    const next = peers.find(r => record.path && r.path === record.path) ||
      peers.find(r => collection(record) && collection(r) === collection(record));
    if (next) view.ids.add(next.id);
    view.hasComparison = true;
  }
  container.append(choices(records, record, view, redraw));
  const selected = records.filter(r => view.ids.has(r.id) && (r.id === record.id ||
    view.group === 'record' || (declared(r, view.group) && sameContrast(record, r, view.group))));
  const columns = selected.map((d) => {
    const other = d.id === record.id ? record : load(view, d, props, redraw);
    return {
      descriptor: d,
      lookup: other && (view.group === 'record' || sameDefinitions(record, other))
        ? matchIndex(other.rows) : null,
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
function svgElement(type, attrs, title) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', type);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (title != null) node.textContent = title;
  return node;
}
function rankedMetric(svg, scores, x, left, right, zeroY) {
  const n = scores.length;
  let extent = 0;
  for (const value of scores) extent = Math.max(extent, Math.abs(value));
  const scoreY = (value) => zeroY - (extent ? (value / extent) * 32 : 0);
  svg.append(svgElement('text', { x: left, y: 161 }, 'Rank score'));
  // A positive and a negative filled area share a zero baseline and the same signed scale.
  const positive = [],
    negative = [];
  for (let i = 0; i < n; i++) {
    const point = [x(i + 1), scoreY(scores[i])];
    (scores[i] >= 0 ? positive : negative).push(point);
  }
  if (positive.length && negative.length) {
    const boundary = positive.length,
      a = scores[boundary - 1],
      b = scores[boundary];
    const zero = [x(boundary + a / (a - b)), zeroY];
    positive.push(zero);
    negative.unshift(zero);
  }
  const area = (pts, fill) => {
    if (!pts.length) return;
    const coords = pts.map(([xx, yy]) => xx.toFixed(4) + ',' + yy.toFixed(4));
    svg.append(
      svgElement('path', {
        d:
          'M' +
          pts[0][0] +
          ',' +
          zeroY +
          ' L' +
          coords.join(' ') +
          ' L' +
          pts[pts.length - 1][0] +
          ',' +
          zeroY +
          ' Z',
        fill,
        'fill-opacity': 0.68,
        'data-ep-rank-area': fill
      })
    );
  };
  area(positive, 'var(--ep-pos)');
  area(negative, 'var(--ep-neg)');
  for (const value of new Set([extent, 0, -extent])) {
    const yy = scoreY(value);
    svg.append(svgElement('text', { x: left - 7, y: yy + 4, 'text-anchor': 'end' }, score(value)));
  }
  svg.append(svgElement('line', { x1: left, x2: right, y1: zeroY, y2: zeroY, class: 'ep-guide' }));
}
function runningCurve(container, props, view, redraw) {
  const { record, selectedId } = props;
  const row = record.rows.find((r) => r.id === selectedId);
  if (!row) return;
  const wrap = tag('section', 'ep-curve');
  wrap.dataset.epPlot = 'curve';
  wrap.setAttribute('aria-label', 'Running enrichment score');
  const title = tag('h3', '', row.label.replaceAll('_', ' '));
  title.title = row.label;
  wrap.append(title);
  container.append(wrap);
  const missing = () => {
    const message = tag('div', 'ep-empty');
    message.append(tag('p', '', 'This result has no ranked genes or saved running enrichment scores.'));
    const name = declared(record, 'population');
    if (props.onRunPopulation && analysisScope(record) === 'overall')
      message.append(action('Run overall GSEA', () => props.onRunPopulation(null, 'overall'), 'compute-curve'));
    else if (props.onRunPopulation && props.populations?.some((p) => p.label === name))
      message.append(action('Run GSEA for ' + name, () => props.onRunPopulation(name, 'cellType'), 'compute-curve'));
    wrap.append(message);
  };
  if (!record.ranking && !row.hasStoredCurve) return missing();
  const key = JSON.stringify([record.id, row.id]);
  if (view.curve?.key !== key) {
    const slot = { key, status: 'loading' };
    view.curve = slot;
    Promise.resolve()
      .then(() => loadRecordCurve(record, row.id))
      .then((data) => {
        slot.data = data;
        slot.status = 'ready';
      })
      .catch((error) => {
        slot.status = 'error';
        slot.message = error.message;
      })
      .finally(() => {
        if (view.curve === slot && views.get(view.container) === view) redraw();
      });
  }
  const slot = view.curve;
  if (slot.status === 'loading') {
    wrap.append(tag('p', 'ep-caption', 'Reading ranked genes…'));
    return;
  }
  if (slot.status === 'error') {
    wrap.append(tag('p', 'ep-empty', slot.message || 'The running score could not be read.'));
    return;
  }
  if (!slot.data?.running?.length) return missing();
  const { running, hits, peakRank, es } = slot.data;
  const n = running.length;
  // One path vertex for every ranked gene. The rug includes every reported hit.
  const width = Math.max(255, Math.min(880, view.container.clientWidth || 682));
  const left = width < 450 ? 45 : 54,
    right = width - 14,
    top = 10,
    base = 122;
  const ranks = record.ranking;
  const hasScores = ranks?.scores?.length === n && ranks.genes?.length === n;
  const zeroY = hasScores ? 206 : 149;
  const bottom = hasScores ? 265 : 173;
  let low = 0,
    high = 0;
  for (const value of running) {
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  if (!low && !high) high = 1;
  const x = (rank) => left + ((right - left) * rank) / n;
  const y = (value) => base - ((base - top) * (value - low)) / (high - low);
  const svg = svgElement('svg', {
    viewBox: '0 0 ' + width + ' ' + bottom,
    role: 'img',
    'aria-label':
      'Running enrichment score across ' +
      n.toLocaleString() +
      ' ranked genes, ' +
      hits.length +
      ' matched genes. Peak ES ' +
      score(es) +
      ' at rank ' +
      peakRank +
      '.'
  });
  for (const value of new Set([high, 0, low])) {
    svg.append(
      svgElement('line', { x1: left, x2: right, y1: y(value), y2: y(value), class: 'ep-guide' }),
      svgElement('text', { x: left - 7, y: y(value) + 4, 'text-anchor': 'end' }, score(value))
    );
  }
  const coords = ['M' + left + ',' + y(0)];
  for (let i = 0; i < n; i++) coords.push(x(i + 1).toFixed(4) + ',' + y(running[i]).toFixed(4));
  const color = es < 0 ? 'var(--ep-neg)' : 'var(--ep-pos)';
  svg.append(
    svgElement('path', {
      d: coords.join(' '),
      fill: 'none',
      stroke: color,
      'stroke-width': 2,
      'data-ep-points': n
    })
  );
  const rug = [];
  const memberRanks = new Set(hits);
  const leadingGenes = new Set(slot.data.leadingEdge || []);
  for (const hit of hits) rug.push('M' + x(hit + 1).toFixed(4) + ',131v9');
  svg.append(
    svgElement('path', { d: rug.join(' '), stroke: color, 'stroke-width': 1, 'data-ep-hits': hits.length })
  );
  if (hasScores) rankedMetric(svg, ranks.scores, x, left, right, zeroY);
  svg.append(
    svgElement('text', { x: left, y: bottom - 4 }, '1'),
    svgElement('text', { x: (left + right) / 2, y: bottom - 4, 'text-anchor': 'middle' }, 'Gene rank'),
    svgElement('text', { x: right, y: bottom - 4, 'text-anchor': 'end' }, n.toLocaleString())
  );
  const line = svgElement('line', { y1: top, y2: hasScores ? 239 : 140, class: 'ep-rank-cursor' });
  const point = svgElement('circle', { r: 4, fill: color, stroke: '#fff' });
  svg.append(line, point);
  const figure = tag('figure', 'ep-curve-figure');
  figure.append(tag('figcaption', '', 'Running enrichment score'), svg);
  const cursor = tag('input');
  cursor.type = 'range';
  cursor.min = '1';
  cursor.max = String(n);
  cursor.step = '1';
  cursor.setAttribute('aria-label', 'Inspect gene rank');
  cursor.dataset.epControl = 'rank';
  const readout = tag('output', 'ep-rank-readout');
  const update = (rank) => {
    slot.rank = Math.max(1, Math.min(n, rank));
    cursor.value = String(slot.rank);
    const i = slot.rank - 1,
      gene = hasScores ? ranks.genes[i] : null;
    const member = memberRanks.has(i);
    const status = member
      ? gene && leadingGenes.has(gene)
        ? 'Leading-edge member'
        : 'Gene-set member'
      : 'Outside gene set';
    readout.textContent = [
      gene,
      'Rank ' + slot.rank.toLocaleString(),
      hasScores ? 'Rank score ' + score(ranks.scores[i]) : null,
      'Running ES ' + score(running[i]),
      status
    ]
      .filter(Boolean)
      .join(' · ');
    cursor.setAttribute('aria-valuetext', readout.textContent);
    line.setAttribute('x1', x(slot.rank));
    line.setAttribute('x2', x(slot.rank));
    point.setAttribute('cx', x(slot.rank));
    point.setAttribute('cy', y(running[slot.rank - 1]));
  };
  cursor.oninput = () => update(cursor.valueAsNumber);
  const pointRank = (event) => {
    const transform = svg.getScreenCTM();
    if (!transform) return;
    const pt = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
    update(Math.round(((pt.x - left) / (right - left)) * n));
  };
  svg.onclick = pointRank;
  svg.onpointermove = (event) => {
    if (event.pointerType === 'mouse') pointRank(event);
  };
  update(slot.rank || peakRank);
  const summary = tag('div', 'ep-curve-summary');
  summary.append(
    tag('span', '', 'Peak ES ' + score(es) + ' · rank ' + peakRank.toLocaleString()),
    tag('span', '', hits.length.toLocaleString() + ' of ' + n.toLocaleString() + ' genes')
  );
  wrap.append(summary, figure, cursor, readout);
  if (hasScores) {
    const unit = record.contrast?.unit;
    wrap.append(
      tag(
        'p',
        'ep-caption',
        'Rank score · mean paired change in expression' + (unit ? ' (' + unit + ')' : '') + '.'
      )
    );
  }
}
export function resetEnrichmentPlot(container) {
  views.get(container)?.resize?.disconnect();
  views.delete(container);
  preferredMode.delete(container);
  container?.replaceChildren();
}
export function setEnrichmentPlotType(container, name) {
  const mode = { bar: 'bars', dot: 'dots', heatmap: 'heatmap', curve: 'curve' }[name];
  if (!container || !mode) return;
  preferredMode.set(container, mode);
  const view = views.get(container);
  if (view) {
    view.mode = mode;
    view.redraw();
  }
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
      mode: preferredMode.get(container) || 'bars',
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
    let lastWidth = container.clientWidth;
    view.resize = new ResizeObserver(() => {
      const width = container.clientWidth;
      if (width === lastWidth) return;
      lastWidth = width;
      if (width && view.mode === 'curve') view.redraw?.();
    });
    view.resize.observe(container);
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
    const summary = container.closest('#resultProjection');
    const metricLabel = summary?.querySelector('.rp-scale-name');
    // Use one statistic for the whole plot, including every heatmap column.
    const rows = current.record.rows || [];
    const metric = rows.some((row) => finite(row.nes)) || !rows.some((row) => finite(row.es)) ? 'nes' : 'es';
    const showingCurve = view.mode === 'curve';
    const plotName = showingCurve ? 'Running ES' : metric.toUpperCase();
    if (metricLabel) metricLabel.textContent = plotName;
    container.setAttribute('aria-label', showingCurve ? 'Running enrichment score' : 'Enrichment scores');
    root.append(toolbar(view, redraw, metric));
    if (!keepPathway(root, current, view, redraw)) {
      if (!current.rows?.length) root.append(tag('p', 'ep-caption', 'No pathways on this page.'));
      else if (view.mode === 'curve') runningCurve(root, current, view, redraw);
      else if (view.mode === 'heatmap') heatmap(root, current, view, redraw, metric);
      else series(root, current, view, redraw, metric);
    }
    container.replaceChildren(root);
    if (focus)
      Array.from(root.querySelectorAll('[data-ep-control]'))
        .find((e) => e.dataset.epControl === focus)
        ?.focus({ preventScroll: true });
    const sw = root.querySelector('.ep-heat-scroll');
    if (sw) sw.scrollLeft = scroll;
  }
  view.redraw = redraw;
  redraw();
}
