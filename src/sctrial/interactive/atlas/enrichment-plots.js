// One row is one recorded pathway contrast. Unknown scores stay empty,
// including when an otherwise compatible comparison has no matching term.
import { savedContrast, studyFieldFilters as recordedFields } from './result-contrast.js';
import { DISCOVERY_FDR, enrichmentRunSummary } from './gsea-statistics.js';
import { loadRecordCurve } from './preranked-gsea.js';
import { nounFor } from './display-text.js';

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
// A gene-set identifier wraps after an underscore, not inside a word.
const termName = (el, label) => {
  const parts = String(label).split('_');
  parts.forEach((part, i) => {
    if (i < parts.length - 1) el.append(part + '_', document.createElement('wbr'));
    else el.append(part);
  });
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
  if (kind.startsWith('obs:')) {
    const value = recordedFields(record).get(kind.slice(4));
    if (value !== undefined) return value;
    return (record.atlasArchive || record.origin === 'computed') && record.mapping ? 'All values' : '';
  }
  if (kind === 'population') return analysisScope(record) === 'cellType' ? s.population || record.populationLabel || '' : '';
  if (kind === 'arm') return savedContrast(record).arm;
  if (kind === 'contrast') {
    const c = savedContrast(record);
    if (c.reference == null || c.comparison == null) return s.contrast || '';
    const direction = c.reference + ' → ' + c.comparison;
    return c.kind === 'visit' ? direction : [c.field, direction, c.atVisit].filter(Boolean).join(' · ');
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
function match(row, source, other, indexed, sourceIndex, compareDefinitions = false) {
  if (source.id === other.id) return row;
  if (!indexed) return null;
  // A gene-set accession identifies a pathway across named collections.
  const accession = pathwayIdentity(row);
  if (accession && sourceIndex.byAccession.get(accession) && indexed.byAccession.has(accession))
    return indexed.byAccession.get(accession);
  const x = indexed.byName.get(canonical(row.label));
  if (!x || !sourceIndex.byName.get(canonical(row.label))) return null;
  // An explicit saved-run comparison may align named pathways across releases.
  // The plot reports differences in the full and ranking-matched member lists.
  if (compareDefinitions && source.sets && other.sets) return x;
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
const definitionIndexes = new WeakMap();
function recordedMembers(record, row) {
  let index = definitionIndexes.get(record);
  if (!index) {
    index = {
      definitions: new Map((record.sets || record.rerunCollection || []).map(set => [set.id, set])),
      ranked: record.ranking?.genes ? new Set(record.ranking.genes) : null
    };
    definitionIndexes.set(record, index);
  }
  const symbols = index.definitions.get(row.id)?.members ?? row.members;
  if (!symbols) return {};
  const full = new Set(symbols);
  const matched = index.ranked ? new Set(symbols.filter(gene => index.ranked.has(gene))) : null;
  return {full, matched};
}

function membershipNote(source, row, other, term) {
  if (source.id === other.id) return '';
  const a = recordedMembers(source, row), b = recordedMembers(other, term);
  const equal = (one, two) => one.size === two.size && [...one].every(gene => two.has(gene));
  const notes = [];
  if (a.full && b.full) {
    if (!equal(a.full, b.full)) notes.push('Gene-set definitions differ');
  } else notes.push('Gene-set definitions unreported');
  if (a.matched && b.matched) {
    if (!equal(a.matched, b.matched))
      notes.push('Matched members differ (' + b.matched.size + ' vs ' + a.matched.size + ')');
    else if (notes.length) notes.push('Same ' + b.matched.size + ' matched ' + nounFor(b.matched.size, 'member'));
  } else if (Number.isSafeInteger(row.matchedSize) && Number.isSafeInteger(term.matchedSize) &&
      row.matchedSize !== term.matchedSize) {
    notes.push('Matched counts differ (' + term.matchedSize + ' vs ' + row.matchedSize + ')');
  } else notes.push('Matched member lists unavailable');
  return notes.join(' · ');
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
  const left = savedContrast(a), right = savedContrast(b);
  if (varying === 'population' && left.key !== right.key) return false;
  if (!['contrast', 'armAndVisit'].includes(varying) &&
      (left.kind !== right.kind || left.field !== right.field || left.atVisit !== right.atVisit || left.design !== right.design)) return false;
  if (!declared(a, 'arm') && !declared(b, 'arm') && a.path !== b.path && !(a.mapping && b.mapping))
    return false;
  const field = varying.startsWith('obs:') ? varying.slice(4) : null;
  for (const axis of ['arm', 'contrast', 'population']) {
    if (axis === varying || (varying === 'armAndVisit' && axis !== 'population')) continue;
    if (declared(a, axis) !== declared(b, axis)) return false;
  }
  if (collection(a) !== collection(b) || (!collection(a) && (!a.path || a.path !== b.path))) return false;
  if (field) {
    if (!declared(a, varying) || !declared(b, varying)) return false;
    const left = recordedFields(a), right = recordedFields(b);
    if (!left.has(field) && !right.has(field)) return false;
    left.delete(field);
    right.delete(field);
    if (left.size !== right.size || [...left].some(([key, value]) => right.get(key) !== value)) return false;
  } else {
    const extraA = a.fieldScope?.and, extraB = b.fieldScope?.and;
    if (extraA?.column !== extraB?.column || extraA?.label !== extraB?.label) return false;
  }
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
      if (['contrast', 'armAndVisit'].includes(varying) && parent === 'parameters' && key === 'nullModel' &&
          left.design !== right.design && [a.parameters?.nullModel, b.parameters?.nullModel].every(n => ['paired', 'independent'].includes(n))) continue;
      if (field && parent === 'scope' && ['field', 'fieldValue'].includes(key)) continue;
      if (parent === 'mapping' && ['baseline', 'followup'].includes(key) &&
          (['contrast', 'armAndVisit'].includes(varying) || left.atVisit != null && right.atVisit != null)) continue;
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
function plotContrast(root, view, props) {
  const { record, selectedId, onRecordSelect, onRunReverse } = props;
  const currentContrast = savedContrast(record);
  const {reference, comparison} = currentContrast;
  const signed = Boolean(reference != null && comparison != null && (record.origin === 'computed' || record.atlasArchive));
  const fields = new Set(props.records.flatMap(r => [...recordedFields(r).keys()]));
  const label = r => savedContrast(r).label;
  const key = r => savedContrast(r).key;
  const choices = new Map([[key(record), record]]);
  for (const candidate of [...props.records].reverse()) {
    const id = key(candidate);
    if (choices.has(id)) continue;
    if (sameContrast(record, candidate, 'armAndVisit') ||
        [...fields].some(field => sameContrast(record, candidate, 'obs:' + field))) choices.set(id, candidate);
  }
  const box = tag('div', 'ep-contrast');
  const group = tag('div', 'ep-contrast-row');
  const caption = tag('label', 'ep-contrast-field');
  caption.append(tag('span', '', 'Study contrast'));
  if (choices.size > 1) {
    const select = tag('select');
    select.dataset.epControl = 'contrast';
    select.setAttribute('aria-label', 'Study contrast');
    for (const other of choices.values()) select.add(new Option(label(other), other.id));
    select.value = record.id;
    select.onchange = async () => {
      const id = select.value, request = {};
      view.contrastRequest = request;
      const current = () => views.get(view.container) === view && view.props.record.id === record.id &&
        view.props.selectedId === selectedId && view.contrastRequest === request && select.isConnected;
      try {
        const next = await props.loadRecord(id);
        if (!current()) return;
        if (!sameDefinitions(record, next)) throw Error('The saved collections have different gene-set definitions.');
        const row = record.rows.find(item => item.id === selectedId);
        const found = row && match(row, record, next, matchIndex(next.rows), matchIndex(record.rows));
        view.contrastNotice = row && !found ? { id: next.id, text: row.label + ' was not tested in this contrast.' } : null;
        onRecordSelect(id, found?.id);
      } catch (error) {
        if (current()) {
          select.value = record.id;
          status.textContent = error.message || 'Could not open this contrast.';
        }
      }
    };
    caption.append(select);
  } else caption.append(tag('strong', '', label(record)));
  group.append(caption);
  const reversed = [...choices.values()].some(r => {
    const other = savedContrast(r);
    return other.reference === comparison && other.comparison === reference &&
      other.kind === currentContrast.kind && other.field === currentContrast.field &&
      other.atVisit === currentContrast.atVisit && other.design === currentContrast.design && sameContrast(record, r, 'contrast');
  });
  if (onRunReverse && reference && comparison && !reversed)
    group.append(action('Run reverse contrast', onRunReverse, 'reverse-contrast'));
  box.append(group);
  if (signed) {
    const direction = tag('div', 'ep-direction-key');
    direction.append(tag('span', 'ep-key-pos', 'Positive NES · upper end of the ' + comparison + ' − ' + reference + ' ranking'),
      tag('span', 'ep-key-neg', 'Negative NES · lower end'));
    direction.append(tag('small', 'ep-rank-metric', 'Rank metric · ' + (record.contrast?.method || 'Unreported')));
    box.append(direction);
  } else if (reference && comparison) {
    box.append(tag('p', '', 'Reference: ' + reference + ' · Comparison: ' + comparison));
  }
  const status = tag('p', 'ep-contrast-notice', view.contrastNotice?.id === record.id ? view.contrastNotice.text : '');
  status.setAttribute('role', 'status');
  box.append(status);
  root.append(box);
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
      view.heatRecord = null;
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
      view.ids = defaultColumns(records.filter(r => analysisScope(r) === 'cellType'), record, 'population');
      view.heatRecord = record.id;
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
function sizeChannel(rows, view, redraw, parent) {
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
// Bars state the adjusted P value of each pathway and fade when it exceeds
// the threshold counted in the run summary.
function barChannel(rows, record, parent) {
  const chosen = rows.some((r) => finite(r.fdr))
    ? ['fdr', 'FDR']
    : rows.some((r) => finite(r.adjustedP))
      ? ['adjustedP', record?.adjustedPLabel || 'Adjusted P']
      : null;
  if (!chosen) return null;
  const legend = tag('div', 'ep-bar-key');
  const example = (state, text) => {
    const key = tag('span', 'ep-bar-example');
    key.append(tag('i', state), document.createTextNode(text));
    return key;
  };
  legend.append(
    example('', chosen[1] + ' ≤ ' + DISCOVERY_FDR),
    example('ep-weak', chosen[1] + ' > ' + DISCOVERY_FDR)
  );
  if (rows.some((r) => !finite(r[chosen[0]]))) legend.append(example('unreported', chosen[1] + ' unreported'));
  parent.append(legend);
  return chosen;
}
function series(container, props, view, redraw, metric, sharedMax, sharedProbability) {
  const { rows, selectedId, onSelect } = props;
  const max = sharedMax ?? axisMax(rows.map((r) => r[metric])),
    dots = view.mode === 'dots';
  const probability = sharedProbability !== undefined
    ? sharedProbability
    : dots
      ? sizeChannel(rows, view, redraw, container)
      : barChannel(rows, props.record, container);
  const chart = tag('div', 'ep-series');
  chart.dataset.epPlot = view.mode;
  if (props.panelLabel) {
    chart.setAttribute('role', 'group');
    chart.setAttribute('aria-label', props.panelLabel + ', ' + (dots ? 'Dot plot' : metric.toUpperCase() + ' bars'));
  }
  const heading = tag('div', 'ep-grid ep-scale');
  heading.append(tag('span', '', 'Gene set'), scales(max), tag('span', '', metric.toUpperCase()));
  if (probability) heading.append(tag('span', 'ep-num-head', probability[1]));
  if (probability) chart.classList.add('with-probability');
  chart.append(heading);
  for (const row of rows) {
    const b = action('', () => onSelect?.(row.id), 'term:' + row.id);
    b.disabled = row.unmatched === true;
    b.className = 'ep-grid ep-series-row rp-row';
    b.dataset.epTerm = row.id;
    b.dataset[metric === 'nes' ? 'epNes' : 'epEs'] = finite(row[metric]) ? String(row[metric]) : '';
    b.setAttribute('aria-pressed', String(selectedId === row.id));
    const term = termName(tag('span', 'ep-term'), row.label);
    if (row.membershipNote) term.append(tag('small', 'ep-membership', row.membershipNote));
    b.append(term);
    const track = tag('span', 'ep-score-track');
    if (finite(row[metric])) {
      const pos = 50 + (50 * row[metric]) / max;
      const marker = tag('i', dots ? 'ep-score-dot' : 'ep-score-bar');
      marker.style.setProperty('--ep-color', row[metric] < 0 ? 'var(--ep-neg)' : 'var(--ep-pos)');
      const p = probability ? row[probability[0]] : null;
      if (probability && !finite(p)) marker.classList.add('unreported');
      if (dots) {
        marker.style.left = pos + '%';
        marker.style.setProperty('--ep-dot', (probability ? dotSize(p) : 9) + 'px');
      } else {
        marker.style.left = Math.min(50, pos) + '%';
        marker.style.width = Math.abs(pos - 50) + '%';
        if (!row[metric]) marker.classList.add('is-zero');
        if (finite(p) && p > DISCOVERY_FDR) marker.classList.add('ep-weak');
      }
      track.append(marker);
    }
    b.append(track, tag('strong', 'ep-num', finite(row[metric]) ? score(row[metric]) : '–'));
    const value = probability && row[probability[0]];
    if (probability) b.append(tag('span', 'ep-num', finite(value) ? score(value) : '–'));
    b.setAttribute(
      'aria-label',
      row.label +
        ', ' + metric.toUpperCase() + ' ' +
        score(row[metric]) +
        (probability ? ', ' + probability[1] + ' ' + score(value) : '') +
        (row.membershipNote ? ', ' + row.membershipNote : '')
    );
    chart.append(b);
  }
  container.append(chart);
}
function comparisonValue(record, group) {
  if (group === 'population' && analysisScope(record) === 'overall') return 'Overall (all cells)';
  return declared(record, group);
}
function defaultColumns(records, record, group) {
  if (group === 'record') return new Set([record.id]);
  const ids = new Set(), levels = new Set();
  for (const other of [record, ...records.slice().reverse()]) {
    if (group === 'population' && analysisScope(other) !== 'cellType') continue;
    const level = comparisonValue(other, group);
    if (level && !levels.has(level) && (other.id === record.id || sameContrast(record, other, group))) {
      levels.add(level);
      ids.add(other.id);
    }
  }
  // A between-arm test has one joint result with no single arm assignment.
  if (!ids.size && group === 'arm' && record.mapping?.arm) ids.add(record.id);
  return ids;
}

function comparisonAxes(records, record) {
  const armField = record.mapping?.arm;
  const axes = [['population', 'Cell type']];
  if (armField || records.some(item => declared(item, 'arm')))
    axes.push(['arm', armField && armField.toLowerCase() !== 'arm' ? 'Arm (' + armField + ')' : 'Arm']);
  axes.push(['contrast', 'Study contrast']);
  const fields = new Set(records.flatMap(item => [...recordedFields(item).keys()]));
  for (const name of fields) axes.push(['obs:' + name, name]);
  axes.push(['record', 'Saved run']);
  return axes;
}

function comparisonLabels(records, group, selected) {
  const shortIds = new Map();
  for (const record of records) {
    const prefix = record.id.replace(/^gsea-/, '').slice(0, 8);
    shortIds.set(prefix, (shortIds.get(prefix) || 0) + 1);
  }
  const labels = new Map(records.map((item, index) => {
    const archived = item.atlasArchive;
    const computed = archived || item.origin === 'computed';
    const number = item.sequence || item.menuLabel?.match(/^Run (\d+) ·/)?.[1] || index + 1;
    const idLabel = archived ? 'Saved run ' + number : computed ? 'Run ' + number : 'Table ' + (index + 1);
    const prefix = item.id.replace(/^gsea-/, '').slice(0, 8);
    const shortId = computed ? (shortIds.get(prefix) === 1 ? prefix : item.id) : '';
    const run = [idLabel, shortId].filter(Boolean).join(' · ');
    const {reference, comparison, field: contrastField, kind, atVisit} = savedContrast(item);
    const contrast = computed && reference && comparison
      ? [kind !== 'visit' && contrastField, comparison + ' − ' + reference, atVisit && 'Visit = ' + atVisit].filter(Boolean).join(' · ')
      : declared(item, 'contrast') || 'Contrast unreported';
    const population = comparisonValue(item, 'population');
    const fields = recordedFields(item);
    let arm = declared(item, 'arm');
    for (const [column, value] of [...fields].reverse()) {
      const suffix = ' · ' + column + ' · ' + value;
      if (arm.endsWith(suffix)) arm = arm.slice(0, -suffix.length);
    }
    const fieldNames = [...fields].map(([column, value]) => column + ' = ' + value);
    const scope = [population, arm, ...fieldNames].filter(Boolean).join(' · ');
    const collection = item.collectionLabel || item.scope?.collection || (!computed && item.label);
    const library = [collection || 'Collection unreported', item.collectionRelease,
      item.collectionSha256 && 'SHA-256 ' + item.collectionSha256.slice(0, 12)].filter(Boolean).join(' · ');
    const source = [run, contrast, scope, library, item.collectionSha256, item.path, item.id]
      .filter(Boolean).join(' · ');
    let heading = run;
    if (group === 'population') heading = population || 'Cell type unreported';
    if (group === 'arm') heading = arm || (kind === 'arm' ? contrast : 'Arm unreported');
    if (group === 'contrast') heading = contrast;
    if (group.startsWith('obs:')) heading = comparisonValue(item, group) || 'Value unreported';
    const details = [];
    if (group !== 'contrast' && heading !== contrast) details.push(contrast);
    else if (reference && comparison && computed) details.push(reference + ' → ' + comparison);
    if (group !== 'population' && population) details.push(population);
    if (group !== 'arm' && arm) details.push(arm);
    for (const [column, value] of fields) {
      if (group !== 'obs:' + column) details.push(column + ' = ' + value);
    }
    if (group === 'record') details.push(library);
    const context = details.join(' · ');
    return [item.id, { run, heading, context, contrast, scope, collection, source }];
  }));
  const counts = new Map();
  for (const item of selected) {
    const {heading} = labels.get(item.id);
    counts.set(heading, (counts.get(heading) || 0) + 1);
  }
  for (const item of selected) {
    const label = labels.get(item.id);
    if (counts.get(label.heading) > 1) label.heading += ' · ' + label.run;
  }
  return labels;
}

function choices(records, record, view, redraw, labels) {
  const controls = tag('div', 'ep-heat-controls');
  const group = tag('label', 'ep-group', 'Compare by');
  const sel = tag('select');
  sel.dataset.epControl = 'group';
  for (const [key, title] of comparisonAxes(records, record)) {
    const o = new Option(title, key);
    o.disabled = key !== 'record' && !comparisonValue(record, key) && !(key === 'arm' && record.mapping?.arm);
    sel.add(o);
  }
  sel.value = view.group;
  sel.onchange = () => {
    view.group = sel.value;
    view.ids = defaultColumns(records, record, view.group);
    redraw();
  };
  group.append(sel);
  const details = tag('details', 'ep-choose');
  details.open = view.open;
  details.ontoggle = () => {
    if (details.isConnected) view.open = details.open;
  };
  const target = view.mode === 'heatmap' ? 'heatmap columns' : 'plot panels';
  const summary = tag('summary', '', 'Choose ' + target + ' (' + view.ids.size + ' shown)');
  summary.dataset.epControl = 'choose';
  details.append(summary);
  const options = tag('div', 'ep-record-options');
  options.setAttribute('role', 'group');
  options.setAttribute('aria-label', view.mode === 'heatmap' ? 'Heatmap columns' : 'Plot panels');
  if (view.group === 'population') {
    const selectAll = action('Select all cell types', () => {
      view.ids = defaultColumns(records, record, 'population');
      view.open = true;
      redraw();
    }, 'select-cell-types');
    options.append(selectAll, action('Clear selection', () => { view.ids.clear(); view.open = true; redraw(); }, 'clear-panels'));
  }
  for (const item of records) {
    if (item.id !== record.id && view.group !== 'record' &&
        (!comparisonValue(item, view.group) || !sameContrast(record, item, view.group))) continue;
    const name = labels.get(item.id);
    const lbl = tag('label'), input = tag('input');
    input.type = 'checkbox';
    input.checked = view.ids.has(item.id);
    input.dataset.epControl = 'choose:' + item.id;
    input.onchange = () => {
      if (input.checked) {
        if (view.group === 'population') {
          const type = comparisonValue(item, 'population');
          for (const other of records)
            if (comparisonValue(other, 'population') === type) view.ids.delete(other.id);
        }
        view.ids.add(item.id);
      } else view.ids.delete(item.id);
      view.open = true;
      redraw();
    };
    const words = tag('span', 'ep-record-label');
    const provenance = name.heading.includes(name.run) ? '' : name.run;
    words.append(tag('strong', '', name.heading), tag('small', '', [name.context, provenance, name.collection].filter(Boolean).join(' · ')));
    lbl.title = name.source;
    lbl.append(input, words);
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
function scheduleLoadedPlot(view) {
  if (view.frame) return;
  view.frame = requestAnimationFrame(() => {
    view.frame = null;
    if (views.get(view.container) === view) view.redraw();
  });
}
function load(view, record, props) {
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
      scheduleLoadedPlot(view);
    });
  return null;
}
function comparisonRecords(container, props, view, redraw) {
  const { record } = props;
  const records = props.comparisonRecords || (props.records?.length ? props.records : [record]);
  const byId = new Map(records.map((r) => [r.id, r]));
  for (const key of view.ids) if (!byId.has(key) && key !== record.id) view.ids.delete(key);
  if (record.id !== view.heatRecord) {
    if (!view.ids.has(record.id)) {
      if (view.group !== 'record' && !comparisonValue(record, view.group)) view.group = 'record';
      view.ids = defaultColumns(records, record, view.group);
    }
    view.heatRecord = record.id;
  }
  const selected = records.filter(r => view.ids.has(r.id));
  const labels = comparisonLabels(records, view.group, selected);
  container.append(choices(records, record, view, redraw, labels));
  if (view.group === 'record' && selected.some(item => item.id !== record.id)) {
    const label = labels.get(record.id);
    container.append(tag('p', 'ep-caption', 'Gene-set membership compared with ' + label.run + '.'));
  }
  const selectedDirections = new Set([record, ...selected].map(item => {
    const {field, kind, reference, comparison, atVisit, design} = savedContrast(item);
    return JSON.stringify([field, kind, reference, comparison, atVisit, design, item.contrast?.method,
      Boolean(item.origin === 'computed' || item.atlasArchive)]);
  }));
  const mixedDirections = selectedDirections.size > 1;
  if (mixedDirections) container.querySelector('.ep-direction-key')?.remove();
  return { selected, labels, mixedDirections, records };
}

function panelDirection(item, metric) {
  const {reference, comparison} = savedContrast(item);
  const key = tag('small', 'ep-panel-direction');
  if (reference == null || comparison == null) key.textContent = 'Score direction unreported';
  else if (item.atlasArchive || item.origin === 'computed')
    key.textContent = comparison + ' − ' + reference + ' ranking · Positive ' + metric.toUpperCase() +
      ' toward the upper end · Negative toward the lower end. Rank metric · ' + (item.contrast?.method || 'Unreported');
  else key.textContent = 'Reference ' + reference + ' · Comparison ' + comparison;
  return key;
}

function comparisonHelp(container, props, view, records, selected) {
  if (!view.sideBySide || selected.length >= 2) return;
  const available = defaultColumns(records, props.record, view.group);
  if (available.size > 1 || (view.group === 'record' && records.length > 1)) return;
  let message = 'This selection has one saved result. Run another contrast to compare plotted scores.';
  let button = 'Set up another contrast';
  if (view.group === 'arm') {
    const field = props.record.mapping?.arm || 'arm';
    if (savedContrast(props.record).kind === 'arm') {
      message = 'This result compares two arms. Set up another arm contrast or choose a visit contrast within one arm.';
      button = 'Set up another GSEA contrast';
    } else {
      message = 'Arm panels require GSEA results calculated separately for each ' + field + ' value.';
      button = 'Set up arm-specific GSEA';
    }
  } else if (view.group === 'population') {
    message = 'Each cell-type panel requires a GSEA result calculated for that cell type and contrast.';
    button = 'Set up GSEA by cell type';
  }
  const note = tag('div', 'ep-comparison-help');
  note.append(tag('p', 'ep-caption', message));
  if (props.onSetUpContrast) note.append(action(button, () => props.onSetUpContrast(view.group), 'set-up-contrast'));
  container.append(note);
}
function heatmap(container, props, view, redraw, metric) {
  const { record, rows, selectedId, onSelect, onRecordSelect } = props;
  const { selected, labels, mixedDirections, records } = comparisonRecords(container, props, view, redraw);
  comparisonHelp(container, props, view, records, selected);
  if (!selected.length) {
    container.append(tag('p', 'ep-empty', 'Select a saved run to show its pathway scores.'));
    return;
  }
  const columns = selected.map((d) => {
    const other = d.id === record.id ? record : load(view, d, props, redraw);
    const incompatible = other && d.id !== record.id && view.group !== 'record' && !sameDefinitions(record, other);
    const info = labels.get(d.id);
    return {
      descriptor: d, data: other, info, incompatible,
      lookup: other && !incompatible ? matchIndex(other.rows) : null
    };
  });
  if (view.group !== 'record') columns.sort((a, b) => a.info.heading.localeCompare(b.info.heading));
  const sourceIndex = matchIndex(record.rows || rows);
  const matrix = rows.map((row) =>
    columns.map(c => c.data && match(row, record, c.data, c.lookup, sourceIndex, view.group === 'record'))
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
  // Repeat the pathway labels for each column block that fits the plot area.
  const capacity = Math.max(1, Math.floor(((view.container.clientWidth || 682) - 150) / 106));
  for (let start = 0; start < columns.length; start += capacity) {
    const batch = columns.slice(start, start + capacity);
    const wrapper = tag('div', 'ep-heat-scroll'),
      table = tag('table', 'ep-heat');
    table.dataset.epPlot = 'heatmap';
    const title = metric === 'nes' ? 'Normalized enrichment scores' : 'Enrichment scores';
    table.setAttribute('aria-label', title + ' by recorded contrast');
    const caption = table.createCaption();
    caption.className = 'sr';
    caption.textContent = title + ' across the selected result records';
    const group = document.createElement('colgroup');
    const nameCol = document.createElement('col');
    nameCol.style.width = Math.max(23, 75 / Math.sqrt(Math.max(1, batch.length))) + '%';
    group.append(nameCol);
    for (let i = 0; i < batch.length; i++) group.append(document.createElement('col'));
    table.append(group);
    const head = table.createTHead().insertRow();
    head.append(tag('th', 'ep-term', 'Gene set'));
    for (const column of batch) {
      const th = tag('th');
      th.scope = 'col';
      th.title = column.info.source;
      th.dataset.epRecord = column.descriptor.id;
      th.append(tag('span', 'ep-heat-heading', column.info.heading));
      if (column.info.context) th.append(tag('small', 'ep-panel-context', column.info.context));
      if (mixedDirections) th.append(panelDirection(column.descriptor, metric));
      head.append(th);
    }
    const body = table.createTBody();
    rows.forEach((row, i) => {
      const tr = body.insertRow(),
        name = termName(tag('th', 'ep-term'), row.label);
      name.scope = 'row';
      tr.append(name);
      if (row.id === selectedId) tr.className = 'is-selected';
      batch.forEach((c, j) => {
        const actual = matrix[i][start + j],
          cell = tr.insertCell();
        if (!actual) {
          paintScore(cell, null, max, metric);
          cell.setAttribute('aria-label', [row.label, c.info.contrast, c.info.scope, c.info.run, 'unavailable'].filter(Boolean).join(', '));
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
        const note = view.group === 'record' ? membershipNote(record, row, c.data, actual) : '';
        b.title = [row.label, c.info.contrast, c.info.scope, c.info.run, metric.toUpperCase() + ' ' + score(actual[metric]), note].filter(Boolean).join(' · ');
        b.setAttribute('aria-label', b.title);
        b.dataset.epTerm = actual.id;
        b.dataset.epRecord = c.descriptor.id;
        paintScore(b, actual, max, metric);
        if (note) b.append(tag('small', 'ep-membership', note));
        cell.append(b);
      });
    });
    wrapper.append(table);
    container.append(wrapper);
  }
  const failed = columns.filter((c) => view.errors.has(c.descriptor.id));
  if (failed.length)
    container.append(
      tag('p', 'ep-caption', 'Could not open ' + failed.map((c) => recordName(c.descriptor)).join(', ') + '.')
    );
  if (columns.some((c) => c.incompatible))
    container.append(tag('p', 'ep-caption', 'The gene set definitions differ between these runs.'));
  if (columns.some((c) => view.pending.has(c.descriptor.id) && !view.errors.has(c.descriptor.id)))
    container.append(tag('p', 'ep-caption', 'Reading selected records…'));
  const scaleNote = metric.toUpperCase() + ' values share a color scale centered at zero.';
  const direction = selected.every(item => item.atlasArchive || item.origin === 'computed')
    ? ' Positive scores indicate enrichment toward the upper end of each ranking. Negative scores indicate enrichment toward the lower end.' : '';
  const visitLabel = ['arm', 'population'].includes(view.group) || view.group.startsWith('obs:')
    ? labels.get(record.id).contrast + '. ' : '';
  container.append(tag('p', 'ep-caption', visitLabel + scaleNote + direction));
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
  const curveLabel = [props.panelLabel, row.label, 'Running enrichment score'].filter(Boolean).join(', ');
  wrap.setAttribute('aria-label', curveLabel);
  if (!props.panelLabel) {
    const title = tag('h3', '', row.label.replaceAll('_', ' '));
    title.title = row.label;
    wrap.append(title);
  }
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
  view.visibleCurves.add(key);
  if (!view.curves.has(key)) {
    const slot = { key, rank: view.restoredRanks?.get(key), status: 'loading' };
    view.curves.set(key, slot);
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
        if (view.curves.get(key) === slot) scheduleLoadedPlot(view);
      });
  }
  const slot = view.curves.get(key);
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
  const matched = hits?.length ?? row.matchedSize;
  const coverage = Number.isSafeInteger(matched)
    ? matched.toLocaleString() + ' of ' + n.toLocaleString() + ' genes'
    : 'Matched-gene count unavailable';
  // One path vertex for every ranked gene. The rug includes every reported hit.
  const plotWidth = view.container.clientWidth || 682;
  const width = Math.max(255, Math.min(880, view.sideBySide && !props.fullWidth && plotWidth > 640 ? plotWidth / 2 : plotWidth));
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
  if (view.sideBySide) {
    low = Math.min(-1, low);
    high = Math.max(1, high);
  }
  if (!low && !high) high = 1;
  const x = (rank) => left + ((right - left) * rank) / n;
  const y = (value) => base - ((base - top) * (value - low)) / (high - low);
  const svg = svgElement('svg', {
    viewBox: '0 0 ' + width + ' ' + bottom,
    role: 'img',
    'aria-label':
      curveLabel + ' across ' +
      n.toLocaleString() +
      ' ranked genes, ' +
      coverage + '. Peak ES ' +
      score(es) +
      ' at rank ' +
      peakRank.toLocaleString() +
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
  const memberRanks = hits == null ? null : new Set(hits);
  const leadingGenes = new Set(slot.data.leadingEdge || []);
  if (memberRanks) {
    const rug = Array.from(hits, hit => 'M' + x(hit + 1).toFixed(4) + ',131v9');
    svg.append(svgElement('path', { d: rug.join(' '), stroke: color, 'stroke-width': 1, 'data-ep-hits': hits.length }));
  }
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
    const status = memberRanks == null ? 'Rank membership unavailable'
      : memberRanks.has(i) ? (gene && leadingGenes.has(gene) ? 'Leading-edge member' : 'Gene-set member')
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
    tag('span', '', coverage)
  );
  wrap.append(summary, figure, cursor, readout);
  if (hasScores) {
    const unit = record.contrast?.unit;
    wrap.append(
      tag(
        'p',
        'ep-caption',
        (savedContrast(record).design === 'independent' ? 'Rank score · difference in mean expression between participant groups' :
          savedContrast(record).design === 'paired' ? 'Rank score · mean paired change in expression' : 'Recorded rank score') +
          (unit ? ' (' + unit + ')' : '') + '.'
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
function plotLayout(container, props, view, redraw) {
  const {record} = props;
  const records = props.comparisonRecords || props.records;
  const group = tag('div', 'ep-toolbar ep-layout');
  group.setAttribute('role', 'group');
  group.setAttribute('aria-label', 'Enrichment plot layout');
  const multiple = view.mode === 'heatmap' ? view.ids.size > 1 || view.sideBySide : view.sideBySide;
  for (const [many, name] of [[false, 'Single plot'], [true, 'Side by side']]) {
    const b = action(name, () => {
      view.sideBySide = many;
      if (!many || view.ids.size < 2) {
        view.ids = new Set([record.id]);
        view.group = 'record';
        if (many) {
          const axes = comparisonAxes(records, record).map(([key]) => key).filter(key => key !== 'record');
          const axis = axes.find(key => defaultColumns(records, record, key).size > 1)
            || axes.find(key => defaultColumns(records, record, key).size && comparisonValue(record, key));
          if (axis) {
            view.group = axis;
            view.ids = defaultColumns(records, record, axis);
          }
        }
      }
      view.heatRecord = record.id;
      redraw();
    }, many ? 'side-by-side' : 'single-plot');
    b.setAttribute('aria-pressed', String(Boolean(multiple) === many));
    group.append(b);
  }
  container.append(group);
}
function sideBySidePlots(container, props, view, redraw, metric) {
  const { selected, labels, mixedDirections, records } = comparisonRecords(container, props, view, redraw);
  comparisonHelp(container, props, view, records, selected);
  if (!selected.length) {
    container.append(tag('p', 'ep-empty', 'Select a saved run to show its pathway scores.'));
    return;
  }
  const activeTerm = props.record.rows.find(row => row.id === props.selectedId);
  if (view.mode === 'curve' && activeTerm) {
    const heading = tag('h3', 'ep-common-pathway', activeTerm.label.replaceAll('_', ' '));
    heading.title = activeTerm.label;
    container.append(heading);
  }
  const grid = tag('div', 'ep-side-panels');
  const sourceIndex = matchIndex(props.record.rows);
  const curve = view.mode === 'curve';
  const rowsToMatch = curve ? (activeTerm ? [activeTerm] : []) : props.rows;
  const panels = selected.map(desc => {
    const data = desc.id === props.record.id ? props.record : load(view, desc, props, redraw);
    const index = data ? matchIndex(data.rows) : null;
    const compareDefinitions = view.group === 'record';
    const aligned = data && (compareDefinitions || sameDefinitions(props.record, data))
      ? rowsToMatch.map(row => {
          const term = match(row, props.record, data, index, sourceIndex, compareDefinitions);
          if (!term) return {id: row.id, label: row.label, unmatched: true};
          const note = compareDefinitions ? membershipNote(props.record, row, data, term) : '';
          return note ? {...term, membershipNote: note} : term;
        }) : [];
    return { desc, data, aligned };
  });
  const displayedRows = panels.flatMap(panel => panel.aligned);
  const max = axisMax(displayedRows.map(row => row[metric]));
  const probability = view.mode === 'dots'
    ? sizeChannel(displayedRows, view, redraw, container)
    : view.mode === 'curve'
      ? null
      : barChannel(displayedRows, null, container);
  for (const {desc, data, aligned} of panels) {
    const panel = tag('section', 'ep-side-panel');
    panel.dataset.epPanel = desc.id;
    const info = labels.get(desc.id);
    const panelLabel = [info.heading, info.context].filter(Boolean).join(', ');
    panel.setAttribute('aria-label', panelLabel);
    const heading = tag(view.mode === 'curve' && activeTerm ? 'h4' : 'h3', 'ep-panel-name', info.heading);
    heading.title = info.source;
    panel.append(heading);
    if (info.context) panel.append(tag('p', 'ep-panel-context', info.context));
    if (mixedDirections) panel.append(panelDirection(desc, view.mode === 'curve' ? 'es' : metric));
    grid.append(panel);
    if (!data || !aligned.length) {
      panel.append(tag('p', 'ep-caption', view.errors.has(desc.id) ? 'Could not read this run.'
        : !data ? 'Reading this run…' : 'No comparable pathways.'));
      continue;
    }
    const term = aligned[rowsToMatch.findIndex(row => row.id === props.selectedId)];
    const panelProps = { ...props, panelLabel, fullWidth: panels.length % 2 === 1 && desc === selected.at(-1),
      record: data, rows: aligned, selectedId: term?.id,
      onRunPopulation: null, onSelect: id => props.onRecordSelect(desc.id, id) };
    if (view.mode !== 'curve') series(panel, panelProps, view, redraw, metric, max, probability);
    else if (term && !term.unmatched) {
      if (term.membershipNote) panel.append(tag('p', 'ep-membership', term.membershipNote));
      runningCurve(panel, panelProps, view, redraw);
    } else panel.append(tag('p', 'ep-caption', 'This pathway was not tested in this run.'));
  }
  container.append(grid);
}
export function getEnrichmentPlotState(container) {
  const view = views.get(container);
  if (!view?.props?.record) return null;
  const ranks = [];
  for (const [key, curve] of view.curves) {
    if (Number.isSafeInteger(curve.rank)) ranks.push([...JSON.parse(key), curve.rank]);
  }
  return {
    recordId: view.props.record.id,
    termId: view.props.selectedId,
    mode: view.mode,
    group: view.group,
    ids: [...view.ids],
    sideBySide: !!view.sideBySide,
    probability: view.probability,
    chooserOpen: view.open,
    ranks
  };
}
export function restoreEnrichmentPlotState(container, saved) {
  const view = views.get(container);
  if (!saved || !view?.props?.record || view.props.record.id !== saved.recordId ||
      view.props.selectedId !== saved.termId) return false;
  if (!['bars', 'dots', 'curve', 'heatmap'].includes(saved.mode)) return false;
  view.mode = saved.mode;
  preferredMode.set(container, saved.mode);
  const { record } = view.props;
  const records = view.props.comparisonRecords || view.props.records || [record];
  const available = new Set(records.map(r => r.id));
  const fields = new Set(records.flatMap(r => [...recordedFields(r).keys()].map(k => 'obs:' + k)));
  const validGroup = ['population', 'arm', 'contrast'].includes(saved.group) || fields.has(saved.group);
  view.group = validGroup && (comparisonValue(record, saved.group) || saved.group === 'arm' && record.mapping?.arm)
    ? saved.group : 'record';
  view.ids = new Set((Array.isArray(saved.ids) ? saved.ids : [record.id]).filter(id => available.has(id)));
  view.heatRecord = record.id;
  view.sideBySide = saved.sideBySide === true;
  view.open = saved.chooserOpen === true;
  view.probability = saved.probability === 'adjustedP' ? 'adjustedP' : 'fdr';
  view.restoredRanks = new Map();
  for (const entry of Array.isArray(saved.ranks) ? saved.ranks : []) {
    if (!Array.isArray(entry)) continue;
    const [id, term, rank] = entry;
    if (!available.has(id) || typeof term !== 'string' || !Number.isSafeInteger(rank) || rank < 1) continue;
    const key = JSON.stringify([id, term]);
    const curve = view.curves.get(key);
    if (curve) curve.rank = rank;
    else view.restoredRanks.set(key, rank);
  }
  view.redraw();
  return true;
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
      curves: new Map(),
      cache: new Map(),
      pending: new Set(),
      errors: new Map(),
      heatRecord: null,
      open: false,
      probability: 'fdr'
    };
    views.set(container, view);
    let lastWidth = container.clientWidth;
    view.resize = new ResizeObserver(() => {
      const width = container.clientWidth;
      if (width === lastWidth) return;
      lastWidth = width;
      if (width && (view.mode === 'curve' || view.mode === 'heatmap')) view.redraw?.();
    });
    view.resize.observe(container);
  }
  view.props = props;
  function redraw() {
    if (views.get(container) !== view) return;
    // Read current props after an async comparative record load. Its completion
    // cannot restore an older active pathway, page or source study.
    const focusedPanel = document.activeElement.closest('[data-ep-panel]')?.dataset.epPanel;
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
    view.visibleCurves = new Set();
    if (!keepPathway(root, current, view, redraw)) {
      const summary = enrichmentRunSummary(current.record);
      const facts = tag('div', 'ep-run-summary');
      facts.setAttribute('aria-label', 'Selected result table summary');
      if (view.sideBySide || view.mode === 'heatmap')
        facts.append(tag('span', '', 'Selected table · ' + (current.record.menuLabel || recordName(current.record))));
      facts.append(tag('strong', '', summary.discovery), tag('span', '',
        [summary.sets, summary.participants, summary.direction].join(' · ')));
      root.prepend(facts);
      plotContrast(root, view, current);
      plotLayout(root, current, view, redraw);
      if (!current.rows?.length) root.append(tag('p', 'ep-caption', 'No pathways on this page.'));
      else if (view.mode === 'heatmap') heatmap(root, current, view, redraw, metric);
      else if (view.sideBySide) sideBySidePlots(root, current, view, redraw, metric);
      else if (view.mode === 'curve') runningCurve(root, current, view, redraw);
      else series(root, current, view, redraw, metric);
      if (current.rows?.length)
        root.append(tag('p', 'ep-abbreviations',
          'NES, normalized enrichment score. ES, enrichment score. FDR, false discovery rate.'));
    }
    for (const key of view.curves.keys()) if (!view.visibleCurves.has(key)) view.curves.delete(key);
    if (view.restoredRanks) {
      for (const key of view.curves.keys()) view.restoredRanks.delete(key);
    }
    container.replaceChildren(root);
    if (focus)
      Array.from(root.querySelectorAll('[data-ep-control]'))
        .find((e) => e.dataset.epControl === focus && (!focusedPanel || e.closest('[data-ep-panel]')?.dataset.epPanel === focusedPanel))
        ?.focus({ preventScroll: true });
    const sw = root.querySelector('.ep-heat-scroll');
    if (sw) sw.scrollLeft = scroll;
  }
  view.redraw = redraw;
  redraw();
}
