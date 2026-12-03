import { inspectorPopulation, populationGroup } from './population-scope.js';
import { nounFor } from './display-text.js';
const number = new Intl.NumberFormat('en-US');
const units = {
  counts: 'log1p(CP10K)',
  log1p: 'stored log1p expression',
  log1p_tpm: 'log1p(TPM)',
  tpm: 'TPM',
  as_is: 'stored expression'
};
const integer = (n) => Number.isSafeInteger(n) && n >= 0;
const label = (v) => (typeof v === 'string' && v.trim() ? v.trim() : '');
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function keyed(tag, key, text, cls) {
  const node = el(tag, text, cls);
  node.dataset.overview = key;
  return node;
}
function link(href, text) {
  const a = el('a', text);
  a.href = href;
  a.target = '_blank';
  a.rel = 'noopener noreferrer';
  return a;
}
function addFact(dl, key, text, value) {
  if (value == null || value === '') return;
  const row = el('div'),
    dd = keyed('dd', key);
  dd.append(value instanceof Node ? value : document.createTextNode(String(value)));
  row.append(el('dt', text), dd);
  dl.append(row);
}
function section(title) {
  const s = el('section', null, 'so-section');
  s.append(el('h3', title));
  return s;
}
function factSection(title) {
  const parent = section(title),
    grid = el('dl', null, 'so-facts');
  parent.append(grid);
  return { parent, grid };
}
function statistic(grid, key, text, n) {
  if (!integer(n)) return;
  const item = el('div');
  item.append(keyed('strong', key, number.format(n)), el('span', text));
  grid.append(item);
}
function fileIdentity(meta, info) {
  const hero = el('div', null, 'so-identity');
  hero.append(keyed('h3', 'title', meta.title));
  if (label(info.fileName)) hero.append(keyed('div', 'fileName', info.fileName, 'so-filename'));
  if (label(info.title) && info.title !== meta.title) hero.append(keyed('p', 'recordedTitle', info.title));
  return hero;
}
function visitPanel(state, source, panel) {
  const study = state.study;
  const arm = study.arms.find((a) => a.id === (panel?.arm ?? state.arm)) || study.arms[0];
  const focus = inspectorPopulation(study, state.pop);
  const sl = section('Mapped visits');
  const scope = el('p', null, 'so-scope');
  scope.append('Study arm · ', keyed('b', 'arm', arm.label));
  if (panel && ['participants', 'fieldValues'].includes(panel.facetKind))
    scope.append('   /   ' + (panel.field || 'Participant') + ' · ', keyed('b', 'facet', panel.facetLabel));
  if (panel?.browseGroup && panel.mode !== 'single')
    scope.append('   /   ' + (panel.browseGroup.field || 'Participant') + ' · ', keyed('b', 'browseValue', panel.browseGroup.label));
  if (focus) scope.append('   /   Inspected cell type · ', keyed('b', 'population', focus.label));
  sl.append(scope);
  const rows = study.visits.map((visit) => {
    if (panel) {
      const capture = panel[visit.id];
      return {visit, total: capture.totalCells, visible: capture.visibleCells, focusCount: capture.cells, people: capture.totalParticipants};
    }
    const groups = study.groups.filter((g) => g.arm === arm.id && g.visit === visit.id);
    const first = groups[0],
      selected = populationGroup(study, arm.id, visit.id, state.pop);
    const total = first?.totalCells;
    const visible = state.visiblePopulations
      ? groups.reduce((sum, g) => sum + (state.visiblePopulations.has(g.population) ? g.cells : 0), 0)
      : total;
    return { visit, total, visible, focusCount: selected?.cells, people: first?.totalParticipants };
  });
  const max = Math.max(1, ...rows.map((r) => (integer(r.total) ? r.total : 0)));
  const cards = el('div', null, 'so-visits');
  for (const row of rows) {
    const card = el('article', null, 'so-visit');
    card.dataset.overviewVisit = row.visit.id;
    card.append(keyed('h4', 'visitName', row.visit.label));
    if (row.visit.id === (panel?.visit ?? state.visit)) {
      card.setAttribute('aria-current', 'true');
      card.append(el('span', 'Selected visit', 'so-active-visit'));
    }
    const count = el('div', null, 'so-visit-n');
    if (integer(row.total)) count.append(keyed('strong', 'totalCells', number.format(row.total)), ' cells');
    card.append(count);
    if (integer(row.total)) {
      const track = el('div', null, 'so-bar'),
        bar = el('i');
      track.setAttribute('aria-hidden', 'true');
      bar.style.width = (row.total / max) * 100 + '%';
      track.append(bar);
      card.append(track);
    }
    const facts = el('dl', null, 'so-visit-facts');
    if (integer(row.people)) addFact(facts, 'visitParticipants', 'Participants', number.format(row.people));
    if (focus && integer(row.focusCount))
      addFact(facts, 'populationCells', focus.label, number.format(row.focusCount));
    if (state.visiblePopulations && integer(row.visible))
      addFact(facts, 'visibleCells', 'Cells in visible types', number.format(row.visible));
    card.append(facts);
    cards.append(card);
  }
  sl.append(cards);
  if (source?.audit?.otherVisits || source?.audit?.missingVisit) {
    const terms = [];
    if (source.audit.otherVisits)
      terms.push(number.format(source.audit.otherVisits) + ' ' + nounFor(source.audit.otherVisits, 'cell') + ' at other visits');
    if (source.audit.missingVisit)
      terms.push(number.format(source.audit.missingVisit) + ' ' + nounFor(source.audit.missingVisit, 'cell') + ' without a visit label');
    sl.append(el('p', 'Outside the selected visits · ' + terms.join(' and ') + '.', 'so-note'));
  }
  return sl;
}
function references(meta, info, demo) {
  const { parent, grid } = factSection(demo ? 'Study source' : 'Source recorded in the H5AD');
  const accession = label(info.accession || (demo ? meta.accession : null));
  if (/^G(?:SE|SM|PL|DS)\d+$/i.test(accession))
    addFact(
      grid,
      'accession',
      'GEO accession',
      link('https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=' + encodeURIComponent(accession), accession)
    );
  else if (/^[A-Za-z][\w.-]*\d[\w.-]*$/.test(accession)) addFact(grid, 'accession', 'Accession', accession);
  const pub = info.publication || (demo ? { citation: meta.citation, doi: meta.doi } : null);
  addFact(grid, 'organism', 'Organism', label(info.organism));
  addFact(grid, 'trial', 'Trial', label(info.trial));
  addFact(grid, 'citation', 'Publication', label(pub?.citation));
  const doi = label(pub?.doi)
    .replace(/^https:\/\/(?:dx\.)?doi\.org\//i, '')
    .replace(/^doi:\s*/i, '');
  if (/^10\.\d{4,9}\/[A-Z0-9.!$&'()*+,;=_:/-]+$/i.test(doi))
    addFact(
      grid,
      'doi',
      'DOI',
      link('https://doi.org/' + doi.split('/').map(encodeURIComponent).join('/'), doi)
    );
  const pmid = String(pub?.pmid || '').trim();
  if (/^[1-9]\d{0,8}$/.test(pmid))
    addFact(grid, 'pmid', 'PubMed', link('https://pubmed.ncbi.nlm.nih.gov/' + pmid + '/', pmid));
  return grid.childElementCount ? parent : null;
}
function measurement(state, info, library, enrichment) {
  const study = state.study,
    meta = study.study,
    m = meta.mapping || {};
  const { parent, grid } = factSection('Coordinates and expression');
  addFact(
    grid,
    'embedding',
    'Map',
    label(m.embedding) || label(state.embeddingLabel) || label(meta.embeddingLabel)
  );
  const axis = state.axisLabels || study.map?.axisLabels;
  if (axis?.length) addFact(grid, 'axes', 'Axes', axis.join(' × '));
  addFact(grid, 'matrix', 'Expression matrix', label(m.layer));
  if (integer(info.selectedMatrixFeatures))
    addFact(
      grid,
      'selectedMatrixFeatures',
      'Features in matrix',
      number.format(info.selectedMatrixFeatures)
    );
  const unit = (m.layer && units[m.normalization]) || study.features.find((f) => f.kind === 'gene')?.unit;
  addFact(grid, 'unit', 'Expression unit', unit);
  if (m.layer) {
    const index = m.layer === 'raw/X' ? 'raw.var index' : 'var index';
    addFact(grid, 'geneSymbols', 'Gene identifiers', label(m.symbolColumn) || index);
  }
  const ranking = library?.ranking;
  if (ranking?.genes?.length && ['variance', 'mean'].includes(ranking.metric))
    addFact(
      grid,
      'geneRanking',
      'Gene browser',
      number.format(ranking.genes.length) +
        ' ranked by ' +
        (ranking.metric === 'variance' ? 'sample variance' : 'mean expression')
    );
  const pathways = library?.pathways;
  if (pathways?.length)
    addFact(
      grid,
      'geneSets',
      'Pathway library',
      number.format(pathways.length) +
        ' ' +
        nounFor(pathways.length, 'gene set') +
        (label(pathways[0]?.source) ? ' · ' + pathways[0].source : '')
    );
  for (const [origin, title] of [['stored', 'GSEA stored in file'], ['computed', 'GSEA run in atlas']]) {
    const records = enrichment.filter(record => record.origin === origin);
    if (!records.length) continue;
    const total = records.reduce((n, record) => n + (record.terms?.length ?? record.rows.length), 0);
    addFact(grid, origin + 'Gsea', title, number.format(total) + ' pathway ' + nounFor(total, 'result') + ' in ' +
      records.length + (records.length === 1 ? ' result table' : ' result tables'));
  }
  return grid.childElementCount ? parent : null;
}
function methods(study, library) {
  const meta = study.study;
  const hasPathways = library?.pathways?.length || study.features.some((f) => f.kind === 'pathway');
  const items = [
    ['Map coordinates', meta.embedding],
    ['Cell annotations', meta.annotation],
    ['Expression', meta.expression],
    ['Pathway scores', hasPathways ? meta.pathway : null],
    ['Study scope', meta.scope],
    [
      'Participant coverage',
      meta.audit?.missingParticipant
        ? number.format(meta.audit.missingParticipant) +
          (meta.audit.missingParticipant === 1
            ? ' mapped cell lacks a participant identifier and contributes to pooled summaries only.'
            : ' mapped cells lack a participant identifier and contribute to pooled summaries only.')
        : null
    ],
    ['Gene-set coverage', meta.warnings?.join(' ')]
  ].filter(([, v]) => label(v));
  if (!items.length) return null;
  const details = el('details', null, 'so-methods');
  details.append(el('summary', 'Processing details'));
  const list = el('dl', null, 'so-facts');
  for (const [heading, body] of items) {
    const row = el('div');
    row.append(el('dt', heading), el('dd', body));
    list.append(row);
  }
  details.append(list);
  return details;
}
export function renderStudyOverview(container, state, library = null, panel = null, enrichment = []) {
  if (!container) return;
  container.replaceChildren();
  if (!state?.study) return;
  const study = state.study,
    meta = study.study,
    info = meta.overview || {};
  const fragment = document.createDocumentFragment(),
    stats = el('div', null, 'so-stats');
  fragment.append(fileIdentity(meta, info));
  if (integer(info.fileCells)) statistic(stats, 'fileCells', 'Cells in file', info.fileCells);
  if (integer(info.fileFeatures)) statistic(stats, 'fileFeatures', 'Features in file', info.fileFeatures);
  statistic(stats, 'cells', 'Mapped cells', meta.cells);
  statistic(stats, 'participants', 'Mapped participants', meta.participants);
  if (study.populations.length) statistic(stats, 'populations', 'Cell types', study.populations.length);
  if (study.arms.length > 1) statistic(stats, 'arms', 'Study arms', study.arms.length - 1);
  fragment.append(stats);
  if (study.map) fragment.append(visitPanel(state, meta, panel));
  const ref = references(meta, info, state.demo);
  if (ref) fragment.append(ref);
  const measurementSection = measurement(state, info, library, enrichment);
  if (measurementSection) fragment.append(measurementSection);
  const m = meta.mapping;
  if (m) {
    const { parent, grid } = factSection('Observation fields');
    for (const [key, title, value] of [
      ['visitField', 'Visit', m.visit],
      ['populationField', 'Cell type', m.population],
      ['participantField', 'Participant', m.participant],
      ['armField', 'Study arm', m.arm]
    ])
      addFact(grid, key, title, label(value));
    if (grid.childElementCount) fragment.append(parent);
  }
  const details = methods(study, library);
  if (details) fragment.append(details);
  container.replaceChildren(fragment);
}
