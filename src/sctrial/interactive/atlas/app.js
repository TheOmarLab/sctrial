import { ALL_CELL_TYPES, formatCellPercent, inspectorPopulation } from './population-scope.js';
import { nounFor } from './display-text.js';
import { announce } from './activity.js';
import { setupImporter } from './importer.js';
import { createGseaView } from './gsea-view.js';
import { createFeatureBrowser } from './feature-library.js';
import { createParticipantWorkspace } from './participant-workspace.js';
import { createScene } from './scene.js';
import { displayCellMeasurement } from './cell-measurement.js';
import { populationLegend, setLegendContent } from './map-legend.js';
import { createMapViews, focusMapFrom } from './map-view.js';
import { renderPanelEvidence } from './panel-evidence.js';
import { createContrastSlider } from './contrast-slider.js';
import { createSelectedFeatures } from './selected-features.js';
import { savedContrast } from './result-contrast.js';
import { createPathwayResults } from './pathway-results.js';
import { setEnrichmentPlotType, getEnrichmentPlotState, restoreEnrichmentPlotState } from './enrichment-plots.js';
import { createSessionStore } from './session-store.js';
import { createViewCheckpoint } from './session-view.js';
import { viewSummary, resetViewSummary } from './view-scope.js';
import { renderStudyOverview } from './study-overview.js';
import { defaultStudyTitle } from './study-title.js';
import { renderEvidence, selectEvidenceGene } from './evidence.js';
import { createPathwayScene } from './pathway-scene.js';

const icons = {
  participants: '<circle cx="9" cy="8" r="3"/><path d="M3 20v-2a6 6 0 0 1 12 0v2M16 5a3 3 0 0 1 0 6m1 3a5 5 0 0 1 4 5"/>',
  settings:
    '<path d="M3 6h9m4 0h5M3 12h3m4 0h11M3 18h11m4 0h3"/><circle cx="14" cy="6" r="2"/><circle cx="8" cy="12" r="2"/><circle cx="16" cy="18" r="2"/>',
  lens: '<circle cx="10" cy="10" r="6.5"/><path d="m15 15 6 6M7 10h6m-3-3v6"/>',
  locate:
    '<circle cx="12" cy="12" r="6.5"/><circle cx="12" cy="12" r="1.5"/><path d="M12 1v4m0 14v4M1 12h4m14 0h4"/>',
  book: '<path d="M3 4.5h5a6 6 0 0 1 4 1.6 6 6 0 0 1 4-1.6h5v14h-5a6 6 0 0 0-4 1.5 6 6 0 0 0-4-1.5H3zM12 6v14"/>',
  upRight: '<path d="M6 18 18 6M7 6h11v11"/>',
  dots: '<circle cx="8" cy="6" r="2.2"/><circle cx="17" cy="10" r="2.2"/><circle cx="9" cy="17" r="3"/><path d="m3 11 1 1m14 6 1 1"/>',
  wave: '<path d="M2 13h4l3-8 4 14 3-9 2 3h4"/>',
  molecule:
    '<circle cx="5" cy="13" r="2.5"/><circle cx="13" cy="5" r="2.5"/><circle cx="19" cy="17" r="2.5"/><path d="m7 11 4-4m3 0 4 7M8 14l8 2"/>',
  branch:
    '<circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="6" r="2"/><path d="M6 7v10m0-4c7 0 12 0 12-5"/>',
  chevron: '<path d="m6 9 6 6 6-6"/>',
  plus: '<path d="M12 4v16M4 12h16"/>',
  minus: '<path d="M4 12h16"/>',
  fit: '<path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/><circle cx="12" cy="12" r="2"/>',
  expand: '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5M3 3l6 6m12-6-6 6M3 21l6-6m12 6-6-6"/>',
  compress: '<path d="M3 9h6V3m6 0v6h6M9 21v-6H3m18 0h-6v6"/>',
  layers: '<path d="m2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  target:
    '<circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="1.5"/><path d="M12 2v4m0 12v4M2 12h4m12 0h4"/>',
  list: '<path d="M9 6h12M9 12h12M9 18h12M3 6h1M3 12h1M3 18h1"/>',
  close: '<path d="m5 5 14 14M19 5 5 19"/>',
  folder: '<path d="M3 7V5h6l3 3h8v3M2 10h20l-3 9H4z"/>'
};
const $ = (id) => document.getElementById(id);
function icon(name) {
  return '<svg aria-hidden="true" viewBox="0 0 24 24">' + (icons[name] || '') + '</svg>';
}
for (const el of document.querySelectorAll('[data-icon]')) el.innerHTML = icon(el.dataset.icon);

const colors = {
  cd8_t: '#69e0bd',
  cd4_t: '#8bafff',
  b_cell: '#f6bd78',
  t_unresolved: '#aac8bc',
  myeloid: '#d785bc',
  plasma: '#f19073',
  treg: '#be95f5',
  nk: '#79dbe8',
  unassigned: '#8a9aa7',
  ilc: '#e7dd79',
  dendritic: '#df99f0',
  mast: '#c9d596'
};
const format = new Intl.NumberFormat('en-US');
const projectionNames = {
  UMAP: 'Uniform manifold approximation and projection',
  TSNE: 't-distributed stochastic neighbor embedding',
  PCA: 'Principal component analysis'
};
const motion = matchMedia('(prefers-reduced-motion: reduce)');
let state = null;
let scene = null;
let mapViews;
let visibleCells;
let activePanel = null;
let syncingMaps = false;
let pathwayScene = null;
let slider;
let resultBrowser;
let explorerScope = null;
let pendingFeature = null;
let detailKey = '';
let expanded = false;
let importer;
let studyLibrary = null;
const participants = createParticipantWorkspace({
  state: () => state, library: () => studyLibrary, openStudy: () => importer.open(),
  openCSV: openParticipantCSV, remapStudy: () => importer.open({remap:true}),
  changed: () => checkpoint.schedule()
});
let featureBrowser;
let gseaView;
let analysis;
let pendingExport;
const lazySignals = new Map();
let mountVersion = 0;
let zoom = 1;
const sessionStore = createSessionStore();
let savedLibrary = null;
const savingLibraries = new Set();
let pendingRunWrites = 0;
const checkpoint = createViewCheckpoint(sessionStore, () => studyLibrary === savedLibrary ? studyLibrary : null,
  captureView, reportSessionError);

function sessionStatus(message, phase, library = savedLibrary) {
  $('sessionStorageTools').hidden = false;
  $('sessionSaveStatus').textContent = message;
  $('sessionSaveStatus').dataset.sessionState = phase;
  $('forgetSession').disabled = !library?.sessionId;
}
function reportSessionError(message, library = savedLibrary) {
  if (library && (library !== savedLibrary || library.cleared)) return;
  const text = (message || 'Browser storage is unavailable.') +
    (library?.participantCSV ? ' Keep the source CSV and export participant results from the Participants tab.' :
      library?.participantsOnly ? ' Keep the source H5AD and export participant results from the Participants tab.' :
      library?.resultsOnly ? ' Keep the original H5AD to reopen these results.' :
      ' Use Download updated H5AD to keep completed runs.');
  $('sessionNotice').hidden = false;
  $('sessionNotice').textContent = text;
  sessionStatus(text, 'error');
}
window.addEventListener('beforeunload', event => {
  if (!savingLibraries.size && !pendingRunWrites && !gseaView?.running()) return;
  event.preventDefault();
  event.returnValue = '';
});
function captureView() {
  if (!state || state.demo || !studyLibrary) return null;
  if (studyLibrary.participantsOnly) return { participants:participants.snapshot() };
  const plot = state.layer === 'pathway' && resultBrowser.plotting();
  return {
    layer: state.layer, mapHighlight: state.mapHighlight, participants: participants.snapshot(), arm: state.arm, armExplicit: state.armExplicit, visit: state.visit, pop: state.pop,
    gene: state.gene, pathway: state.pathway, member: state.member, projection: state.projection,
    pathwayEntry: state.pathwayEntry, lens: state.compare, features: state.selectedFeatures?.savedSelections() || [],
    map: mapViews.snapshot(), browse: slider.snapshot(), profile: pathwayScene.snapshot(),
    camera: scene.snapshot?.(),
    result: plot ? { record: resultBrowser.active().id, term: resultBrowser.selectedTerm(), page: resultBrowser.currentPage(),
      plot: getEnrichmentPlotState($('resultBars')) } : null
  };
}
async function applySavedView(view) {
  if (!state || !studyLibrary) return;
  if (studyLibrary.participantsOnly) {
    participants.restore({...view?.participants, open:true});
    return;
  }
  if (!view) return;
  const library = studyLibrary, version = mountVersion;
  const current = () => version === mountVersion && library === studyLibrary;
  const selections = state.selectedFeatures;
  for (const feature of view.features || []) selections?.remember(feature);
  const pop = view.pop === ALL_CELL_TYPES || state.study.populations.some(p => p.id === view.pop) ? view.pop : state.pop;
  const visit = state.study.visits.some(v => v.id === view.visit) ? view.visit : state.visit;
  change({ pop, mapHighlight: view.mapHighlight === pop ? pop : null, arm: state.study.arms.some(a => a.id === view.arm) ? view.arm : state.arm, visit,
    armExplicit: view.armExplicit ?? true, progress: visit === 'post' ? 1 : 0, compare: Boolean(view.lens) });
  for (const kind of ['gene', 'pathway']) {
    const id = view[kind];
    if (id && selections?.resolve(kind, id)) {
      if (!state.study.features.some(f => f.id === id && f.kind === kind)) await measureSelection(kind, id);
      else state = { ...state, [kind]: id };
      if (!current()) return;
    }
  }
  const layer = ['composition','expression','pathway'].includes(view.layer) ? view.layer : 'composition';
  change({ layer, pathwayEntry: view.pathwayEntry ?? (view.pathway && !view.result ? 'expression' : state.pathwayEntry),
    projection: view.projection === 'map' ? 'map' : 'members', member: view.member ?? state.member });
  if (view.map) await mapViews.restore(view.map);
  if (!current()) return;
  if (view.browse) slider.restore(view.browse);
  if (view.profile) await pathwayScene.restore(view.profile);
  if (!current()) return;
  if (view.camera) scene.restore?.(view.camera);
  if (layer === 'pathway' && view.result && resultBrowser.choices().some(r => r.id === view.result.record)) {
    await resultBrowser.choose(view.result.record, view.result.term, view.result.page);
    if (current() && view.result.plot) restoreEnrichmentPlotState($('resultBars'), view.result.plot);
  }
  if (current() && view.participants) participants.restore(view.participants);
}
async function rememberRun(record) {
  const library = studyLibrary;
  resultBrowser.add(record);
  if (!library) return;
  // A fast first run can finish while the original H5AD is still being saved.
  if (library.storageReady) await library.storageReady;
  if (!library.sessionId) return;
  pendingRunWrites++;
  try {
    await sessionStore.saveRun(library.sessionId, record);
  } catch (error) {
    reportSessionError(error.message, library);
  } finally {
    pendingRunWrites--;
  }
}
async function sessionReady(library) {
  if (library !== savedLibrary || library.cleared) { savingLibraries.delete(library); return; }
  await sessionStore.activate(library.sessionId, window.SCTRIAL_LOCAL, () => library === savedLibrary && !library.cleared);
  savingLibraries.delete(library);
  if (library !== savedLibrary || library.cleared) return;
  if (location.hash === '#open') {
    const url = new URL(location.href);
    url.hash = '';
    history.replaceState(history.state, '', url.href);
  }
  if (library.resultsOnly) {
    $('resumeStoredResults').hidden = false;
  }
  const savedMessage = library.resultsOnly ? 'This browser can restore the stored GSEA results after refresh.' :
    library.participantsOnly ? 'This browser can restore the participant study after refresh.' :
    'This browser can restore the study and its completed GSEA runs after refresh.';
  sessionStatus(savedMessage + (library.fromLauncher
    ? ' To resume after restarting Python, launch the same H5AD with --port ' + location.port + ' in this browser profile.'
    : ''), 'saved', library);
  $('sessionNotice').hidden = true;
  checkpoint.schedule();
}
function mountResultsStudy(library) {
  if (library !== studyLibrary) {
    replaceStudy(library);
    mountVersion++;
    state = null;
    mapViews.reset();
    scene.setState(null);
    pathwayScene.suspend();
    document.body.classList.add('results-only-study');
    $('resumeStoredResults').hidden = false;
    $('mapFields').hidden = true;
    $('studyStats').hidden = $('resultStats').hidden = true;
    $('visitBadge').textContent = '';
    $('busy').textContent = '';
    $('exampleTag').hidden = true;
    $('sourceLabel').textContent = 'H5AD study';
    const title = defaultStudyTitle(library.filename);
    $('atlasTitle').textContent = title;
    document.title = 'sctrial · ' + title;
    $('studySubtitle').textContent = 'Stored GSEA results';
    $('openNotes').disabled = false;
    $('instrument').setAttribute('aria-busy', 'false');
  }
}
async function clearSaved(id, name) {
  if (!window.confirm('Clear the saved study for ' + name + ' (ID ' + id.slice(0, 8) +
      ') and all its saved GSEA runs from this browser?')) return false;
  await sessionStore.clear(id);
  return true;
}
function sessionCleared(id) {
  const library = savedLibrary;
  if (library?.sessionId !== id) return;
  library.sessionId = null;
  library.cleared = true;
  savingLibraries.delete(library);
  checkpoint.clear();
  $('resumeStoredResults').hidden = !library.openResults;
  const message = 'Saved study cleared from this device. Reopen its ' + (library.participantCSV ? 'CSV' : 'H5AD') + ' to save a new study.';
  $('sessionNotice').textContent = message;
  $('sessionNotice').hidden = false;
  sessionStatus(message, 'cleared', library);
}
async function resumeSaved(id, current = () => true) {
  const saved = await sessionStore.getStudy(id);
  if (!current()) return;
  if (!saved) throw Error('This saved study has been cleared.');
  checkpoint.flush();
  checkpoint.suspend(true);
  try {
    if (!await importer.restore(saved, true)) throw Error('Open this study with its original local launcher.');
    announce('study-reopened');
    if (!savedLibrary?.resultsOnly) await applySavedView(checkpoint.read(saved));
  } finally {
    checkpoint.suspend(false);
    checkpoint.schedule();
  }
}

function currentMapPanel() {
  return state && (state.faceted || mapViews?.usesSingleScene) ? activePanel : null;
}
function refreshStudyOverview() {
  const panel = currentMapPanel();
  renderStudyOverview($('studyOverviewContent'), state, studyLibrary, panel, resultBrowser?.choices() || []);
}

function tooltip(hit) {
  const el = $('cellTip');
  if (!hit || !state) {
    el.hidden = true;
    return;
  }
  const name = document.createElement('strong');
  name.textContent = hit.label;
  const details = document.createElement('div');
  if (hit.visit && state.compare) {
    const visit = state.study.visits.find((v) => v.id === hit.visit);
    if (visit) name.append(document.createTextNode(' · ' + visit.label));
  }
  if (hit.feature) {
    const feature = state.study.features.find((f) => f.id === hit.feature);
    displayCellMeasurement(details, state, feature, hit.row);
  } else if (hit.umap) {
    details.textContent = state.axisLabels.map((name, i) => name + ' ' + hit.umap[i].toFixed(2)).join(' · ');
  } else details.textContent = 'Select to inspect population';
  el.replaceChildren(name, details);
  el.hidden = false;
  const field = $('field');
  el.style.left = Math.max(5, Math.min(hit.x + 13, field.clientWidth - el.offsetWidth - 6)) + 'px';
  el.style.top = Math.max(5, Math.min(hit.y + 13, field.clientHeight - el.offsetHeight - 6)) + 'px';
}
function locationText() {
  const d = state.study;
  return d.visits.find((v) => v.id === state.visit).label;
}
function highlightPopulation(id) {
  if (!id && !state?.mapHighlight) return;
  update({ pop: id || ALL_CELL_TYPES, mapHighlight: id || null });
  $('announcer').textContent = id
    ? inspectorPopulation(state.study, id).label + ' highlighted. Click empty map space to clear.'
    : 'Cell-type highlighting cleared.';
}
function drawLegend() {
  const legend = $('fieldLegend');
  $('coordinateReadout').textContent = state.axisLabels.join(' × ') + ' / ' + zoom.toFixed(1) + '×';
  if (state.layer === 'composition') {
    const populations = state.study.populations.filter(p => !state.visiblePopulations || state.visiblePopulations.has(p.id));
    populationLegend(legend, populations, 4, state.mapHighlight, highlightPopulation);
    return;
  }
  const id = state.layer === 'expression' ? state.gene : state.pathway;
  const f = state.study.features.find(item => item.id === id);
  if (!f) { delete legend.dataset.key; legend.replaceChildren(); return; }
  const displayed = state.visiblePopulations;
  const population = inspectorPopulation(state.study, state.pop).label;
  const title = f.label + ' · ' + (!state.mapHighlight && displayed?.size > 1 ? displayed.size + ' visible cell types' : population);
  const key = JSON.stringify([title, f.domain, f.unit]);
  if (legend.dataset.key === key) return;
  legend.dataset.key = key;
  const name = document.createElement('strong');
  name.textContent = title;
  const range = document.createElement('span');
  range.className = 'mv-range';
  range.append(String(Number(f.domain[0].toPrecision(3))), document.createElement('i'), String(Number(f.domain[1].toPrecision(3))));
  const unit = document.createElement('span');
  unit.textContent = f.unit;
  setLegendContent(legend, [name, range, unit]);
}
function paintResultInspector() {
  if (!explorerScope || state?.layer !== 'pathway') {
    $('inspectorTitle').textContent = 'Population inspector';
    return;
  }
  const {analysisScope, populationLabel, record, pendingOrMissing} = explorerScope;
  const overall = analysisScope === 'overall';
  const pop = !overall && state.study.populations.find(item => item.label === populationLabel);
  $('inspectorTitle').textContent = 'GSEA population';
  $('popName').textContent = overall ? 'Overall' : populationLabel || 'Unspecified population';
  $('popSwatch').style.background = pop?.color || 'var(--mint)';
  $('fly').hidden = true;
  const details = [];
  if (pendingOrMissing) {
    details.push('No result displayed for this selection');
  } else if (record) {
    const spec = savedContrast(record);
    const c = record.contrast || {};
    if (Number.isInteger(c.participants)) {
      const paired = spec.design === 'paired';
      details.push(format.format(c.participants) + (paired ? ' paired ' : ' ') + nounFor(c.participants, 'participant'));
      if (!paired && c.participantCounts) details.push(
        spec.reference + ' ' + format.format(c.participantCounts.reference),
        spec.comparison + ' ' + format.format(c.participantCounts.comparison));
      if (Number.isInteger(c.cells)) details.push(format.format(c.cells) +
        (paired ? ' cells in complete pairs' : ' analyzed cells'));
    }
    details.push(spec.label);
  }
  $('popMeta').textContent = details.filter(Boolean).join(' · ');
}
function setExplorerScope(scope) {
  explorerScope = scope;
  detailKey = '';
  if (scope?.analysisScope === 'cellType' && state) {
    const pop = state.study.populations.find(item => item.label === scope.populationLabel);
    if (pop && state.pop !== pop.id) state = { ...state, pop: pop.id };
  }
  paintResultInspector();
}
function updatePopList() {
  const list = $('popList');
  const panel = currentMapPanel();
  const scope = panel?.[panel.visit];
  const groups = state.study.groups.filter(
    (g) =>
      g.arm === (panel?.arm ?? state.arm) &&
      g.visit === (panel?.visit ?? state.visit) &&
      (!state.visiblePopulations || state.visiblePopulations.has(g.population))
  );
  if (scope) {
    const counts = new Map(state.study.populations.map((p, i) => [p.id, scope.populationCounts[i]]));
    groups.forEach((g, i) => {
      groups[i] = { ...g, fraction: scope.totalCells ? counts.get(g.population) / scope.totalCells : null };
    });
  }
  const max = groups.reduce((m, g) => Math.max(m, g.fraction ?? 0), 1e-6);
  const rows = groups
    .slice()
    .sort((a, b) => b.fraction - a.fraction)
    .map((group) => {
      const pop = state.study.populations.find((p) => p.id === group.population);
      const row = document.createElement('button');
      row.type = 'button';
      row.setAttribute('aria-pressed', String(explorerScope
        ? explorerScope.analysisScope === 'cellType' && pop.label === explorerScope.populationLabel
        : pop.id === state.pop));
      row.style.setProperty('--pop-color', pop.color);
      const dot = document.createElement('i');
      dot.className = 'swatch';
      const name = document.createElement('span');
      name.textContent = pop.label === 'All cell types' ? pop.label + ' (annotated population)' : pop.label;
      const bar = document.createElement('span');
      bar.className = 'fraction-bar';
      const fill = document.createElement('i');
      fill.style.width = (100 * (group.fraction ?? 0)) / max + '%';
      bar.append(fill);
      const val = document.createElement('span');
      val.className = 'fraction';
      val.textContent = formatCellPercent(group.fraction);
      row.append(dot, name, bar, val);
      row.addEventListener('click', () => {
        $('populationDialog').close();
        if (explorerScope) update({pop:pop.id});
        else highlightPopulation(pop.id);
      });
      return row;
    });
  if (!explorerScope) {
    const group = inspectorPopulation(state.study, ALL_CELL_TYPES);
    const row = document.createElement('button');
    row.type = 'button';
    row.setAttribute('aria-pressed', String(state.pop === ALL_CELL_TYPES));
    row.style.setProperty('--pop-color', group.color);
    const dot = document.createElement('i');
    dot.className = 'swatch';
    const name = document.createElement('span');
    name.textContent = group.label;
    row.append(dot, name);
    row.onclick = () => {
      $('populationDialog').close();
      if (state.visiblePopulations) mapViews.showAllPopulations();
      update({ pop: ALL_CELL_TYPES, mapHighlight: null });
    };
    rows.unshift(row);
  }
  list.replaceChildren(...rows);
}
function updateDetail() {
  const panel = currentMapPanel();
  const emptyGrid = state.faceted && !panel;
  const scope = viewSummary(state, panel);
  if (emptyGrid)
    Object.assign(scope, { visibleCells: 0, visibleParticipants: null, cells: 0, totalParticipants: null });
  const pop = inspectorPopulation(state.study, state.pop);
  visibleCells = scope.visibleCells;
  $('cohortCells').textContent = format.format(visibleCells);
  // Each header count names its scope and the study total it is a part of.
  const studyCells = state.study.study.cells ?? state.study.map?.rows;
  const studyPeople = state.study.study.participants;
  const inStudy = (total) => (Number.isFinite(total) ? '\nof ' + format.format(total) + ' in study' : '');
  $('cohortCellsLabel').textContent =
    scope.subtitle +
    ' ' +
    nounFor(visibleCells, 'cell') +
    (state.faceted ? ' in selected panel' : state.visiblePopulations ? ' in selection' : '') +
    inStudy(studyCells);
  $('cohortPeople').textContent = Number.isFinite(scope.visibleParticipants)
    ? format.format(scope.visibleParticipants)
    : '';
  $('cohortPeopleLabel').textContent =
    (scope.visibleParticipants === 1 ? 'participant' : 'participants') +
    (state.faceted
      ? ' in selected panel'
      : (state.visiblePopulations ? ' in selection' : '') + ' at ' + scope.subtitle) +
    inStudy(studyPeople);
  $('participantStat').hidden = !Number.isFinite(scope.visibleParticipants);
  $('cohortVisits').textContent = scope.subtitle;
  $('viewScope').textContent =
    (emptyGrid ? 'No matching panels · ' : panel && state.faceted ? 'Selected panel · ' : '') + scope.label;
  $('popName').textContent = pop.label;
  $('mapSelection').hidden = state.layer !== 'composition' || state.faceted;
  if (!$('mapSelection').hidden) {
    const fraction = Number.isFinite(scope.fraction) ? formatCellPercent(scope.fraction) : 'No fraction available';
    $('mapSelectionValue').textContent = pop.label + ' · ' + (state.pop === ALL_CELL_TYPES
      ? format.format(scope.cells) + ' ' + nounFor(scope.cells, 'cell') : fraction);
    $('mapSelectionScope').textContent = scope.label + ' · ' + scope.subtitle;
  }
  $('popSwatch').style.setProperty('--pop-color', pop.color);
  $('popMeta').textContent =
    format.format(scope.cells) +
    (scope.cells === 1 ? ' cell' : ' cells') +
    (Number.isFinite(scope.totalParticipants)
      ? '  ·  ' + scope.participants + ' of ' + scope.totalParticipants + (scope.totalParticipants === 1 ? ' participant' : ' participants')
      : '') +
    '  ·  ' +
    scope.label +
    ' · ' +
    scope.subtitle;
  for (const btn of document.querySelectorAll('[data-layer]'))
    btn.setAttribute('aria-pressed', String(!participants.visible() && state.layer === btn.dataset.layer));
  $('arm').value = state.arm;
  const quick = $('quickFeature');
  const libraryButton = $('browseFeatures');
  const catalog =
    state.layer === 'expression'
      ? studyLibrary?.genes?.length
        ? studyLibrary.genes
        : studyLibrary?.allGenes
      : studyLibrary?.pathways;
  const available = state.layer === 'pathway' ? state.selectedFeatures?.pathwayCount() : catalog?.length;
  libraryButton.hidden = state.layer === 'composition' || !available;
  if (!libraryButton.hidden)
    libraryButton.textContent =
      'Browse ' +
      format.format(available) +
      ' ' +
      (state.layer === 'expression'
        ? nounFor(available, studyLibrary?.genes?.length ? 'ranked gene' : 'measured gene')
        : resultBrowser.choices().length
          ? nounFor(available, 'pathway entry', 'pathway entries')
          : nounFor(available, 'gene set'));
  $('quickFeatureWrap').hidden = state.layer === 'composition' || !available;
  if (state.layer !== 'composition') {
    const kind = state.layer === 'expression' ? 'gene' : 'pathway';
    const options = state.study.features.filter((f) => f.kind === kind);
    if (state.selectedFeatures) {
      state.selectedFeatures.bind(quick, kind, state[kind], (key, id) => update({ [key]: id }));
    } else {
      quick.replaceChildren(...options.map((f) => new Option(f.label, f.id)));
      quick.value = state[kind] || '';
    }
  }
  const isPathway = state.layer === 'pathway';
  const archiveEntry = isPathway && state.pathwayEntry === 'saved' && resultBrowser.choices().length > 0 &&
    !resultBrowser.active();
  document.body.classList.toggle('pathway-archive-entry', archiveEntry);
  $('archiveActions').hidden = !archiveEntry;
  $('savedContrastHeading').hidden = !archiveEntry;
  if (archiveEntry) $('quickFeatureWrap').hidden = true;
  const hasExpression = Boolean(state.study.study.mapping?.layer);
  $('archiveExpression').hidden = !hasExpression;
  $('archiveNewAnalysis').hidden = !hasExpression;
  $('archiveOpenStudy').hidden = hasExpression;
  $('openGsea').hidden = !isPathway || !hasExpression;
  $('h5adExport').hidden = !isPathway || !studyLibrary?.exportH5ad || !resultBrowser.choices().length;
  const waitingForSet = isPathway && !state.pathway;
  const waitingForGene = state.layer === 'expression' && !state.gene;
  const needsFeature = (waitingForSet || waitingForGene) && !archiveEntry;
  $('firstGeneWrap').hidden = !waitingForGene || !studyLibrary?.genes?.length;
  if (!$('firstGeneWrap').hidden) {
    const first = $('firstGene');
    state.selectedFeatures.bind(first, 'gene', null, (key, id) => update({ [key]: id }));
    if (first.options[0]?.value !== '') first.prepend(new Option('Select a ranked gene', ''));
    first.value = '';
  }
  $('pathwayEmpty').hidden = !needsFeature;
  document.body.classList.toggle('waiting-for-pathway', needsFeature);
  if (needsFeature) {
    if (expanded) setExpanded(false);
    $('featurePromptTitle').textContent = isPathway ? 'Explore pathways' : 'Gene expression';
    const button = $('chooseFeatureSource');
    button.hidden = !state.demo && (isPathway || !$('firstGeneWrap').hidden);
    if (state.demo || !state.study.study.mapping?.layer) {
      $('pathwayPrompt').textContent = state.demo
        ? 'This example contains cell positions and population counts. Gene expression and pathway analysis require an expression matrix.'
        : 'This study contains cell coordinates and annotations. Open an H5AD with an expression matrix to plot molecular measurements.';
      button.hidden = false;
      button.textContent = 'Open a study with expression';
    } else if (isPathway) {
      $('pathwayPrompt').textContent = 'Choose a gene set for its expression plot, or run GSEA for a study contrast.';
    } else {
      const canMeasure = Boolean(studyLibrary?.allGenes?.length);
      $('pathwayPrompt').textContent = canMeasure
        ? 'Choose a measured gene to compare its expression across visits.'
        : 'Choose an expression matrix and gene identifiers in the settings for this study.';
      button.textContent = canMeasure ? 'Select a gene' : 'Open study settings';
    }
  }
  const firstSelector = $('firstPathwayWrap');
  firstSelector.hidden = archiveEntry || !waitingForSet || !available;
  if (!firstSelector.hidden) {
    const first = $('firstPathway');
    state.selectedFeatures.bind(first, 'pathway', null, (key, id) => update({ [key]: id }), { includeResults: false });
    if (first.options[0]?.value !== '') first.prepend(new Option('Select a gene set', ''));
    first.value = '';
  }
  const members = isPathway && state.projection === 'members';
  $('pathwaySwitch').hidden = !isPathway;
  $('pathwayStage').hidden = !members;
  $('field').dataset.projection = members ? 'members' : 'map';
  $('projectionType').textContent = members ? 'Gene set' : state.embeddingLabel;
  $('projectionType').title = members ? '' : projectionNames[state.embeddingLabel] || '';
  const lens = state.compare && !members && !state.faceted;
  const insideVisit = state.study.visits.find((v) => v.id !== state.visit).label;
  $('reference').hidden = members || state.faceted;
  $('reference').title = lens
    ? 'Turn off the visit lens'
    : 'Compare visits at the same coordinates inside a movable circle';
  $('swapLens').hidden = !lens;
  $('swapLens').title = 'Show ' + locationText() + ' inside the lens and ' + insideVisit + ' outside';

  $('reference').setAttribute('aria-pressed', String(state.compare));
  $('fly').hidden = members || state.faceted || state.pop === ALL_CELL_TYPES;
  $('map').tabIndex = members ? -1 : 0;
  $('map').setAttribute('aria-hidden', String(members));
  for (const b of document.querySelectorAll('[data-projection][type="button"]'))
    b.setAttribute('aria-pressed', String(b.dataset.projection === state.projection));
  $('footerScene').replaceChildren();
  const dot = document.createElement('i');
  dot.className = 'mini-point';
  const hint = state.faceted
    ? 'Select a map panel to inspect its cells and compare its two visits.'
    : members
      ? 'Each spoke is one measured pathway member'
      : state.compare
        ? 'The circle shows ' +
          insideVisit +
          ' cells on the ' +
          locationText() +
          ' map. Drag or use the arrow keys to move it.'
        : 'Each point is one captured cell';
  $('footerScene').append(dot, document.createTextNode(hint));
  const custom = panel && (panel.browseGroup || ['participants', 'fieldValues'].includes(panel.facetKind));
  $('noPanel').hidden = needsFeature || !emptyGrid;
  $('openGsea').disabled = $('choosePop').disabled = $('openPop').disabled = emptyGrid;
  $('panelEvidence').hidden = needsFeature || !custom;
  $('evidence').hidden = needsFeature || emptyGrid || Boolean(custom);
  if (!needsFeature && custom) renderPanelEvidence($('panelEvidence'), state, panel, update);
  else if (!needsFeature && !emptyGrid)
    renderEvidence($('evidence'), panel ? { ...state, arm: panel.arm, visit: panel.visit } : state, update);
  drawLegend();
  if ($('populationDialog').open) updatePopList();
}
function render() {
  if (!state || studyLibrary?.participantsOnly) return;
  syncingMaps = true;
  try {
    mapViews.setState(state);
  } finally {
    syncingMaps = false;
  }
  const key = [
    activePanel?.key,
    state.arm,
    state.visit,
    state.pop,
    state.mapHighlight,
    state.layer,
    state.gene,
    state.pathway,
    state.pathwayEntry,
    state.compare,
    state.projection,
    state.faceted
  ].join('/');
  const changed = key !== detailKey;
  if (changed) {
    detailKey = key;
    updateDetail();
  }
  if (!state.faceted && state.layer === 'pathway' && state.pathway && state.projection === 'members') {
    pathwayScene.setState(state, mapViews.usesSingleScene ? mapViews.sceneFilter : null, studyLibrary);
    if (changed && state.member) pathwayScene.selectGene(state.member);
  } else {
    pathwayScene.suspend();
    if (!state.faceted && (state.layer === 'composition' || (state.layer === 'expression' ? state.gene : state.pathway)))
      scene.setState({ ...state, sceneFilter: mapViews.sceneFilter, scenePanel: currentMapPanel() });
  }
  const blending = state.progress > 0 && state.progress < 1;
  $('visitBadge').textContent = blending
    ? 'Visit blend'
    : (state.compare ? 'Outside · ' : '') + locationText();
  const members = state.layer === 'pathway' && state.projection === 'members';
  $('captureCount').textContent =
    members || blending
      ? ''
      : format.format(visibleCells) + ' ' + nounFor(visibleCells, 'cell') + (state.visiblePopulations ? ' in selection' : '');
  const panel = currentMapPanel();
  resultBrowser?.render(
    state,
    JSON.stringify([state.arm, panel?.arm, panel?.field, panel?.facetId, panel?.browseGroup?.field, panel?.browseGroup?.code])
  );
  paintResultInspector();
  slider?.refresh();
  checkpoint.schedule();
}
function selectPanel(panel, { activate = false } = {}) {
  if (activePanel === panel) return;
  activePanel = panel;
  detailKey = '';
  if (!state || syncingMaps) return;
  if (activate && panel) {
    change({ visit: panel.visit, progress: panel.visit === 'post' ? 1 : 0 });
  } else render();
}
function change(fields) {
  if (fields.pop && fields.pop !== state.pop && !('mapHighlight' in fields)) fields = {...fields, mapHighlight:null};
  state = { ...state, ...fields };
  render();
}
function update(fields) {
  if (!state) return;
  if ('arm' in fields) {
    mapViews.clearArmSubset();
    fields = { ...fields, armExplicit: true };
  }
  if (fields.pop && state.layer === 'pathway' && (explorerScope || resultBrowser.plotting())) {
    const pop = state.study.populations.find(item => item.id === fields.pop);
    if (pop && resultBrowser.selectPopulation(pop.label)) return;
  }
  if (fields.pathway) {
    const result = state.selectedFeatures?.resultOption(fields.pathway);
    if (result) {
      void resultBrowser.choose(result.recordId, result.rowId);
      return;
    }
    resultBrowser.cancelRead();
    fields = { ...fields, pathwayEntry: 'expression' };
  }
  const kind = fields.pathway
    ? 'pathway'
    : fields.gene
      ? 'gene'
      : fields.layer === 'pathway'
        ? 'pathway'
        : fields.layer === 'expression'
          ? 'gene'
          : null;
  if (fields.layer && fields.layer !== state.layer) {
    cancelFeatureRead();
    resultBrowser.exit();
  }
  if (kind && state.selectedFeatures) {
    const id = fields[kind] || state[kind];
    if (id && !state.study.features.some((f) => f.kind === kind && f.id === id)) {
      void measureSelection(kind, id);
      return;
    }
    if (!id) {
      change({ layer: kind === 'pathway' ? 'pathway' : 'expression' });
      return;
    }
  }
  if (fields.gene || fields.pathway) cancelFeatureRead();
  if (fields.pathway && resultBrowser.plotting()) resultBrowser.exit();
  if (fields.member) {
    state = { ...state, member: fields.member };
    pathwayScene?.selectGene(fields.member);
    return;
  }
  if (fields.pathway && fields.pathway !== state.pathway) {
    const preferred = state.member;
    const names = state.study.features.find((f) => f.id === fields.pathway)?.members || [];
    fields = { ...fields, member: names.includes(preferred) ? preferred : names[0] };
  }
  const endpoint = state.visit === 'post' ? 1 : 0;
  change({ ...fields, progress: endpoint });
}
function selectVisit(visit) {
  change({ visit, progress: visit === 'post' ? 1 : 0 });
}
const publicVisitOrders = new WeakMap();
function reversePublicVisits() {
  if (!state?.demo) return;
  const { study, points } = state;
  let target = publicVisitOrders.get(study);
  if (!target) {
    const bytes = new Uint8Array(points).slice();
    const visitOffset = 4 + 2 * (study.map.categoryBytes || 1);
    for (let i = visitOffset; i < bytes.length; i += study.map.stride) bytes[i] = 1 - bytes[i];
    // The released checksum describes the original file, before recoding its two visit roles.
    const { sha256: sourceSha256, ...layout } = study.map;
    const reversed = {
      ...study,
      visits: study.visits.map((role, i) => ({ ...study.visits[1 - i], id: role.id })),
      groups: study.groups.map(group => ({
        ...group, visit: group.visit === 'pre' ? 'post' : 'pre',
        participantPairs: group.participantPairs.map(pair => ({ ...pair, pre: pair.post, post: pair.pre }))
      })),
      map: { ...layout, sourceSha256 }
    };
    target = { study: reversed, points: bytes.buffer };
    publicVisitOrders.set(study, target);
    publicVisitOrders.set(reversed, { study, points });
  }
  const visit = state.visit === 'pre' ? 'post' : 'pre';
  mapViews.reset(true);
  resetViewSummary();
  activePanel = null;
  detailKey = '';
  change({ ...target, visit, progress: visit === 'post' ? 1 : 0 });
  refreshStudyOverview();
}
function applyMapView({ active, populationIds, arm, armExplicit }) {
  if (!state) return;
  if (active && expanded) setExpanded(false);
  const visiblePopulations = populationIds == null ? null : new Set(populationIds);
  const focused =
    visiblePopulations && !visiblePopulations.has(state.pop)
      ? state.study.populations.find((p) => visiblePopulations.has(p.id))?.id
      : state.pop;
  detailKey = '';
  change({
    visiblePopulations,
    faceted: active,
    pop: focused || state.pop,
    arm, armExplicit,
    compare: active ? false : state.compare,
    projection: active ? 'map' : state.projection,
    progress: state.visit === 'post' ? 1 : 0
  });
}
function setExpanded(value) {
  expanded = value;
  document.body.classList.toggle('map-expanded', value);
  const b = $('focus');
  b.setAttribute('aria-pressed', String(value));
  b.setAttribute('aria-label', value ? 'Restore inspector' : 'Expand map');
  b.title = b.getAttribute('aria-label');
  b.firstElementChild.innerHTML = icon(value ? 'compress' : 'expand');
  if (value) window.scrollTo(0, 0);
}
function inspectMapSelection() {
  if (expanded) setExpanded(false);
  const inspector = $('populationInspector');
  inspector.focus({ preventScroll: true });
  inspector.scrollIntoView({ block: 'start' });
}
function showModal(id) {
  if (!state && !(id === 'notes' && savedLibrary?.resultsOnly)) return;
  if (id === 'populationDialog') updatePopList();
  if (id === 'notes') refreshStudyOverview();
  if (!$(id).open) $(id).showModal();
}
function openGsea(redo = null, cellTypeLabel = null, requestedScope = null, reverse = false, setupAxis = null) {
  if (state?.layer !== 'pathway') return;
  if (state.demo) {
    importer.open();
    return;
  }
  const demo = state.demo,
    mapping = state.study.study.mapping;
  const populationLabel = state.study.populations.find((p) => p.id === state.pop)?.label;
  const panel = currentMapPanel();
  const scope = viewSummary(state, panel);
  let fieldScope = panel?.facetKind === 'fieldValues'
    ? { column: panel.field, code: Number(panel.facetId), label: panel.facetLabel } : null;
  const browsed = panel?.browseGroup;
  if (browsed?.kind === 'fieldValues' && browsed.field !== fieldScope?.column) {
    const extra = { column: browsed.field, code: browsed.code, label: browsed.label };
    fieldScope = fieldScope ? { ...fieldScope, and: extra } : extra;
  }
  const original = (redo?.origin === 'computed' || redo?.atlasArchive) && redo.mapping ? redo : null;
  const runMapping = original?.mapping || { ...mapping, includeArtifacts: studyLibrary?.includeArtifacts ?? true };
  const runVisits = original ? original.visits : state.study.visits.map(v => v.label);
  const originalSpec = original?.contrastSpec || original?.contrast?.contrastSpec;
  const contrastSpec = reverse && originalSpec ? { ...originalSpec,
    reference: originalSpec.comparison, comparison: originalSpec.reference } : originalSpec;
  const reverseVisits = reverse && (!originalSpec || originalSpec.kind === 'visit');
  const sameArms = runMapping.arm === mapping?.arm && runMapping.visit === mapping?.visit;
  const analysisScope = requestedScope ?? (cellTypeLabel ? 'cellType' : original?.analysisScope ??
    (populationLabel ? 'cellType' : 'overall'));
  const overall = analysisScope === 'overall';
  const requestedTerm = (cellTypeLabel || requestedScope) && resultBrowser.active()?.id === redo?.id && redo
    ? redo.rows?.find(row => row.id === resultBrowser.selectedTerm()) : null;
  gseaView.open({
    redo,
    setupAxis,
    requestedTerm,
    analysisScope,
    populations: state.study.populations,
    mapping: reverseVisits ? { ...runMapping, baseline: runMapping.followup, followup: runMapping.baseline } : runMapping,
    reverse,
    contrastSpec,
    selectedVisit: state.study.visits.find(v => v.id === scope.visit)?.label,
    visitLevels: studyLibrary?.visitLevels,
    observationFields: studyLibrary?.mapFacetColumns || [],
    readContrastLevels: studyLibrary?.readContrastLevels,
    arms: sameArms ? state.study.arms : [],
    storedResults: studyLibrary?.storedGsea || [],
    availableResults: resultBrowser.choices,
    onOpenStored: (id) => {
      gseaView.hide();
      return resultBrowser.choose(id);
    },
    population: overall ? null : cellTypeLabel ? state.study.populations.find(item => item.label === cellTypeLabel)?.id
      : original ? original.population : state.pop,
    inspectedParticipant: original ? null : browsed?.kind === 'participants' ? browsed.label :
      panel?.facetKind === 'participants' ? panel.facetLabel : null,
    arm: original ? original.arm : scope.arm,
    fieldScope: original ? original.fieldScope : fieldScope,
    populationLabel: overall ? 'Overall' : cellTypeLabel ?? (original ? original.populationLabel : populationLabel),
    armLabel: original ? original.armLabel : scope.label,
    demo,
    studyTitle: state.study.study.title,
    visits: reverseVisits ? [...runVisits].reverse() : runVisits,
    library: studyLibrary?.pathways,
    species: demo ? 'Hs' : studyLibrary?.species,
    editStudy: demo ? null : () => importer.open({ remap: true, section: 'design' }),
    unavailableReason: original ? '' :
      panel?.facetKind === 'participants' || browsed?.kind === 'participants'
        ? 'A single participant panel cannot support participant-level GSEA. Choose a study group or an observation field containing multiple participants.'
        : !demo && (!mapping?.participant || !mapping?.layer)
          ? 'Choose a participant ID and expression matrix in Study settings to run GSEA.'
          : ''
  });
}

function events() {
  $('inspectMapSelection').onclick = inspectMapSelection;
  const changeCollection = () => {
    importer.open({ remap: true, section: 'collection' });
  };
  $('changeVisitPair').onclick = () => state.demo
    ? reversePublicVisits() : importer.open({ remap: true, section: 'visits' });
  $('chooseMapGroup').onclick = () => mapViews.open();
  $('mapViews').onclick = () => {
    if (state) {
      mapViews.open();
    }
  };
  $('swapLens').onclick = () => {
    if (state?.compare) selectVisit(state.visit === 'pre' ? 'post' : 'pre');
  };
  $('findMeasuredGene').onclick = () => {
    featureBrowser.open(studyLibrary, 'gene', { scope: 'measured' });
  };
  $('editCollection').onclick = changeCollection;
  $('chooseFeatureSource').onclick = () => {
    if (state.demo || !state.study.study.mapping?.layer) importer.open();
    else if (studyLibrary?.allGenes?.length) featureBrowser.open(studyLibrary, 'gene');
    else importer.open({ remap: true, section: 'design' });
  };
  $('downloadH5ad').onclick = downloadH5ad;
  $('cancelH5adExport').onclick = () => pendingExport?.abort();
  $('editStudyFields').onclick = () => {
    importer.open({ remap: true, section: 'design' });
  };
  $('archiveOpenStudy').onclick = () => importer.open();
  $('archiveNewAnalysis').onclick = () => openGsea();
  $('archiveExpression').onclick = () => {
    change({ pathwayEntry: 'expression' });
    if (!state.pathway && !studyLibrary?.pathways?.length)
      importer.open({ remap: true, section: 'collection' });
  };
  $('openGsea').onclick = () => explorerScope && resultBrowser.plotting()
    ? openGsea(explorerScope.record, explorerScope.populationLabel, explorerScope.analysisScope)
    : openGsea();
  $('browseFeatures').addEventListener('click', () => {
    featureBrowser.open(studyLibrary, state.layer === 'expression' ? 'gene' : 'pathway');
  });
  $('resumeStoredResults').onclick = async () => {
    try {
      await savedLibrary?.openResults?.();
    } catch (error) { reportSessionError(error.message); }
  };
  $('openH5ad').addEventListener('click', () => {
    importer.open();
  });
  $('mapFields').addEventListener('click', () => {
    importer.open({ remap: true });
  });
  for (const b of document.querySelectorAll('[data-layer]'))
    b.addEventListener('click', () => {
      participants.hide();
      update({ layer: b.dataset.layer });
      if (b.dataset.layer === 'expression') announce('expression-opened');
      else if (b.dataset.layer === 'pathway') announce('pathways-opened');
    });
  $('openParticipants').onclick = () => {
    setExpanded(false);
    void participants.show();
    announce('participants-opened');
  };
  document.addEventListener('click', (event) => {
    if (event.target.closest?.('[data-open-participants]')) $('openParticipants').click();
  });
  for (const b of document.querySelectorAll('[data-camera]'))
    b.addEventListener('click', () => {
      if (!scene) return;
      if (b.dataset.camera === 'reset') scene.reset();
      else scene.zoomBy(b.dataset.camera === 'in' ? 1.45 : 1 / 1.45);
    });
  for (const b of document.querySelectorAll('button[data-projection]'))
    b.addEventListener('click', () => {
      const previous = state.projection === 'members' && state.layer === 'pathway' && state.pathway
        ? pathwayScene.getLayout() : null;
      update({ projection: b.dataset.projection });
      if (b.dataset.projection === 'map' && previous && previous.mode !== 'single') {
        void mapViews.setLayout(previous.mode, previous.field).catch(error => {
          $('contrastStatus').textContent = error.message || 'Could not open this map layout.';
        });
      }
    });
  $('fly').addEventListener('click', () => {
    scene?.focusPopulation();
  });
  $('arm').addEventListener('change', (e) => {
    if (e.target.value === state.study.arms[0].id) slider.useVisits();
    update({ arm: e.target.value });
  });
  $('reference').addEventListener('click', event => {
    if (!state || !$('reference').getClientRects().length) return;
    update({ compare: !state.compare });
    if (state.compare && event.detail === 0) focusMapFrom($('reference'));
  });
  $('focus').addEventListener('click', () => setExpanded(!expanded));
  for (const id of ['openNotes', 'footerNotes']) $(id).addEventListener('click', () => showModal('notes'));
  for (const id of ['openPop', 'choosePop'])
    $(id).addEventListener('click', () => showModal('populationDialog'));
  for (const b of document.querySelectorAll('#notes [data-close],#populationDialog [data-close]'))
    b.addEventListener('click', () => b.closest('dialog').close());
  for (const d of [$('notes'), $('populationDialog')])
    d.addEventListener('click', (e) => {
      if (e.target !== d) return;
      const r = d.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) d.close();
    });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && expanded && !document.querySelector('dialog[open]')) setExpanded(false);
  });

  motion.addEventListener('change', () => {
    if (state) update({ reduced: motion.matches });
  });
}
async function getData() {
  const resources = ['./data/study.json', './data/map.bin'];
  const [meta, map] = await Promise.all(
    resources.map(async (url) => {
      const response = await fetch(url);
      if (!response.ok) throw Error('Missing study resource');
      return url.endsWith('.json') ? response.json() : response.arrayBuffer();
    })
  );
  if (!meta.map || map.byteLength !== meta.map.rows * meta.map.stride) throw Error('Incomplete cell map');
  return [meta, map];
}
// Golden-angle spacing keeps additional population colors distinct when an H5AD has many labels.
function populationColor(index) {
  const hue = (index * 137.508 * Math.PI) / 180;
  const channel = (offset) =>
    Math.round(155 + 83 * Math.cos(hue + offset))
      .toString(16)
      .padStart(2, '0');
  return '#' + [0, (-2 * Math.PI) / 3, (2 * Math.PI) / 3].map(channel).join('');
}
function cancelFeatureRead() {
  if (pendingFeature) detailKey = '';
  pendingFeature = null;
  $('measurementStatus').textContent = '';
}
async function downloadH5ad() {
  const library = studyLibrary;
  if (!library?.exportH5ad || pendingExport) return;
  const controller = new AbortController();
  pendingExport = controller;
  const status = $('h5adExportStatus');
  $('downloadH5ad').disabled = true;
  $('cancelH5adExport').hidden = false;
  status.textContent = 'Preparing a copy of the study…';
  try {
    const runs = resultBrowser.choices().filter((record) => record.origin === 'computed');
    const file = await library.exportH5ad(runs, (message) => {
      if (pendingExport === controller) status.textContent = message;
    }, controller.signal);
    if (controller.signal.aborted || library !== studyLibrary) return;
    const link = document.createElement('a');
    const isBlob = file instanceof Blob;
    if (isBlob) link.href = URL.createObjectURL(file);
    else {
      const url = new URL(file.url, location.href);
      if (url.origin !== location.origin || !url.pathname.startsWith('/local/h5ad/download/'))
        throw Error('The local launcher returned an invalid download address.');
      link.href = url.href;
    }
    link.download = library.filename.replace(/\.(?:h5ad|hdf5|h5)$/i, '').replace(/_with_gsea$/i, '') + '_with_gsea.h5ad';
    document.body.append(link);
    link.click();
    link.remove();
    announce('export');
    if (isBlob) setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
    status.textContent = 'Download started. Reopen the saved H5AD to view its GSEA runs.';
  } catch (error) {
    if (studyLibrary === library)
      status.textContent = controller.signal.aborted ? 'Download canceled.' : 'Download failed. ' + error.message;
  } finally {
    if (pendingExport === controller) {
      pendingExport = null;
      $('downloadH5ad').disabled = false;
      $('cancelH5adExport').hidden = true;
    }
  }
}
async function measureSelection(kind, id) {
  const source = state.selectedFeatures;
  const request = { kind, id };
  pendingFeature = request;
  const reading = 'Reading ' + (source.resolve(kind, id)?.label || 'measurement') + '…';
  $('measurementStatus').textContent = reading;
  $('stageLoadingDetail').textContent = reading;
  try {
    const result = await source.measure(kind, id);
    if (pendingFeature === request) displayMeasuredFeature(result);
  } catch (error) {
    if (pendingFeature !== request) return;
    cancelFeatureRead();
    // Restore both mobile and desktop selectors to the feature whose values are on screen.
    detailKey = '';
    render();
    $('measurementStatus').textContent = error.message;
  }
}
function displayMeasuredFeature({ feature, groups, values, exactValues, selection }) {
  const study = state.study;
  if (
    !(values instanceof Uint8Array) ||
    values.length !== study.map.rows ||
    groups.length !== study.groups.length
  )
    throw Error('The measurement does not match this visit selection.');
  const keys = (g) => JSON.stringify([g.arm, g.visit, g.population]);
  const measurements = new Map(groups.map((g) => [keys(g), g.signal]));
  const aligned = study.groups.map((g) => measurements.get(keys(g)));
  if (aligned.some((signal) => !signal)) throw Error('One or more population measurements are unavailable.');
  cancelFeatureRead();
  state.selectedFeatures?.remember(feature, selection);
  // A previously loaded feature can be selected again through a new browser search.
  const existing = study.features.find((f) => f.id === feature.id && f.kind === feature.kind);
  if (existing && lazySignals.get(feature.kind)?.id !== feature.id) {
    update({ layer: feature.kind === 'gene' ? 'expression' : 'pathway', [feature.kind]: feature.id });
    return;
  }
  const previous = lazySignals.get(feature.kind);
  if (previous) {
    study.features = study.features.filter((f) => f.id !== previous.id);
    for (const group of study.groups) delete group.signals[previous.id];
  }
  lazySignals.set(feature.kind, { id: feature.id, values, exactValues });
  study.features.push(feature);
  study.groups.forEach((g, i) => {
    g.signals[feature.id] = aligned[i];
  });
  delete $('quickFeature').dataset.kind;
  const isGene = feature.kind === 'gene';
  update({ layer: isGene ? 'expression' : 'pathway', [isGene ? 'gene' : 'pathway']: feature.id });
}
function replaceStudy(library) {
  if (gseaView.running() && !window.confirm(
    'Switching study settings will stop the active GSEA run. Completed analyses are saved with their study. Continue?'
  )) throw Error('The active study and GSEA run are still open.');
  participants.reset();
  document.body.classList.remove('results-only-study', 'participant-only-study');
  $('resumeStoredResults').hidden = true;
  featureBrowser.close();
  gseaView.close();
  pendingExport?.abort();
  pendingExport = null;
  $('downloadH5ad').disabled = false;
  $('cancelH5adExport').hidden = true;
  $('h5adExportStatus').textContent = '';
  analysis?.close();
  studyLibrary?.close();
  studyLibrary = library;
  savedLibrary = library;
  $('sessionStorageTools').hidden = !library;
  cancelFeatureRead();
  resultBrowser.reset(library);
  analysis = library?.analysis;
  activePanel = null;
  resetViewSummary();
}

async function openParticipantCSV(file, parsed, saved = null) {
  const version = mountVersion;
  if (!parsed) parsed = await participants.readCSV(file, saved.config.visits);
  if (studyLibrary?.storageReady) await studyLibrary.storageReady;
  if (version !== mountVersion) throw Error('Opening the participant study was canceled.');
  // The iframe that opened the file is replaced when the atlas switches studies.
  const study = structuredClone(parsed);
  const source = new File([file], file.name, {type:file.type, lastModified:file.lastModified});
  const labels = values => values.map(label => ({id:label, label}));
  const groups = [...new Set(study.participants.map(person => person.arm))];
  const metadata = {
    study:{title:study.title, overview:{fileName:source.name}, participants:study.participants.length},
    visits:labels(study.visits), arms:[{id:'', label:'All groups'}, ...labels(groups)],
    populations:labels(study.populations), features:[]
  };
  const library = {participantCSV:study, participantsOnly:true, filename:source.name, sessionId:saved?.id, close() {}};
  checkpoint.flush();
  mountParticipantStudy(metadata, library, !saved);
  if (!saved) announce('csv-opened');
  try {
    if (!saved) {
      savingLibraries.add(library);
      sessionStatus('Saving the participant CSV on this device…', 'saving', library);
      library.storageReady = sessionStore.createStudy(source, {mode:'participantCsv', title:study.title, visits:study.visits, embeddedTables:0});
      try { library.sessionId = await library.storageReady; }
      finally { library.storageReady = null; }
    }
    await sessionReady(library);
  } catch (error) {
    savingLibraries.delete(library);
    reportSessionError(error.message, library);
  }
}

function mountParticipantStudy(metadata, library, show = true) {
  replaceStudy(library);
  mountVersion++;
  document.body.classList.add('participant-only-study');
  mapViews.reset();
  scene.setState(null);
  pathwayScene.suspend();
  state = {study:metadata, layer:'participants', demo:false};
  $('atlasTitle').textContent = metadata.study.title;
  document.title = 'sctrial · ' + metadata.study.title;
  $('exampleTag').hidden = true;
  $('sourceLabel').textContent = library.participantCSV ? 'Participant-summary CSV' : 'H5AD study';
  $('studySubtitle').textContent = metadata.visits.map(v => v.label).join(' · ');
  $('openNotes').disabled = false;
  $('mapFields').hidden = Boolean(library.participantCSV);
  $('atlasControls').inert = document.body.classList.contains('restoring-study');
  $('instrument').setAttribute('aria-busy', String($('atlasControls').inert));
  for (const button of document.querySelectorAll('button[data-layer]')) {
    button.disabled = true;
    button.title = library.participantCSV ? 'Open an H5AD to explore its cell map.' : 'Open study settings to configure a two-visit cell map.';
  }
  refreshStudyOverview();
  if (show && !document.body.classList.contains('restoring-study')) void participants.show();
}
function mountStudy(study, points, demo = false, library = null) {
  if (
    study.visits?.length !== 2 ||
    !study.arms?.length ||
    !study.populations?.length ||
    !study.groups?.length ||
    !study.map ||
    points.byteLength !== study.map.rows * study.map.stride
  ) {
    throw Error('This study does not contain a complete two-visit cell map.');
  }
  const previous = library?.sameFile && !studyLibrary?.participantsOnly ? state : null;
  replaceStudy(library);
  const visitsSwapped = Boolean(previous && library.visitsSwapped);
  mapViews.reset(visitsSwapped);
  if (!visitsSwapped) {
    slider.reset();
    pathwayScene.reset();
  }
  lazySignals.clear();
  mountVersion++;
  detailKey = '';
  zoom = 1;
  setExpanded(false);
  $('quickFeature').removeAttribute('data-kind');
  const palette = Object.values(colors);
  study.populations.forEach((population, index) => {
    population.color = (demo && colors[population.id]) || palette[index] || populationColor(index);
  });
  const meta = study.study;
  const oldLabel = (items, id) => items?.find((item) => item.id === id)?.label;
  const oldArm = oldLabel(previous?.study.arms, previous?.arm);
  const arm = demo ? 'combo' : (study.arms.find((a) => a.label === oldArm)?.id ?? study.arms[0].id);
  const oldPop = oldLabel(previous?.study.populations, previous?.pop);
  const pop = visitsSwapped || previous?.pop === ALL_CELL_TYPES ? previous.pop :
    study.populations.find((p) => p.label === oldPop)?.id ??
    (demo
      ? 'cd8_t'
      : (study.groups
          .filter((g) => g.arm === arm && g.visit === 'pre')
          .reduce((largest, g) => (!largest || g.cells > largest.cells ? g : largest), null)?.population ??
        study.populations[0].id));
  const findFeature = (kind, oldId) => {
    const label = oldLabel(previous?.study.features, oldId);
    return (
      study.features.find((f) => f.kind === kind && f.label === label) ??
      (visitsSwapped && oldId ? null : study.features.find((f) => f.kind === kind))
    );
  };
  const gene = findFeature('gene', previous?.gene);
  const pathway = findFeature('pathway', previous?.pathway);
  const visit =
    study.visits.find((v) => v.label === oldLabel(previous?.study.visits, previous?.visit))?.id ?? 'pre';
  const member = visitsSwapped ? previous.member : pathway?.members?.includes('IFIT1') && demo ? 'IFIT1' : pathway?.members?.[0];
  const title = demo ? 'Tumor immune atlas' : meta.title;
  // Offer line breaks at filename separators while preserving the actual name.
  const parts = String(title).split(/(?<=[_./-])/);
  $('atlasTitle').replaceChildren(
    ...parts.flatMap((part, index) => (index ? [document.createElement('wbr'), part] : [part]))
  );
  document.title = 'sctrial · ' + $('atlasTitle').textContent;
  $('exampleTag').hidden = !demo;
  $('sourceLabel').textContent = demo ? meta.accession + '  /  scRNA-seq' : 'H5AD study';
  $('studySubtitle').textContent = demo
    ? meta.title + ' · Paired tumor biopsies'
    : study.visits.map((v) => v.label).join(' → ');
  $('studyStats').hidden = false;
  $('arm').replaceChildren(...study.arms.map((a) => new Option(a.label, a.id)));
  const armField = meta.mapping?.arm ? 'Study arm (' + meta.mapping.arm + ')' : 'Study arm';
  $('arm').setAttribute('aria-label', armField);
  $('armPicker').title = armField;
  $('armPicker').hidden = study.arms.length === 1;
  $('mapFields').hidden = demo;
  $('studyEditTools').hidden = demo;
  $('findMeasuredGene').hidden = !meta.mapping?.layer || !library?.allGenes?.length;
  $('editCollection').hidden = !meta.mapping?.layer;
  $('openNotes').disabled = false;
  $('atlasControls').inert = document.body.classList.contains('restoring-study');
  for (const button of document.querySelectorAll('button[data-layer]')) {
    const layer = button.dataset.layer;
    button.disabled =
      !demo &&
      (layer === 'pathway' &&
          !pathway &&
          !library?.pathways?.length &&
          !library?.storedGsea?.length &&
          !meta.mapping?.layer);
    button.title = button.disabled ? 'No pathway gene sets or enrichment results are available.' : '';
  }
  let exactSignal = null;
  state = {
    study,
    demo,
    selectedFeatures: library ? createSelectedFeatures(library, study.features) : null,
    points,
    mapParticipants: library?.mapParticipants ?? null,
    mapFacetColumns: library?.mapFacetColumns ?? [],
    readMapFacet: library?.readMapFacet ?? null,
    readMapSignal: library?.request
      ? (id) => {
          const feature = study.features.find((f) => f.id === id);
          if (!feature) return Promise.reject(Error('The selected feature is unavailable.'));
          const cached = lazySignals.get(feature.kind);
          if (cached?.id === id && cached.exactValues) return Promise.resolve(cached.exactValues);
          if (exactSignal?.feature === feature) return exactSignal.promise;
          const entry = {feature, promise: library.request('mapSignal', {feature}).catch(error => {
            if (exactSignal === entry) exactSignal = null;
            throw error;
          })};
          exactSignal = entry;
          return entry.promise;
        }
      : null,
    visitsSwapped,
    visiblePopulations: visitsSwapped ? previous.visiblePopulations : null,
    faceted: visitsSwapped && previous.faceted,
    lazySignals,
    embeddingLabel: meta.embeddingLabel || (demo ? 'UMAP' : 'Embedding'),
    projection: previous?.projection ?? 'members',
    member,
    arm,
    armExplicit: previous?.armExplicit ?? false,
    visit,
    pop,
    gene: gene?.id,
    pathway: pathway?.id,
    pathwayEntry: resultBrowser.choices().length ? 'saved' : 'expression',
    layer: visitsSwapped ? previous.layer :
      previous?.layer === 'expression' && gene
        ? 'expression'
        : previous?.layer === 'pathway' && (pathway || library?.pathways?.length || resultBrowser.choices().length)
          ? 'pathway'
          : 'composition',
    compare: previous?.compare ?? false,
    reduced: motion.matches,
    progress: visit === 'pre' ? 0 : 1
  };
  if (library) {
    library.selectedFeatures = state.selectedFeatures;
    for (const record of resultBrowser.choices()) state.selectedFeatures.indexResult(record);
  }
  // A feature chosen after import must be measured again against the new visit mapping.
  const kind = state.layer === 'expression' ? 'gene' : state.layer === 'pathway' ? 'pathway' : null;
  const restore = visitsSwapped && kind && !state[kind] && previous.selectedFeatures?.resolve(kind, previous[kind]);
  if (restore) state.selectedFeatures.remember({ ...restore, kind });
  state.axisLabels = study.map.axisLabels || [state.embeddingLabel + ' 1', state.embeddingLabel + ' 2'];
  refreshStudyOverview();
  render();
  scene.reset();
  $('busy').hidden = true;
  $('instrument').setAttribute('aria-busy', String($('atlasControls').inert));
  if (restore) void measureSelection(kind, restore.id);
  if (demo && location.hash === '#arm-change') {
    mapViews.showArmChanges();
  }
}
async function start() {
  resultBrowser = createPathwayResults({
    getStudy: () => state,
    onExplorerScope: setExplorerScope,
    onChoose: cancelFeatureRead,
    activate: () => { participants.hide(); change({ layer: 'pathway', pathwayEntry: 'saved' }); },
    refresh() {
      // A run can complete while all map selections are unchanged.
      detailKey = '';
      render();
    },
    onMeasure: (result, selection) => {
      displayMeasuredFeature({ ...result, selection });
      change({ projection: 'map' });
    },
    onRedo: openGsea
  });
  slider = createContrastSlider({
    onEnterMap: focusMapFrom,
    options() {
      if (!state) return { scope: 'study', axes: [] };
      if (state.layer === 'pathway' && resultBrowser.plotting()) {
        return { scope: 'enrichment', axes: [] };
      }
      const group = mapViews.contrastGroup;
      const split = mapViews.splitGroup;
      const difference = mapViews?.showingChange;
      const panel = currentMapPanel();
      const visits = state.study.visits;
      const currentVisit = panel?.visit || state.visit;
      const axes = difference ? [] : [{ id: 'visit', name: 'Visit', items: state.study.visits, value: state.visit }];
      if (difference) {
        const label = state.study.visits[1].label + ' minus ' + state.study.visits[0].label;
        axes.push({ id: 'change', name: 'Visit change', items: [{ id: 'difference', label }], value: 'difference' });
      }
      if (state.study.arms.length > 1) {
        // A split grid has an active panel independently of the global arm filter.
        const items = split?.id === 'arm'
          ? split.items.map((g) => state.study.arms[Number(g.id)])
          : state.study.arms;
        if (items.length) axes.push({ id: 'arm', name: 'Study arm', items, value: activePanel?.arm ?? state.arm });
      }
      if (state.mapParticipants?.codes.length)
        axes.push({ id: 'participant', name: 'Participant' });
      for (const name of state.mapFacetColumns || [])
        axes.push({ id: 'obs:' + name, name });
      for (const dimension of [group, split]) {
        if (!dimension || dimension.id === 'arm') continue;
        const axis = axes.find(item => item.id === dimension.id);
        if (axis) Object.assign(axis, { items: dimension.items, value: dimension.value });
      }
      const armLabel = state.study.arms.find(a => a.id === (panel?.arm || state.arm))?.label;
      const focusLabel = panel?.browseGroup?.scopeLabel;
      const facetLabel = panel?.facetKind === 'participants' ? 'Participant · ' + panel.facetLabel
        : panel?.facetKind === 'fieldValues' ? panel.field + ' · ' + panel.facetLabel : '';
      const groupLabel = [...new Set([armLabel, focusLabel, facetLabel].filter(Boolean))].join(' / ');
      const contextTitle = difference ? 'Within-group visit change' : state.faceted ? 'Selected panel' : 'Inspected group';
      let contextLabel = groupLabel;
      if (difference)
        contextLabel += ' · ' + visits[1].label + ' − ' + visits[0].label + ' (percentage points per bin)';
      else if (state.faceted && !panel) contextLabel = 'No matching panel';
      const members = !state.faceted && state.layer === 'pathway' && state.pathway && state.projection === 'members';
      const layout = members ? pathwayScene.getLayout() : mapViews.getLayout();
      return { scope: 'study', axes, grouped: group?.focused, canRemapVisits: true,
        visitAction: state.demo ? 'Reverse visit pair' : 'Change visit pair',
        visits, currentVisit, difference, contextTitle, contextLabel,
        layout: { ...layout, arms: state.study.arms, arm: state.arm, fields: state.mapFacetColumns,
          allowArmSplit: state.study.arms.length > (members ? 2 : 1),
          showMembers: state.faceted && state.layer === 'pathway' && Boolean(state.pathway),
          hasParticipants: Boolean(state.mapParticipants?.codes.length) },
        canShowChange: state.layer === 'composition' && !state.faceted };
    },
    async onAxis(axis, stillCurrent) {
      if (axis === 'participant' || axis.startsWith('obs:')) await mapViews.browseDimension(axis, stillCurrent);
    },
    onClearGroup: () => mapViews.clearContrastGroup(),
    onShowVisit(visit) {
      if (mapViews.showingChange) mapViews.setPopulationDisplay('density');
      selectVisit(visit);
    },
    onShowChange: () => mapViews.setPopulationDisplay('change'),
    onLayout(mode, field) {
      if (!state.faceted && state.layer === 'pathway' && state.pathway && state.projection === 'members')
        return pathwayScene.setLayout(mode, field);
      return mapViews.setLayout(mode, field);
    },
    onArmFilter: arm => update({ arm }),
    async onShowMembers() {
      const { mode, field } = mapViews.getLayout();
      await mapViews.setLayout('single');
      update({ projection: 'members' });
      const target = mode.startsWith('arm') && state.study.arms.length < 3 ? 'visit' : mode;
      await pathwayScene.setLayout(target, field);
      slider.refresh();
    },
    onSelect(axis, id) {
      if (axis === 'visit') selectVisit(id);
      else if (axis === 'arm') {
        if (mapViews.splitGroup?.id === 'arm')
          mapViews.selectPanelGroup(String(state.study.arms.findIndex((arm) => arm.id === id)));
        else update({ arm: id });
      } else if (axis === 'participant' || axis.startsWith('obs:')) {
        if (mapViews.splitGroup?.id === axis) mapViews.selectPanelGroup(id);
        else mapViews.selectSliderGroup(id);
      }
    }
  });
  featureBrowser = createFeatureBrowser({
    onChoose: (result) => {
      resultBrowser.exit();
      displayMeasuredFeature(result);
    },
    onResult: (item) => resultBrowser.choose(item.recordId, item.rowId),
    onEditCollection: () => importer.open({ remap: true, section: 'collection' })
  });
  gseaView = createGseaView({
    onComplete: rememberRun,
    onView: (id, rowId, plot) => {
      if (plot) setEnrichmentPlotType($('resultBars'), plot);
      return resultBrowser.choose(id, rowId);
    },
    onDownloadH5ad: downloadH5ad,
    run: (params, progress, signal, mapping) => analysis.run(params, progress, signal, mapping)
  });
  mapViews = createMapViews({
    onInspectEvidence: inspectMapSelection,
    onChange: applyMapView,
    onPanelChange: selectPanel,
    onSelectPopulation: highlightPopulation
  });
  scene = createScene($('map'), {
    onSelect: highlightPopulation,
    onInspect: tooltip,
    onCamera: (camera) => {
      zoom = camera.zoom;
      if (state?.points) drawLegend();
    }
  });
  pathwayScene = createPathwayScene($('pathwayStage'), {
    onLayoutChange: () => slider?.refresh(),
    onInspect: (hit) => {
      if (hit?.gene && state) {
        state = { ...state, member: hit.gene };
        selectEvidenceGene($('evidence'), hit.gene);
      }
    }
  });
  importer = setupImporter({
    sessionStore, resumeSaved, clearSaved,
    hasOpenStudy: () => Boolean(savedLibrary),
    onResultsStudy: mountResultsStudy,
    onSessionSaving(library) {
      if (library !== savedLibrary || library.cleared) return;
      savingLibraries.add(library);
      sessionStatus('Saving the study on this device…', 'saving', library);
      setTimeout(() => {
        if (savedLibrary === library && savingLibraries.has(library)) {
          $('sessionNotice').textContent = 'Saving this study for refresh. Keep the tab open until the save finishes.';
          $('sessionNotice').hidden = false;
        }
      }, 750);
    },
    onSessionReady: sessionReady,
    onSessionError(message, library) {
      savingLibraries.delete(library);
      reportSessionError(message, library);
    },
    onStudy: mountStudy,
    onParticipantStudy: mountParticipantStudy,
    onParticipantCSV: openParticipantCSV,
    onLibraryChange(patch, session) {
      if (session !== studyLibrary) return false;
      if (session.participantsOnly) { Object.assign(session, patch); participants.refreshCatalog(); return true; }
      // A replacement GMT can reuse a set name while changing its membership.
      // Discard its loaded signal and invalidate pending feature reads.
      featureBrowser.close();
      if (!gseaView.running()) gseaView.close();
      Object.assign(session, patch);
      participants.refreshCatalog();
      cancelFeatureRead();
      state.selectedFeatures?.setCollection(session.pathways);
      const active = lazySignals.get('pathway');
      if (active) {
        lazySignals.delete('pathway');
        // Scene and evidence domains are cached by study identity and feature ID.
        // Replace the metadata object so a reused GMT ID gets a fresh domain.
        state = {
          ...state,
          study: { ...state.study, features: state.study.features.filter((f) => f.id !== active.id) }
        };
        for (const group of state.study.groups) delete group.signals[active.id];
        if (state.pathway === active.id) {
          const first = state.study.features.find((f) => f.kind === 'pathway');
          state.pathway = first?.id;
          state.member = first?.members?.[0];
        }
      }
      const button = document.querySelector('button[data-layer="pathway"]');
      button.disabled =
        !session.pathways.length &&
        !resultBrowser.choices().length &&
        !state.study.study.mapping?.layer &&
        !state.study.features.some((f) => f.kind === 'pathway');
      button.title = button.disabled ? 'No pathways available.' : '';
      delete $('quickFeature').dataset.kind;
      detailKey = '';
      render();
      return true;
    },
    onStatus: (message) => {
      if (typeof message === 'string') $('announcer').textContent = message;
    }
  });
  events();
  $('openH5ad').disabled = false;
  sessionStore.onClear(sessionCleared);
  $('forgetSession').onclick = async () => {
    const library = savedLibrary;
    if (!library?.sessionId) return;
    try { await clearSaved(library.sessionId, library.filename); }
    catch (error) { reportSessionError(error.message, library); }
  };
  const initial = mountVersion;
  if (location.hash !== '#open') {
    let saved;
    try { saved = await sessionStore.getActive(window.SCTRIAL_LOCAL); } catch (error) {
      reportSessionError('This browser could not read saved studies. ' + error.message);
    }
    if (saved && initial === mountVersion) {
      checkpoint.suspend(true);
      document.body.classList.add('restoring-study');
      $('stageLoadingTitle').textContent = 'Restoring your saved study';
      $('stageLoadingDetail').textContent = 'Reading the saved file…';
      $('busy').textContent = 'Restoring your saved study…';
      try {
        if (await importer.restore(saved)) {
          announce('study-reopened');
          $('stageLoadingDetail').textContent = 'Restoring your plot selections…';
          if (savedLibrary?.participantsOnly) participants.restore({...checkpoint.read(saved)?.participants, open:true});
          else if (!savedLibrary?.resultsOnly) await applySavedView(checkpoint.read(saved));
          return;
        }
      } catch (error) {
        $('busy').textContent = 'The saved study could not be restored. Use Open H5AD to reopen the file.';
        $('visitBadge').textContent = 'Saved study';
        $('instrument').setAttribute('aria-busy', 'false');
        reportSessionError(error.message);
        return;
      } finally {
        checkpoint.suspend(false);
        document.body.classList.remove('restoring-study');
        if (state) {
          $('atlasControls').inert = false;
          $('instrument').setAttribute('aria-busy', 'false');
          if (!state.demo) checkpoint.schedule();
        }
      }
    }
  }
  if (await importer.autoOpen()) {
    if (!state) {
      $('busy').textContent = 'Open an H5AD and select two visits to explore.';
      $('visitBadge').textContent = 'Select a study';
      $('instrument').setAttribute('aria-busy', 'false');
    }
    return;
  }
  const [study, points] = await getData();
  if (initial === mountVersion) mountStudy(study, points, true);
}
start().catch((error) => {
  console.error(error);
  $('busy').textContent = 'The study could not load. Open an H5AD or reload to retry.';
  $('visitBadge').textContent = 'Study unavailable';
  $('instrument').setAttribute('aria-busy', 'false');
}).finally(() => document.body.classList.remove('atlas-loading'));
