import { openContrastCellMap } from './result-cell-map.js';
import { enrichmentRunSummary, reportedNominal, permutationDetails } from './gsea-statistics.js';
import { groupSavedContrasts, nativeResultScope, savedContrast } from './result-contrast.js';
import { nativeGseaGroup } from './population-scope.js';
import { analysisScope, renderEnrichmentPlot, resetEnrichmentPlot, selectPlotPopulation } from './enrichment-plots.js';
import { nounFor } from './display-text.js';

const $ = (id) => document.getElementById(id);
const fmt = (n) => (Number.isFinite(n) ? Number(n.toPrecision(4)).toString() : 'Unavailable');
const byRank = (a, b) =>
  (a.fdr ?? Infinity) - (b.fdr ?? Infinity) ||
  Math.abs(b.nes ?? 0) - Math.abs(a.nes ?? 0) ||
  a.label.localeCompare(b.label);
const pageSize = 12;
function scopeName(record, showCollection = true) {
  const s = record.scope || {};
  if (record.contrastSpec || record.contrast?.contrastSpec || s.contrastField) {
    return [s.population, savedContrast(record).label, showCollection && s.collection].filter(Boolean).join(' · ');
  }
  return (
    [
      s.population,
      s.arm,
      s.field,
      s.fieldValue,
      s.contrast || [s.baseline, s.followup].filter(Boolean).join(' → '),
      showCollection && s.collection
    ]
      .filter(Boolean)
      .join(' · ') || 'Contrast unspecified in file'
  );
}

export function createPathwayResults({
  getStudy,
  activate,
  refresh,
  onChoose,
  onMeasure,
  onExplorerScope,
  onRedo
}) {
  const records = new Map();
  let session = null,
    active = null,
    term = null,
    visible = [],
    order = [],
    offset = 0,
    inPlot = false,
    generation = 0,
    lastScope = '',
    requested = '',
    sourceKey = '',
    contrastFilter = '',
    matches = new Map(),
    runNumber = 0;
  let explorer = null, scopeRevision = 0, readingContrastMap = null;
  function publishScope(next) {
    if (explorer?.record === next?.record && explorer?.analysisScope === next?.analysisScope &&
        explorer?.populationLabel === next?.populationLabel && explorer?.pendingOrMissing === next?.pendingOrMissing) return;
    explorer = next;
    onExplorerScope?.(next);
  }
  function currentScope(record = active, pendingOrMissing = false) {
    const scope = analysisScope(record);
    publishScope({
      record, analysisScope: scope, pendingOrMissing,
      populationLabel: scope === 'cellType' ? record.scope?.population || record.populationLabel || null : null
    });
  }
  function choices() {
    return [...records.values()];
  }
  function reset(newSession) {
    publishScope(null);
    resetEnrichmentPlot($('resultBars'));
    generation++;
    session = newSession;
    active = term = null;
    inPlot = false;
    offset = 0;
    lastScope = '';
    requested = '';
    sourceKey = '';
    contrastFilter = '';
    matches.clear();
    const history = newSession?.sameFile ? choices().filter((r) => r.origin === 'computed') : [];
    if (!newSession?.sameFile) runNumber = 0;
    records.clear();
    for (const d of session?.storedGsea || []) {
      const menuLabel = d.atlasArchive ? 'H5AD · Run ' + d.sequence + ' · ' + d.label :
        'H5AD · ' + d.label + (d.path && !d.label.includes(d.path) ? ' · ' + d.path : '');
      records.set(d.id, { ...d, menuLabel, origin: 'stored' });
    }
    for (const r of history) records.set(r.id, r);
    for (const r of newSession?.restoredRuns || []) {
      if (!records.has(r.id)) registerComputed(r);
    }
    $('resultFeedback').textContent = '';
    delete $('resultTerm').dataset.record;
    $('resultSearch').value = '';
    document.body.classList.remove('has-result-terms', 'show-result-plot');
  }
  async function loadRecord(id) {
    const rec = records.get(id);
    if (!rec) throw Error('This study has no such result table.');
    if (rec.rows) return rec;
    const file = session,
      data = await file.readStoredGsea(id);
    if (session !== file) throw Error('The study changed.');
    const result = { ...rec, ...data, origin: 'stored' };
    records.set(id, result);
    return result;
  }
  function setTerms(chosen) {
    const query = $('resultSearch').value.trim().toLowerCase();
    visible = order.filter((row) => row.label.toLowerCase().includes(query));
    term = visible.find((r) => r.id === chosen) || visible[0] || null;
    offset = term ? Math.floor(visible.indexOf(term) / pageSize) * pageSize : 0;
  }
  async function choose(id, rowId, savedPage = null) {
    onChoose();
    const epoch = ++generation;
    if (!id) {
      publishScope(null);
      requested = '';
      active = term = null;
      inPlot = false;
      refresh();
      return;
    }
    requested = id;
    $('resultSet').value = id;
    const previousScope = explorer;
    const descriptor = records.get(id);
    if (descriptor && !descriptor.rows) {
      currentScope(descriptor, true);
      refresh();
      $('measurementStatus').textContent = 'Reading this pathway result table…';
    }
    try {
      const record = await loadRecord(id);
      if (epoch !== generation) return;
      $('measurementStatus').textContent = '';
      active = record;
      const recordKey = savedContrast(record).key;
      if (savedPage?.contrastFilter !== undefined) contrastFilter = savedPage.contrastFilter === recordKey ? recordKey : '';
      else if (contrastFilter) contrastFilter = recordKey;
      matches = new Map((record.sets || []).map((s) => [s.id, s]));
      order = [...record.rows].sort(byRank);
      $('resultSearch').value = typeof savedPage?.query === 'string' ? savedPage.query : '';
      $('resultFeedback').textContent = '';
      setTerms(rowId);
      if (Number.isSafeInteger(savedPage?.offset) && savedPage.offset >= 0 && savedPage.offset < visible.length)
        offset = Math.floor(savedPage.offset / pageSize) * pageSize;
      scopeRevision++;
      inPlot = true;
      currentScope();
      activate();
      refresh();
    } catch (e) {
      if (epoch === generation) {
        requested = active?.id || '';
        if (active && contrastFilter) contrastFilter = savedContrast(active).key;
        publishScope(previousScope);
        refresh();
        $('measurementStatus').textContent = e.message;
      }
    }
  }
  function registerComputed(record) {
    record = nativeGseaGroup(record);
    const appeared = {
      ...record,
      menuLabel: 'Run ' + ++runNumber + ' · ' + record.label,
      scope: nativeResultScope(record)
    };
    records.set(appeared.id, appeared);
    return appeared;
  }
  function add(record) {
    const appeared = registerComputed(record);
    sourceKey = '';
    session.selectedFeatures.indexResult(appeared);
    refresh();
  }
  function definition() {
    if (!active || !term) return null;
    if (matches.has(term.id)) return matches.get(term.id);
    if (Array.isArray(term.members) && term.members.length) return term;
    const hits = (session?.pathways || []).filter((set) => set.id === term.id || set.label === term.label);
    return hits.length === 1 ? hits[0] : null;
  }
  function pickTerm(rowId) {
    const row = visible.find((r) => r.id === rowId);
    if (!row) return;
    generation++;
    term = row;
    inPlot = true;
    $('resultFeedback').textContent = '';
    offset = Math.floor(visible.indexOf(row) / pageSize) * pageSize;
    refresh();
  }
  function paintPlot() {
    const table = visible.slice(offset, offset + pageSize);
    $('resultSource').textContent = active.origin === 'stored' ? 'Recorded in H5AD' : 'Computed in atlas';
    $('resultPlotTitle').textContent = active.collectionLabel || active.label || 'Gene set enrichment';
    $('resultScope').textContent = scopeName(active, false);
    renderEnrichmentPlot($('resultBars'), {
      records: contrastFilter ? choices().filter(r => savedContrast(r).key === contrastFilter) : choices(),
      comparisonRecords: choices(),
      populations: getStudy()?.study?.populations || [],
      selectedPopulation: getStudy()?.study?.populations.find(p => p.id === getStudy()?.pop)?.label,
      onRunPopulation: active.mapping?.participant && getStudy()?.study?.study?.mapping?.participant
        ? (label, analysisScope) => onRedo(active, label, analysisScope) : null,
      onSetUpContrast: active.mapping?.participant && session?.analysis
        ? axis => onRedo(active, null, analysisScope(active), false, axis) : null,
      onRunReverse: active.mapping?.participant && active.mapping?.layer &&
        (active.origin === 'computed' || active.atlasArchive) && session?.analysis
        ? () => onRedo(active, null, analysisScope(active), true) : null,
      record: active,
      scopeRevision,
      onScopeChange(scope, populationLabel, pendingOrMissing) {
        publishScope({ analysisScope: scope, populationLabel, record: active, pendingOrMissing });
        refresh();
      },
      rows: table,
      selectedId: term?.id,
      onSelect: pickTerm,
      loadRecord,
      onRecordSelect: (id, rowId) => void choose(id, rowId)
    });
    $('resultRange').textContent = visible.length
      ? offset + 1 + '–' + (offset + table.length) + ' of ' + visible.length.toLocaleString() + ' ' + nounFor(visible.length, 'pathway') + ' · ordered by FDR, then |NES|'
      : 'No matching pathways';
    $('resultPrev').disabled = offset === 0;
    $('resultNext').disabled = offset + pageSize >= visible.length;
  }
  function render(state, scopeKey) {
    if (lastScope && lastScope !== scopeKey && (active || requested)) {
      publishScope(null);
      if (requested && requested !== active?.id) $('measurementStatus').textContent = '';
      generation++;
      requested = '';
      active = term = null;
      inPlot = false;
    }
    lastScope = scopeKey;
    const show = state.layer === 'pathway';
    const loading = Boolean(requested && requested !== active?.id);
    const all = choices(),
      has = Boolean(active && show && !loading);
    $('resultsControls').setAttribute('aria-busy', String(show && loading));
    $('resultsControls').hidden = !show || !all.length;
    $('resultList').hidden = !has;
    document.body.classList.toggle('has-result-terms', has);
    document.body.classList.toggle('show-result-plot', has && inPlot);
    $('resultProjection').hidden = !(has && inPlot);
    $('studyStats').hidden = Boolean(has && inPlot);
    $('resultStats').hidden = !(has && inPlot) || Boolean(explorer?.pendingOrMissing);
    if (!$('resultStats').hidden) {
      const scope = active.scope || {};
      $('resultHeaderScope').textContent =
        [scope.population, scope.arm].filter(Boolean).join(' · ') || 'Recorded GSEA results';
      $('resultHeaderTermsLabel').textContent =
        (enrichmentRunSummary(active).complete ? 'tested ' : 'reported ') + nounFor(active.rows.length, 'pathway');
      $('resultHeaderTerms').textContent = active.rows.length.toLocaleString();
      const count = active.contrast?.participants;
      $('resultHeaderPeopleWrap').hidden = !Number.isInteger(count);
      $('resultHeaderPeople').textContent = Number.isInteger(count) ? count.toLocaleString() : '';
      const contrast = savedContrast(active);
      $('resultHeaderPeopleLabel').textContent = (contrast.design === 'paired' ? 'paired ' : '') + nounFor(count, 'participant');
      $('resultHeaderVisits').textContent = contrast.reference != null && contrast.comparison != null
        ? contrast.reference + ' → ' + contrast.comparison : scope.contrast || 'Unspecified';
      if (contrast.kind !== 'visit' && contrast.field) {
        $('resultHeaderScope').textContent = [scope.population, contrast.field,
          contrast.atVisit != null && 'Visit = ' + contrast.atVisit, contrast.arm].filter(Boolean).join(' · ');
      }
    }
    const ids = JSON.stringify([contrastFilter, all.map(r => r.id)]);
    if (sourceKey !== ids) {
      sourceKey = ids;
      const groups = groupSavedContrasts(all);
      const title = 'Browse ' + groups.size.toLocaleString() + ' saved contrast' + (groups.size === 1 ? '' : 's');
      $('savedContrastHeading').textContent = title;
      $('resultContrast').replaceChildren(new Option('All saved contrasts', ''),
        ...[...groups.values()].map(group => new Option(group.label, group.key)));
      $('resultContrast').value = contrastFilter;
      const options = document.createDocumentFragment();
      options.append(new Option('Choose a result table', ''));
      for (const group of groups.values()) {
        if (contrastFilter && group.key !== contrastFilter) continue;
        const node = document.createElement('optgroup');
        node.label = group.label;
        for (const r of group.records) node.append(new Option(r.menuLabel, r.id));
        options.append(node);
      }
      $('resultSet').replaceChildren(options);
    }
    $('resultSet').value = requested;
    $('resultTermWrap').hidden = !has;
    if (!has) return;
    const selector = session.selectedFeatures;
    const pendingScope = explorer?.pendingOrMissing;
    if (pendingScope) $('resultSet').selectedIndex = -1;
    const current = term && !pendingScope ? selector.resultKey(active.id, term.id) : '';
    const picker = $('resultTerm');
    if (picker.dataset.record !== active.id || picker.dataset.query !== $('resultSearch').value) {
      const group = document.createElement('optgroup');
      group.label = active.menuLabel;
      for (const row of visible) group.append(new Option(row.label, selector.resultKey(active.id, row.id)));
      picker.replaceChildren(group);
      picker.dataset.record = active.id;
      picker.dataset.query = $('resultSearch').value;
    }
    picker.value = current;
    $('quickFeature').value = current;
    $('resultRecordScope').textContent = pendingScope ? '' : [
      scopeName(active),
      active.path,
      active.mapping?.layer,
      active.mapping?.normalization,
      active.parameters?.nullModel === 'paired'
        ? (savedContrast(active).kind === 'visit' ? 'Paired visit swaps' : 'Within-participant label swaps')
        : active.parameters?.nullModel === 'independent' ? 'Participant group-label permutations'
        : active.parameters?.nullModel === 'preranked'
          ? 'Size-matched gene sets'
          : ''
    ]
      .filter(Boolean)
      .join(' · ');
    const metrics = [];
    if (Number.isFinite(term?.nes)) metrics.push(['NES', term.nes]);
    if (Number.isFinite(term?.es)) metrics.push(['ES', term.es]);
    if (Number.isFinite(term?.fdr)) metrics.push(['FDR', term.fdr]);
    else if (Number.isFinite(term?.adjustedP))
      metrics.push([active.adjustedPLabel || 'Adjusted P', term.adjustedP]);
    const nominal = reportedNominal(term, active?.parameters);
    if (Number.isFinite(nominal.value)) metrics.push([nominal.label, nominal.value]);
    const statistics = metrics.map(([k, v]) => k + ' ' + fmt(v));
    for (const [k, v] of permutationDetails(term, active?.parameters)) statistics.push(k + ' ' + v);
    $('resultNumbers').textContent = term && !pendingScope
      ? statistics.join('  ·  ') || 'Statistics unavailable for this term.'
      : '';
    const set = definition();
    const hasExpression = Boolean(state.study.study.mapping?.layer);
    const canMap = Boolean(!pendingScope && hasExpression && set && session?.allGenes?.length);
    $('redoEnrichment').hidden = !hasExpression;
    $('plotCellScore').hidden = !hasExpression;
    const useCurrentLibrary = canMap && active.origin === 'stored' && !active.atlasArchive && !term.members?.length;
    $('plotContrastCells').hidden = !(hasExpression && active.mapping?.participant &&
      (active.atlasArchive || active.origin === 'computed') && Number.isInteger(active.contrast?.visitCells?.pre) &&
      Number.isInteger(active.contrast?.visitCells?.post));
    const savedMembers = matches.has(term?.id) || Boolean(term?.members?.length);
    $('plotContrastCells').disabled = !canMap || !savedMembers || readingContrastMap === generation;
    $('plotContrastCells').title = savedMembers
      ? 'Score the saved pathway in the cells included in the original analysis'
      : 'The full pathway membership was not saved for this result.';
    $('plotCellScore').disabled = !canMap;
    $('plotCellScore').textContent = useCurrentLibrary ? 'Map atlas selection with current collection' : 'Map current atlas selection';
    $('plotCellScore').title = canMap
      ? useCurrentLibrary
        ? 'Use the full definition with this name in ' + (set.source || 'the selected collection')
        : 'Score this pathway for the cells in the current atlas selection'
      : 'A measured expression matrix and a matching full gene-set definition are required.';
    $('plotEnrichment').setAttribute('aria-pressed', String(inPlot));
    $('plotCellScore').setAttribute('aria-pressed', String(!inPlot));
    if (inPlot) paintPlot();
  }
  $('resultTerm').onchange = e => {
    const result = session?.selectedFeatures.resultOption(e.target.value);
    if (result?.recordId === active?.id) pickTerm(result.rowId);
  };
  $('resultSearch').oninput = () => {
    if (active) {
      setTerms(term?.id);
      inPlot = true;
      refresh();
    }
  };
  $('resultContrast').onchange = e => {
    contrastFilter = e.target.value;
    const group = groupSavedContrasts(choices()).get(contrastFilter);
    if (!group || group.records.some(r => r.id === active?.id)) return refresh();
    const scoped = group.records.filter(r => analysisScope(r) === analysisScope(active || {}) &&
      r.scope?.population === active?.scope?.population);
    const same = scoped.find(r => r.scope?.collection === active?.scope?.collection);
    const target = same || scoped[0] || group.records[0];
    const row = (target.terms || target.rows)?.find(r => r.label === term?.label);
    void choose(target.id, row?.id);
  };
  $('resultSet').onchange = (e) => void choose(e.target.value);
  $('resultPrev').onclick = () => {
    offset = Math.max(0, offset - pageSize);
    paintPlot();
  };
  $('resultNext').onclick = () => {
    offset += pageSize;
    paintPlot();
  };
  $('plotEnrichment').onclick = () => {
    generation++;
    scopeRevision++;
    inPlot = true;
    currentScope();
    refresh();
  };
  $('plotContrastCells').onclick = async () => {
    const set = definition();
    if (!set || !active) return;
    const epoch = ++generation;
    const {mapping, population, arm, armValue, fieldScope} = active;
    const contrast = savedContrast(active);
    const {cells, participants, visitCells} = active.contrast;
    const counts = {cells, participants, visitCells};
    readingContrastMap = epoch;
    const run = {mapping, population, populationLabel: active.populationLabel || active.scope?.population,
      arm: arm || 'all', armValue, fieldScope, analysisScope: analysisScope(active),
      contrastSpec: {kind: contrast.kind, field: contrast.field, reference: contrast.reference,
        comparison: contrast.comparison, atVisit: contrast.atVisit, design: contrast.design}, contrast: counts};
    $('resultFeedback').textContent = 'Reading the cells included in this contrast…';
    $('plotContrastCells').disabled = true;
    try {
      const data = await session.request('contrastMap', {run, pathway: set});
      if (generation !== epoch || getStudy()?.layer !== 'pathway' || set !== definition()) return;
      openContrastCellMap(data, contrast, active.scope?.population || active.populationLabel, counts);
      $('resultFeedback').textContent = '';
    } catch (error) {
      if (generation === epoch) $('resultFeedback').textContent = error.message;
    } finally {
      if (readingContrastMap === epoch) readingContrastMap = null;
      if (generation === epoch) $('plotContrastCells').disabled = !definition();
    }
  };
  $('plotCellScore').onclick = async () => {
    const set = definition(),
      epoch = ++generation;
    if (!set) return;
    $('resultFeedback').textContent = 'Reading measured expression…';
    try {
      // Distinct GMT files can reuse a term ID with a different full membership.
      const original = session.selectedFeatures?.resolve('pathway', set.id);
      const same =
        original &&
        original.members?.length === set.members.length &&
        original.members.every((gene, i) => gene === set.members[i]);
      const selection = original && !same ? { ...set, id: JSON.stringify([active.id, set.id]) } : set;
      const result = await session.request('measure', { feature: { ...selection, kind: 'pathway' } });
      if (epoch !== generation || getStudy()?.layer !== 'pathway') return;
      inPlot = false;
      publishScope(null);
      onMeasure(result, selection);
      $('resultFeedback').textContent =
        'Current atlas selection · Cell score uses ' +
        result.feature.memberCount +
        ' measured ' +
        nounFor(result.feature.memberCount, 'member') +
        ' of ' +
        set.label +
        (set.source ? ' · ' + set.source : '') +
        '.';
      refresh();
    } catch (e) {
      if (epoch === generation) $('resultFeedback').textContent = e.message;
    }
  };
  $('redoEnrichment').onclick = () => {
    if (!active) return;
    if (explorer?.pendingOrMissing) onRedo(active, explorer.populationLabel, explorer.analysisScope);
    else onRedo(active);
  };
  return {
    reset,
    render,
    add,
    choose,
    choices,
    active: () => active,
    selectedTerm: () => term?.id,
    currentPage: () => ({ query: $('resultSearch').value, offset, contrastFilter }),
    selectPopulation(label) {
      return Boolean(active && inPlot && selectPlotPopulation($('resultBars'), label));
    },
    plotting: () => Boolean(active && active.id === requested && inPlot),
    cancelRead() {
      generation++;
      requested = active?.id || '';
    },
    exit() {
      publishScope(null);
      generation++;
      requested = '';
      active = term = null;
      inPlot = false;
    }
  };
}
