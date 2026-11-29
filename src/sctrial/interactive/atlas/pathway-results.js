import { renderEnrichmentPlot, resetEnrichmentPlot } from './enrichment-plots.js';

const $ = (id) => document.getElementById(id);
const fmt = (n) => (Number.isFinite(n) ? Number(n.toPrecision(4)).toString() : 'Unavailable');
const byRank = (a, b) =>
  (a.fdr ?? Infinity) - (b.fdr ?? Infinity) ||
  Math.abs(b.nes ?? 0) - Math.abs(a.nes ?? 0) ||
  a.label.localeCompare(b.label);
const pageSize = 12;
function scopeName(record) {
  const s = record.scope || {};
  return (
    [
      s.population,
      s.arm,
      s.field,
      s.fieldValue,
      s.contrast || [s.baseline, s.followup].filter(Boolean).join(' → '),
      s.collection
    ]
      .filter(Boolean)
      .join(' · ') || 'Contrast unspecified in file'
  );
}

export function createPathwayResults({ getStudy, activate, refresh, onMeasure, onRedo }) {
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
    matches = new Map();
  function choices() {
    return [...records.values()];
  }
  function reset(newSession) {
    resetEnrichmentPlot($('resultBars'));
    generation++;
    session = newSession;
    active = term = null;
    inPlot = false;
    offset = 0;
    lastScope = '';
    requested = '';
    sourceKey = '';
    matches.clear();
    records.clear();
    for (const d of session?.storedGsea || []) records.set(d.id, { ...d, origin: 'stored' });
    $('resultFeedback').textContent = '';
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
    $('resultTerm').replaceChildren(...visible.map((r) => new Option(r.label, r.id)));
    if (term) $('resultTerm').value = term.id;
  }
  async function choose(id, rowId) {
    const epoch = ++generation;
    if (!id) {
      requested = '';
      active = term = null;
      inPlot = false;
      refresh();
      return;
    }
    requested = id;
    $('resultSet').value = id;
    try {
      const record = await loadRecord(id);
      if (epoch !== generation) return;
      active = record;
      matches = new Map((record.sets || []).map((s) => [s.id, s]));
      order = [...record.rows].sort(byRank);
      $('resultSearch').value = '';
      $('resultFeedback').textContent = '';
      setTerms(rowId);
      inPlot = true;
      activate();
      refresh();
    } catch (e) {
      if (epoch === generation) {
        requested = '';
        refresh();
        $('measurementStatus').textContent = e.message;
      }
    }
  }
  function add(record) {
    const { visits = [], fieldScope } = record;
    const appeared = {
      ...record,
      scope: {
        population: record.populationLabel,
        arm: record.armLabel,
        baseline: visits[0],
        followup: visits[1],
        field: fieldScope?.column,
        fieldValue: fieldScope?.label,
        collection: record.collectionLabel
      }
    };
    records.set(appeared.id, appeared);
    sourceKey = '';
    return choose(appeared.id);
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
    $('resultTerm').value = row.id;
    $('resultFeedback').textContent = '';
    offset = Math.floor(visible.indexOf(row) / pageSize) * pageSize;
    refresh();
  }
  function paintPlot() {
    const table = visible.slice(offset, offset + pageSize);
    $('resultSource').textContent = active.origin === 'stored' ? 'Recorded in H5AD' : 'Computed in atlas';
    $('resultPlotTitle').textContent = active.collectionLabel || active.label || 'Gene set enrichment';
    $('resultScope').textContent = scopeName(active);
    renderEnrichmentPlot($('resultBars'), {
      records: choices(),
      record: active,
      rows: table,
      selectedId: term?.id,
      onSelect: pickTerm,
      loadRecord,
      onRecordSelect: (id, rowId) => void choose(id, rowId)
    });
    $('resultRange').textContent = visible.length
      ? offset + 1 + '–' + (offset + table.length) + ' of ' + visible.length.toLocaleString() + ' pathways'
      : 'No matching pathways';
    $('resultPrev').disabled = offset === 0;
    $('resultNext').disabled = offset + pageSize >= visible.length;
  }
  function render(state, scopeKey) {
    if (lastScope && lastScope !== scopeKey && active) {
      generation++;
      requested = '';
      active = term = null;
      inPlot = false;
    }
    lastScope = scopeKey;
    const show = state.layer === 'pathway';
    const all = choices(),
      has = Boolean(active && show);
    $('resultsControls').hidden = !show || !all.length;
    $('resultList').hidden = !has;
    document.body.classList.toggle('has-result-terms', has);
    document.body.classList.toggle('show-result-plot', has && inPlot);
    $('resultProjection').hidden = !(has && inPlot);
    $('studyStats').hidden = Boolean(has && inPlot);
    $('resultStats').hidden = !(has && inPlot);
    if (has && inPlot) {
      const scope = active.scope || {};
      $('resultHeaderScope').textContent =
        [scope.population, scope.arm].filter(Boolean).join(' · ') || 'Recorded GSEA results';
      $('resultHeaderTerms').textContent = active.rows.length.toLocaleString();
      const count = active.contrast?.participants;
      $('resultHeaderPeopleWrap').hidden = !Number.isInteger(count);
      $('resultHeaderPeople').textContent = Number.isInteger(count) ? count.toLocaleString() : '';
      $('resultHeaderVisits').textContent =
        scope.contrast || [scope.baseline, scope.followup].filter(Boolean).join(' → ') || 'Unspecified';
    }
    const ids = JSON.stringify(all.map((r) => r.id));
    if (sourceKey !== ids) {
      sourceKey = ids;
      $('resultSet').replaceChildren(
        new Option('Selected gene sets', ''),
        ...all.map(
          (r) => new Option((r.origin === 'stored' ? 'H5AD · ' : 'GSEA · ') + (r.label || scopeName(r)), r.id)
        )
      );
    }
    $('resultSet').value = requested;
    if (!has) return;
    $('resultRecordScope').textContent = scopeName(active) + (active.path ? ' · ' + active.path : '');
    const metrics = [['NES', term?.nes]];
    if (Number.isFinite(term?.fdr)) metrics.push(['FDR', term.fdr]);
    else if (Number.isFinite(term?.adjustedP))
      metrics.push([active.adjustedPLabel || 'Adjusted P', term.adjustedP]);
    if (Number.isFinite(term?.pValue)) metrics.push(['Nominal P', term.pValue]);
    $('resultNumbers').textContent = term ? metrics.map(([k, v]) => k + ' ' + fmt(v)).join('  ·  ') : '';
    const set = definition();
    const canMap = Boolean(set && session?.allGenes?.length);
    $('plotCellScore').disabled = !canMap;
    $('plotCellScore').title = canMap
      ? 'Measure the selected gene set in the H5AD expression matrix'
      : 'A measured expression matrix and a matching full gene-set definition are required.';
    $('plotEnrichment').setAttribute('aria-pressed', String(inPlot));
    $('plotCellScore').setAttribute('aria-pressed', String(!inPlot));
    if (inPlot) paintPlot();
  }
  $('resultSearch').oninput = () => {
    if (active) {
      setTerms(term?.id);
      inPlot = true;
      refresh();
    }
  };
  $('resultSet').onchange = (e) => void choose(e.target.value);
  $('resultTerm').onchange = (e) => pickTerm(e.target.value);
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
    inPlot = true;
    refresh();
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
      onMeasure(result, selection);
      $('resultFeedback').textContent =
        'Cell score uses ' +
        result.feature.memberCount +
        ' measured members of ' +
        set.label +
        (set.source ? ' · ' + set.source : '') +
        '.';
      refresh();
    } catch (e) {
      if (epoch === generation) $('resultFeedback').textContent = e.message;
    }
  };
  $('redoEnrichment').onclick = () => active && onRedo(active);
  return {
    reset,
    render,
    add,
    choose,
    choices,
    active: () => active,
    selectedTerm: () => term?.id,
    terms: () => visible,
    pickTerm,
    plotting: () => Boolean(active && inPlot),
    exit() {
      generation++;
      requested = '';
      active = term = null;
      inPlot = false;
    }
  };
}
