import { reportedNominal, permutationDetails } from './gsea-statistics.js';
// Inspect recorded enrichment before mapping observations or opening a matrix.
import { groupSavedContrasts, savedContrast } from './result-contrast.js';
import { getEnrichmentPlotState, renderEnrichmentPlot, resetEnrichmentPlot, restoreEnrichmentPlotState } from './enrichment-plots.js';

export function createImportedResults() {
  const dialog = document.createElement('dialog');
  dialog.className = 'im-dialog im-records';
  dialog.setAttribute('aria-labelledby', 'im-record-title');
  dialog.innerHTML = `
    <div class="im-head"><h2 id="im-record-title">Stored GSEA results</h2><button type="button" aria-label="Close stored results">×</button></div>
    <p class="im-origin"></p>
    <label>Saved contrast<select class="im-record-contrast"></select></label>
    <label>Pathway<select class="im-record-term"></select></label>
    <p class="im-record-scope"></p>
    <strong class="im-record-stat" role="status"></strong>
    <div class="im-record-plot"></div>
    <div class="im-pages"><button type="button" data-step="-1">Previous pathways</button><span class="im-record-page"></span><button type="button" data-step="1">Next pathways</button></div>`;
  document.body.append(dialog);
  const el = selector => dialog.querySelector(selector);
  const contrast = el('.im-record-contrast'), select = el('.im-record-term'), plot = el('.im-record-plot'), status = el('.im-record-stat');
  const pages = el('.im-pages'), previous = el('[data-step="-1"]'), next = el('[data-step="1"]');
  const pageSize = 12;
  let session, active, term, offset, generation = 0;
  function remember() {
    if (!session || !active || !term) return;
    const view = {recordId: active.id, termId: term, contrastFilter: contrast.value, plot: getEnrichmentPlotState(plot)};
    const signature = JSON.stringify(view);
    if (session.lastView !== signature) {
      session.lastView = signature;
      session.onViewChange?.(view);
    }
  }
  for (const event of ['click', 'change', 'input', 'keyup']) {
    dialog.addEventListener(event, () => queueMicrotask(remember));
  }
  async function load(source, id) {
    if (!source.cache.has(id)) {
      source.cache.set(id, source.read(id).then(table => ({...source.byId.get(id), ...table})).catch(e => {
        source.cache.delete(id);
        throw e;
      }));
    }
    return source.cache.get(id);
  }
  function render() {
    const source = session;
    const row = active.rows.find(r => r.id === term);
    const key = savedContrast(active).key;
    if (contrast.value && contrast.value !== key) chooseGroup(key);
    select.value = JSON.stringify([active.id, term]);
    const scope = active.scope || {};
    el('.im-record-scope').textContent = [active.label, active.path,
      scope.population, savedContrast(active).label
    ].filter(Boolean).join(' · ');
    const nominal = reportedNominal(row, active.parameters);
    const values = [
      ['ES', row?.es], ['NES', row?.nes], ['FDR', row?.fdr],
      [active.adjustedPLabel || 'Adjusted P', row?.adjustedP], [nominal.label, nominal.value]
    ].filter(([, value]) => Number.isFinite(value));
    const statistics = values.map(([name, value]) => name + ' ' + Number(value.toPrecision(4)));
    for (const [name, value] of permutationDetails(row, active.parameters)) statistics.push(name + ' ' + value);
    status.textContent = statistics.join('  ·  ') || 'No recorded statistic for this pathway.';
    const end = Math.min(offset + pageSize, active.rows.length);
    pages.hidden = !active.rows.length;
    previous.disabled = !offset;
    next.disabled = end >= active.rows.length;
    el('.im-record-page').textContent = (offset + 1) + '–' + end + ' of ' + active.rows.length.toLocaleString();
    renderEnrichmentPlot(plot, {
      records: contrast.value ? source.groups.get(contrast.value).records : source.records, record: active, rows: active.rows.slice(offset, end), selectedId: term,
      loadRecord: id => load(source, id), onSelect: id => choose(active.id, id), onRecordSelect: choose
    });
    remember();
  }
  async function choose(id, rowId) {
    if (!session) return;
    const revision = ++generation;
    status.textContent = 'Reading stored result…';
    if (id !== active?.id) {
      plot.hidden = pages.hidden = true;
      el('.im-record-scope').textContent = '';
    }
    try {
      const record = await load(session, id);
      if (revision !== generation) return;
      active = record;
      plot.hidden = false;
      const i = Math.max(0, record.rows.findIndex(row => row.id === rowId));
      term = record.rows[i]?.id;
      offset = pageSize * Math.floor(i / pageSize);
      render();
      return true;
    } catch (e) {
      if (revision !== generation) return;
      resetEnrichmentPlot(plot);
      pages.hidden = true;
      el('.im-record-scope').textContent = '';
      status.textContent = e.message;
    }
  }
  function chooseGroup(key) {
    const options = document.createDocumentFragment();
    for (const record of key ? session.groups.get(key)?.records || [] : [...session.groups.values()].flatMap(g => g.records)) {
      const group = document.createElement('optgroup');
      group.label = record.label + (record.path ? ' · ' + record.path : '');
      for (const row of record.terms) group.append(new Option(row.label, JSON.stringify([record.id, row.id])));
      options.append(group);
    }
    select.replaceChildren(options);
    contrast.value = key;
  }
  contrast.onchange = () => {
    chooseGroup(contrast.value);
    if (select.value) void choose(...JSON.parse(select.value));
  };
  select.onchange = () => { if (select.value) void choose(...JSON.parse(select.value)); };
  for (const button of [previous, next]) button.onclick = () => {
    const index = offset + Number(button.dataset.step) * pageSize;
    const row = active?.rows[index];
    if (row) void choose(active.id, row.id);
  };
  el('.im-head button').onclick = () => dialog.close();
  dialog.onclose = () => {
    if (dialog.open) return;
    const onClose = session?.onClose;
    generation++;
    session = active = null;
    resetEnrichmentPlot(plot);
    select.replaceChildren();
    onClose?.();
  };
  return async function open(name, records, read, {view, onViewChange, onClose} = {}) {
    const groups = groupSavedContrasts(records);
    session = {records, groups, byId: new Map(records.map(r => [r.id, r])), cache: new Map(), read, onClose};
    contrast.replaceChildren(new Option('All saved contrasts', ''), ...[...groups.values()].map(g => new Option(g.label, g.key)));
    chooseGroup(groups.has(view?.contrastFilter) ? view.contrastFilter : '');
    el('.im-origin').textContent = name;
    // Commit the initial record before a fast user selection can supersede
    // the first read and cancel registration of this results-only session.
    contrast.disabled = select.disabled = true;
    dialog.showModal();
    try {
      if (view?.recordId && session.byId.has(view.recordId)) {
        if (!await choose(view.recordId, view.termId)) return false;
        restoreEnrichmentPlotState(plot, view.plot);
      } else if (!select.value || !await choose(...JSON.parse(select.value))) return false;
    } finally {
      contrast.disabled = select.disabled = false;
    }
    if (session) {
      session.onViewChange = onViewChange;
      session.lastView = null;
      remember();
    }
    return true;
  };
}
