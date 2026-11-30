import { contrastFieldsMarkup, createContrastForm } from './gsea-contrast-form.js';
import { nominalMethod, reportedNominal, permutationDetails } from './gsea-statistics.js';
import { groupSavedContrasts } from './result-contrast.js';
import { nativeGseaGroup } from './population-scope.js';
import { createGseaProgress } from './import-progress.js';
import { getRecordCurve } from './preranked-gsea.js';
import { CATALOG_COLLECTIONS, MSIGDB_RELEASE, collectionDigest, loadCollection, parseGMT } from './pathway-catalog.js';

const format = new Intl.NumberFormat('en-US');
const pageSize = 25;
const finite = Number.isFinite;
const count = (n) => (finite(n) ? format.format(n) : 'n/a');
const fixed = (n, digits = 2) => (finite(n) ? n.toFixed(digits) : 'n/a');
const signed = (n) => (finite(n) ? (n > 0 ? '+' : '') + n.toFixed(2) : 'n/a');
const probability = (n) =>
  !finite(n) ? 'n/a' : n === 0 ? '0 observed' : n < 0.001 ? n.toExponential(1) : n.toFixed(3);
const friendly = (label) => String(label).replaceAll('_', ' ');
const byFdr = (a, b) =>
  (a.fdr ?? Infinity) - (b.fdr ?? Infinity) ||
  Math.abs(b.nes ?? 0) - Math.abs(a.nes ?? 0) ||
  a.label.localeCompare(b.label);
const byScore = (a, b) => Math.abs(b.nes ?? 0) - Math.abs(a.nes ?? 0) || byFdr(a, b);
function elem(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function button(text, className) {
  const b = elem('button', text, className);
  b.type = 'button';
  return b;
}
function tsvValue(value) {
  if (value == null) return '';
  if (typeof value === 'number') return finite(value) ? String(value) : '';
  const s = String(value).replace(/[\n\r\t]/g, ' ');
  return /^[=+@-]/.test(s) ? "'" + s : s;
}
function download(result, context, collection) {
  const contrast = result.contrast;
  const params = result.parameters;
  const header = [
    'study',
    'population',
    'analysis_scope',
    'group',
    'reference_visit',
    'comparison_visit',
    'contrast_field',
    'reference_level',
    'comparison_level',
    'participant_design',
    'at_visit',
    'participants',
    'reference_participants',
    'comparison_participants',
    'collection',
    'collection_release',
    'collection_sha256',
    'null_model',
    'nominal_method',
    'requested_permutations',
    'executed_permutations',
    'exact',
    'seed',
    'min_matched',
    'max_matched',
    'weight',
    'precomputed',
    'paired_participants',
    'reference_cells',
    'comparison_cells',
    'ranked_genes',
    'expression_unit',
    'rank_statistic',
    'pathway_id',
    'pathway',
    'source',
    'matched_genes',
    'source_genes',
    'ES',
    'NES',
    'nominal_p',
    'sampled_tail_fraction',
    'nominal_hits',
    'nominal_denominator',
    'FDR',
    'fdr_null_hits',
    'fdr_null_denominator',
    'fdr_observed_hits',
    'fdr_observed_denominator',
    'peak_rank',
    'leading_edge'
  ];
  const prefix = [
    context.studyTitle,
    context.populationLabel,
    context.analysisScope,
    context.armLabel,
    ...(context.contrastSpec?.kind && context.contrastSpec.kind !== 'visit' ? [null, null] : context.visits),
    context.contrastSpec?.field ?? context.mapping?.visit,
    context.contrastSpec?.reference ?? context.visits[0],
    context.contrastSpec?.comparison ?? context.visits[1],
    context.contrastSpec?.design ?? 'paired',
    context.contrastSpec?.atVisit,
    contrast.participants,
    contrast.participantCounts?.reference ?? contrast.participants,
    contrast.participantCounts?.comparison ?? contrast.participants,
    collection,
    context.collectionRelease,
    context.collectionSha256,
    params.nullModel,
    nominalMethod(params),
    params.requestedPermutations ?? params.permutations,
    params.permutations,
    Boolean(params.exact),
    params.seed,
    params.minSize,
    params.maxSize,
    params.weight,
    Boolean(result.precomputed),
    context.contrastSpec?.design === 'independent' ? null : contrast.participants,
    contrast.visitCells.pre,
    contrast.visitCells.post,
    contrast.rankedGenes,
    contrast.unit,
    contrast.method
  ];
  const lines = [header.join('\t')];
  for (const row of result.rows) {
    const nominal = reportedNominal(row, params);
    lines.push(
      [
        ...prefix,
        row.id,
        row.label,
        row.source,
        row.matchedSize,
        row.sourceSize,
        row.es,
        row.nes,
        nominal.legacy ? null : nominal.value,
        nominal.legacy ? nominal.value : null,
        row.nominalHits,
        row.nominalDenominator,
        row.fdr,
        row.fdrNullHits,
        row.fdrNullDenominator,
        row.fdrObservedHits,
        row.fdrObservedDenominator,
        row.peakRank,
        row.leadingEdge?.join(';')
      ]
        .map(tsvValue)
        .join('\t')
    );
  }
  const url = URL.createObjectURL(
    new Blob([lines.join('\n') + '\n'], { type: 'text/tab-separated-values;charset=utf-8' })
  );
  const a = elem('a');
  a.href = url;
  a.download =
    'sctrial-gsea-' +
    [context.populationLabel, context.contrastSpec?.field, context.contrastSpec?.comparison,
     context.contrastSpec?.reference, context.contrastSpec?.atVisit].filter(Boolean).join('-')
      .replace(/[^a-z0-9._-]+/gi, '_')
      .slice(0, 80) +
    '.tsv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function plotCurve(canvas, curve) {
  const n = curve.running.length;
  if (!n || !canvas.clientWidth) return;
  const w = canvas.clientWidth,
    h = 160,
    dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const left = 43,
    right = w - 14,
    top = 12,
    bottom = h - 43;
  let limit = 0;
  for (const v of curve.running) limit = Math.max(limit, Math.abs(v));
  if (!(limit > 0)) limit = 1;
  const x = (rank) => left + ((right - left) * rank) / n;
  const y = (value) => (top + bottom) / 2 - ((bottom - top) * value) / (2 * limit);
  ctx.font = '12px Inter,system-ui,sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const tick of [limit, 0, -limit]) {
    ctx.strokeStyle = tick === 0 ? '#64828b' : '#2a414a';
    ctx.beginPath();
    ctx.moveTo(left, y(tick));
    ctx.lineTo(right, y(tick));
    ctx.stroke();
    ctx.fillStyle = '#a8bbc1';
    ctx.fillText(tick === 0 ? '0' : tick.toFixed(2), left - 5, y(tick));
  }
  const color = curve.es >= 0 ? '#72ecc5' : '#f3ad8e';
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x(0), y(0));
  for (let i = 0; i < n; i++) ctx.lineTo(x(i + 1), y(curve.running[i]));
  ctx.stroke();
  ctx.fillStyle = color;
  for (const pos of curve.hits) ctx.fillRect(x(pos + 1), bottom + 6, 1, 8);
  if (finite(curve.peakRank) && curve.peakRank >= 0 && curve.peakRank <= n) {
    const peakX = x(curve.peakRank);
    ctx.fillStyle = '#edf8f5';
    ctx.beginPath();
    ctx.arc(peakX, y(curve.es), 3.1, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.fillStyle = '#a8bbc1';
  ctx.textAlign = 'left';
  ctx.fillText('1', left, h - 12);
  ctx.textAlign = 'center';
  ctx.fillText('Gene rank', (left + right) / 2, h - 12);
  ctx.textAlign = 'right';
  ctx.fillText(count(n), right, h - 12);
  canvas.setAttribute(
    'aria-label',
    'Running enrichment score across ' +
      count(n) +
      ' ranked genes. Peak score ' +
      fixed(curve.es, 3) +
      ' at rank ' +
      count(curve.peakRank) +
      '. ' +
      count(curve.hits.length) +
      ' matched genes.'
  );
}
const markup = `
  <div class="gs-head"><div><h2 id="gsTitle">Gene set enrichment</h2><p data-gs="scope"></p></div><button type="button" data-gs="close" aria-label="Close GSEA">×</button></div>
  <div data-gs="progressCard"></div>
  <section class="gs-methods" data-gs="stored" hidden><h3>Available GSEA results</h3><div data-gs="storedItems"></div></section>
  <form class="gs-form" data-gs="form">
    <fieldset class="gs-scope-fields" data-gs="scopeFields">
      <legend class="sr">Analysis scope</legend>
      ${contrastFieldsMarkup}
      <label>Analysis scope<select data-gs="analysisScope">
        <option value="cellType">By cell type</option>
        <option value="overall">Overall · all cells</option>
        <option value="both">Overall and by cell type</option>
      </select></label>
      <details class="gs-pop-picker" data-gs="populationPicker"><summary data-gs="populationSummary">Choose cell types</summary>
        <div class="gs-pop-tools"><input type="search" data-gs="populationSearch" aria-label="Search cell types" placeholder="Search cell types">
          <button type="button" data-gs="clearSelected">Clear selection</button></div>
        <div class="gs-pop-list" data-gs="populationList" role="group" aria-label="Cell types to analyze"></div>
      </details>
      <button class="gs-select-all" type="button" data-gs="selectAll">Select all cell types</button>
      <p class="gs-scope-help" data-gs="scopeHelp"></p>
    </fieldset>
    <label>Gene set collection<select data-gs="collection" required></select></label>
    <label>Null model<select data-gs="model"><option value="paired">Paired visit swaps</option><option value="preranked">Size-matched gene sets</option></select></label>
    <button type="button" data-gs="minimize" hidden>Run in background</button>
    <button data-gs="run" type="submit">Run GSEA</button>
    <label class="gs-local" data-gs="localWrap" hidden>Local GMT file<input type="file" data-gs="localFile" accept=".gmt,.txt"></label>
    <details class="gs-settings" data-gs="settings"><summary>Analysis settings</summary>
      <fieldset data-gs="parameters"><legend class="sr">Enrichment parameters</legend>
        <label>Permutation budget<input type="number" required min="2" max="4294967295" step="1" data-gs="permutations" value="1000"></label>
        <label>Random seed<input type="number" required min="0" max="4294967295" step="1" data-gs="seed" value="1729"></label>
        <label>Minimum matched genes<input type="number" required min="1" step="1" data-gs="minSize" value="15"></label>
        <label>Maximum matched genes<input type="number" required min="1" step="1" data-gs="maxSize" value="500"></label>
        <label>Weight exponent<select data-gs="weight"><option value="0">0 (unweighted)</option><option value="1" selected>1</option><option value="1.5">1.5</option><option value="2">2</option></select></label>
      </fieldset>
    </details>
  </form>
  <p class="gs-method-hint" data-gs="hint"></p><button type="button" class="gs-remap" data-gs="remap" hidden>Change study settings</button>
  <p data-gs="progress" class="gs-status" role="status" aria-live="polite"></p>
  <section class="gs-batch" data-gs="batch" aria-label="GSEA analysis runs" hidden>
    <h3>Analysis runs</h3><ol data-gs="batchList"></ol>
  </section>
  <div class="gs-result" data-gs="result" hidden>
    <div class="gs-result-head"><div><h3>Top pathways</h3><p data-gs="cohort"></p></div><div class="gs-result-actions"><button type="button" data-gs="view" hidden>View in Pathways</button><button type="button" data-gs="export">Download TSV</button><button type="button" data-gs="saveStudy">Download updated H5AD</button></div></div>
    <div class="gs-plot-choices" role="group" aria-label="Explore enrichment plots"><button type="button" data-plot="bar">Bar plot</button><button type="button" data-plot="heatmap">Heatmap</button><button type="button" data-plot="curve">GSEA curve</button></div>
    <p data-gs="discoveries" class="gs-discoveries"></p>
    <div class="gs-charts" data-gs="charts"></div>
    <p class="gs-caption">Bars show the largest absolute normalized enrichment scores (NES) within each direction.</p>
    <section class="gs-detail" data-gs="detail" aria-label="Selected pathway"></section>
    <details class="gs-table-section" data-gs="tableSection"><summary data-gs="tableTitle">All tested pathways</summary>
      <div class="gs-table-controls"><input type="search" data-gs="search" aria-label="Search tested pathways" placeholder="Find a tested pathway"><label>Order by <select data-gs="order"><option value="fdr">FDR</option><option value="nes">Absolute NES</option></select></label></div>
      <div class="gs-table-scroll"><table><thead><tr><th scope="col">Gene set</th><th scope="col">NES</th><th scope="col">FDR</th><th scope="col" title="Matched genes / genes in the source set">Coverage</th></tr></thead><tbody data-gs="table"></tbody></table></div>
      <div class="gs-paging"><button type="button" data-gs="prev">Previous</button><span data-gs="page"></span><button type="button" data-gs="next">Next</button></div>
    </details>
    <details class="gs-methods"><summary>Analysis details</summary><p data-gs="method"></p><p data-gs="coverage"></p><a href="https://docs.gsea-msigdb.org/GSEA/GSEA_User_Guide/" target="_blank" rel="noopener noreferrer">GSEA User Guide ↗</a></details>
  </div>`;

export function createGseaView({ run, onComplete, onView, onDownloadH5ad }) {
  const dialog = elem('dialog', null, 'gsea-view');
  dialog.setAttribute('aria-labelledby', 'gsTitle');
  dialog.innerHTML = markup;
  document.body.append(dialog);
  const ui = Object.fromEntries(
    [...dialog.querySelectorAll('[data-gs]')].map((node) => [node.dataset.gs, node])
  );
  const bar = document.getElementById('gseaJob');
  const job = Object.fromEntries([...bar.querySelectorAll('[data-job]')].map(el => [el.dataset.job, el]));
  const workProgress = createGseaProgress(ui.progressCard, ({ title, percent, scope, position, announce }) => {
    job.scope.textContent = ['GSEA', position, scope].filter(Boolean).join(' · ');
    job.stage.textContent = title + (percent == null ? '' : ' · ' + percent + '%');
    job.progress.hidden = false;
    if (percent == null) job.progress.removeAttribute('value');
    else job.progress.value = percent;
    if (announce && !bar.hidden) job.announcement.textContent = job.scope.textContent + '. ' + job.stage.textContent;
  });
  function showRunDetails() {
    bar.hidden = true;
    if (!dialog.open) dialog.showModal();
    if (result && selected) void detail(selected);
  }
  job.details.onclick = showRunDetails;
  job.dismiss.onclick = () => { bar.hidden = true; };
  let context,
    result,
    choiceLabel,
    selected,
    pending,
    curve,
    detailGeneration = 0,
    offset = 0,
    matches = [],
    record,
    previousCollection,
    completedInScope = false;
  const selectedPopulations = new Set();
  let populationOptions = [],
    batch = [],
    followBatch = true,
    scopeBeforePopulation = null;
  function selectedScopes() {
    const mode = ui.analysisScope.value;
    const types = populationOptions
      .filter((p) => selectedPopulations.has(p.id))
      .map((p) => ({ analysisScope: 'cellType', population: p.id, populationLabel: p.label }));
    if (mode !== 'overall' && !types.length) return [];
    const overall = { analysisScope: 'overall', population: null, populationLabel: 'Overall' };
    if (mode === 'overall') return [overall];
    return mode === 'both' ? [overall, ...types] : types;
  }
  function scopeTitle(scope) {
    return scope.analysisScope === 'overall' ? 'Overall · all cells' : 'Cell type · ' + scope.populationLabel;
  }
  function contrastText(current) {
    const spec = current.contrastSpec;
    if (!spec || spec.kind === 'visit') return current.visits.join(' → ');
    return [spec.field, spec.comparison && spec.reference ? spec.comparison + ' vs ' + spec.reference : '',
      spec.atVisit ? 'Visit ' + spec.atVisit : ''].filter(Boolean).join(' · ');
  }
  function participantSummary(saved) {
    const c = saved.contrast;
    if (saved.contrastSpec?.design !== 'independent') return count(c.participants) + ' paired participants';
    return count(c.participantCounts.reference) + ' reference and ' +
      count(c.participantCounts.comparison) + ' comparison participants';
  }
  function scopeOptions() {
    const selected = populationOptions.filter((p) => selectedPopulations.has(p.id));
    ui.populationSummary.textContent =
      selected.length === 1
        ? selected[0].label + ' · Change cell types'
        : selected.length
          ? count(selected.length) + ' cell types selected'
          : 'Choose cell types';
    const comparesTypes = context.contrastSpec?.kind === 'obs' && context.contrastSpec.field === context.mapping?.population;
    if (comparesTypes) {
      scopeBeforePopulation ??= ui.analysisScope.value;
      ui.analysisScope.value = 'overall';
    } else if (scopeBeforePopulation != null) {
      ui.analysisScope.value = scopeBeforePopulation;
      scopeBeforePopulation = null;
    }
    ui.analysisScope.disabled = comparesTypes;
    const mode = ui.analysisScope.value;
    const scopes = selectedScopes();
    const subject =
      scopes.length === 1
        ? scopeTitle(scopes[0])
        : scopes.length
          ? count(scopes.length) + ' selected analyses'
          : 'Choose cell types';
    ui.scope.textContent = [
      subject,
      context.inspectedParticipant && 'Participant ' + context.inspectedParticipant,
      context.armLabel,
      contrastText(context),
      context.mapping?.layer,
      context.mapping?.normalization
    ]
      .filter(Boolean)
      .join(' · ');
    ui.selectAll.title =
      'Run a separate GSEA for each of the ' + count(populationOptions.length) + ' mapped cell types';
    ui.selectAll.hidden = !populationOptions.length || comparesTypes;
    ui.selectAll.disabled = mode !== 'overall' && selected.length === populationOptions.length;
    ui.populationPicker.hidden = mode === 'overall';
    ui.scopeHelp.textContent = comparesTypes
      ? 'Each participant contributes a separate expression profile for each of the two selected cell types.'
      : mode === 'cellType'
        ? 'Each selected cell type has its own participant-level ranking.'
        : mode === 'overall'
          ? 'Cells are pooled within each participant and contrast level.'
          : 'Overall pools cells within each participant and contrast level. Each selected cell type is tested separately.';
    const query = ui.populationSearch.value.trim().toLowerCase();
    const position = ui.populationList.scrollTop;
    ui.populationList.replaceChildren();
    for (const p of populationOptions.filter((p) => p.label.toLowerCase().includes(query))) {
      const label = elem('label'),
        input = elem('input');
      input.type = 'checkbox';
      input.value = p.id;
      input.checked = selectedPopulations.has(p.id);
      input.onchange = () => {
        if (input.checked) selectedPopulations.add(p.id);
        else selectedPopulations.delete(p.id);
        updateScopes();
        const replacement = Array.from(ui.populationList.querySelectorAll('input')).find(
          (i) => i.value === p.id
        );
        replacement?.focus({ preventScroll: true });
      };
      label.append(input, document.createTextNode(p.label));
      ui.populationList.append(label);
    }
    if (!ui.populationList.childNodes.length)
      ui.populationList.append(elem('span', 'No matching cell types.'));
    ui.populationList.scrollTop = position;
  }
  function updateScopes() {
    completedInScope = false;
    resetResults();
    scopeOptions();
    lock(false);
  }
  const contrastForm = createContrastForm(ui, (next, restoring) => {
    context = next;
    if (restoring) { scopeOptions(); lock(false); }
    else updateScopes();
  });
  function initScopes(next) {
    scopeBeforePopulation = null;
    const choices = [...(next.populations || [])];
    if (next.population != null && !choices.some((p) => p.id === next.population))
      choices.push({ id: next.population, label: next.populationLabel });
    populationOptions = choices;
    selectedPopulations.clear();
    if (next.population != null) selectedPopulations.add(next.population);
    ui.analysisScope.value = next.analysisScope === 'overall' ? 'overall' : 'cellType';
    ui.populationPicker.open = false;
    ui.populationSearch.value = '';
    scopeOptions();
  }
  ui.analysisScope.onchange = updateScopes;
  ui.selectAll.onclick = () => {
    if (ui.analysisScope.value === 'overall') ui.analysisScope.value = 'both';
    for (const p of populationOptions) selectedPopulations.add(p.id);
    updateScopes();
  };
  ui.clearSelected.onclick = () => {
    selectedPopulations.clear();
    updateScopes();
  };
  ui.populationSearch.oninput = () => {
    ui.populationList.scrollTop = 0;
    scopeOptions();
  };
  ui.populationSearch.onkeydown = (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      ui.populationList.querySelector('input')?.focus();
    }
  };
  function showCompleted(item) {
    const saved = item.record;
    if (!saved) return;
    record = saved;
    result = saved;
    choiceLabel = saved.collectionLabel;
    detailGeneration++;
    curve = selected = null;
    ui.detail.replaceChildren();
    ui.search.value = '';
    present();
  }
  function showBatch() {
    ui.batch.hidden = batch.length < 2;
    ui.batchList.replaceChildren();
    if (ui.batch.hidden) return;
    for (const item of batch) {
      const li = elem('li'),
        label = elem('strong', scopeTitle(item));
      li.dataset.status = item.state;
      const line = elem('div');
      line.append(label, elem('span', item.status));
      li.append(line);
      if (item.record) {
        const inspect = button('Inspect');
        inspect.setAttribute('aria-label', 'Inspect ' + scopeTitle(item));
        inspect.setAttribute('aria-pressed', String(item.record.id === record?.id));
        inspect.onclick = () => {
          followBatch = false;
          showCompleted(item);
          showBatch();
        };
        li.append(inspect);
      }
      ui.batchList.append(li);
    }
  }
  function runLabel() {
    const total = selectedScopes().length;
    if (total > 1) return (completedInScope ? 'Redo ' : 'Run ') + count(total) + ' analyses';
    if (completedInScope) return 'Redo GSEA';
    return context?.storedResults?.length ? 'Run new GSEA' : 'Run GSEA';
  }
  function storedTables() {
    const records = context?.availableResults?.() || [];
    ui.stored.hidden = !records.length || typeof context.onOpenStored !== 'function';
    ui.storedItems.replaceChildren();
    if (ui.stored.hidden) return;
    for (const group of groupSavedContrasts(records).values()) {
      const section = elem('details', null, 'gs-history-group');
      section.open = records.length === group.records.length;
      section.append(elem('summary', group.label + ' (' + group.records.length + ')'));
      for (const item of group.records) {
        const button = elem('button', item.menuLabel || item.label);
        button.type = 'button';
        button.dataset.storedId = item.id;
        button.disabled = Boolean(pending);
        const n = item.rowCount ?? item.rows?.length;
        if (Number.isInteger(n)) button.append(document.createTextNode(' · ' + count(n) + ' pathways'));
        button.onclick = () => {
          const open = context.onOpenStored;
          dismiss();
          open(item.id);
        };
        section.append(button);
      }
      ui.storedItems.append(section);
    }
  }
  function restoreRun(previous) {
    stop();
    resetResults();
    if (previous.origin !== 'computed' && !previous.atlasArchive) {
      previousCollection = null;
      completedInScope = false;
      ui.progress.textContent =
        'Choose the contrast, collection and method for a new analysis.';
      return;
    }
    completedInScope = true;
    const settings = previous.parameters || {};
    const original = previous.collectionId;
    if (previous.rerunCollection?.length) {
      previousCollection = {
        id: original,
        label: previous.collectionLabel,
        sets: previous.rerunCollection,
        release: previous.collectionRelease,
        url: previous.collectionUrl,
        sha256: previous.collectionSha256
      };
      ui.collection.querySelector('option[value="previous"]')?.remove();
      ui.collection.append(new Option('Original collection · ' + previous.collectionLabel, 'previous'));
      ui.collection.value = 'previous';
    } else if ([...ui.collection.options].some((o) => o.value === original)) ui.collection.value = original;
    if (Array.from(ui.model.options).some(option => option.value === settings.nullModel)) ui.model.value = settings.nullModel;
    if (Number.isFinite(settings.requestedSeed)) ui.seed.value = String(settings.requestedSeed);
    for (const key of ['seed', 'minSize', 'maxSize', 'weight'])
      if (Number.isFinite(settings[key])) ui[key].value = String(settings[key]);
    const budget = settings.requestedPermutations ?? settings.permutations;
    if (Number.isInteger(budget)) ui.permutations.value = String(budget);
    ui.settings.open = true;
  }
  function snapshot(completed, args, library, id) {
    const { studyTitle, arm, armLabel, fieldScope, visits } = context;
    const { analysisScope, population, populationLabel } = args;
    const ids = new Set(completed.rows.map((row) => row.id));
    const definitions = library.filter((set) => ids.has(set.id));
    const label = [scopeTitle(args), armLabel, contrastText(context), choiceLabel].filter(Boolean).join(' · ');
    const known = id === 'previous' ? previousCollection.id : id;
    const official = id === 'previous' ? previousCollection : CATALOG_COLLECTIONS.find(entry =>
      entry.id === known || (known === 'active' && library[0]?.id.startsWith(entry.id + ':') &&
        library.every(set => set.id.startsWith(entry.id + ':'))));
    return {
      id: 'gsea-' + (crypto.randomUUID?.() || Array.from(crypto.getRandomValues(new Uint32Array(4)), n =>
        n.toString(16).padStart(8, '0')).join('')),
      completedAt: new Date().toISOString(),
      engineVersion: 'sctrial-atlas-gsea/2',
      origin: 'computed',
      label,
      studyTitle,
      mapping: context.mapping,
      contrastSpec: {...args.contrastSpec},
      armValue: args.armValue,
      analysisScope,
      population: analysisScope === 'overall' ? null : (completed.contrast?.population ?? population),
      populationLabel,
      arm,
      armLabel,
      fieldScope: fieldScope ? { ...fieldScope } : null,
      visits: [...visits],
      collectionId: known,
      collectionLabel: choiceLabel,
      collectionRelease: id === 'previous' ? previousCollection.release : official ? MSIGDB_RELEASE : null,
      collectionUrl: official?.url,
      collectionSha256: args.collectionSha256 ?? official?.sha256,
      parameters: { ...completed.parameters, nullModel: args.nullModel, requestedSeed: args.seed },
      contrast: completed.contrast,
      audit: completed.audit,
      rows: completed.rows,
      ranking: completed.ranking,
      sets: definitions,
      rerunCollection: library,
      precomputed: Boolean(completed.precomputed)
    };
  }
  ui.view.onclick = () => {
    if (!record) return;
    dismiss();
    onView(record.id, selected?.id);
  };
  for (const button of dialog.querySelectorAll('[data-plot]')) {
    button.onclick = () => {
      if (!record) return;
      dismiss();
      onView(record.id, selected?.id, button.dataset.plot);
    };
  }
  ui.saveStudy.onclick = () => {
    dismiss();
    onDownloadH5ad();
  };
  const resize = new ResizeObserver(() => {
    const canvas = ui.detail.querySelector('canvas');
    if (canvas && curve) plotCurve(canvas, curve);
  });
  resize.observe(ui.detail);
  function stop() {
    workProgress.finish();
    if (pending) {
      pending.abort();
      for (const item of batch) {
        if (item.state === 'running') { item.state = 'canceled'; item.status = 'Canceled'; }
        if (item.state === 'queued') { item.state = 'skipped'; item.status = 'Not run'; }
      }
      showBatch();
    }
    pending = null;
    detailGeneration++;
  }
  function choices() {
    const active = context.library || [];
    ui.collection.replaceChildren();
    if (active.length)
      ui.collection.append(new Option('Study library · ' + count(active.length) + ' gene sets', 'active'));
    for (const [species, name] of [
      ['Hs', 'Human'],
      ['Mm', 'Mouse']
    ]) {
      const group = elem('optgroup');
      group.label = name + ' MSigDB';
      for (const item of CATALOG_COLLECTIONS.filter((row) => row.species === species)) {
        const label =
          item.code === 'msigdb' ? 'All ' + name.toLowerCase() + ' sets' : name + ' · ' + item.label;
        group.append(new Option(label + ' (' + count(item.count) + ')', item.id));
      }
      ui.collection.append(group);
    }
    ui.collection.append(new Option('Open a local GMT file…', 'local'));
    if (context.demo) {
      ui.collection.value = 'Hs:h.all';
      return;
    }
    const species = context.species || (active[0]?.id || '').match(/^(Hs|Mm):/)?.[1];
    const hallmark = species === 'Mm' ? 'Mm:mh.all' : species === 'Hs' ? 'Hs:h.all' : '';
    ui.collection.value = active.length ? 'active' : hallmark;
    if (!ui.collection.value) {
      ui.collection.prepend(new Option('Choose a species and collection', '', true, true));
      ui.collection.value = '';
    }
  }
  function hint() {
    const paired = ui.model.value === 'paired';
    const entry = CATALOG_COLLECTIONS.find((row) => row.id === ui.collection.value);
    const unavailable = context?.demo
      ? 'Open an H5AD to compute enrichment from its participant profiles.'
      : context?.unavailableReason;
    ui.localWrap.hidden = ui.collection.value !== 'local';
    ui.remap.hidden = context?.demo ? !context?.openH5ad : !context?.editStudy;
    ui.remap.textContent = context?.demo ? 'Open H5AD' : 'Change study settings';
    const explanation = paired
      ? 'The two levels are swapped within participants. All assignments are enumerated when the permutation budget permits.'
      : ui.model.value === 'independent'
        ? 'Group labels are permuted across participants while preserving group sizes.'
        : 'Size-matched gene sets test enrichment conditional on the observed participant-level ranking.';
    ui.hint.textContent =
      unavailable ||
      explanation + (entry && !entry.bundled ? ' Downloads public definitions from Broad Institute.' : '');
    ui.run.disabled = Boolean(
      unavailable || !contrastForm.ready || !selectedScopes().length || !ui.collection.value || (ui.collection.value === 'local' && !ui.localFile.files.length)
    );
  }
  function lock(busy) {
    dialog.classList.toggle('gs-running', busy);
    ui.scopeFields.disabled = ui.collection.disabled = ui.model.disabled = ui.parameters.disabled = ui.localFile.disabled = busy;
    ui.remap.disabled = busy;
    for (const b of [ui.view, ui.saveStudy, ...dialog.querySelectorAll('[data-plot], [data-stored-id]')]) b.disabled = busy;
    ui.minimize.hidden = !busy;
    ui.close.setAttribute('aria-label', busy ? 'Minimize GSEA' : 'Close GSEA');
    ui.form.setAttribute('aria-busy', String(busy));
    ui.run.type = busy ? 'button' : 'submit';
    ui.run.textContent = busy ? 'Cancel run' : runLabel();
    if (!busy) hint();
    else ui.run.disabled = false;
  }
  function resetResults() {
    workProgress.finish();
    result = null;
    record = null;
    ui.view.hidden = true;
    batch = [];
    followBatch = true;
    showBatch();
    selected = null;
    curve = null;
    detailGeneration++;
    ui.result.hidden = true;
    ui.tableSection.open = false;
    ui.search.value = '';
    ui.order.value = 'fdr';
    ui.detail.replaceChildren();
    ui.charts.replaceChildren();
    ui.table.replaceChildren();
    ui.progress.textContent = '';
  }
  function syncSelection() {
    for (const el of dialog.querySelectorAll('button[data-set-id]')) {
      el.setAttribute('aria-pressed', String(el.dataset.setId === selected?.id));
    }
  }
  async function detail(row) {
    const token = ++detailGeneration;
    selected = row;
    curve = null;
    syncSelection();
    const title = elem('h4', friendly(row.label));
    title.title = row.label;
    const facts = elem('dl', null, 'gs-facts');
    const nominal = reportedNominal(row, record.parameters);
    for (const [key, value] of [
      ['NES', signed(row.nes)],
      ['Estimated FDR', probability(row.fdr)],
      [nominal.label, probability(nominal.value)],
      ...permutationDetails(row, record.parameters),
      ['Matched genes', count(row.matchedSize) + ' / ' + count(row.sourceSize)]
    ]) {
      const item = elem('div');
      item.append(elem('dt', key), elem('dd', value));
      facts.append(item);
    }
    const edge = elem('details', null, 'gs-edge');
    edge.append(
      elem('summary', count(row.leadingEdge?.length || 0) + ' leading-edge genes'),
      elem('p', (row.leadingEdge || []).join(', ') || 'No leading-edge genes reported.')
    );
    ui.detail.replaceChildren(title, facts);
    if (record.ranking) {
      const fig = elem('figure', null, 'gs-curve'),
        canvas = elem('canvas'),
        caption = elem('figcaption', 'Running enrichment score and matched-gene ranks');
      canvas.setAttribute('role', 'img');
      fig.append(caption, canvas);
      ui.detail.append(fig);
      try {
        const values = getRecordCurve(record, row.id);
        if (token !== detailGeneration || !dialog.open) return;
        curve = values;
        plotCurve(canvas, curve);
      } catch (error) {
        if (token !== detailGeneration || !dialog.open) return;
        fig.replaceChildren(elem('p', error.message || 'The enrichment curve is unavailable.'));
      }
    }
    if (token === detailGeneration) ui.detail.append(edge);
  }
  function pathways() {
    const sorted = result.rows.filter((row) => finite(row.nes)).sort(byScore);
    const max = Math.abs(sorted[0]?.nes) || 1;
    const sections = [
      [-1, 'Lower end of the ranking'],
      [1, 'Upper end of the ranking']
    ].map(([sign, heading]) => {
      const section = elem('section', null, 'gs-side ' + (sign > 0 ? 'gs-positive' : 'gs-negative'));
      section.append(elem('h4', heading));
      const top = sorted.filter((row) => Math.sign(row.nes) === sign).slice(0, 5);
      if (!top.length)
        section.append(elem('p', 'No pathways with a ' + (sign > 0 ? 'positive' : 'negative') + ' NES.'));
      for (const row of top) {
        const b = button(null, 'gs-set');
        b.dataset.setId = row.id;
        const label = elem('span', friendly(row.label), 'gs-set-name'),
          value = elem('strong', signed(row.nes));
        b.title = row.label + ' · NES ' + signed(row.nes) + ' · FDR ' + probability(row.fdr);
        const bar = elem('span', null, 'gs-track');
        const fill = elem('i');
        fill.style.width = (100 * Math.abs(row.nes)) / max + '%';
        bar.append(fill);
        b.append(label, value, bar);
        b.onclick = () => void detail(row);
        section.append(b);
      }
      return section;
    });
    ui.charts.replaceChildren(...sections);
    return result.rows.filter((row) => finite(row.nes)).sort(byFdr)[0] || result.rows[0];
  }
  function showTable() {
    const words = ui.search.value
      .toUpperCase()
      .trim()
      .split(/[\s_]+/)
      .filter(Boolean);
    matches = result.rows
      .filter((row) => words.every((word) => row.label.toUpperCase().includes(word)))
      .sort(ui.order.value === 'nes' ? byScore : byFdr);
    const end = Math.min(offset + pageSize, matches.length);
    ui.table.replaceChildren(
      ...matches.slice(offset, end).map((row) => {
        const tr = elem('tr');
        const cell = elem('td');
        const b = button(friendly(row.label));
        b.dataset.setId = row.id;
        b.title = row.label;
        b.onclick = () => {
          void detail(row);
          ui.detail.scrollIntoView({ block: 'nearest' });
        };
        cell.append(b);
        tr.append(
          cell,
          elem('td', signed(row.nes)),
          elem('td', probability(row.fdr)),
          elem('td', count(row.matchedSize) + ' / ' + count(row.sourceSize))
        );
        return tr;
      })
    );
    ui.page.textContent = matches.length
      ? count(offset + 1) + '–' + count(end) + ' of ' + count(matches.length)
      : 'No matching pathways';
    ui.prev.disabled = offset === 0;
    ui.next.disabled = end >= matches.length;
    syncSelection();
  }
  function present() {
    const c = result.contrast,
      p = result.parameters;
    const pre = record.contrastSpec?.reference ?? record.visits[0],
      post = record.contrastSpec?.comparison ?? record.visits[1];
    const sig = result.rows.filter((r) => finite(r.fdr) && r.fdr <= 0.05).length;
    const valid = result.rows.filter((r) => finite(r.fdr)).length;
    ui.cohort.textContent =
      scopeTitle(record) + ' · ' + participantSummary(record) + ' · ' +
      count(c.rankedGenes) +
      ' ranked genes · ' +
      count(result.rows.length) +
      ' tested sets';
    ui.discoveries.textContent = !valid
      ? 'No tested pathway has an estimable FDR.'
      : sig
        ? count(sig) + ' of ' + count(valid) + ' pathways with an estimated FDR met the 5% threshold.'
        : 'No pathway met the 5% FDR threshold.';
    const method =
      p.nullModel === 'paired' ? 'Within-participant level swaps' :
      p.nullModel === 'independent' ? 'Participant group-label permutations' : 'Size-matched gene-set permutations';
    ui.method.textContent =
      (c.method || 'Rank metric unreported.') +
      ' Positive NES indicates enrichment toward the upper end of the ' + post + ' − ' + pre +
      ' ranking. Negative NES indicates enrichment toward the lower end. ' +
      method +
      ' supplied ' +
      count(p.permutations) +
      (p.exact ? ' exact assignments.' : ' permutations.') +
      ' The enrichment weight exponent was ' +
      p.weight +
      '. FDR is estimated separately by NES sign over the tested gene sets in this scope and contrast.' +
      (p.nominalMethod === 'same-sign-plus-one' ? ' Nominal P adds one to the exceedance count and to the number of same-sign sampled gene sets.' : '') +
      (p.seed != null ? ' Random seed ' + p.seed + '.' : '');
    if (record.analysisScope === 'overall')
      ui.method.textContent += ' Overall pools cells within each participant and contrast level.';
    ui.coverage.textContent =
      count(c.visitCells.pre) +
      ' cells at ' +
      pre +
      ' and ' +
      count(c.visitCells.post) +
      ' at ' +
      post +
      ' contributed to the analysis' +
      (c.unit ? ' in ' + c.unit : '') +
      '. ' +
      choiceLabel +
      ' includes sets scored with ' +
      count(p.minSize) +
      ' to ' +
      count(p.maxSize) +
      ' matched genes. Unavailable normalized scores and FDR estimates are shown as n/a.';
    const supplied = result.audit?.inputSets ?? result.audit?.supplied;
    if (finite(supplied) && supplied > result.rows.length) {
      ui.coverage.textContent +=
        ' ' +
        count(supplied - result.rows.length) +
        ' of ' +
        count(supplied) +
        ' supplied sets did not meet the overlap or scoring criteria.';
    }
    if (c.unpairedParticipants > 0)
      ui.coverage.textContent +=
        ' ' + count(c.unpairedParticipants) + ' participants had cells in just one contrast level.';
    if (finite(p.requestedPermutations) && p.requestedPermutations !== p.permutations)
      ui.method.textContent +=
        ' The requested permutation budget was ' + count(p.requestedPermutations) + '.';
    ui.tableTitle.textContent = 'All tested pathways (' + count(result.rows.length) + ')';
    ui.result.hidden = false;
    ui.view.hidden = !record?.rows.length;
    dialog.querySelector('.gs-plot-choices').hidden = !record?.rows.length;
    const top = pathways();
    const requested = context.requestedTerm;
    const first = requested ? result.rows.find(row => row.id === requested.id || row.label === requested.label) : top;
    offset = 0;
    showTable();
    if (first) void detail(first);
    else if (requested) ui.detail.textContent = requested.label + ' did not yield a result for this cell type and collection.';
  }
  async function submit(event) {
    event.preventDefault();
    if (pending || ui.run.disabled) return;
    if (!ui.form.checkValidity()) {
      ui.settings.open = true;
      ui.form.reportValidity();
      return;
    }
    if (ui.maxSize.valueAsNumber < ui.minSize.valueAsNumber) {
      ui.settings.open = true;
      ui.maxSize.setCustomValidity('Maximum matched genes must be at least the minimum.');
      ui.maxSize.reportValidity();
      return;
    }
    resetResults();
    const controller = new AbortController();
    pending = controller;
    job.dismiss.hidden = true;
    job.details.textContent = 'Run details';
    batch = selectedScopes().map(scope => ({ ...scope, state: 'queued', status: 'Queued' }));
    showBatch();
    lock(true);
    try {
      const id = ui.collection.value;
      const active = id === 'active';
      workProgress.start(batch.length);
      workProgress.scope(1, scopeTitle(batch[0]));
      workProgress.update('Reading gene set definitions…');
      dialog.scrollTop = 0;
      ui.run.focus({ preventScroll: true });
      let library, localDigest;
      if (id === 'previous') library = previousCollection.sets;
      else if (active) library = context.library;
      else if (id === 'local') {
        const file = ui.localFile.files[0];
        const bytes = await file.arrayBuffer();
        localDigest = await collectionDigest(bytes);
        library = parseGMT(new TextDecoder().decode(bytes), { source: 'Local GMT · ' + file.name, idPrefix: 'local' });
        if (!library.length) throw Error('The local GMT contains no gene sets.');
      } else library = await loadCollection(id, { signal: controller.signal });
      if (controller.signal.aborted) return;
      choiceLabel =
        id === 'previous'
          ? previousCollection.label
          : active
            ? [...new Set(library.map((row) => row.source).filter(Boolean))].join(', ') || 'Study library'
            : library[0]?.source || id;
      const args = {
        contrastSpec: {...context.contrastSpec},
        armValue: context.armValue,
        arm: context.arm,
        fieldScope: context.fieldScope,
        sets: library,
        collectionLabel: choiceLabel,
        collectionSha256: localDigest,
        collectionId: id === 'previous' ? previousCollection.id : id,
        nullModel: ui.model.value,
        permutations: ui.permutations.valueAsNumber,
        seed: ui.seed.valueAsNumber,
        minSize: ui.minSize.valueAsNumber,
        maxSize: ui.maxSize.valueAsNumber,
        weight: Number(ui.weight.value)
      };
      for (const [index, item] of batch.entries()) {
        if (controller.signal.aborted || pending !== controller) return;
        if (index > 0) workProgress.scope(index + 1, scopeTitle(item));
        const progress = (message) => {
          if (pending === controller) workProgress.update(String(message || ''));
        };
        item.state = 'running';
        item.status = 'Running';
        showBatch();
        progress('Computing participant-level gene ranks…');
        const scoped = {
          ...args,
          population: item.population,
          populationLabel: item.populationLabel,
          analysisScope: item.analysisScope
        };
        let completed;
        try {
          completed = await run(scoped, progress, controller.signal, context.mapping);
        } catch (error) {
          if (controller.signal.aborted || pending !== controller) return;
          item.state = 'failed';
          item.status = error.message || 'GSEA could not complete.';
          showBatch();
          continue;
        }
        if (controller.signal.aborted || pending !== controller) return;
        const snapshotRecord = snapshot(completed, scoped, library, id);
        await onComplete(snapshotRecord);
        if (pending !== controller) return;
        item.record = snapshotRecord;
        item.state = 'complete';
        item.status =
          count(snapshotRecord.rows.length) +
          ' pathways · ' +
          participantSummary(snapshotRecord);
        storedTables();
        completedInScope = true;
        if (followBatch) showCompleted(item);
        showBatch();
      }
      const successes = batch.filter((item) => item.record);
      ui.progress.textContent =
        batch.length === 1
          ? successes.length
            ? count(successes[0].record.rows.length) + ' tested pathways available in the Pathway menu.'
            : batch[0].status
          : successes.length +
            ' of ' +
            batch.length +
            ' analyses completed. ' +
            (successes.length
              ? 'Completed results are in the Pathway menu.'
              : 'See the reason for each scope below.');
    } catch (error) {
      if (!controller.signal.aborted && pending === controller) {
        const reason = error.message || 'GSEA could not complete.';
        for (const item of batch) {
          if (item.state === 'running') { item.state = 'failed'; item.status = reason; }
          if (item.state === 'queued') { item.state = 'skipped'; item.status = 'Not run'; }
        }
        showBatch();
        ui.progress.textContent = reason;
      }
    } finally {
      if (pending === controller) {
        pending = null;
        workProgress.finish();
        lock(false);
        if (!dialog.open) {
          job.scope.textContent = 'GSEA';
          job.stage.textContent = ui.progress.textContent;
          job.announcement.textContent = 'GSEA. ' + ui.progress.textContent;
          job.progress.hidden = true;
          job.details.textContent = 'View results';
          job.dismiss.hidden = false;
        }
      }
    }
  }
  function dismiss() {
    dialog.close();
    if (pending) {
      bar.hidden = false;
      job.announcement.textContent = job.scope.textContent + '. ' + job.stage.textContent;
    } else {
      bar.hidden = true;
    }
  }
  ui.minimize.onclick = ui.close.onclick = dismiss;
  dialog.addEventListener('cancel', (event) => {
    event.preventDefault();
    dismiss();
  });
  ui.form.noValidate = true;
  ui.form.onsubmit = submit;
  ui.run.onclick = (event) => {
    if (pending) {
      event.preventDefault();
      stop();
      lock(false);
      const retained = batch.filter(item => item.record).length;
      ui.progress.textContent = 'Run canceled. ' + retained +
        (retained === 1 ? ' completed analysis retained.' : ' completed analyses retained.');
    }
  };
  ui.collection.onchange = ui.model.onchange = () => {
    resetResults();
    hint();
  };
  ui.parameters.oninput = ui.localFile.onchange = () => {
    ui.maxSize.setCustomValidity('');
    resetResults();
    hint();
  };
  ui.remap.onclick = () => {
    const edit = context?.demo ? context?.openH5ad : context?.editStudy;
    dismiss();
    edit?.();
  };
  ui.export.onclick = () => {
    if (result) download(result, record, record.collectionLabel);
  };
  ui.search.oninput = ui.order.onchange = () => {
    offset = 0;
    showTable();
  };
  ui.prev.onclick = () => {
    offset = Math.max(0, offset - pageSize);
    showTable();
  };
  ui.next.onclick = () => {
    offset += pageSize;
    showTable();
  };
  return {
    running: () => Boolean(pending),
    open(next) {
      if (pending) { showRunDetails(); return; }
      bar.hidden = true;
      next = nativeGseaGroup(next);
      const sameStudy =
        context &&
        next.studyTitle === context.studyTitle &&
        (next.library === context.library || (next.demo && context.demo));
      const same =
        sameStudy &&
        next.analysisScope === context.analysisScope &&
        next.population === context.population &&
        next.populationLabel === context.populationLabel &&
        next.arm === context.arm &&
        next.armLabel === context.armLabel &&
        next.unavailableReason === context.unavailableReason &&
        JSON.stringify(next.fieldScope) === JSON.stringify(context.fieldScope) &&
        next.visits.join('\0') === context.visits.join('\0') &&
        JSON.stringify(next.mapping) === JSON.stringify(context.mapping);
      const previousContext = context;
      context = next;
      storedTables();
      if (!same) {
        completedInScope = false;
        stop();
        resetResults();
        if (!sameStudy) {
          previousCollection = null;
          ui.form.reset();
          ui.maxSize.setCustomValidity('');
          choices();
        }
      }
      if (!same || next.redo) {
        context = contrastForm.open(next);
        initScopes(context);
      } else context = previousContext;
      if (next.redo) {
        restoreRun(next.redo);
        if (next.reverse) completedInScope = false;
      }
      scopeOptions();
      lock(false);
      if (!dialog.open) dialog.showModal();
      if (next.setupAxis) {
        const axis = next.setupAxis;
        const field = axis.startsWith('obs:') ? axis : '';
        if (field && Array.from(ui.contrastField.options).some(option => option.value === field)) {
          ui.contrastField.value = field;
          ui.contrastField.dispatchEvent(new Event('change'));
        }
        const target = axis === 'population' && !ui.analysisScope.disabled ? ui.analysisScope :
          axis === 'arm' && !ui.armField.hidden ? ui.arm :
          axis === 'arm' && context.contrastSpec?.kind === 'arm' ? ui.referenceLevel : ui.contrastField;
        target.focus();
      } else if (same && selected && result) void detail(selected);
    },
    hide() {
      if (dialog.open) dismiss();
    },
    close() {
      completedInScope = false;
      previousCollection = null;
      stop();
      bar.hidden = true;
      if (dialog.open) dialog.close();
      contrastForm.close();
      context = null;
      resetResults();
    }
  };
}
