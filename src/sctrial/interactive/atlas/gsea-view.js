import { CATALOG_COLLECTIONS, loadCollection, parseGMT } from './pathway-catalog.js';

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
function nominal(row) {
  if (row.pValue === 0 && row.nominalDenominator > 0) return '0 / ' + count(row.nominalDenominator);
  return probability(row.pValue);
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
    'group',
    'reference_visit',
    'comparison_visit',
    'collection',
    'null_model',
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
    'nominal_hits',
    'nominal_denominator',
    'FDR',
    'peak_rank',
    'leading_edge'
  ];
  const prefix = [
    context.studyTitle,
    context.populationLabel,
    context.armLabel,
    ...context.visits,
    collection,
    params.nullModel,
    params.requestedPermutations ?? params.permutations,
    params.permutations,
    Boolean(params.exact),
    params.seed,
    params.minSize,
    params.maxSize,
    params.weight,
    Boolean(result.precomputed),
    contrast.participants,
    contrast.visitCells.pre,
    contrast.visitCells.post,
    contrast.rankedGenes,
    contrast.unit,
    contrast.method
  ];
  const lines = [header.join('\t')];
  for (const row of result.rows)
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
        row.pValue,
        row.nominalHits,
        row.nominalDenominator,
        row.fdr,
        row.peakRank,
        row.leadingEdge?.join(';')
      ]
        .map(tsvValue)
        .join('\t')
    );
  const url = URL.createObjectURL(
    new Blob([lines.join('\n') + '\n'], { type: 'text/tab-separated-values;charset=utf-8' })
  );
  const a = elem('a');
  a.href = url;
  a.download =
    'sctrial-gsea-' +
    String(context.populationLabel)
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
  ctx.font = '11px system-ui,sans-serif';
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
  <section class="gs-methods" data-gs="stored" hidden><h3>GSEA results in this H5AD</h3><div data-gs="storedItems"></div></section>
  <form class="gs-form" data-gs="form">
    <label>Gene set collection<select data-gs="collection" required></select></label>
    <label>Null model<select data-gs="model"><option value="paired">Paired visit swaps</option><option value="preranked">Size-matched gene sets</option></select></label>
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
  <div class="gs-result" data-gs="result" hidden>
    <div class="gs-result-head"><div><h3>Top pathways</h3><p data-gs="cohort"></p></div><div class="gs-result-actions"><button type="button" data-gs="add" hidden>Add results to Pathways</button><button type="button" data-gs="export">Download TSV</button></div></div>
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

export function createGseaView({ run, onAddResults }) {
  const dialog = elem('dialog', null, 'gsea-view');
  dialog.setAttribute('aria-labelledby', 'gsTitle');
  dialog.innerHTML = markup;
  document.body.append(dialog);
  const ui = Object.fromEntries(
    [...dialog.querySelectorAll('[data-gs]')].map((node) => [node.dataset.gs, node])
  );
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
    completedInScope = false,
    adding = false,
    added = false,
    runVersion = 0;
  function runLabel() {
    if (completedInScope) return 'Redo GSEA';
    return context?.storedResults?.length ? 'Run new GSEA' : 'Run GSEA';
  }
  function storedTables() {
    const records = context?.storedResults || [];
    ui.stored.hidden = !records.length || typeof context.onOpenStored !== 'function';
    ui.storedItems.replaceChildren();
    if (ui.stored.hidden) return;
    for (const item of records) {
      const button = elem('button', item.label || item.path || 'Stored GSEA results');
      button.type = 'button';
      button.dataset.storedId = item.id;
      if (Number.isInteger(item.rowCount))
        button.append(document.createTextNode(' · ' + count(item.rowCount) + ' pathways'));
      button.onclick = () => {
        const open = context.onOpenStored;
        dismiss();
        open(item.id);
      };
      ui.storedItems.append(button);
    }
  }
  function restoreRun(previous) {
    stop();
    resetResults();
    if (previous.origin !== 'computed') {
      previousCollection = null;
      completedInScope = false;
      ui.progress.textContent =
        'Choose the collection and method for a new paired analysis in the current population, group and visits.';
      return;
    }
    completedInScope = true;
    const settings = previous.parameters || {};
    const original = previous.collectionId;
    if (original === 'local' || original === 'active' || original === 'previous') {
      if (previous.rerunCollection?.length) {
        previousCollection = {
          id: original,
          label: previous.collectionLabel,
          sets: previous.rerunCollection
        };
        ui.collection.querySelector('option[value="previous"]')?.remove();
        ui.collection.append(new Option('Original collection · ' + previous.collectionLabel, 'previous'));
        ui.collection.value = 'previous';
      } else if (original === 'active' && context.library?.length) ui.collection.value = 'active';
      else ui.progress.textContent = 'Select the gene set collection to use for this new analysis.';
    } else if ([...ui.collection.options].some((o) => o.value === original)) ui.collection.value = original;
    if (['paired', 'preranked'].includes(settings.nullModel)) ui.model.value = settings.nullModel;
    for (const key of ['seed', 'minSize', 'maxSize', 'weight'])
      if (Number.isFinite(settings[key])) ui[key].value = String(settings[key]);
    const budget = settings.requestedPermutations ?? settings.permutations;
    if (Number.isInteger(budget)) ui.permutations.value = String(budget);
    ui.settings.open = true;
  }
  function snapshot(completed, args, library, id, version) {
    const { studyTitle, population, populationLabel, arm, armLabel, fieldScope, visits } = context;
    const ids = new Set(completed.rows.map((row) => row.id));
    const definitions = library.filter((set) => ids.has(set.id));
    const label = [populationLabel, armLabel, visits.join(' → '), choiceLabel].filter(Boolean).join(' · ');
    const known = id === 'previous' ? previousCollection.id : id;
    const snapshot = {
      id: 'gsea-' + (globalThis.crypto?.randomUUID?.() || Date.now().toString(36) + '-' + version),
      origin: 'computed',
      label,
      studyTitle,
      population,
      populationLabel,
      arm,
      armLabel,
      fieldScope: fieldScope ? { ...fieldScope } : null,
      visits: [...visits],
      collectionId: known,
      collectionLabel: choiceLabel,
      parameters: { ...completed.parameters, nullModel: args.nullModel },
      contrast: completed.contrast,
      audit: completed.audit,
      rows: completed.rows,
      sets: definitions,
      precomputed: Boolean(completed.precomputed)
    };
    // Official collection IDs can be reloaded; local or mixed definitions have no durable URL.
    if (['local', 'active'].includes(known)) snapshot.rerunCollection = library;
    if (completed.detail)
      snapshot.detail = async (id) => {
        const current = () => {
          if (version !== runVersion) throw Error('Redo GSEA to inspect this earlier enrichment curve.');
        };
        current();
        const curve = await completed.detail(id);
        current();
        return curve;
      };
    return snapshot;
  }
  async function addResults() {
    if (!record || !onAddResults || adding || added) return;
    const current = record;
    adding = true;
    ui.add.disabled = true;
    try {
      await onAddResults(current);
      if (record === current) {
        added = true;
        ui.add.textContent = 'Added to Pathways';
        ui.progress.textContent = count(current.rows.length) + ' tested pathways added.';
      }
    } catch (error) {
      if (record === current) ui.progress.textContent = error.message || 'Could not add these results.';
    } finally {
      if (record === current) {
        adding = false;
        ui.add.disabled = added;
      }
    }
  }
  ui.add.onclick = addResults;
  const resize = new ResizeObserver(() => {
    const canvas = ui.detail.querySelector('canvas');
    if (canvas && curve) plotCurve(canvas, curve);
  });
  resize.observe(ui.detail);
  function stop() {
    pending?.abort();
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
      ? 'Visits are swapped within participants. The analysis enumerates every assignment when the permutation budget permits.'
      : 'Size-matched random gene sets test enrichment conditional on the observed paired expression ranking.';
    ui.hint.textContent =
      unavailable ||
      explanation + (entry && !entry.bundled ? ' Downloads public definitions from Broad Institute.' : '');
    ui.run.disabled = Boolean(
      unavailable || !ui.collection.value || (ui.collection.value === 'local' && !ui.localFile.files.length)
    );
  }
  function lock(busy) {
    ui.collection.disabled = ui.model.disabled = ui.parameters.disabled = ui.localFile.disabled = busy;
    dialog.setAttribute('aria-busy', String(busy));
    ui.run.type = busy ? 'button' : 'submit';
    ui.run.textContent = busy ? 'Cancel run' : runLabel();
    if (!busy) hint();
  }
  function resetResults() {
    result = null;
    record = null;
    added = adding = false;
    ui.add.hidden = true;
    ui.add.disabled = false;
    ui.add.textContent = 'Add results to Pathways';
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
    for (const [key, value] of [
      ['NES', signed(row.nes)],
      ['FDR', probability(row.fdr)],
      ['Nominal P', nominal(row)],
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
    if (result.detail) {
      const fig = elem('figure', null, 'gs-curve'),
        canvas = elem('canvas'),
        caption = elem('figcaption', 'Running enrichment score and matched-gene ranks');
      canvas.setAttribute('role', 'img');
      fig.append(caption, canvas);
      ui.detail.append(fig);
      try {
        const values = await result.detail(row.id);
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
    const ref = context.visits[0],
      comp = context.visits[1];
    const sorted = result.rows.filter((row) => finite(row.nes)).sort(byScore);
    const max = Math.abs(sorted[0]?.nes) || 1;
    const sections = [
      [-1, ref],
      [1, comp]
    ].map(([sign, visit]) => {
      const section = elem('section', null, 'gs-side ' + (sign > 0 ? 'gs-positive' : 'gs-negative'));
      section.append(elem('h4', 'Toward ' + visit));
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
    const [pre, post] = context.visits;
    const sig = result.rows.filter((r) => finite(r.fdr) && r.fdr <= 0.05).length;
    const valid = result.rows.filter((r) => finite(r.fdr)).length;
    ui.cohort.textContent =
      count(c.participants) +
      ' paired participants · ' +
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
      p.nullModel === 'paired' ? 'Within-participant visit swaps' : 'Size-matched gene-set permutations';
    ui.method.textContent =
      (c.method ||
        'Genes are ranked by mean within-participant change in population-specific expression.') +
      ' Positive NES indicates enrichment toward higher expression at ' +
      post +
      '. Negative NES indicates enrichment toward higher expression at ' +
      pre +
      '. ' +
      method +
      ' supplied ' +
      count(p.permutations) +
      (p.exact ? ' exact assignments.' : ' permutations.') +
      ' The enrichment weight exponent was ' +
      p.weight +
      '. FDR is estimated separately by NES sign across the tested collection.' +
      (p.seed != null ? ' Random seed ' + p.seed + '.' : '');
    ui.coverage.textContent =
      count(c.visitCells.pre) +
      ' cells at ' +
      pre +
      ' and ' +
      count(c.visitCells.post) +
      ' at ' +
      post +
      ' contributed to the paired analysis' +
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
        ' ' + count(c.unpairedParticipants) + ' participants had this population at just one visit.';
    if (finite(p.requestedPermutations) && p.requestedPermutations !== p.permutations)
      ui.method.textContent +=
        ' The requested permutation budget was ' + count(p.requestedPermutations) + '.';
    ui.tableTitle.textContent = 'All tested pathways (' + count(result.rows.length) + ')';
    ui.result.hidden = false;
    ui.add.hidden = !onAddResults || !record?.rows.length;
    const first = pathways();
    offset = 0;
    showTable();
    if (first) void detail(first);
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
    const version = ++runVersion;
    const controller = new AbortController();
    pending = controller;
    lock(true);
    try {
      const id = ui.collection.value;
      const active = id === 'active';
      ui.progress.textContent = 'Reading gene set definitions…';
      let library;
      if (id === 'previous') library = previousCollection.sets;
      else if (active) library = context.library;
      else if (id === 'local') {
        const file = ui.localFile.files[0];
        library = parseGMT(await file.text(), { source: 'Local GMT · ' + file.name, idPrefix: 'local' });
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
        population: context.population,
        arm: context.arm,
        fieldScope: context.fieldScope,
        sets: library,
        collectionLabel: choiceLabel,
        collectionId: id === 'previous' ? previousCollection.id : id,
        nullModel: ui.model.value,
        permutations: ui.permutations.valueAsNumber,
        seed: ui.seed.valueAsNumber,
        minSize: ui.minSize.valueAsNumber,
        maxSize: ui.maxSize.valueAsNumber,
        weight: Number(ui.weight.value)
      };
      const progress = (message) => {
        if (pending === controller) ui.progress.textContent = String(message || '');
      };
      progress('Computing paired gene ranks…');
      const completed = await run(args, progress, controller.signal);
      if (controller.signal.aborted || pending !== controller) return;
      result = completed;
      record = snapshot(completed, args, library, id, version);
      completedInScope = true;
      ui.progress.textContent = '';
      present();
    } catch (error) {
      if (!controller.signal.aborted && pending === controller)
        ui.progress.textContent = error.message || 'GSEA could not complete.';
    } finally {
      if (pending === controller) {
        pending = null;
        lock(false);
      }
    }
  }
  function dismiss() {
    if (pending) ui.progress.textContent = 'Run canceled.';
    stop();
    dialog.close();
  }
  ui.close.onclick = dismiss;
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
      ui.progress.textContent = 'Run canceled.';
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
    if (result) download(result, context, choiceLabel);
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
    open(next) {
      const sameStudy =
        context &&
        next.studyTitle === context.studyTitle &&
        (next.library === context.library || (next.demo && context.demo));
      const same =
        sameStudy &&
        next.population === context.population &&
        next.arm === context.arm &&
        next.armLabel === context.armLabel &&
        next.unavailableReason === context.unavailableReason &&
        JSON.stringify(next.fieldScope) === JSON.stringify(context.fieldScope) &&
        next.visits.join('\0') === context.visits.join('\0');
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
      if (next.redo) restoreRun(next.redo);
      ui.scope.textContent = [context.populationLabel, context.armLabel, context.visits.join(' → ')]
        .filter(Boolean)
        .join(' · ');
      lock(false);
      if (!dialog.open) dialog.showModal();
      if (same && selected && result) void detail(selected);
    },
    hide() {
      if (dialog.open) dismiss();
    },
    close() {
      runVersion++;
      completedInScope = false;
      previousCollection = null;
      if (dialog.open) dismiss();
      else stop();
      context = null;
      resetResults();
    }
  };
}
