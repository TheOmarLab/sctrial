// File objects stay in this browser and are read only by the local HDF5 worker.
import {
  detectRoles,
  detectVisits,
  matrixDefaults,
  roles,
  scaleFor,
  speciesFor,
  technicalColumn
} from './study-detection.js';
import { createImportProgress } from './import-progress.js';
import { CATALOG_COLLECTIONS, MSIGDB_RELEASE, loadCollection, parseGMT } from './pathway-catalog.js';

const measuredMarkers = ['GZMB', 'NKG7', 'ISG15', 'IFIT1', 'CD79A', 'MS4A1'];

function workerClient(onProgress) {
  const worker = new Worker(new URL('./import-worker.js', import.meta.url), { type: 'module' });
  let nextId = 0;
  const requests = new Map();
  function rejectAll(message) {
    for (const { reject } of requests.values()) reject(Error(message));
    requests.clear();
  }
  worker.onmessage = ({ data }) => {
    const pending = requests.get(data.id);
    if (!pending) return;
    if ('progress' in data) {
      (pending.progress || onProgress)(data.progress);
      return;
    }
    requests.delete(data.id);
    if (data.error) pending.reject(Error(data.error));
    else pending.resolve(data.result);
  };
  worker.onerror = (e) => {
    e.preventDefault();
    rejectAll(e.message || 'The local HDF5 reader could not start.');
  };
  worker.onmessageerror = () => rejectAll('The browser could not read the response from the HDF5 worker.');
  return {
    request(type, args = {}, progress = null) {
      return new Promise((resolve, reject) => {
        const id = ++nextId;
        requests.set(id, { resolve, reject, progress });
        try {
          worker.postMessage({ id, type, ...args });
        } catch (e) {
          requests.delete(id);
          reject(e);
        }
      });
    },
    close() {
      worker.terminate();
      rejectAll('Import canceled.');
    }
  };
}

// Isolate permutation runs so stopping GSEA preserves the open atlas and its map worker.
export function createGseaClient(file = null, config = null) {
  let client = null,
    generation = 0;
  function close() {
    generation++;
    client?.close();
    client = null;
  }
  return {
    close,
    async run(params, progress, signal) {
      signal?.throwIfAborted();
      const active = ++generation;
      client ??= workerClient(() => {});
      const thisClient = client;
      const stop = () => {
        if (active === generation) close();
      };
      signal?.addEventListener('abort', stop, { once: true });
      try {
        const result = await thisClient.request('gsea', { file, config, params }, progress);
        result.detail = (id) => {
          if (active !== generation) throw Error('Run the current contrast again to inspect its curve.');
          return thisClient.request('gseaCurve', { setId: id });
        };
        return result;
      } finally {
        signal?.removeEventListener('abort', stop);
      }
    }
  };
}

const dialogHTML = `
  <div class="im-head"><span class="im-kicker">Study files</span><button type="button" data-im="close" aria-label="Close H5AD import">×</button></div>
  <h2 id="im-title">Open an H5AD</h2>
  <section data-im="pick">
    <p>The atlas reads your file in this browser. It stays on your device.</p>
    <label class="im-drop"><strong>Choose an H5AD file</strong><span>or drop it here</span><input data-im="file" type="file" accept=".h5ad,.h5,.hdf5" aria-label="Choose an H5AD file"></label>
  </section>
  <form data-im="form" hidden>
    <div class="im-file"><strong data-im="name"></strong><span data-im="size"></span><button type="button" data-im="replace">Change file</button></div>
    <div class="im-summary" data-im="summary" aria-label="Detected study metadata"></div>
    <fieldset class="im-primary"><legend>Compare visits</legend>
      <div class="im-grid">
        <label>Reference visit<select data-im="baseline" required></select></label>
        <label>Comparison visit<select data-im="followup" required></select></label>
      </div><small data-im="visitHint" hidden>Choose the order of the two observed visits.</small>
    </fieldset>
    <fieldset class="im-primary im-explore"><legend>Explore in the atlas</legend>
      <div class="im-grid">
        <label class="im-gene-mode">Gene browser<select data-im="geneCatalog"><option value="top4000">Top 4,000 measured genes</option><option value="manual">Selected genes only</option></select></label>
        <label>Gene set library<select data-im="catalog"></select></label>
      </div>
      <small data-im="catalogHint"></small>
    </fieldset>
    <details class="im-fold" data-im="advanced"><summary>Study design and matrix</summary>
      <fieldset><legend class="im-sr">Metadata fields</legend>
      <label class="im-study-title">Study title<input data-im="title" autocomplete="off"></label><div class="im-grid">
        <label>Population column<select data-im="population" required></select></label>
        <label>Visit column<select data-im="visit" required></select></label>
        <label>Participant column <small>optional</small><select data-im="participant"></select></label>
        <label>Group by <small>optional</small><select data-im="arm"></select></label>
      </div>
      <label class="im-check" data-im="technicalRow"><input type="checkbox" data-im="technical"> Show technical and unnamed columns</label>
      <small>Use a participant ID shared across visits for paired comparisons.</small></fieldset>
      <fieldset><legend>Coordinates and measurements</legend><div class="im-grid">
        <label>Map coordinates<select data-im="embedding"></select></label>
        <label>Expression matrix<select data-im="layer"></select></label>
        <label>Gene identifiers<select data-im="symbols"></select></label>
        <label>Expression scale<select data-im="normalization"><option value="as_is">Nonnegative values as stored</option><option value="log1p">Stored log1p expression</option><option value="log1p_tpm">Stored log1p(TPM)</option><option value="tpm">Stored TPM</option><option value="counts">Raw counts → log1p per 10,000</option></select></label>
      </div>
      <div class="im-grid im-axis" data-im="axes" hidden>
        <label>Horizontal gene<input data-im="axisX" list="im-gene-suggestions" autocomplete="off"></label>
        <label>Vertical gene<input data-im="axisY" list="im-gene-suggestions" autocomplete="off"></label>
      </div></fieldset>
    </details>
    <details class="im-fold" data-im="signalOptions"><summary>Gene and pathway options</summary>
      <fieldset data-im="signals"><legend class="im-sr">Expression features</legend>
      <div data-im="rankOptions">
        <div class="im-grid"><label>Rank genes by<select data-im="rankMetric"><option value="variance">Expression variance across cells</option><option value="mean">Mean expression across cells</option></select></label></div>
        <label class="im-check" data-im="artifactOption"><input data-im="includeArtifacts" type="checkbox" checked> Include genes marked as artifacts in the file</label>
        <small>The ranking uses all cells included at the two selected visits.</small>
      </div>
      <label for="im-gene">Pin a measured gene</label>
      <div class="im-add"><input id="im-gene" data-im="gene" list="im-gene-suggestions" autocomplete="off" aria-label="Find a gene" placeholder="Gene identifier"><button type="button" data-im="add">Add gene</button></div>
      <datalist id="im-gene-suggestions"></datalist><div class="im-chips" data-im="chips"></div>
      <div class="im-path-title">Pin a human Reactome pathway <small>2022</small></div><div class="im-paths" data-im="pathways"></div>
      </fieldset>
    </details>
    <fieldset data-im="custom" hidden><legend>Local GMT library</legend>
      <label>Choose a GMT file <input type="file" data-im="gmtFile" accept=".gmt,.txt"></label><small data-im="gmtName"></small>
      <label>Or paste GMT rows<textarea data-im="gmt" rows="3" spellcheck="false" placeholder="Name&#9;Description&#9;Gene1&#9;Gene2"></textarea></label>
      <small>Set members must match the selected gene identifiers.</small>
    </fieldset>
    <div class="im-actions"><button type="button" data-im="cancel">Cancel</button><button type="submit" data-im="build">Explore study</button></div>
  </form>
  <p class="im-status" data-im="status" role="status" aria-live="polite"></p>
  <p class="im-error" data-im="error" role="alert" hidden></p>`;

function setOptions(select, entries, selected) {
  const options = entries.map(([value, label]) => new Option(label, value));
  select.replaceChildren(...options);
  if (entries.some(([value]) => value === selected)) select.value = selected;
}

function catalogOptions(select, selected) {
  select.replaceChildren(new Option('Three curated Reactome pathways', 'reactome'));
  for (const [species, name] of [
    ['Hs', 'Human'],
    ['Mm', 'Mouse']
  ]) {
    const group = document.createElement('optgroup');
    group.label = name + ' MSigDB ' + MSIGDB_RELEASE;
    for (const item of CATALOG_COLLECTIONS.filter((row) => row.species === species)) {
      const full = item.id.endsWith(':msigdb');
      const label =
        (full ? 'All ' + name.toLowerCase() + ' sets' : name + ' · ' + item.label) +
        ' (' +
        item.count.toLocaleString() +
        ')';
      group.append(new Option(label, item.id));
    }
    select.append(group);
  }
  select.append(new Option('My own GMT library', 'gmt'));
  select.value = selected;
}

export function setupImporter({ onStudy, onLibraryChange, onStatus = () => {} }) {
  const dialog = document.createElement('dialog');
  dialog.className = 'im-dialog';
  dialog.setAttribute('aria-labelledby', 'im-title');
  dialog.innerHTML = dialogHTML;
  document.body.append(dialog);
  const ui = Object.fromEntries([...dialog.querySelectorAll('[data-im]')].map((el) => [el.dataset.im, el]));
  const suggestions = dialog.querySelector('datalist');
  const progress = createImportProgress(dismiss);
  ui.form.after(progress.panel);
  let worker = null,
    file = null,
    schema = null,
    library = [],
    catalogAbort = null,
    species = '',
    collectionOnly = false,
    opener = null;
  let geneNames = [],
    geneIndex = new Set(),
    selectedGenes = new Set(),
    selectedPaths = new Set();
  let last = null,
    busy = false,
    epoch = 0,
    levelsTask = 0,
    genesTask = 0;
  let loadingVisits = false,
    loadingGenes = false,
    selectedGMT = null;

  function notify(message) {
    if (progress.update(message)) {
      ui.status.textContent = message || '';
      onStatus(message || '');
    }
  }
  function error(message) {
    ui.error.textContent = message || '';
    ui.error.hidden = !message;
  }
  function showSummary() {
    if (!schema) return;
    const matrix = schema.layers.find((item) => item.id === ui.layer.value);
    const details = [
      ['Populations', ui.population.value || 'Choose a column'],
      ['Participants', ui.participant.value || 'Unpaired'],
      ...(ui.arm.value ? [['Group', ui.arm.value]] : []),
      ['Map', ui.embedding.value || 'Gene coordinates'],
      ...(matrix
        ? [
            [
              'Expression',
              ui.normalization.value === 'log1p_tpm'
                ? 'log1p(TPM)'
                : ui.normalization.value === 'tpm'
                  ? 'TPM'
                  : matrix.id.replace(/^layers\//, '')
            ]
          ]
        : [])
    ];
    ui.summary.replaceChildren(
      ...details.map(([field, value]) => {
        const row = document.createElement('div');
        const title = document.createElement('span');
        const label = document.createElement('strong');
        title.textContent = field;
        label.textContent = value;
        row.append(title, label);
        return row;
      })
    );
    ui.size.textContent =
      schema.nObs.toLocaleString() +
      ' cells' +
      (matrix?.shape?.[1] ? ' × ' + matrix.shape[1].toLocaleString() + ' features' : '');
  }
  function updateColumns(defaults) {
    const names = schema.obsColumns.map((item) => item.name);
    ui.technicalRow.hidden = !names.some(technicalColumn);
    for (const role of roles) {
      const selected = defaults?.[role] ?? ui[role].value;
      const visible = names.filter(
        (name) => ui.technical.checked || !technicalColumn(name) || name === selected
      );
      const optional = role === 'arm' || role === 'participant';
      const therapy =
        role === 'arm'
          ? visible.filter((name) => /^(?:characteristics[: ]+)?(?:therapy|treatment|regimen)$/i.test(name))
          : [];
      const other = visible.filter((name) => !therapy.includes(name));
      const empty = role === 'arm' ? 'None · pool all cells' : optional ? 'None' : 'Choose a column';
      setOptions(
        ui[role],
        [['', empty], ...therapy.map((n) => [n, n + ' · regimen']), ...other.map((n) => [n, n])],
        selected
      );
    }
    showSummary();
  }
  function showCatalog() {
    const id = ui.catalog.value;
    const item = CATALOG_COLLECTIONS.find((row) => row.id === id);
    ui.custom.hidden = id !== 'gmt';
    ui.catalogHint.replaceChildren();
    if (item) {
      const sentence = item.bundled
        ? 'Included offline. '
        : 'Downloads the gene set definitions from Broad Institute. ';
      ui.catalogHint.append(sentence + 'Scores are computed on selection. ');
      const link = document.createElement('a');
      link.textContent = 'MSigDB terms';
      link.href = 'https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp';
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      ui.catalogHint.append(link);
    } else if (id === 'reactome') {
      ui.catalogHint.textContent = 'Interferon, TCR and MHC class II gene sets from human Reactome.';
    } else {
      ui.catalogHint.textContent = 'Browse the gene sets in your GMT file and score them on selection.';
    }
    setReady();
  }
  function setReady() {
    ui.rankOptions.hidden = ui.geneCatalog.value !== 'top4000';
    ui.visitHint.hidden =
      !ui.visit.value ||
      loadingVisits ||
      Boolean(ui.baseline.value && ui.followup.value && ui.baseline.value !== ui.followup.value);
    const missingGMT = ui.catalog.value === 'gmt' && !selectedGMT && !ui.gmt.value.trim();
    if (collectionOnly) {
      ui.build.disabled = busy || missingGMT;
      return;
    }
    ui.build.disabled =
      busy ||
      loadingVisits ||
      loadingGenes ||
      !ui.visit.value ||
      !ui.population.value ||
      !ui.baseline.value ||
      !ui.followup.value ||
      ui.baseline.value === ui.followup.value ||
      missingGMT;
  }
  function lock(value) {
    busy = value;
    if (!value) {
      progress.stop();
      dialog.classList.remove('im-scanning');
      dialog.setAttribute('aria-labelledby', 'im-title');
    }
    for (const field of ui.form.querySelectorAll('fieldset')) field.disabled = value;
    ui.replace.disabled = value;
    setReady();
  }
  function release() {
    epoch++;
    catalogAbort?.abort();
    catalogAbort = null;
    worker?.close();
    worker = null;
    loadingGenes = loadingVisits = false;
    lock(false);
  }
  function showPick() {
    release();
    collectionOnly = false;
    dialog.classList.remove('im-collection-edit');
    ui.form.noValidate = false;
    file = schema = null;
    ui.form.hidden = true;
    ui.pick.hidden = false;
    ui.file.value = '';
    dialog.querySelector('h2').textContent = 'Open an H5AD';
    notify('');
    error('');
  }
  function dismiss() {
    release();
    if (dialog.open) dialog.close();
    if (
      opener?.isConnected &&
      opener !== document.body &&
      opener.getClientRects().length &&
      !opener.disabled
    ) {
      opener.focus({ preventScroll: true });
    } else {
      document.getElementById('openH5ad')?.focus({ preventScroll: true });
    }
    notify('');
  }
  function chips() {
    ui.chips.replaceChildren(
      ...[...selectedGenes].map((name) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = name + ' ×';
        button.setAttribute('aria-label', 'Remove gene ' + name);
        button.addEventListener('click', () => {
          selectedGenes.delete(name);
          chips();
        });
        return button;
      })
    );
  }
  function paths() {
    ui.pathways.replaceChildren(
      ...library.map((item) => {
        const label = document.createElement('label');
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.value = item.id;
        const overlap = item.members.reduce((n, g) => n + Number(geneIndex.has(g)), 0);
        checkbox.disabled = !overlap;
        if (!overlap) selectedPaths.delete(item.id);
        checkbox.checked = selectedPaths.has(item.id);
        checkbox.addEventListener('change', () => {
          if (checkbox.checked) selectedPaths.add(item.id);
          else selectedPaths.delete(item.id);
        });
        const title = document.createElement('span');
        title.textContent = item.label;
        const coverage = document.createElement('small');
        coverage.textContent = overlap + '/' + item.members.length + ' genes';
        label.append(checkbox, title, coverage);
        return label;
      })
    );
  }
  function suggest(text) {
    const query = text.toLowerCase();
    const found = [];
    if (query)
      for (const name of geneNames) {
        if (name.toLowerCase().includes(query)) found.push(name);
        if (found.length === 40) break;
      }
    suggestions.replaceChildren(...found.map((name) => new Option(name, name)));
  }
  async function loadGenes(previous, initial) {
    const call = ++genesTask,
      active = epoch;
    const matrix = schema?.layers.find((m) => m.id === ui.layer.value);
    loadingGenes = true;
    setReady();
    error('');
    try {
      let names = [];
      if (matrix)
        names = await worker.request('genes', { layer: matrix.id, symbolColumn: ui.symbols.value });
      if (call !== genesTask || active !== epoch) return;
      geneIndex = new Set();
      const ambiguous = new Set();
      for (const name of names) {
        if (geneIndex.has(name)) ambiguous.add(name);
        else if (name?.trim()) geneIndex.add(name);
      }
      for (const name of ambiguous) geneIndex.delete(name);
      geneNames = [...geneIndex];
      if (previous) selectedGenes = new Set(previous.genes.filter((n) => geneIndex.has(n)));
      else if (initial)
        selectedGenes = new Set(measuredMarkers.filter((n) => geneIndex.has(n)).slice(0, 3));
      else selectedGenes = new Set([...selectedGenes].filter((n) => geneIndex.has(n)));
      ui.signals.hidden = !matrix;
      if (!matrix) ui.geneCatalog.value = 'manual';
      ui.geneCatalog.disabled = ui.catalog.disabled = !matrix;
      chips();
      paths();
      suggest('');
    } catch (e) {
      if (call === genesTask && active === epoch) {
        geneNames = [];
        geneIndex = new Set();
        selectedGenes.clear();
        chips();
        paths();
        error(e.message);
      }
    } finally {
      if (call === genesTask && active === epoch) {
        loadingGenes = false;
        setReady();
      }
    }
  }
  async function loadMatrix(previous, initial = false) {
    const layer = schema.layers.find((m) => m.id === ui.layer.value);
    const cols = layer?.geneColumns || [];
    ui.artifactOption.hidden = !layer?.hasArtifactFlag;
    const preferred = cols.find((n) =>
      ['gene_symbols', 'gene_symbol', 'gene_name', 'feature_name', 'symbol'].includes(n.toLowerCase())
    );
    setOptions(
      ui.symbols,
      [['', 'Variable index'], ...cols.map((n) => [n, n])],
      previous?.symbolColumn ?? preferred ?? ''
    );
    ui.normalization.value = previous?.normalization ?? scaleFor(layer?.id);
    showSummary();
    await loadGenes(previous, initial);
  }
  async function loadLevels(previous) {
    const call = ++levelsTask,
      active = epoch;
    loadingVisits = true;
    setReady();
    error('');
    ui.baseline.replaceChildren();
    ui.followup.replaceChildren();
    try {
      if (!ui.visit.value) return;
      const values = (await worker.request('levels', { name: ui.visit.value })).map(String);
      if (call !== levelsTask || active !== epoch) return;
      const suggested = detectVisits(values);
      const list = [['', 'Choose a visit'], ...values.map((n) => [n, n])];
      setOptions(ui.baseline, list, previous?.baseline ?? suggested.baseline);
      setOptions(ui.followup, list, previous?.followup ?? suggested.followup);
      if (values.length < 2) {
        ui.advanced.open = true;
        error('Choose a visit column with at least two observed values.');
      }
    } catch (e) {
      if (call === levelsTask && active === epoch) error(e.message);
    } finally {
      if (call === levelsTask && active === epoch) {
        loadingVisits = false;
        setReady();
      }
    }
  }
  async function inspect(source, previous = null, section = '') {
    release();
    const active = epoch;
    file = source;
    ui.pick.hidden = true;
    ui.form.hidden = true;
    ui.status.hidden = false;
    error('');
    notify('Reading H5AD metadata…');
    try {
      worker = workerClient((message) => {
        if (epoch === active) notify(message);
      });
      const result = await worker.request('open', { file: source });
      if (epoch !== active) return;
      ({ schema, pathways: library } = result);
      library = Array.isArray(library) ? library : [];
      ui.name.textContent = schema.name;
      ui.title.value = previous?.title ?? schema.name;
      ui.size.textContent = schema.nObs.toLocaleString() + ' cells';
      dialog.querySelector('h2').textContent = previous ? 'Study settings' : 'Review your study';
      ui.build.textContent = previous ? 'Apply changes' : 'Explore study';
      const detected = detectRoles(schema.obsColumns);
      const organismColumn = schema.obsColumns.find(({ name, kind, isIndex }) =>
        !isIndex && ['string', 'categorical', 'numeric'].includes(kind) &&
        /^(organism|species|organism_ontology_term_id)$/i.test(name)
      );
      species = organismColumn
        ? speciesFor(await worker.request('levels', { name: organismColumn.name }).catch(() => []))
        : '';
      if (epoch !== active) return;
      ui.technical.checked = false;
      updateColumns(previous || detected);
      ui.advanced.open = (previous && section !== 'features') || !(ui.population.value && ui.visit.value);
      ui.signalOptions.open = section === 'features';
      ui.geneCatalog.value = previous?.geneCatalog || 'top4000';
      ui.rankMetric.value = previous?.rankMetric || 'variance';
      ui.includeArtifacts.checked = previous?.includeArtifacts !== false;
      const defaultCatalog = species === 'Hs' ? 'Hs:h.all' : species === 'Mm' ? 'Mm:mh.all' : 'reactome';
      catalogOptions(ui.catalog, previous?.catalog || defaultCatalog);
      const embs = schema.embeddings;
      const projection =
        previous?.embedding ?? embs.find((n) => n.toLowerCase().includes('umap')) ?? embs[0] ?? '';
      setOptions(ui.embedding, [...embs.map((n) => [n, n]), ['', 'Two measured genes']], projection);
      ui.axes.hidden = !!ui.embedding.value;
      ui.axisX.value = previous?.axisGenes?.[0] || '';
      ui.axisY.value = previous?.axisGenes?.[1] || '';
      const matrices = schema.layers.map((m) => m.id);
      setOptions(
        ui.layer,
        matrices.length ? matrices.map((n) => [n, n]) : [['', 'No expression matrix']],
        previous?.layer ?? matrixDefaults(schema.layers)?.id
      );
      selectedPaths = new Set(previous?.pathways || []);
      restoreGMT(previous);
      ui.gene.value = '';
      showCatalog();
      if (!ui.embedding.value) ui.advanced.open = true;
      ui.form.hidden = false;
      await Promise.all([loadLevels(previous), loadMatrix(previous, true)]);
      if (epoch === active) notify('');
    } catch (e) {
      if (active !== epoch) return;
      showPick();
      error(e.message);
    }
  }
  function open({ remap = false, section = '' } = {}) {
    if (!dialog.open) opener = document.activeElement;
    showPick();
    if (!dialog.open) dialog.showModal();
    if (!remap || !last) return;
    if (section === 'collection' && last.session && onLibraryChange) {
      collectionOnly = true;
      dialog.classList.add('im-collection-edit');
      dialog.querySelector('h2').textContent = 'Change gene set collection';
      ui.form.noValidate = true;
      ui.name.textContent = last.file.name;
      ui.build.textContent = 'Apply collection';
      ui.catalog.disabled = false;
      catalogOptions(ui.catalog, last.config.catalog);
      restoreGMT(last.config);
      ui.pick.hidden = true;
      ui.form.hidden = false;
      showCatalog();
      ui.catalog.focus();
      return;
    }
    void inspect(last.file, last.config, section);
  }
  function addGene() {
    const name = ui.gene.value.trim();
    if (!name) return;
    if (!geneIndex.has(name)) {
      error('Choose a gene identifier that occurs exactly once in the selected matrix.');
      return;
    }
    error('');
    selectedGenes.add(name);
    ui.gene.value = '';
    suggest('');
    chips();
  }
  function restoreGMT(config) {
    ui.gmtFile.value = '';
    selectedGMT = config?.gmtFile || null;
    ui.gmtName.textContent = selectedGMT?.name || '';
    ui.gmt.value = config?.gmtText || '';
  }
  async function selectedCatalog(choice, curated, identifiers, signal) {
    if (choice === 'reactome') {
      return curated
        .filter((item) => item.members.some((gene) => identifiers.has(gene)))
        .map((item) => ({
          ...item,
          id: 'Reactome_2022:' + item.id,
          source: 'Human Reactome_2022 (Enrichr)'
        }));
    }
    if (choice === 'gmt') {
      notify('Reading local GMT gene set definitions…');
      const text = selectedGMT ? await selectedGMT.text() : ui.gmt.value;
      signal.throwIfAborted();
      const sets = parseGMT(text, { source: 'Local GMT', idPrefix: 'local' });
      if (!sets.length) throw Error('Add at least one gene set with tab-separated members.');
      return sets;
    }
    notify('Reading MSigDB gene set definitions…');
    return loadCollection(choice, { signal });
  }
  async function applyCollection(active) {
    const mounted = last;
    const choice = ui.catalog.value;
    const gmtText = ui.gmt.value,
      gmtFile = selectedGMT;
    const sameSource =
      choice === mounted.config.catalog &&
      (choice !== 'gmt' || (gmtText === mounted.config.gmtText && gmtFile === mounted.config.gmtFile));
    if (!sameSource) {
      const paths = await selectedCatalog(
        choice,
        mounted.curated,
        mounted.identifiers,
        catalogAbort.signal
      );
      if (active !== epoch || mounted !== last) return;
      const patch = { collectionId: choice, pathways: paths };
      if (onLibraryChange(patch, mounted.session) === false)
        throw Error('The open study changed. Reopen its gene set collection.');
      Object.assign(mounted.session, patch);
      mounted.config = { ...mounted.config, catalog: choice, gmtText, gmtFile };
    }
    if (active === epoch) dismiss();
  }
  async function build(event) {
    event.preventDefault();
    if (ui.build.disabled || (!worker && !collectionOnly)) return;
    const active = epoch;
    try {
      error('');
      lock(true);
      catalogAbort = new AbortController();
      if (collectionOnly) {
        await applyCollection(active);
        return;
      }
      const gmtText = ui.gmt.value;
      const config = {
        title: ui.title.value.trim() || schema.name,
        population: ui.population.value,
        visit: ui.visit.value,
        participant: ui.participant.value || null,
        arm: ui.arm.value || null,
        baseline: ui.baseline.value,
        followup: ui.followup.value,
        embedding: ui.embedding.value,
        axisGenes: ui.embedding.value ? [] : [ui.axisX.value.trim(), ui.axisY.value.trim()],
        layer: ui.layer.value,
        symbolColumn: ui.symbols.value,
        normalization: ui.normalization.value,
        geneCatalog: ui.geneCatalog.value,
        rankMetric: ui.rankMetric.value,
        includeArtifacts: ui.artifactOption.hidden || ui.includeArtifacts.checked,
        genes: [...selectedGenes],
        pathways: [...selectedPaths],
        customPathways: []
      };
      if (ui.gene.value.trim()) throw Error('Add the gene you typed or clear the gene field.');
      const roles = [config.population, config.visit, config.participant, config.arm].filter(Boolean);
      if (new Set(roles).size !== roles.length)
        throw Error('Assign a different observation column to each study field.');
      if (
        !config.embedding &&
        (!config.axisGenes.every((g) => geneIndex.has(g)) || config.axisGenes[0] === config.axisGenes[1])
      )
        throw Error('Choose two distinct measured genes or an existing embedding.');
      const choice = ui.catalog.value;
      if (
        onLibraryChange &&
        last?.file === file &&
        last.session &&
        Object.keys(config).every((k) => JSON.stringify(config[k]) === JSON.stringify(last.config[k]))
      ) {
        await applyCollection(active);
        return;
      }
      const matrix = schema.layers.find((m) => m.id === config.layer);
      progress.start({
        name: schema.name,
        cells: schema.nObs,
        features: matrix?.shape?.[1],
        layer: config.layer,
        baseline: config.baseline,
        followup: config.followup,
        metric: config.rankMetric
      });
      dialog.classList.add('im-scanning');
      const stageHeading = progress.panel.querySelector('h2');
      stageHeading.id = 'im-progress-title';
      dialog.setAttribute('aria-labelledby', stageHeading.id);
      dialog.scrollTop = 0;
      progress.panel.querySelector('button').focus({ preventScroll: true });
      const catalog = config.layer
        ? await selectedCatalog(choice, library, geneIndex, catalogAbort.signal)
        : [];
      if (epoch !== active) return;
      notify('Preparing your selected visits…');
      const result = await worker.request('build', { config });
      if (epoch !== active) return;
      const ranked = result.ranking?.genes || [];
      const current = worker;
      const session =
        config.layer ||
        ranked.length ||
        catalog.length ||
        result.mapParticipants ||
        result.mapFacetColumns.length
          ? {
              request: (type, args) => current.request(type, args),
              close: () => current.close(),
              analysis: createGseaClient(file, config),
              editable: true,
              species,
              collectionId: choice,
              mapParticipants: result.mapParticipants,
              mapFacetColumns: result.mapFacetColumns,
              readMapFacet: (column) => current.request('mapFacet', { column }),
              allGenes: geneNames,
              sameFile: last?.file === file,
              genes: ranked,
              ranking: result.ranking,
              pathways: catalog
            }
          : null;
      await onStudy(result.study, result.points, false, session);
      if (epoch !== active) return;
      if (session) worker = null;
      last = {
        file,
        session,
        curated: library,
        identifiers: geneIndex,
        config: { ...config, catalog: choice, gmtText, gmtFile: selectedGMT }
      };
      dismiss();
    } catch (e) {
      if (epoch === active) {
        lock(false);
        notify('');
        error(e.message);
        ui.build.focus({ preventScroll: true });
      }
    }
  }
  ui.form.addEventListener('submit', build);
  ui.close.onclick = ui.cancel.onclick = dismiss;
  dialog.addEventListener('cancel', (e) => {
    e.preventDefault();
    dismiss();
  });
  ui.replace.onclick = showPick;
  ui.file.onchange = () => {
    if (ui.file.files.length) void inspect(ui.file.files[0]);
  };
  ui.pick.addEventListener('dragover', (e) => e.preventDefault());
  ui.pick.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) void inspect(e.dataTransfer.files[0]);
  });
  ui.visit.onchange = () => void loadLevels();
  ui.baseline.onchange = ui.followup.onchange = setReady;
  ui.population.onchange =
    ui.participant.onchange =
    ui.arm.onchange =
      () => {
        showSummary();
        setReady();
      };
  ui.technical.onchange = () => updateColumns();
  ui.catalog.onchange = showCatalog;
  ui.geneCatalog.onchange = setReady;
  ui.gmt.oninput = () => {
    selectedGMT = null;
    ui.gmtFile.value = '';
    ui.gmtName.textContent = '';
    setReady();
  };
  ui.layer.onchange = () => void loadMatrix();
  ui.symbols.onchange = () => void loadGenes();
  ui.normalization.onchange = showSummary;
  ui.embedding.onchange = () => {
    ui.axes.hidden = !!ui.embedding.value;
    showSummary();
  };
  ui.add.onclick = addGene;
  for (const input of [ui.gene, ui.axisX, ui.axisY]) input.oninput = () => suggest(input.value);
  ui.gene.onkeydown = (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addGene();
    }
  };
  ui.gmtFile.onchange = () => {
    selectedGMT = ui.gmtFile.files[0] || null;
    if (selectedGMT) ui.gmt.value = '';
    ui.gmtName.textContent = selectedGMT?.name || '';
    error('');
    setReady();
  };
  return {
    open,
    async autoOpen() {
      const local = window.SCTRIAL_LOCAL;
      if (local?.file) {
        open();
        void inspect({ ...local.file, session: local.session });
        return true;
      }
      if (location.hash === '#open') {
        open();
        return true;
      }
      return false;
    }
  };
}
