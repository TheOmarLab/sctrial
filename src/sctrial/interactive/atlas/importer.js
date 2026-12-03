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
import { createImportedResults } from './imported-results.js';
import { defaultStudyTitle } from './study-title.js';
import { announce } from './activity.js';
import { listPathways } from './curated-pathways.js';
import { createImportProgress } from './import-progress.js';
import { CATALOG_COLLECTIONS, MSIGDB_RELEASE, loadCollection, parseGMT } from './pathway-catalog.js';
import { nounFor } from './display-text.js';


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

async function readStoredResult(client, resultId) {
  const record = await client.request('storedGsea', {resultId});
  if (record.hasStoredCurves)
    record.readCurve = rowId => client.request('storedGseaCurve', {resultId, rowId});
  return record;
}

async function exportH5ad(file, runs, progress, signal) {
  signal.throwIfAborted();
  const writer = workerClient(progress);
  const stop = () => writer.close();
  signal.addEventListener('abort', stop, { once: true });
  try {
    return await writer.request('exportH5ad', { file, runs });
  } finally {
    signal.removeEventListener('abort', stop);
    writer.close();
  }
}

// Isolate permutation runs so stopping GSEA preserves the open atlas and its map worker.
export function createGseaClient(file = null, config = null) {
  let client = null,
    activeMapping = null,
    generation = 0;
  function close() {
    generation++;
    client?.close();
    client = null;
  }
  return {
    close,
    async run(params, progress, signal, mapping = config) {
      signal?.throwIfAborted();
      const key = JSON.stringify(mapping);
      if (key !== activeMapping) {
        // Rankings are cached inside a worker and belong to one exact study design.
        close();
        activeMapping = key;
      }
      const active = ++generation;
      client ??= workerClient(() => {});
      const thisClient = client;
      const stop = () => {
        if (active === generation) close();
      };
      signal?.addEventListener('abort', stop, { once: true });
      try {
        const result = await thisClient.request('gsea', { file, config: mapping, params }, progress);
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
    <section data-im="savedStudies" class="im-saved-studies" hidden aria-label="Saved studies"></section>
    <label class="im-drop"><strong>Choose an H5AD file</strong><span>or drop it here</span><input data-im="file" type="file" accept=".h5ad,.h5,.hdf5" aria-label="Choose an H5AD file"></label>
  </section>
  <form data-im="form" hidden>
    <div class="im-file"><strong data-im="name"></strong><span data-im="size"></span><button type="button" data-im="replace">Change file</button></div>
    <button class="im-stored-open" type="button" data-im="openStored" hidden>Open stored GSEA results</button>
    <button class="im-stored-open" type="button" data-im="useStored" hidden>Open results as current study</button>
    <div class="im-summary" data-im="summary" aria-label="Detected study metadata"></div>
    <fieldset class="im-primary"><legend>Compare visits</legend>
      <div class="im-grid">
        <label>Reference visit<select data-im="baseline" required></select></label>
        <label>Comparison visit<select data-im="followup" required></select></label>
      </div><button type="button" class="im-link" data-im="reverseVisits">Swap reference and comparison</button>
      <small data-im="visitHint" hidden>Choose the order of the two observed visits.</small>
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
      <section class="im-pin-sets" data-im="pinPanel" aria-label="Pin gene sets from this collection">
        <label>Pin gene sets from this collection<input type="search" data-im="pathSearch" placeholder="Search gene sets"></label>
        <div data-im="pathPins" class="im-chips" aria-label="Pinned gene sets"></div>
        <small data-im="pathCount" role="status"></small>
        <div class="im-paths" data-im="pathways"></div>
        <div class="im-pages" data-im="pathPages" hidden><button type="button" data-im="pathBack">Previous</button><button type="button" data-im="pathNext">Next</button></div>
      </section>
      </fieldset>
    </details>
    <fieldset data-im="custom" hidden><legend>Local GMT library</legend>
      <label>Choose a GMT file <input type="file" data-im="gmtFile" accept=".gmt,.txt"></label><small data-im="gmtName"></small>
      <label>Or paste GMT rows<textarea data-im="gmt" rows="3" spellcheck="false" placeholder="Name&#9;Description&#9;Gene1&#9;Gene2"></textarea></label>
      <small>Set members must match the selected gene identifiers.</small>
    </fieldset>
    <div class="im-actions"><button type="button" data-im="cancel">Cancel</button><button type="button" data-im="participants" hidden>Open participant analyses</button><button type="submit" data-im="build">Explore study</button></div>
  </form>
  <p class="im-status" data-im="status" role="status" aria-live="polite"></p>
  <div class="im-error" data-im="error" role="alert" hidden></div>`;

function setOptions(select, entries, selected) {
  const options = entries.map(([value, label]) => new Option(label, value));
  select.replaceChildren(...options);
  if (entries.some(([value]) => value === selected)) select.value = selected;
}

function catalogOptions(select, selected) {
  select.replaceChildren(new Option('No collection selected', 'none'), new Option('Three curated human Reactome pathways', 'reactome'));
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

export function setupImporter({ onStudy, onParticipantStudy, onParticipantCSV, onResultsStudy, hasOpenStudy, resumeSaved, clearSaved, onLibraryChange, onStatus = () => {}, sessionStore,
  onSessionError = () => {}, onSessionSaving = () => {}, onSessionReady = () => {} }) {
  const dialog = document.createElement('dialog');
  dialog.className = 'im-dialog';
  dialog.setAttribute('aria-labelledby', 'im-title');
  dialog.innerHTML = dialogHTML;
  document.body.append(dialog);
  const ui = Object.fromEntries([...dialog.querySelectorAll('[data-im]')].map((el) => [el.dataset.im, el]));
  const openStored = createImportedResults();
  const suggestions = dialog.querySelector('datalist');
  const progress = createImportProgress(dismiss);
  ui.form.after(progress.panel);
  let worker = null,
    file = null,
    schema = null,
    species = '',
    collectionOnly = false,
    opener = null;
  let geneNames = [],
    geneIndex = new Set(),
    selectedGenes = new Set(),
    selectedPaths = new Map();
  let collectionRead = null,
    pinPage = 0,
    pinnedCatalog = [],
    gmtVersion = 0,
    gmtNamespace;
  const savingSources = new WeakMap();
  const reportSessions = new WeakMap();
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
  // The HDF5 library reports a failure as a multi-line call trace. The alert
  // states the problem in a sentence and keeps the trace for a bug report.
  function describeFailure(text) {
    if (/not an hdf5 file|file signature not found/i.test(text))
      return ['This file is not an HDF5 file. Choose an AnnData file saved as .h5ad.', text];
    if (/truncated file|file has been truncated/i.test(text))
      return ['This H5AD file is incomplete: it is smaller than its header states. Copy or download it again.', text];
    if (/HDF5-DIAG|#\d{3}: |\bH5[A-Z][A-Za-z]*\.c\b/.test(text))
      return [
        'This H5AD file could not be read. It may be incomplete, or it may use an HDF5 feature that this reader does not support.',
        text
      ];
    return [text, ''];
  }
  let shownError = '';
  function error(message) {
    const [plain, trace] = describeFailure(String(message || ''));
    shownError = plain;
    ui.error.replaceChildren(plain);
    if (trace) {
      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = 'Technical details';
      const body = document.createElement('pre');
      body.textContent = trace;
      details.append(summary, body);
      ui.error.append(details);
    }
    ui.error.hidden = !plain;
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
    } else if (id === 'none') {
      ui.catalogHint.textContent = 'Use GSEA results stored in this file or choose a collection.';
    } else if (id === 'reactome') {
      ui.catalogHint.textContent = 'Interferon, TCR and MHC class II gene sets from human Reactome.';
    } else {
      ui.catalogHint.textContent = 'Browse the gene sets in your GMT file and score them on selection.';
    }
    setReady();
  }
  function setReady() {
    ui.rankOptions.hidden = ui.geneCatalog.value !== 'top4000';
    ui.reverseVisits.disabled = loadingVisits || !ui.baseline.value || !ui.followup.value ||
      ui.baseline.value === ui.followup.value;
    ui.visitHint.hidden =
      !ui.visit.value ||
      loadingVisits ||
      Boolean(ui.baseline.value && ui.followup.value && ui.baseline.value !== ui.followup.value);
    const missingGMT = ui.catalog.value === 'gmt' && !selectedGMT && !ui.gmt.value.trim();
    const fields = roles.map(role => ui[role].value).filter(Boolean);
    const duplicated = !collectionOnly && schema && new Set(fields).size !== fields.length;
    const duplicateMessage = 'Assign a different observation column to each study field.';
    if (duplicated) error(duplicateMessage);
    else if (shownError === duplicateMessage) error('');
    ui.participants.hidden = collectionOnly || !onParticipantStudy || !ui.participant.value;
    ui.participants.disabled = busy || loadingVisits || loadingGenes || missingGMT || duplicated;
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
      duplicated ||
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
    ui.openStored.disabled = ui.useStored.disabled = ui.replace.disabled = value;
    setReady();
  }
  function release() {
    epoch++;
    resetCatalogRead();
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
    ui.savedStudies.hidden = true;
    ui.savedStudies.replaceChildren();
    ui.file.value = '';
    dialog.querySelector('h2').textContent = 'Open an H5AD';
    notify('');
    error('');
    void showSavedStudies();
  }
  async function showSavedStudies(source = null) {
    if (!sessionStore) { if (source) void inspect(source); return; }
    const inspection = epoch;
    const current = () => epoch === inspection && !ui.pick.hidden;
    try {
      const studies = await sessionStore.listStudies();
      if (!current()) return;
      const records = [];
      for (const record of studies) {
        if (source && !await sessionStore.sameFile(source, record, current, window.SCTRIAL_LOCAL)) continue;
        if (!current()) return;
        records.push(record);
      }
      if (!current()) return;
      if (source && !records.length) { void inspect(source); return; }
      const content = document.createDocumentFragment();
      const heading = document.createElement('h3');
      heading.textContent = source ? 'Saved studies for this file' : 'Saved studies on this device';
      content.append(heading);
      for (const {id, title, source: stored, count, mode, embeddedTables} of records) {
        const row = document.createElement('div');
        row.className = 'im-saved-study';
        const info = document.createElement('div'), label = document.createElement('strong'), detail = document.createElement('small');
        label.textContent = title;
        const kind = mode === 'resultsOnly' ? 'Stored results' : mode === 'participantCsv' ? 'Participant CSV' : mode === 'participantsOnly' ? 'Participants' : 'Atlas';
        const embedded = embeddedTables === undefined
          ? (mode === 'resultsOnly' ? 'Embedded GSEA results' : '')
          : embeddedTables + ' embedded GSEA table' + (embeddedTables === 1 ? '' : 's');
        detail.textContent = [stored.name, kind, embedded, count + ' browser GSEA run' + (count === 1 ? '' : 's'),
          'ID ' + id.slice(0, 8)].filter(Boolean).join(' · ');
        detail.title = id;
        info.append(label, detail);
        const resume = document.createElement('button'), remove = document.createElement('button');
        resume.type = remove.type = 'button';
        resume.textContent = 'Resume';
        if (stored.kind === 'launcher' && !await sessionStore.matchesLauncher(stored, window.SCTRIAL_LOCAL)) {
          resume.disabled = true;
          detail.append(stored.sha256 ? ' · Launch this H5AD at this address to resume'
            : ' · This older session requires its original running launcher');
        }
        resume.setAttribute('aria-label', 'Resume ' + title + ', ' + id.slice(0, 8));
        resume.onclick = async () => {
          resume.disabled = true;
          try { await resumeSaved(id, current); }
          catch (e) { error(e.message); }
          finally { resume.disabled = false; }
        };
        remove.textContent = 'Clear';
        remove.setAttribute('aria-label', 'Clear ' + title + ', ' + id.slice(0, 8));
        remove.onclick = async () => {
          try {
            if (await clearSaved(id, stored.name) && current()) await showSavedStudies(source);
          } catch (e) { error(e.message); }
        };
        row.append(info, resume);
        if (resume.disabled) {
          const download = document.createElement('button');
          download.type = 'button';
          download.textContent = 'Download saved work';
          download.onclick = async () => {
            download.disabled = true;
            try {
              const {name, blob} = await sessionStore.downloadLauncherWork(id);
              if (!current()) return;
              const link = document.createElement('a');
              link.href = URL.createObjectURL(blob);
              link.download = name.replace(/\.h5ad$/i, '') + '-saved-work.json';
              link.click();
              announce('export');
              setTimeout(() => URL.revokeObjectURL(link.href), 30000);
            } catch (e) {
              if (current()) error('Could not download saved work. ' + e.message);
            } finally {
              download.disabled = false;
            }
          };
          row.append(download);
        }
        row.append(remove);
        content.append(row);
      }
      if (source) {
        const create = document.createElement('button');
        create.type = 'button';
        create.textContent = 'Start a new study with this file';
        create.onclick = () => void inspect(source);
        content.append(create);
      }
      if (current()) {
        ui.savedStudies.replaceChildren(content);
        ui.savedStudies.hidden = !records.length;
        notify('');
      }
    } catch (e) {
      if (!current()) return;
      if (source) await inspect(source);
      error('Could not check saved studies. ' + e.message);
    }
  }
  function chooseFile(source) {
    release();
    ui.savedStudies.hidden = true;
    error('');
    notify('Checking for saved studies of this file…');
    void showSavedStudies(source);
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
  function resetCatalogRead() {
    collectionRead?.controller.abort();
    collectionRead = null;
    pinnedCatalog = [];
    pinPage = 0;
    ui.pathways.replaceChildren();
    ui.pathPages.hidden = true;
    ui.pathCount.textContent = '';
  }
  function selectedCatalog() {
    if (!collectionRead) {
      const controller = new AbortController();
      const request = { controller };
      request.promise = readCatalog(ui.catalog.value, controller.signal).catch((e) => {
        if (collectionRead === request) collectionRead = null;
        throw e;
      });
      collectionRead = request;
    }
    return collectionRead.promise;
  }
  function pinChips() {
    ui.pathPins.replaceChildren(...Array.from(selectedPaths, ([id, item]) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = item.label + ' ×';
      button.title = item.source || item.label;
      button.setAttribute('aria-label', 'Unpin ' + item.label);
      button.onclick = () => {
        selectedPaths.delete(id);
        paths();
        ui.pathSearch.focus();
      };
      return button;
    }));
  }
  function paths() {
    pinChips();
    const query = ui.pathSearch.value.trim().toUpperCase().split(/[\s_]+/).filter(Boolean);
    const matches = query.length
      ? pinnedCatalog.filter(item => query.every(word => item.label.toUpperCase().includes(word)))
      : pinnedCatalog;
    const size = 20;
    pinPage = Math.min(pinPage, Math.max(0, Math.ceil(matches.length / size) - 1));
    const start = pinPage * size;
    const end = Math.min(matches.length, start + size);
    ui.pathCount.textContent = (end ? (start + 1) + '–' + end + ' of ' + matches.length.toLocaleString() : '0 matching') +
      ' ' + nounFor(matches.length, 'gene set') + ' · ' + selectedPaths.size + ' pinned';
    ui.pathways.replaceChildren(...matches.slice(start, end).map((item, i) => {
      const label = document.createElement('label');
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.value = item.id;
      const overlap = item.members.reduce((n, g) => n + Number(geneIndex.has(g)), 0);
      checkbox.disabled = !overlap;
      checkbox.checked = selectedPaths.has(item.id);
      checkbox.onchange = () => {
        if (checkbox.checked) selectedPaths.set(item.id, item);
        else selectedPaths.delete(item.id);
        paths();
        ui.pathways.querySelectorAll('input')[i]?.focus({preventScroll:true});
      };
      const title = document.createElement('span');
      title.textContent = item.label;
      const coverage = document.createElement('small');
      coverage.textContent = overlap + '/' + item.members.length + ' measured';
      label.append(checkbox, title, coverage);
      return label;
    }));
    ui.pathPages.hidden = matches.length <= size;
    ui.pathBack.disabled = !pinPage;
    ui.pathNext.disabled = end >= matches.length;
  }
  async function showPinChoices() {
    ui.pinPanel.hidden = !ui.layer.value || (ui.catalog.value === 'none' && !selectedPaths.size);
    if (ui.pinPanel.hidden || !ui.signalOptions.open || collectionOnly || !dialog.open || ui.form.hidden) return;
    if (ui.catalog.value === 'gmt' && !selectedGMT && !ui.gmt.value.trim()) {
      ui.pathCount.textContent = 'Choose or paste a GMT to list its gene sets.';
      return;
    }
    ui.pathCount.textContent = 'Reading collection…';
    const pending = selectedCatalog();
    try {
      const sets = await pending;
      if (collectionRead?.promise !== pending) return;
      pinnedCatalog = sets;
      paths();
    } catch (e) {
      if (e.name !== 'AbortError' && !collectionRead && dialog.open && !ui.form.hidden) ui.pathCount.textContent = e.message;
    }
  }
  function changePinSource() {
    resetCatalogRead();
    ui.pathSearch.value = '';
    pinChips();
    showCatalog();
    void showPinChoices();
  }
  ui.signalOptions.addEventListener('toggle', showPinChoices);
  ui.pathSearch.oninput = () => { pinPage = 0; paths(); };
  ui.pathSearch.onkeydown = e => { if (e.key === 'Enter') e.preventDefault(); };
  ui.pathBack.onclick = () => { if (pinPage) pinPage--; paths(); };
  ui.pathNext.onclick = () => { pinPage++; paths(); };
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
      else if (initial) selectedGenes = new Set();
      else selectedGenes = new Set([...selectedGenes].filter((n) => geneIndex.has(n)));
      ui.signals.hidden = !matrix;
      if (!matrix) ui.geneCatalog.value = 'manual';
      ui.geneCatalog.disabled = ui.catalog.disabled = !matrix;
      chips();
      for (const [id, item] of selectedPaths) {
        if (!item.members.some(g => geneIndex.has(g))) selectedPaths.delete(id);
      }
      void showPinChoices();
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
      setOptions(ui.baseline, list, previous?.baseline ?? (values.length === 1 ? values[0] : suggested.baseline));
      setOptions(ui.followup, list, previous?.followup ?? suggested.followup);
      if (values.length < 2) {
        ui.advanced.open = true;
        ui.visitHint.textContent = 'Maps compare two observed visits. Participant analyses can use a single visit.';
      } else {
        ui.visitHint.textContent = 'Choose the order of the two observed visits.';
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
  async function inspect(source, previous = null, section = '', saved = null) {
    release();
    const active = epoch;
    if (saved?.config?.definitions) {
      collectionRead = {controller: new AbortController(), promise: Promise.resolve(saved.config.definitions)};
    }
    file = source;
    ui.pick.hidden = true;
    ui.form.hidden = true;
    ui.status.hidden = false;
    error('');
    const restoring = saved && saved.config.mode !== 'resultsOnly';
    if (restoring) {
      startProgress({name: source.name, baseline: previous.baseline, followup: previous.followup,
        layer: previous.layer, metric: previous.rankMetric});
      notify('Restoring ' + source.name);
    } else notify('Reading H5AD metadata…');
    try {
      worker = workerClient((message) => {
        if (epoch === active) notify(message);
      });
      const result = await worker.request('open', { file: source });
      if (epoch !== active) return;
      schema = result.schema;
      const stored = schema.storedGsea;
      ui.openStored.hidden = !stored?.length;
      ui.useStored.hidden = !stored?.length || !hasOpenStudy() || Boolean(saved);
      if (stored?.length) {
        const count = stored.reduce((n, record) => n + record.terms.length, 0);
        ui.openStored.textContent = (ui.useStored.hidden ? 'Open' : 'Preview') + ' stored GSEA results (' + count.toLocaleString() + ' pathway ' + nounFor(count, 'result') + ')';
      }
      ui.name.textContent = schema.name;
      ui.title.value = previous?.title ?? defaultStudyTitle(schema.name);
      ui.size.textContent = schema.nObs.toLocaleString() + ' cells';
      dialog.querySelector('h2').textContent = previous ? 'Study settings' : 'Review your study';
      ui.build.textContent = previous ? 'Apply changes' : 'Explore study';
      const detected = detectRoles(schema.obsColumns);
      species = speciesFor([result.organism || '']);
      ui.technical.checked = false;
      updateColumns(previous || detected);
      ui.advanced.open = (previous && !['features', 'visits'].includes(section)) || !(ui.population.value && ui.visit.value);
      ui.signalOptions.open = section === 'features';
      ui.geneCatalog.value = previous?.geneCatalog || 'top4000';
      ui.rankMetric.value = previous?.rankMetric || 'variance';
      ui.includeArtifacts.checked = previous?.includeArtifacts !== false;
      const defaultCatalog = species === 'Hs' ? 'Hs:h.all' : species === 'Mm' ? 'Mm:mh.all' : 'none';
      catalogOptions(ui.catalog, previous?.catalog || defaultCatalog);
      const sources = schema.coordinateSources;
      const preferred = sources.find(s => s.recognized && /umap/i.test(s.key)) || sources.find(s => s.recognized);
      const projection = previous ? previous.embedding || '' : preferred?.key || '';
      const choices = sources.map(s => [s.key, s.recognized ? s.key :
        s.key + ' · ' + (s.axes ? s.axes.join(' × ') : 'columns 1 and 2') + ' (' + (s.unit || 'stored values') + ')']);
      setOptions(ui.embedding, [...choices, ['', 'Two measured genes']], projection);
      ui.axes.hidden = !!ui.embedding.value;
      ui.axisX.value = previous?.axisGenes?.[0] || '';
      ui.axisY.value = previous?.axisGenes?.[1] || '';
      const matrices = schema.layers.map((m) => m.id);
      setOptions(
        ui.layer,
        matrices.length ? matrices.map((n) => [n, n]) : [['', 'No expression matrix']],
        previous?.layer ?? matrixDefaults(schema.layers)?.id
      );
      selectedPaths = new Map((previous?.customPathways || []).map(item => [item.id, item]));
      ui.pathSearch.value = '';
      restoreGMT(previous);
      ui.gene.value = '';
      showCatalog();
      if (!ui.embedding.value) ui.advanced.open = true;
      ui.form.hidden = Boolean(restoring);
      await Promise.all([loadLevels(previous), loadMatrix(previous, true)]);
      if (epoch === active) {
        notify('');
        if (section === 'visits') ui.followup.focus();
      }
    } catch (e) {
      if (active !== epoch) return;
      showPick();
      error(e.message);
      if (saved) throw e;
    }
  }
  function open({ remap = false, section = '' } = {}) {
    if (!dialog.open) opener = document.activeElement;
    showPick();
    if (!dialog.open) dialog.showModal();
    if (!remap || !last) return;
    if (section === 'collection' && last.session && onLibraryChange) {
      collectionOnly = true;
      ui.openStored.hidden = ui.useStored.hidden = true;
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
    gmtNamespace = config?.gmtNamespace || ('local' + ++gmtVersion);
    ui.gmtFile.value = '';
    selectedGMT = config?.gmtFile || null;
    ui.gmtName.textContent = selectedGMT?.name || '';
    ui.gmt.value = config?.gmtText || '';
  }
  async function readCatalog(choice, signal) {
    if (choice === 'none') return [];
    if (choice === 'reactome') {
      return (await listPathways()).map((item) => ({
        ...item,
        id: 'Reactome_2022:' + item.id,
        source: 'Human Reactome_2022 (Enrichr)'
      }));
    }
    if (choice === 'gmt') {
      notify('Reading local GMT gene set definitions…');
      const prefix = gmtNamespace;
      const text = selectedGMT ? await selectedGMT.text() : ui.gmt.value;
      signal.throwIfAborted();
      const sets = parseGMT(text, { source: 'Local GMT', idPrefix: prefix });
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
      const paths = await selectedCatalog();
      if (active !== epoch || mounted !== last) return;
      const patch = { collectionId: choice, pathways: paths };
      if (onLibraryChange(patch, mounted.session) === false)
        throw Error('The open study changed. Reopen its gene set collection.');
      Object.assign(mounted.session, patch);
      mounted.config = { ...mounted.config, catalog: choice, gmtText, gmtFile, gmtNamespace };
      await saveSession(mounted);
    }
    if (active === epoch) dismiss();
  }
  async function saveSession(mounted) {
    if (!sessionStore || !mounted.session) return;
    const session = mounted.session;
    if (session.cleared) return;
    const config = {...mounted.config, ranking: session.ranking, definitions: session.pathways,
      embeddedTables: session.storedGsea.length};
    try {
      onSessionSaving(session);
      if (session.sessionId || savingSources.has(mounted.file)) {
        session.sessionId ||= await savingSources.get(mounted.file);
        await sessionStore.updateConfig(session.sessionId, config);
      } else {
        const pending = sessionStore.createStudy(mounted.file, config);
        savingSources.set(mounted.file, pending);
        try { session.sessionId = await pending; }
        finally { savingSources.delete(mounted.file); }
      }
      await onSessionReady(session);
    } catch (error) {
      onSessionError('The browser could not save this study for refresh. ' + error.message, session);
    }
  }
  function startProgress(metadata) {
    progress.start(metadata);
    dialog.classList.add('im-scanning');
    const heading = progress.panel.querySelector('h2');
    heading.id = 'im-progress-title';
    dialog.setAttribute('aria-labelledby', heading.id);
    dialog.scrollTop = 0;
    if (dialog.open) progress.panel.querySelector('button').focus({preventScroll: true});
  }
  async function build(event, saved = null, participantsOnly = false) {
    event?.preventDefault();
    if ((participantsOnly ? ui.participants.disabled || !onParticipantStudy || !ui.participant.value : ui.build.disabled) ||
        (!worker && !collectionOnly)) return;
    const active = epoch;
    try {
      error('');
      lock(true);
      if (collectionOnly) {
        await applyCollection(active);
        return;
      }
      const gmtText = ui.gmt.value;
      const config = {
        ...(participantsOnly ? {mode: 'participantsOnly'} : {}),
        title: ui.title.value.trim() || defaultStudyTitle(schema.name),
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
        pathways: [],
        customPathways: [...selectedPaths.values()]
      };
      if (ui.gene.value.trim()) throw Error('Add the gene you typed or clear the gene field.');
      if (
        !participantsOnly && !config.embedding &&
        (!config.axisGenes.every((g) => geneIndex.has(g)) || config.axisGenes[0] === config.axisGenes[1])
      )
        throw Error('Choose two distinct measured genes or an existing embedding.');
      const choice = ui.catalog.value;
      if (
        !participantsOnly && !last?.session?.participantsOnly && onLibraryChange &&
        last?.file === file &&
        last.session &&
        Object.keys(config).every((k) => JSON.stringify(config[k]) === JSON.stringify(last.config[k]))
      ) {
        await applyCollection(active);
        return;
      }
      const matrix = schema.layers.find((m) => m.id === config.layer);
      startProgress({
        name: schema.name,
        cells: schema.nObs,
        features: matrix?.shape?.[1],
        layer: config.layer,
        baseline: config.baseline,
        followup: config.followup,
        metric: config.rankMetric
      });
      const catalog = config.layer
        ? await selectedCatalog()
        : [];
      if (epoch !== active) return;
      const visitLevels = Array.from(ui.baseline.options, option => option.value).filter(Boolean);
      let result;
      if (participantsOnly) {
        notify('Preparing participant analyses…');
        const {population, visit, participant, arm, layer, symbolColumn, normalization} = config;
        const metadata = {title: config.title.replace(/\.h5ad$/i, ''), availableVisitCount: visitLevels.length,
          mapping: {population: population || null, visit: visit || null, participant, arm, layer, symbolColumn,
            normalization, baseline: config.baseline || null, followup: config.followup || null}};
        const study = await worker.request('participantSetup', {metadata});
        result = {study: {study, visits: visitLevels.map(label => ({id: label, label})), arms: [], populations: [],
          features: [
            ...config.genes.map(label => ({id: 'gene:' + label, label, kind: 'gene'})),
            ...config.customPathways.map(set => ({...set, kind: 'pathway'}))
          ]}};
      } else {
        notify('Preparing your selected visits…');
        result = await worker.request('build', { config, savedRanking: saved?.config.ranking });
      }
      if (epoch !== active) return;
      const ranked = result.ranking?.genes || [];
      const current = worker;
      const sourceFile = file;
      const session = {
        request: (type, args, progress) => current.request(type, args, progress),
        filename: sourceFile.name,
        fromLauncher: !(sourceFile instanceof Blob) && sourceFile.url === '/local/h5ad',
        participantsOnly,
        sessionId: saved?.id ?? (last?.file === sourceFile ? last.session?.sessionId : null),
        cleared: !saved && last?.file === sourceFile && last.session?.cleared,
        restoredRuns: saved?.runs || [],
        exportH5ad: (runs, progress, signal) => exportH5ad(sourceFile, runs, progress, signal),
        close: () => current.close(),
        analysis: createGseaClient(file, config),
        editable: true,
        includeArtifacts: config.includeArtifacts,
        storedGsea: schema.storedGsea || [],
        readStoredGsea: (resultId) => readStoredResult(current, resultId),
        species,
        collectionId: choice,
        visitLevels,
        readContrastLevels: (field, atVisit) => current.request('contrastLevels', { field, atVisit, visit: config.visit }),
        mapParticipants: result.mapParticipants,
        mapFacetColumns: result.mapFacetColumns,
        readMapFacet: (column) => current.request('mapFacet', { column }),
        allGenes: geneNames,
        sameFile: last?.file === file && Boolean(last.session?.participantsOnly) === participantsOnly,
        visitsSwapped: last?.file === file && config.baseline === last.config.followup &&
          config.followup === last.config.baseline && choice === last.config.catalog &&
          (choice !== 'gmt' || (gmtText === last.config.gmtText && selectedGMT === last.config.gmtFile)) &&
          Object.keys(config).every(k => ['baseline', 'followup'].includes(k) ||
            JSON.stringify(config[k]) === JSON.stringify(last.config[k])),
        genes: ranked,
        ranking: result.ranking,
        pathways: catalog
      };
      result.study.study.availableVisitCount = visitLevels.length;
      if (participantsOnly) await onParticipantStudy(result.study, session);
      else await onStudy(result.study, result.points, false, session);
      if (epoch !== active) return;
      if (!saved) announce('h5ad-opened');
      worker = null;
      last = {
        file,
        session,
        config: { ...config, catalog: choice, gmtText, gmtFile: selectedGMT, gmtNamespace }
      };
      const mounted = last;
      dismiss();
      if (saved) await onSessionReady(session);
      else await (session.storageReady = saveSession(mounted));
      return true;
    } catch (e) {
      if (epoch === active) {
        lock(false);
        notify('');
        error(e.message);
        ui.build.focus({ preventScroll: true });
      }
      if (saved) throw e;
    }
  }
  async function viewStored(saved, commit) {
    const client = worker, sourceFile = file;
    const records = schema?.storedGsea;
    if (!client || !records?.length) return;
    const recovery = reportSessions.get(sourceFile) || {
      sessionId: saved?.id, filename: sourceFile.name, resultsOnly: true, view: saved?.view
    };
    reportSessions.set(sourceFile, recovery);
    const saveSelection = (view) => {
      recovery.view = view;
      if (commit && recovery.sessionId && !recovery.cleared) {
        sessionStore.saveView(recovery.sessionId, view)
          .catch(e => onSessionError('Could not save the selected GSEA result. ' + e.message, recovery));
      }
    };
    const showResults = async () => {
      const opened = await openStored(sourceFile.name, records, id => readStoredResult(client, id),
        {view: recovery.view, onViewChange: saveSelection,
          onClose: commit ? () => document.getElementById('resumeStoredResults')?.focus({preventScroll: true}) : null});
      if (!opened) throw Error('The saved GSEA result table could not be opened.');
    };
    await showResults();
    if (!saved) announce('stored-gsea-opened');
    if (!commit || client !== worker) return;
    recovery.openResults = showResults;
    recovery.close = () => client.close();
    recovery.fromLauncher = !(sourceFile instanceof Blob);
    onResultsStudy(recovery);
    worker = null;
    last = null;
    if (dialog.open) dialog.close();
    if (!sessionStore || recovery.cleared) return;
    try {
      if (!recovery.sessionId) {
        onSessionSaving(recovery);
        recovery.storageReady ||= sessionStore.createStudy(sourceFile, {mode: 'resultsOnly', embeddedTables: records.length});
        try { recovery.sessionId = await recovery.storageReady; }
        finally { recovery.storageReady = null; }
        if (recovery.view) await sessionStore.saveView(recovery.sessionId, recovery.view);
      }
      await onSessionReady(recovery);
    } catch (e) {
      onSessionError('The browser could not save this results file for refresh. ' + e.message, recovery);
    }
  }
  ui.openStored.onclick = () => void viewStored(null, ui.useStored.hidden).catch(e => error(e.message));
  ui.useStored.onclick = () => void viewStored(null, true).catch(e => error(e.message));
  ui.participants.onclick = event => void build(event, null, true);
  ui.form.addEventListener('submit', build);
  ui.close.onclick = ui.cancel.onclick = dismiss;
  dialog.addEventListener('cancel', (e) => {
    e.preventDefault();
    dismiss();
  });
  ui.replace.onclick = showPick;
  ui.file.onchange = () => {
    if (ui.file.files.length) chooseFile(ui.file.files[0]);
  };
  ui.pick.addEventListener('dragover', (e) => e.preventDefault());
  ui.pick.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) chooseFile(e.dataTransfer.files[0]);
  });
  ui.visit.onchange = () => void loadLevels();
  ui.baseline.onchange = ui.followup.onchange = setReady;
  ui.reverseVisits.onclick = () => {
    const reference = ui.baseline.value, comparison = ui.followup.value;
    if (!reference || !comparison || reference === comparison) return;
    ui.baseline.value = comparison;
    ui.followup.value = reference;
    setReady();
  };
  ui.population.onchange =
    ui.participant.onchange =
    ui.arm.onchange =
      () => {
        showSummary();
        setReady();
      };
  ui.technical.onchange = () => updateColumns();
  ui.catalog.onchange = changePinSource;
  ui.geneCatalog.onchange = setReady;
  ui.gmt.oninput = () => {
    selectedGMT = null;
    ui.gmtFile.value = '';
    ui.gmtName.textContent = '';
    gmtNamespace = 'local' + ++gmtVersion;
    changePinSource();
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
    gmtNamespace = 'local' + ++gmtVersion;
    error('');
    changePinSource();
  };
  return {
    open,
    async restore(saved, fromPicker = false) {
      if (!saved || (saved.source.kind === 'launcher' && !await sessionStore.matchesLauncher(saved.source, window.SCTRIAL_LOCAL))) return false;
      const source = saved.source.kind === 'launcher'
        ? {...window.SCTRIAL_LOCAL.file, session: window.SCTRIAL_LOCAL.session} : saved.source;
      try {
        if (saved.config.mode === 'participantCsv') {
          await onParticipantCSV(source, null, saved);
          if (dialog.open) dismiss();
          return true;
        }
        const reportOnly = saved.config.mode === 'resultsOnly';
        if (reportOnly) open();
        const inspection = inspect(source, reportOnly ? null : saved.config, '', saved);
        if (!dialog.open) dialog.showModal();
        await inspection;
        if (file !== source || !worker) throw Error('Restoring the study was canceled.');
        await sessionStore.recordInspection(saved, source, schema.storedGsea?.length || 0);
        if (saved.config.mode === 'resultsOnly') {
          if (!schema.storedGsea?.length) throw Error('This study has no stored GSEA results.');
          ui.openStored.focus({preventScroll: true});
          await viewStored(saved, true);
          return true;
        }
        const participantsOnly = saved.config.mode === 'participantsOnly';
        if ((participantsOnly ? ui.participants : ui.build).disabled)
          throw Error(shownError || 'The saved study mapping could not be restored.');
        return Boolean(await build(null, saved, participantsOnly));
      } catch (error) {
        if (fromPicker && dialog.open) showPick();
        else dismiss();
        throw error;
      }
    },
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
