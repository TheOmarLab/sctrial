import { buildParticipantStudy, fitParticipantStudy, participantCatalog } from './participant-study.js';
import { announce } from './activity.js';

// The parent owns the file and its worker. Only participant summaries and the
// fit function bound to those summaries enter the local worksheet document.
export function createParticipantWorkspace({state, library, openStudy, openCSV, remapStudy, changed}) {
  const element = id => document.getElementById(id);
  const panel = element('participantWorkspace');
  const tab = element('openParticipants');
  const status = element('participantStatus');
  const retry = element('participantRetry');
  const outcomes = element('participantOutcomes');
  const kind = element('participantKind');
  const query = element('participantSearch');
  const scoreType = element('participantScoreType');
  const choices = element('participantFeature');
  const form = element('participantFeatureForm');
  const submit = form.querySelector('button');
  let frame, ready, catalog, documentText;
  let epoch = 0, loaded = '', working = false, matched = [];
  let extra = {gene: [], pathway: [], score: []}, pending = null;
  let workspaceId, worksheet, includeCaptureOutcome;
  function workspaceIdentity() {
    return workspaceId ||= Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-');
  }

  async function workspaceDocument() {
    if (documentText) return documentText;
    const url = new URL(panel.dataset.workspaceUrl, location.href);
    // The offline builder installs a blob URL created by this document.
    const offline = location.protocol === 'file:' && url.protocol === 'blob:';
    if (!offline && url.origin !== location.origin) throw Error('The participant workspace must be served with the atlas.');
    // Static hosts can redirect workspace.html to its extensionless URL.
    const response = await fetch(url, {mode: 'same-origin'});
    if (!response.ok || (!offline && new URL(response.url).origin !== location.origin))
      throw Error('The participant workspace could not be loaded from this atlas.');
    const html = await response.text();
    if (!html.includes('id="sheetList"') || !html.includes('id="atlasDataset"'))
      throw Error('The server did not return the participant worksheet. Reload the atlas or retry.');
    documentText = html;
    return documentText;
  }

  async function bridge(generation) {
    if (!ready) {
      const html = await workspaceDocument();
      if (generation !== epoch) return null;
      frame = document.createElement('iframe');
      frame.name = 'sctrial-participants';
      frame.dataset.atlasWorksheet = '';
      frame.title = 'Participant analyses';
      const node = frame;
      ready = new Promise((resolve, reject) => {
        node.onload = () => {
          const api = node.contentWindow?.sctrialParticipantWorksheet;
          if (api?.mount) resolve(api);
          else reject(Error('The participant analysis tools could not start.'));
        };
      });
      frame.srcdoc = html;
      element('participantContent').replaceChildren(frame);
    }
    return ready;
  }

  function setControls(active) {
    document.body.classList.toggle('participants-active', active);
    panel.hidden = !active;
    tab.setAttribute('aria-pressed', String(active));
    for (const button of document.querySelectorAll('button[data-layer]'))
      button.setAttribute('aria-pressed', String(!active && button.dataset.layer === state()?.layer));
  }
  function hide() {
    if (!panel.hidden) {
      setControls(false);
      changed();
    }
  }
  function reset() {
    epoch++;
    frame?.remove();
    frame = ready = catalog = null;
    loaded = '';
    workspaceId = worksheet = includeCaptureOutcome = null;
    working = false;
    extra = {gene: [], pathway: [], score: []};
    pending = null;
    outcomes.hidden = true;
    outcomes.open = false;
    retry.hidden = true;
    status.textContent = '';
    query.value = '';
    kind.value = 'gene';
    setControls(false);
  }
  const label = item => typeof item === 'string' ? item : item.label;
  function optionsFor(k) {
    if (!catalog) return [];
    return (k === 'gene' ? catalog.genes : k === 'score' ? catalog.scoreColumns : catalog.pathways) || [];
  }
  function list() {
    element('participantScoreTypeWrap').hidden = kind.value !== 'score';
    const words = query.value.trim().toLowerCase();
    const candidates = optionsFor(kind.value);
    // Search the whole catalogue. Only the options displayed at once are paged.
    const hits = candidates.filter(item => label(item).toLowerCase().includes(words));
    matched = hits.slice(0, 80);
    choices.replaceChildren(...matched.map((item, index) => new Option(label(item), String(index))));
    if (hits.length > matched.length)
      choices.add(new Option('Refine search for ' + (hits.length - matched.length).toLocaleString() + ' more', '', false));
    if (!matched.length) choices.add(new Option('No matching outcomes', ''));
    choices.lastElementChild.disabled = choices.lastElementChild.value === '';
    submit.disabled = working || !matched.length;
  }

  function measurements(s, selection) {
    const features = new Map();
    function add(f) {
      const key = JSON.stringify([f.kind, f.kind === 'gene' ? f.label : f.id]);
      if (!features.has(key)) features.set(key, f);
    }
    for (const f of s.study.features) add(f);
    for (const symbol of selection.gene) add({kind:'gene', id:'gene:' + symbol, label:symbol});
    for (const id of selection.pathway) {
      const definition = catalog?.pathways?.find(f => f.id === id) || library()?.pathways?.find(f => f.id === id);
      if (definition) add({...definition, kind:'pathway'});
    }
    return [...features.values()];
  }

  async function show() {
    const s = state(), source = library();
    if (!s) return;
    setControls(true);
    changed();
    if (working) return;
    working = true;
    retry.hidden = true;
    const generation = epoch;
    const current = () => generation === epoch;
    try {
      const api = await bridge(generation);
      if (!current() || !api) return;
      const openWorksheetCSV = (file, study) => current() && openCSV(file, study);
      const options = {openStudy, openCSV:openWorksheetCSV, remapStudy, filename:source?.filename, allowLauncher: Boolean(window.SCTRIAL_LOCAL?.file && (!source || source.fromLauncher)), context: {
        arm:s.study.arms.find(x => x.id === s.arm)?.label,
        baseline:s.study.study.mapping?.baseline,
        visit:s.study.study.mapping?.followup,
        browseVisit:s.study.visits.find(x => x.id === s.visit)?.label,
        population:s.study.populations.find(x => x.id === s.pop)?.label,
        feature:s.layer === 'pathway' ? s.pathway : s.gene
      }};
      options.workspaceId = workspaceIdentity();
      options.announce = announce;
      if (!loaded) options.checkpoint = worksheet;
      let mounting = true;
      options.onChange = value => {
        if (!current()) return;
        worksheet = value;
        if (!mounting) changed();
      };
      if (source?.participantCSV) {
        if (loaded !== 'csv') await api.mount(source.participantCSV, options);
        if (!current()) return;
        loaded = 'csv';
        mounting = false;
        changed();
        return;
      }
      if (!source || !s.study.study.mapping?.participant) {
        if (loaded !== 'empty') await api.mount(null, {...options,
          message:'Participant analyses require participant identifiers. Open an H5AD with a participant column or a participant-summary CSV.'});
        loaded = 'empty';
        return;
      }
      if (!catalog) {
        const nextCatalog = await participantCatalog(s, source);
        if (!current()) return;
        catalog = nextCatalog;
      }
      outcomes.hidden = false;
      const selection = pending || extra;
      const features = measurements(s, selection);
      includeCaptureOutcome ??= !features.length && !selection.score.length;
      const signature = JSON.stringify([features.map(f => [f.id, f.label, f.members]), selection.score]);
      if (loaded === signature) {
        pending = null;
        return;
      }
      status.textContent = 'Reading participant measurements…';
      form.setAttribute('aria-busy','true');
      const study = await buildParticipantStudy(s, source, {features, scoreColumns: selection.score, includeCaptureOutcome,
        onProgress: text => { if (current() && typeof text === 'string') status.textContent = text; }});
      if (!current()) return;
      options.fit = (request, signal) => fitParticipantStudy(study, request, signal);
      await api.mount(study, options);
      if (!current()) return;
      mounting = false;
      extra = selection;
      pending = null;
      loaded = signature;
      changed();
      status.textContent = '';
    } catch (error) {
      if (!current()) return;
      if (!loaded) {
        // A valid worksheet still accepts a real participant CSV when the
        // current H5AD cannot provide participant measurements.
        const api = await ready?.catch(() => null);
        if (current() && api) await api.mount(null, {openStudy, openCSV, remapStudy, allowLauncher:Boolean(source?.fromLauncher), message:error.message});
        else if (current()) { ready = null; frame?.remove(); frame = null; }
      }
      if (current()) { status.textContent = error.message; retry.hidden = false; }
    } finally {
      if (current()) { working = false; form.removeAttribute('aria-busy'); list(); }
    }
  }

  form.onsubmit = event => {
    event.preventDefault();
    const item = matched[Number(choices.value)];
    if (!item || working) return;
    const key = kind.value === 'pathway' ? item.id : label(item);
    pending = {...extra};
    if (kind.value === 'score') {
      pending.score = extra.score.filter(v => (typeof v === 'string' ? v : v.name) !== key);
      pending.score.push(scoreType.value ? {name:key, kind:scoreType.value} : key);
    } else if (!extra[kind.value].includes(key)) pending[kind.value] = [...extra[kind.value], key];
    outcomes.open = false;
    void show();
  };
  kind.onchange = () => { query.value = ''; list(); };
  query.oninput = list;
  retry.onclick = () => { void show(); };
  return {
    async readCSV(file, visits) {
      const generation = epoch;
      const api = await bridge(generation);
      if (!api || generation !== epoch) throw Error('Opening the participant study was canceled.');
      return api.readCSV(file, visits);
    },
    show, hide, reset, refreshCatalog() { catalog = null; if (!panel.hidden) void show(); }, visible: () => !panel.hidden,
    snapshot: () => !panel.hidden || worksheet || Object.values(extra).some(items => items.length)
      ? {open:!panel.hidden, workspaceId, worksheet, includeCaptureOutcome, gene:[...extra.gene], pathway:[...extra.pathway], score:[...extra.score]} : null,
    restore(saved) {
      workspaceId = typeof saved.workspaceId === 'string' ? saved.workspaceId : null;
      worksheet = workspaceId ? saved.worksheet : null;
      includeCaptureOutcome = typeof saved.includeCaptureOutcome === 'boolean' ? saved.includeCaptureOutcome : null;
      for (const k of Object.keys(extra)) {
        const values = Array.isArray(saved[k]) ? saved[k] : [];
        extra[k] = values.filter(v => typeof v === 'string' || (k === 'score' && typeof v?.name === 'string' && ['score','module','pathway','gene'].includes(v.kind)));
      }
      if (saved.open) void show();
    }
  };
}
