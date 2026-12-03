// The catalog lists identifiers. Only the selected molecular readout is loaded.
import { announce } from './activity.js';

const format = new Intl.NumberFormat('en-US');
const pageSize = 40;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function downloadRanking(ranking) {
  const clean = (value) => String(value ?? '').replace(/[\t\r\n]/g, ' ');
  const rows = [
    ['rank', 'gene', 'mean', 'variance'],
    ...ranking.genes.map((g, i) => [i + 1, g.label, g.mean, g.variance])
  ];
  const url = URL.createObjectURL(
    new Blob([rows.map((r) => r.map(clean).join('\t')).join('\n') + '\n'], {
      type: 'text/tab-separated-values;charset=utf-8'
    })
  );
  const a = element('a');
  a.href = url;
  a.download = 'sctrial-ranked-genes.tsv';
  a.click();
  announce('export');
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function createFeatureBrowser({ onChoose, onResult, onEditCollection }) {
  const dialog = element('dialog', null, 'feature-library');
  const heading = element('h2');
  heading.id = 'featureLibraryHeading';
  dialog.setAttribute('aria-labelledby', heading.id);
  const close = element('button', '×', 'library-close');
  close.type = 'button';
  close.setAttribute('aria-label', 'Close feature browser');
  const header = element('div', null, 'library-head');
  header.append(heading, close);
  const description = element('p');
  const scope = element('div', null, 'library-scope');
  scope.setAttribute('role', 'group');
  scope.setAttribute('aria-label', 'Gene search scope');
  const rankedButton = element('button', 'Ranked genes');
  const measuredButton = element('button', 'All measured genes');
  scope.append(rankedButton, measuredButton);
  const changeCollection = element('button', 'Change collection', 'library-change');
  changeCollection.type = 'button';
  const contrastLabel = element('label', 'Saved contrast', 'library-contrast');
  const contrast = element('select');
  contrastLabel.append(contrast);
  const search = element('input');
  search.type = 'search';
  const info = element('div', null, 'library-info');
  const count = element('span');
  const save = element('button', 'Download ranked genes');
  info.append(count, save, changeCollection);
  const results = element('div', null, 'library-results');
  const nav = element('div', null, 'library-pages');
  const back = element('button', 'Previous');
  const next = element('button', 'Next');
  const page = element('span');
  nav.append(back, page, next);
  const status = element('p', '', 'library-status');
  status.setAttribute('role', 'status');
  dialog.append(header, description, scope, contrastLabel, search, info, results, nav, status);
  document.body.append(dialog);
  let library,
    kind,
    geneScope = 'ranked',
    rankByLabel = new Map(),
    records = [],
    matches = [],
    offset = 0,
    generation = 0,
    busy = false;
  function setBusy(value) {
    busy = value;
    results.inert = value;
    dialog.setAttribute('aria-busy', String(value));
  }
  function render() {
    const total = matches.length;
    const end = Math.min(offset + pageSize, total);
    const isGene = kind === 'gene';
    count.textContent = format.format(total) + (isGene
      ? (total === 1 ? ' gene' : ' genes')
      : (total === 1 ? ' pathway entry' : ' pathway entries'));
    page.textContent = total ? format.format(offset + 1) + '–' + format.format(end) : '0';
    back.disabled = offset === 0;
    next.disabled = end >= total;
    nav.hidden = total <= pageSize;
    const fragment = document.createDocumentFragment();
    const groups = new Map();
    for (const record of matches.slice(offset, end)) {
      const label = typeof record === 'string' ? record : record.label;
      const b = element('button', null, 'library-result');
      b.type = 'button';
      b.append(element('span', label));
      if (isGene) {
        const detail = rankByLabel.has(label) ? '#' + format.format(rankByLabel.get(label)) : 'Measured';
        b.append(element('small', detail));
        fragment.append(b);
      } else {
        const source = record.source || (record.recordId ? 'Stored enrichment results' : 'Selected gene sets');
        const key = record.recordId ? 'result:' + record.recordId : 'collection:' + source;
        let group = groups.get(key);
        if (!group) {
          group = element('section', null, 'library-group');
          const title = element('h3', source);
          title.id = 'featureLibraryGroup' + groups.size;
          group.setAttribute('role', 'group');
          group.setAttribute('aria-labelledby', title.id);
          group.append(title);
          groups.set(key, group);
          fragment.append(group);
        }
        b.setAttribute('aria-describedby', group.getAttribute('aria-labelledby'));
        if (!record.recordId && record.members)
          b.append(element('small', format.format(record.members.length) +
            (record.members.length === 1 ? ' gene' : ' genes'), 'library-members'));
        group.append(b);
      }
      b.onclick = async () => {
        if (busy) return;
        if (record.recordId) {
          closeBrowser();
          onResult(record);
          return;
        }
        const active = generation,
          source = library;
        setBusy(true);
        status.textContent = 'Reading ' + label + ' across the selected visits…';
        try {
          const feature = typeof record === 'string' ? { label, kind } : { ...record, kind };
          const result = source.selectedFeatures
            ? await source.selectedFeatures.measure(kind, feature)
            : await source.request('measure', { feature });
          if (generation !== active || !dialog.open) return;
          onChoose({ ...result, selection: feature });
          dialog.close();
        } catch (e) {
          if (generation === active) status.textContent = e.message;
        } finally {
          if (generation === active) setBusy(false);
        }
      };
    }
    results.replaceChildren(fragment);
    if (!total) results.append(element('p', 'No matching identifiers.'));
    results.scrollTop = 0;
  }
  function filter() {
    const terms = search.value
      .toUpperCase()
      .trim()
      .split(/[\s_]+/)
      .filter(Boolean);
    matches = [];
    records.forEach((record) => {
      if (kind === 'pathway' && contrast.value && record.contrastKey !== contrast.value) return;
      const label = (typeof record === 'string' ? record : record.label).toUpperCase();
      const indexed = kind === 'pathway' ? label + ' ' + [record.source, record.contrastLabel].filter(Boolean).join(' ').toUpperCase() : label;
      if (terms.every((t) => indexed.includes(t))) matches.push(record);
    });
    offset = 0;
    render();
  }
  function setScope(value) {
    geneScope = value;
    const ranked = value === 'ranked';
    records = (ranked ? library.genes : library.allGenes) || [];
    heading.textContent = ranked ? 'Ranked genes' : 'Measured genes';
    description.hidden = false;
    description.textContent = ranked
      ? library.ranking?.method || 'Ranked across all cells at the selected visits.'
      : 'Search all unique gene identifiers in the selected expression matrix.';
    rankedButton.setAttribute('aria-pressed', String(ranked));
    measuredButton.setAttribute('aria-pressed', String(!ranked));
    search.setAttribute('aria-label', ranked ? 'Search ranked genes' : 'Search all measured genes');
    status.textContent = '';
    filter();
  }
  rankedButton.onclick = () => {
    if (!busy && geneScope !== 'ranked') setScope('ranked');
  };
  measuredButton.onclick = () => {
    if (!busy && geneScope !== 'measured') setScope('measured');
  };
  function closeBrowser() {
    generation++;
    setBusy(false);
    if (dialog.open) dialog.close();
  }
  changeCollection.onclick = () => {
    closeBrowser();
    onEditCollection?.();
  };
  close.onclick = closeBrowser;
  dialog.addEventListener('close', () => {
    if (!dialog.open) {
      generation++;
      setBusy(false);
    }
  });
  search.oninput = filter;
  contrast.onchange = filter;
  back.onclick = () => {
    offset = Math.max(0, offset - pageSize);
    render();
  };
  next.onclick = () => {
    offset += pageSize;
    render();
  };
  save.onclick = () => downloadRanking(library.ranking);
  return {
    close: closeBrowser,
    open(session, type, options = {}) {
      library = session;
      kind = type;
      generation++;
      setBusy(false);
      const isGene = type === 'gene';
      const ranked = library.genes || [];
      const measured = library.allGenes || [];
      rankByLabel = new Map(ranked.map((g, i) => [g.label, i + 1]));
      scope.hidden = !isGene || !ranked.length || !measured.length;
      save.hidden = !isGene || !library.ranking;
      changeCollection.hidden = isGene || !library.editable || !onEditCollection;
      search.placeholder = isGene ? 'Search gene identifiers' : 'Search gene-set names';
      search.value = '';
      contrastLabel.hidden = true;
      status.textContent = '';
      if (isGene) {
        const preferred = options.scope === 'measured' && measured.length;
        setScope(preferred || (!ranked.length && measured.length) ? 'measured' : 'ranked');
      } else {
        records = library.selectedFeatures.pathwayChoices();
        const contrasts = new Map(records.filter(r => r.recordId).map(r => [r.contrastKey, r.contrastLabel]));
        contrastLabel.hidden = !contrasts.size;
        contrast.replaceChildren(new Option('All pathways and contrasts', ''),
          ...[...contrasts].map(([key, label]) => new Option(label, key)));
        heading.textContent = 'Gene-set library';
        description.hidden = !records.some((r) => r.recordId);
        description.textContent = description.hidden ? ''
          : 'Choose a gene set for expression or a recorded pathway for its enrichment plot.';
        search.setAttribute('aria-label', 'Search gene sets');
        filter();
      }
      if (!dialog.open) dialog.showModal();
      search.focus();
    }
  };
}
