// The catalog lists identifiers. Only the selected molecular readout is loaded.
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
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function createFeatureBrowser({ onChoose }) {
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
  const search = element('input');
  search.type = 'search';
  const info = element('div', null, 'library-info');
  const count = element('span');
  const save = element('button', 'Download ranked genes');
  info.append(count, save);
  const results = element('div', null, 'library-results');
  const nav = element('div', null, 'library-pages');
  const back = element('button', 'Previous');
  const next = element('button', 'Next');
  const page = element('span');
  nav.append(back, page, next);
  const status = element('p', '', 'library-status');
  status.setAttribute('role', 'status');
  dialog.append(header, description, search, info, results, nav, status);
  document.body.append(dialog);
  let library,
    kind,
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
    count.textContent = format.format(total) + (isGene ? ' genes' : ' gene sets');
    page.textContent = total ? format.format(offset + 1) + '–' + format.format(end) : '0';
    back.disabled = offset === 0;
    next.disabled = end >= total;
    nav.hidden = total <= pageSize;
    const nodes = matches.slice(offset, end).map(({ record, index }) => {
      const b = element('button', null, 'library-result');
      b.type = 'button';
      b.append(element('span', record.label));
      const detail = isGene
        ? '#' + format.format(index + 1)
        : format.format(record.members.length) + ' genes';
      b.append(element('small', detail));
      b.onclick = async () => {
        if (busy) return;
        const active = generation;
        setBusy(true);
        status.textContent = 'Reading ' + record.label + ' across the selected visits…';
        try {
          const result = await library.request('measure', { feature: { ...record, kind } });
          if (generation !== active || !dialog.open) return;
          onChoose(result);
          dialog.close();
        } catch (e) {
          if (generation === active) status.textContent = e.message;
        } finally {
          if (generation === active) setBusy(false);
        }
      };
      return b;
    });
    results.replaceChildren(...nodes);
    if (!nodes.length) results.append(element('p', 'No matching identifiers.'));
    results.scrollTop = 0;
  }
  function filter() {
    const terms = search.value
      .toUpperCase()
      .trim()
      .split(/[\s_]+/)
      .filter(Boolean);
    matches = [];
    records.forEach((record, index) => {
      const label = record.label.toUpperCase();
      if (terms.every((t) => label.includes(t))) matches.push({ record, index });
    });
    offset = 0;
    render();
  }
  close.onclick = () => dialog.close();
  dialog.addEventListener('close', () => {
    generation++;
    setBusy(false);
  });
  search.oninput = filter;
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
    close() {
      if (dialog.open) dialog.close();
    },
    open(session, type) {
      library = session;
      kind = type;
      records = type === 'gene' ? library.genes : library.pathways;
      generation++;
      setBusy(false);
      heading.textContent = type === 'gene' ? 'Ranked genes' : 'Gene-set library';
      description.textContent =
        type === 'gene'
          ? library.ranking?.method || 'Ranked across all cells at the selected visits.'
          : [...new Set(records.map((r) => r.source).filter(Boolean))].join(' · ');
      save.hidden = type !== 'gene' || !library.ranking;
      search.setAttribute('aria-label', type === 'gene' ? 'Search ranked genes' : 'Search gene sets');
      search.placeholder = type === 'gene' ? 'Search gene identifiers' : 'Search gene-set names';
      search.value = '';
      status.textContent = '';
      filter();
      if (!dialog.open) dialog.showModal();
      search.focus();
    }
  };
}
