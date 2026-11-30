import { savedContrast } from './result-contrast.js';

// Selection definitions live for one study session. Active per-cell maps are
// owned by the atlas and can be replaced without removing selectable features.
export function createSelectedFeatures(session, initialFeatures = []) {
  const pinnedPathways = initialFeatures.filter((f) => f.kind === 'pathway');
  const definitions = { gene: new Map(), pathway: new Map() };
  const byLabel = { gene: new Map(), pathway: new Map() };
  const version = { gene: 0, pathway: 0 };
  const controls = new WeakMap();
  const requests = new Map();
  const savedSelect = new Map();
  const added = new Map();
  // A result belongs to a particular run and contrast, even when another
  // collection or a gene-set definition has exactly the same pathway name.
  const resultGroups = new Map();
  const resultOptions = new Map();
  function resultKey(recordId, termId) {
    return JSON.stringify(['gsea', recordId, termId]);
  }
  function indexResult(record) {
    if (resultGroups.has(record.id)) return;
    const contrast = savedContrast(record);
    const group = { label: record.menuLabel, contrast, items: [] };
    for (const row of record.terms || record.rows || []) {
      const option = {
        id: resultKey(record.id, row.id),
        label: row.label,
        recordId: record.id,
        rowId: row.id,
        source: group.label,
        contrastKey: contrast.key,
        contrastLabel: contrast.label
      };
      resultOptions.set(option.id, option);
      group.items.push(option);
    }
    resultGroups.set(record.id, group);
    version.pathway++;
  }
  function pathwayChoices() {
    return [...definitions.pathway.values(), ...resultOptions.values()];
  }
  function pathwayCount() {
    return definitions.pathway.size + resultOptions.size;
  }
  function add(kind, item) {
    if (!item?.id || !item.label) return;
    const existing = definitions[kind].get(item.id);
    if (existing) return;
    definitions[kind].set(item.id, item);
    byLabel[kind].set(item.label, item.id);
    version[kind]++;
  }
  for (const feature of initialFeatures) add(feature.kind, feature);
  for (const ranked of session?.genes || []) {
    // A manually selected gene may already have a compact initial-panel ID.
    if (!byLabel.gene.has(ranked.label)) add('gene', ranked);
  }
  function addCollection(sets) {
    for (const set of sets || []) {
      const existingId = byLabel.pathway.get(set.label);
      const existing = existingId && definitions.pathway.get(existingId);
      // Curated sets explicitly requested on import carry their native ID;
      // the collection uses the same accession under a namespaced ID.
      if (existing && existing.accession && set.accession === existing.accession) continue;
      add('pathway', set);
    }
  }
  addCollection(session?.pathways);

  function resolve(kind, id) {
    return definitions[kind]?.get(id);
  }
  function remember(feature, selection = null) {
    if (!feature?.kind) return;
    const original = selection && selection.label === feature.label ? selection : feature;
    const definition = { ...original, id: feature.id, label: feature.label };
    if (!resolve(feature.kind, feature.id)) added.set(feature.kind + '\0' + feature.id, { ...definition, kind: feature.kind });
    add(feature.kind, definition);

    if (feature.kind === 'gene' && byLabel.gene.get(feature.label) !== feature.id) {
      byLabel.gene.set(feature.label, feature.id);
      version.gene++;
    }
  }
  function setCollection(sets) {
    for (const key of requests.keys()) if (key.startsWith('pathway\0')) requests.delete(key);
    for (const [key, feature] of added) if (feature.kind === 'pathway') added.delete(key);
    definitions.pathway.clear();
    byLabel.pathway.clear();
    version.pathway++;
    for (const feature of pinnedPathways) add('pathway', feature);
    addCollection(sets);
  }
  function bind(select, kind, activeId, onPick, contrastFilter = '') {
    const current = controls.get(select);
    if (!current || current.kind !== kind || current.version !== version[kind] || current.contrastFilter !== contrastFilter) {
      const options = document.createDocumentFragment();
      const hasResults = kind === 'pathway' && resultGroups.size > 0;
      const collection = hasResults ? document.createElement('optgroup') : options;
      if (hasResults) collection.label = 'Gene sets for expression';
      for (const [id, item] of definitions[kind]) {
        if (kind === 'gene' && byLabel.gene.get(item.label) !== id) continue;
        collection.append(new Option(item.label, id));
      }
      if (hasResults) {
        if (collection.childElementCount && !contrastFilter) options.append(collection);
        for (const group of [...resultGroups.values()].sort((a, b) => a.contrast.label.localeCompare(b.contrast.label))) {
          if (contrastFilter && group.contrast.key !== contrastFilter) continue;
          const optgroup = document.createElement('optgroup');
          optgroup.label = group.label;
          for (const item of group.items) optgroup.append(new Option(item.label, item.id));
          options.append(optgroup);
        }
      }
      select.replaceChildren(options);
      controls.set(select, { kind, version: version[kind], contrastFilter });
    }
    const label = resolve(kind, activeId)?.label;
    select.value = kind === 'gene' && label ? byLabel.gene.get(label) : activeId || '';
    select.onchange = () => onPick(kind, select.value);
  }
  // The inspector rebuilds a chart when the visit changes. Reuse its native
  // selector without allocating thousands of new option elements each time.
  function attach(placeholder, kind, activeId, onPick, surface = 'inspector') {
    const key = surface + ':' + kind;
    let select = savedSelect.get(key);
    if (!select) {
      select = document.createElement('select');
      savedSelect.set(key, select);
    }
    select.setAttribute('aria-label', kind === 'gene' ? 'Gene' : 'Pathway');
    select.dataset.evSelect = kind;
    placeholder.replaceWith(select);
    bind(select, kind, activeId, onPick);
    return select;
  }
  async function measure(kind, idOrRecord) {
    const record = typeof idOrRecord === 'string' ? resolve(kind, idOrRecord) : idOrRecord;
    if (!record?.label) throw Error('Choose an identifier in this study.');
    const feature = { ...record, kind };
    const key = kind + '\0' + (record.id || record.label);
    if (requests.has(key)) return requests.get(key);
    const measurement = session.request('measure', { feature });
    requests.set(key, measurement);
    try {
      return await measurement;
    } finally {
      if (requests.get(key) === measurement) requests.delete(key);
    }
  }
  return {
    bind,
    attach,
    resolve,
    remember,
    savedSelections: () => [...added.values()],
    setCollection,
    measure,
    pathwayChoices,
    pathwayCount,
    indexResult,
    resultKey,
    resultOption: (id) => resultOptions.get(id)
  };
}
