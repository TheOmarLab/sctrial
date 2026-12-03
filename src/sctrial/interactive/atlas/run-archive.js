import { reportedNominal } from './gsea-statistics.js';
import { nativeResultScope } from './result-contrast.js';
import { nativeGseaGroup } from './population-scope.js';

// All objects written below use AnnData's dict, dataframe, array and scalar encodings.
// Gene lists are JSON arrays of exact symbols, one per row, so punctuation in identifiers is lossless.
const namespace = 'sctrial_atlas_gsea';
const format = 'sctrial.atlas.gsea';
const version = 1;

const stats = {
  ES: 'es', NES: 'nes', FDR: 'fdr', nominal_p: 'pValue', sampled_tail_fraction: 'nominalTailFraction', nominal_hits: 'nominalHits',
  nominal_denominator: 'nominalDenominator', fdr_null_hits: 'fdrNullHits',
  fdr_null_denominator: 'fdrNullDenominator', fdr_observed_hits: 'fdrObservedHits',
  fdr_observed_denominator: 'fdrObservedDenominator', matched_size: 'matchedSize',
  source_size: 'sourceSize', peak_rank: 'peakRank'
};
const metadataKeys = [
  'studyTitle', 'label', 'completedAt', 'engineVersion', 'analysisScope', 'population', 'populationLabel', 'arm',
  'armLabel', 'armValue', 'visits', 'fieldScope', 'collectionId', 'collectionLabel', 'collectionRelease',
  'collectionUrl', 'collectionSha256', 'mapping', 'parameters', 'contrastSpec', 'contrast', 'audit', 'precomputed'
];
const flags = new Set(['precomputed', 'includeArtifacts', 'exact', 'sharedByOverlap']);

function encoding(node, type, v = '0.2.0') {
  node.create_attribute('encoding-type', type, [], 'S');
  node.create_attribute('encoding-version', v, [], 'S');
  return node;
}
function dict(parent, key) {
  return encoding(parent.create_group(key, true), 'dict', '0.1.0');
}
function strings(parent, key, values) {
  encoding(parent.create_dataset({name: key, data: values, dtype: 'S'}), 'string-array');
}
function numbers(parent, key, values) {
  encoding(parent.create_dataset({name: key, data: values}), 'array');
}
function scalar(parent, key, value) {
  const string = typeof value === 'string';
  const dtype = string ? 'S' : typeof value === 'boolean' ? 'B' : 'd';
  encoding(parent.create_dataset({name: key, data: string ? value : Number(value), shape: [], dtype}),
    string ? 'string' : 'numeric-scalar');
}
function writeValue(parent, key, value) {
  // Optional metadata is absent in AnnData 0.9 dictionaries. A zero or false value is recorded.
  if (value == null) return;
  if (Array.isArray(value)) {
    if (value.every(x => typeof x === 'string')) strings(parent, key, value);
    else if (value.every(Number.isFinite)) numbers(parent, key, Float64Array.from(value));
    else throw Error('Unsupported GSEA metadata array in ' + key + '.');
  } else if (typeof value === 'object') {
    const group = dict(parent, key);
    for (const [k, v] of Object.entries(value)) writeValue(group, k, v);
  } else scalar(parent, key, value);
}

function frame(parent, key, ids, columns, index = 'pathway_id') {
  const group = encoding(parent.create_group(key), 'dataframe');
  group.create_attribute('_index', index, [], 'S');
  group.create_attribute('column-order', columns, [columns.length], 'S');
  strings(group, index, ids);
  return group;
}
function writeRun(parent, run, sequence, collections) {
  if (!/^gsea-[a-zA-Z0-9-]+$/.test(run.id) || !Array.isArray(run.rows) || !run.rerunCollection?.length)
    throw Error('The completed GSEA run lacks its identifier, results or original gene-set collection.');
  const group = dict(parent, run.id);
  scalar(group, 'sequence', sequence);
  for (const key of metadataKeys) writeValue(group, key, run[key]);
  if (run.ranking) {
    const {genes, scores} = run.ranking;
    if (genes.length !== scores.length || !genes.length)
      throw Error('The original GSEA ranking is incomplete.');
    const ranking = frame(group, 'ranking', genes, ['score'], 'gene');
    numbers(ranking, 'score', scores instanceof Float64Array ? scores : Float64Array.from(scores));
  }
  const rows = run.rows;
  const result = frame(group, 'results', rows.map(row => row.id), ['label', 'source', ...Object.keys(stats), 'leading_edge']);
  for (const key of ['label', 'source']) strings(result, key, rows.map(row => row[key] ?? ''));
  for (const [key, field] of Object.entries(stats)) {
    const values = rows.map(row => {
      if (field === 'pValue' || field === 'nominalTailFraction') {
        const { legacy, value } = reportedNominal(row, run.parameters);
        return legacy === (field === 'nominalTailFraction') ? value : null;
      }
      return row[field];
    });
    numbers(result, key, Float64Array.from(values, value => value ?? NaN));
  }
  strings(result, 'leading_edge', rows.map(row => JSON.stringify(row.leadingEdge ?? null)));

  const sets = run.rerunCollection;
  // A batch uses one immutable collection across its overall and population-specific runs.
  // Share only identical input objects. Two local GMTs can reuse every set name.
  if (collections.has(sets)) {
    group.create_hard_link(collections.get(sets), 'collection');
    return;
  }
  const columns = ['label', 'name', 'description', 'source', 'accession'];
  const collection = frame(group, 'collection', sets.map(set => set.id), [...columns, 'members']);
  for (const key of columns) strings(collection, key, sets.map(set => set[key] ?? ''));
  strings(collection, 'members', sets.map(set => JSON.stringify(set.members)));
  collections.set(sets, collection.path);
}
function child(group, key) {
  return group?.type === 'Group' && group.keys().includes(key) ? group.get(key) : null;
}
function archive(group) {
  return group?.type === 'Group' && child(group, 'format')?.value === format &&
    Number(child(group, 'schema_version')?.value) === version;
}
function archiveKey(key) {
  return key === namespace || /^sctrial_atlas_gsea_[1-9][0-9]*$/.test(key);
}

export function writeRunArchive(file, runs) {
  if (!runs.length) return;
  const uns = child(file, 'uns') || dict(file, 'uns');
  if (uns.type !== 'Group') throw Error('The H5AD uns field cannot hold GSEA results.');
  const keys = new Set(uns.keys());
  const existing = [...keys].find(key => archiveKey(key) && archive(uns.get(key)));
  let group;
  if (existing) group = uns.get(existing);
  else {
    let key = namespace, n = 1;
    while (keys.has(key)) key = namespace + '_' + n++;
    group = dict(uns, key);
    scalar(group, 'format', format);
    scalar(group, 'schema_version', version);
    dict(group, 'runs');
  }
  const entries = child(group, 'runs');
  if (entries?.type !== 'Group') throw Error('The existing GSEA archive has no run dictionary.');
  const ids = new Set(entries.keys());
  let sequence = 0;
  for (const id of ids) sequence = Math.max(sequence, Number(child(entries.get(id), 'sequence')?.value) || 0);
  const collections = new WeakMap();
  for (const run of runs) {
    if (ids.has(run.id)) continue;
    writeRun(entries, run, ++sequence, collections);
    ids.add(run.id);
  }
}

function metadata(node, key, depth = 0) {
  if (node.type === 'Group') {
    if (depth > 6) throw Error('Unexpected nesting in archived GSEA metadata.');
    return Object.fromEntries(node.keys().map(k => [k, metadata(node.get(k), k, depth + 1)]));
  }
  const value = node.value;
  if (node.shape.length) return Array.from(value);
  if (flags.has(key)) return Boolean(value);
  return typeof value === 'bigint' ? Number(value) : value;
}

// Return the menu index first. Definition and statistic columns are read only when a run is opened.
export function readRunArchive(uns, adapters) {
  const descriptors = [], readers = new Map(), keys = new Set();
  for (const key of uns?.keys() || []) {
    if (!archiveKey(key)) continue;
    const group = uns.get(key);
    if (!archive(group)) continue;
    keys.add(key);
    const entries = group.get('runs');
    for (const id of entries.keys()) {
      const run = entries.get(id);
      const fields = new Set(run.keys());
      let info = Object.fromEntries(metadataKeys.filter(k => fields.has(k)).map(k => [k, metadata(run.get(k), k)]));
      const result = run.get('results');
      const column = (frame, name) => adapters.columnValues(frame.get(name));
      const resultIds = column(result, 'pathway_id');
      const labels = column(result, 'label');
      const terms = resultIds.map((id, i) => ({id, label: labels[i]}));
      const sequence = Number(run.get('sequence').value);
      // The earliest archives contained only population-specific runs.
      info.analysisScope ??= 'cellType';
      info = nativeGseaGroup(info);
      const scope = nativeResultScope(info);
      const descriptor = {
        ...info, id, terms, sequence, scope, label: info.label, rowCount: terms.length, path: run.path,
        atlasArchive: true, fdrLabel: 'FDR', adjustedPLabel: null
      };
      descriptors.push(descriptor);
      readers.set(id, () => {
        const rows = terms.map(term => ({...term}));
        const storedColumns = new Set(result.keys());
        for (const [key, field] of Object.entries(stats)) {
          if (!storedColumns.has(key)) continue;
          const values = column(result, key);
          rows.forEach((row, i) => { row[field] = values[i] != null && Number.isFinite(Number(values[i])) ? Number(values[i]) : null; });
        }
        const edges = column(result, 'leading_edge');
        const sources = column(result, 'source');
        rows.forEach((r, i) => {
          r.source = sources[i];
          r.leadingEdge = JSON.parse(edges[i]);
        });
        const collection = run.get('collection');
        const library = column(collection, 'pathway_id').map(id => ({id}));
        for (const key of ['label', 'name', 'source', 'description', 'accession']) {
          const values = column(collection, key);
          library.forEach((set, i) => { if (values[i]) set[key] = values[i]; });
        }
        const genes = column(collection, 'members');
        library.forEach((set, i) => { set.members = JSON.parse(genes[i]); });
        const tested = new Set(resultIds);
        const rankFrame = fields.has('ranking') ? run.get('ranking') : null;
        const ranking = rankFrame ? {genes: column(rankFrame, 'gene'), scores: rankFrame.get('score').value} : null;
        return {...descriptor, rows, ranking, sets: library.filter(set => tested.has(set.id)), rerunCollection: library};
      });
    }
  }
  descriptors.sort((a, b) => a.sequence - b.sequence);
  return {keys, descriptors, readers};
}
