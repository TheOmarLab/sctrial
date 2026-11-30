import { readRunArchive } from './run-archive.js';

// Read reported pathway-level enrichment tables only. The selected atlas
// population, group and visits are never used to label a saved analysis.
const canonical = (name) =>
  String(name)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
const scopeNames = {
  population: ['population', 'celltype', 'cellpopulation'],
  analysisScope: ['analysisscope', 'populationscope', 'scope'],
  arm: ['arm', 'treatmentarm', 'studygroup', 'group'],
  baseline: ['baseline', 'baselinevisit', 'referencevisit'],
  followup: ['followup', 'followupvisit', 'comparisonvisit'],
  contrast: ['contrast', 'comparison'],
  contrastField: ['contrastfield', 'contrastcolumn', 'contrastaxis'],
  referenceLevel: ['referencelevel'],
  comparisonLevel: ['comparisonlevel'],
  contrastKind: ['contrastkind'],
  contrastDesign: ['contrastdesign', 'participantdesign'],
  atVisit: ['atvisit', 'fixedvisit'],
  collection: ['collection', 'genesetcollection', 'genelibrary', 'library'],
  method: ['method', 'nullmodel'],
  analysis: ['analysis', 'analysisname', 'cluster'],
  field: ['field', 'fieldname'],
  fieldValue: ['fieldvalue']
};
const participantCounts = {
  participants: ['participants', 'nparticipants'],
  pairedParticipants: ['pairedparticipants'],
  referenceParticipants: ['referenceparticipants'],
  comparisonParticipants: ['comparisonparticipants']
};
const resultNames = {
  label: ['term', 'pathway', 'genesetname', 'pathwayname', 'geneset', 'description'],
  pathwayId: ['pathwayid', 'genesetid', 'termid', 'id'],
  nes: ['nes', 'normalizedenrichmentscore', 'normalisedenrichmentscore'],
  es: ['es', 'enrichmentscore'],
  pValue: ['nompval', 'nominalp', 'nominalpvalue', 'nominalpval', 'pval', 'pvalue'],
  fdr: ['fdrqval', 'fdrqvalue', 'fdr', 'qvalue', 'qval', 'bhadjustedp', 'bhadjustedpvalue', 'padjbh'],
  adjustedP: ['padj', 'adjpval', 'adjustedp', 'adjustedpvalue', 'padjust', 'adjpvalue'],
  leadingEdge: ['coreenrichment', 'leadgenes', 'leadingedgegenes', 'leadingedge'],
  matchedSize: ['matchedsize', 'matchedgenes', 'nmatched', 'matchedsetsize', 'size', 'setsize'],
  sourceSize: ['sourcesize', 'sourcegenes', 'sourcegenecount'],
  tag: ['tag']
};
const clean = (v) => (v === null || v === undefined ? '' : String(v).trim());
// GSEApy ssGSEA can also contain ES and NES, but the rows describe samples.
const singleSampleOrOra = /^(?:ssgsea|aucell|gsva|ucell|ora(?:results?)?$|overrepresentation|enrichr)/;
function gseaPath(path) {
  const words = path.replace(/([a-z])([A-Z])/g, '$1_$2').replace(/([A-Z])([A-Z][a-z])/g, '$1_$2');
  return /(?:^|[^a-z])(?:gsea(?:py)?|fgsea|prerank(?:ed)?|res2d)(?:$|[^a-z])/i.test(words);
}
const genericIndexes = /^(?:\d+|[+-]?(?:\d+\.\d+|\d+e[+-]?\d+))$/i;
function columnsOf(keys, aliases) {
  const actual = new Map(keys.map((key) => [canonical(key), key]));
  const cols = {};
  for (const [key, alternatives] of Object.entries(aliases)) {
    const name = alternatives.map((a) => actual.get(a)).find((a) => a != null);
    if (name != null) cols[key] = name;
  }
  return cols;
}
function number(value) {
  const text = clean(value);
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(text)) return null;
  const v = Number(text);
  return Number.isFinite(v) ? v : null;
}
function probability(value) {
  const n = number(value);
  return n !== null && n >= 0 && n <= 1 ? n : null;
}
function size(value) {
  const n = number(value);
  return Number.isSafeInteger(n) && n >= 0 ? n : null;
}
function genes(value, column) {
  const source = clean(value);
  // Broad and clusterProfiler also report a leading-edge summary as
  // "tags=..., list=..., signal=..."; these are percentages, not gene IDs.
  if (!source || /^(?:tags|list|signal)\s*=/i.test(source)) return null;
  // clusterProfiler core_enrichment uses slash; GSEApy Lead_genes uses semicolon.
  const delimiter = canonical(column) === 'coreenrichment' ? /\// : /[;,]/;
  return source
    .split(delimiter)
    .map((s) => s.trim())
    .filter(Boolean);
}
function blocked(path) {
  return path.split('/').some((p) => singleSampleOrOra.test(canonical(p)) ||
    p.split(/[^a-z0-9]+/i).some((word) => singleSampleOrOra.test(canonical(word))));
}
function scalarScope(group, keys, adapters) {
  const result = {};
  const add = (g, names) => {
    const found = columnsOf(names, { ...scopeNames, ...participantCounts });
    for (const [k, label] of Object.entries(found)) {
      const value = clean(adapters.readScalar(g, label));
      if (value) result[k] = value;
    }
  };
  add(group, keys);
  for (const name of keys.filter((k) => /^(scope|parameters|params|metadata)$/i.test(k))) {
    const sub = group.get(name);
    if (sub?.type === 'Group' && ['dict', undefined, null].includes(adapters.attribute(sub, 'encoding-type')))
      add(sub, sub.keys());
  }
  return result;
}

// Every supported orientation exposes the same table interface. Only the term
// names and contrast labels are needed to populate the menus on file open.
const termKey = Symbol('pathway key');

function recognized(columns, path) {
  return Boolean(
    (columns.nes || (columns.es && gseaPath(path))) &&
    (gseaPath(path) || columns.fdr || columns.pValue || columns.adjustedP)
  );
}

function inferAxes(keys) {
  const columns = columnsOf(keys, resultNames);
  const scopes = columnsOf(keys, scopeNames);
  if (!columns.label) columns.label = columns.pathwayId || (keys.includes('NAME') ? 'NAME' : undefined);
  // GSEApy uses Name for the method or phenotype and Term for the pathway.
  const runName = keys.find((key) => key === 'Name' || key === 'name');
  if (!scopes.analysis && runName && columns.label !== runName) scopes.analysis = runName;
  return { columns, scopes };
}

function storedScalar(node) {
  return node?.type === 'Dataset' && node.shape?.length === 0 && [0, 1, 3].includes(node.metadata.type);
}

export function storedGseaCatalog(uns, adapters) {
  const { attribute, vectorLength, columnValues } = adapters;
  const archived = readRunArchive(uns, adapters);
  const entries = new Map();
  const visited = new Set();
  let lastResult;

  function register(path, inherited, keys, sizeOf, values, index = null, fallbackLabels = null, curves = null) {
    const { columns, scopes } = inferAxes(keys);
    if (!recognized(columns, path)) return false;
    const count = sizeOf(columns.nes || columns.es);
    if (!count) return false;
    if (!columns.label && (gseaPath(path) || columns.nes)) columns.label = index;
    if (!columns.label && fallbackLabels) columns.label = termKey;
    const labels = columns.label === termKey ? fallbackLabels :
      columns.label && sizeOf(columns.label) === count ? values(columns.label) : null;
    if (!labels || labels.length !== count) return false;
    // Generic RangeIndex positions do not identify pathways.
    if ((columns.label === index || columns.label === termKey) &&
        labels.every((v) => !clean(v) || genericIndexes.test(clean(v)))) return false;
    for (const [k, col] of Object.entries(columns))
      if (col !== termKey && (col == null || sizeOf(col) !== count)) delete columns[k];
    if ([inherited.method, inherited.analysis, ...path.split('/')].some((k) => /^fgsea(?:$|[^a-z])/i.test(k))) {
      if (!columns.fdr && canonical(columns.adjustedP) === 'padj') {
        columns.fdr = columns.adjustedP;
        delete columns.adjustedP;
      }
    }
    const dimensions = Object.entries(scopes)
      .filter(([, name]) => sizeOf(name) === count)
      .map(([key, name]) => [key, values(name)]);
    const counts = Object.entries(columnsOf(keys, participantCounts))
      .filter(([, name]) => sizeOf(name) === count)
      .map(([key, name]) => [key, values(name)]);
    const grouped = new Map();
    for (let i = 0; i < count; i++) {
      const scope = { ...inherited };
      for (const [key, field] of dimensions) {
        const value = clean(field[i]);
        if (value) scope[key] = value;
      }
      const recordedScope = canonical(scope.analysisScope ?? '');
      if (['overall', 'allcells'].includes(recordedScope)) scope.analysisScope = 'overall';
      else if (['celltype', 'percelltype'].includes(recordedScope) || (!recordedScope && scope.population))
        scope.analysisScope = 'cellType';
      else delete scope.analysisScope;
      if ([scope.analysis, scope.method].some((value) => singleSampleOrOra.test(canonical(value)))) continue;
      const key = JSON.stringify(scope);
      if (!grouped.has(key)) grouped.set(key, { scope, indices: [] });
      grouped.get(key).indices.push(i);
    }
    let sequence = 0;
    for (const { scope, indices } of grouped.values()) {
      // Missing row-level metadata must not split the original contrast into multiple tables.
      for (const [key, data] of counts) {
        const observed = new Set(indices.map(i => size(data[i])).filter(value => value != null));
        if (observed.size === 1) scope[key] = [...observed][0];
        else if (observed.size > 1) delete scope[key];
      }
      const id = path + '#' + sequence++;
      const method = scope.method || scope.analysis;
      const named = method && /^prerank(?:ed)?$/i.test(method) ? 'Preranked GSEA' : method;
      const origin = path.split('/').slice(-2).join(' / ');
      const title = scope.collection || named || origin;
      const label = [
        title, scope.population, scope.arm,
        scope.contrast || (scope.baseline && scope.followup ? scope.baseline + ' → ' + scope.followup : null),
        scope.field && scope.fieldValue ? scope.field + ' · ' + scope.fieldValue : null
      ].filter(Boolean).join(' · ');
      const terms = [];
      const namedIndices = [];
      for (const i of indices) {
        const label = clean(labels[i]);
        if (!label) continue;
        const term = { id: id + '@' + i, label };
        if (curves?.[i]) term.hasStoredCurve = true;
        terms.push(term);
        namedIndices.push(i);
      }
      // Keep row IDs stable when labels repeat or the file contains an unnamed row.
      const fields = { ...columns };
      if (fields.label === termKey) delete fields.label;
      const descriptor = {
        id, path, label, rowCount: indices.length, scope, analysisScope: scope.analysisScope, columns: fields, terms,
        fdrLabel: columns.fdr ?? null, adjustedPLabel: columns.adjustedP ?? null
      };
      if (terms.some(term => term.hasStoredCurve)) descriptor.hasStoredCurves = true;
      entries.set(id, { descriptor, namedIndices, values, curves });
    }
    return true;
  }

  function inspectCompound(node, scope) {
    if (node.shape?.length !== 1) return;
    const members = node.metadata.compound_type?.members;
    if (!members) return;
    const keys = members.map((member) => member.name);
    if (!recognized(inferAxes(keys).columns, node.path)) return;
    const columns = new Map();
    const values = (name) => {
      if (!columns.has(name)) {
        const { columns: resultFields, scopes } = inferAxes(keys);
        const relevant = new Set([...Object.values(resultFields), ...Object.values(scopes)]);
        const wanted = keys.map((key, index) => ({ key, index })).filter(({ key }) => relevant.has(key));
        for (const { key } of wanted) columns.set(key, []);
        for (let start = 0; start < node.shape[0]; start += 2048) {
          const records = node.slice([[start, Math.min(start + 2048, node.shape[0])]]);
          for (const row of records) {
            for (const { key, index } of wanted) {
              const value = row[index];
              columns.get(key).push(value?.length === 1 && typeof value !== 'string' ? value[0] : value);
            }
          }
        }
      }
      return columns.get(name);
    };
    register(node.path, scope, keys, () => node.shape[0], values);
  }

  function inspect(group, inherited = {}) {
    if (!group || blocked(group.path)) return;
    if (group.type === 'Dataset') {
      inspectCompound(group, inherited);
      return;
    }
    if (group.type !== 'Group') return;
    const address = String(group.create_reference().ref_data);
    if (visited.has(address)) return;
    visited.add(address);
    const encoding = attribute(group, 'encoding-type');
    const isFrame = encoding === 'dataframe';
    if (encoding && encoding !== 'dict' && !isFrame) return;
    const keys = group.keys().filter(key => group.path !== '/uns' || !archived.keys.has(key));
    const scope = group.path === '/uns' ? {} : { ...inherited, ...scalarScope(group, keys, adapters) };
    if ([scope.method, scope.analysis].some((value) => singleSampleOrOra.test(canonical(value)))) return;
    const index = attribute(group, '_index') ||
      (gseaPath(group.path) ? keys.find((key) => key === '_index' || key === 'index') : null);
    const sizeOf = (key) => vectorLength(group.get(key));
    const legacy = keys.includes('__categories') ? group.get('__categories') : null;
    const categories = new Set(legacy?.keys() || []);
    const values = (key) => columnValues(group.get(key), categories.has(key) ? legacy.get(key) : null);
    const regular = register(group.path, scope, keys, sizeOf, values, index);
    if (isFrame) {
      // In a transposed dataframe the statistic names occur in its index.
      if (!regular && index) {
        const metrics = values(index).map(clean);
        if (!recognized(inferAxes(metrics).columns, group.path)) return;
        const terms = keys.filter((key) => key !== index && sizeOf(key) === metrics.length);
        const rows = terms.map(values);
        register(group.path, scope, metrics, () => terms.length,
          (key) => rows.map((row) => row[metrics.indexOf(key)]), null, terms);
      }
      return;
    }

    // pandas to_dict() stores one keyed dictionary per result column. Align
    // every value by its row key; optional columns may be sparse or reordered.
    const consumed = new Set();
    const axes = inferAxes(keys);
    const metric = axes.columns.nes || axes.columns.es;
    const metricNode = metric && group.get(metric);
    if (!regular && metricNode?.type === 'Group' && recognized(axes.columns, group.path) &&
        [null, undefined, 'dict'].includes(attribute(metricNode, 'encoding-type'))) {
      const all = new Set([...Object.values(axes.columns), ...Object.values(axes.scopes)]);
      const dicts = keys.filter((key) => all.has(key) && group.get(key)?.type === 'Group');
      const byKey = new Map(dicts.map((key) => [key, new Set(group.get(key).keys())]));
      const rowKeys = [...new Set([axes.columns.label, axes.columns.nes, axes.columns.es]
        .flatMap((key) => [...(byKey.get(key) || [])]))];
      const isScalarTable = [axes.columns.nes, axes.columns.es].some((key) => {
        const first = byKey.get(key)?.values().next().value;
        return first !== undefined && storedScalar(group.get(key).get(first));
      });
      if (isScalarTable && register(group.path, scope, dicts, () => rowKeys.length, (key) => {
            const column = group.get(key);
            return rowKeys.map((k) => byKey.get(key).has(k) ? readCell(column.get(k)) : null);
          }, null, rowKeys))
        for (const key of dicts) consumed.add(key);
    }

    // GSEApy .results maps each pathway to scalar ES, NES and optional
    // statistics. Keep the running enrichment and rank vectors out of memory.
    const rowGroups = [], names = new Set();
    for (const key of keys) {
      if (consumed.has(key) || blocked(key) || key === '__categories') continue;
      try {
        const child = group.get(key);
        if (child?.type !== 'Group' || ![null, undefined, 'dict'].includes(attribute(child, 'encoding-type'))) continue;
        const childKeys = child.keys();
        const { columns } = inferAxes(childKeys);
        const score = columns.nes || columns.es;
        if (!score || !recognized(columns, group.path) || !storedScalar(child.get(score))) continue;
        for (const name of childKeys) names.add(name);
        // GSEApy's raw results store the observed running trace at every rank and zero-based hits.
        const trace = childKeys.includes('RES') ? child.get('RES') : null;
        const curve = trace?.shape?.length === 1 && trace.shape[0] && [0, 1].includes(trace.metadata.type)
          ? {trace, hits: childKeys.includes('hits') ? child.get('hits') : null} : null;
        rowGroups.push({ key, node: child, keys: new Set(childKeys), curve });
      } catch { /* Unrelated optional metadata can be unreadable. */ }
    }
    if (rowGroups.length && register(group.path, scope, [...names], () => rowGroups.length,
      (key) => rowGroups.map((row) => row.keys.has(key) ? readCell(row.node.get(key)) : null),
      null, rowGroups.map((row) => row.key), rowGroups.map((row) => row.curve)))
      for (const row of rowGroups) consumed.add(row.key);

    for (const key of keys) {
      if (consumed.has(key) || blocked(key) || key === '__categories') continue;
      try {
        inspect(group.get(key), scope);
      } catch { /* A malformed optional object must not suppress its siblings. */ }
    }
  }

  function readCell(node) {
    if (storedScalar(node)) return node.value;
    return vectorLength(node) !== null ? columnValues(node) : null;
  }

  if (uns) inspect(uns);

  function read(id) {
    if (lastResult?.id === id) return lastResult;
    if (archived.readers.has(id)) {
      lastResult = archived.readers.get(id)();
      return lastResult;
    }
    const item = entries.get(id);
    if (!item) throw Error('Choose a stored GSEA table from this H5AD.');
    const { descriptor, namedIndices, values } = item;
    const data = {};
    for (const [key, field] of Object.entries(descriptor.columns)) {
      if (key !== 'label') data[key] = values(field);
    }
    const rows = namedIndices.map((i, index) => {
      const matched = size(data.matchedSize?.[i]);
      const ratio = clean(data.tag?.[i]).match(/^\d+\s*\/\s*(\d+)$/);
      return {
        ...descriptor.terms[index],
        pathwayId: clean(data.pathwayId?.[i]) || null,
        nes: number(data.nes?.[i]), es: number(data.es?.[i]),
        fdr: probability(data.fdr?.[i]), adjustedP: probability(data.adjustedP?.[i]),
        pValue: probability(data.pValue?.[i]),
        leadingEdge: genes(data.leadingEdge?.[i], descriptor.columns.leadingEdge),
        matchedSize: matched ?? (ratio ? size(ratio[1]) : null), sourceSize: size(data.sourceSize?.[i])
      };
    });
    lastResult = { ...descriptor, rows, unnamedRows: descriptor.rowCount - rows.length };
    return lastResult;
  }
  function readCurve(id, rowId) {
    const entry = entries.get(id);
    if (!entry?.curves) return null;
    const position = entry.descriptor.terms.findIndex(term => term.id === rowId);
    const stored = entry.curves[entry.namedIndices[position]];
    if (!stored) return null;
    const row = read(id).rows[position];
    const running = Float64Array.from(stored.trace.value);
    if (!running.every(Number.isFinite)) throw Error('The recorded running enrichment curve contains missing scores.');
    if (stored.hits && (stored.hits.shape?.length !== 1 || ![0, 1].includes(stored.hits.metadata.type)))
      throw Error('The recorded matched-gene ranks are invalid.');
    const rawHits = stored.hits?.value;
    for (let i = 0; i < (rawHits?.length ?? 0); i++) {
      const rank = Number(rawHits[i]);
      if (!Number.isInteger(rank) || rank < 0 || rank >= running.length || (i && rank <= Number(rawHits[i - 1])))
        throw Error('The recorded matched-gene ranks are invalid.');
    }
    const hits = rawHits == null ? null : Int32Array.from(rawHits, Number);
    let high = 0, low = 0;
    for (let i = 1; i < running.length; i++) {
      if (running[i] > running[high]) high = i;
      if (running[i] < running[low]) low = i;
    }
    const positive = row.es == null ? running[high] > -running[low] : row.es >= 0;
    const peak = positive ? high : low;
    return {running, hits, peakRank: peak + 1, es: row.es ?? running[peak], leadingEdge: row.leadingEdge};
  }
  return { descriptors: [...archived.descriptors, ...[...entries.values()].map((x) => x.descriptor)], read, readCurve };
}
