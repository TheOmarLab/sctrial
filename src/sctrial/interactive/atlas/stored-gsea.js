// Read reported pathway-level enrichment tables only. The selected atlas
// population, group and visits are never used to label a saved analysis.
const canonical = (name) =>
  String(name)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
const scopeNames = {
  population: ['population', 'celltype', 'cellpopulation'],
  arm: ['arm', 'treatmentarm', 'studygroup'],
  baseline: ['baseline', 'baselinevisit', 'referencevisit'],
  followup: ['followup', 'followupvisit', 'comparisonvisit'],
  contrast: ['contrast', 'comparison'],
  collection: ['collection', 'genesetcollection', 'genelibrary', 'library'],
  method: ['method', 'nullmodel'],
  analysis: ['analysis', 'analysisname'],
  field: ['field', 'fieldname'],
  fieldValue: ['fieldvalue']
};
const resultNames = {
  label: ['term', 'pathway', 'genesetname', 'pathwayname', 'geneset', 'description'],
  nes: ['nes', 'normalizedenrichmentscore', 'normalisedenrichmentscore'],
  es: ['es', 'enrichmentscore'],
  pValue: ['nompval', 'nominalp', 'nominalpvalue', 'nominalpval', 'pval', 'pvalue'],
  fdr: ['fdrqval', 'fdrqvalue', 'fdr', 'qvalue', 'qval', 'bhadjustedp', 'bhadjustedpvalue', 'padjbh'],
  adjustedP: ['padj', 'adjpval', 'adjustedp', 'adjustedpvalue', 'padjust'],
  leadingEdge: ['leadgenes', 'leadingedge', 'leadingedgegenes', 'coreenrichment'],
  matchedSize: ['matchedsize', 'matchedgenes', 'nmatched', 'matchedsetsize', 'size'],
  sourceSize: ['sourcesize', 'sourcegenes', 'sourcegenecount'],
  tag: ['tag']
};
const clean = (v) => (v === null || v === undefined ? '' : String(v).trim());
const skipField =
  /^(?:rankgenesgroups|ssgsea|aucell|gsva|ucell|ora|overrepresentation|diffexp|differentialexpression)/;
const positivePath = /(?:^|[^a-z])(?:gsea(?:py)?|fgsea|prerank(?:ed)?|res2d)(?:$|[^a-z])/i;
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
  if (!source) return null;
  // clusterProfiler core_enrichment uses slash; GSEApy Lead_genes uses semicolon.
  const delimiter = canonical(column) === 'coreenrichment' ? /\// : /[;,]/;
  return source
    .split(delimiter)
    .map((s) => s.trim())
    .filter(Boolean);
}
function blocked(path) {
  return path.split('/').some((p) => skipField.test(canonical(p)));
}
function scalarScope(group, keys, adapters) {
  const result = {};
  const add = (g, names) => {
    const found = columnsOf(names, scopeNames);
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

export function storedGseaCatalog(uns, adapters) {
  const { attribute, vectorLength, columnValues } = adapters;
  const entries = new Map();
  const visited = new Set();
  const resultCache = new Map();

  function inspectTable(group, keys, inherited, isDataframe) {
    const columns = columnsOf(keys, resultNames);
    if (!columns.nes) return false;
    const n = vectorLength(group.get(columns.nes));
    if (!n) return false;
    const index = isDataframe ? attribute(group, '_index') : null;
    if (!columns.label && keys.includes('NAME') && columns.tag) columns.label = 'NAME';
    if (!columns.label && typeof index === 'string' && positivePath.test(group.path)) columns.label = index;
    if (!columns.label || vectorLength(group.get(columns.label)) !== n) return false;
    if (!positivePath.test(group.path) && !columns.fdr && !columns.pValue && !columns.adjustedP) return false;
    const knownVector = (name) => vectorLength(group.get(name)) === n;
    for (const [k, column] of Object.entries(columns)) if (!knownVector(column)) delete columns[k];
    const scopes = columnsOf(keys, scopeNames);
    // In GSEApy Name identifies a run or phenotype and Term identifies its pathway.
    if (!scopes.analysis && keys.includes('Name') && columns.label !== 'Name') scopes.analysis = 'Name';
    const legacyCategories = keys.includes('__categories') ? group.get('__categories') : null;
    const categorical = legacyCategories ? new Set(legacyCategories.keys()) : new Set();
    const values = (key) =>
      columnValues(group.get(key), categorical.has(key) ? legacyCategories.get(key) : null);
    const dimensions = Object.entries(scopes)
      .filter(([, name]) => knownVector(name))
      .map(([key, name]) => [key, values(name)]);
    const labels = values(columns.label);
    // A default pandas RangeIndex contains row numbers, not pathway identities.
    if (index === columns.label && labels.every((x) => !clean(x) || genericIndexes.test(clean(x))))
      return false;
    const grouped = new Map();
    for (let i = 0; i < n; i++) {
      const scope = { ...inherited };
      for (const [key, field] of dimensions) {
        const value = clean(field[i]);
        if (value) scope[key] = value;
      }
      if (
        /^(?:ssgsea|gsva|aucell|ucell)$/i.test(scope.method || '') ||
        /^(?:ssgsea|gsva|aucell|ucell)$/i.test(scope.analysis || '')
      )
        continue;
      const key = JSON.stringify(scope);
      if (!grouped.has(key)) grouped.set(key, { scope, indices: [] });
      grouped.get(key).indices.push(i);
    }
    let sequence = 0;
    for (const { scope, indices } of grouped.values()) {
      const id = group.path + '#' + sequence++;
      const method = scope.method || scope.analysis;
      const named = method && /^prerank(?:ed)?$/i.test(method) ? 'Preranked GSEA' : method;
      const origin = group.path.split('/').slice(-2).join(' / ');
      const title = scope.collection || named || origin;
      const label = [
        title,
        scope.population,
        scope.arm,
        scope.contrast || (scope.baseline && scope.followup ? scope.baseline + ' → ' + scope.followup : null),
        scope.field && scope.fieldValue ? scope.field + ' · ' + scope.fieldValue : null
      ]
        .filter(Boolean)
        .join(' · ');
      const descriptor = {
        id,
        path: group.path,
        label,
        rowCount: indices.length,
        scope,
        columns,
        fdrLabel: columns.fdr ?? null,
        adjustedPLabel: columns.adjustedP ?? null
      };
      entries.set(id, { descriptor, indices, values });
    }
    return true;
  }

  function inspect(group, inherited = {}) {
    if (!group || group.type !== 'Group' || blocked(group.path)) return;
    const address = String(group.create_reference().ref_data);
    if (visited.has(address)) return;
    visited.add(address);
    const encoding = attribute(group, 'encoding-type');
    const isDataframe = encoding === 'dataframe';
    if (encoding && encoding !== 'dict' && !isDataframe) return;
    const keys = group.keys();
    const scope = group.path === '/uns' ? {} : { ...inherited, ...scalarScope(group, keys, adapters) };
    if (inspectTable(group, keys, scope, isDataframe) || isDataframe) return;
    for (const key of keys) {
      if (blocked(key) || ['scope', 'parameters', 'params', 'metadata', '__categories'].includes(key))
        continue;
      // Optional discovery may encounter unsupported user metadata. One such
      // object must not suppress valid tables in its sibling groups.
      try {
        inspect(group.get(key), scope);
      } catch {
        /* unrelated or unsupported optional object */
      }
    }
  }
  try {
    inspect(uns);
  } catch {
    /* The atlas also supports studies without readable enrichment metadata. */
  }

  function read(id) {
    const item = entries.get(id);
    if (!item) throw Error('Choose a stored GSEA table from this H5AD.');
    if (resultCache.has(id)) return resultCache.get(id);
    const { descriptor, indices, values } = item;
    const data = Object.fromEntries(
      Object.entries(descriptor.columns).map(([key, name]) => [key, values(name)])
    );
    const rows = [];
    let unnamedRows = 0;
    for (const i of indices) {
      const label = clean(data.label[i]);
      if (!label) {
        unnamedRows++;
        continue;
      }
      const matched = size(data.matchedSize?.[i]);
      const ratio = clean(data.tag?.[i]).match(/^\d+\s*\/\s*(\d+)$/);
      rows.push({
        id: descriptor.id + '@' + i,
        label,
        nes: number(data.nes[i]),
        es: number(data.es?.[i]),
        fdr: probability(data.fdr?.[i]),
        adjustedP: probability(data.adjustedP?.[i]),
        pValue: probability(data.pValue?.[i]),
        leadingEdge: genes(data.leadingEdge?.[i], descriptor.columns.leadingEdge),
        matchedSize: matched ?? (ratio ? size(ratio[1]) : null),
        sourceSize: size(data.sourceSize?.[i])
      });
    }
    const result = { ...descriptor, rows, unnamedRows };
    resultCache.clear();
    resultCache.set(id, result);
    return result;
  }
  return { descriptors: [...entries.values()].map((x) => x.descriptor), read };
}
