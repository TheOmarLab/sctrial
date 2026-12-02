import { ALL_CELL_TYPES } from './population-scope.js';
import { listPathways } from './curated-pathways.js';
import { technicalColumn } from './study-detection.js';
import { defaultStudyTitle } from './study-title.js';

import { rankedCatalog } from './gene-ranking.js';
import { pairedGeneRanking, selectParticipants } from './paired-ranking.js';
import { nounFor } from './display-text.js';

const binsPerFeature = 32;
const visits = ['pre', 'post'];
const normalizationUnits = {
  counts: 'log1p(CP10K)',
  log1p: 'stored log1p expression',
  log1p_tpm: 'log1p(TPM)',
  tpm: 'TPM',
  as_is: 'stored expression'
};
// Map legends and inspectors name the scale in plain words. Study overview and
// saved analyses keep the exact matrix scale above.
const displayUnits = {
  counts: 'expression per 10,000 counts (log scale)',
  log1p: 'expression (log scale)',
  log1p_tpm: 'expression in TPM (log scale)',
  tpm: 'expression in TPM',
  as_is: 'expression as stored'
};

const present = (v) => v !== null && v !== undefined && String(v).trim() !== '';
const normalizedLabel = (v) => (present(v) ? String(v) : null);
const unique = (values) => [...new Set(values)];

function validateMapping(schema, config) {
  const fields = [config.population, config.visit, config.arm, config.participant].filter(Boolean);
  if (!config.population || !config.visit) throw Error('Map the population and visit columns.');
  if (new Set(fields).size !== fields.length)
    throw Error('Use separate columns for population, visit, arm and participant.');
  const names = new Set(schema.obsColumns.map((c) => c.name));
  for (const field of fields) {
    if (!names.has(field)) throw Error('Observation column not found: ' + field);
  }
  if (
    !present(config.baseline) ||
    !present(config.followup) ||
    String(config.baseline) === String(config.followup)
  ) {
    throw Error('Choose two different observed visits.');
  }
  if (config.embedding) {
    if (!schema.embeddings.includes(config.embedding))
      throw Error('The selected two-dimensional embedding is unavailable.');
  } else if (
    !Array.isArray(config.axisGenes) ||
    config.axisGenes.length !== 2 ||
    !config.axisGenes.every(present) ||
    config.axisGenes[0] === config.axisGenes[1]
  ) {
    throw Error(
      'Select an embedding or two different measured genes for the horizontal and vertical axes.'
    );
  }
  return fields;
}

function regions(labels, counts, prefix, missingLabel) {
  const index = new Map();
  if (counts.has(null)) {
    while (counts.has(missingLabel)) missingLabel += ' (missing)';
  }
  const entries = [...counts.keys()].sort((a, b) => {
    if (prefix === 'p' && counts.get(a) !== counts.get(b)) return counts.get(b) - counts.get(a);
    return String(a ?? missingLabel).localeCompare(String(b ?? missingLabel));
  });
  for (const key of entries) {
    const i = labels.length;
    index.set(key, i);
    labels.push({ id: prefix + i, label: key ?? missingLabel });
  }
  return index;
}

function selectCells(schema, config, cellData, readCoordinates = true) {
  const { columns, xy } = cellData;
  const visitColumn = columns[config.visit];
  const popColumn = columns[config.population];
  const armColumn = config.arm ? columns[config.arm] : null;
  const personColumn = config.participant ? columns[config.participant] : null;
  const before = String(config.baseline),
    after = String(config.followup);
  const popCounts = new Map(),
    armCounts = new Map(),
    participantIds = new Set(),
    rows = [];
  const audit = {
    missingVisit: 0,
    otherVisits: 0,
    missingPopulation: 0,
    missingArm: 0,
    missingParticipant: 0
  };
  const nVisit = [0, 0];
  if (readCoordinates && config.embedding && xy?.length !== 2 * schema.nObs)
    throw Error('The embedding does not contain two coordinates for every observation.');
  for (let row = 0; row < schema.nObs; row++) {
    const label = normalizedLabel(visitColumn[row]);
    if (label !== before && label !== after) {
      if (label === null) audit.missingVisit++;
      else audit.otherVisits++;
      continue;
    }
    rows.push(row);
    nVisit[Number(label === after)]++;
    const pop = normalizedLabel(popColumn[row]);
    if (pop === null) audit.missingPopulation++;
    popCounts.set(pop, (popCounts.get(pop) || 0) + 1);
    const arm = armColumn ? normalizedLabel(armColumn[row]) : null;
    if (armColumn) {
      if (arm === null) audit.missingArm++;
      armCounts.set(arm, (armCounts.get(arm) || 0) + 1);
    }
    if (personColumn) {
      const person = normalizedLabel(personColumn[row]);
      if (person === null) audit.missingParticipant++;
      else participantIds.add(person);
    }
  }
  if (!nVisit[0] || !nVisit[1]) throw Error('Each selected visit must contain at least one observation.');
  const populations = [],
    arms = [{ id: 'all', label: armColumn ? 'All groups' : 'All cells' }];
  const popMap = regions(populations, popCounts, 'p', 'Missing population label');
  const armMap = regions(arms, armCounts, 'a', 'Missing arm label');
  const n = rows.length,
    popCodes = new Uint32Array(n),
    armCodes = new Uint32Array(n),
    visitCodes = new Uint8Array(n);
  const coordinates = readCoordinates ? new Float64Array(n * 2) : null;
  const people = personColumn ? new Array(n) : null;
  for (let i = 0; i < n; i++) {
    const row = rows[i];
    popCodes[i] = popMap.get(normalizedLabel(popColumn[row]));
    if (armColumn) armCodes[i] = armMap.get(normalizedLabel(armColumn[row]));
    visitCodes[i] = Number(String(visitColumn[row]) === after);
    if (people) people[i] = normalizedLabel(personColumn[row]);
    if (readCoordinates && config.embedding) {
      const x = xy[2 * row],
        y = xy[2 * row + 1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        throw Error(
          'The selected embedding has non-finite coordinates at the chosen visits. Select another embedding or use gene axes.'
        );
      }
      coordinates[2 * i] = x;
      coordinates[2 * i + 1] = y;
    }
  }
  return {
    rows,
    popCodes,
    armCodes,
    visitCodes,
    coordinates,
    people,
    participantIds,
    populations,
    arms,
    audit,
    scopeIndices: arms.map((_, arm) => (arm ? [0, arm] : [0]))
  };
}

// Codes follow the retained map rows. Missing annotations have an explicit
// sentinel, irrespective of the order or text of the recorded labels.
function encodeMapFacet(values, rows = null, boolean = false) {
  const size = rows ? rows.length : values.length;
  const codes = new Int32Array(size);
  const labels = [];
  const lookup = new Map();
  let presentCount = 0;
  for (let i = 0; i < size; i++) {
    let label = normalizedLabel(values[rows ? rows[i] : i]);
    if (label === null) {
      codes[i] = -1;
      continue;
    }
    if (boolean) {
      if (label === '0' || label === 'false') label = 'False';
      if (label === '1' || label === 'true') label = 'True';
    }
    presentCount++;
    if (!lookup.has(label)) {
      lookup.set(label, labels.length);
      labels.push(label);
    }
    codes[i] = lookup.get(label);
  }
  return { codes, labels, presentCount };
}

function observationFacets(reader, cells, config) {
  const mapped = new Set([config.participant, config.population, config.arm, config.visit]);
  const columns = reader.schema.obsColumns.filter(({ name, kind, integer, isIndex, levelCount }) => {
    const cellId = /^(?:(?:cell|obs|row)[ _.-]?(?:id|name|key)|(?:cell[ _.-]?)?barcodes?|uuid)$/i.test(name);
    // Some H5ADs store discrete codes as integers rather than categoricals.
    const discreteName = /(?:^|[ _.:-])(?:cluster|leiden|louvain|stage|grade|group|class|subtype|status|response|sample_id|donor_id|patient_id|participant_id)(?:s|_id|_code)?(?:$|[ _.:-])/i.test(name);
    const grouping = ['categorical', 'string', 'boolean'].includes(kind) || (integer && discreteName);
    return grouping && !mapped.has(name) && !isIndex && !technicalColumn(name) &&
      !cellId && levelCount !== reader.schema.nObs;
  });
  const types = new Map(columns.map(({name, kind}) => [name, kind]));
  const mapParticipants = cells.people && cells.participantIds.size
    ? encodeMapFacet(cells.people)
    : null;
  async function readMapFacet(name) {
    if (!types.has(name)) throw Error('Choose an available categorical observation column.');
    const values = await reader.readColumn(name);
    const {codes, labels, presentCount} = encodeMapFacet(values, cells.rows, types.get(name) === 'boolean');
    // String columns have no stored category count. Discover per-cell IDs
    // only when requested, without loading all observation columns on import.
    if (labels.length > 1 && labels.length === presentCount)
      throw Error(name + ' has a distinct value for every annotated cell in these visits. Choose a grouping column.');
    return {codes, labels};
  }
  return {
    mapParticipants: mapParticipants ? {codes: mapParticipants.codes, labels: mapParticipants.labels} : null,
    mapFacetColumns: columns.map(({name}) => name),
    readMapFacet
  };
}

async function requestedSets(config) {
  const builtIns = config.pathways?.length ? await listPathways() : [];
  const byId = new Map(builtIns.map((set) => [set.id, set]));
  const selected = unique(config.pathways || []).map((id) => {
    if (!byId.has(id)) throw Error('Unknown Reactome gene set: ' + id);
    return byId.get(id);
  });
  for (const [i, set] of (config.customPathways || []).entries()) {
    if (!present(set.label) || !Array.isArray(set.members) || !set.members.length) {
      throw Error('Each custom pathway needs a name and a list of measured gene identifiers.');
    }
    selected.push({
      id: String(set.id || 'custom' + i), label: String(set.label),
      members: unique(set.members.map(String)), accession: set.accession,
      source: set.source, description: set.description
    });
  }
  return selected;
}

async function panelFor(variables, config, warnings) {
  const chosen = unique(config.genes || []),
    sets = await requestedSets(config);
  const axes = config.embedding ? [] : config.axisGenes;
  if (!chosen.length && !sets.length && !axes.length)
    return { features: [], indices: [], axisCols: [], featureCols: [] };
  const unit = displayUnits[config.normalization];
  if (!unit) throw Error('Specify the measurement scale of the expression matrix.');
  const { index } = await variables();
  function requireGene(gene) {
    if (!index.has(gene)) throw Error('Gene not found in the selected feature column: ' + gene);
    if (index.get(gene) < 0)
      throw Error('The identifier ' + gene + ' occurs more than once. Choose a unique feature column.');
  }
  for (const gene of [...chosen, ...axes]) requireGene(gene);
  const features = chosen.map((label, i) => ({ id: 'g' + i, label, kind: 'gene', unit }));
  const featureGenes = chosen.map((g) => [g]);
  for (const set of sets) {
    const members = unique(set.members.filter((g) => index.has(g) && index.get(g) >= 0));
    const ambiguous = set.members.filter((g) => index.get(g) === -1);
    if (ambiguous.length)
      warnings.push(set.label + ': omitted ' + ambiguous.length + ' ambiguous member ' + nounFor(ambiguous.length, 'identifier') + '.');
    if (!members.length) {
      warnings.push(set.label + ' has no uniquely matched members in the selected matrix.');
      continue;
    }
    const feature = {
      id: set.id,
      label: set.label,
      kind: 'pathway',
      unit: 'Mean member ' + unit,
      memberUnit: unit,
      members,
      memberCount: members.length,
      sourceMemberCount: set.members.length,
      source: set.source || (set.accession ? 'Human Reactome_2022 (Enrichr)' : 'User-provided gene set'),
      ...(set.description ? { description: set.description } : {})
    };
    if (/^R-[A-Z]{3}-[0-9]+$/.test(set.accession)) {
      feature.accession = set.accession;
      feature.url = 'https://reactome.org/content/detail/' + set.accession;
    }
    features.push(feature);
    featureGenes.push(members);
  }
  const panel = unique([...axes, ...featureGenes.flat()]);
  const panelIndex = new Map(panel.map((gene, i) => [gene, i]));
  return {
    features,
    indices: panel.map((g) => index.get(g)),
    axisCols: axes.map((g) => panelIndex.get(g)),
    featureCols: featureGenes.map((genes) => genes.map((g) => panelIndex.get(g)))
  };
}

function makeCapture() {
  return { cells: 0, people: new Map(), populations: new Map() };
}

function makePopulation(nFeatures, nColumns) {
  return {
    cells: 0,
    people: new Map(),
    sums: new Float64Array(nFeatures),
    zeros: new Uint32Array(nFeatures),
    bins: new Uint32Array(nFeatures * binsPerFeature),
    columnSums: new Float64Array(nColumns)
  };
}

function countCells(cells, panel) {
  const captures = cells.arms.map(() => [makeCapture(), makeCapture()]);
  for (let i = 0; i < cells.rows.length; i++) {
    const arm = cells.armCodes[i],
      visit = cells.visitCodes[i],
      pop = cells.popCodes[i],
      person = cells.people?.[i];
    for (const scope of cells.scopeIndices[arm]) {
      const cap = captures[scope][visit];
      cap.cells++;
      if (!cap.populations.has(pop))
        cap.populations.set(pop, makePopulation(panel.features.length, panel.indices.length));
      const group = cap.populations.get(pop);
      group.cells++;
      if (person != null) {
        cap.people.set(person, (cap.people.get(person) || 0) + 1);
        if (!group.people.has(person))
          group.people.set(person, { cells: 0, sums: new Float64Array(panel.features.length) });
        group.people.get(person).cells++;
      }
    }
  }
  return captures;
}

function recordExpression(cells, panel, captures, signals, maxima, block) {
  const { values, offset, rowCount } = block;
  const { features, indices, featureCols, axisCols } = panel;
  const nCols = indices.length,
    nFeatures = features.length;
  for (let row = 0; row < rowCount; row++) {
    const i = offset + row,
      start = row * nCols,
      signalStart = i * nFeatures;
    for (let j = 0; j < nCols; j++) {
      if (!Number.isFinite(values[start + j]) || values[start + j] < 0) {
        throw Error(
          'Select a nonnegative expression layer. Centered or residual matrices do not support these expression and pathway displays.'
        );
      }
    }
    if (axisCols.length) {
      cells.coordinates[2 * i] = values[start + axisCols[0]];
      cells.coordinates[2 * i + 1] = values[start + axisCols[1]];
    }
    for (let f = 0; f < nFeatures; f++) {
      const columns = featureCols[f];
      let value = 0;
      for (const j of columns) value += values[start + j];
      value /= columns.length;
      signals[signalStart + f] = value;
      if (value > maxima[f]) maxima[f] = value;
    }
    const arm = cells.armCodes[i],
      visit = cells.visitCodes[i],
      pop = cells.popCodes[i],
      person = cells.people?.[i];
    for (const scope of cells.scopeIndices[arm]) {
      const g = captures[scope][visit].populations.get(pop);
      const individual = person != null ? g.people.get(person) : null;
      for (let f = 0; f < nFeatures; f++) {
        const value = signals[signalStart + f];
        g.sums[f] += value;
        if (individual) individual.sums[f] += value;
        if (value === 0) g.zeros[f]++;
      }
      for (let j = 0; j < nCols; j++) g.columnSums[j] += values[start + j];
    }
  }
}

function coordinateDomains(xy) {
  let xmin = Infinity,
    xmax = -Infinity,
    ymin = Infinity,
    ymax = -Infinity;
  for (let i = 0; i < xy.length; i += 2) {
    const x = xy[i],
      y = xy[i + 1];
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  return [
    [xmin, xmax],
    [ymin, ymax]
  ];
}

function encodePoints(config, cells, panel, captures, signals, maxima) {
  const [xDomain, yDomain] = coordinateDomains(cells.coordinates);
  const dx = xDomain[1] - xDomain[0],
    dy = yDomain[1] - yDomain[0];
  if (!config.embedding && (dx === 0 || dy === 0)) {
    throw Error(
      'A selected gene axis is constant across the two visits. Choose two genes with variation or use a stored embedding.'
    );
  }
  const maxCategory = Math.max(cells.arms.length, cells.populations.length) - 1;
  const width = maxCategory <= 255 ? 1 : maxCategory <= 65535 ? 2 : 4;
  const nFeatures = panel.features.length,
    valueOffset = 5 + 2 * width,
    stride = valueOffset + nFeatures;
  const points = new ArrayBuffer(cells.rows.length * stride);
  const view = new DataView(points);
  const writeCategory = width === 1 ? 'setUint8' : width === 2 ? 'setUint16' : 'setUint32';
  for (let i = 0; i < cells.rows.length; i++) {
    const pos = i * stride,
      arm = cells.armCodes[i],
      visit = cells.visitCodes[i],
      pop = cells.popCodes[i];
    view.setUint16(
      pos,
      dx ? Math.round((65535 * (cells.coordinates[2 * i] - xDomain[0])) / dx) : 32768,
      true
    );
    view.setUint16(
      pos + 2,
      dy ? Math.round((65535 * (cells.coordinates[2 * i + 1] - yDomain[0])) / dy) : 32768,
      true
    );
    view[writeCategory](pos + 4, pop, true);
    view[writeCategory](pos + 4 + width, arm, true);
    view.setUint8(pos + 4 + 2 * width, visit);
    const pooled = captures[0][visit].populations.get(pop);
    const stratum = arm ? captures[arm][visit].populations.get(pop) : null;
    for (let f = 0; f < nFeatures; f++) {
      const value = signals[i * nFeatures + f],
        fraction = maxima[f] ? value / maxima[f] : 0;
      view.setUint8(pos + valueOffset + f, fraction > 0 ? Math.max(1, Math.round(255 * fraction)) : 0);
      recordBin(f, fraction, pooled, stratum);
    }
  }
  const map = {
    rows: cells.rows.length,
    stride,
    categoryBytes: width,
    featureIds: panel.features.map((f) => f.id),
    xDomain,
    yDomain
  };
  return { map, points };
}

function recordBin(f, fraction, pooled, stratum) {
  const bin = f * binsPerFeature + Math.min(binsPerFeature - 1, Math.floor(binsPerFeature * fraction));
  pooled.bins[bin]++;
  if (stratum) stratum.bins[bin]++;
}

function pairedFractions(list, caps, pop) {
  return list.map((person) => {
    const pair = {};
    for (const [i, key] of visits.entries()) {
      const totalCells = caps[i].people.get(person);
      const cells = caps[i].populations.get(pop)?.people.get(person)?.cells || 0;
      pair[key] = { cells, totalCells, fraction: cells / totalCells };
    }
    return pair;
  });
}

function summarizeGroups(cells, panel, captures, measurementsOnly = false) {
  const groups = [];
  const paired = [];
  for (const [arm, caps] of captures.entries()) {
    const matches = [...caps[0].people.keys()].filter((id) => caps[1].people.has(id));
    paired.push(matches.length);
    for (let pop = 0; pop < cells.populations.length; pop++) {
      const pairs = measurementsOnly ? [] : pairedFractions(matches, caps, pop);
      for (const [v, visit] of visits.entries()) {
        const capture = caps[v],
          group = capture.populations.get(pop),
          n = group?.cells || 0;
        const signals = Object.create(null);
        for (const [f, feature] of panel.features.entries()) {
          let sumOfIndividualMeans = 0;
          if (group) for (const p of group.people.values()) sumOfIndividualMeans += p.sums[f] / p.cells;
          const signal = {
            mean: n ? group.sums[f] / n : null,
            participantMean: group?.people.size ? sumOfIndividualMeans / group.people.size : null,
            zeros: group?.zeros[f] || 0,
            bins: group
              ? Array.from(group.bins.subarray(f * binsPerFeature, (f + 1) * binsPerFeature))
              : Array(binsPerFeature).fill(0)
          };
          if (feature.kind === 'pathway') {
            signal.memberMeans = panel.featureCols[f].map((c) => (n ? group.columnSums[c] / n : null));
          }
          signals[feature.id] = signal;
        }
        groups.push({
          arm: cells.arms[arm].id,
          visit,
          population: cells.populations[pop].id,
          cells: n,
          totalCells: capture.cells,
          fraction: capture.cells ? n / capture.cells : null,
          participants: cells.people ? group?.people.size || 0 : null,
          totalParticipants: cells.people ? capture.people.size : null,
          participantPairs: pairs,
          signals
        });
      }
    }
  }
  return { groups, paired };
}

function embeddingName(key) {
  if (!key) return 'Gene space';
  const base = key.split('/').pop().replace(/^X_/, '');
  return /^(umap|pca|tsne)$/i.test(base) ? base.toUpperCase() : base;
}

async function readPanel(reader, config, cells, panel, onProgress, libraryTotals) {
  const captures = countCells(cells, panel),
    n = cells.rows.length,
    k = panel.features.length;
  const signals = new Float64Array(n * k),
    maxima = new Float64Array(k);
  if (panel.indices.length) {
    let read = 0,
      lastReported = -1;
    await reader.readExpression({
      layer: config.layer,
      indices: panel.indices,
      libraryTotals,
      rows: cells.rows,
      scale: config.normalization === 'counts' ? 'counts' : 'stored',
      onBlock(block) {
        if (block.offset !== read || block.values.length !== block.rowCount * panel.indices.length) {
          throw Error('The expression matrix row order does not match the selected observations.');
        }
        recordExpression(cells, panel, captures, signals, maxima, block);
        read += block.rowCount;
        const percent = Math.floor((100 * read) / n);
        if (percent !== lastReported) {
          onProgress('Reading measured expression · ' + percent + '%');
          lastReported = percent;
        }
      }
    });
    if (read !== n) throw Error('The expression matrix is incomplete for the selected observations.');
  }
  panel.features.forEach((f, i) => {
    f.domain = [0, maxima[i]];
  });
  return { captures, signals, maxima };
}

function variableReader(reader, config) {
  let identifiers;
  return async function variables() {
    if (!identifiers) {
      const names = await reader.genes(config.layer, config.symbolColumn || '');
      const index = new Map();
      for (let i = 0; i < names.length; i++) index.set(names[i], index.has(names[i]) ? -1 : i);
      identifiers = { names, index };
    }
    return identifiers;
  }
}

function rankingOptions(reader, config, cells, facets) {
  const cache = new Map();
  async function facet(column) {
    if (!cache.has(column)) cache.set(column, await facets.readMapFacet(column));
    return cache.get(column);
  }
  async function resolveFilter(field) {
    const { labels, codes } = await facet(field.column);
    const code = field.code === -1 ? -1 : labels.indexOf(field.label);
    if (code < 0 && (field.code !== -1 || !codes.includes(-1)))
      throw Error('The selected observation filter is absent at these visits.');
    return { field: { ...field, code }, codes };
  }
  return async function resolve(options) {
    const spec = options.contrastSpec ?? {
      kind: 'visit', field: config.visit, reference: String(config.baseline), comparison: String(config.followup),
      atVisit: null, design: 'paired'
    };
    const { kind, field, reference, comparison, design, atVisit } = spec;
    if (!['visit', 'arm', 'obs'].includes(kind) || !['paired', 'independent'].includes(design) ||
        typeof reference !== 'string' || !reference.trim() || typeof comparison !== 'string' ||
        !comparison.trim() || reference === comparison)
      throw Error('Choose a contrast field, two different observed levels and a participant design.');
    const visits = [String(config.baseline), String(config.followup)];
    let codes;
    if (kind === 'visit') {
      if (field !== config.visit || design !== 'paired' || atVisit != null ||
          !visits.includes(reference) || !visits.includes(comparison))
        throw Error('Choose the two mapped visits for a within-participant visit contrast.');
      if (reference !== visits[0]) codes = Int8Array.from(cells.visitCodes, code => 1 - code);
    } else {
      if (!visits.includes(atVisit)) throw Error('Choose a measured visit for this contrast.');
      if (options.fieldScope?.column === field || options.fieldScope?.and?.column === field)
        throw Error('Clear the observation filter on the field being compared.');
      const byCellType = kind === 'obs' && field === config.population;
      if (kind === 'arm' || byCellType) {
        if (byCellType && (options.analysisScope !== 'overall' || design !== 'paired'))
          throw Error('Compare cell types within participants using the Overall scope.');
        if (kind === 'arm' && (!config.arm || field !== config.arm ||
            (options.arm && options.arm !== 'all') || options.armValue != null))
          throw Error('Use all study arms as the scope for an arm contrast.');
        const values = await reader.readColumn(field);
        codes = Int8Array.from(cells.rows, (row, i) => {
          if (visits[cells.visitCodes[i]] !== atVisit) return -1;
          const label = normalizedLabel(values[row]);
          return label === reference ? 0 : label === comparison ? 1 : -1;
        });
      } else {
        const {labels, codes: source} = await facet(field);
        const ref = labels.indexOf(reference), comp = labels.indexOf(comparison);
        if (ref < 0 || comp < 0) throw Error('The observation column does not contain both selected levels.');
        codes = Int8Array.from(source, (value, i) =>
          visits[cells.visitCodes[i]] !== atVisit ? -1 : value === ref ? 0 : value === comp ? 1 : -1);
      }
    }
    const result = { ...options, contrastCodes: codes, contrastSpec: { kind, field, reference, comparison, design, atVisit } };
    if (options.analysisScope !== 'overall' && options.populationLabel != null) {
      const population = cells.populations.find(item => item.label === options.populationLabel);
      if (!population) throw Error('The selected cell type is absent from this population mapping and visit pair.');
      result.population = population.id;
    }
    if (options.armValue != null) {
      const arm = cells.arms.slice(1).find(item => item.label === options.armValue);
      if (!arm) throw Error('The selected arm is absent from these visits.');
      result.arm = arm.id;
    }
    if (options.fieldScope) {
      const first = await resolveFilter(options.fieldScope);
      result.fieldCodes = first.codes;
      result.fieldScope = first.field;
      if (options.fieldScope.and) {
        const second = await resolveFilter(options.fieldScope.and);
        result.fieldScope.and = second.field;
        result.secondFieldCodes = second.codes;
      }
    }
    return result;
  };
}

// Reapply the recorded design to the source observations and score every cell in the fit.
function describeProjection(reader, config, map) {
  const source = reader.schema.coordinateSources?.find(s => s.key === config.embedding);
  const measuredAxes = source && !source.recognized;
  const label = measuredAxes ? source.key : embeddingName(config.embedding);
  map.axisLabels = !config.embedding ? [...config.axisGenes] : measuredAxes
    ? source.axes || [source.key + ' column 1', source.key + ' column 2'] : [label + ' 1', label + ' 2'];
  if (!config.embedding) map.coordinateUnit = normalizationUnits[config.normalization];
  else if (source?.unit || measuredAxes) map.coordinateUnit = source.unit || 'stored values';
  return {label, measuredAxes};
}

export async function createContrastMap(reader, run, pathway, report) {
  const config = {...run.mapping, genes: [], pathways: [], customPathways: [pathway]};
  const fields = validateMapping(reader.schema, config);
  const observations = await reader.readCells({columns: fields, embedding: config.embedding || null});
  const source = selectCells(reader.schema, config, observations);
  const resolve = rankingOptions(reader, config, source, observationFacets(reader, source, config));
  const options = await resolve(run);
  const cohort = selectParticipants(source, options);
  const expected = run.contrast;
  if (cohort.cells !== expected.cells || cohort.participants !== expected.participants ||
      cohort.visitCells.pre !== expected.visitCells?.pre || cohort.visitCells.post !== expected.visitCells?.post)
    throw Error('The source observations do not reproduce the cell and participant counts saved for this contrast.');

  const indices = cohort.mappedRows;
  const cells = {
    rows: cohort.rows, populations: source.populations, popCodes: indices.map(i => source.popCodes[i]),
    people: Array.from(indices, i => source.people[i]),
    arms: [{id: 'all', label: 'Analyzed cells'}], armCodes: new Uint32Array(indices.length), scopeIndices: [[0]],
    visitCodes: Uint8Array.from(indices, i => options.contrastCodes?.[i] ?? source.visitCodes[i]),
    coordinates: new Float64Array(indices.length * 2)
  };
  for (let j = 0; j < indices.length; j++) {
    cells.coordinates[j * 2] = source.coordinates[indices[j] * 2];
    cells.coordinates[j * 2 + 1] = source.coordinates[indices[j] * 2 + 1];
  }
  const warnings = [];
  const panel = await panelFor(variableReader(reader, config), config, warnings);
  if (!panel.features.length) throw Error(warnings.join(' ') || 'No pathway members could be measured.');
  const {captures, signals, maxima} = await readPanel(reader, config, cells, panel, report);
  const {map, points} = encodePoints(config, cells, panel, captures, signals, maxima);
  const {groups} = summarizeGroups(cells, panel, captures, true);
  const {label: embeddingLabel} = describeProjection(reader, config, map);
  const levels = [options.contrastSpec.reference, options.contrastSpec.comparison];
  return {study: {map, groups, populations: cells.populations, arms: cells.arms, features: panel.features,
    visits: levels.map((label, i) => ({id: visits[i], label}))}, points, scores: signals, embeddingLabel, axisLabels: map.axisLabels};
}

export async function createPairedRankingSession(reader, config) {
  const fields = validateMapping(reader.schema, config);
  const data = await reader.readCells({columns: fields, embedding: null});
  const cells = selectCells(reader.schema, config, data, false);
  const variables = variableReader(reader, config);
  const unit = normalizationUnits[config.normalization];
  const resolve = rankingOptions(reader, config, cells, observationFacets(reader, cells, config));
  return {async pairedRanking(options, report = () => {}) {
    return pairedGeneRanking(reader, config, cells, variables, unit, await resolve(options), report);
  }};
}

export async function createAtlasSession(reader, config, onProgress = () => {}) {
  const fields = validateMapping(reader.schema, config);
  onProgress('Reading observation annotations and coordinates…');
  const cellData = await reader.readCells({ columns: fields, embedding: config.embedding || null });
  const cells = selectCells(reader.schema, config, cellData);
  let moments, artifacts;
  const variables = variableReader(reader, config);
  const warnings = [];
  const panel = await panelFor(variables, config, warnings);
  const { captures, signals, maxima } = await readPanel(reader, config, cells, panel, onProgress);
  const n = cells.rows.length;
  onProgress('Preparing cell coordinates and visit comparisons…');
  const { map, points } = encodePoints(config, cells, panel, captures, signals, maxima);
  const { groups, paired } = summarizeGroups(cells, panel, captures);
  const {label, measuredAxes} = describeProjection(reader, config, map);
  const unit = normalizationUnits[config.normalization];
  const study = {
    title: String(config.title || defaultStudyTitle(reader.schema.name)).replace(/\.h5ad$/i, ''),
    uploaded: true,
    overview: {
      ...reader.studyMetadata?.(),
      fileName: reader.schema.name,
      fileCells: reader.schema.nObs,
      fileFeatures: reader.schema.nVars ?? null,
      selectedMatrixFeatures: reader.schema.layers.find(layer => layer.id === config.layer)?.shape[1] ?? null
    },
    cells: n,
    sourceRows: reader.schema.nObs,
    participants: cells.people ? cells.participantIds.size : null,
    samples: null,
    embeddingLabel: label,
    embedding: measuredAxes
      ? 'The map displays ' + map.axisLabels.join(' and ') + ' from obsm/' + config.embedding + ' (' + map.coordinateUnit + ').'
      : config.embedding
      ? 'The map uses the first two coordinates of ' + config.embedding + ' stored in the H5AD.'
      : 'The map shows measured ' +
        config.axisGenes[0] +
        ' and ' +
        config.axisGenes[1] +
        ' expression in ' +
        unit +
        '.',
    expression: !config.layer
      ? 'No expression matrix was selected.'
      : config.normalization === 'counts'
        ? 'Each cell was normalized to 10,000 counts using all features in the selected matrix, followed by log1p transformation.'
        : 'The atlas uses the values stored in the selected matrix in units of ' + unit + '.',
    annotation:
      'Population labels come from ' +
      config.population +
      '. All cells at the two selected visits contribute to pooled fractions.',
    pathway:
      'Each cell’s pathway score is the arithmetic mean across its uniquely matched gene-set members, including zero expression.',
    mapping: {
      population: config.population,
      visit: config.visit,
      baseline: String(config.baseline),
      followup: String(config.followup),
      arm: config.arm || null,
      participant: config.participant || null,
      embedding: config.embedding || null,
      axisGenes: config.embedding ? null : [...config.axisGenes],
      layer: config.layer || null,
      symbolColumn: config.symbolColumn || null,
      normalization: config.normalization || null
    },
    pairedParticipants: cells.people ? paired[0] : null,
    unpairedParticipants: cells.people ? cells.participantIds.size - paired[0] : null,
    audit: cells.audit,
    warnings,
    histogramBins: binsPerFeature
  };
  async function rankGenes(report = () => {}, options = {}) {
    const metric = options.metric ?? config.rankMetric ?? 'variance';
    const includeArtifacts = options.includeArtifacts ?? config.includeArtifacts ?? true;
    const { names } = await variables();
    if (!moments) {
      let previous = -1;
      moments = await reader.geneMoments({
        layer: config.layer, rows: cells.rows, scale: config.normalization === 'counts' ? 'counts' : 'stored',
        onProgress(done, total) {
          const percent = Math.floor(100 * done / total);
          if (percent !== previous) {
            report('Ranking genes across ' + n.toLocaleString() + ' cells · ' + percent + '%');
            previous = percent;
          }
        }
      });
    }
    if (!includeArtifacts && artifacts === undefined) artifacts = reader.artifactMask(config.layer);
    return rankedCatalog(names, moments, artifacts, { metric, includeArtifacts, n, unit });
  }
  async function scopedMembers({members, population, codes, code, split = false, arm: selectedArm, filter}) {
    const pop = cells.populations.findIndex(p => p.id === population);
    const armIndex = split ? cells.arms.findIndex(a => a.id === selectedArm) : 0;
    if ((pop < 0 && population !== ALL_CELL_TYPES) || codes?.length !== cells.rows.length ||
      (split ? armIndex < 0 : !Number.isInteger(code)) ||
      (filter && (filter.codes?.length !== cells.rows.length || !Number.isInteger(filter.code))))
      throw Error('This grouping no longer matches the observations in the open study.');
    const {index} = await variables();
    const indices = members.map(gene => index.get(gene));
    if (!indices.length || indices.some(column => !Number.isInteger(column) || column < 0))
      throw Error('The pathway members do not match the selected expression matrix.');
    const selected = [];
    const groups = new Map();
    function addGroup(key) {
      if (!groups.has(key)) groups.set(key, visits.map(() => ({cells: 0, sums: null})));
    }
    if (!split) cells.arms.forEach((_, i) => addGroup(i));
    for (let i = 0; i < cells.rows.length; i++) {
      if ((armIndex && armIndex !== cells.armCodes[i]) || (filter && filter.codes[i] !== filter.code)) continue;
      if (split) addGroup(codes[i]);
      if ((population === ALL_CELL_TYPES || cells.popCodes[i] === pop) && (split || codes[i] === code)) selected.push(i);
    }
    if (selected.length) {
      const totals = moments?.totals;
      let rowsRead = 0;
      await reader.readExpression({
        layer: config.layer,
        rows: Uint32Array.from(selected, i => cells.rows[i]),
        indices,
        libraryTotals: totals && Float64Array.from(selected, i => totals[i]),
        scale: config.normalization === 'counts' ? 'counts' : 'stored',
        onBlock({offset, rowCount, values}) {
          if (offset !== rowsRead || values.length !== rowCount * indices.length)
            throw Error('The expression block does not match the selected observations.');
          for (let r = 0; r < rowCount; r++) {
            const i = selected[offset + r];
            const arm = cells.armCodes[i], visit = cells.visitCodes[i];
            const buckets = split ? [codes[i]] : cells.scopeIndices[arm];
            for (const scope of buckets) {
              const group = groups.get(scope)[visit];
              if (!group.sums) group.sums = new Float64Array(indices.length);
              group.cells++;
              for (let j = 0; j < indices.length; j++) {
                const value = values[r * indices.length + j];
                if (!Number.isFinite(value) || value < 0) throw Error('Choose a nonnegative expression matrix.');
                group.sums[j] += value;
              }
            }
          }
          rowsRead += rowCount;
        }
      });
      if (rowsRead !== selected.length) throw Error('The selected expression rows are incomplete.');
    }
    return [...groups].flatMap(([key, pair]) => pair.map((group, visit) => ({
      ...(split ? {code: key} : {arm: cells.arms[key].id}), visit: visits[visit], cells: group.cells,
      memberMeans: group.cells ? group.sums.map(sum => sum / group.cells) : null
    })));
  }
  async function measure(request, report = () => {}) {
    if (!['gene', 'pathway'].includes(request.kind)) throw Error('Choose a gene or a pathway.');
    const isGene = request.kind === 'gene';
    const issues = [];
    const { index } = await variables();
    const selected = {
      ...config, embedding: true, genes: isGene ? [request.label] : [], pathways: [],
      customPathways: isGene ? [] : [request]
    };
    const measured = await panelFor(variables, selected, issues);
    if (!measured.features.length) throw Error(issues.join(' ') || 'No measured members in this pathway.');
    const feature = measured.features[0];
    if (isGene) feature.id = 'gene:' + index.get(feature.label);
    const { captures: strata, signals: data, maxima: peak } =
      await readPanel(reader, config, cells, measured, report, moments?.totals);
    const values = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const arm = cells.armCodes[i], visit = cells.visitCodes[i], pop = cells.popCodes[i];
      const fraction = peak[0] ? data[i] / peak[0] : 0;
      values[i] = fraction > 0 ? Math.max(1, Math.round(255 * fraction)) : 0;
      recordBin(0, fraction, strata[0][visit].populations.get(pop), arm ? strata[arm][visit].populations.get(pop) : null);
    }
    const { groups: result } = summarizeGroups(cells, measured, strata, true);
    return { feature, values, exactValues: data, warnings: issues, groups: result.map(({arm, visit, population, signals}) =>
      ({ arm, visit, population, signal: signals[feature.id] })) };
  }
  const facets = observationFacets(reader, cells, config);
  const resolveRanking = rankingOptions(reader, config, cells, facets);
  return {
    rankGenes, measure, scopedMembers,
    async readMapSignal(feature) {
      const index = panel.features.findIndex(f => f.id === feature.id);
      if (index < 0) return (await measure(feature)).exactValues;
      return Float64Array.from({length: n}, (_, row) => signals[row * panel.features.length + index]);
    },
    ...facets,
    pairedRanking: async (options, report = () => {}) =>
      pairedGeneRanking(reader, config, cells, variables, unit, await resolveRanking(options), report, moments?.totals),
    study: {
      study,
      arms: cells.arms,
      visits: [
        { id: 'pre', label: String(config.baseline) },
        { id: 'post', label: String(config.followup) }
      ],
      populations: cells.populations,
      features: panel.features,
      groups,
      map
    },
    points
  };
}

export async function buildAtlas(reader, config, onProgress) {
  const { study, points } = await createAtlasSession(reader, config, onProgress);
  return { study, points };
}
