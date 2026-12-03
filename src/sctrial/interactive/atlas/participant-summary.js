// The worksheet receives participant summaries and observed cell histograms.
// Per-cell measurements stay in the H5AD worker.
const sourceIds = new WeakMap();
const expressionUnits = {
  counts: 'log1p(CP10K)', log1p: 'stored log1p expression', log1p_tpm: 'log1p(TPM)',
  tpm: 'TPM', as_is: 'stored expression'
};

export function participantScoreColumns(reader, mapping) {
  const fields = [mapping.participant, mapping.population, mapping.visit, mapping.arm];
  return reader.schema.obsColumns.filter(c => c.kind === 'numeric' && !c.isIndex && !fields.includes(c.name)).map(c => c.name);
}

function scoreFeature(spec) {
  const name = typeof spec === 'string' ? spec : spec.name;
  const typed = /^(gene|module|pathway):\s*(.+)$/i.exec(name);
  const kind = spec.kind || typed?.[1].toLowerCase() || 'score';
  const unit = {gene: 'Recorded expression', module: 'Module score', pathway: 'Pathway score', score: 'Recorded score'}[kind];
  if (!unit) throw Error('Choose a supported observation score type.');
  return { id: JSON.stringify(['obs', name]), label: typed?.[2] || name, kind, unit, inputName: name, inputSource: 'obs' };
}

function distinctLabel(base, existing) {
  while (existing.has(base)) base += ' (pooled)';
  return base;
}

function observationIndex(reader, mapping) {
  if (!mapping.participant) throw Error('Map a participant identifier for this analysis.');
  const column = name => name ? reader.readColumn(name) : null;
  const person = column(mapping.participant), visit = column(mapping.visit);
  const arm = column(mapping.arm), type = column(mapping.population);
  const people = new Map(), visits = new Set(), types = new Set(), participants = [];
  const missingType = distinctLabel('Missing population label', new Set(type || []));
  const pooled = distinctLabel('All cells', new Set(type || []));
  const rows = [], populationIds = [], pooledIds = [], distributionIds = [];
  const observations = [], distributions = [], strata = new Map(), byGroup = new Map();
  function stratum(id, armLabel, time, population) {
    const key = JSON.stringify([id, time, population]);
    if (!strata.has(key)) {
      strata.set(key, observations.length);
      observations.push({ id, arm: armLabel, visit: time, population, cells: 0, scores: {} });
    }
    return strata.get(key);
  }
  let excludedCells = 0;
  for (let i = 0; i < reader.schema.nObs; i++) {
    const id = person[i], time = visit ? visit[i] : 'Visit not mapped', armLabel = arm ? arm[i] : 'All participants';
    if (![id, time, armLabel].every(v => v != null && String(v).trim())) { excludedCells++; continue; }
    const population = type ? type[i] || missingType : pooled;
    if (people.has(id) && people.get(id) !== armLabel)
      throw Error('A participant belongs to multiple study arms. Map a fixed participant group for this worksheet.');
    if (!people.has(id)) participants.push({id, arm: armLabel});
    people.set(id, armLabel);
    if (type) types.add(population);
    visits.add(time);
    const group = JSON.stringify([armLabel, time, population]);
    if (!byGroup.has(group)) {
      byGroup.set(group, distributions.length);
      distributions.push({arm: armLabel, visit: time, population, bins: {}, zeros: {}});
    }
    const pooledId = stratum(id, armLabel, time, pooled);
    const populationId = stratum(id, armLabel, time, population);
    if (populationId !== pooledId) observations[pooledId].cells++;
    observations[populationId].cells++;
    rows.push(i);
    pooledIds.push(pooledId);
    populationIds.push(populationId);
    distributionIds.push(byGroup.get(group));
  }
  if (!rows.length) throw Error('No cells have measured participant, visit and group labels.');
  const visitColumn = reader.schema.obsColumns.find(column => column.name === mapping.visit);
  const ordered = visitColumn?.ordered && Array.isArray(visitColumn.levels);
  const visitList = ordered ? visitColumn.levels.filter(v => visits.has(v)) : [...visits];
  return { rows: Uint32Array.from(rows), observations, pooledIds, populationIds, distributionIds, distributions,
    participants, visits: visitList, orderedVisits: Boolean(ordered), populations: [pooled, ...types], pooled, excludedCells };
}

function recordFeature(index, feature, values, domains) {
  const sums = new Float64Array(index.observations.length);
  const counts = new Uint32Array(sums.length);
  let low = Infinity, high = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (Number.isNaN(v)) continue;
    if (!Number.isFinite(v)) throw Error(feature.label + ' contains infinite measurements.');
    low = Math.min(v, low);
    high = Math.max(v, high);
    const p = index.populationIds[i], all = index.pooledIds[i];
    sums[p] += v;
    counts[p]++;
    if (p !== all) {
      sums[all] += v;
      counts[all]++;
    }
  }
  index.observations.forEach((row, i) => { row.scores[feature.id] = counts[i] ? sums[i] / counts[i] : null; });
  if (low === Infinity) return;
  domains[feature.id] = [low, high];
  const edges = Array.from({length: 63}, (_, i) => low * (1 - (i + 1) / 64) + high * ((i + 1) / 64));
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    let left = 0, right = low === high ? 0 : edges.length;
    while (left < right) {
      const middle = (left + right) >>> 1;
      if (v < edges[middle]) right = middle;
      else left = middle + 1;
    }
    const group = index.distributions[index.distributionIds[i]];
    if (!group.bins[feature.id]) {
      group.bins[feature.id] = Array(64).fill(0);
      group.zeros[feature.id] = 0;
    }
    group.bins[feature.id][left]++;
    if (v === 0) group.zeros[feature.id]++;
  }
}

export async function participantSummary(reader, meta, {features: selected = [], scoreColumns = [], includeCaptureOutcome = false}, report = () => {}) {
  const config = meta.mapping;
  const index = observationIndex(reader, config);
  const features = [], domains = {}, allowedScores = new Set(participantScoreColumns(reader, config));
  const scores = new Map(scoreColumns.map(spec => { const feature = scoreFeature(spec); return [feature.inputName, feature]; }));
  for (const [column, feature] of scores) {
    if (!allowedScores.has(column)) throw Error('Choose an available numeric observation score.');
    report('Reading ' + column);
    const raw = reader.readScoreColumn(column);
    recordFeature(index, feature, Float64Array.from(index.rows, r => raw[r]), domains);
    features.push(feature);
  }
  const selectedFeatures = new Map(selected.map(f => [JSON.stringify([f.kind, f.id || f.label]), f]));
  const identifiers = selectedFeatures.size ? await reader.genes(config.layer, config.symbolColumn || '') : [];
  const geneIndex = new Map();
  identifiers.forEach((gene, i) => geneIndex.set(gene, geneIndex.has(gene) ? -1 : i));
  const unit = expressionUnits[config.normalization];
  for (const [key, input] of selectedFeatures) {
    if (!['gene','pathway'].includes(input.kind) || !unit) throw Error('Choose measured genes or gene sets and an expression scale.');
    const isGene = input.kind === 'gene';
    const members = isGene ? [input.label] : [...new Set(input.members)];
    const indices = members.map(gene => geneIndex.get(gene)).filter(i => i >= 0);
    if (!indices.length) throw Error(input.label + ' has no uniquely measured genes in this matrix.');
    const feature = { id: key, atlasId: input.id, kind: input.kind, label: input.label, inputName: input.label, inputSource: config.layer,
      unit: isGene ? unit : 'Mean member ' + unit,
      description: isGene ? 'Mean measured expression across captured cells.' : 'Mean across uniquely measured member genes and captured cells.' };
    const values = new Float64Array(index.rows.length);
    let seen = 0;
    await reader.readExpression({ layer: config.layer, scale: config.normalization === 'counts' ? 'counts' : 'stored',
      rows: index.rows, indices, onBlock(block) {
        if (seen !== block.offset) throw Error('The expression rows are incomplete.');
        for (let r = 0; r < block.rowCount; r++) {
          let sum = 0;
          for (let g = 0; g < indices.length; g++) sum += block.values[r * indices.length + g];
          values[seen + r] = sum / indices.length;
        }
        seen += block.rowCount;
      }, onProgress(done, total) {report('Reading ' + input.label + ' · ' + done + ' / ' + total + ' cells');}
    });
    if (seen !== values.length) throw Error('The expression rows are incomplete.');
    recordFeature(index, feature, values, domains);
    features.push(feature);
  }
  const includeCapture = includeCaptureOutcome || !features.length;
  if (includeCapture && !config.population) {
    const feature = {id: 'captured-cells', label: 'Captured cells', kind: 'score', unit: 'Cells',
      inputSource: 'counts of captured cells', description: 'Number of captured cells in the participant and collection.'};
    for (const row of index.observations) row.scores[feature.id] = row.cells;
    features.push(feature);
  }
  if (includeCapture && config.population) {
    const feature = {id: 'cell-fraction', label: 'Cell fraction', kind: 'score', unit: 'Percentage of captured cells',
      inputSource: 'counts of captured cells', description: 'Captured cells in this population divided by all captured cells in the participant and visit.'};
    const byPersonVisit = new Map();
    for (const row of index.observations) {
      const key = JSON.stringify([row.id, row.visit]);
      if (!byPersonVisit.has(key)) byPersonVisit.set(key, new Map());
      byPersonVisit.get(key).set(row.population, row);
    }
    for (const byType of byPersonVisit.values()) {
      const pooled = byType.get(index.pooled);
      for (const population of index.populations) {
        const row = byType.get(population) || { ...pooled, population, cells: 0,
          scores: Object.fromEntries(features.map(f => [f.id, null])) };
        if (!byType.has(population)) index.observations.push(row);
        row.totalCells = pooled.cells;
        row.observationStatus = row.cells ? 'observed' : 'zero_population_cells';
        row.scores[feature.id] = 100 * row.cells / row.totalCells;
      }
    }
    features.push(feature);
  }
  if (!sourceIds.has(reader)) sourceIds.set(reader, crypto.randomUUID?.() || String(Date.now()));
  return {studyId: sourceIds.get(reader), source: 'h5ad', title: meta.title || reader.schema.name,
    version: 'atlas', unit: 'Recorded score', mapping: {...config, scores: [...scores.keys()],
      genes: selected.filter(f => f.kind === 'gene').map(f => f.label)},
    features, populations: index.populations, participants: index.participants, observations: index.observations,
    visits: index.visits, orderedVisits:index.orderedVisits, excludedCells: index.excludedCells,
    cellDistributions:{features: domains, groups: index.distributions}, results:{}};
}
