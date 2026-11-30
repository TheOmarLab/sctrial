// Build each cell type's list of original atlas row positions once per study design.
const populationIndex = new WeakMap();
function rowsForPopulation(cells, pop) {
  let byPopulation = populationIndex.get(cells);
  if (!byPopulation) {
    const counts = new Uint32Array(cells.populations.length);
    for (const code of cells.popCodes) counts[code]++;
    byPopulation = Array.from(counts, n => new Uint32Array(n));
    counts.fill(0);
    for (let i = 0; i < cells.popCodes.length; i++) {
      const code = cells.popCodes[i];
      byPopulation[code][counts[code]++] = i;
    }
    populationIndex.set(cells, byPopulation);
  }
  return byPopulation[pop];
}

export function selectParticipants(cells, options) {
  const {analysisScope, population, arm, fieldCodes, fieldScope} = options;
  const overall = analysisScope === 'overall';
  const independent = options.contrastSpec?.design === 'independent';
  if (!cells.people) throw Error('Map a participant identifier to run gene set enrichment.');
  const pop = cells.populations.findIndex((p) => p.id === population);
  const armIndex = cells.arms.findIndex((a) => a.id === arm);
  if ((!overall && pop < 0) || armIndex < 0) throw Error('Choose an available cell population and arm.');
  const indices = overall ? null : rowsForPopulation(cells, pop);
  const length = indices?.length ?? cells.rows.length;
  const people = new Map();
  const availableCells = [0, 0],
    availableParticipants = [0, 0];
  let missingParticipantCells = 0;
  const inScope = i => (!armIndex || cells.armCodes[i] === armIndex) &&
    (!fieldCodes || fieldCodes[i] === fieldScope.code) &&
    (!options.secondFieldCodes || options.secondFieldCodes[i] === fieldScope.and.code);
  for (let j = 0; j < length; j++) {
    const i = indices ? indices[j] : j;
    if (!inScope(i)) continue;
    const v = options.contrastCodes?.[i] ?? cells.visitCodes[i],
      id = cells.people[i];
    if (v < 0) continue;
    availableCells[v]++;
    if (id == null) {
      missingParticipantCells++;
      continue;
    }
    if (!people.has(id)) people.set(id, { count: [0, 0], index: -1 });
    const entry = people.get(id);
    if (entry.count[v]++ === 0) availableParticipants[v]++;
  }
  const visitCells = [0, 0];
  let participants = 0;
  const participantCounts = { reference: 0, comparison: 0 };
  if (independent) {
    // Cell-type dropout must not turn a repeated-measure field into a participant assignment.
    const masks = new Map();
    for (let i = 0; i < cells.rows.length; i++) {
      const person = cells.people[i], level = options.contrastCodes[i];
      if (level < 0 || !people.has(person) || !inScope(i)) continue;
      const mask = (masks.get(person) || 0) | (1 << level);
      if (mask === 3)
        throw Error('Both levels contain cells from the same participant. Choose a within-participant comparison or disjoint groups.');
      masks.set(person, mask);
    }
    const [reference, comparison] = availableParticipants;
    if (reference < 2 || comparison < 2)
      throw Error('A between-participant contrast requires at least two participants per level. Found ' +
        reference + ' in the reference and ' + comparison + ' in the comparison.');
    participantCounts.reference = reference;
    participantCounts.comparison = comparison;
    // Reference participants occupy the first block, comparison participants the second.
    const next = [0, reference];
    for (const entry of people.values()) {
      const level = Number(entry.count[1] > 0);
      entry.index = next[level]++;
      visitCells[level] += entry.count[level];
    }
    participants = reference + comparison;
  } else {
    for (const entry of people.values()) {
      if (entry.count[0] && entry.count[1]) {
        entry.index = participants++;
        visitCells[0] += entry.count[0];
        visitCells[1] += entry.count[1];
      }
    }
    if (participants < 2)
      throw Error('Paired enrichment needs at least two participants with cells ' +
        (overall ? '' : 'of this population ') +
        (options.contrastSpec?.kind === 'obs' || options.contrastSpec?.kind === 'arm'
          ? 'at both selected levels. Found ' : 'at both visits. Found ') + participants + '.');
    participantCounts.reference = participantCounts.comparison = participants;
  }
  const n = visitCells[0] + visitCells[1];
  const rows = new Uint32Array(n),
    groups = new Uint32Array(n),
    ordinal = new Uint32Array(n);
  const counts = new Uint32Array(independent ? participants : 2 * participants);
  const mappedRows = new Uint32Array(n);
  let row = 0;
  for (let j = 0; j < length; j++) {
    const i = indices ? indices[j] : j;
    if (!inScope(i)) continue;
    const entry = people.get(cells.people[i]);
    if (!entry || entry.index < 0) continue;
    const level = options.contrastCodes?.[i] ?? cells.visitCodes[i];
    if (level < 0) continue;
    const group = independent ? entry.index : 2 * entry.index + level;
    rows[row] = cells.rows[i];
    mappedRows[row] = i;
    groups[row] = group;
    ordinal[row] = ++counts[group];
    row++;
  }
  const byVisit = (counts) => ({ pre: counts[0], post: counts[1] });
  return {
    rows,
    mappedRows,
    groups,
    ordinal,
    participants,
    participantCounts,
    cells: n,
    visitCells: byVisit(visitCells),
    availableCells: byVisit(availableCells),
    availableParticipants: byVisit(availableParticipants),
    missingParticipantCells
  };
}

export async function pairedGeneRanking(reader, config, cells, variables, unit, options, report, totals) {
  const { analysisScope = 'cellType', arm = 'all', includeArtifacts = config.includeArtifacts ?? true } = options;
  if (!['overall', 'cellType'].includes(analysisScope)) throw Error('Choose overall or cell-type enrichment.');
  const population = analysisScope === 'overall' ? null : options.population;
  if (!config.layer || !unit) throw Error('Select the expression matrix and its measurement scale.');
  const p = selectParticipants(cells, {...options, analysisScope, population, arm});
  const independent = options.contrastSpec?.design === 'independent';
  const groupCount = p.participants * (independent ? 1 : 2);
  const reading = independent ? 'Reading expression for independent participants' : 'Reading expression for complete participant pairs';
  const { names, index } = await variables();
  const flags = includeArtifacts ? null : reader.artifactMask(config.layer);
  const k = names.length;
  const expressed = new Uint8Array(k);
  const means = Array.from({ length: groupCount }, () => new Float64Array(k));
  let previous = 0;
  const entries = p.rows.length * k;
  if (entries) report(reading + ' · 0 / ' + entries + ' matrix entries');
  await reader.readAllGenes({
    layer: config.layer,
    scale: config.normalization === 'counts' ? 'counts' : 'stored',
    rows: p.rows,
    libraryTotals: totals ? Float64Array.from(p.mappedRows, (i) => totals[i]) : null,
    onBlock({ offset, rowCount, first, columns, values }) {
      for (let r = 0; r < rowCount; r++) {
        const i = offset + r;
        const mean = means[p.groups[i]],
          ordinal = p.ordinal[i];
        for (let j = 0; j < columns; j++) {
          const v = values[r * columns + j],
            gene = first + j;
          if (!Number.isFinite(v) || v < 0)
            throw Error('Gene set enrichment requires finite nonnegative expression.');
          if (v !== 0) expressed[gene] = 1;
          // Online participant-visit means include every zero. A constant
          // expression value stays exactly constant for unequal cell counts.
          mean[gene] += (v - mean[gene]) / ordinal;
        }
      }
    },
    onProgress(done, total) {
      const percent = Math.floor((100 * done) / total);
      if (percent !== previous) {
        report(reading + ' · ' + done + ' / ' + total + ' matrix entries');
        previous = percent;
      }
    }
  });
  report(independent ? 'Ranking genes by the difference between participant groups…' : 'Ranking genes by paired expression change…');
  const genes = [],
    excluded = { missingOrAmbiguous: 0, unexpressed: 0, artifacts: 0 };
  for (let g = 0; g < k; g++) {
    const name = names[g];
    if (!name?.trim() || index.get(name) < 0) {
      excluded.missingOrAmbiguous++;
      continue;
    }
    if (flags?.[g]) {
      excluded.artifacts++;
      continue;
    }
    if (!expressed[g]) {
      excluded.unexpressed++;
      continue;
    }
    let effect;
    if (independent) {
      let referenceMean = 0, comparisonMean = 0;
      const boundary = p.participantCounts.reference;
      for (let i = 0; i < boundary; i++) referenceMean += (means[i][g] - referenceMean) / (i + 1);
      for (let i = boundary; i < p.participants; i++)
        comparisonMean += (means[i][g] - comparisonMean) / (i - boundary + 1);
      effect = comparisonMean - referenceMean;
    } else {
      let sum = 0;
      for (let pair = 0; pair < p.participants; pair++) {
        const delta = means[2 * pair + 1][g] - means[2 * pair][g];
        sum += delta;
        means[2 * pair + 1][g] = delta;
      }
      effect = sum / p.participants;
    }
    const score = Number(effect.toPrecision(10));
    if (!Number.isFinite(score))
      throw Error('The participant contrasts exceed the supported numeric range.');
    genes.push({ gene: name, label: name, index: g, score });
  }
  if (!genes.length)
    throw Error('No uniquely identified genes have measured expression in the eligible participants.');
  genes.sort((a, b) => b.score - a.score || (a.gene < b.gene ? -1 : a.gene > b.gene ? 1 : 0));
  let ties = 0;
  for (let i = 1; i < genes.length; i++) if (genes[i].score === genes[i - 1].score) ties++;
  const participantValues = new Float64Array(p.participants * genes.length);
  for (let person = 0; person < p.participants; person++) {
    const values = means[independent ? person : 2 * person + 1];
    for (let j = 0; j < genes.length; j++) participantValues[person * genes.length + j] = values[genes[j].index];
  }
  const method = independent
    ? 'Difference in group means of participant-specific mean expression, comparison minus reference. Each participant has equal weight within their group.'
    : (analysisScope === 'overall'
        ? 'Mean within-participant change in expression pooled across captured cell types within each level, comparison minus reference.'
        : 'Mean within-participant change in population-specific mean expression, comparison minus reference.');
  return {
    genes,
    ...(independent ? { participantMeans: participantValues } : { deltas: participantValues }),
    ...(options.contrastSpec ? { contrastSpec: options.contrastSpec } : {}),
    participantCounts: p.participantCounts,
    analysisScope,
    method,
    unit,
    participants: p.participants,
    cells: p.cells,
    visitCells: p.visitCells,
    availableCells: p.availableCells,
    availableParticipants: p.availableParticipants,
    missingParticipantCells: p.missingParticipantCells,
    population,
    arm,
    sourceGenes: k,
    excluded,
    includeArtifacts,
    ties
  };
}
