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

function selectPairs(cells, options) {
  const {analysisScope, population, arm, fieldCodes, fieldScope} = options;
  const overall = analysisScope === 'overall';
  if (!cells.people) throw Error('Map a participant identifier to run paired enrichment.');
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
    const v = cells.visitCodes[i],
      id = cells.people[i];
    availableCells[v]++;
    if (id == null) {
      missingParticipantCells++;
      continue;
    }
    if (!people.has(id)) people.set(id, { count: [0, 0], index: -1 });
    const entry = people.get(id);
    if (entry.count[v]++ === 0) availableParticipants[v]++;
  }
  let participants = 0;
  const visitCells = [0, 0];
  for (const entry of people.values()) {
    if (entry.count[0] && entry.count[1]) {
      entry.index = participants++;
      visitCells[0] += entry.count[0];
      visitCells[1] += entry.count[1];
    }
  }
  if (participants < 2)
    throw Error(
      'Paired enrichment needs at least two participants with cells ' +
        (overall ? '' : 'of this population ') + 'at both visits. Found ' +
        participants +
        '.'
    );
  const n = visitCells[0] + visitCells[1];
  const rows = new Uint32Array(n),
    groups = new Uint32Array(n),
    ordinal = new Uint32Array(n);
  const counts = new Uint32Array(2 * participants);
  const mappedRows = new Uint32Array(n);
  let row = 0;
  for (let j = 0; j < length; j++) {
    const i = indices ? indices[j] : j;
    if (!inScope(i)) continue;
    const entry = people.get(cells.people[i]);
    if (!entry || entry.index < 0) continue;
    const group = 2 * entry.index + cells.visitCodes[i];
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
  const p = selectPairs(cells, {...options, analysisScope, population, arm});
  const { names, index } = await variables();
  const flags = includeArtifacts ? null : reader.artifactMask(config.layer);
  const k = names.length;
  const expressed = new Uint8Array(k);
  const means = Array.from({ length: 2 * p.participants }, () => new Float64Array(k));
  let previous = 0;
  const entries = p.rows.length * k;
  if (entries) report('Reading expression for complete participant pairs · 0 / ' + entries + ' matrix entries');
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
            throw Error('Paired enrichment requires finite nonnegative expression.');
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
        report('Reading expression for complete participant pairs · ' + done + ' / ' + total + ' matrix entries');
        previous = percent;
      }
    }
  });
  report('Ranking genes by paired expression change…');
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
    let sum = 0;
    for (let pair = 0; pair < p.participants; pair++) {
      const delta = means[2 * pair + 1][g] - means[2 * pair][g];
      sum += delta;
      means[2 * pair + 1][g] = delta;
    }
    const score = Number((sum / p.participants).toPrecision(10));
    if (!Number.isFinite(score))
      throw Error('The participant contrasts exceed the supported numeric range.');
    genes.push({ gene: name, label: name, index: g, score });
  }
  if (!genes.length)
    throw Error('No uniquely identified genes have measured expression in these complete pairs.');
  genes.sort((a, b) => b.score - a.score || (a.gene < b.gene ? -1 : a.gene > b.gene ? 1 : 0));
  let ties = 0;
  for (let i = 1; i < genes.length; i++) if (genes[i].score === genes[i - 1].score) ties++;
  const deltas = new Float64Array(p.participants * genes.length);
  for (let pair = 0; pair < p.participants; pair++) {
    const contrasts = means[2 * pair + 1];
    for (let j = 0; j < genes.length; j++) deltas[pair * genes.length + j] = contrasts[genes[j].index];
  }
  return {
    genes,
    deltas,
    analysisScope,
    method: analysisScope === 'overall'
      ? 'Mean within-participant change in expression pooled across captured cell types within each visit, follow-up minus baseline.'
      : 'Mean within-participant change in population-specific mean expression, follow-up minus baseline.',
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
