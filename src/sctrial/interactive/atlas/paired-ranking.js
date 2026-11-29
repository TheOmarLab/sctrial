// Equal participant weights. Each complete participant contributes the difference
// between two within-population, within-visit means in the chosen matrix units.
function selectPairs(cells, population, arm, fieldCodes, code) {
  if (!cells.people) throw Error('Map a participant identifier to run paired enrichment.');
  const pop = cells.populations.findIndex((p) => p.id === population);
  const armIndex = cells.arms.findIndex((a) => a.id === arm);
  if (pop < 0 || armIndex < 0) throw Error('Choose an available cell population and arm.');
  const people = new Map();
  const availableCells = [0, 0],
    availableParticipants = [0, 0];
  let missingParticipantCells = 0;
  const inScope = (i) => cells.popCodes[i] === pop && (!armIndex || cells.armCodes[i] === armIndex) &&
    (!fieldCodes || fieldCodes[i] === code);
  for (let i = 0; i < cells.rows.length; i++) {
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
      'Paired enrichment needs at least two participants with cells of this population at both visits. Found ' +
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
  for (let i = 0; i < cells.rows.length; i++) {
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
  const { population, arm = 'all', includeArtifacts = config.includeArtifacts ?? true } = options;
  if (!config.layer || !unit) throw Error('Select the expression matrix and its measurement scale.');
  const p = selectPairs(cells, population, arm, options.fieldCodes, options.fieldScope?.code);
  const { names, index } = await variables();
  const flags = includeArtifacts ? null : reader.artifactMask(config.layer);
  const k = names.length;
  const expressed = new Uint8Array(k);
  const means = Array.from({ length: 2 * p.participants }, () => new Float64Array(k));
  let previous = -1;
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
        report('Reading expression for complete participant pairs · ' + percent + '%');
        previous = percent;
      }
    }
  });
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
    method:
      'Mean within-participant change in population-specific mean expression, follow-up minus baseline.',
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
