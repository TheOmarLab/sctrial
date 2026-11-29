// Within each participant, a visit-label swap changes the sign of every gene's paired difference.
import { weightedES, finishGsea, stageCounter } from './preranked-gsea.js';

function geneSetIndex(genes, sets, minSize, maxSize, weight, onProgress) {
  const index = new Map(genes.map((g, i) => [g.gene, i]));
  const eligible = [];
  const audit = { supplied: sets.length, belowMinSize: 0, aboveMaxSize: 0, fullUniverse: 0, zeroWeight: 0 };
  const weights = Float64Array.from(genes, (g) => Math.abs(g.score) ** weight);
  const reportSets = stageCounter(onProgress, 'Matching gene sets', 'sets', sets.length);
  for (let i = 0; i < sets.length; i++) {
    reportSets(i);
    const set = sets[i];
    const members = new Set(set.members);
    const positions = Int32Array.from(
      [...members].filter((g) => index.has(g)).map((g) => index.get(g))
    ).sort();
    if (positions.length < minSize) {
      audit.belowMinSize++;
      continue;
    }
    if (positions.length > maxSize) {
      audit.aboveMaxSize++;
      continue;
    }
    if (positions.length === genes.length) {
      audit.fullUniverse++;
      continue;
    }
    const obs = weightedES(positions, weights, true);
    if (!Number.isFinite(obs.es)) {
      audit.zeroWeight++;
      continue;
    }
    const row = {
      id: set.id,
      label: set.label,
      source: set.source,
      matchedSize: positions.length,
      sourceSize: members.size,
      es: obs.es,
      peakRank: obs.peakIndex + 1,
      leadingEdge: Array.from(positions.subarray(obs.leadingStart, obs.leadingEnd), (i) => genes[i].gene)
    };
    eligible.push({ row, positions });
  }
  reportSets(sets.length);
  audit.tested = eligible.length;
  return { eligible, audit };
}

function signGenerator(initial) {
  // Mulberry32 yields repeatable uniform bits for Monte Carlo visit swaps.
  let s = initial >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
}

// Collect sorted hit positions for every set in one pass over a permutation's gene order.
function permutationIndex(n, eligible) {
  const offsets = new Uint32Array(n + 1);
  for (const { positions } of eligible) for (const i of positions) offsets[i + 1]++;
  for (let i = 1; i < offsets.length; i++) offsets[i] += offsets[i - 1];
  const members = new Int32Array(offsets[n]);
  const next = offsets.slice(0, n);
  eligible.forEach(({ positions }, set) => {
    for (const i of positions) members[next[i]++] = set;
  });
  const sorted = eligible.map(({ positions }) => new Int32Array(positions.length));
  const written = new Uint32Array(eligible.length);
  return (order) => {
    written.fill(0);
    for (let i = 0; i < n; i++) {
      const gene = order[i];
      for (let k = offsets[gene]; k < offsets[gene + 1]; k++) {
        const set = members[k];
        sorted[set][written[set]++] = i;
      }
    }
    return sorted;
  };
}

export function runVisitSwapGsea(ranking, sets, options = {}) {
  const {
    permutations: budget = 1000,
    minSize = 15,
    maxSize = 500,
    seed = 1729,
    weight: exponent = 1,
    onProgress = () => {}
  } = options;
  if (
    !Number.isInteger(budget) ||
    budget < 2 ||
    budget >= 2 ** 32 ||
    !Number.isInteger(minSize) ||
    minSize < 1 ||
    !Number.isInteger(maxSize) ||
    maxSize < minSize ||
    !Number.isInteger(seed) ||
    seed < 0 ||
    seed >= 2 ** 32 ||
    ![0, 1, 1.5, 2].includes(exponent)
  )
    throw Error('Check the permutation budget, seed, gene-set size bounds and enrichment weight.');
  const { genes, participants, deltas } = ranking;
  const n = genes.length;
  if (!n || participants < 2 || deltas.length !== n * participants)
    throw Error(
      'Paired GSEA requires genome-wide measurements and at least two participants with this cell population at both visits.'
    );
  const { eligible, audit } = geneSetIndex(genes, sets, minSize, maxSize, exponent, onProgress);
  const exact = 2 ** participants <= budget;
  const permutations = exact ? 2 ** participants : budget;
  const parameters = {
    nullModel: 'paired',
    permutations,
    requestedPermutations: budget,
    exact,
    seed: exact ? null : seed,
    minSize,
    maxSize,
    weight: exponent
  };
  if (!eligible.length) return { rows: [], audit, parameters };
  const reportAssignments = stageCounter(onProgress, 'Swapping visits within participants', 'assignments', permutations);
  reportAssignments(1); // The observed assignment already has its score for every eligible set.
  const nulls = new Map();
  const rows = eligible.map(({ row }, i) => {
    row.nullKey = i;
    const draws = new Float64Array(permutations);
    draws[0] = row.es; // The observed assignment is part of both the exact and Monte Carlo reference.
    nulls.set(i, draws);
    return row;
  });
  const nullArrays = [...nulls.values()];
  const hitsAt = permutationIndex(n, eligible);
  const signed = new Float64Array(n);
  const weight = new Float64Array(n);
  const order = Uint32Array.from(genes, (_, i) => i);
  const alphabetical = order.slice().sort((a, b) => (genes[a].gene < genes[b].gene ? -1 : 1));
  const tieOrder = new Uint32Array(n);
  alphabetical.forEach((gene, i) => {
    tieOrder[gene] = i;
  });
  const random = signGenerator(seed),
    signs = new Int8Array(participants);
  const drawn = new Set();
  for (let draw = 1; draw < permutations; draw++) {
    if (exact) {
      for (let p = 0; p < participants; p++) signs[p] = (draw >>> p) & 1 ? -1 : 1;
    } else {
      // Sample distinct assignments without replacement, including the observed one.
      let key;
      do {
        let bits = 0;
        for (let p = 0; p < participants; p++) {
          if (p % 32 === 0) bits = random();
          signs[p] = (bits >>> p % 32) & 1 ? -1 : 1;
        }
        key = signs.join(',');
      } while (signs.every((s) => s === 1) || drawn.has(key));
      drawn.add(key);
    }
    signed.fill(0);
    for (let p = 0; p < participants; p++) {
      const start = p * n;
      for (let i = 0; i < n; i++) signed[i] += signs[p] * deltas[start + i];
    }
    for (let i = 0; i < n; i++) signed[i] = Number((signed[i] / participants).toPrecision(10));
    order.sort((a, b) => signed[b] - signed[a] || tieOrder[a] - tieOrder[b]);
    for (let i = 0; i < n; i++) weight[i] = Math.abs(signed[order[i]]) ** exponent;
    const positions = hitsAt(order);
    for (let j = 0; j < rows.length; j++) nullArrays[j][draw] = weightedES(positions[j], weight);
    reportAssignments(draw + 1);
  }
  onProgress('Calculating normalized enrichment scores and pooled FDR…');
  finishGsea(rows, nulls);
  for (const row of rows) delete row.nullKey;
  rows.sort(
    (a, b) =>
      (a.fdr ?? Infinity) - (b.fdr ?? Infinity) ||
      Math.abs(b.nes ?? 0) - Math.abs(a.nes ?? 0) ||
      a.label.localeCompare(b.label)
  );
  return { rows, audit, parameters };
}
