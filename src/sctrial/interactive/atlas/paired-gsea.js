// Permute participant-level expression profiles, preserving the measured genes within each profile.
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

function exactGroupAssignments(total, reference, budget) {
  const k = Math.min(reference, total - reference);
  let combinations = 1n;
  for (let i = 1; i <= k; i++) {
    combinations = combinations * BigInt(total - k + i) / BigInt(i);
    if (combinations > BigInt(budget)) return null;
  }
  return Number(combinations);
}

// All assignments have the original group sizes. The observed assignment is first.
function groupPermuter(total, nRef, exact, random) {
  const nPick = Math.min(nRef, total - nRef);
  const pickedReference = nPick === nRef;
  const picks = Uint32Array.from({ length: nPick }, (_, i) => pickedReference ? i : nRef + i);
  const flags = new Uint8Array(total);
  const drawn = new Set();
  // Enumerate reference participants in lexicographic order for the exact test.
  const combination = exact ? Uint32Array.from({ length: nRef }, (_, i) => i) : null;
  const pool = exact ? null : new Uint32Array(total);
  if (!exact) drawn.add(picks.join(','));
  return () => {
    if (exact) {
      let i = combination.length - 1;
      while (combination[i] === total - nRef + i) i--;
      combination[i]++;
      for (let j = i + 1; j < nRef; j++) combination[j] = combination[j - 1] + 1;
      flags.fill(0);
      for (const participant of combination) flags[participant] = 1;
    } else {
      let key;
      do {
        for (let i = 0; i < total; i++) pool[i] = i;
        for (let i = 0; i < nPick; i++) {
          const remaining = total - i;
          const limit = 2 ** 32 - 2 ** 32 % remaining;
          let bits;
          do { bits = random(); } while (bits >= limit);
          const j = i + bits % remaining;
          picks[i] = pool[j];
          pool[j] = pool[i];
        }
        key = picks.sort().join(',');
      } while (drawn.has(key));
      drawn.add(key);
      flags.fill(pickedReference ? 0 : 1);
      for (const participant of picks) flags[participant] = pickedReference ? 1 : 0;
    }
    return flags;
  };
}

export function runParticipantGsea(ranking, sets, options = {}) {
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
  const { genes, participants, deltas, participantMeans } = ranking;
  const independent = ranking.contrastSpec?.design === 'independent';
  const n = genes.length;
  const nRef = ranking.participantCounts?.reference;
  if (independent) {
    if (!n || !Number.isInteger(nRef) || nRef < 2 || participants - nRef < 2 ||
        participantMeans?.length !== n * participants)
      throw Error('Between-participant GSEA requires at least two measured participants per group.');
  } else if (!n || participants < 2 || deltas?.length !== n * participants) {
    throw Error('Paired GSEA requires genome-wide measurements from at least two complete participant pairs.');
  }
  const { eligible, audit } = geneSetIndex(genes, sets, minSize, maxSize, exponent, onProgress);
  const assignments = independent ? exactGroupAssignments(participants, nRef, budget) : 2 ** participants;
  const exact = assignments != null && assignments <= budget;
  const permutations = exact ? assignments : budget;
  const parameters = {
    nullModel: independent ? 'independent' : 'paired',
    nominalMethod: 'same-sign-assignments-including-observed',
    permutations,
    requestedPermutations: budget,
    exact,
    seed: exact ? null : seed,
    minSize,
    maxSize,
    weight: exponent
  };
  if (!eligible.length) return { rows: [], audit, parameters };
  const stage = independent ? 'Permuting labels between participants' :
    ranking.contrastSpec && ranking.contrastSpec.kind !== 'visit' ? 'Swapping levels within participants' :
    'Swapping visits within participants';
  const reportAssignments = stageCounter(onProgress, stage, 'assignments', permutations);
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
  function scorePaired(draw) {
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
  }
  const nextGroups = independent ? groupPermuter(participants, nRef, exact, random) : null;
  const referenceMean = independent ? new Float64Array(n) : null;
  function scoreIndependent() {
    const reference = nextGroups();
    referenceMean.fill(0);
    signed.fill(0);
    let before = 0, after = 0;
    for (let p = 0; p < participants; p++) {
      const mean = reference[p] ? referenceMean : signed;
      const count = reference[p] ? ++before : ++after;
      const start = p * n;
      for (let i = 0; i < n; i++) mean[i] += (participantMeans[start + i] - mean[i]) / count;
    }
    for (let i = 0; i < n; i++) signed[i] = Number((signed[i] - referenceMean[i]).toPrecision(10));
  }
  const scoreAssignment = independent ? scoreIndependent : scorePaired;
  for (let draw = 1; draw < permutations; draw++) {
    scoreAssignment(draw);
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

export { runParticipantGsea as runVisitSwapGsea };
