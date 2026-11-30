// Weighted GSEA (Subramanian et al., PNAS 2005). Rank zero is the most
// positive paired contrast. The competitive null permutes gene membership.
const alphabetic = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

// Count completed work. Bound messages during fast loops and continue reporting
// during long stages that may take several seconds to move one percent.
export function stageCounter(report, label, units, total) {
  let last = -1, nextUpdate = 0;
  return (done) => {
    if (!report || !total || done === last) return;
    const now = Date.now();
    if (done !== total && now < nextUpdate) return;
    last = done;
    nextUpdate = now + 150;
    report(label + ' · ' + done + ' / ' + total + ' ' + units);
  };
}

function prepareRanking(ranking, weight) {
  if (![0, 1, 1.5, 2].includes(weight)) throw Error('Choose a GSEA weight exponent of 0, 1, 1.5 or 2.');
  if (ranking.length < 2) throw Error('GSEA requires at least two eligible ranked genes.');
  const seen = new Set();
  for (const { gene, score } of ranking) {
    if (typeof gene !== 'string' || !gene.length || !Number.isFinite(score))
      throw Error('The gene ranking must contain a finite score for each named gene.');
    if (seen.has(gene)) throw Error('The gene ranking contains a repeated identifier: ' + gene);
    seen.add(gene);
  }
  const ordered = [...ranking].sort((a, b) => b.score - a.score || alphabetic(a.gene, b.gene));
  const genes = ordered.map((row) => row.gene);
  const weights = Float64Array.from(ordered, (row) => Math.abs(row.score) ** weight);
  if (weights.some((w) => !Number.isFinite(w)))
    throw Error('The weighted ranking exceeds numeric precision.');
  const byGene = new Map(genes.map((gene, i) => [gene, i]));
  let tiedGenes = 0;
  for (let i = 0; i < ordered.length; i++) {
    if (ordered[i - 1]?.score === ordered[i].score || ordered[i + 1]?.score === ordered[i].score) tiedGenes++;
  }
  return { genes, weights, byGene, tiedGenes };
}

function matchSet(set, byGene) {
  const members = new Set(set.members);
  const hits = [];
  for (const gene of members) {
    if (byGene.has(gene)) hits.push(byGene.get(gene));
  }
  return { sourceSize: members.size, hits: Int32Array.from(hits).sort() };
}

// Only hit positions can end a positive excursion; a negative excursion ends
// immediately before the next hit. The equations equal the dense running sum.
export function weightedES(hitPositions, weights, detail = false) {
  const k = hitPositions.length;
  const misses = weights.length - k;
  let total = 0;
  for (let i = 0; i < k; i++) total += weights[hitPositions[i]];
  if (!k || misses <= 0 || !(total > 0) || !Number.isFinite(total)) {
    return detail ? { es: NaN, peakIndex: -1, leadingStart: 0, leadingEnd: 0 } : NaN;
  }
  let sum = 0,
    high = 0,
    low = 0,
    highHit = 0,
    lowHit = 0;
  for (let i = 0; i < k; i++) {
    const position = hitPositions[i],
      missedFraction = (position - i) / misses;
    const before = sum / total - missedFraction;
    if (before < low) {
      low = before;
      lowHit = i;
    }
    sum += weights[position];
    const after = sum / total - missedFraction;
    if (after > high) {
      high = after;
      highHit = i;
    }
  }
  const positive = high > -low;
  if (!detail) return positive ? high : low;
  return positive
    ? { es: high, peakIndex: hitPositions[highHit], leadingStart: 0, leadingEnd: highHit + 1 }
    : { es: low, peakIndex: hitPositions[lowHit] - 1, leadingStart: lowHit, leadingEnd: k };
}

export function gseaCurve(ranking, set, { weight = 1 } = {}) {
  return curveForSet(prepareRanking(ranking, weight), set);
}

function curveForSet({ genes, weights, byGene }, set) {
  const { hits } = matchSet(set, byGene);
  const { es, peakIndex, leadingStart, leadingEnd } = weightedES(hits, weights, true);
  if (!Number.isFinite(es)) throw Error('This gene set has no defined weighted running sum.');
  const running = new Float64Array(genes.length);
  let total = 0;
  for (const i of hits) total += weights[i];
  let hit = 0,
    sum = 0;
  for (let i = 0; i < genes.length; i++) {
    if (i === hits[hit]) {
      sum += weights[i];
      hit++;
    }
    running[i] = sum / total - (i + 1 - hit) / (genes.length - hits.length);
  }
  const leadingEdge = Array.from(hits.subarray(leadingStart, leadingEnd), (i) => genes[i]);
  return { running, hits, peakRank: peakIndex + 1, es, leadingEdge };
}

// A run retains the exact observed ranking used in the permutations. Reconstruct one curve
// on selection so storing many thousands of tested sets costs only one ranking per run.
const preparedRecords = new WeakMap();
export function getRecordCurve(record, id) {
  const ranking = record?.ranking;
  if (!ranking) return null;
  const set = record.sets?.find(set => set.id === id);
  if (!set) return null;
  const weight = record.parameters?.weight;
  let prepared = preparedRecords.get(record);
  if (!prepared) {
    if (ranking.genes.length !== ranking.scores.length) throw Error('The saved gene ranking is incomplete.');
    const rows = ranking.genes.map((gene, i) => ({ gene, score: ranking.scores[i] }));
    prepared = prepareRanking(rows, weight);
    preparedRecords.set(record, prepared);
  }
  return curveForSet(prepared, set);
}
export async function loadRecordCurve(record, id) {
  return record?.readCurve ? record.readCurve(id) : getRecordCurve(record, id);
}

function upperBound(values, x) {
  let lo = 0,
    hi = values.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (values[mid] <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Normalize ES by the absolute same-sign null mean. Pool signed null NES
// over exactly the hypotheses with a defined observed NES. Each set supplies
// its own permutation count even when multiple sets reuse a size-matched null.
export function finishGsea(rows, nullGroups, { includeObserved = false } = {}) {
  const summary = new Map();
  for (const [key, scores] of nullGroups) {
    const counts = [0, 0],
      sums = [0, 0];
    for (const score of scores) {
      if (!Number.isFinite(score)) continue;
      const sign = Number(score < 0);
      counts[sign]++;
      sums[sign] += Math.abs(score);
    }
    summary.set(key, { means: sums.map((v, i) => v / counts[i]), counts, multiplicity: 0 });
  }
  const magnitudes = [[], []];
  for (const row of rows) {
    const group = summary.get(row.nullKey);
    const sign = Number(row.es < 0);
    row.nes = row.pValue = row.fdr = null;
    row.nominalHits = 0;
    row.nominalDenominator = group?.counts[sign] || 0;
    row.fdrNullHits = row.fdrNullDenominator = row.fdrObservedHits = row.fdrObservedDenominator = null;
    if (!Number.isFinite(row.es) || !group) continue;
    const threshold = Math.abs(row.es);
    for (const value of nullGroups.get(row.nullKey)) {
      if (Number.isFinite(value) && Number(value < 0) === sign && Math.abs(value) >= threshold)
        row.nominalHits++;
    }
    // Random gene sets omit the observed set. Participant permutations already include it.
    const added = Number(includeObserved);
    if (row.nominalDenominator + added > 0)
      row.pValue = (row.nominalHits + added) / (row.nominalDenominator + added);
    if (!(group.means[sign] > 0)) continue;
    row.nes = row.es / group.means[sign];
    magnitudes[sign].push(Math.abs(row.nes));
    group.multiplicity++;
  }
  const thresholds = magnitudes.map((a) => [...new Set(a)].sort((a, b) => a - b));
  const hist = thresholds.map((a) => new Float64Array(a.length + 1));
  const totals = [0, 0];
  for (const [key, scores] of nullGroups) {
    const { means, multiplicity } = summary.get(key);
    if (!multiplicity) continue;
    for (const score of scores) {
      const sign = Number(score < 0);
      if (!Number.isFinite(score) || !(means[sign] > 0)) continue;
      const mag = Math.abs(score) / means[sign];
      hist[sign][upperBound(thresholds[sign], mag)] += multiplicity;
      totals[sign] += multiplicity;
    }
  }
  const fractions = thresholds.map((values, sign) => {
    const result = new Map();
    const obs = magnitudes[sign].sort((a, b) => a - b);
    let nullTail = 0,
      obsIndex = obs.length;
    for (let i = values.length - 1; i >= 0; i--) {
      nullTail += hist[sign][i + 1];
      while (obsIndex && obs[obsIndex - 1] >= values[i]) obsIndex--;
      const observedTail = (obs.length - obsIndex) / obs.length;
      result.set(values[i], {
        fdr: Math.min(1, nullTail / totals[sign] / observedTail),
        fdrNullHits: nullTail, fdrNullDenominator: totals[sign],
        fdrObservedHits: obs.length - obsIndex, fdrObservedDenominator: obs.length
      });
    }
    return result;
  });
  for (const row of rows) {
    if (row.nes !== null) Object.assign(row, fractions[Number(row.nes < 0)].get(Math.abs(row.nes)));
  }
  return rows;
}

// Mulberry32 with rejection for exact uniform integer intervals.
function uniformInteger(seed) {
  let state = seed >>> 0;
  return (limit) => {
    const bound = 4294967296 - (4294967296 % limit);
    let n;
    do {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), state | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      n = (t ^ (t >>> 14)) >>> 0;
    } while (n >= bound);
    return n % limit;
  };
}

// Floyd's algorithm draws one uniform fixed-size set without replacement.
// Every observed set with the same overlap has the same competitive null.
function permuteSize(k, weights, permutations, seed, completed, reportDraws) {
  const scores = new Float64Array(permutations);
  const marks = new Uint32Array(weights.length),
    hits = new Int32Array(k);
  const random = uniformInteger((seed ^ Math.imul(k, 0x9e3779b1)) >>> 0);
  for (let p = 0; p < permutations; p++) {
    const label = p + 1;
    let i = 0;
    for (let j = weights.length - k; j < weights.length; j++) {
      const draw = random(j + 1);
      const index = marks[draw] === label ? j : draw;
      marks[index] = label;
      hits[i++] = index;
    }
    hits.sort();
    scores[p] = weightedES(hits, weights);
    reportDraws(completed + p + 1);
  }
  return scores;
}

export async function runPrerankedGSEA(ranking, sets, options = {}) {
  const {
    permutations = 1000,
    minSize = 15,
    maxSize = 500,
    seed = 1729,
    weight = 1,
    onProgress,
    signal
  } = options;
  if (!Number.isInteger(permutations) || permutations < 1 || permutations >= 4294967296)
    throw Error('Choose a positive integer number of gene-set permutations.');
  if (!Number.isInteger(minSize) || !Number.isInteger(maxSize) || minSize < 1 || maxSize < minSize)
    throw Error('Choose an ordered range of positive matched gene-set sizes.');
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295)
    throw Error('Choose an integer permutation seed between 0 and 4294967295.');
  const { genes, weights, byGene, tiedGenes } = prepareRanking(ranking, weight);
  const rows = [];
  const audit = {
    inputSets: sets.length,
    rankedGenes: genes.length,
    tiedGenes,
    noOverlap: 0,
    tooSmall: 0,
    tooLarge: 0,
    fullUniverse: 0,
    zeroWeight: 0,
    tested: 0,
    unnormalized: 0
  };
  const sizes = new Set();
  const reportSets = stageCounter(onProgress, 'Matching gene sets', 'sets', sets.length);
  for (let i = 0; i < sets.length; i++) {
    reportSets(i);
    const set = sets[i];
    const { hits, sourceSize } = matchSet(set, byGene);
    const k = hits.length;
    if (!k) {
      audit.noOverlap++;
      continue;
    }
    if (k === genes.length) {
      audit.fullUniverse++;
      continue;
    }
    if (k < minSize) {
      audit.tooSmall++;
      continue;
    }
    if (k > maxSize) {
      audit.tooLarge++;
      continue;
    }
    const detail = weightedES(hits, weights, true);
    if (!Number.isFinite(detail.es)) {
      audit.zeroWeight++;
      continue;
    }
    sizes.add(k);
    const leading = hits.subarray(detail.leadingStart, detail.leadingEnd);
    rows.push({
      id: set.id || set.label,
      label: set.label,
      source: set.source,
      sourceSize,
      matchedSize: k,
      es: detail.es,
      peakRank: detail.peakIndex + 1,
      nullKey: k,
      leadingEdge: Array.from(leading, (i) => genes[i])
    });
  }
  reportSets(sets.length);
  const nullGroups = new Map();
  const reportDraws = stageCounter(onProgress, 'Permuting size-matched gene sets', 'draws', sizes.size * permutations);
  reportDraws(0);
  let nextUpdate = 0;
  for (const k of [...sizes].sort((a, b) => a - b)) {
    if (Date.now() >= nextUpdate) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      signal?.throwIfAborted();
      nextUpdate = Date.now() + 150;
    }
    nullGroups.set(k, permuteSize(k, weights, permutations, seed, nullGroups.size * permutations, reportDraws));
  }
  if (rows.length) onProgress?.('Calculating normalized enrichment scores and pooled FDR…');
  finishGsea(rows, nullGroups, { includeObserved: true });
  rows.sort(
    (a, b) =>
      (a.fdr ?? Infinity) - (b.fdr ?? Infinity) ||
      Math.abs(b.nes ?? 0) - Math.abs(a.nes ?? 0) ||
      alphabetic(a.label, b.label)
  );
  audit.tested = rows.filter((row) => row.nes !== null).length;
  audit.unnormalized = rows.length - audit.tested;
  const parameters = {
    permutations,
    seed,
    minSize,
    maxSize,
    weight,
    nullModel: 'gene-set',
    nominalMethod: 'same-sign-plus-one',
    sharedByOverlap: true
  };
  return { rows, parameters, audit };
}
