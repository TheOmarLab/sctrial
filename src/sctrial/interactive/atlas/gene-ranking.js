// Accumulate Welford moments over observed nonzero expression. Merge the
// implicit zero group once per gene; sparse and dense layouts have identical
// denominators and degrees of freedom.
export function scanGeneMoments(layout, rows, counts, sparse, onProgress = () => {}) {
  const [nObs, nVars] = layout.shape;
  const n = rows.length;
  if (n < 2) throw Error('Gene variance requires at least two selected cells.');
  const nonzero = new Uint32Array(nVars);
  const mean = new Float64Array(nVars);
  const m2 = new Float64Array(nVars);
  const totals = counts ? new Float64Array(n) : null;
  const check = (value) => {
    if (!Number.isFinite(value) || value < 0 || (counts && !Number.isSafeInteger(value)))
      throw Error(counts ? 'Counts must be finite nonnegative integers.' : 'Ranking requires finite nonnegative expression. Select a suitable matrix.');
    return value;
  };
  function record(col, value) {
    if (!value) return;
    const delta = value - mean[col];
    mean[col] += delta / ++nonzero[col];
    m2[col] += delta * (value - mean[col]);
  }
  const normalize = (value, total) => total ? Math.log1p(10000 * value / total) : 0;
  function checkTotal(value) {
    if (!Number.isSafeInteger(value)) throw Error('A library size exceeds precise integer representation.');
    return value;
  }
  const budget = 1048576;
  if (!sparse) {
    const step = Math.max(1, Math.floor(budget / nVars));
    for (let i = 0; i < n;) {
      const first = rows[i];
      let end = i + 1;
      while (end < n && rows[end] - first < step) end++;
      const block = layout.node.slice([[first, rows[end - 1] + 1], [0, nVars]]);
      for (let j = i; j < end; j++) {
        const start = (rows[j] - first) * nVars;
        if (counts) {
          let total = 0;
          for (let g = 0; g < nVars; g++) total += check(Number(block[start + g]));
          totals[j] = checkTotal(total);
        }
        for (let g = 0; g < nVars; g++) {
          const value = Number(block[start + g]);
          if (value !== 0) record(g, counts ? normalize(value, totals[j]) : check(value));
        }
      }
      i = end;
      onProgress(i, n);
    }
  } else {
    const csr = layout.encoding === 'csr';
    const majorLength = csr ? nObs : nVars;
    const minorLength = csr ? nVars : nObs;
    const destination = new Int32Array(nObs).fill(-1);
    for (let i = 0; i < n; i++) destination[rows[i]] = i;
    const { pointers, indices, data } = sparse;
    // Coalesce duplicate coordinates before applying log1p or calculating
    // moments. This also handles unsorted scipy CSR/CSC indices.
    const sums = new Float64Array(minorLength);
    const stamps = new Uint32Array(minorLength);
    const touched = new Uint32Array(minorLength);
    function scan(pass, passes) {
      stamps.fill(0);
      for (let begin = 0; begin < majorLength;) {
        const offset = Number(pointers[begin]);
        let end = begin + 1;
        while (end < majorLength && Number(pointers[end + 1]) - offset <= budget) end++;
        const limit = Number(pointers[end]);
        const ix = limit > offset ? indices.slice([[offset, limit]]) : [];
        const values = limit > offset ? data.slice([[offset, limit]]) : [];
        for (let major = begin; major < end; major++) {
          if (csr && destination[major] === -1) continue;
          let used = 0;
          for (let k = Number(pointers[major]) - offset; k < Number(pointers[major + 1]) - offset; k++) {
            const minor = Number(ix[k]);
            if (!Number.isSafeInteger(minor) || minor < 0 || minor >= minorLength)
              throw Error('Sparse expression index is outside its matrix.');
            if (!csr && destination[minor] === -1) continue;
            if (stamps[minor] !== major + 1) {
              stamps[minor] = major + 1;
              sums[minor] = 0;
              touched[used++] = minor;
            }
            sums[minor] += check(Number(values[k]));
          }
          if (csr && counts) {
            let total = 0;
            for (let j = 0; j < used; j++) total += sums[touched[j]];
            totals[destination[major]] = checkTotal(total);
          }
          for (let j = 0; j < used; j++) {
            const minor = touched[j], cell = destination[csr ? major : minor];
            if (pass === 0 && passes === 2) totals[cell] += sums[minor];
            else record(csr ? minor : major, counts ? normalize(sums[minor], totals[cell]) : sums[minor]);
          }
        }
        begin = end;
        onProgress(pass * majorLength + end, passes * majorLength);
      }
    }
    const passes = !csr && counts ? 2 : 1;
    for (let pass = 0; pass < passes; pass++) {
      scan(pass, passes);
      if (totals) for (const total of totals) checkTotal(total);
    }
  }
  const variance = m2;
  for (let g = 0; g < nVars; g++) {
    const k = nonzero[g];
    variance[g] = (m2[g] + mean[g] * mean[g] * k * ((n - k) / n)) / (n - 1);
    mean[g] *= k / n;
    if (!Number.isFinite(variance[g]) || !Number.isFinite(mean[g]))
      throw Error('The expression moments exceed the supported numeric range.');
  }
  return { variance, mean, totals };
}

export function rankedCatalog(names, moments, artifacts, options) {
  const { metric, includeArtifacts, n, unit } = options;
  if (!['variance', 'mean'].includes(metric)) throw Error('Choose mean expression or expression variance.');
  const unique = new Set(), duplicates = new Set();
  for (const name of names) {
    if (unique.has(name)) duplicates.add(name);
    unique.add(name);
  }
  const eligible = [];
  let excludedArtifacts = 0, ambiguous = 0, noSignal = 0;
  for (let i = 0; i < names.length; i++) {
    const name = names[i];
    if (!name?.trim() || duplicates.has(name)) { ambiguous++; continue; }
    if (!includeArtifacts && artifacts?.[i]) { excludedArtifacts++; continue; }
    if (moments[metric][i] <= 0) { noSignal++; continue; }
    eligible.push(i);
  }
  // Resolve exact ties by matrix column order across browser locales.
  eligible.sort((a, b) => moments[metric][b] - moments[metric][a] || a - b);
  const method = metric === 'mean'
    ? 'Arithmetic mean of ' + unit + ' across all cells at the two selected visits, including zeros.'
    : 'Sample variance of ' + unit + ' across all cells at the two selected visits, including zeros (n − 1 denominator).';
  return {
    genes: eligible.slice(0, 4000).map((index) => ({
      id: 'gene:' + index, label: names[index], index,
      variance: moments.variance[index], mean: moments.mean[index]
    })),
    method, metric, cells: n, eligible: eligible.length, total: names.length,
    includeArtifacts, artifactField: artifacts ? 'is_artifact' : null, excludedArtifacts, ambiguous, noSignal
  };
}
