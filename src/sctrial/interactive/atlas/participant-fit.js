// Closed-form fits for one outcome per participant and visit in the atlas worksheet.
// For complete pairs the fixed-effects coefficient is a mean of participant changes.
const methods = {
  did: 'Participant fixed-effects difference-in-differences',
  paired: 'Paired participant fixed-effects change',
  cross: 'Participant-level ordinary least squares'
};

function logGamma(z) {
  const coefficients = [676.5203681218851, -1259.1392167224028, 771.3234287776531,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.984369578019572e-6, 1.5056327351493116e-7];
  let series = 0.99999999999980993;
  for (let i = 0; i < coefficients.length; i++) series += coefficients[i] / (z + i);
  const t = z + 6.5;
  return Math.log(2 * Math.PI) / 2 + (z - 0.5) * Math.log(t) - t + Math.log(series);
}

// Continued fraction for the regularized incomplete beta, evaluated on the convergent side.
function betaFraction(a, b, x) {
  const bounded = v => Math.abs(v) < 1e-300 ? (v < 0 ? -1e-300 : 1e-300) : v;
  let c = 1, d = 1 / bounded(1 - (a + b) * x / (a + 1)), value = d;
  for (let m = 1; m < 10000; m++) {
    const twice = 2 * m;
    let term = m * (b - m) * x / ((a + twice - 1) * (a + twice));
    d = 1 / bounded(1 + term * d);
    c = bounded(1 + term / c);
    value *= d * c;
    term = -(a + m) * (a + b + m) * x / ((a + twice) * (a + twice + 1));
    d = 1 / bounded(1 + term * d);
    c = bounded(1 + term / c);
    const step = d * c;
    value *= step;
    if (Math.abs(step - 1) < 4 * Number.EPSILON) return value;
  }
  throw Error('Student t probability did not converge.');
}

function tTail(t, df) {
  if (!t) return 1;
  const x = df / (df + t * t);
  if (!x) return 0;
  if (x === 1) return 1;
  const a = df / 2, b = 0.5;
  const front = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log1p(-x));
  return x < (a + 1) / (a + b + 2)
    ? front * betaFraction(a, b, x) / a : 1 - front * betaFraction(b, a, 1 - x) / b;
}

function tCritical(df) {
  let lo = 0, hi = 16;
  for (let i = 0; i < 64; i++) {
    const middle = (lo + hi) / 2;
    if (tTail(middle, df) > 0.05) lo = middle;
    else hi = middle;
  }
  return (lo + hi) / 2;
}

// Two-sided normal tail Q(1/2, z²/2), using the gamma series and upper-tail fraction.
function normalTail(z) {
  const x = z * z / 2;
  if (x === 0) return 1;
  if (!Number.isFinite(x)) return 0;
  const scale = Math.exp(-x + 0.5 * Math.log(x)) / Math.sqrt(Math.PI);
  if (x < 1.5) {
    let term = 2, sum = term;
    for (let i = 1; i < 200; i++) {
      term *= x / (i + 0.5);
      sum += term;
      if (term <= sum * Number.EPSILON) break;
    }
    return 1 - scale * sum;
  }
  let b = x + 0.5, d = 1 / b, c = 1e300, h = d;
  for (let i = 1; i < 1000; i++) {
    const term = -i * (i - 0.5);
    b += 2;
    d = 1 / (term * d + b);
    c = b + term / c;
    const step = d * c;
    h *= step;
    if (Math.abs(step - 1) < 4 * Number.EPSILON) break;
  }
  return scale * h;
}

function average(values) {
  let mean = 0;
  values.forEach((v, i) => { mean += (v - mean) / (i + 1); });
  return mean;
}

function fitFeature(feature, spec, participants, warnings) {
  const paired = spec.design === 'paired', cross = spec.design === 'cross';
  const first = [], other = [], outcomes = [];
  for (const {arm, measurements} of participants.values()) {
    const end = measurements.get(spec.visit)?.[feature.id];
    const start = cross ? 0 : measurements.get(spec.baseline)?.[feature.id];
    if (!Number.isFinite(end) || !Number.isFinite(start)) continue;
    (arm === spec.arm ? first : other).push(end - start);
    if (!cross) outcomes.push(start);
    outcomes.push(end);
  }
  const n = first.length + other.length;
  const result = { ...feature, n, nFirst: first.length, nOther: paired ? null : other.length,
    estimate:null, se:null, lo:null, hi:null, p:null, q:null, covariance:null, reason:'Contrast is not estimable.' };
  if (!first.length || (!paired && !other.length) || (spec.design === 'did' && n < 4)) return result;
  const a = average(first), b = average(other);
  result.estimate = a - b;
  result.reason = 'The fit returned no valid test.';
  const groups = paired ? 1 : 2;
  const df = n - groups;
  result.covariance = cross || df <= 0 ? 'nonrobust' : 'cluster';
  if (!cross && n < 10) warnings.add('Only ' + n + (n === 1 ? ' participant contributes' : ' participants contribute') + '. Cluster-robust standard errors are unreliable with fewer than 10 participants.');
  if (df <= 0) return result;
  const centered = [first.map(v => v - a), other.map(v => v - b)];
  const mean = average(outcomes);
  let maxDeviation = 0, maxResidual = 0;
  for (const y of outcomes) maxDeviation = Math.max(maxDeviation, Math.abs(y - mean));
  for (const residuals of centered) for (const e of residuals) maxResidual = Math.max(maxResidual, Math.abs(e));
  if (!cross) maxResidual /= 2;
  const tolerance = 8 * outcomes.length * Number.EPSILON;
  if (maxDeviation <= tolerance * Math.abs(mean) || maxResidual <= tolerance * maxDeviation) return result;
  const rss = centered.map(values => values.reduce((sum, e) => sum + e * e, 0));
  let variance;
  if (cross) {
    variance = (rss[0] + rss[1]) / df * (1 / first.length + 1 / other.length);
  } else {
    // statsmodels CR1 for the original 2n-row design with n participant effects and
    // one common time coefficient (paired) or one time coefficient in each arm (DiD).
    const correction = (n / (n - 1)) * ((2 * n - 1) / df);
    variance = correction * (rss[0] / first.length ** 2 + (paired ? 0 : rss[1] / other.length ** 2));
  }
  const se = Math.sqrt(variance);
  if (!Number.isFinite(se) || se <= 0) return result;
  const critical = cross ? tCritical(df) : 1.959963984540054;
  const tail = cross ? tTail(Math.abs(result.estimate / se), df) : normalTail(Math.abs(result.estimate / se));
  Object.assign(result, {se, lo: result.estimate - critical * se, hi: result.estimate + critical * se,
    p: Math.max(0, Math.min(1, tail)), reason: null});
  return result;
}

export async function fitParticipantStudy(study, spec, signal) {
  signal?.throwIfAborted();
  if (!Object.hasOwn(methods, spec.design)) throw Error('Choose a paired, two-arm longitudinal or cross-sectional comparison.');
  const paired = spec.design === 'paired', cross = spec.design === 'cross';
  const arms = new Set(study.participants.map(p => p.arm));
  if (!arms.has(spec.arm) || (!paired && (!arms.has(spec.reference) || spec.arm === spec.reference)))
    throw Error('Choose the study groups for this comparison.');
  if (!study.populations.includes(spec.population) || !study.visits.includes(spec.visit) ||
      (!cross && (!study.visits.includes(spec.baseline) || spec.baseline === spec.visit)))
    throw Error('Choose valid population and visit levels.');
  const known = new Set(study.participants.map(p => p.id));
  if (spec.participants != null && (!Array.isArray(spec.participants) || spec.participants.some(id => !known.has(id))))
    throw Error('The selection contains participants outside this study.');
  const selected = spec.participants == null ? null : new Set(spec.participants);
  const participants = new Map();
  for (const row of study.observations) {
    if (row.population !== spec.population || (row.arm !== spec.arm && (paired || row.arm !== spec.reference)) ||
        (row.visit !== spec.visit && (cross || row.visit !== spec.baseline)) || (selected && !selected.has(row.id))) continue;
    if (!participants.has(row.id)) participants.set(row.id, {arm:row.arm, measurements:new Map()});
    const {arm, measurements} = participants.get(row.id);
    if (arm !== row.arm || measurements.has(row.visit)) throw Error('Each participant must have one summary per visit and a fixed study group.');
    measurements.set(row.visit, row.scores);
  }
  const warnings = new Set();
  const rows = study.features.map(feature => fitFeature(feature, spec, participants, warnings));
  const tested = rows.filter(row => Number.isFinite(row.p)).sort((a,b) => a.p - b.p);
  let q = 1;
  for (let i = tested.length - 1; i >= 0; i--) {
    q = Math.min(q, tested[i].p * tested.length / (i + 1));
    tested[i].q = q;
  }
  return {studyId:study.studyId, rows, method:methods[spec.design], unit:study.unit, warnings:[...warnings]};
}
