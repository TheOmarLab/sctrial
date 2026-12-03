import { savedContrast } from './result-contrast.js';
import { nounFor } from './display-text.js';

// Keep the original convention identifiable when reopening older atlas results.
export function nominalMethod(parameters) {
  if (parameters?.nominalMethod) return parameters.nominalMethod;
  if (['preranked', 'gene-set'].includes(parameters?.nullModel)) return 'same-sign-sampled-tail';
  if (['paired', 'independent'].includes(parameters?.nullModel)) return 'same-sign-assignments-including-observed';
  return null;
}

export function reportedNominal(row, parameters) {
  const legacy = nominalMethod(parameters) === 'same-sign-sampled-tail';
  return { legacy, label: legacy ? 'Sampled tail fraction (legacy)' : 'Nominal P',
    value: legacy ? row?.nominalTailFraction ?? row?.pValue : row?.pValue };
}

export function permutationDetails(row, parameters) {
  if (!row) return [];
  const details = [];
  if (Number.isSafeInteger(row.nominalHits) && Number.isSafeInteger(row.nominalDenominator)) {
    const unit = ['independent', 'paired'].includes(parameters?.nullModel)
      ? 'same-sign assignments (observed included)' : 'same-sign sampled gene sets';
    details.push(['Nominal tail', row.nominalHits.toLocaleString() + ' / ' + row.nominalDenominator.toLocaleString() + ' ' + unit]);
  }
  if (Number.isSafeInteger(row.fdrNullHits) && row.fdrNullDenominator > 0) {
    const fraction = (hits, n) => hits.toLocaleString() + ' / ' + n.toLocaleString();
    details.push(['Pooled FDR tails',
      fraction(row.fdrNullHits, row.fdrNullDenominator) + ' null scores, ' +
      fraction(row.fdrObservedHits, row.fdrObservedDenominator) + ' observed scores']);
  } else if (row.fdr === 0 && nominalMethod(parameters)) {
    details.push(['Pooled FDR tail counts', 'Unreported in this run']);
  }
  return details;
}

// The run summary counts pathways at this threshold and the bars fade above it.
export const DISCOVERY_FDR = 0.05;

// Use every result row regardless of the displayed page or selected pathway.
// An external report may contain only a subset of the original test family.
const runSummaries = new WeakMap();
export function enrichmentRunSummary(record) {
  if (runSummaries.has(record)) return runSummaries.get(record);
  const rows = record.rows || [];
  const complete = record.origin === 'computed' || record.atlasArchive;
  const n = rows.length;
  let available = 0, discoveries = 0;
  for (const row of rows) {
    if (!Number.isFinite(row.fdr) || row.fdr < 0 || row.fdr > 1) continue;
    available++;
    if (row.fdr <= DISCOVERY_FDR) discoveries++;
  }
  const count = value => value.toLocaleString();
  const sets = count(n) + (complete ? ' ' + nounFor(n, 'pathway') + ' tested' : ' named ' + nounFor(n, 'pathway') + ' reported');
  let discovery;
  if (!available) discovery = complete ? 'FDR unavailable' : 'FDR unavailable in the reported table';
  else {
    discovery = count(discoveries) + ' of ' + count(available) + (complete ? ' ' : ' reported ') + nounFor(available, 'pathway') + ' at FDR ≤ ' + DISCOVERY_FDR;
    if (available < n) discovery += ' · FDR unavailable for ' + count(n - available) + ' of ' + count(n);
  }
  const spec = savedContrast(record), c = record.contrast || {}, s = record.scope || {};
  const direction = spec.reference != null && spec.comparison != null
    ? 'Ranking direction ' + spec.comparison + ' − ' + spec.reference
    : s.contrast || 'Ranking direction unreported';
  const people = (value) => value != null && value !== '' && Number.isSafeInteger(Number(value)) && Number(value) >= 0
    ? Number(value).toLocaleString() : null;
  const total = people(c.participants ?? s.participants);
  const paired = people(s.pairedParticipants ?? (spec.design === 'paired' ? c.participants ?? s.participants : null));
  let participants;
  if (spec.design === 'independent') {
    const reference = people(c.participantCounts?.reference ?? s.referenceParticipants);
    const comparison = people(c.participantCounts?.comparison ?? s.comparisonParticipants);
    participants = ['Between participants', total && 'n = ' + total,
      reference && (spec.reference ?? 'Reference') + ' n = ' + reference,
      comparison && (spec.comparison ?? 'Comparison') + ' n = ' + comparison].filter(Boolean).join(' · ');
    if (!total && !reference && !comparison) participants += ' · n unreported';
  } else if (paired != null) participants = paired + ' paired ' + (paired === '1' ? 'participant' : 'participants');
  else if (spec.design === 'paired') participants = 'Paired participants · n unreported';
  else participants = total == null ? 'Participant design and n unreported' : total + (total === '1' ? ' participant' : ' participants') + ' · design unreported';
  const summary = { sets, discovery, participants, direction, complete };
  runSummaries.set(record, summary);
  return summary;
}
