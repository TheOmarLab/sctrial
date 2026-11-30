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
