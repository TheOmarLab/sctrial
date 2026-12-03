// Contrast identity is independent of the gene-set collection, run number and cell type.
// Keep raw level names, fixed visits and study filters distinct across reloads and H5AD export.
export function studyFieldFilters(record) {
  const values = new Map();
  for (const field of [record.fieldScope, record.fieldScope?.and, record.scope]) {
    const name = field?.column ?? field?.field;
    const value = field?.fieldValue ?? field?.label;
    if (name && value != null && String(value) !== '') values.set(name, String(value));
  }
  return values;
}

export function savedContrast(record) {
  const scope = record.scope || {};
  const spec = record.contrastSpec || record.contrast?.contrastSpec;
  const externalField = scope.contrastField;
  const reference = spec?.reference ?? scope.referenceLevel ?? scope.baseline ?? record.visits?.[0];
  const comparison = spec?.comparison ?? scope.comparisonLevel ?? scope.followup ?? record.visits?.[1];
  const ordered = reference != null && comparison != null;
  const visitLevels = scope.baseline != null && scope.followup != null;
  let kind = spec?.kind ?? scope.contrastKind;
  if (!kind && visitLevels) kind = 'visit';
  if (!kind && externalField) kind = 'obs';
  if (!kind && ordered) kind = 'visit';
  const field = spec?.field ?? externalField ?? (kind === 'visit' ? record.mapping?.visit : null) ?? '';
  const reportedDesign = spec?.design ?? scope.contrastDesign ?? (ordered && record.mapping ? 'paired' : null);
  const designKey = String(reportedDesign ?? '').toLowerCase().replace(/[^a-z]/g, '');
  const design = ['independent', 'unpaired', 'betweenparticipant', 'betweenparticipants'].includes(designKey) ? 'independent'
    : ['paired', 'withinparticipant', 'withinparticipants'].includes(designKey) ? 'paired' : reportedDesign;
  const atVisit = spec?.atVisit ?? scope.atVisit ?? null;
  const fieldFilters = [...studyFieldFilters(record)];
  let arm = scope.arm ?? record.armLabel ?? '';
  const suffix = fieldFilters.flat().join(' · ');
  if (suffix && arm === suffix) arm = '';
  else if (suffix && arm.endsWith(' · ' + suffix)) arm = arm.slice(0, -suffix.length - 3);
  if (record.armValue != null) arm = String(record.armValue);
  if ((record.mapping && !record.mapping.arm) || kind === 'arm') arm = '';

  const axis = kind === 'visit' ? 'Visit' : kind === 'arm' ? 'Arm' : field;
  const fieldLabel = axis && field && field.toLowerCase() !== axis.toLowerCase() ? axis + ' (' + field + ')' : axis;
  const reported = scope.contrast || '';
  const direction = ordered ? comparison + ' vs ' + reference : reported || 'Contrast unreported';
  const display = [fieldLabel, direction, atVisit != null && 'Visit = ' + atVisit,
    design === 'independent' && 'Between participants', kind && kind !== 'visit' && design === 'paired' && 'Within participants',
    arm, ...fieldFilters.map(([name, value]) => name + ' = ' + value)];
  if (!ordered && !reported) display.push(record.path || record.label || record.id);
  const key = JSON.stringify([kind, field, reference ?? null, comparison ?? null, atVisit, atVisit == null ? null : record.mapping?.visit ?? null, design,
    reported || null, arm, arm ? record.mapping?.arm ?? null : null, fieldFilters.sort(([a], [b]) => a.localeCompare(b)),
    !ordered && !reported ? record.path || record.id : null]);
  return {kind, field, reference, comparison, design, atVisit, arm, direction, key, label: display.filter(Boolean).join(' · ')};
}

export function nativeResultScope(record) {
  const spec = record.contrastSpec || record.contrast?.contrastSpec;
  const visit = !spec || spec.kind === 'visit';
  return {
    analysisScope: record.analysisScope,
    population: record.populationLabel,
    arm: record.mapping && !record.mapping.arm ? '' : record.armLabel,
    baseline: visit ? spec?.reference ?? record.visits?.[0] : undefined,
    followup: visit ? spec?.comparison ?? record.visits?.[1] : undefined,
    referenceLevel: spec?.reference,
    comparisonLevel: spec?.comparison,
    contrastField: spec?.field,
    contrastKind: spec?.kind,
    contrastDesign: spec?.design,
    atVisit: spec?.atVisit,
    field: record.fieldScope?.column,
    fieldValue: record.fieldScope?.label,
    collection: record.collectionLabel
  };
}

export function savedContrastLabel(record) {
  return savedContrast(record).label;
}

export function groupSavedContrasts(records) {
  const groups = new Map();
  for (const record of records) {
    const {key, label} = savedContrast(record);
    if (!groups.has(key)) groups.set(key, {key, label, records: []});
    groups.get(key).records.push(record);
  }
  return groups;
}
