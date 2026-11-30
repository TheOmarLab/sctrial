// Inspector scopes are separate from AnnData field values and GSEA analysis scopes.
export const ALL_CELL_TYPES = '__all_cell_types__';
const pooledPopulation = { id: ALL_CELL_TYPES, label: 'All cell types', color: '#81d6c6' };

const rarePercent = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 3 });

export function formatCellPercent(fraction, digits = 1) {
  if (!Number.isFinite(fraction)) return 'n/a';
  const value = 100 * fraction;
  const label = value > 0 && value < 10 ** -digits ? rarePercent.format(value) : value.toFixed(digits);
  return label + '%';
}

export function inspectorPopulation(study, id) {
  return id === ALL_CELL_TYPES ? pooledPopulation : study.populations.find(pop => pop.id === id);
}

export function populationGroup(study, arm, visit, id, featureId) {
  if (id !== ALL_CELL_TYPES)
    return study.groups.find(g => g.arm === arm && g.visit === visit && g.population === id);
  const strata = study.groups.filter(g => g.arm === arm && g.visit === visit);
  if (!strata.length) return null;
  const cells = strata.reduce((n, g) => n + g.cells, 0);
  const participants = strata[0].totalParticipants;
  const group = { arm, visit, population: id, cells, totalCells: cells, participants,
    totalParticipants: participants, fraction: cells ? 1 : null, signals: {} };
  if (!featureId) return group;
  const observed = strata.filter(g => g.cells);
  const example = strata.find(g => g.signals?.[featureId])?.signals[featureId];
  if (!example || observed.some(g => !Number.isFinite(g.signals?.[featureId]?.mean))) return group;
  const bins = Array(example.bins.length).fill(0);
  const members = example.memberMeans ? Array(example.memberMeans.length).fill(0) : null;
  let total = 0, zeros = 0;
  for (const stratum of observed) {
    const signal = stratum.signals[featureId];
    total += signal.mean * stratum.cells;
    zeros += signal.zeros;
    for (let i = 0; i < bins.length; i++) bins[i] += signal.bins[i];
    if (members) for (let i = 0; i < members.length; i++)
      members[i] += signal.memberMeans[i] * stratum.cells;
  }
  const signal = { mean: cells ? total / cells : null, zeros, bins };
  if (members) signal.memberMeans = members.map(sum => cells ? sum / cells : null);
  group.signals[featureId] = signal;
  return group;
}

// A native study with no mapped arm uses an internal catch-all group. Preserve
// any recorded observation filter while omitting that group from GSEA labels.
export function nativeGseaGroup(record) {
  if (record.arm !== 'all' || !record.mapping || record.mapping.arm ||
      typeof record.armLabel !== 'string' || !/^All cells(?: · |$)/.test(record.armLabel)) return record;
  const armLabel = record.armLabel.replace(/^All cells(?: · |$)/, '');
  const population = record.analysisScope === 'overall' ? 'Overall · all cells' : 'Cell type · ' + record.populationLabel;
  const prefix = population + ' · All cells · ';
  const label = record.label?.startsWith(prefix) ? population + ' · ' + record.label.slice(prefix.length) : record.label;
  return { ...record, armLabel, label };
}
