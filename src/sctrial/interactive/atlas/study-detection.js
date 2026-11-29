// Propose roles by explicit column names. Outcome and sample labels can be present in the same frame.
const candidates = {
  population: [
    'cell_type',
    'celltype',
    'cell_type_label',
    'cell_type_major',
    'major_cell_type',
    'cell_type_published',
    'cell_annotation',
    'celltype_annotation',
    'population',
    'annotation',
    'leiden',
    'louvain',
    'cluster'
  ],
  visit: [
    'visit',
    'timepoint',
    'time_point',
    'visit_label',
    'visit_id',
    'collection_time',
    'sampling_time',
    'timepoint_label',
    'treatment_timepoint',
    'week',
    'day',
    'time'
  ],
  participant: [
    'participant_id',
    'patient_id',
    'donor_id',
    'subject_id',
    'individual_id',
    'participant',
    'patient',
    'donor',
    'subject',
    'individual'
  ],
  arm: ['treatment_arm', 'study_arm', 'trial_arm', 'randomization_arm', 'arm']
};
export const roles = Object.keys(candidates);
const key = (name) =>
  String(name)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
export function technicalColumn(name) {
  return /^(unnamed\s*:\s*\d+(?:\.\d+)?|(?:level_)?_?index(?:_\d+)?|level_\d+|raw file|processed data file)\s*$/i.test(
    name
  );
}
export function detectRoles(columns) {
  const byName = new Map(columns.map(({ name }) => [key(name), name]));
  return Object.fromEntries(
    roles.map((role) => [role, candidates[role].map((label) => byName.get(key(label))).find(Boolean) || ''])
  );
}
const reference =
  /^(?:pre|baseline|base|pre[-_ ]?(?:treatment|therapy|dose|intervention)|before(?:[-_ ]?(?:treatment|therapy))?|screening|t0)$/i;
const comparison =
  /^(?:post|post[-_ ]?(?:treatment|therapy|dose|intervention)|follow[-_ ]?up|on[-_ ]?(?:treatment|therapy)|after(?:[-_ ]?(?:treatment|therapy))?)$/i;
function ordinal(value) {
  const label = String(value).trim();
  if (/^[+-]?\d+(?:\.\d+)?$/.test(label)) return { unit: '', value: Number(label) };
  if (/^\d{4}-\d{2}-\d{2}$/.test(label) && Number.isFinite(Date.parse(label))) {
    return { unit: 'date', value: Date.parse(label) };
  }
  const match = label.match(
    /^(day|d|week|wk|month|mo|year|yr|visit|v|timepoint|t)[ _]*([+-]?\d+(?:\.\d+)?)$/i
  );
  if (!match) return null;
  const unit = (match[1] || '').toLowerCase();
  return {
    unit: { d: 'day', wk: 'week', mo: 'month', yr: 'year', v: 'visit', t: 'timepoint' }[unit] || unit,
    value: Number(match[2])
  };
}
export function detectVisits(levels) {
  const values = [...new Set(levels.map(String))];
  const before = values.find((name) => reference.test(name.trim()));
  const others = values.filter((name) => name !== before);
  const after =
    others.find((name) => comparison.test(name.trim())) ||
    others.find((name) => /^early[ _-]?(?:post|follow[ _-]?up|on[ _-]?treatment)$/i.test(name.trim()));
  const sequence = (before ? others : values).map((label) => ({ label, order: ordinal(label) }));
  const ordered =
    sequence.length && sequence.every((row) => row.order && row.order.unit === sequence[0].order.unit)
      ? sequence.sort((a, b) => a.order.value - b.order.value).map((row) => row.label)
      : [];
  if (before)
    return { baseline: before, followup: after || ordered[0] || (others.length === 1 ? others[0] : '') };
  if (ordered.length >= 2) return { baseline: ordered[0], followup: ordered[1] };
  if (after && others.length === 2)
    return { baseline: others.find((name) => name !== after), followup: after };
  return { baseline: '', followup: '' };
}
export function matrixDefaults(layers) {
  const preference = [
    'layers/log1p_tpm',
    'layers/log1p_norm',
    'layers/log1p',
    'layers/tpm',
    'X',
    'layers/counts',
    'raw/X'
  ];
  return (
    preference
      .map((id) => layers.find((layer) => layer.id.toLowerCase() === id.toLowerCase()))
      .find(Boolean) || layers[0]
  );
}
export function scaleFor(id) {
  const layer = (id || '').toLowerCase();
  if (layer === 'layers/log1p_tpm') return 'log1p_tpm';
  if (layer === 'layers/tpm') return 'tpm';
  if (layer === 'layers/counts') return 'counts';
  if (['layers/log1p_norm', 'layers/log1p'].includes(layer)) return 'log1p';
  return 'as_is';
}
export function speciesFor(levels) {
  const names = [...new Set(levels.map(key))];
  if (names.length !== 1) return '';
  return (
    {
      homosapiens: 'Hs',
      human: 'Hs',
      9606: 'Hs',
      ncbitaxon9606: 'Hs',
      musmusculus: 'Mm',
      mouse: 'Mm',
      10090: 'Mm',
      ncbitaxon10090: 'Mm'
    }[names[0]] || ''
  );
}
