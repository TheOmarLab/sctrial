import { populationGroup } from './population-scope.js';
// The full cohort remains available in Study overview. These counts describe
// the active map, including cells with missing participant annotations.
let previous;
function visiblePeople(state, groups) {
  const visible = state.visiblePopulations;
  if (!visible) return groups[0].totalParticipants;
  if (visible.size === 1) return groups.find((g) => visible.has(g.population))?.participants ?? null;
  if (state.demo) {
    const people = new Set();
    for (const g of groups)
      if (visible.has(g.population)) {
        // The example stores every paired participant in the same order in
        // each population within an arm, including observed zero counts.
        g.participantPairs.forEach((pair, i) => {
          if (pair[state.visit].cells > 0) people.add(i);
        });
      }
    return people.size;
  }
  if (!state.mapParticipants) return null;
  const { study, arm, mapParticipants, points } = state;
  if (previous?.points === points && previous.visible === visible && previous.arm === arm)
    return previous.counts[state.visit];
  const width = study.map.categoryBytes || 1;
  const data = new DataView(points);
  const read = { 1: 'getUint8', 2: 'getUint16', 4: 'getUint32' }[width];
  const armIndex = study.arms.findIndex((group) => group.id === arm);
  const keep = study.populations.map((p) => visible.has(p.id));
  const people = [new Set(), new Set()];
  for (let i = 0; i < study.map.rows; i++) {
    const pos = i * study.map.stride;
    const person = mapParticipants.codes[i];
    if (person < 0 || !keep[data[read](pos + 4, true)]) continue;
    if (armIndex && data[read](pos + 4 + width, true) !== armIndex) continue;
    people[data.getUint8(pos + 4 + 2 * width)].add(person);
  }
  const counts = { pre: people[0].size, post: people[1].size };
  previous = { points, visible, arm, counts };
  return counts[state.visit];
}

export function viewSummary(state, panel) {
  const visit = panel?.visit ?? state.visit;
  const arm = panel?.arm ?? state.arm;
  const groupLabel = state.study.arms.find((a) => a.id === arm).label;
  const custom = panel && ['participants', 'fieldValues'].includes(panel.facetKind);
  const parts = [groupLabel];
  if (custom) parts.push(panel.field || 'Participant', panel.facetLabel);
  if (panel?.browseGroup && panel.mode !== 'single') parts.push(panel.browseGroup.field || 'Participant', panel.browseGroup.label);
  const label = parts.filter(Boolean).join(' · ');
  const subtitle = state.study.visits.find((v) => v.id === visit).label;
  const groups = state.study.groups.filter((g) => g.arm === arm && g.visit === visit);
  const selected = populationGroup(state.study, arm, visit, state.pop);
  if (panel) return { visit, arm, label, subtitle, ...panel[visit] };
  const visibleCells = state.visiblePopulations
    ? groups.reduce((n, g) => n + (state.visiblePopulations.has(g.population) ? g.cells : 0), 0)
    : selected.totalCells;
  return {
    visit,
    arm,
    label,
    subtitle,
    visibleCells,
    visibleParticipants: visiblePeople(state, groups),
    cells: selected.cells,
    totalCells: selected.totalCells,
    fraction: selected.fraction,
    participants: selected.participants,
    totalParticipants: selected.totalParticipants
  };
}

export function resetViewSummary() {
  previous = null;
}
