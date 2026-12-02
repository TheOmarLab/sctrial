import { ALL_CELL_TYPES, populationGroup } from './population-scope.js';
import { nounFor } from './display-text.js';
// Row indices in the map, participant codes, annotation codes and exact feature
// values all follow the two selected visits in original H5AD observation order.
const visits = ['pre', 'post'];
const count = new Intl.NumberFormat('en-US');
const signalFormat = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 4 });
const percentFormat = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 2 });
const present = Number.isFinite;

function stratum(nPopulations) {
  return {
    totalCells: 0,
    visibleCells: 0,
    cells: 0,
    fraction: null,
    populationCounts: Array(nPopulations).fill(0),
    mean: null,
    detected: null,
    participants: null,
    totalParticipants: null,
    visibleParticipants: null,
    missingParticipantCells: null,
    populationMissingParticipantCells: null
  };
}

function accumulator() {
  return {
    totalPeople: new Set(),
    populationPeople: new Set(),
    visiblePeople: new Set(),
    missing: 0,
    populationMissing: 0,
    measured: 0,
    positive: 0,
    sum: 0,
    correction: 0
  };
}

function addMeasurement(acc, value) {
  if (!present(value)) return;
  // Keep the low-order bits when a high-expressing cell follows many small values.
  const next = acc.sum + value;
  acc.correction += Math.abs(acc.sum) >= Math.abs(value) ? acc.sum - next + value : value - next + acc.sum;
  acc.sum = next;
  acc.measured++;
  if (value > 0) acc.positive++;
}

function overlap(a, b) {
  let n = 0;
  for (const key of a) if (b.has(key)) n++;
  return n;
}

// The bundled study builder iterates the same sorted participant roster for
// every population. Require the complete roster before counting its union.
function visibleFromPairs(study, arm, visit, visible, expected) {
  const groups = study.groups.filter((g) => g.arm === arm && g.visit === visit);
  if (!groups.length || groups.some((g) => g.participantPairs?.length !== expected)) return null;
  const people = new Set();
  for (const group of groups) {
    const i = study.populations.findIndex((p) => p.id === group.population);
    if (!visible[i]) continue;
    group.participantPairs.forEach((pair, index) => {
      if (pair[visit].cells > 0) people.add(index);
    });
  }
  return people.size;
}

function groupReference(group, feature) {
  if (!group) return null;
  const signal = feature && group.signals?.[feature.id];
  return {
    cells: group.cells,
    totalCells: group.totalCells,
    fraction: group.fraction,
    mean: present(signal?.mean) ? signal.mean : null,
    // The group summaries store exact zeros. Only a nonnegative measurement
    // domain allows this complement to be interpreted as strictly positive.
    detected:
      signal && feature.domain?.[0] >= 0 && Number.isSafeInteger(signal.zeros)
        ? group.cells - signal.zeros
        : null
  };
}

export function collectPanelEvidence(
  state,
  data,
  {
    mode,
    field,
    kind,
    codes,
    facets,
    exactValues = null,
    filter = null,
    measurementPending = false,
    measurementError = null
  }
) {
  const { study } = state;
  const n = study.map.rows;
  if (
    data.visit.length !== n ||
    data.arm.length !== n ||
    data.pop.length !== n ||
    (codes && codes.length !== n) ||
    (filter && filter.codes.length !== n) ||
    (exactValues && exactValues.length !== n)
  )
    throw Error('Panel measurements and map rows are not aligned.');
  const personCodes = state.mapParticipants?.codes || null;
  if (personCodes && personCodes.length !== n) throw Error('Participant codes and map rows are not aligned.');
  const pop = study.populations.findIndex((p) => p.id === state.pop);
  const arm = study.arms.findIndex((a) => a.id === state.arm);
  const all = state.pop === ALL_CELL_TYPES;
  if ((!all && pop < 0) || arm < 0) throw Error('The selected population or group is absent from this study.');
  const visible = study.populations.map(
    (p) => !state.visiblePopulations || state.visiblePopulations.has(p.id)
  );
  const featureId =
    state.layer === 'expression' ? state.gene : state.layer === 'pathway' ? state.pathway : null;
  const feature = featureId ? study.features.find((f) => f.id === featureId) || null : null;
  const byIndex = new Map();
  const results = new Map();
  for (const facet of facets) {
    const index = Number(facet?.id ?? 0);
    const panelArm = kind === 'arms' ? study.arms[index] : study.arms[arm];
    const scopeLabel =
      kind === 'fieldValues'
        ? field + ' · ' + facet.label
        : kind === 'participants'
          ? index < 0
            ? 'Missing participant ID'
            : 'Participant · ' + facet.label
          : panelArm.label;
    const pair = {
      mode,
      field: field || '',
      facetKind: kind || null,
      facetId: facet?.id ?? null,
      facetLabel: facet?.label || null,
      scopeLabel,
      arm: panelArm.id,
      armLabel: panelArm.label,
      population: state.pop,
      signal: feature,
      measurementPending,
      measurementError,
      pairedParticipants: null,
      pairedPopulationParticipants: null,
      pre: stratum(study.populations.length),
      post: stratum(study.populations.length)
    };
    results.set(index, pair);
    byIndex.set(index, { ends: [pair.pre, pair.post], acc: [accumulator(), accumulator()] });
  }
  for (let row = 0; row < n; row++) {
    if ((arm > 0 && data.arm[row] !== arm) || (filter && filter.codes[row] !== filter.code)) continue;
    const bucket = byIndex.get(codes ? codes[row] : 0);
    if (!bucket) continue;
    const v = data.visit[row],
      p = data.pop[row];
    const end = bucket.ends[v],
      acc = bucket.acc[v];
    end.totalCells++;
    end.populationCounts[p]++;
    if (visible[p]) end.visibleCells++;
    if (all || p === pop) {
      end.cells++;
      if (exactValues && feature) addMeasurement(acc, exactValues[row]);
    }
    if (personCodes) {
      const person = personCodes[row];
      if (person >= 0) {
        acc.totalPeople.add(person);
        if (visible[p]) acc.visiblePeople.add(person);
        if (all || p === pop) acc.populationPeople.add(person);
      } else {
        acc.missing++;
        if (all || p === pop) acc.populationMissing++;
      }
    }
  }
  for (const [index, pair] of results) {
    const { ends, acc } = byIndex.get(index);
    const sameScope = !filter && (!kind || kind === 'arms');
    for (const [v, end] of ends.entries()) {
      const a = acc[v];
      const group = populationGroup(study, pair.arm, visits[v], state.pop, feature?.id);
      end.reference = groupReference(group, feature);
      end.fraction = end.totalCells ? end.cells / end.totalCells : null;
      if (feature && exactValues && a.measured === end.cells) {
        end.mean = end.cells ? (a.sum + a.correction) / end.cells : null;
        end.detected = a.positive;
      } else if (sameScope && end.reference) {
        end.mean = end.reference.mean;
        end.detected = end.reference.detected;
      }
      if (personCodes) {
        end.totalParticipants = a.totalPeople.size;
        end.participants = a.populationPeople.size;
        end.visibleParticipants = a.visiblePeople.size;
        end.missingParticipantCells = a.missing;
        end.populationMissingParticipantCells = a.populationMissing;
      } else if (study.study.mapping?.participant && study.study.participants === 0) {
        end.totalParticipants = end.participants = end.visibleParticipants = 0;
        end.missingParticipantCells = end.totalCells;
        end.populationMissingParticipantCells = end.cells;
      } else if (sameScope && group && Number.isSafeInteger(group.totalParticipants)) {
        end.totalParticipants = group.totalParticipants;
        end.participants = group.participants;
        end.visibleParticipants = visibleFromPairs(
          study,
          pair.arm,
          visits[v],
          visible,
          group.totalParticipants
        );
        if (group.participantPairs?.length === group.totalParticipants) {
          pair.pairedParticipants = group.participantPairs.length;
          pair.pairedPopulationParticipants = group.participantPairs.filter(
            (p) => p.pre.cells && p.post.cells
          ).length;
        }
      }
    }
    if (personCodes) {
      pair.pairedParticipants = overlap(acc[0].totalPeople, acc[1].totalPeople);
      pair.pairedPopulationParticipants = overlap(acc[0].populationPeople, acc[1].populationPeople);
    }
  }
  return results;
}

const node = (name, cls, text) => {
  const e = document.createElement(name);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
function fact(label, value, key, raw) {
  const row = node('div');
  row.append(node('dt', '', label));
  const dd = node('dd', '', value);
  dd.dataset.pe = key;
  if (present(raw)) dd.dataset.value = String(raw);
  row.append(dd);
  return row;
}
function format(value, fraction = false) {
  if (!present(value)) return 'Unavailable';
  if (fraction && value > 0 && value < 0.0001) return '<0.01%';
  return fraction ? percentFormat.format(value) : signalFormat.format(value);
}
// A panel that holds one participant shows that participant's own change.
const poolsParticipants = (panel) => visits.some((v) => panel[v].totalParticipants > 1);
function changeText(pre, post, fraction) {
  if (!present(pre) || !present(post)) return 'Unavailable';
  const delta = post - pre;
  if (delta === 0) return fraction ? '0 pp' : '0';
  return (
    (delta > 0 ? '+' : '−') +
    signalFormat.format(Math.abs(delta) * (fraction ? 100 : 1)) +
    (fraction ? ' pp' : '')
  );
}

function addChart(section, state, panel) {
  const fraction = state.layer === 'composition';
  const key = fraction ? 'fraction' : 'mean';
  const lines = visits.map((v) => ({
    id: v,
    label: state.study.visits.find((x) => x.id === v).label,
    panel: panel[v][key],
    reference: panel[v].reference?.[key]
  }));
  const finiteValues = lines.flatMap((l) => [l.panel, l.reference]).filter(present);
  const lo = Math.min(0, ...finiteValues),
    hi = Math.max(0, ...finiteValues);
  const position = (x) => (hi === lo ? 0 : (100 * (x - lo)) / (hi - lo));
  const figure = node('figure', 'pe-chart');
  const caption = node('figcaption');
  const main = node('span', 'pe-chart-label', 'Selected panel');
  const reference = node('span', 'pe-reference-label', panel.armLabel);
  caption.append(main, reference);
  figure.append(caption);
  for (const line of lines) {
    const row = node('div', 'pe-chart-row');
    row.dataset.peVisit = line.id;
    if (line.id === panel.visit) row.classList.add('is-current');
    const label = node('div', 'pe-row-title');
    const title = node('span', '', line.label);
    if (line.id === panel.visit) title.append(node('small', 'pe-selected', 'Selected'));
    label.append(title);
    const reading = !fraction && !present(line.panel) && panel[line.id].cells && panel.measurementPending;
    const amount = node('strong', '', reading ? 'Reading…' : format(line.panel, fraction));
    amount.dataset.pe = key;
    if (present(line.panel)) amount.dataset.value = String(line.panel);
    label.append(amount);
    const track = node('div', 'pe-track');
    track.setAttribute('aria-hidden', 'true');
    if (present(line.panel)) {
      const mark = node('i', 'pe-measure');
      mark.style.setProperty('--start', Math.min(position(line.panel), position(0)) + '%');
      mark.style.setProperty('--length', Math.abs(position(line.panel) - position(0)) + '%');
      track.append(mark);
      const endpoint = node('i', 'pe-dot');
      endpoint.style.left = position(line.panel) + '%';
      track.append(endpoint);
    }
    if (present(line.reference)) {
      const mark = node('i', 'pe-reference-mark');
      mark.style.left = position(line.reference) + '%';
      track.append(mark);
    }
    const detail = node('div', 'pe-row-detail');
    if (fraction) detail.append(node('small', 'ev-denominator',
      count.format(panel[line.id].cells) + ' of ' + count.format(panel[line.id].totalCells) + ' captured cells'));
    const ref = node(
      'small',
      'pe-reference-value',
      panel.armLabel + ' · ' + format(line.reference, fraction)
    );
    ref.dataset.pe = 'reference';
    if (present(line.reference)) ref.dataset.value = String(line.reference);
    detail.append(ref);
    row.append(label, track, detail);
    figure.append(row);
  }
  section.append(figure);
  const d = node('div', 'pe-change');
  const unit = fraction ? '' : panel.signal?.unit || '';
  const delta = changeText(lines[0].panel, lines[1].panel, fraction);
  d.append(
    node('span', '', lines[1].label + ' minus ' + lines[0].label + (poolsParticipants(panel) ? ', pooled cells' : ''))
  );
  const value = node('strong', '', delta + (unit && delta !== 'Unavailable' ? ' ' + unit : ''));
  value.dataset.pe = 'change';
  if (present(lines[0].panel) && present(lines[1].panel))
    value.dataset.value = String((lines[1].panel - lines[0].panel) * (fraction ? 100 : 1));
  d.append(value);
  section.append(d);
}

function addCounts(section, state, panel) {
  const area = node('div', 'pe-visit-counts');
  for (const v of visits) {
    const end = panel[v],
      part = node('section', 'pe-count-card');
    part.dataset.peVisit = v;
    part.append(node('h4', '', state.study.visits.find((x) => x.id === v).label));
    const list = node('dl');
    list.append(
      fact('Population cells', count.format(end.cells), 'cells', end.cells),
      fact('All panel cells', count.format(end.totalCells), 'totalCells', end.totalCells)
    );
    if (end.totalParticipants !== null) {
      list.append(
        fact(
          'Participants with population',
          count.format(end.participants),
          'participants',
          end.participants
        ),
        fact(
          'All participants',
          count.format(end.totalParticipants),
          'totalParticipants',
          end.totalParticipants
        )
      );
      if (end.missingParticipantCells)
        list.append(
          fact(
            'Cells without participant ID',
            count.format(end.missingParticipantCells),
            'missingParticipantCells',
            end.missingParticipantCells
          )
        );
    }
    if (state.layer !== 'composition' && present(end.detected)) {
      const positive = end.cells ? count.format(end.detected) + ' / ' + count.format(end.cells) : '0 cells';
      list.append(
        fact(
          state.layer === 'expression' ? 'Expression > 0' : 'Score > 0',
          positive,
          'detected',
          end.detected
        )
      );
    }
    part.append(list);
    if (!end.totalCells || !end.cells) {
      part.append(
        node('p', 'pe-empty', end.totalCells ? 'No cells of this population.' : 'No cells at this visit.')
      );
    }
    area.append(part);
  }
  section.append(area);
}

function featureSelector(state, panel, onChange) {
  const kind = state.layer === 'pathway' ? 'pathway' : 'gene';
  const choices = state.study.features.filter((f) => f.kind === kind);
  if (!choices.length) return null;
  const label = node('label', 'ev-select');
  const title = kind === 'gene' ? 'Gene' : 'Pathway';
  label.append(node('span', '', title));
  const select = node('select');
  select.setAttribute('aria-label', title);
  select.dataset.evSelect = kind;
  label.append(select);
  if (state.selectedFeatures) {
    state.selectedFeatures.attach(select, kind, state[kind], (field, id) => onChange({ [field]: id }), 'panel');
  } else {
    for (const f of choices) select.add(new Option(f.label || f.id, f.id));
    select.value = panel.signal?.id || '';
    select.onchange = () => onChange({ [kind]: select.value });
  }
  return label;
}

export function renderPanelEvidence(element, state, panel, onChange = () => {}) {
  const previousFocus = element.contains(document.activeElement) && document.activeElement.dataset.evSelect;
  const section = node('section', 'pe-inspector');
  element.classList.add('ev-panel');
  section.dataset.pe = 'inspector';
  section.dataset.peLayer = state.layer;
  section.dataset.peVisit = panel.visit;
  section.setAttribute('aria-label', 'Selected map panel evidence');
  const fraction = state.layer === 'composition';
  if (!fraction) {
    const chooser = featureSelector(state, panel, onChange);
    if (chooser) section.append(chooser);
  }
  section.append(
    node(
      'h2',
      '',
      fraction ? (state.pop === ALL_CELL_TYPES ? 'Captured cells' : 'Cell fraction') : state.layer === 'expression' ? 'Mean expression' : 'Mean gene set score'
    )
  );
  const sub = node('p', 'pe-scope', panel.scopeLabel);
  sub.dataset.pe = 'scope';
  section.append(sub);
  if ((fraction && state.pop !== ALL_CELL_TYPES) || panel.signal) {
    if (!fraction) {
      section.append(node('p', 'pe-unit', panel.signal.label + ' · ' + panel.signal.unit));
    }
    addChart(section, state, panel);
  }
  if (!fraction && panel.measurementError) {
    const issue = node(
      'p',
      'pe-empty',
      'The source measurement could not be read. ' + panel.measurementError
    );
    issue.setAttribute('role', 'status');
    section.append(issue);
  }
  addCounts(section, state, panel);
  if (panel.pairedParticipants !== null) {
    const np = panel.pairedParticipants,
      nc = panel.pairedPopulationParticipants;
    const note = node(
      'p',
      'pe-note',
      count.format(np) +
        ' ' +
        (np === 1 ? 'participant was' : 'participants were') +
        ' observed in this panel at both visits. ' +
        count.format(nc) +
        ' had this cell type at both visits.'
    );
    note.dataset.pe = 'pairedParticipants';
    section.append(note);
  }
  if (((fraction && state.pop !== ALL_CELL_TYPES) || panel.signal) && poolsParticipants(panel)) {
    const basis = node(
      'p',
      'pe-note',
      'Pooled across cells' +
        (fraction ? ', in percentage points (pp)' : '') +
        ': participants with more cells weigh more. '
    );
    basis.dataset.pe = 'pooled';
    const open = node('button', '', 'Participant-level estimate');
    open.type = 'button';
    open.dataset.openParticipants = '';
    basis.append(open);
    section.append(basis);
  }
  if (!fraction && panel.signal) {
    const members = panel.signal.memberCount ?? panel.signal.members?.length ?? 0;
    const detail = node('details', 'pe-method');
    detail.append(node('summary', '', 'Measurement'));
    detail.append(
      node(
        'p',
        '',
        state.layer === 'pathway'
          ? 'Each cell contributes the mean expression of its ' +
              count.format(members) +
              ' measured set ' +
              nounFor(members, 'member') +
              '. Visit means weight every captured cell of the selected type equally.'
          : 'Visit means include every captured cell of the selected type, including cells with zero expression.'
      )
    );
    section.append(detail);
  }
  element.replaceChildren(section);
  if (previousFocus) section.querySelector('[data-ev-select]')?.focus({ preventScroll: true });
}
