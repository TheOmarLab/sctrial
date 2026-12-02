import { inspectorPopulation, populationGroup } from './population-scope.js';
import { createMemberPlots } from './pathway-member-plots.js';
import { hoverNumber, nounFor } from './display-text.js';
// The two marks at each gene's angle are observed means for the two visits.
const svgNS = 'http://www.w3.org/2000/svg';
const tau = Math.PI * 2;
const visits = ['pre', 'post'];

const domainCache = new WeakMap();

function element(name, className, parent, text) {
  const el = document.createElement(name);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
}

function shape(name, parent, attributes) {
  const el = document.createElementNS(svgNS, name);
  for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
  parent.append(el);
  return el;
}

function limitFor(study, feature) {
  if (!domainCache.has(study)) domainCache.set(study, new Map());
  const saved = domainCache.get(study);
  if (!saved.has(feature)) {
    let limit = 0;
    for (const group of study.groups) {
      for (const value of group.signals?.[feature.id]?.memberMeans || []) {
        if (Number.isFinite(value)) limit = Math.max(value, limit);
      }
    }
    const step = limit > 2 ? 0.5 : limit > 1 ? 0.25 : 0.1;
    saved.set(feature, Math.max(step, Math.ceil(limit / step) * step));
  }
  return saved.get(feature);
}

function compactNumber(value) {
  if (!Number.isFinite(value)) return 'n/a';
  if (value === 0) return '0';
  return Number(value.toPrecision(4)).toString();
}

function position(cx, cy, radius, angle) {
  return { x: cx + Math.sin(angle) * radius, y: cy - Math.cos(angle) * radius };
}

function stroke(parent, a, b, className) {
  return shape('line', parent, { x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: className });
}

function circle(parent, p, r, className) {
  return shape('circle', parent, { cx: p.x, cy: p.y, r, class: className });
}

export function createPathwayScene(container, { onInspect, onLayoutChange } = {}) {
  const root = element('section', 'pw-scene', container);
  root.setAttribute('aria-label', 'Pathway member expression');
  const svg = shape('svg', root, { class: 'pw-dial', 'aria-hidden': 'true' });
  const header = element('div', 'pw-heading', root);
  element('span', 'pw-kicker', header, 'Pathway member expression');
  const heading = element('div', 'pw-title', header);
  const count = element('span', 'pw-count', header);
  const legend = element('div', 'pw-legend', root);
  const preLabel = element('span', 'pw-pre-key', legend);
  const postLabel = element('span', 'pw-post-key', legend);
  const center = element('div', 'pw-center', root);
  const gene = element('strong', 'pw-gene', center);
  const measurement = element('div', 'pw-values', center);
  const preValue = element('span', 'pw-pre-value', measurement);
  const postValue = element('span', 'pw-post-value', measurement);
  const unit = element('span', 'pw-unit', center);
  const empty = element('div', 'pw-empty', root);
  empty.hidden = true;
  const ruler = element('div', 'pw-scale', root);
  const toolbar = element('div', 'pw-picker', root);
  const previous = element('button', 'pw-prev', toolbar, '‹');
  previous.type = 'button';
  previous.setAttribute('aria-label', 'Previous pathway member');
  const menu = element('select', 'pw-menu', toolbar);
  menu.setAttribute('aria-label', 'Inspect a pathway member');
  const next = element('button', 'pw-next', toolbar, '›');
  next.type = 'button';
  next.setAttribute('aria-label', 'Next pathway member');
  const instruction = element('span', 'pw-help', toolbar, 'Explore members');
  instruction.setAttribute('aria-hidden', 'true');

  let state,
    model,
    selected,
    geometry,
    spokes = [],
    glyph,
    active,
    idKey = '';
  let pendingView = null;
  let pointerId = null;
  const abort = new AbortController();
  const options = { signal: abort.signal };
  let timer, lastProgress, lastCompare;
  let activeFilter = null;
  const plots = createMemberPlots(root, {
    onLayoutChange,
    async readSplit(studyState, feature, dimension, field) {
      const library = cachedSession;
      const filter = activeFilter;
      const data = dimension === 'participant' ? studyState.mapParticipants : await studyState.readMapFacet(field);
      if (!data?.codes || !library?.request) throw Error('No measurements are available for this grouping.');
      const rows = await library.request('scopedMembers', { members: feature.members, population: studyState.pop,
        arm: studyState.arm, codes: data.codes, split: true,
        filter: filter ? {codes: filter.codes, code: filter.code} : null });
      const byCode = new Map();
      let maximum = 0;
      for (const row of rows) {
        let group = byCode.get(row.code);
        if (!group) {
          const missing = dimension === 'participant' ? 'Missing participant ID' : 'Missing value';
          group = { id: String(row.code), label: row.code < 0 ? missing : data.labels[row.code],
            armId: studyState.arm, values: {} };
          byCode.set(row.code, group);
        }
        group.values[row.visit] = row.memberMeans;
        for (const value of row.memberMeans || []) maximum = Math.max(maximum, value);
      }
      const groups = [...byCode.values()].sort((a, b) => a.label.localeCompare(b.label, undefined, {numeric: true}));
      return {groups, maximum};
    },
    onChoose(symbol) {
      const idx = model?.entries.findIndex((e) => e.gene === symbol) ?? -1;
      if (idx >= 0) select(idx, true);
    },
    onChartChange(mode) {
      if (mode === 'radial') render();
    }
  });
  const resize = new ResizeObserver(() => render());
  resize.observe(root);

  function sector(parent, cx, cy, r0, r1, angle, halfWidth, name) {
    if (r1 <= r0) return;
    const corners = [
      [r0, -1],
      [r1, -1],
      [r1, 1],
      [r0, 1]
    ].map(([r, sign]) => position(cx, cy, r, angle + sign * halfWidth));
    shape('polygon', parent, {
      points: corners.map((p) => p.x.toFixed(2) + ',' + p.y.toFixed(2)).join(' '),
      class: name
    });
  }

  function select(idx, notify) {
    if (!model?.entries.length) return;
    const i = (idx + model.entries.length) % model.entries.length;
    if (selected === i && active === i) return;
    selected = i;
    const entry = model.entries[i];
    plots.setSelected(entry.gene);
    menu.value = entry.gene;
    gene.textContent = entry.gene;
    gene.style.setProperty(
      '--pw-gene-size',
      entry.gene.length > 9 ? '16px' : entry.gene.length > 6 ? '20px' : '26px'
    );
    preValue.textContent = compactNumber(entry.pre);
    postValue.textContent = compactNumber(entry.post);
    for (const [j, value] of [entry.pre, entry.post].entries()) {
      const el = j ? postValue : preValue;
      const label = j ? postLabel.textContent : preLabel.textContent;
      el.title = label + ' ' + (Number.isFinite(value) ? hoverNumber(value) + ' ' + model.unit : 'unavailable');
      el.setAttribute('aria-label', el.title);
    }
    center.setAttribute('aria-label', [entry.gene, preValue.title, postValue.title].join(', '));
    if (spokes[active]) spokes[active].classList.remove('pw-selected');
    if (spokes[i]) spokes[i].classList.add('pw-selected');
    active = i;
    if (glyph && geometry) {
      const { cx, cy, inner, outer } = geometry;
      const angle = (tau * i) / model.entries.length;
      glyph.setAttribute(
        'transform',
        'translate(' + cx + ' ' + cy + ') rotate(' + (angle * 180) / Math.PI + ')'
      );
      glyph.replaceChildren();
      sector(glyph, 0, 0, inner, outer, 0, (tau / model.entries.length) * 0.45, 'pw-cursor-band');
      const start = { x: 0, y: -inner + 2 },
        end = { x: 0, y: -outer - 10 };
      stroke(glyph, start, end, 'pw-cursor-ray');
      shape('path', glyph, {
        d: 'M-4 ' + (-outer - 11) + ' L0 ' + (-outer - 4) + ' L4 ' + (-outer - 11) + ' Z',
        class: 'pw-cursor-cap'
      });
      for (const [j, visit] of visits.entries()) {
        if (!Number.isFinite(entry[visit])) continue;
        const radius = inner + ((outer - inner) * entry[visit]) / model.max;
        const p = position(0, 0, radius, geometry.separation * (j ? 1 : -1));
        circle(glyph, p, 3.1, 'pw-cursor-dot pw-cursor-' + visit);
      }
    }
    if (notify && onInspect)
      onInspect({ gene: entry.gene, pre: entry.pre, post: entry.post, pathway: model.feature.id });
  }

  function setMix() {
    if (!state) return;
    const progress = Math.max(
      0,
      Math.min(1, Number.isFinite(state.progress) ? state.progress : state.visit === 'post' ? 1 : 0)
    );
    if (progress === lastProgress && state.compare === lastCompare) return;
    root.style.setProperty(
      '--pw-pre-alpha',
      state.compare ? 0.98 : (0.4 + 0.58 * (1 - progress)).toFixed(3)
    );
    root.style.setProperty('--pw-post-alpha', state.compare ? 0.98 : (0.4 + 0.58 * progress).toFixed(3));
    root.dataset.pwVisit = state.visit;
    lastProgress = progress;
    lastCompare = state.compare;
  }

  function render() {
    if (!plots.radial || !model || !root.clientWidth || !root.clientHeight) return;
    const w = root.clientWidth,
      h = root.clientHeight;
    const wide = w >= 610;
    root.classList.toggle('pw-wide', wide);
    // Leave the corners available for the surrounding app's view controls.
    const cx = wide ? w * 0.52 : w / 2;
    const top = wide ? 75 : 110,
      bottom = wide ? 43 : 48;
    const cy = (h + top - bottom) / 2;
    const outer = Math.max(
      18,
      Math.min(w * (wide ? 0.34 : 0.393), (h - top - bottom) / 2 - (wide ? 14 : 8))
    );
    const inner = Math.max(33, Math.min(wide ? 83 : 63, outer * 0.47));
    const separation = (tau / model.entries.length) * 0.16;
    geometry = { cx, cy, inner, outer, separation };
    center.style.left = cx + 'px';
    center.style.top = cy + 'px';
    center.style.width = Math.max(57, inner * 1.85) + 'px';
    center.style.setProperty('--pw-inner', inner + 'px');
    center.classList.toggle('pw-small', inner < 57);
    svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
    svg.replaceChildren();
    const scene = shape('g', svg, {});
    const guides = shape('g', scene, { class: 'pw-guides' });
    for (let j = 0; j <= 4; j++) {
      const radius = inner + ((outer - inner) * j) / 4;
      circle(guides, { x: cx, y: cy }, radius, j === 0 ? 'pw-zero' : j === 4 ? 'pw-bound' : 'pw-guide');
    }
    const activeGroup = shape('g', scene, { class: 'pw-spokes' });
    const labelGroup = shape('g', scene, { class: 'pw-labels' });
    const entries = model.entries;
    const n = entries.length;
    const labelCount = wide ? 12 : 8;
    const outside = new Set(
      Array.from({ length: labelCount }, (_, j) => Math.round(((j + 0.5) * n) / labelCount) % n)
    );
    // All gene positions stay fixed in alphabetical order for both visits.
    spokes = [];
    for (let i = 0; i < n; i++) {
      const a = (tau * i) / n;
      const major = outside.has(i);
      stroke(
        guides,
        position(cx, cy, outer + 2, a),
        position(cx, cy, outer + (major ? 8 : 4), a),
        major ? 'pw-major-tick' : 'pw-tick'
      );
      const item = shape('g', activeGroup, { 'data-pw-member': entries[i].gene });
      spokes.push(item);
      for (const [j, visit] of visits.entries()) {
        const value = entries[i][visit];
        if (!Number.isFinite(value)) continue;
        const angle = a + separation * (j ? 1 : -1);
        const end = position(cx, cy, inner + ((outer - inner) * value) / model.max, angle);
        const start = position(cx, cy, inner, angle);
        stroke(item, start, end, 'pw-spoke pw-' + visit);
        sector(
          item,
          cx,
          cy,
          inner,
          inner + ((outer - inner) * value) / model.max,
          angle,
          separation * 0.8,
          'pw-fill pw-' + visit
        );
        const size = wide ? 1.75 : 1.35;
        if (visit === 'pre') {
          shape('rect', item, {
            x: end.x - size,
            y: end.y - size,
            width: 2 * size,
            height: 2 * size,
            class: 'pw-mark pw-pre'
          });
        } else {
          circle(item, end, size, 'pw-mark pw-post');
        }
      }
      if (major) {
        const { x, y } = position(cx, cy, outer + 11, a);
        const direction = Math.sin(a);
        const anchor = Math.abs(direction) < 0.22 ? 'middle' : direction > 0 ? 'start' : 'end';
        const label = shape('text', labelGroup, {
          x,
          y: y + 3,
          'text-anchor': anchor,
          class: 'pw-member-label'
        });
        label.textContent = entries[i].gene;
      }
    }
    glyph = shape('g', scene, { class: 'pw-cursor' });
    active = undefined;
    select(selected ?? 0, false);
    ruler.textContent = 'Radial scale  0 – ' + compactNumber(model.max) + ' ' + model.unit;
    ruler.title = 'Linear scale shared by all populations, treatment arms and visits for this pathway.';
  }

  function display(nextState, feature, scopeKey, scopedGroups, focus) {
    if (!nextState?.study || !nextState.pathway) return;
    const previousStudy = state?.study;
    state = nextState;
    const key = JSON.stringify([state.arm, state.pop, state.pathway, scopeKey]);
    if (
      key === idKey &&
      previousStudy === state.study &&
      model?.feature === feature
    ) {
      plots.setState(state, model);
      setMix();
      return;
    }
    idKey = key;
    const previousGene = model?.entries[selected]?.gene;
    if (!feature?.members?.length) {
      model = null;
      plots.setState(state, null);
      svg.replaceChildren();
      header.hidden = center.hidden = toolbar.hidden = legend.hidden = ruler.hidden = true;
      empty.textContent = 'No pathway members are available for this study.';
      empty.hidden = false;
      return;
    }
    const means = new Map();
    function valuesFor(arm, visit) {
      if (scopedGroups) return scopedGroups.find(g => g.arm === arm && g.visit === visit)?.memberMeans;
      const key = arm + '|' + visit;
      if (!means.has(key)) {
        const group = populationGroup(state.study, arm, visit, state.pop, feature.id);
        means.set(key, group?.cells ? group.signals?.[feature.id]?.memberMeans : null);
      }
      return means.get(key);
    }
    const values = visits.map(visit => valuesFor(state.arm, visit));
    let limit = limitFor(state.study, feature);
    for (const group of scopedGroups || []) {
      for (const mean of group.memberMeans || []) limit = Math.max(limit, mean);
    }
    const entries = feature.members.map((gene, index) => ({
      gene,
      index,
      pre: values[0]?.[index],
      post: values[1]?.[index]
    }));
    entries.sort((a, b) => (a.gene < b.gene ? -1 : a.gene > b.gene ? 1 : 0));
    model = {
      feature,
      entries,
      max: limit, valuesFor, focus, scopeKey,
      unit: feature.memberUnit || feature.unit?.replace(/^mean member /i, '') || 'expression'
    };
    plots.setState(state, model);
    unit.textContent = model.unit;
    heading.textContent = feature.label;
    count.textContent = [focus, entries.length + ' measured ' + nounFor(entries.length, 'gene')].filter(Boolean).join(' · ');
    for (const [i, el] of [preLabel, postLabel].entries())
      el.textContent = state.study.visits.find((v) => v.id === visits[i])?.label || visits[i];
    const hasValues = entries.some((e) => Number.isFinite(e.pre) || Number.isFinite(e.post));
    header.hidden = legend.hidden = false;
    empty.hidden = hasValues;
    if (!hasValues) {
      svg.replaceChildren();
      svg.style.display = 'none';
      center.hidden = toolbar.hidden = ruler.hidden = true;
      empty.textContent = 'No member expression is available for this population at either visit' +
        (focus ? ' in ' + focus : '') + '.';
      return;
    }
    svg.style.display = '';
    center.hidden = toolbar.hidden = ruler.hidden = false;
    const preferred = [state.member, previousGene];
    selected = preferred.map((g) => entries.findIndex((e) => e.gene === g)).find((i) => i >= 0) ?? 0;
    menu.replaceChildren(...entries.map((entry) => new Option(entry.gene, entry.gene)));
    unit.title = 'Mean expression across captured cells of the selected population' + (focus ? ' in ' + focus : '');
    setMix();
    active = undefined;
    select(selected, false);
    render();
    if (pendingView) void applyPendingView();
    if (!state.reduced) {
      root.classList.remove('pw-reveal');
      void root.offsetWidth;
      root.classList.add('pw-reveal');
      clearTimeout(timer);
      timer = setTimeout(() => root.classList.remove('pw-reveal'), 480);
    }
  }

  function fromPointer(event) {
    if (!model || !geometry) return false;
    const rect = svg.getBoundingClientRect();
    const dx = event.clientX - rect.left - geometry.cx,
      dy = event.clientY - rect.top - geometry.cy;
    const radius = Math.hypot(dx, dy);
    if (radius < geometry.inner - 5 || radius > geometry.outer + 24) return false;
    const phase = (Math.atan2(dx, -dy) + tau) % tau;
    select(Math.round((phase * model.entries.length) / tau) % model.entries.length, true);
    return true;
  }
  svg.addEventListener(
    'pointerdown',
    (e) => {
      if (fromPointer(e)) {
        pointerId = e.pointerId;
        svg.setPointerCapture(pointerId);
      }
    },
    options
  );
  svg.addEventListener(
    'pointermove',
    (e) => {
      if (e.pointerType === 'mouse' || pointerId === e.pointerId) fromPointer(e);
    },
    options
  );
  svg.addEventListener(
    'lostpointercapture',
    () => {
      pointerId = null;
    },
    options
  );
  menu.addEventListener(
    'change',
    () =>
      select(
        model.entries.findIndex((e) => e.gene === menu.value),
        true
      ),
    options
  );
  menu.addEventListener(
    'keydown',
    (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        select(selected + (e.key === 'ArrowLeft' ? -1 : 1), true);
      }
    },
    options
  );
  previous.addEventListener('click', () => select(selected - 1, true), options);
  next.addEventListener('click', () => select(selected + 1, true), options);
  function selectGene(symbol) {
    const idx = model?.entries.findIndex((e) => e.gene === symbol) ?? -1;
    if (idx < 0) return false;
    select(idx, false);
    return true;
  }
  // Keep one reader operation in flight. Fast changes on the participant selector leave only the
  // last requested scope waiting, and the completed read can never paint an earlier selection.
  let latest = null, reading = null, lastStatus = '', cachedSession = null;
  const readings = new Map();
  function showStatus(request, message, retry = false) {
    const signature = JSON.stringify([request.key, message, retry]);
    if (lastStatus === signature) return;
    lastStatus = signature;
    state = request.state;
    model = null;
    idKey = '';
    plots.setState(state, null);
    svg.replaceChildren();
    svg.style.display = 'none';
    header.hidden = center.hidden = toolbar.hidden = legend.hidden = ruler.hidden = true;
    empty.hidden = false;
    empty.textContent = message;
    if (retry) {
      const button = element('button', 'pw-retry', empty, 'Retry measurement');
      button.type = 'button';
      button.onclick = () => {
        readings.delete(request.key);
        if (latest?.key === request.key) showFocused();
      };
    }
  }
  function showFocused() {
    const request = latest;
    if (!request) return;
    const hit = readings.get(request.key);
    if (hit?.feature === request.feature) {
      if (hit.error) showStatus(request, hit.error, true);
      else if (!hit.groups.some(g => g.arm === request.state.arm && g.cells > 0)) {
        const population = inspectorPopulation(request.state.study, request.state.pop)?.label;
        showStatus(request, 'No cells of ' + population + ' at either visit in ' + request.label + '.');
      } else {
        lastStatus = '';
        display(request.state, request.feature, request.key, hit.groups, request.label);
      }
      return;
    }
    if (!request.library?.request || !request.scope.codes) {
      showStatus(request, 'Member expression is unavailable until this grouping and its source matrix are loaded.');
      return;
    }
    showStatus(request, 'Reading pathway member expression for ' + request.label + '…');
    if (reading) return;
    reading = request;
    const {key, library, feature, scope} = request;
    Promise.resolve().then(() => library.request('scopedMembers', {
      members: feature.members, population: request.state.pop, codes: scope.codes, code: scope.code
    })).then(groups => {
      if (cachedSession === library) readings.set(key, {feature, groups});
    }).catch(err => {
      if (cachedSession === library) readings.set(key, {feature, error: err.message || 'The scoped measurement could not be read.'});
    }).finally(() => {
      reading = null;
      while (readings.size > 12) readings.delete(readings.keys().next().value);
      showFocused();
    });
  }
  function suspend() {
    latest = null;
    lastStatus = '';
  }
  function setState(s, scope = null, library = null) {
    if (!s?.study || !s.pathway) { suspend(); return; }
    if (cachedSession !== library) { suspend(); readings.clear(); cachedSession = library; }
    activeFilter = scope;
    const feature = s.study.features.find(f => f.id === s.pathway && f.kind === 'pathway');
    if (!scope || !feature?.members?.length) {
      suspend();
      display(s, feature, '', null, '');
      return;
    }
    const key = JSON.stringify([s.pathway, s.pop, scope.kind, scope.field, scope.code]);
    const label = [scope.field || (scope.kind === 'participant' || scope.kind === 'participants' ? 'Participant' : ''),
      scope.label].filter(Boolean).join(' · ');
    latest = {state: s, scope, feature, library, key, label};
    showFocused();
  }
  async function applyPendingView() {
    if (!pendingView || !model) return;
    const saved = pendingView;
    pendingView = null;
    if (saved.pathway && saved.pathway !== model.feature.id) return;
    if (saved.member) selectGene(saved.member);
    await plots.restore(saved);
  }
  return {
    setState, suspend,
    snapshot() {
      if (pendingView) return { ...pendingView };
      if (!state?.pathway) return null;
      return { ...plots.snapshot(), pathway: state.pathway, member: model?.entries[selected]?.gene ?? state.member ?? null };
    },
    async restore(saved) {
      if (!saved || typeof saved !== 'object') return;
      pendingView = { ...saved };
      await applyPendingView();
    },
    reset() {
      pendingView = null;
      suspend();
      state = model = null;
      idKey = '';
    },
    getLayout: plots.getLayout, setLayout: plots.setLayout,
    selectGene,
    destroy() {
      suspend();
      readings.clear();
      cachedSession = null;
      clearTimeout(timer);
      resize.disconnect();
      abort.abort();
      root.remove();
    }
  };
}
