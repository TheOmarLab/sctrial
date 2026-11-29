const svgNS = 'http://www.w3.org/2000/svg';
const nf = new Intl.NumberFormat('en-US');
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function shape(tag, parent, attrs) {
  const n = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  parent.append(n);
  return n;
}
function button(text, fn) {
  const b = node('button', text);
  b.type = 'button';
  b.onclick = fn;
  return b;
}
function value(v) {
  return Number.isFinite(v) ? Number(v.toPrecision(3)).toString() : 'Unavailable';
}
function tint(n, max) {
  const t = max > 0 ? n / max : 0,
    start = [22, 37, 49],
    end = [101, 232, 188];
  return 'rgb(' + start.map((v, i) => Math.round(v + (end[i] - v) * t)).join(',') + ')';
}

export function createMemberPlots(root, { onChoose, onChartChange }) {
  const tool = node('div', null, 'pw-plot-controls');
  root.append(tool);
  const inputs = (text, label, options) => {
    const l = node('label', text),
      s = node('select');
    s.setAttribute('aria-label', label);
    for (const [v, t] of options) s.append(new Option(t, v));
    l.append(s);
    tool.append(l);
    return s;
  };
  const chart = inputs('Chart', 'Pathway member chart', [
    ['heatmap', 'Heatmap'],
    ['dots', 'Visit dot plot'],
    ['radial', 'Radial plot']
  ]);
  const split = inputs('Split by', 'Split pathway members by', [
    ['visit', 'Visit'],
    ['arm', 'Study group'],
    ['armVisit', 'Study group × visit']
  ]);
  const host = node('section', null, 'pw-matrix');
  host.setAttribute('aria-label', 'Mapped pathway member measurements');
  root.append(host);
  const title = node('h3'),
    scope = node('div', null, 'pw-matrix-scope'),
    legend = node('div', null, 'pw-matrix-key');
  const controls = node('div', null, 'pw-matrix-tools'),
    input = node('input');
  input.type = 'search';
  input.placeholder = 'Find a member';
  input.setAttribute('aria-label', 'Find a pathway member');
  const pages = node('div', null, 'pw-matrix-pages');
  const prev = button('‹', () => {
      genePage--;
      paint();
    }),
    next = button('›', () => {
      genePage++;
      paint();
    }),
    range = node('span');
  prev.setAttribute('aria-label', 'Previous member rows');
  next.setAttribute('aria-label', 'Next member rows');
  pages.append(prev, range, next);
  controls.append(input, pages);
  const groupPages = node('div', null, 'pw-matrix-pages');
  const gPrev = button('‹', () => {
      groupPage--;
      paint();
    }),
    gNext = button('›', () => {
      groupPage++;
      paint();
    }),
    groupRange = node('span');
  gPrev.setAttribute('aria-label', 'Previous study groups');
  gNext.setAttribute('aria-label', 'Next study groups');
  groupPages.append(gPrev, groupRange, gNext);
  controls.append(groupPages);
  const grid = node('div', null, 'pw-matrix-scroll'),
    caption = node('p', null, 'pw-matrix-caption');
  const readout = node('output', null, 'pw-selected-values');
  readout.setAttribute('aria-label', 'Inspected member measurements');
  host.append(title, scope, controls, legend, grid, readout, caption);
  const inspect = node('select');
  inspect.setAttribute('aria-label', 'Inspect a member across radial plots');
  controls.append(inspect);
  inspect.hidden = true;
  inspect.onchange = () => {
    onChoose(inspect.value);
    setSelected(inspect.value);
  };
  let drawnColumns = [];
  const radial = () => chart.value === 'radial' && split.value === 'visit';
  let state,
    model,
    genePage = 0,
    groupPage = 0,
    selected = '',
    key = '',
    previousModel;
  function groups() {
    const arms = state.study.arms,
      active = arms.find((a) => a.id === state.arm) || arms[0];
    return split.value === 'visit' || active !== arms[0] || arms.length === 1 ? [active] : arms.slice(1);
  }
  function readValues(arm, visit) {
    const group = state.study.groups.find(
      (g) => g.population === state.pop && g.arm === arm.id && g.visit === visit.id
    );
    return group?.cells ? group.signals?.[model.feature.id]?.memberMeans : null;
  }
  function setSelected(gene) {
    selected = gene || '';
    if (!inspect.hidden) inspect.value = selected;
    numericReadout();
    for (const b of host.querySelectorAll('[data-pw-gene]'))
      b.setAttribute('aria-pressed', String(b.dataset.pwGene === selected));
  }
  function markGene(gene) {
    const b = button(gene, () => {
      selected = gene;
      onChoose(gene);
      setSelected(gene);
    });
    b.dataset.pwGene = gene;
    b.setAttribute('aria-pressed', String(selected === gene));
    return b;
  }
  function heatCell(vals, col, entry, max) {
    const n = vals?.[entry.index],
      c = node('td');
    c.dataset.pwValue = Number.isFinite(n) ? String(n) : '';
    c.dataset.visit = col.visit.id;
    c.dataset.arm = col.arm.id;
    if (Number.isFinite(n)) {
      c.style.background = tint(n, max);
      if (n / max > 0.56) c.style.color = '#08201b';
    } else c.className = 'pw-missing';
    c.textContent = value(n);
    c.title =
      entry.gene +
      ' · ' +
      col.arm.label +
      ' · ' +
      col.visit.label +
      ' · ' +
      (Number.isFinite(n) ? String(n) + ' ' + model.unit : 'Unavailable');
    return c;
  }
  function dots(columns, entry, max) {
    const c = node('td', null, 'pw-dot-cell'),
      svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('aria-hidden', 'true');
    c.append(svg);
    const labels = [];
    const data = columns.map(({ arm, visit, values }) => {
      const n = values?.[entry.index];
      labels.push(visit.label + ' ' + value(n));
      return { visit, arm, n, x: 4 + (Number.isFinite(n) ? n / max : 0) * 92 + '%' };
    });
    shape('line', svg, { x1: '4%', x2: '96%', y1: 11, y2: 11, stroke: '#40545d' });
    if (data.length === 2 && data.every((d) => Number.isFinite(d.n)))
      shape('line', svg, {
        x1: data[0].x,
        x2: data[1].x,
        y1: 11,
        y2: 11,
        stroke: '#b2c9c7',
        'stroke-width': 2
      });
    // Hollow reference, solid comparison. Both remain distinguishable at equal values.
    for (const d of data) {
      const measure = node('span', d.visit.label + ' ' + value(d.n), 'sr');
      measure.dataset.pwValue = Number.isFinite(d.n) ? String(d.n) : '';
      measure.dataset.visit = d.visit.id;
      measure.dataset.arm = d.arm.id;
      c.append(measure);
      if (!Number.isFinite(d.n)) continue;
      shape('circle', svg, {
        cx: d.x,
        cy: 11,
        r: d.visit.id === 'pre' ? 4 : 2.6,
        fill: d.visit.id === 'pre' ? '#102028' : '#87e5c3',
        stroke: d.visit.id === 'pre' ? '#ffc184' : '#87e5c3',
        'stroke-width': 1.6
      });
    }
    if (data.some((d) => !Number.isFinite(d.n)))
      c.append(
        node(
          'small',
          data
            .filter((d) => !Number.isFinite(d.n))
            .map((d) => d.visit.label + ' unavailable')
            .join(' · '),
          'pw-dot-missing'
        )
      );
    c.onclick = () => {
      onChoose(entry.gene);
      setSelected(entry.gene);
    };
    c.title = entry.gene + ' · ' + columns[0].arm.label + ' · ' + labels.join(' / ') + ' ' + model.unit;
    return c;
  }
  function paintRadialGrid(byArm, entries) {
    const tiles = node('div', null, 'pw-small-radials');
    for (const col of byArm.flat()) {
      const tile = node('figure', null, 'pw-mini-wheel');
      const label = node('figcaption', col.arm.label + ' · ' + col.visit.label);
      tile.append(label);
      tile.dataset.arm = col.arm.id;
      tile.dataset.visit = col.visit.id;
      if (!col.values?.some(Number.isFinite)) {
        tile.append(node('p', 'No measured mean at this visit.'));
        tiles.append(tile);
        continue;
      }
      const s = document.createElementNS(svgNS, 'svg');
      s.setAttribute('viewBox', '0 0 170 170');
      s.setAttribute('aria-hidden', 'true');
      for (const radius of [24, 45, 66])
        shape('circle', s, {
          cx: 85,
          cy: 85,
          r: radius,
          fill: 'none',
          stroke: '#354952',
          'stroke-width': 0.5
        });
      const path = [];
      for (let i = 0; i < entries.length; i++) {
        const item = entries[i],
          n = col.values[item.index];
        if (!Number.isFinite(n)) continue;
        const angle = (i * Math.PI * 2) / entries.length - Math.PI / 2,
          x = Math.cos(angle),
          y = Math.sin(angle),
          r = 24 + (42 * n) / model.max;
        path.push(
          'M' +
            (85 + 24 * x).toFixed(2) +
            ' ' +
            (85 + 24 * y).toFixed(2) +
            'L' +
            (85 + r * x).toFixed(2) +
            ' ' +
            (85 + r * y).toFixed(2)
        );
      }
      shape('path', s, {
        d: path.join(''),
        fill: 'none',
        stroke: col.visit.id === 'pre' ? '#ffc184' : '#87e5c3',
        'stroke-width': 1.2
      });
      tile.append(s);
      tiles.append(tile);
    }
    grid.replaceChildren(tiles);
  }
  function numericReadout() {
    const entry = model?.entries.find((e) => e.gene === selected);
    readout.hidden = !entry || chart.value === 'heatmap' || radial();
    if (readout.hidden) {
      readout.replaceChildren();
      return;
    }
    const geneName = node('b', entry.gene);
    readout.replaceChildren(geneName);
    for (const cols of drawnColumns) {
      const group = node('span', null, 'pw-number-group');
      group.append(cols[0].arm.label + ' · ');
      cols.forEach((col, i) => {
        if (i) group.append(' / ');
        const n = col.values?.[entry.index],
          datum = node('span', col.visit.label + ' ' + value(n));
        datum.dataset.pwValue = Number.isFinite(n) ? String(n) : '';
        datum.dataset.visit = col.visit.id;
        datum.dataset.arm = col.arm.id;
        group.append(datum);
      });
      readout.append(group);
    }
    readout.append(node('span', model.unit));
  }

  function paint() {
    inspect.hidden = chart.value !== 'radial' || radial();
    if (!inspect.hidden) inspect.value = selected;
    root.dataset.pwChart = chart.value === 'radial' && !radial() ? 'radial-grid' : chart.value;
    root.dataset.pwMeasured = String(Boolean(model));
    host.hidden = radial() || !model;
    if (host.hidden || !state) return;
    const allGroups = groups(),
      size = 2,
      totalGroupPages = Math.max(1, Math.ceil(allGroups.length / size));
    groupPage = Math.max(0, Math.min(groupPage, totalGroupPages - 1));
    const pageGroups = allGroups.slice(groupPage * size, (groupPage + 1) * size);
    const visits =
      split.value === 'arm' ? state.study.visits.filter((v) => v.id === state.visit) : state.study.visits;
    const byArm = pageGroups.map((arm) =>
      visits.map((visit) => ({ arm, visit, values: readValues(arm, visit) }))
    );
    drawnColumns = byArm;
    numericReadout();
    const query = input.value.trim().toLowerCase();
    const matching = model.entries.filter((e) => e.gene.toLowerCase().includes(query));
    const pageSize = 16;
    genePage = Math.max(0, Math.min(genePage, Math.ceil(matching.length / pageSize) - 1));
    const pageEntries = matching.slice(genePage * pageSize, (genePage + 1) * pageSize);
    range.textContent =
      (pageEntries.length
        ? nf.format(genePage * pageSize + 1) + '–' + nf.format(genePage * pageSize + pageEntries.length)
        : '0') +
      ' of ' +
      nf.format(matching.length);
    prev.disabled = genePage === 0;
    next.disabled = (genePage + 1) * pageSize >= matching.length;
    groupPages.hidden = totalGroupPages <= 1;
    gPrev.disabled = !groupPage;
    gNext.disabled = groupPage + 1 >= totalGroupPages;
    groupRange.textContent =
      'Groups ' +
      (groupPage * size + 1) +
      '–' +
      Math.min(allGroups.length, (groupPage + 1) * size) +
      ' / ' +
      allGroups.length;
    title.textContent = model.feature.label;
    const pop = state.study.populations.find((p) => p.id === state.pop)?.label;
    scope.textContent = [pop, nf.format(model.entries.length) + ' measured genes']
      .filter(Boolean)
      .join(' · ');
    legend.replaceChildren();
    const isHeat = chart.value === 'heatmap';
    if (isHeat) {
      legend.append(
        node('span', 'Mean expression'),
        node('span', '0'),
        node('i', null, 'pw-heat-ramp'),
        node('span', value(model.max) + ' ' + model.unit)
      );
    } else {
      for (const visit of visits) {
        const item = node('span', visit.label, 'pw-dot-key pw-key-' + visit.id);
        legend.append(item);
      }
      legend.append(node('span', '0 to ' + value(model.max) + ' ' + model.unit));
    }
    caption.textContent = isHeat
      ? 'Each value is the cell-type mean across captured cells. All columns share one expression scale.'
      : (visits.length === 2 ? 'Lines connect cell-type means at the two visits. ' : '') +
        'All dot plots share one linear expression scale.';
    if (chart.value === 'radial') {
      // Preserve fixed gene angles when the selected study group or visit changes.
      caption.textContent =
        'Each spoke is one measured member. Radius is mean expression on the shared linear scale. Search narrows the displayed genes.';
      pages.hidden = true;
      if (!matching.length) grid.replaceChildren(node('p', 'No matching measured members.'));
      else paintRadialGrid(byArm, matching);
      return;
    }
    pages.hidden = false;
    const table = node('table');
    table.setAttribute(
      'aria-label',
      isHeat ? 'Member expression heatmap' : 'Visit dot plot of mean member expression'
    );
    const head = node('thead'),
      r = node('tr');
    const geneHeading = node('th', 'Gene');
    geneHeading.scope = 'col';
    r.append(geneHeading);
    const columns = isHeat ? byArm.flat().map((col) => [col]) : byArm;
    for (const cols of columns) {
      const c = node('th');
      c.scope = 'col';
      if (split.value !== 'visit' || !isHeat) c.append(node('span', cols[0].arm.label));
      if (isHeat || cols.length === 1) c.append(node('small', cols[0].visit.label));
      if (!isHeat) {
        const line = node('div', null, 'pw-dot-scale');
        line.append(node('small', '0'), node('small', value(model.max)));
        c.append(line);
      }
      r.append(c);
    }
    head.append(r);
    table.append(head);
    const body = node('tbody');
    table.append(body);
    for (const entry of pageEntries) {
      const row = node('tr');
      row.dataset.gene = entry.gene;
      const geneCell = node('th');
      geneCell.scope = 'row';
      geneCell.append(markGene(entry.gene));
      row.append(geneCell);
      for (const cols of columns)
        row.append(
          isHeat ? heatCell(cols[0].values, cols[0], entry, model.max) : dots(cols, entry, model.max)
        );
      body.append(row);
    }
    grid.replaceChildren(pageEntries.length ? table : node('p', 'No matching measured members.'));
  }
  chart.onchange = () => {
    paint();
    onChartChange(chart.value);
  };
  split.onchange = () => {
    groupPage = 0;
    paint();
    onChartChange(chart.value);
  };
  input.oninput = () => {
    genePage = 0;
    paint();
  };
  return {
    setState(s, m) {
      const changedStudy = state?.study !== s.study;
      state = s;
      model = m;
      if (changedStudy) {
        chart.value = 'heatmap';
        split.value = 'visit';
        selected = '';
      }
      const next = JSON.stringify([s.arm, s.pop, s.visit, s.pathway]);
      if (key === next && previousModel === m) return;
      if (previousModel?.feature !== m?.feature) {
        inspect.replaceChildren(...(m?.entries || []).map((e) => new Option(e.gene, e.gene)));
        genePage = groupPage = 0;
        input.value = '';
      }
      key = next;
      previousModel = m;
      paint();
    },
    setSelected,
    get radial() {
      return radial();
    }
  };
}
