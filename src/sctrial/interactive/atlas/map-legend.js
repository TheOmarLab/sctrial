let collapsed = false;
const preference = 'sctrial.mapLegendCollapsed';
try { collapsed = localStorage.getItem(preference) === 'true'; } catch {}

function syncToggle(host) {
  const button = host.querySelector('.map-legend-toggle');
  if (!button) return;
  const content = host.querySelector('.map-legend-content');
  content.hidden = collapsed;
  if (collapsed) content.querySelectorAll('details[open]').forEach(details => { details.open = false; });
  button.textContent = collapsed ? 'Show legend' : 'Hide legend';
  button.setAttribute('aria-expanded', String(!collapsed));
}

export function setLegendContent(host, children) {
  let content = host.querySelector('.map-legend-content');
  if (!content) {
    content = document.createElement('div');
    content.className = 'map-legend-content';
    content.id = host.id === 'fieldLegend' ? 'fieldLegendContent' : (host.dataset.mv === 'plotKey' ? 'binLegendContent' : 'facetLegendContent');
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'map-legend-toggle';
    toggle.setAttribute('aria-controls', content.id);
    toggle.onclick = () => {
      collapsed = !collapsed;
      try { localStorage.setItem(preference, String(collapsed)); } catch {}
      document.querySelectorAll('.map-color-key, .mv-legend, .mv-plot-key').forEach(syncToggle);
    };
    host.replaceChildren(content, toggle);
  }
  content.replaceChildren(...children);
  syncToggle(host);
}

export function populationLegend(host, populations, limit, highlighted, onSelect) {
  const key = JSON.stringify(populations.map(p => [p.id, p.label, p.color]));
  if (host.dataset.key !== key || !host.querySelector('.map-legend-content')) {
    const title = document.createElement('strong');
    title.textContent = 'Cell types';
    const buttons = populations.map(p => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'mv-legend-item';
      button.dataset.population = p.id;
      const swatch = document.createElement('i');
      swatch.className = 'mv-swatch';
      swatch.style.backgroundColor = p.color;
      button.append(swatch, p.label);
      button.onclick = () => onSelect(button.getAttribute('aria-pressed') === 'true' ? null : p.id);
      return button;
    });
    const children = [title, ...buttons.slice(0, limit)];
    if (buttons.length > limit) {
      const more = document.createElement('details');
      const summary = document.createElement('summary');
      const count = buttons.length - limit;
      const showMore = '+' + count + (count === 1 ? ' cell type' : ' cell types');
      summary.textContent = showMore;
      more.addEventListener('toggle', () => {
        summary.textContent = more.open ? 'Show fewer' : showMore;
      });
      const extra = document.createElement('div');
      extra.append(...buttons.slice(limit));
      more.append(summary, extra);
      children.push(more);
    }
    setLegendContent(host, children);
    host.dataset.key = key;
  }
  host.querySelectorAll('[data-population]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.population === highlighted));
  });
}
