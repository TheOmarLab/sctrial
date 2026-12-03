import { createScene } from './scene.js';
import { ALL_CELL_TYPES } from './population-scope.js';
import { setLegendContent } from './map-legend.js';
import { nounFor } from './display-text.js';

export function openContrastCellMap(data, contrast, population, counts) {
  const {study, points, scores, embeddingLabel, axisLabels} = data;
  const feature = study.features[0];
  const dialog = document.createElement('dialog');
  dialog.className = 'rp-cell-map';
  dialog.setAttribute('aria-labelledby', 'contrastMapTitle');
  dialog.innerHTML = `<div class="dialog-top"><strong>Analyzed cells</strong><button type="button" aria-label="Close analyzed cell map">×</button></div>
    <h2 id="contrastMapTitle"></h2><p class="rp-map-scope"></p>
    <div class="rp-actions" role="group" aria-label="Contrast level"></div>
    <div class="rp-map-field"><canvas></canvas></div>
    <div class="map-color-key" id="contrastMapLegend" role="group" aria-label="Pathway score legend"></div>
    <p class="rp-map-axes"></p><output class="rp-map-hit"></output>`;
  dialog.querySelector('h2').textContent = feature.label;
  dialog.querySelector('.rp-map-scope').textContent = [population, contrast.label,
    counts.cells.toLocaleString() + ' analyzed cells', counts.participants.toLocaleString() +
    (contrast.design === 'paired' ? ' paired ' : ' ') + nounFor(counts.participants, 'participant')].filter(Boolean).join(' · ');
  dialog.querySelector('.rp-map-axes').textContent = axisLabels.join(' × ') + ' · ' +
    feature.memberCount.toLocaleString() + ' measured pathway ' + nounFor(feature.memberCount, 'member');
  const range = document.createElement('span');
  range.className = 'mv-range';
  range.append(String(Number(feature.domain[0].toPrecision(3))), document.createElement('i'), String(Number(feature.domain[1].toPrecision(3))));
  setLegendContent(dialog.querySelector('.map-color-key'), [range, document.createTextNode(feature.unit)]);
  const close = dialog.querySelector('.dialog-top button');
  close.onclick = () => dialog.close();
  const controls = dialog.querySelector('.rp-actions');
  let state = {study, points, embeddingLabel, layer: 'pathway', pathway: feature.id, arm: 'all',
    pop: ALL_CELL_TYPES, mapHighlight: null, visit: study.visits[0].id, progress: 0,
    reduced: matchMedia('(prefers-reduced-motion: reduce)').matches};
  document.body.append(dialog);
  dialog.showModal();
  const hitText = dialog.querySelector('output');
  const scene = createScene(dialog.querySelector('canvas'), {
    onSelect(id) {
      state = {...state, pop: id || ALL_CELL_TYPES, mapHighlight: id};
      scene.setState(state);
    },
    onInspect(hit) {
      hitText.textContent = hit ? [hit.label, hit.row != null && 'Cell score ' +
        Number(scores[hit.row].toPrecision(5))].filter(Boolean).join(' · ') : '';
    }
  });
  study.visits.forEach(({id, label}, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label + ' · ' + counts.visitCells[id].toLocaleString() + ' cells';
    button.setAttribute('aria-pressed', String(i === 0));
    button.onclick = () => {
      state = {...state, visit: id, progress: i};
      for (const item of controls.children) item.setAttribute('aria-pressed', String(item === button));
      scene.setState(state);
    };
    controls.append(button);
  });
  dialog.addEventListener('close', () => { scene.destroy(); dialog.remove(); }, {once: true});
  scene.setState(state);
}
