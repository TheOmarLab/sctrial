// The ring follows the current worker stage. Stages without a denominator
// display a scan indicator and leave the native progress element indeterminate.
function progressCard(label, tag, footer = '') {
  const panel = document.createElement('section');
  panel.className = 'im-progress';
  panel.hidden = true;
  panel.setAttribute('aria-label', label);
  panel.innerHTML = `
    <div class="im-scan-head"><span class="im-scan-tag"></span><span data-scan="file"></span></div>
    <div class="im-scan-hero">
      <div class="im-dial" aria-hidden="true"><div class="im-dial-face"><strong data-scan="number"></strong><span data-scan="unit"></span></div></div>
      <div class="im-scan-readout"><span class="im-scan-eyebrow">Current operation</span><h2 data-scan="stage"></h2><p data-scan="detail"></p></div>
    </div>
    <div class="im-scan-rail" aria-hidden="true"><span></span></div>
    <progress class="im-scan-native" data-scan="progress" max="100"></progress>
    <span class="im-scan-native" role="status" aria-live="polite" aria-atomic="true" data-scan="live"></span>
    ${footer}`;
  const ui = Object.fromEntries(
    [...panel.querySelectorAll('[data-scan]')].map((el) => [el.dataset.scan, el])
  );
  panel.querySelector('.im-scan-tag').textContent = tag;
  let prior, bucket;
  function reset() {
    prior = bucket = null;
    ui.live.textContent = '';
  }
  function paint(stage, detail, percent, scopeLabel = '') {
    const measured = percent !== null;
    panel.classList.toggle('im-determinate', measured);
    ui.number.textContent = measured ? percent + '%' : '';
    ui.unit.textContent = measured ? 'of stage' : '';
    panel.style.setProperty('--im-progress', measured ? percent + '%' : '0%');
    ui.progress.setAttribute('aria-label', stage);
    if (measured) ui.progress.value = percent;
    else ui.progress.removeAttribute('value');
    ui.stage.textContent = stage;
    ui.detail.textContent = detail;
    const currentBucket = measured ? Math.floor(percent / 10) : null;
    const announce = prior !== stage || bucket !== currentBucket;
    if (announce) ui.live.textContent = (scopeLabel ? scopeLabel + '. ' : '') +
      (measured ? stage + ', ' + percent + ' percent.' : stage + '.');
    prior = stage;
    bucket = currentBucket;
    return announce;
  }
  return { panel, ui, paint, reset };
}

export function createImportProgress(cancel) {
  const { panel, ui, paint, reset } = progressCard('Study import progress', 'Study import', `
    <div class="im-scan-observed"><div><strong data-scan="cells"></strong><span data-scan="cellScope"></span></div><div><strong data-scan="genes"></strong><span>matrix features</span></div><div><strong data-scan="visits"></strong><span>selected visits</span></div></div>
    <div class="im-scan-foot"><span data-scan="matrix"></span><button type="button">Cancel</button></div>`);
  panel.querySelector('button').onclick = cancel;
  let context;
  const format = new Intl.NumberFormat('en-US');
  function start(metadata) {
    context = metadata;
    reset();
    panel.hidden = false;
    ui.file.textContent = context.name;
    ui.cells.parentElement.hidden = !Number.isFinite(context.cells);
    ui.cells.textContent = Number.isFinite(context.cells) ? format.format(context.cells) : '';
    ui.cellScope.textContent = 'cells in file';
    ui.genes.parentElement.hidden = !context.features;
    ui.genes.textContent = context.features ? format.format(context.features) : '';
    ui.visits.textContent = context.baseline + ' → ' + context.followup;
    ui.matrix.textContent = context.layer ? 'Matrix · ' + context.layer : 'Population abundance';
    update('Preparing your selected visits…');
  }
  function update(text) {
    if (panel.hidden || !text) return true;
    const pct = text.match(/·\s*(\d{1,3})%\s*$/);
    const percent = pct && +pct[1] <= 100 ? +pct[1] : null;
    const chosen = text.match(/Ranking genes across\s+(.+?)\s+cells/);
    let stage, detail;
    if (text.startsWith('Restoring ')) {
      stage = text;
      detail = 'Opening your saved file and study settings on this device.';
    } else if (chosen) {
      stage = 'Ranking genes';
      detail =
        context.metric === 'mean'
          ? 'Ordering genes by mean expression across the selected cells.'
          : 'Ordering genes by expression variance across the selected cells.';
      ui.cells.textContent = chosen[1];
      ui.cellScope.textContent = 'cells at selected visits';
    } else if (text.startsWith('Reading measured expression')) {
      stage = 'Reading expression';
      detail = 'Measuring the selected genes and pathway members across both visits.';
    } else if (text.startsWith('Reading observation')) {
      stage = 'Reading annotations';
      detail = 'Matching the mapped populations and visits to their cell coordinates.';
    } else if (text.startsWith('Preparing cell coordinates')) {
      stage = 'Building the map';
      detail = 'Preparing cell coordinates and population comparisons.';
    } else if (text.includes('gene set definitions')) {
      stage = 'Reading gene sets';
      detail = text.includes('MSigDB')
        ? 'Opening the selected MSigDB collection.'
        : 'Reading the selected local GMT.';
    } else {
      stage = 'Preparing the atlas';
      detail = text.replace(/…$/, '.');
    }
    return paint(stage, detail, percent);
  }
  return {
    panel,
    start,
    update,
    stop() {
      panel.hidden = true;
    }
  };
}

const gseaStages = [
  ['Reading gene set definitions', 'Opening gene sets', 'Reading the selected collection.'],
  ['Computing participant-level ranks', 'Preparing analysis', 'Selecting the cells and participants for this contrast.'],
  ['Preparing gene ranks', 'Identifying paired participants', 'Finding participants represented at both selected levels.'],
  ['Preparing participants', 'Identifying participants', 'Selecting independent participant groups at the chosen visit.'],
  ['Reading expression', 'Reading expression', 'Reading expression for the selected participants and contrast.'],
  ['Ranking genes by paired', 'Ranking genes', 'Ordering genes by mean within-participant expression change.'],
  ['Ranking genes by the difference', 'Ranking genes', 'Ordering genes by differences between participant groups.'],
  ['Using cached participant', 'Loading gene ranks', 'Reusing the ranking for this population and contrast.'],
  ['Matching gene sets', 'Matching gene sets', 'Checking pathway membership against the ranked genes.'],
  ['Swapping visits', 'Swapping paired visits', 'Swapping visit labels within participants.'],
  ['Swapping levels', 'Swapping paired levels', 'Swapping the two level labels within participants.'],
  ['Permuting labels between', 'Permuting participant labels', 'Reassigning participants while preserving group sizes.'],
  ['Permuting size-matched', 'Permuting gene sets', 'Drawing gene sets matched by overlap size.'],
  ['Calculating normalized', 'Calculating NES and FDR', 'Normalizing enrichment scores and estimating FDR across this collection.'],
  ['Preparing completed', 'Preparing results', 'Adding the tested pathways to this run.']
];

export function createGseaProgress(host, onUpdate) {
  const { panel, ui, paint, reset } = progressCard('GSEA progress', 'Gene set enrichment',
    '<div class="im-run-count" data-scan="scopeIndex"></div>');
  host.replaceChildren(panel);
  const numbers = new Intl.NumberFormat('en-US');
  let totalScopes = 0;
  function update(message) {
    if (panel.hidden || !message) return;
    const [, title, explanation] = gseaStages.find(([prefix]) => message.startsWith(prefix)) ||
      ['', 'Running GSEA', message];
    const counts = message.match(/·\s*(\d+)\s*\/\s*(\d+)\s+(.+)$/);
    let percent = null, detail = explanation;
    if (counts) {
      const done = Number(counts[1]), total = Number(counts[2]);
      if (Number.isSafeInteger(total) && total > 0 && done <= total) {
        percent = Math.floor(100 * done / total);
        detail = numbers.format(done) + ' of ' + numbers.format(total) + ' ' + counts[3] + ' processed.';
      }
    }
    const announce = paint(title, detail, percent, ui.file.textContent);
    onUpdate?.({ title, percent, scope: ui.file.textContent, position: ui.scopeIndex.textContent, announce });
  }
  return {
    start(total) {
      totalScopes = total;
      reset();
      panel.hidden = false;
      ui.file.textContent = '';
      ui.scopeIndex.textContent = '';
      update('Reading gene set definitions…');
    },
    scope(index, label) {
      reset();
      ui.file.textContent = label;
      ui.scopeIndex.textContent = 'Analysis ' + index + ' of ' + totalScopes;
      update('Computing participant-level ranks…');
    },
    update,
    finish() {
      panel.hidden = true;
      reset();
    }
  };
}
